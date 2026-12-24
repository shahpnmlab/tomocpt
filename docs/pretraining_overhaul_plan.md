# Pre-training overhaul: TomoTwin-style generalised shape embeddings

Status: proposal for human review (10 Dec 2026). Reviewed code: `v2-dev` at `589db08`
(SSL v1, SSL v2 / Gate 5, parked Gate 5b, Gate 7/9b discriminative head). Reference:
`MPI-Dortmund/tomotwin-cryoet@main` (`train_main.py`, `modules/training/*`,
`modules/networks/SiameseNet3D.py`, `embed_main.py`, `modules/inference/*`).

Nothing here was run: the plan is written on a laptop and every number it asks for is
measured on the GPU box.

---

## 0. Recommendation in one paragraph

Stop trying to make *label-free instance discrimination* produce species-level features.
TomoTwin's generality does not come from a clever pretext task. It comes from **metric
learning with known identities over a broad, simulated species corpus**: subvolumes of the
same macromolecule are pulled together across instances, poses, tomograms and noise, and
different macromolecules are pushed apart. tomoCPT already holds almost every ingredient:
DS-10490 (132 simulated species, about 300 runs, exact points, and largely the same PDB set as
TomoTwin's training list), the pipeline-v2 tomogram store with levels and FiLM, GPU wedge and
CTF augmentation, and Gate 7's supervised dense contrastive loss with a memory bank. The
overhaul turns those into a stand-alone **supervised shape-embedding pre-training mode**.
SwinUNETR then computes in one fully convolutional pass what TomoTwin gets from a stride-2
sliding window of 37³ boxes. Generalisation is measured on **held-out species**, which nothing
in the current code path measures. SSL v2 is frozen as legacy, and label-free learning comes
back only as an optional, negatives-free adaptation term for unlabelled real tomograms.

---

## 1. What TomoTwin actually does (the parts that matter)

| Aspect | TomoTwin | Where |
|---|---|---|
| Unit of embedding | One 37³ subvolume at 10.2 Å/px (about 377 Å box), centred on an object | `embed_main.get_window_size`, `boxsizes.json` (diameters up to 37 px) |
| Network | 3D CNN (5 conv stages, adaptive pool to 2³, 3-layer MLP head), L2-normalised output, 32-128 dims | `SiameseNet3D.py` |
| Objective | Metric learning with identities: triplet loss (semi-hard mining), later MultiSimilarity loss + miner; ArcFace/SphereFace as options; cosine distance | `train_main.get_loss_func`, `LossPyML.py`, `optuna_config` |
| Positives | Two subvolumes of the **same protein** (different instances, poses, tomograms), or a clean PDB-simulated density as the anchor | `filenamematchingtripletprovidernopdb.py`, `filenametripletprovider.py` |
| Negatives | Subvolumes of **other proteins**, plus "only negative" labels (vesicles, fiducials, background) that never form a positive cluster | `only_negative_labels` in `train_main.py` / `LossPyML` |
| Data | About 120-150 simulated proteins (TEM-simulator), class-balanced by triplet generation | `pdb_kdt.json`, `boxsizes.json` |
| Augmentation | rot90 in x-y only (wedge-preserving), voxel dropout, ±2 px shift, Gaussian noise | `get_augmentations` |
| Validation | Per-anchor classification F1 of cosine similarity (best threshold) | `TorchTrainer.calc_avg_f1` |
| Inference | Rescale to 10.2 Å, sliding window (stride about 2), embedding per window; then **reference-based** (cosine map to the median embedding of a few picks) or **clustering-based** (UMAP, ROI → cluster centroid as reference); maxima + size filter | `boxer.SlidingWindowBoxer`, `map_main`, `locate_main`, `findmaxima_locator` |
| Generality | Unseen proteins embed meaningfully because the embedding encodes **3D shape at a fixed physical scale**; no retraining per target | paper's central claim |

Three properties make this work. (a) Positives are defined **by identity, not by instance**.
(b) Physical size is preserved, because the voxel size is fixed, so size stays discriminative.
(c) Species are many and balanced, so the space must organise by shape rather than memorise
a few classes.

---

## 2. The current pre-training path

| Path | Code | Objective | State |
|---|---|---|---|
| SSL v1 | `networks/selfSupervisedModel.py` (`_step`, `LossPretrain`, `rot_rand`, `aug_rand`) | SwinUNETR-SSL recipe: 4-way rot90 about Z (CE), NT-Xent on pooled `hidden[4]`, whole-volume L1 inpainting (×10) | Legacy, kept for invariant 1/2 |
| SSL v2 | `networks/ssl/{views,losses,heads}.py`, `dataManager/ssl_views.py`, `defaultConfigs/ssl_config.py` | Scale-pair views, masked recon of a clean view, global NT-Xent, dense InfoNCE (head detached by default), relative-scale regression | Gate 5 passed on phantoms; **off by default** |
| SSL v2 fix | branch `v2-feat/gate5b-wip` | Noise decorrelation, VICReg, queue, BN projector | **Parked**: global loss at chance, trained dense loss destroys species kNN |
| Supervised dense contrastive | `training/discriminative.py`, `pickingModel` (Gate 7/9b) | SupCon at labelled peaks + hard negatives + memory bank; prototype head | Part of **picker** training, not pre-training |

Transfer: `training/helpers._create_model` loads the SSL v2 backbone, decoder and `cond`, and
copies `dense_head` into the picker's contrastive head (`_init_contrastive_head_from_ssl`).
The fine-tune then uses differential LR (`swinViT` ×0.01, `encoder*` ×0.1).

---

## 3. Critical evaluation

Ordered by how much each finding explains the lack of a useful pre-trained model.

### 3.1 The objective is the opposite of TomoTwin's principle (fundamental)
Both SSL versions use **instance discrimination**: the positive is another view of the *same
crop or location*, and every other crop or anchor in the batch is a negative. In a tomogram
most other anchors are **other copies of the same few species**, so the loss pushes same-species
particles apart. That is the exact opposite of "embed according to the similarity of their
macromolecular contents".
- Evidence: Gate 5b ablations (`HANDOFF_scale_free.md` §7). *Any* dense loss that trains the
  network drops species kNN from 0.99 to 0.23-0.40. Only the detached head (the network is
  not shaped by the loss) keeps 0.99. The handoff calls the cause "unknown". False negatives
  from instance discrimination in a crowded, few-species field are the most likely cause.
  The shared-noise shortcut (5b point 1) is a second cause.
- No amount of decorrelation, VICReg or queue fixes this. Those changes make instance
  discrimination *harder*. They do not change *what* it learns.

### 3.2 The global target is not an object
NT-Xent runs on `hidden[4]` pooled over a 64³ crop. A crop is a *bag* of tens of objects,
membranes and ice, and its pooled vector describes crop texture or density, not a shape.
TomoTwin's unit is one object-centred box. The collapse found in 5b (cosine 0.9999996 between
all embeddings, `hidden[4]` almost constant) shows that the network found nothing
crop-identifying worth encoding once reconstruction could go through the skip connections.

### 3.3 Reconstruction dominates and teaches the wrong invariances
Masked L1 recon (×10 in v1 and v2 defaults) is solvable from the shallow skip connections
(`encoder1/2`). It rewards denoising and texture statistics. Even 5b's rebalancing
(10 → 1) leaves recon as the only loss that does not fight itself. Its features are what the
detached dense probe was reading.

### 3.4 Pretext tasks with weak links to shape
- Rotation (v1): ill-posed with a missing wedge (documented in `ssl_config.ROTATION_ILL_POSED`).
- Relative scale (v2): it learns quickly (MAE 0.04), which suggests it reads sampling texture,
  and 5b found it *conflicts* with the global head. It does not ask for any
  species-discriminative feature.
- Positive pairs at different `s_a, s_b` make features invariant to *sampling*. That is fine
  only if physical size stays discriminative, but the encoder is unconditioned on `apix`. So
  "same shape, twice the size" and "same object, sampled twice as coarsely" are hard to tell
  apart in the encoder. TomoTwin avoids this by fixing the voxel size.

### 3.5 The data has no breadth, and labels that exist are ignored
SSL trains on the tomograms of the target dataset (CZII: 6 species, 7 tomograms). TomoTwin's
generality comes from **about 120 species with identities**. The repo already holds DS-10490:
132 species, exact points, `class_annotated` exhaustive. Its PDB list overlaps TomoTwin's
training list heavily (1N9G, 5MRC, 6SCJ, 7SFW, 6KLH, 6ZQJ, 4CR2, …). Today it is used only as
the "final boss" picker benchmark.

### 3.6 Evaluation never measured generality
- Gate 5 pass criteria ran on tiny phantoms and checked neither "contrastive loss below chance"
  nor "embeddings vary". Both failures were found only by a human-run CZII pre-training.
- The CZII acceptance rule (Gate 5: +0.03 macro F-beta with 1-2 tomograms) was **never run**
  (TODO 4.1 open).
- No metric anywhere tests **unseen species**, which is the property that defines TomoTwin.

### 3.7 The transfer amplifies a bad encoder
Fine-tuning from an SSL checkpoint sets `train_continue`, so `swinViT` trains at 1 % of the LR.
A collapsed `hidden[4]` (3.2) then stays almost frozen in the picker. Pre-training of poor
quality is worse than no pre-training, and the low-label arms were never measured.

### 3.8 Engineering debt
- **Two parallel data pipelines.** SSL v2 has its own 128³ `ssl_sources/*.npy` chunk format and
  CPU numpy view builder (`ssl/views.py`: windowed-sinc resampling, per-item 3D FFTs for noise
  equalisation). It bypasses the Gate 8 tomogram store, `CropSampler` and GPU augmentation,
  which picking now uses by default.
- `SelfSupervisedModel` forks v1/v2 with `is_ssl_v2()` branches. v1 still reads the global
  `mainConfig` (`LossPretrain`, `CHUNK_SIZE`), against invariant 3.
- Transfer relies on a `RuntimeError` fallback in `_create_model` to detect an SSL source.
- The Gate 7 contrastive head (`DenseProjectionHead` on `decoder2`) and the SSL v2 dense head
  are the same module in two places, with a copy hook between them.

### 3.9 What is worth keeping
- `ScaleConditionedSwinUNETR` + FiLM, `forward_features` (decoder2 embedding grid).
- Gate 7 `supcon_loss`, `ContrastiveMemoryBank` (with `max_age`), `sample_anchors`,
  `sample_hard_negatives`, `PrototypeClassifier` (cosine proxies ≈ ArcFace-style), and
  `class_available` semantics.
- Pipeline-v2 prepare_data, levels (`scaling.group_lengths`), tomogram store, `CropSampler`,
  `gpu_augment` (wedge, amplitude, contrast inversion).
- The SSL v2 wedge analysis (flips only, wedge-preserving) and `wedge_power_fraction` tests.
- `benchmarks/ssl_probe.py` / `ssl_finetune.py` scaffolding.

---

## 4. Design of the new pre-training ("shape-embedding pre-training")

### 4.1 Principle
A new training mode, `train.mode = embedding` (name open), trains the
`ScaleConditionedSwinUNETR` so that the **L2-normalised embedding at voxel v describes the
object centred at v**. This is the TomoTwin semantics ("the embedding of the subvolume
centred here"), evaluated densely. Supervision comes from species identity on a broad
labelled corpus. No pretext task is involved.

Why dense instead of TomoTwin's box encoder: the picker *is* a dense UNet, so the pre-trained
weights transfer without change, and one 64³ forward pass yields a stride-2 embedding map
(decoder2 grid). TomoTwin needs one network pass per window position for the same map.

### 4.2 Corpus and splits
- **Main corpus:** DS-10490 through the normal pipeline-v2 `prepare_data` (multi-class, class
  table from `experiments/configs/ds10490_species.csv`, filaments and membrane masks as
  classes or negatives).
- **Species split (new, essential):** hold out about 25 % of species (for example 32 of 132),
  stratified by diameter and the `elongated` flag, and fixed in a versioned JSON. Held-out
  species stay **in** the training tomograms, so their instances must be **don't-care**: no
  anchor, no negative, excluded from background sampling. Otherwise they are trained into the
  background cluster and the held-out test leaks. TomoTwin did not face this because it trained
  on one protein per simulated volume. This is new logic (an "ignore" class flag next to
  `class_available`).
- **Run split:** reuse the boss split (`benchmarks/out/boss_20261122/split.json`: 239 / 20 / 40)
  so the numbers are comparable with the boss picker.
- **Real data:** CZII stays out of pre-training entirely. It is the transfer benchmark. *(Changed by human decision,
  24 Dec 2026, TODO 11h: TS_73_6, TS_86_3 and TS_99_9 are trained on; the other four stay the benchmark. All six CZII
  species are then seen species, so unseen species are measured on DS-10490 only.)*
  Apo-ferritin, β-galactosidase and β-amylase are not in DS-10490, so CZII also gives a
  real-data unseen-species test.

### 4.3 Sampling: instance-centred, class-balanced, paired crops
TomoTwin balances by generating triplets per class. Here instance counts range from 1 to
1.1 M per species (median about 4 500), so chunk-level repeat factors are not enough.
- New sampler on top of the tomogram store: draw a **species uniformly** (optionally
  √-frequency), then an instance, then a 64³ crop that contains the instance at a random
  offset (margin ≥ radius). Each crop also carries every other labelled object it happens to
  contain. Those become extra anchors, capped per class per batch
  (`anchors_per_class`, as in Gate 7).
- **Paired crops (context invariance):** for a fraction of items, cut a *second* crop around
  the same instance at a different offset, level (apix) and augmentation draw. The instance's
  centre embedding must match across the two crops. This is the one useful idea in SSL v2's
  dense task (same location, different view). Here it is a *positive-only* signal inside
  SupCon (same label), so it no longer drives instance discrimination. The second crop is cut
  from the tomogram, so its noise is different only where the crop does not overlap. Draw an
  independent wedge, CTF and noise degradation per crop (`gpu_augment`) so the overlap region
  differs too.

### 4.4 Embedding semantics per voxel
| Voxel set | Label in the loss | Rationale |
|---|---|---|
| Within `r_pos = max(1, 0.1·d_vox)` of a labelled centre (train species) | species id | TomoTwin's ±2 px shift tolerance at 37 px |
| `r_pos < r < 0.5 R` of any object | ignored | Content almost identical to the centre; forcing a difference fights the receptive field |
| `0.5 R ≤ r ≤ 1.2 R` ring | "off-centre" negative-only (weight `ring_weight`, ablation 0 / 0.3 / 1) | Makes reference-similarity maps peak at centres, so maxima finding works |
| Far from every object, in exhaustively annotated tomograms | background, negative-only | TomoTwin's `only_negative_labels` |
| Membrane / filament voxels (masks) | own classes, or negative-only (ablation) | TomoTwin v0.5 added membranes and vesicles for the same reason |
| Held-out species, unannotated classes | ignored | 4.2 |

Negative-only labels never act as each other's positives, so "background" does not collapse
into one point that the loss must keep tight.

### 4.5 Losses
- **Main:** multi-positive SupCon over dense anchors with the cross-batch memory bank (reuse
  `supcon_loss` + `ContrastiveMemoryBank`, bank `max_age` from Gate 9). Temperature 0.1,
  embedding 32-64 dims. Hard negatives by current similarity (reuse the
  `sample_hard_negatives` ranking idea, but on embedding similarity rather than on picker
  score).
- **Proxy term (ablation, recommended):** cosine-softmax over learnable species prototypes
  (`PrototypeClassifier`, Gate 9b `embed_ce_weight`), the normalised-softmax / ArcFace family
  that TomoTwin also offers. Proxies speed up convergence with 100+ classes. They are dropped
  at transfer for held-out evaluation.
- **MultiSimilarity loss (ablation):** TomoTwin's final choice. Implement natively (about 40
  lines); `pytorch-metric-learning` would be a new dependency (invariant 8).
- **Auxiliary class-agnostic "objectness" heatmap (recommended):** one output channel trained
  with the existing v2 picking loss on *all* train species merged (size-dependent Gaussian
  targets, Hessian term scaled by `d_vox`). It gives the decoder and `out` layer a picking
  prior that transfers directly, and the 1-channel `out` follows the existing "every class
  starts as the old output" rule.
- **Dropped:** rotation, relative scale, global crop contrastive, masked reconstruction
  (recon possibly returns at low weight in Phase 5 for real-data adaptation).

### 4.6 Scale
Keep physical size discriminative, as TomoTwin does by fixing the voxel size:
- Each species is trained at every level where `lo_c ≤ d_vox ≤ band_max` (the existing
  `class_available` rule). The same species at two voxel sizes has the **same label**, which
  gives sampling invariance, while different species of different physical size remain apart.
- Feed `apix` to FiLM as the picker does. Ablation: also condition the *encoder* (one FiLM
  after `swinViT` stage 2). The current encoder is unconditioned, which is the weak spot noted
  in 3.4.
- Default band and levels as for picking (10-32 voxels). For a TomoTwin-like single-scale
  baseline arm, pin one level at 10.2 Å.

### 4.7 Domain robustness
- Per crop: wedge (`keep_angle` 30-60°), amplitude-spectrum randomisation, contrast inversion,
  flips (wedge-preserving), intensity and noise, all from the existing `gpu_augment` ports.
  Draw them independently for the two crops of a pair.
- Simulation-to-real gap: measured, not assumed (5.2 E5). If it is large, Phase 5 adds
  unlabelled real tomograms with a **negatives-free** dense consistency term (BYOL/VICReg
  style, same physical location in two crops with decorrelated degradation; no negatives, so
  there are no false negatives), at low weight next to the supervised loss.

### 4.8 Architecture and transfer
- Network: unchanged `ScaleConditionedSwinUNETR` (`out_channels = 1` for objectness).
- Embedding head: `DenseProjectionHead` on `decoder2` (stride 2), the *same* module and
  parameter names as the picker's `contrastive_head`. Transfer is then a plain state-dict load
  (no copy hook). With `prototype_head` on, the picker's class logits start as cosines in a
  pre-trained shape space.
- Ablation: head on `decoder1` (full resolution) if stride 2 limits small species
  (d_vox ≈ 10).
- Transfer path: an explicit `_is_embedding_checkpoint` (no `RuntimeError` fallback). Load
  backbone, decoder, `cond`, `out` and `contrastive_head`. Drop the proxies. The differential
  LR stays (the encoder is now worth protecting).

### 4.9 Inference: the general-model workflow (needed for evaluation as well)
- `tomocpt embed`: tile with `GridSampler` 64³ and overlap ≥ 32 ("overlapping subvolumes").
  Average the *normalised* decoder2 embeddings with the Hann weights already used by
  `GridAggregator`, renormalise, and store `[E, D/2, H/2, W/2]` float16 per level (plus
  coordinates in native voxels).
- `tomocpt pick` reference mode: references = median embedding of k user picks, or of a
  class's validation centres. Cosine map, then `peak_local_max_torch` with the class radius
  (existing peak code), then thresholds calibrated like `predict/calibration`.
- Clustering mode (later): k-means / HDBSCAN from scikit-learn 1.6 (no new dependency; UMAP
  would need approval).

---

## 5. Evaluation protocol (defined before any training)

### 5.1 Collapse and health monitors (logged every epoch, warned on)
Embedding std across anchors, effective rank of the anchor embedding matrix, mean
off-diagonal cosine, SupCon loss ÷ chance, and per-class anchor counts. These would have
caught the Gate 5 failure on day one.

### 5.2 Benchmarks
| Id | Question | Protocol | Arms |
|---|---|---|---|
| E1 | Does the embedding generalise to **unseen species**? (the core of the philosophy) | DS-10490 test runs, held-out species. Reference = median embedding of k ∈ {1, 5, 20} centres from validation runs. Reference-picking F1 / F4 against exact points, threshold calibrated on validation runs | new; random init; boss picker's contrastive head |
| E2 | Is the space organised by species? | kNN accuracy and linear probe at centres (held-out species, split by run); clustering AMI (k-means, HDBSCAN) | same |
| E3 | Seen-species quality | E1 on train species (upper reference) | same |
| E4 | Does pre-training help the picker? | `ssl_finetune.py` arms on CZII with 1, 2 and all training tomograms, 3 seeds; Gate 5 acceptance rule (≥ +0.03 macro F-beta at 1-2 tomograms, ≥ −0.01 with all) | scratch; new |
| E5 | Simulation-to-real gap | E1/E2 on CZII (apo-ferritin, β-galactosidase, β-amylase unseen; thyroglobulin and ribosome seen-ish) | new; random init |
| E6 | Boss picker | DS-10490 boss recipe fine-tuned from the new checkpoint versus the 22 Nov boss run | 2 |

The existing SSL v2 weights are **not** a baseline either (human decision, 12 Dec 2026): that model is
wrong (Section 3), so a comparison against it says nothing.

TomoTwin itself is **not** a baseline (human decision, 10 Dec 2026): the goal is its
philosophy, not a head-to-head comparison. The bar is internal.

Human acceptance (proposal): at k = 5, E1 mean F1 on held-out species is at least 0.8 × the
same model's E3 F1 on train species (a small generalisation gap), and clearly above random
init; and E4 passes the Gate 5 rule. Otherwise the mode stays opt-in.

### 5.3 First DS-10490 run (12-13 Dec 2026): pass mark missed

`benchmarks/out/embed_ds10490_20261212/`, 60 epochs, one seed. Reference picking, `head_c`, k = 20, macro F1:

| Test | New embedding | Boss contrastive head | Pass mark |
|---|---|---|---|
| DS-10490, 32 held-out species | 0.112 (95 % bootstrap over species 0.06-0.17) | 0.252 (trained on them) | > 0.25 |
| DS-10490, 71 training species | 0.152 | 0.212 | - |
| Ratio held-out / training | 0.74 (0.36-1.35) | 1.19 | >= 0.95 |
| CZII, 6 species | 0.203 | 0.338 | - |

- The boss head saw labels of the held-out species, so only the training-species and CZII rows compare like with like.
  The new embedding is behind on both, so generalisation is not the only problem.
- CZII 5-NN accuracy at true centres equals the boss head's (0.826 and 0.823) while picking is much worse: there the loss is
  in locating particles and rejecting background, not in telling species apart. On DS-10490 5-NN is lower too
  (training species 0.373 against 0.460 at 6.8 A, for the species with k = 20 scores).
- Held-out F1 by diameter: < 130 A 0.156, 130-170 A 0.183, 170-210 A 0.052, > 210 A 0.107. The smallest species are not
  the worst, so size-limited signal alone does not explain the result.

**Where the wrong picks land** (`benchmarks/embed_false_picks.py`, `benchmarks/out/false_picks_20261213/`; share of the accepted
picks, macro over species; "random" = uniformly random positions):

| Category | New, DS-10490 | Boss, DS-10490 | Random, DS-10490 | New, CZII | Boss, CZII |
|---|---|---|---|---|---|
| correct | 0.13 | 0.23 | 0.00 | 0.18 | 0.32 |
| centre of another species (< 0.5 R) | 0.30 | 0.28 | 0.14 | 0.04 | 0.04 |
| edge of another species (0.5-1.2 R) | 0.47 | 0.40 | 0.75 | 0.06 | 0.03 |
| own species, off-centre or duplicate | 0.02 | 0.03 | 0.02 | 0.08 | 0.08 |
| filament or membrane | 0.03 | 0.02 | 0.03 | no masks | no masks |
| background | 0.06 | 0.04 | 0.07 | 0.64 | 0.53 |

- DS-10490 (crowded): wrong species dominate; without them F1 would be 0.31 instead of 0.14. CZII (sparse): background dominates;
  without it 0.38 instead of 0.20. CZII background includes membranes and unlabelled particles.
- Off-centre picks on the right species are rare, so the ring-weight ablation has low priority.
- The pass mark tests the embedding without fine-tuning. E4 (human go-ahead 13 Dec 2026) tests the purpose of the
  pre-training: `benchmarks/embed_finetune.py`, CZII picker from scratch, from the embedding with the default fine-tuning rates,
  and with `train.fine_tune_lr=uniform`; output `benchmarks/out/embed_finetune_20261213/run/`.

### 5.4 E4, first result (13 Dec 2026): small gain, one training run per arm

CZII picker, 2 training tomograms + 1 validation (TS_73_6, TS_86_3, TS_99_9), calibrated thresholds, macro F-beta (beta 4).
TS_6_4 and TS_6_6, unused by the training, were scored afterwards (`embed_finetune_20261213/extra_test/`).

| Arm | TS_5_4 + TS_69_2 | TS_6_4 + TS_6_6 | All four | False picks / tomogram (four) | Best val_loss |
|---|---|---|---|---|---|
| scratch | 0.644 | 0.607 | 0.623 | 365 | 0.01134 |
| pre-trained, differential rates | 0.675 | 0.652 | 0.662 (+0.039) | 283 | 0.01105 |
| pre-trained, uniform rates | 0.653 | 0.681 | 0.666 (+0.043) | 297 | 0.01065 |

Both gains exceed the bar of 0.03 on four tomograms, but the two pre-trained arms swap order between the test pairs and
each arm was trained once: more seeds are needed before a decision. False picks stay high in every arm.

**Three seeds** (14 Dec 2026, `run/` and `run_seeds12/`; TS_5_4 + TS_69_2, calibrated thresholds, default fine-tuning rates):

| Seed | scratch | pre-trained | gain | False picks / tomogram |
|---|---|---|---|---|
| 0 | 0.644 | 0.675 | +0.031 | 348 -> 262 |
| 1 | 0.587 | 0.735 | +0.148 | 250 -> 230 |
| 2 | 0.626 | 0.709 | +0.083 | 334 -> 277 |
| mean | 0.619 | 0.706 | +0.087 | 311 -> 256 |

The low-label half of the bar (+0.03) is met at n = 2; n = 1 and all tomograms are not tested. The test tomograms are the
same two for every seed. Without beta-amylase (few particles, 0.00 for scratch at seed 1) the mean gain is about +0.06.
Beta-galactosidase gains most (0.37 -> 0.61, false picks halved); thyroglobulin is slightly worse in all three seeds.

Follow-ups (started / queued 14 Dec 2026): seeds 1 and 2 for scratch and pre-trained (`run_seeds12/`); then seed 0 with the
embedding head in use, `scratch_head` and `pretrained_head` (`run_head/`), because the first arms dropped the head. Prior
evidence is against a large effect: the head tied on DS-10490 (0.278 without, 0.279 with; fine-tunes of a trained picker,
Gate 9b) and the contrastive loss did not help on CZII (0.729 against 0.741, Gate 7). Neither started from a pre-trained head.
Noise: in the one run checked (`sample_10`) the portal's "filtered" DS-10490 tomogram has nearly the spectrum of the noisy
one; 12 % of its power coarser than 20 A lies at 40-100 A, against 41 % in CZII. The portal also has a denoised version.

**Embedding head in use, seed 0** (14 Dec 2026, `run_head/`): no clear effect. `scratch_head` 0.627 (scratch 0.644),
`pretrained_head` 0.700 (pre-trained 0.675); false picks per tomogram 293 (348) and 255 (262). Both differences are smaller
than the spread between seeds; one seed only.

**Peak shape** (14 Dec 2026; seeds 0-2, scratch and pre-trained, picks matched to labels on the two test tomograms). The
predicted peaks have lost the target's sharp core: at 0.3 R the target is at 0.43 of its centre value, the predictions at
0.58-0.76, about one Gaussian. "The target, blurred by a Gaussian position error, times a confidence A" fits the mean
profiles (rms 1-2 % of the peak) with A near 1 (0.95-1.3) and a blur of 1.2 voxels (apo-ferritin) to 2.2-2.7 (ribosome).
A and the blur are fitted together, so A is approximate. Low scores on real particles are thus mostly position uncertainty.
Every species' picks sit off the labels by the known CZII offset (about -0.4, -0.5, -1.6 voxels in x, y, z), which random
flips turn into blur (TODO 3b.1b, parked). False picks have nearly the same shape, slightly narrower: shape alone does not
separate them.

### 5.5 Hard negatives (11d), 20 epochs each (14-15 Dec 2026, `benchmarks/out/embed_hard_20261214/`)

One run per arm, same data and settings; `hard` = `embedding.hard_negative_pool=16` (removed from the code on 15 Dec 2026
after this result; it is in commit 15055dd).

| Probe (k = 20, `head` feature) | control | hard |
|---|---|---|
| DS-10490 held-out species F1 (32) | 0.106 | 0.085 |
| DS-10490 training species F1 (71) | 0.115 | 0.104 |
| held-out / training | 0.92 | 0.81 |
| CZII F1 / F4 | 0.205 / 0.402 | 0.196 / 0.352 |
| CZII 5-NN at true centres | 0.847 | 0.837 |
| False picks on CZII: background share | 0.675 | 0.655 |
| False picks on DS-10490: other species, off centre | 0.484 | 0.508 |

Hard negatives do not help: every reference-picking number is lower, and background false picks on CZII barely move.
Single runs, so a small difference could be noise, but nothing points the other way: no full-length run, the option stays
off. The 20-epoch control nearly matches the 60-epoch run (held-out F1 0.106 against 0.112): longer training alone will not
reach the pass mark (0.25).

---

### 5.6 Per-species heatmaps (11e) and the two-step probe (11f), 15-16 Dec 2026

11e: `embedding.species_heatmap_weight=1`, 20 epochs (`benchmarks/out/embed_heat_20261215/`), against the 11d control
(same recipe). Reference picking, `head_c`, k = 20:

| | control | heatmaps |
|---|---|---|
| DS-10490 held-out F1 / training F1 | 0.115 / 0.125 | 0.106 / 0.120 |
| 5-NN at true centres, held-out / training | 0.325 / 0.350 | 0.324 / 0.354 |
| CZII F1 / F4 | 0.218 / 0.426 | 0.229 / 0.395 |
| Training time, 20 epochs | about 6 h | about 17 h |

No gain; the code is removed (in commit 90fa034).

11f, two-step picking (`benchmarks/embed_probe.py --two_step`, `benchmarks/out/two_step_20261215/`): objectness peaks
(class-agnostic threshold F1-calibrated on the calibration runs) are named by the nearest k = 20 reference and kept above a
per-species cosine threshold. Macro over species:

| Checkpoint | DS-10490 set | found | named right, of found | two-step F1 | one-step F1 |
|---|---|---|---|---|---|
| 60 epochs | held-out (32) | 0.536 | 0.156 | 0.095 | |
| 60 epochs | training (71) | 0.578 | 0.275 | 0.140 | 0.139 (all) |
| 20 epochs | held-out | 0.527 | 0.149 | 0.085 | |
| 20 epochs | training | 0.563 | 0.229 | 0.099 | 0.122 (all) |
| heatmaps | held-out | 0.544 | 0.157 | 0.100 | |
| heatmaps | training | 0.583 | 0.220 | 0.107 | 0.117 (all) |
| 60 epochs | CZII (6) | 0.174 | 0.652 | 0.150 | 0.203 |
| 20 epochs | CZII | 0.247 | 0.790 | 0.220 | 0.223 |
| heatmaps | CZII | 0.165 | 0.854 | 0.152 | 0.235 |

- DS-10490: the objectness channel finds about half of each species' particles (pooled over all particles 0.30-0.31, so
  the abundant species are found worse), and the embedding names only 15-16 % of the found held-out particles correctly
  (22-28 % for training species). Naming is the larger loss, finding the second.
- CZII: naming is good (0.65-0.85 of found particles); finding is the loss. Without a threshold, objectness peaks reach
  0.70-0.73 of the particles, so the class-agnostic threshold cuts most of them (calibrated on 2 tomograms).

### 5.7 Confusion check (16 Dec 2026, `benchmarks/embed_confusion.py`, `benchmarks/out/confusion_20261216/`)

True centres of the 40 DS-10490 test runs named by the nearest k = 20 reference (10 reference runs), species of the same level.

| Naming accuracy at true centres | 60-epoch embedding | Boss picker head (trained on every species) |
|---|---|---|
| Held-out species (32) | 0.338 | 0.547 |
| Training species (71) | 0.426 | 0.502 |

- Even with labels of every species the boss head names only about half correctly; 26 of 103 species are below 0.3 for it.
  Per-species accuracy of the two correlates 0.84 (held-out) and 0.88 (all), so the same species are hard for both:
  much of the failure is in the data (6.8 A, similar small complexes), not only in the embedding.
- The embedding is still about 0.2 behind the supervised head on held-out species.
- Wrong names are only mildly size-matched (33 % within 15 % of the true diameter, 21 % for a random wrong name).
  A few species attract many wrong names (Pseudouridine_kinase_PUKI is the top confusion of 5 of the 10 worst held-out
  species): a hub in the embedding space.
- Underfitting, not overfitting: on 40 of its own training tomograms the 60-epoch embedding names training species
  0.403 and held-out species 0.308 (0.426 and 0.338 on the test tomograms), lower in every size bin. It does not fit the
  data it was trained on better than new data. Capacity (feature_size 36), the objective or the augmentation strength limit
  it; the boss head (also 36) reaches 0.50, so the objective is at least part of it.

### 5.8 Denoised DS-10490 and feature_size 48 (16 Dec 2026, `benchmarks/out/embed_denoised_20261216/`)

The filtered DS-10490 tomograms were replaced by the portal's denoised ones (human decision), and the network was
widened to `feature_size` 48 (73 M parameters, 41 M at 36). Both changes in one run, 20 epochs; no attribution run
(human decision: judge against the current best). The 20-epoch filtered control is also probed on the denoised tomograms.

| k = 20, `head_c` | Control (fs 36, filtered), on filtered | Control, on denoised | fs 48, denoised |
|---|---|---|---|
| DS-10490 held-out F1 | 0.115 | 0.106 | **0.138** |
| DS-10490 training F1 | 0.125 | 0.101 | **0.153** |
| DS-10490 5-NN held-out / training | 0.325 / 0.350 | 0.288 / 0.291 | **0.351 / 0.378** |
| CZII F1 / F4 | 0.218 / 0.426 | | 0.242 / 0.410 |
| Training time | about 6 h | | about 6 h |

- Best embedding so far on DS-10490 (held-out F1 +20 % over the control, +30 % on the same tomograms). Still fails the
  pass mark: held-out / training = 0.90 (needs 0.95) and 0.138 (needs > 0.25).
- CZII: F1 up, F4 slightly down (recall 0.36 to 0.32, background share of picks 0.68 to 0.59).
- Validation kNN on training species still rises at epoch 20 (0.367); held-out levels off near 0.35.
- This run is the new baseline.

### 5.9 Selecting embedding directions (24 Dec 2026, `benchmarks/out/embed_select_20261224/`; code of the failed arms: commit 08d864b)

Evaluation only, on the 5.8 checkpoint: keep m eigen-directions of the centred embedding (covariance of the reference runs),
renormalise, pick by cosine. m from {4, 8, 16, 32, all} by the calibration runs' macro F1 (DS-10490: training species only).
`diversity` is the score of Uddin et al. (CVPR 2026) alone, not their merging procedure; `repeat_scale` = repeatability under an
extra missing wedge and noise x share of the map's power at particle scale; `whiten` keeps every direction, scaled by
1 / sqrt(eigenvalue + 0.1 x mean eigenvalue). The baseline of 5.8 was reproduced exactly on both datasets first.

| `head_c`, k = 20 | CZII F1 / F4 | CZII F1 - all [95 %] | CZII background share | tomograms better | DS-10490 held-out F1 | training F1 | 5-NN CZII; held-out / training |
|---|---|---|---|---|---|---|---|
| all | 0.242 / 0.410 | | 0.594 | | 0.138 | 0.153 | 0.798; 0.351 / 0.378 |
| variance, random (5 orders), diversity | 0.242 / 0.410 | 0.000 | 0.594 | 0 of 7 | 0.138 | 0.153 | 0.798; 0.351 / 0.378 |
| repeat_scale | 0.240 / 0.387 | -0.002 [-0.047, +0.047] | 0.569 | 2 of 7 | 0.138 | 0.153 | 0.788; 0.351 / 0.378 |
| **whiten** | **0.286 / 0.456** | **+0.044 [+0.001, +0.092]** | 0.551 | 7 of 7 | 0.140 | 0.157 | 0.817; 0.339 / 0.373 |

`dec2_c`: whiten 0.292 against 0.238 on CZII (+0.054 [+0.007, +0.112], 7 of 7) and 0.142 against 0.133 on DS-10490 held-out species
(+0.008 [+0.004, +0.013]); repeat_scale +0.006 [-0.009, +0.023] and 0.000.

- **`repeat_scale` fails the rule** fixed before the run (CZII F1 at least +0.03, better on 5 of 7 tomograms, above `whiten`). Dropping
  directions does not help with any ranking: the calibration runs nearly always keep all of them, and no m beats `all` by more
  than 0.003 on the test runs (diagnostic). The diversity score is dropped as well.
- **`whiten`, the simpler method, is recommended for reference picking.** It meets every number of the rule set for `repeat_scale`. The
  size of the gain is uncertain: 6 species, 7 tomograms, interval nearly touching 0. On DS-10490 it changes little.
- The first direction is a voxel checkerboard, a decoder artefact with 45 % (CZII) and 38 % (DS-10490, 6.8 A) of the variance and a
  repeatability of 1.00. It explains only part of the whitening gain. Follow-up on CZII (`embed_select_20261224/three_way/`, same
  splits and draws, nothing tuned), F1 for `head_c` / `dec2_c`:

  | all | without the first direction | mean per position of the 2x2x2 map cell | whiten | per-position mean + whiten |
  |---|---|---|---|---|
  | 0.242 / 0.238 | 0.270 / 0.261 | 0.239 / 0.236 | 0.286 / 0.292 | 0.301 / 0.297 |

  Removing the direction gives about half the gain and is below `whiten` on both features (intervals exclude 0), so whitening stays a
  post-processing step and the result does not justify a retraining. The per-position mean alone gives nothing; before whitening it adds
  +0.015 [+0.001, +0.031] / +0.004 [-0.017, +0.023], inconclusive.
- The checkerboard comes from the network, not from stitching (`stitching/`): it fills 87 % of the first direction in single patches, moves with
  the patch, and has a period of 2 map voxels (stitching: 16). It appears in the transposed convolution (kernel 2, stride 2) of `decoder2`, the only
  stage whose output keeps it (32 % of the variance; `decoder3`, `decoder1` and the heatmap 0.1 % or less).
- **Changes (human decision, 24 Dec 2026).** `embed_probe` reports `head_c`, `head_w`, `dec2_w` by default (`_w` = whitened) and
  `embed_false_picks` uses `head_w`; the direction-selection arms are removed. New field `network.SwinUNETR.decoder2_upsampling`:
  `transposed` (default, every existing checkpoint) or `interpolate` (1x1x1 convolution, then trilinear), which the pre-training recipe
  `experiments/run_embed_ds10490.sh` switches on. Its effect on picking is **not measured**: it needs a pre-training run.
- Exploratory, one tomogram (TS_6_6, chosen after looking at the picture): direction 16 (1 % of the variance) separates the
  labelled centres of all six species from random background (mean AUC 0.90, best of 128). It also responds to membranes.
- Method notes: the training wedge has one fixed angle (45 degrees), so the two degraded copies draw wedge blend and noise per 64^3 patch
  as in training; the noise, off in training, uses its configured range (std up to 0.1). The median reference is taken before the
  projection, because a median depends on the axes. Diversity tiles are 32 x 32 map voxels.

## 6. Code plan

| Area | Change |
|---|---|
| `defaultConfigs/embedding_config.py` (new) | `EmbeddingPretrainConfig`: `embed_dim`, `temperature`, `anchors_per_class`, `bank_size`, `bank_max_age`, `r_pos_frac`, `ring_weight`, `paired_crop_p`, `proxy_weight`, `objectness_weight`, `heldout_species` (path to JSON), `sampling: species_uniform | sqrt` |
| `defaultConfigs/train_config.py` | `TrainingModes.embedding`, `train.embedding` field (default inert; invariant 1) |
| `dataManager/instance_sampler.py` (new) | Species-balanced instance-centred `CropSampler` subclass; paired crops; reads `points.npy` from the tomogram store |
| `labels/` / `dataManager/` | "ignore" class flag (held-out species, unannotated) next to `class_available`; voxel-label map renderer (centre / ring / background / ignore) on the GPU from points |
| `networks/embeddingModel.py` (new) | `EmbeddingPretrainModel(BaseModel)`: forward_features → head; SupCon + bank + proxies + objectness; monitors (5.1) |
| `training/discriminative.py` | Generalise `sample_anchors` / `supcon_loss` to accept negative-only and ignore labels (shared by Gate 7, no behaviour change at defaults) |
| `training/helpers.py` | `_create_model` / `_prepare_data_if_needed` branches for the mode; `_is_embedding_checkpoint` transfer |
| `predict/embed.py`, `predict/reference_pick.py` (new) | `tomocpt embed`, reference-based picking (4.9) |
| `benchmarks/embed_probe.py` (new, from `ssl_probe.py`) | E1-E3, E5 |
| SSL v2 | Frozen: no further development, kept loadable (invariant 2). Delete the `v2-feat/gate5b-wip` plan. Mark `ssl.version=2` "experimental" in `docs/options.md` |
| SSL v1 | Unchanged (invariants 1/2). Optionally move `LossPretrain`'s global reads to arguments |
| Later | Retire the `ssl_sources` chunk format once no checkpoint workflow needs to rebuild it |

All new behaviour is opt-in, and the frozen tests stay untouched. Tests (TA first) follow the
gate style: the sampler's class balance, ignore masking (held-out species never appear as
anchors or negatives), paired-crop correspondence (± 0.5 voxel), embedding health on a tiny
phantom with many species, DDP gradient coverage, transfer equality, and
`tomocpt embed` tiling equivalence (overlap aggregation versus one large forward pass on a
synthetic volume).

---

## 7. Phases

| Phase | Content | Exit |
|---|---|---|
| P0: measure before building (about 1 GPU day, no training) | `embed_probe.py` E1/E2/E5 on existing checkpoints: boss run (supervised dense head over all 132 species, so this is the seen-species upper reference), random init | Tells whether a SwinUNETR decoder2 embedding separates species at all, how far the boss head generalises to CZII species it never saw, and how large the simulation-to-real gap is |
| P1: data | Species split JSON, ignore flag, instance sampler, paired crops, GPU voxel-label renderer; tests | Sampler tests pass; class histogram flat |
| P2: model and loss | `EmbeddingPretrainModel`, monitors, transfer; tiny phantom slow tests (many species, held-out kNN) | Losses below chance, no collapse, held-out kNN on phantoms above random init |
| P3: DS-10490 pre-training and E1-E3 | Full run plus ablations: proxies on/off, ring weight, decoder1 head, encoder FiLM, single 10.2 Å level | E1/E3 meet the acceptance bar (5.2) |
| P4: transfer | E4 (CZII low-label), E6 (boss) | Human acceptance (5.2) |
| P5 (optional) | Real-data adaptation term; more species by simulation (CryoETSim / polnet: new dependency, human decision); clustering mode | E5 gap closed |

---

### P0 results (12 Dec 2026)

`benchmarks/embed_probe.py`, output `benchmarks/out/embed_p0_20261212/`. References from 20 examples,
mean-centred contrastive head, thresholds from calibration runs. "Oracle" = embeddings painted from the truth.

| | DS-10490 (40 test runs, 103 species) | CZII (7 tomograms, 6 species) |
|---|---|---|
| Boss head: picking F1 / F4 | 0.224 / 0.334 | 0.338 / 0.487 |
| Random init: picking F1 | 0.003 | 0.008 |
| Oracle: picking F1 | 0.988 | 0.986 |
| Boss head: 5-NN accuracy at true centres | 0.47 (101 species at 6.8 A, chance 0.01) | 0.82 (chance 0.17) |

- The stride-2 grid does not limit picking, so the `decoder1` head ablation has low priority.
- Picking with 20 examples nearly equals the boss picker's own class head on the same runs and species
  (mean F4 0.334 against 0.350).
- The embedding transfers to real data and to an unseen species (apo-ferritin F1 0.50), but not to every one
  (beta-galactosidase 0.17, beta-amylase 0.03).
- 26 of the 103 species score below 0.05, 15 above 0.5. F1 rises with the number of training instances (Spearman
  0.30), which supports species-balanced sampling. Large, rare complexes are the weakest size group.
- In DS-10490 crops only about 8 % of the grid is background and 53 % is off-centre ring.

Held-out split (approved 12 Dec 2026): `experiments/configs/ds10490_heldout_species.json`
(`experiments/make_ds10490_heldout.py`), 32 species, families kept together. The boss head, which trained on all of
them, scores 0.252 on these 32 and 0.212 on the other 71: the held-out set is 1.19 times *easier*. The
acceptance rule (human, 12 Dec 2026, replaces "0.8 x" in Section 5) is therefore: held-out F1 at k = 20 at least
0.95 x the training-species F1, and above 0.25.

---

## 8. Decisions needed from the human

1. **Supervised pre-training is acceptable.** The new mode uses labels (simulated ground truth),
   as TomoTwin does. It is not self-supervised, so the "SSL" name and Gate 5's goal statement
   change.
2. **Held-out species list** and whether CZII species that overlap DS-10490 (thyroglobulin,
   80S ribosome) count as "seen".
3. **Scale policy for pre-training:** band levels with FiLM (recommended) versus TomoTwin's
   single fixed voxel size as the default.

Settled: no TomoTwin baseline run (10 Dec 2026). SSL v2 is not developed further and its weights are
not compared against (12 Dec 2026). New external libraries are approved for this work (12 Dec 2026).
Go-ahead to start given 12 Dec 2026; work is on `v2-feat/shape-embedding`.

## 9. Risks

- **Context leakage.** SwinUNETR's receptive field covers the whole 64³ crop, so a centre
  embedding can encode neighbours (crowding in DS-10490). Paired crops at different offsets
  are the counter-measure. Measure E1 against local crowding density.
- **Simulation-to-real gap.** DS-10490 noise, CTF and wedge may not match CZII. P0 measures it
  first.
- **Stride-2 embeddings for small species** (d_vox ≈ 10): ablate the decoder1 head.
- **Anchor memory at about 130 classes.** Per-channel peak extraction from the 15 Nov fix
  applies; the label renderer must stay per class or sparse.
- **Proxies can memorise train species** and hurt held-out E1. Keep them as an ablation, and
  drop them at transfer.
