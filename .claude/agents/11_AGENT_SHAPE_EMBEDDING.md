# 11_AGENT_SHAPE_EMBEDDING.md — Gate 11: supervised shape-embedding pre-training

Added 12 Dec 2026 by human request (go-ahead for `docs/pretraining_overhaul_plan.md`, which gives the
reasons). Branch `v2-feat/shape-embedding`. Existing SSL v2 weights are never a baseline (human, 12 Dec 2026).

A new training mode makes the L2-normalised embedding at position `v` describe the object centred at `v`.
Supervision = species identity over a broad corpus. Sub-gates: **11a** data and targets (this section is
complete), **11b** model, losses, transfer, **11c** runs and ablations.

## 11a. Data and targets

### Modules
- `tomocpt/defaultConfigs/embedding_config.py`: `EmbeddingPretrainConfig`. Not attached to `TrainConfig`
  before 11b, so nothing existing changes.
- `tomocpt/dataManager/instance_sampler.py`
  - `read_heldout(path, class_table) -> bool [C]`: JSON `{"heldout": [class numbers]}`; None = none held
    out; a number outside the class table raises `ValueError`.
  - `instance_index(stores, classes) -> int64 [K, 3]` rows `(store, point row, class)`: labelled points whose
    class is in the bool mask `classes`, available in that store entry, and centred inside the volume.
  - `class_draw_probabilities(counts, sampling, n, max_repeats) -> float64 [C]`: `species_uniform` (equal) or
    `sqrt` (proportional to the square root of the count); a class gets at most `max_repeats * count`
    of the `n` draws in expectation, the surplus goes to the other classes; 0 for a class without instances.
  - `draw_instance_crops(stores, index, probs, n, paired_p, seed, epoch, rank, world_size, size)
    -> int64 [m, 4]` crops `(store, z, y, x)`. Species by `probs`, then a uniform instance, then a corner
    with the instance at least `min(d / 2, size / 4)` inside the crop on every axis the volume allows. With
    probability `paired_p` the next crop holds the **same instance** at another offset, read from any store entry
    of the same tomogram where the class is available. Deterministic in `(seed, epoch, rank)`.
  - `InstanceCropSampler(CropSampler)`; `EmbeddingData(OnTheFlyData)`.
- `tomocpt/dataManager/gpu_augment.py`: `GpuAugment(..., render=True)`. `render=False` gives no
  `target_data`; the batch gets the transformed objects instead: `points` float32 `[P, 6]`
  `(b, z, y, x, class, d_vox)`, `segments` float32 `[M, 9]` `(b, z0, y0, x0, z1, y1, x1, class, d_vox)`.
  Elastic deformation is refused with `render=False` (it changes shapes). `render=True` is unchanged.
- `tomocpt/training/embedding_targets.py` (positions are working voxels of the crop, `(b, z, y, x)`)
  - `positive_anchors(points, n, usable, r_pos_frac, max_per_class, generator) -> (pos [N, 4], label [N])`:
    sub-voxel centres, moved uniformly within `max(1, r_pos_frac * d)` voxels (`generator=None`: not moved).
    `usable [B, C]` bool. Only centres at least `min(d / 2, n / 4)` inside the crop.
  - `negative_map(points, segments, excluded, n, stride, negative_mask) -> int8 [B, m, m, m]`:
    `IGNORE` 0, `RING` 1, `BACKGROUND` 2, `STRUCTURE` 3. With `r` the distance to an object and `R = d / 2`:
    within `0.5 R` of any particle `IGNORE`; `0.5 R .. 1.2 R` of a particle `RING`; within `R` of a
    filament, or in the negative mask, `STRUCTURE`; within `1.2 R` of any object of an **excluded** class
    (`excluded [B, C]`: held out, or not available) always `IGNORE`; else `BACKGROUND`.
  - `sample_negatives(neg_map, counts, stride, generator) -> (pos [N, 4], kind [N])`.
  - `sample_embeddings(emb_map, pos, n) -> [N, E]`: trilinear; grid voxel `i` is centred at `stride * i + (stride - 1) / 2`.

### Pass criteria
| Id | Criterion |
|---|---|
| G11-C1 | Held-out species never give a positive anchor or a drawn instance; no negative lies within 1.2 R of one |
| G11-C2 | Species-uniform draws are flat (chi-square) over classes with counts 5 .. 5000; the repeat cap holds |
| G11-C3 | Every crop contains its instance with the margin; crops stay inside the volume |
| G11-C4 | Paired crops hold the same physical instance, also across levels (± 0.5 voxel) |
| G11-C5 | Draws are deterministic per (seed, epoch, rank) and differ between epochs and ranks |
| G11-C6 | `render=False` points equal the documented affine map; the input volume equals that of `render=True` |
| G11-C7 | `negative_map` equals a brute-force evaluation of the rules above |
| G11-C8 | `sample_embeddings` returns a linear ramp exactly (± 1e-4) at sub-voxel positions |
| G11-C9 | `EmbeddingData` gives training and fixed validation batches from a tomogram store |

## 11b. Model, losses, monitors, transfer

### Mode and fields
`train.mode = embedding` (`TrainingModes.embedding`); needs `data_pipeline_version = 2`, `network.scale_conditioning =
true` and a tomogram store (`train.sampling = auto` resolves to `on_the_fly`), else `ValueError`. A picking run's
store is reused as it is. `augmentation.fourier_auto` applies as for pipeline-v2 picking. `train.embedding` =
`EmbeddingPretrainConfig`; no effect in the other modes. New fields: `embed_dim` 64, `temperature` 0.1, `bank_size` 256
(positives only), `bank_max_age` 2000, `ring_weight` 1.0, `proxy_weight` 0.5, `proxy_scale` 10, `objectness_weight` 1.0.

### `tomocpt/networks/embeddingModel.py`: `EmbeddingPretrainModel(BaseModel)`
- `model`: `ScaleConditionedSwinUNETR`, one output channel; `contrastive_head`: `DenseProjectionHead(fs, embed_dim)` on
  `decoder2` (the picker's name, so the transfer is a state-dict copy); `contrastive_bank`; `prototype_classifier`
  (`proxy_weight > 0`); buffer `heldout` bool `[C]` (from `embedding.heldout_species`, kept in the checkpoint).
- `embedding_losses(emb_map, logits, batch, generator=None, use_bank=True) -> dict` with `supcon`, `proxy`, `objectness`,
  `loss`, `chance`, `n_anchors`. `generator=None` is the validation draw (anchors at the centres).
  - SupCon: positives = `positive_anchors`; negatives (label -1) = `sample_negatives`; ring negatives weigh `ring_weight`
    in the denominator (0 removes them); the loss is the mean over **species** of the mean over their anchors.
  - Proxy: cosine-softmax of the positive anchors over the trained particle species; held-out species and the background are
    masked out (negatives must not form a cluster), so their rows get a zero gradient.
  - Objectness: the v2 picking loss on one channel, target = maximum over all trained available species. Voxels inside a
    held-out or unavailable particle do not count.
- Validation logs `val_loss`, the loss terms, `val_supcon_over_chance`, and at the epoch end `val_knn_trained`, `val_knn_heldout` (5-NN
  balanced accuracy over all species, neighbours from other tomograms only), `val_embed_std`, `val_embed_rank` (effective
  rank), `val_embed_cos` (mean off-diagonal cosine). A warning is logged when the mean cosine exceeds 0.95 or the rank is below 3.

### Shared code (defaults unchanged)
`supcon_loss(..., weights=None, per_class=False)`: `weights [N]` multiply the batch entries in the denominators;
`per_class` averages per label first.

### Transfer (`training/helpers.py`)
`fine_tune_from` an embedding checkpoint into a pipeline-v2 picker: backbone, decoder, `cond` and `out` (copied into
every channel) as for a one-channel source, and `contrastive_head` when the picker has one of the same size. Bank,
proxies and `heldout` are dropped. Differential LR as for every fine-tune. `fine_tune_from` in embedding mode accepts embedding
checkpoints only; `resume_from` resumes.

### Upsampling into `decoder2` (24 Dec 2026)
`network.SwinUNETR.decoder2_upsampling`: `transposed` (default, weights and output of the legacy network) or `interpolate`
(`networks/swinunetr.InterpolateUpsample`). The state-dict keys differ (`decoder2.transp_conv.conv` / `.proj`). A picker fine-tuned from an embedding
checkpoint must set the checkpoint's value, else `ValueError` (as for `feature_size`, nothing is adopted silently).

### Pass criteria
| Id | Criterion |
|---|---|
| G11-C10 | Default config: mode `picking`, existing behaviour unchanged (full fast suite); `supcon_loss` defaults bit-identical |
| G11-C11 | Every trainable parameter has a gradient after one step, also without any anchor (DDP) |
| G11-C12 | No loss term has a gradient inside a held-out object (embedding map and logits) |
| G11-C13 | A weight of 2 equals a duplicated negative, 0 a removed one; `per_class` equals the hand-computed mean |
| G11-C14 | Wrong setups are refused (v1, no scale conditioning, chunk storage, foreign `fine_tune_from`) |
| G11-C15 | Transfer: equal weights, equal `contrastive_head`, every picker channel = the objectness channel, differential LR |
| G11-C16 | `train()` runs end to end on a picking store, writes a checkpoint that reloads without the JSON file, and resumes |
| G11-C17 | (slow) shapes phantom: SupCon below chance, no collapse, held-out 5-NN above random init by 0.15 |

## Allowed write paths
The modules above, `tomocpt/defaultConfigs/train_config.py` (mode, `embedding`), `tomocpt/networks/baseModel.py` (`build_model`),
`tomocpt/training/{discriminative,helpers,run}.py`, `tomocpt/networks/swinunetr.py`, `tomocpt/defaultConfigs/{network_config,models/swinunetr_config}.py` (`decoder2_upsampling`), `docs/options.md` (generated), `tests/gate11/**`, `benchmarks/embed_probe.py`, `experiments/configs/ds10490_heldout_species.json`,
`docs/pretraining_overhaul_plan.md`, `TODO_v2.md`.
