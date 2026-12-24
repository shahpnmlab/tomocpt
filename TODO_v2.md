# TomoCPT v2 — ordered to-do list (set up 1 Nov 2026)

Status keys: [ ] open, [~] in progress, [x] done. Order of work after Gate 7's CZII CV (human decision
4 Nov 2026): 3.2b (close Gate 7), 3a (ensembling in the package), 3b, 3c, then 4, 5, 6 (DS-10490, the
~130-class run), then 8. Commit after every finished item so
each state can be restored. Details live in `.claude/state/gate_status.json`
notes and the gate reports; this file is only the order of work.

## 1. Close Gate 6 (filaments)
- [x] 1.1 Test dispute + human ruling: slow C8/C9 train with `class_head=softmax`, k=0 (k=0 and
      0.25 both F1 1.00 on seeds 0, 1). `.claude/reports/gate_06_test_dispute.md`.
- [x] 1.2 Re-freeze `tests/gate6/test_g6_learning.py` (hashes in gate_status.json), rerun slow C8/C9: 2 passed (joint 1.00, mt 1.00, actin 0.92).
- [x] 1.3 README section for filaments (prepare_data inputs, infer outputs, settings).
- [x] 1.4 `read_filament_coords`: subtracts `rlnOrigin*`; RELION 5 centred coordinates rejected with a
      clear error (needs the tomogram size).
- [x] 1.5 (deferred, human decision 1 Nov; now item 3c.1) T6.5 filament benchmark on real data (microtubule): train DS-10490 subset + DS-10477,
      test DS-10477 held-out and DS-10513; centreline P/R/F1 (and F4). Smoke run works (1 Nov);
      full run needs a size decision (tiny: 17 min/epoch for 4 train tomograms).
- [x] 1.6 Gate 6 report + gate_status PASSED, tag `v2-gate-6-passed` (human acceptance).

## 2. Cheap CZII checks (no training; 5-fold CV models of 29 Oct)
- [x] 2.1 Out-of-fold F4 with cross-class suppression off: 0.631 -> 0.670.
- [x] 2.2 Smaller peak spacing (0.5 x d): 0.692; both: **0.737** (`experiments/czii_v2_results.md`).
- [x] 2.3 v2 defaults (human decision 1 Nov): `infer.peak_spacing_fraction = 0.5`, `infer.cross_class_nms
      = False`; v1 unchanged. Recalibrated OOF F4 **0.741** (`cv/ensemble_v2defaults.json`).

## 3. Gate 7 — discriminative loss (handoff: `HANDOFF_gate7.md`)
- [x] 3.1 TA tests (phantom with many similar-size species; CZII as yardstick).
- [~] 3.2 Implementation, slow tests (done), CZII CV comparison: focal 0.730 vs 0.741 (fails +0.02;
      thyroglobulin background FPs 937 -> 1282, recall equal; `benchmarks/out/czii_g7_focal/oof_analysis/`),
      contrastive 0.742 (`benchmarks/out/czii_g7_contrastive/oof_analysis/`: thyroglobulin FPs 937 -> 840,
      recall 210 -> 203); focal+contrastive (`both`) 0.737 (`benchmarks/out/czii_g7_both/oof_analysis/`: thyroglobulin FPs 822, recall 201; apo-ferritin and VLP up, beta-galactosidase and beta-amylase down). Exact-coordinate rescoring: baseline 0.741, focal 0.727, contrastive 0.729, both 0.737. All arms stopped early (see 3b.2).
- [x] 3.2b Close Gate 7 (human ruling 4 Nov 2026: failed as tested, re-judge after 3b; focal stays off by
      default; 3b uses the `both` flavour, baseline retrained with the same recipe): `both` result; OOF analysis of `both`; rescore all four arms against the exact
      STAR coordinates; final `gate_07_report.json` (all done 4 Nov); open: human ruling on Gate 7 (pass / fail / re-judge after
      3b) and on the focal default; tag if accepted. Pick the training flavour for 3b.
- [x] 3.2c Housekeeping after `both`: delete the baseline CV fold chunks
      (`benchmarks/out/czii_bench_20261029_2237/cv/fold*/chunks`, 5 x 8.1 GB; the Gate 7 arms link to
      them) and remove the worktree `../tomocpt-g6` (keep `../tomocpt-base`, the legacy reference).
- [x] 3.3 (done 14 Nov 2026: Gates 4c-4h rows, schedulefree extra, 4d exception) After Gate 7 closes: update the invariants in `CLAUDE.md` (human decision 3 Nov 2026), e.g.
      invariant 8 (dependency list, `schedulefree` if approved in 7) and Sections 6/7 for Gate 7.

## 3a. Built-in CV + ensembling in the package, opt-in (human decision 4 Nov 2026; first after Gate 7's CV)
Today: `train.cv_folds` / `train.cv_fold`, `tomocpt.predict.ensemble` and `infer.weights = <ensemble JSON>`
are in the package, but the fold loop, the OOF ensemble build and the CV summary live in
`experiments/run_cv.sh`.
- [x] 3a.1 Opt-in CV mode in `tomocpt train` (e.g. a flag that trains every fold of `train.cv_folds` in
      turn, reuses / shares chunks where the split allows, resumes skipped / finished folds), then builds
      the ensemble with OOF calibration and writes the CV summary (per-class OOF F4, Kaggle-style weights
      optional). Default off: `tomocpt train` unchanged (invariant 1). `run_cv.sh` becomes a thin wrapper.
- [x] 3a.2 Save the pooled OOF picks (and truths) with the ensemble so diagnostics (per-fold F4, FP
      breakdown, galleries; `benchmarks/out/czii_g7_focal/oof_analysis/`) need no re-prediction.
- [x] 3a.3 Peak-shape diagnostic in the CV / validation output (human request 4 Nov 2026): per class and
      arm, the mean predicted probability around true centres as a radial profile and as line profiles
      along x, y, z (z shows the missing wedge), overlaid on the target profile
      (0.5 narrow sigma 0.165 R + 0.5 wide sigma 0.33 R, cut at R); plus peak heights and FWHM of the
      narrow core. Question to answer: is the narrow central peak flattened by the soft focal value term
      and/or the softmax head? Compare baseline (Huber, softmax), focal, contrastive, both; and one
      sigmoid-head model as the reference without softmax competition.
      First look (4 Nov 2026, TS_69_2, `benchmarks/out/peak_shapes_TS_69_2/`): every model (softmax
      Huber / focal / contrastive, sigmoid Huber) reproduces only the wide Gaussian: peak height 0.3-0.9
      (target 1.0), FWHM 0.63-0.83 R in xy (target 0.53 R; wide component alone 0.78 R), z wider; the
      tails match. Not softmax- or focal-specific (focal peaks slightly higher, contrastive lower). Likely
      the MSE-type optimum under localisation noise (truncated labels, annotation noise, wedge) blurring a
      1-2.5 voxel core; to test with 3b.1 (exact coordinates) and 3b.3b (centroid weight, offset head).
      Also add a localisation metric to the CV summary: per class, mean / median distance of matched picks
      to the exact true centres (today only F4 is reported, which hides localisation at 0.5 R).
- [x] 3a.4 Bug (found 4 Nov 2026): in one Python process, loading a contrastive checkpoint
      (`train.discriminative.contrastive_weight > 0`) and then one without the head fails:
      `InferenceModel.load_from_checkpoint(strict=True)` -> missing `contrastive_head.*`,
      `contrastive_bank.*`. The earlier load's `train` settings leak via the global `mainConfig`
      (CLAUDE.md 1.10; the Gate 3c snapshot covers CLI runs only). Built-in CV / ensembling loads many
      checkpoints per process, so fix (build the model from the checkpoint's own config) and test this
      in 3a.
- [x] 3a.5 Tests (TA first), README section. Done (Gate 4c: spec `.claude/agents/04c_AGENT_CV_ROUTINE.md`,
      `tests/gate4c/`, report `gate_04c_report.json`); test dispute resolved (G4b-C5 re-frozen, no leaks). Gate 8's "built-in CV mode" (HANDOFF_gate8 step 8d) moves here.

## 3b. Train longer, exact coordinates (human decision 4 Nov 2026; after the Gate 7 `both` arm)
Plan: take the best training flavour of the Gate 7 CZII CV (baseline / focal / contrastive / both, judged
on OOF F4 against the exact STAR coordinates), add the sub-voxel fix, and train with a modern stopping /
LR recipe; expectation: clears +0.02 over 0.741 by training longer.
- [x] 3b.1 (Gate 4d, 4 Nov 2026: exact coordinates are the v2 default by human decision, no opt-in;
      gate6_c1 golden regenerated, only chunk points / batches changed; CZII data must be re-prepared) Sub-voxel coordinates: `labels/star.py:137` and `labels/mod.py:53` truncate to int
      (`astype(int)`, legacy): v2 coords CSV / points / targets are biased by -0.5 voxel per axis
      (mean 3D offset 0.94 voxel). Keep floats on the v2 path (v1 unchanged, invariant 1); regenerate
      affected v2 goldens with a ruling; fresh chunks. Rescoring the Gate 7 OOF picks against exact
      coordinates: baseline 0.741, focal 0.727, contrastive 0.729 (apo-ferritin most affected).
- [ ] 3b.1a IMOD coordinate convention (human to test separately, 4 Nov 2026): are IMOD voxel centres at
      integer or x.5 coordinates? Gate 4d uses IMOD and STAR coordinates as stored (no shift); STAR is the main input.
- [~] 3b.1b Annotation offset (finding 5 Nov 2026, open): on all 7 CZII tomograms and 6 classes, picks sit
      (-0.4, -0.45, -1.4) native voxels (x, y, z) from the exact labels (Gate 7 OOF and 3b pilots alike); synthetic
      blobs through the full predict path are recovered within 0.025 voxel, so the offset is in the labels. Random
      flips reverse any label offset, so the model centres on the image and the targets are blurred by +-offset.
      Human ruling: the fix must be general, not a CZII-specific shift. Undecided (dropping flips declined for now).
      3b pilots fold 0 (exact coords): schedule-free 0.771, RAdam+EMA 0.745 vs Gate 7 both 0.792 (weighted F4,
      2 tomograms; beta-galactosidase alone varies by +-0.05, so fold 0 cannot rank recipes).
      PARKED 14 Nov 2026 (human): oracle fold 0 with labels shifted onto the image (benchmarks/out/offset_oracle_20261114)
      gave higher, narrower peaks in every class (apo-ferritin centre 0.46 -> 0.69) and weighted F4 0.783 -> 0.818
      (single fold, noisy). General fix if needed later: per-dataset label registration for target rendering only.
- [x] 3b.2 (Gate 4e: `train.early_stop_min_delta`, `train.early_stop_patience`) Configurable early stopping: `train.early_stop_min_delta` (legacy 0.005, absolute) and
      patience; run with 1e-4 so the plateau LR halving and SWA (epoch 48 of 60) can act.
- [x] 3b.2a (Gate 4g: `train.lr_plateau_match_early_stop`, `train.lr_plateau_patience`; human decision 5 Nov 2026)
      LR plateau matched to early stopping. Evidence: in the 3b fold-0 pilots (schedule-free; RAdam + EMA, 59 epochs)
      the LR never left 4e-4: the relative 1e-4 threshold (about 1.5e-6) counts the slow 1e-5..3e-5 per-epoch gains
      as progress, early stopping's absolute 1e-4 does not. Replayed on the EMA curve the matched scheduler
      (1e-4, patience 5) halves at epochs 38, 46, 54 before stopping at 58.
- [x] 3b.2b (Gate 4h: `train.early_stop_rel_delta`; human decision 6 Nov 2026) Relative improvement threshold for
      early stopping and the matched LR plateau (`val_loss_smooth < best·(1−δ)`), so the recipe carries over to other
      loss scales. δ = 0.007 = 1e-4 / 0.0147 (CZII EMA floor); on the EMA curve: LR halves at 41, 48, stop 52, same
      epochs at ×100 and ×0.01.
- [x] 3b.3 (Gate 4e: `train.schedule_free`, extra `tomocpt[schedulefree]`, schedulefree 1.4.1 approved 4 Nov) Schedule-free optimiser as the alternative arm (moved here from item 7, human decision 4 Nov
      2026). Evidence: in all finished CZII CV folds the LR never left 4e-4 and SWA never started; early
      stopping fired at epochs 24-29 with the best epoch at or near the last in most folds
      (`EarlyStopping(min_delta=0.005)` is absolute, 30-50 % of the final `val_loss_smooth`;
      `ReduceLROnPlateau` uses a relative 1e-4 threshold; legacy `v2-gate-0-base`). Opt-in
      `RAdamScheduleFree` (`schedulefree` 1.4.1 on PyPI; check that it ships the RAdam variant; new
      dependency, pin needs human approval, invariant 8). Lightning: `optimizer.train()` / `.eval()`
      around training, validation, checkpoint saving and inference (the averaged weights are evaluated
      and saved); no LR scheduler; early stopping scale-free (relative, or slope of `val_loss_smooth`
      against its own noise) instead of absolute `min_delta`. Defaults keep RAdam + plateau +
      EarlyStopping (invariant 1); fine-tune differential LR groups kept.
- [x] 3b.3a (Gate 4f: `train.weight_averaging: ema | swa_plateau`; finding: legacy Lightning SWA never reaches a
      checkpoint under early stopping) Weight averaging without a fixed start epoch (human decision 4 Nov 2026). RAdam arm: EMA of
      the weights from step 0 (warm-up decay, e.g. `min(0.999, (1+t)/(10+t))`; validate and save the EMA
      weights), or SWA started by the scale-free plateau trigger (own callback on
      `torch.optim.swa_utils.AveragedModel`) instead of Lightning's fixed `swa_epoch_start` (0.8 x
      max_epochs). Schedule-free arm: no SWA/EMA (the method already averages). Verify first: (a) whether
      Lightning's `StochasticWeightAveraging` applies the averaged weights when early stopping fires before
      `max_epochs`, and which weights the best checkpoint holds. (Checked 4 Nov: SwinUNETR has only
      LayerNorm / InstanceNorm3d, so no `update_bn` is needed.) Legacy SWA callback stays the default (invariant 1).
- [x] 3b.3b (Gate 4f: `particles.core_weight/core_power`, `particles.offset_weight` + `infer.subvoxel_refine: offset`;
      correction 5 Nov: picks were already sub-voxel via the legacy log-quadratic fit, so (b) is that fit) Sharper peaks and sub-voxel localisation (human decisions 4 Nov 2026; after 3b.1, which may
      already help): the narrow core of the target is not learned (3a.3), and picks are integer voxel
      indices (`peak_local_max_torch`) [wrong: they are refined by a log-quadratic fit].
      (a) Centroid-weighted Huber: multiply the Section 1.5 value weight by `1 + core_weight * y^p` (or by
      the narrow component's share of y), so the few core voxels count; new field e.g.
      `train.particles.core_weight` = 0.0 (off, invariant 1). Check the Hessian term's weight alongside.
      (b) Sub-voxel peak refinement in `predict` (no training; the reference for (c)): weighted centroid
      or quadratic fit in a small window around each local maximum; opt-in field in `infer`.
      (c) Offset head: a small extra head predicting the sub-voxel offset (dz, dy, dx) from each voxel to
      its particle centre (CenterNet-style), L1 on voxels near labelled centres, class-agnostic (3
      channels) unless per-class proves necessary; zero-initialised (invariant 6), all parameters get a
      gradient every step when on and the module is not created when off (invariant 5); kept out of the
      class logits (invariant 7: `forward` still returns `(logits, hidden4)`; the offsets travel by a
      separate path, e.g. a `forward_offsets` method or the inference wrapper); saved in checkpoints and
      read by `predict` to shift each pick. Needs exact coordinates (3b.1) to have a target worth
      learning. New config fields (default off) and a gate-style spec + TA tests before code.
      Measure (a)-(c) with the 3a.3 peak-shape diagnostic, the localisation metric and OOF F4.
- [ ] 3b.4 Pilot on fold 0 (both recipes), then full CZII CV of the winner. A fair Gate 7 verdict needs the
      baseline (Huber, no contrastive) retrained with the same recipe as well.

## 3c. Filament mode: full training and evaluation (human decision 4 Nov 2026; after 3b; handoff: `HANDOFF_filaments.md`)
Filaments are less tested than particles (Gate 6 passed on synthetic data plus a smoke run only).
- [x] 3c.0 Tracing threshold calibration on validation centrelines, filament rows in the CV report (Gate 6b, 6 Nov 2026).
- [x] 3c.0b Driver recipe, fixed split, pictures, metric and tracing speed (Gate 6c, 6 Nov 2026).
- [x] 3c.1 T6.5 real-data benchmark (deferred item 1.5): DS-10490 `sample_1`-`sample_5` train, `sample_6`, `sample_7` validation (human decision 6 Nov 2026; DS-10477 optional check). Earlier text: train on DS-10490 subset + DS-10477, test
      DS-10477 held-out and DS-10513; centreline precision / recall / F1 (and F4); pick the run size first
      (tiny was 17 min/epoch for 4 train tomograms).
      Result (7 Nov 2026, `benchmarks/out/filaments_3c1_templates_20261107`, code `bd569f6`, stopped at epoch 44, best epoch 34, 4.9 h): microtubule F1 0.995 (20 of 20 traced); actin F1 0.617 (P 0.613, R 0.620; `sample_6` 0.760, `sample_7` 0.455). Scores are agreement with the template traces, on the tomograms that also picked the threshold. Actin is limited by the map, not the tracer: median probability along true centrelines 0.36 / 0.19 against a background 99.9th percentile near 0.46; a length filter gives at most +0.03 on `sample_6` and lowers `sample_7`. Actin validation loss rises after about epoch 32 while training loss keeps falling.
- [x] 3c.1b Actin signal: 20 training tomograms and one level (`--band_max_vox 37`): actin F1 0.617 -> 0.782 (`sample_7` 0.455 -> 0.662), microtubule 0.9995; walls fixed, membranes remain (HANDOFF_filaments 5b). Not tried: more training tomograms (DS-10490 beyond `sample_1`-`sample_7` shrinks the final-boss test split), 96^3 box or lower `band_max_vox`, training tube diameter nearer the 50 A mask than 70 A.
- [x] 3c.2 Same with the Gate 7 losses and membrane negative masks
      (`data/filaments/{10477,10490,10513}/masks/membrane/`), with the 3b recipe (exact coordinates,
      early stopping / schedule-free).
      Result (9 Nov 2026, `benchmarks/out/filaments_3c2_membrane_contrastive_20261108`, code `70fb99a`, contrastive 0.1, RAdam+EMA, 17.1 h): actin F1 0.782 -> 0.810 (P 0.846, R 0.780; `sample_7` 0.662 -> 0.714), microtubule 0.9995; false actin near membranes 19-27% -> 0%. Left: short isolated fragments (HANDOFF_filaments 5b).
- [x] 3c.3 Visual check of traced filaments (missed / false / broken traces) as for the CZII particles.
      Human verdict (9 Nov 2026, 3c.2 run): the short curved actin traces away from labelled actin are false positives, not
      unlabelled actin; misses are stretches of long filaments in bundles. Precision lever for later, not a label problem.

## 4. SSL v2 re-evaluation on CZII (Gate 5b parked)
- [ ] 4.1 kNN / linear probe of dense features on CZII particles; fine-tuning arms
      (`STEPS=ssl experiments/run_benchmarks.sh`, fresh `OUT`).

## 5. Scaling smoke test at ~130 classes
- [x] 5.1 (memory / step-time part moved into Gate 8a, 9 Nov 2026) Memory and step time with C≈134 (logits B×C×64³, per-class Hessian loop); softmax over
      particles only vs particles+filaments; with the 3b recipe and, if adopted, the offset head and
      centroid weight.
      Smoke run 14-15 Nov 2026 (`benchmarks/out/smoke_c134_20261114`, code ba639bb): C=134 (132 DS-10490 species + MT +
      actin), joint arm, softmax over all channels, 3c.2 recipe on v2-dev defaults, 6 train / 2 val runs, 3 epochs. Whole
      path works (prepare_data, otf training at 2 levels 6.8 / 10.5 A, calibration of 134 classes in 3 min, predict,
      tracing, evaluation). B=16 OOM in step 1: contrastive `_peak_mask` max_pool3d over [B,134,64^3] with 44 GB in use;
      B=4: 19 GB, ~0.85 s/step (50 min/epoch, 3388 steps), Swin checkpointing auto-off. Predict 51 s/tomogram, peak
      35.8 GB (too much for a 24 GB GPU). After 3 epochs: particle F4 mean 0.20 (51 of 119 classes 0), MT F1 0.88,
      actin F1 0.49 (not a quality result). Open: memory of the contrastive anchors and of predict at large C;
      softmax over particles only (needs a new field + spec).
      Fixed 15 Nov 2026 (v2-fix/large-c-memory): automatic Hessian loss checkpointing when its saved activations
      exceed 40 % of the GPU (B=16 C=134: OOM -> 22 GB, 3.0-3.5 s/step), per-channel anchor peaks, in-place map
      division in predict (29.8 -> 17.0 GB). Particles-only softmax: spec `.claude/agents/03e_AGENT_SOFTMAX_SCOPE.md`
      (approved 15 Nov 2026). Implemented on v2-feat/softmax-scope: `train.particles.softmax_scope: all | particles`
      (default `all`), tests `tests/gate3e/`. Open: DS-10490 comparison run `all` vs `particles` (spec 6).
      Done 20 Nov 2026 (`benchmarks/out/softmax_scope_20261115/`): particle F4 tie (cross-calibrated 0.280 `particles`
      vs 0.277 `all`), filaments train faster, 80S and GroEL better; human choice `particles` for the boss run.
      Merged into `v2-dev` with gpu-augment-ports / boss-recipe (21 Nov 2026).

## 6. DS-10490 "final boss" (only after 3–5)
- Prep done: points `data/filaments/10490_points/coords/`, diameters
  `experiments/configs/ds10490_species.csv`, config `experiments/configs/ds10490_train.yaml`.
- [x] Gate 9 recipe options (17 Nov 2026, v2-feat/boss-recipe, spec `.claude/agents/09_AGENT_BOSS_RECIPE.md`,
  tests `tests/gate9/`): `train.lr_warmup_steps`, `train.discriminative.contrastive_warmup_steps`,
  `train.discriminative.bank_max_age`, `train.repeat_factor_max`; all off by default. Merged into `v2-dev`
  (1c7ad8d, 21 Nov 2026). Values for the run: warmups 1024 steps, bank age 5000, repeat factor t 1.0 cap 10.
- [x] Gate 9b prototype (18 Nov 2026, v2-feat/embed-head, spec `.claude/agents/09b_AGENT_EMBED_HEAD.md`,
  tests `tests/gate9b/`): embedding CE (`train.discriminative.embed_ce_weight`, option 3) and prototype
  residual head (`prototype_head`, option 2), both off. Open: run `experiments/run_embed_head_ablation.sh`
  (4 arms, fine-tunes from the softmax_scope `all` checkpoint) and decide.
  Done 21 Nov 2026 (fine-tunes from the `particles` checkpoint, `benchmarks/out/embed_head_20261120/`): all arms tie
  cross-calibrated (control 0.278, lambda 0.5 0.272, option 3 0.279, options 3+2 0.279); human choice options 3+2 on
  for the boss run. Merged into `v2-dev` (5bc7f03).
- [x] Warm-start fix (22 Nov 2026, v2-fix/warm-start-sampling, merged 95343c2): a fine-tune lost the run's resolved
  `sampling` and Fourier switches to the source checkpoint's (slow G4_C9 failed); test `tests/gate8/test_g8_warm_start_sampling.py`.
- [x] Tomogram name-match fix (22 Nov 2026, v2-fix/tomo-name-match): `labels/helpers.py` found tomogram files with the
  substring glob `*{name}*`, so `sample_25`'s coordinates went to `sample_257.mrc` and 27 tomograms whose name is a
  prefix of another (DS-10490 sample_1..27) lost their particle labels (no wrong labels: they kept only the filament
  classes annotated). Earlier DS-10490 runs lost sample_1 and sample_2 (2 of 20 train; both arms alike). Now
  `find_tomogram_file`: exact stem, else a unique whole-token match, ambiguity raises. Test `tests/gate2/test_fix_tomo_name_match.py`.
  First boss run aborted at epoch 4 (`benchmarks/out/boss_20261122/run_aborted_namebug/`).
- [ ] Boss run (launched 22 Nov 2026 02:56, code 95343c2, `experiments/run_boss_ds10490.sh`, out
  `benchmarks/out/boss_20261122/run/`; split `benchmarks/out/boss_20261122/split.json`: 239 train, 20 val, 40 test).
  Open: finish training; predict + score the 40 test runs with validation-calibrated thresholds.
- [ ] Stop writing dense label MRCs in `prepare_data` for pipeline v2 (human decision 22 Nov 2026): the boss run's
  `training_data/dataset_1_class_all/class_all/labels/` took 50 GB for 259 tomograms, while on-the-fly training
  draws targets from `points.npy` / `filaments.npy` in the tomogram store. Write them only when asked for, as a
  diagnostic option (opt-in config field). First confirm no v2 path (store build, calibration, views, scoring)
  reads them; pipeline v1 still needs its label MRCs (invariant 1).

## 7. Schedule-free optimiser
- Moved into item 3b.3 (human decision 4 Nov 2026).

## 8. Gate 8 — performance (human decision 9 Nov 2026: next, before 4–6, which are deferred; single-GPU box first)
- [x] 8.1 Codebase scan + spec `.claude/agents/08_AGENT_PERFORMANCE.md` (handoff: `HANDOFF_gate8.md`), 9 Nov 2026;
      draft for human review (open questions in spec Section 12). Synthetic scoping numbers: Swin checkpointing
      off 1.20x at B=16 (12.9 -> 25.9 GB); batched Hessian 3.4x at C=134 (no gain at C<=6); CPU augmentation
      1.3-2.2 s/sample at C=134; whole-model torch.compile did not finish a first step in 15 min.
- [x] 8.1b Human answers to the spec's open questions (9 Nov 2026, spec Section 12): order 8a, 8b, 8e.1, 8c,
      8e.2, 8f; E0 default flips allowed; one CZII CV for all of 8c (|dF4| <= 0.01, class <= 0.03); fixed
      seeded random validation set; float16 volumes, float32 targets; `[gpu]` extra in principle; speed
      report-only; TODO 5.1 memory part in 8a. INVIOLABLE: all work on `v2-feat/perf`
      (`../tomocpt-perf`); nothing committed to `v2-dev` until everything works to spec.
- [x] 8.2a (9 Nov 2026, v2-feat/perf) 8a harness + baseline: `benchmarks/perf/`, `benchmarks/perf/BASELINE_20261109.md`. CZII step
      1.22 s, filaments 1.10 s (match production); C=134 B=16 5.6 / 7.3 s; predict 159 s per CZII tomogram, 2.3x faster with
      `infer.accumulate_device=cuda` (auto falls back to CPU after the first tomogram; 8e.1); calibration NMS 83 s, tracing 53 s.
- [x] 8.2 Implementation on `v2-feat/perf` (own worktree), training first; goldens regenerated per
      change after equivalence tests against the old code. Merge into `v2-dev` only at the end, with the
      human's go-ahead.
      Done 14 Nov 2026: merged into `v2-dev` (58aaff1), tag `v2-gate-8-passed`; report `.claude/reports/gate_08_report.json`.
- [x] 8.3 (16 Nov 2026, `v2-feat/gpu-augment-ports`, merged into `v2-dev` 15e8f5e, 21 Nov 2026) GPU ports of the Fourier degradation (`torch.fft`,
      equal to the CPU function on the same draws) and of the optional intensity transforms; `gpu_augment._UNPORTED`
      is empty, so `augment_device=auto` picks cuda whatever is enabled. Human decision 16 Nov 2026: Fourier
      degradation on by default for pipeline-v2 picking (`train.augmentation.fourier_auto=True`); v1, SSL and the
      optional intensity transforms unchanged (off). Test disputes: `.claude/reports/gate_08_test_dispute.md`.

## 10. Gate 10 — option levels and user documentation (human request 22 Nov 2026)
- [x] 10.1 `tomocpt init --level basic|advanced|diagnostic`, option registry
      (`configManager/option_levels.py`), help text on the 40 unannotated fields, `docs/options.md`
      (generated, staleness test), `docs/tuning.md`, `docs/examples/` (6 scenarios). Branch
      `v2-feat/config-levels`, spec `.claude/agents/10_AGENT_CONFIG_LEVELS.md`, tests `tests/gate10/`,
      report `.claude/reports/gate_10_report.json`.
- [ ] 10.2 Human review: the diagnostic list and the internal fields (report), and the test dispute on
      the `cli_slim` help scan (`.claude/reports/gate_10_test_dispute.md`).

## 11. Gate 11 — supervised shape-embedding pre-training (go-ahead 12 Dec 2026)
Plan `docs/pretraining_overhaul_plan.md`, spec `.claude/agents/11_AGENT_SHAPE_EMBEDDING.md`, branch `v2-feat/shape-embedding`.
- [x] P0 embedding probe on the boss checkpoint (12 Dec 2026, `benchmarks/out/embed_p0_20261212/`; results in the plan).
- [x] 11a data and targets (12 Dec 2026): balanced instance crops, anchors, negatives, held-out species; tests `tests/gate11/`.
- [x] Human approval (12 Dec 2026): held-out species `experiments/configs/ds10490_heldout_species.json`; acceptance = held-out
  F1 (k = 20) at least 0.95 x the training-species F1 and above 0.25 (the boss head's F1 on the same 32 species).
- [x] 11b model, losses, collapse monitors, transfer into the picker (12 Dec 2026); report `.claude/reports/gate_11_report.json`.
- [ ] 11c DS-10490 pre-training: first run 12-13 Dec 2026 (`experiments/run_embed_ds10490.sh`, output
  `benchmarks/out/embed_ds10490_20261212/`, 60 epochs) **missed the pass mark**: held-out F1 0.112 (needs > 0.25), ratio to the
  training species 0.74 (needs 0.95). Results in the plan, Section 5.3. False picks analysed (wrong species on DS-10490, background
  on CZII). E4 first seed (`benchmarks/embed_finetune.py`): +0.04 F-beta over scratch with 2 training
  tomograms, about 20 % fewer false picks (plan, Section 5.4). Seeds 0-2 (14 Dec): 0.619 -> 0.706 on the two test
  tomograms, positive in every seed. Embedding-head arms, seed 0: no clear effect
  (0.627 scratch, 0.700 pre-trained). Open: 1 and all training tomograms, then ablations.
- [ ] 11d hard negatives (human go-ahead 14 Dec 2026): `train.embedding.hard_negative_pool` (default 1 = random draws, as before).
  With 16, half of the ring / background / structure negatives are the candidates closest to a species centroid of the memory
  bank; the species of a touching object do not count. Other species need no mining: the bank holds them all. Comparison queued:
  `experiments/run_embed_ablation.sh`, control against pool 16, 20 epochs each, `benchmarks/out/embed_hard_20261214/`.
  Result (15 Dec 2026, plan 5.5): no gain (held-out F1 0.106 control, 0.085 hard; CZII F4 0.402 vs 0.352). Code removed 15 Dec 2026
  (human: options that do not work are taken out).
- [ ] 11e per-species heatmaps (human go-ahead 15 Dec 2026): `train.embedding.species_heatmap_weight` (default 0 = off, one
  output channel as before). When on, the network gets one softmax channel per class-table row after the objectness channel,
  trained with the v2 picking loss on the trained species; held-out and filament channels never enter the softmax, held-out
  objects are masked as in the objectness loss. Only channel 0 moves into a picker. Comparison queued after the label-registration
  runs: 20 epochs, weight 1, `benchmarks/out/embed_heat_20261215/`, against the 11d control.
  Result (16 Dec 2026, plan 5.6): no gain (held-out F1 0.106 vs 0.115 control, CZII F4 0.395 vs 0.426, training 2.8x
  slower). Code removed 16 Dec 2026; it is in commit 90fa034.
- [ ] 11f two-step probe (human go-ahead 15 Dec 2026; the product is off-the-shelf weights, so picking unseen species without
  training is the test that matters): `benchmarks/embed_probe.py --two_step`. Objectness peaks (channel 0) find particles,
  the nearest k = 20 reference embedding names them, a per-species cosine threshold rejects. Reports, per species, the share
  found, the naming accuracy of the found ones and the F1, for held-out and training species. Queued after 11e on the 60-epoch,
  20-epoch control and heatmap checkpoints.
  Result (16 Dec 2026, plan 5.6): on DS-10490 both steps are weak; naming is the weaker. Objectness finds 0.55 of each
  species' particles (macro; 0.31 of all particles), and the found ones are named right 0.16 (held-out) / 0.23-0.28
  (training). On CZII naming is good (0.65-0.85) and finding is weak (0.17-0.25).
- [ ] 11g whitening and interpolated upsampling (human go-ahead 24 Dec 2026; plan 5.9), branch `v2-feat/eigen-select`. Whitened reference
  picking: CZII F1 0.242 -> 0.286 (`head`), 0.238 -> 0.292 (`decoder2`), 7 of 7 tomograms; DS-10490 held-out 0.138 -> 0.140. Open: a 20-epoch
  pre-training with `decoder2_upsampling=interpolate` against the 5.8 run (`experiments/run_embed_ablation.sh`, about 6 h), judged on whitened features.
  Merged 24 Dec 2026 (59f89d8). **Plan followed to merge into `v2-feat/shape-embedding`:**
  1. Conditions: fast suite without new failures; the default probe reproduces the plan 5.9 numbers on CZII and DS-10490; human review of
     the diff, above all the four files under `tomocpt/` (default = legacy network).
  2. `v2-feat/shape-embedding` has not moved since the branch point (9c37a08): check with `git rev-list --count v2-feat/eigen-select..v2-feat/shape-embedding`
     (must be 0; otherwise merge it into `v2-feat/eigen-select` first and repeat step 1).
  3. `git switch v2-feat/shape-embedding && git merge --no-ff v2-feat/eigen-select` (one merge commit, so the change can be reverted as a whole).
  4. After the merge: `pytest tests/gate11 tests/gate10 tests/gate3 -m "not slow"` and `pytest tests/gate11 -m slow`.
  5. Push `v2-feat/shape-embedding`; delete `v2-feat/eigen-select`. `v2-dev` and `main` are not touched.
  Not a condition: the pre-training run. The option is off by default; if the run shows no gain, the option and the recipe line are removed.
- [ ] 11h. Joint DS-10490 + CZII shape-embedding pre-training, up to 100 epochs with early stopping (human request 24 Dec 2026).
  Data: `experiments/prepare_embed_joint.py` (CZII TS_73_6, TS_86_3, TS_99_9; the ribosome and thyroglobulin share the DS-10490
  classes 5 and 103, four new classes 133-136). A species held by several datasets is drawn equally from each
  (`draw_instance_crops`). Early stopping: smoothed validation loss on the 20 DS-10490 validation tomograms, 0.7 % relative,
  patience 10. Run: `benchmarks/out/embed_joint_20261224/` (`decoder2_upsampling=interpolate`, `feature_size` 48).
  Compare with `denoised_fs48` (F1, whitened): CZII on the 4 held-out tomograms at k = 5: `head` 0.232, `dec2` 0.229
  (`baseline_czii4/`); DS-10490 held-out species at k = 20: 0.140 and 0.142. The 20-epoch run of 11g was stopped in epoch 0 for this one,
  so the effect of the upsampling alone is not measured.
  Fine-tuning queued behind it (human request 24 Dec 2026), `finetune/queue.sh`: CZII pickers (`benchmarks/embed_finetune.py`, 2 training + 1
  validation tomogram out of TS_73_6, TS_86_3, TS_99_9, tested on the other four), 3 seeds each, from the joint pre-training, from
  `denoised_fs48`, and from scratch. The joint pre-training has also seen the validation tomogram; the test tomograms are unseen by all.
