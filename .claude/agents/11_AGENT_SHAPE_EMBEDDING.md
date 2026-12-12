# 11_AGENT_SHAPE_EMBEDDING.md — Gate 11: supervised shape-embedding pre-training

Added 12 Dec 2026 by human request (go-ahead for `docs/pretraining_overhaul_plan.md`, which gives the
reasons). Branch `v2-feat/shape-embedding`. Existing SSL v2 weights are never a baseline (human, 12 Dec 2026).

A new training mode makes the L2-normalised embedding at position `v` describe the object centred at `v`.
Supervision = species identity over a broad corpus. Sub-gates: **11a** data and targets (this section is
complete), **11b** model, losses, transfer (spec added before its tests), **11c** runs and ablations.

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

## Allowed write paths
The modules above, `tests/gate11/**`, `benchmarks/embed_probe.py`, `experiments/configs/ds10490_heldout_species.json`,
`docs/pretraining_overhaul_plan.md`, `TODO_v2.md`.
