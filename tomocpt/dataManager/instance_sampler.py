"""Instance-centred, species-balanced crops for shape-embedding pre-training (Gate 11a).

A draw picks a species (uniformly by default), one of its particles, then a 64^3 crop that holds the
particle at a random offset. A crop can be followed by a second crop of the same particle, read at another
offset and from any voxel size of the tomogram store where the species is available. Crops are then cut and
augmented by :class:`~tomocpt.dataManager.gpu_augment.GpuAugment` with ``render=False``.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np
import torch
from pytorch_lightning.utilities.rank_zero import rank_zero_info

from tomocpt.dataManager.otf import CropDescriptorDataset, CropSampler, OnTheFlyData, _rank_world, _seed_of
from tomocpt.dataManager.tomostore import TomogramStore, read_tomogram_store
from tomocpt.defaultConfigs.embedding_config import EmbeddingPretrainConfig

SAMPLINGS = ("species_uniform", "sqrt")


def read_heldout(path: Optional[Union[str, Path]], class_table: Sequence) -> np.ndarray:
    """bool ``[C]``: the class-table rows listed (by class number) in ``{"heldout": [...]}`` of ``path``."""
    numbers = [int(r.number) for r in class_table]
    if path is None:
        return np.zeros(len(numbers), dtype=bool)
    held = {int(c) for c in json.loads(Path(path).read_text())["heldout"]}
    unknown = sorted(held - set(numbers))
    if unknown:
        raise ValueError(f"{path}: held-out class numbers {unknown} are not in the class table")
    return np.array([n in held for n in numbers], dtype=bool)


def instance_index(stores: Sequence[TomogramStore], classes: np.ndarray) -> np.ndarray:
    """int64 ``[K, 3]`` rows ``(store, point row, class)``: every labelled particle of the classes in the bool
    mask ``classes`` that is available in its store entry and centred inside the volume."""
    parts = []
    for si, st in enumerate(stores):
        if not len(st.points):
            continue
        c = np.round(st.points[:, 3]).astype(np.int64)
        usable = np.asarray(classes, dtype=bool) & np.asarray(st.meta.class_available, dtype=bool)
        inside = np.all((st.points[:, :3] >= 0) & (st.points[:, :3] <= np.asarray(st.shape) - 1), axis=1)
        rows = np.flatnonzero(usable[c] & inside)
        parts.append(np.stack([np.full(len(rows), si, np.int64), rows, c[rows]], axis=1))
    return np.concatenate(parts) if parts else np.zeros((0, 3), np.int64)


def class_draw_probabilities(counts: np.ndarray, sampling: str, n: int, max_repeats: float) -> np.ndarray:
    """Probability of each class per draw: equal (``species_uniform``) or proportional to the square root of
    its count (``sqrt``), with at most ``max_repeats * count`` of the ``n`` draws expected per class. The
    surplus of capped classes is shared by the others. When every class is capped, the caps set the ratios."""
    if sampling not in SAMPLINGS:
        raise ValueError(f"train.embedding.sampling must be one of {SAMPLINGS}, got {sampling!r}")
    counts = np.asarray(counts, dtype=np.float64)
    w = (counts > 0).astype(np.float64) if sampling == "species_uniform" else np.sqrt(counts)
    if not w.any():
        return w
    cap = counts * float(max_repeats) / max(1, int(n))
    if cap.sum() <= 1.0:
        return cap / cap.sum()
    p, capped = np.zeros_like(w), np.zeros(len(w), dtype=bool)
    while True:
        free = ~capped
        p[free] = w[free] / w[free].sum() * (1.0 - cap[capped].sum())
        over = free & (p > cap)
        if not over.any():
            return p / p.sum()
        capped |= over
        p[capped] = cap[capped]


def _level_partners(stores: Sequence[TomogramStore]) -> List[np.ndarray]:
    """Per store entry, the entries that hold the same objects in the same order (the voxel sizes of one
    tomogram), itself included."""
    groups: dict = {}
    for si, st in enumerate(stores):
        key = (st.meta.dataset_id, st.meta.tomo_name, np.round(st.points[:, 3]).astype(np.int64).tobytes())
        groups.setdefault(key, []).append(si)
    out: List[np.ndarray] = [np.zeros(0, np.int64)] * len(stores)
    for members in groups.values():
        for si in members:
            out[si] = np.asarray(members, dtype=np.int64)
    return out


def draw_instance_crops(stores: Sequence[TomogramStore], index: np.ndarray, probs: np.ndarray, n: int,
                        paired_p: float, seed: int, epoch=0, rank: int = 0, world_size: int = 1,
                        size: int = 64, max_repeats: float = float("inf")) -> np.ndarray:
    """int64 ``[ceil(n / world_size), 4]`` crops ``(store, z, y, x)`` of one rank and epoch.

    Crops come in slots of two, so a pair is never split between batches of even size: with probability
    ``paired_p`` a slot shows one particle twice, else it shows two independent draws.
    A class that several datasets hold is drawn equally from each of them, within the cap of
    :func:`class_draw_probabilities` (``max_repeats``), so that a small dataset is not drowned by a large one."""
    m = int(math.ceil(int(n) / max(1, int(world_size))))
    if m <= 0 or not len(index):
        return np.zeros((0, 4), np.int64)
    rng = np.random.default_rng(_seed_of("embedding", seed, epoch, rank))
    order = np.argsort(index[:, 2], kind="stable")
    start = np.searchsorted(index[order, 2], np.arange(len(probs) + 1))
    partners = _level_partners(stores)
    dataset = np.array([st.meta.dataset_id for st in stores], dtype=np.int64)
    shared = {}  # class -> (its index rows per dataset, probability of each dataset)
    if len(np.unique(dataset)) > 1:
        for c in np.flatnonzero(np.asarray(probs) > 0).tolist():
            rows = order[start[c]:start[c + 1]]
            ids = dataset[index[rows, 0]]
            groups = [rows[ids == d] for d in np.unique(ids)]
            if len(groups) > 1:
                shared[c] = groups, class_draw_probabilities(np.array([len(g) for g in groups]), "species_uniform",
                                                             int(np.ceil(n * probs[c])), max_repeats)

    def particle():
        c = int(rng.choice(len(probs), p=probs))
        if c in shared:
            groups, p = shared[c]
            g = groups[int(rng.choice(len(groups), p=p))]
            return index[g[rng.integers(len(g))]]
        return index[order[rng.integers(start[c], start[c + 1])]]

    def crop(si: int, row: int):
        st = stores[si]
        p, d = st.points[row, :3].astype(np.float64), float(st.points[row, 4])
        margin = min(d / 2.0, size / 4.0)
        last = np.asarray(st.shape, dtype=np.int64) - size
        lo = np.clip(np.ceil(p - (size - 1 - margin)).astype(np.int64), 0, last)
        hi = np.clip(np.floor(p - margin).astype(np.int64), 0, last)
        return (si, *rng.integers(lo, np.maximum(lo, hi) + 1).tolist())

    out = []
    while len(out) < m:
        si, row, c = (int(v) for v in particle())
        out.append(crop(si, row))
        if rng.random() < paired_p:
            levels = [int(s) for s in partners[si] if stores[int(s)].meta.class_available[c]]
            out.append(crop(levels[rng.integers(len(levels))], row))
        else:
            si, row, _ = (int(v) for v in particle())
            out.append(crop(si, row))
    return np.asarray(out[:m], dtype=np.int64)


class InstanceCropSampler(CropSampler):
    """:class:`CropSampler` that draws with :func:`draw_instance_crops`."""

    def __init__(self, stores: Sequence[TomogramStore], index: np.ndarray, probs: np.ndarray, n: int,
                 paired_p: float, seed: int, size: int = 64, max_repeats: float = float("inf")):
        super().__init__(index=index, weights=probs, n=n, seed=seed, size=size)
        self.stores, self.paired_p, self.max_repeats = stores, float(paired_p), float(max_repeats)

    def crops(self) -> np.ndarray:
        rank, world = _rank_world()
        return draw_instance_crops(self.stores, self.index, self.weights, self.n, self.paired_p, self.seed,
                                   self.epoch, rank, world, self.size, self.max_repeats)


def without_elastic(augmentation):
    """``augmentation`` with elastic deformation off (it changes shapes) and blur as frequent as before."""
    we, wb = float(augmentation.elastic_weight), float(augmentation.blur_weight)
    if we <= 0:
        return augmentation
    p = float(augmentation.elastic_blur_p) * wb / (we + wb)
    return dataclasses.replace(augmentation, elastic_weight=0.0, elastic_blur_p=p)


class EmbeddingData(OnTheFlyData):
    """LightningDataModule of shape-embedding pre-training on a pipeline-v2 tomogram store.

    Batches hold ``input_data``, ``points`` / ``segments`` (the objects of every crop after augmentation),
    ``class_available``, ``class_d_vox``, ``apix_work``, ``dataset_id``, ``tomogram`` (an index, equal for every
    voxel size of a tomogram) and, with masks, ``negative_mask``.
    ``heldout`` is a bool mask over the class table. Validation crops are fixed and cover every species."""

    def __init__(self, data_dir, batch_size: int, workers_for_data: int, augmentation=None, scale_cfg=None,
                 embedding: Optional[EmbeddingPretrainConfig] = None, otf=None, pin_memory: bool = False,
                 prefetch_factor: Optional[int] = None):
        from tomocpt.defaultConfigs.train_config import AugmentationConfig

        augmentation = without_elastic(augmentation if augmentation is not None else AugmentationConfig())
        super().__init__(data_dir, True, batch_size, workers_for_data, augmentation=augmentation, scale_cfg=scale_cfg,
                         pin_memory=pin_memory, prefetch_factor=prefetch_factor, otf=otf)
        self.embedding = embedding if embedding is not None else EmbeddingPretrainConfig()

    def _setup_v2(self, layout: dict):
        from tomocpt.dataManager.gpu_augment import GpuAugment
        from tomocpt.labels.multiclass import FILAMENT, class_table_from_json

        if layout.get("storage") != "tomogram":
            raise ValueError(f"storage mismatch: {self.hparams.data_dir} holds chunk files, but shape-embedding "
                             "pre-training needs a tomogram store (train.sampling=on_the_fly)")
        cfg = self.embedding
        self.class_table = class_table_from_json(layout["class_table"])
        self.chunk_size = int(layout.get("chunk_size", 64))
        self.heldout = read_heldout(cfg.heldout_species, self.class_table)
        particle = np.array([str(getattr(r.kind, "value", r.kind)) != FILAMENT for r in self.class_table])
        self.stores_train = read_tomogram_store(self._get_split_dir("train"))
        self.stores_val = read_tomogram_store(self._get_split_dir("val"))
        if not self.stores_train:
            raise FileNotFoundError(f"No tomogram store in {self._get_split_dir('train')}")
        kw = dict(n_classes=len(self.class_table), augmentation=self.augmentation, chunk_size=self.chunk_size,
                  band_max=float(self.scale_cfg.band_max_vox), device=str(self.otf.device), render=False)
        self.gpu_train = GpuAugment(self.stores_train, train=True, zoom_aug_max=float(self.scale_cfg.zoom_aug_max), **kw)
        self.gpu_val = GpuAugment(self.stores_val, train=False, **kw)
        self.dataset_training = CropDescriptorDataset(self.stores_train, train=True)
        self.dataset_val = CropDescriptorDataset(self.stores_val, train=False)

        self.samples_per_epoch = int(self.otf.samples_per_epoch or 16384)
        self.train_index = instance_index(self.stores_train, particle & ~self.heldout)
        if not len(self.train_index):
            raise ValueError("No labelled training particle outside the held-out species")
        counts = np.bincount(self.train_index[:, 2], minlength=len(self.class_table))
        self.train_probs = class_draw_probabilities(counts, cfg.sampling, self.samples_per_epoch,
                                                    cfg.max_instance_repeats)
        self.val_crops = np.zeros((0, 4), np.int64)
        v_index = instance_index(self.stores_val, particle)
        if len(v_index):
            v_counts = np.bincount(v_index[:, 2], minlength=len(self.class_table))
            v_probs = class_draw_probabilities(v_counts, cfg.sampling, int(cfg.val_samples), cfg.max_instance_repeats)
            self.val_crops = draw_instance_crops(self.stores_val, v_index, v_probs, int(cfg.val_samples), 0.0,
                                                 int(self.otf.val_seed), epoch="val", size=self.chunk_size)
        used = self.train_probs[self.train_probs > 0]
        rank_zero_info(f"Shape-embedding data: {len(self.stores_train)} training / {len(self.stores_val)} validation "
                       f"store entries, {len(used)} training species ({int(self.heldout.sum())} held out), "
                       f"{self.samples_per_epoch} crops per epoch, {used.min() * self.samples_per_epoch:.0f} to "
                       f"{used.max() * self.samples_per_epoch:.0f} draws per species, {len(self.val_crops)} validation crops")

    def on_after_batch_transfer(self, batch, dataloader_idx: int):
        if not (isinstance(batch, dict) and "store_index" in batch):
            return batch
        stores = self.stores_train if bool(batch["otf_train"].reshape(-1)[0]) else self.stores_val
        names = sorted({(s.meta.dataset_id, s.meta.tomo_name) for s in stores})
        ids = [names.index((stores[i].meta.dataset_id, stores[i].meta.tomo_name)) for i in batch["store_index"].tolist()]
        out = super().on_after_batch_transfer(batch, dataloader_idx)
        out["tomogram"] = torch.tensor(ids, dtype=torch.int64, device=out["input_data"].device)
        return out

    def train_sampler(self) -> CropSampler:
        return InstanceCropSampler(self.stores_train, self.train_index, self.train_probs, self.samples_per_epoch,
                                   float(self.embedding.paired_crop_p), int(self.otf.seed), self.chunk_size,
                                   float(self.embedding.max_instance_repeats))
