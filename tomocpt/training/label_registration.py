"""Label registration (Gate 12, TODO 3b.1b): corrects a constant offset between a dataset's labels and its particles.

A coordinate file can sit off the particle centres by the same small vector everywhere (a different origin convention,
a bias of the tool that made the labels). Random flips reverse that vector, so the picker centres on the image, but
its targets are blurred by the offset. With ``train.label_registration`` the offset of each ``prepData`` dataset is
measured during training and added to the label points before the targets are drawn. Picks, the coordinate files and
the threshold calibration are never changed.

Measurement: a crop around a labelled particle is predicted twice, as it is and mirrored through its centre. An offset
that the network has learned from the labels has opposite signs in the two, so it cancels in their mean, which leaves
the position of the particle in the image. The offset is in A, (z, y, x), pooled over the species with equal weight.
"""
import contextlib
from typing import Dict, List, Optional, Sequence

import numpy as np
import pytorch_lightning as pl
import torch

from tomocpt.logger import get_logger

logger = get_logger()

MAX_PARTICLES = 384  # per dataset and update
MIN_PARTICLES = 20
MIN_SCORE = 0.15  # peaks below this are not used
MAX_SE_VOX = 0.25  # an estimate less certain than this (standard error, working voxels, worst axis) is not applied
WINDOW_FRAC = 0.5  # the peak is searched within this fraction of the class radius of the (corrected) label
UPDATE_EVERY = 2  # epochs between updates


def local_peaks(maps: torch.Tensor, centres: np.ndarray, radii: np.ndarray, min_score: float = MIN_SCORE) -> np.ndarray:
    """Sub-voxel peak of each map ``[N, D, H, W]`` within ``radii[i]`` voxels of ``centres[i]`` (z, y, x); NaN where the
    maximum there is below ``min_score`` or is not a local maximum of the map (the peak lies outside the window)."""
    maps = maps.detach().float().cpu().numpy()
    out = np.full((len(maps), 3), np.nan)
    for i, m in enumerate(maps):
        c, r = np.asarray(centres[i], np.float64), max(float(radii[i]), 1.5)
        lo = np.maximum(np.floor(c - r).astype(int), 1)
        hi = np.minimum(np.ceil(c + r).astype(int) + 1, np.array(m.shape) - 1)
        if (hi <= lo).any():
            continue
        zz = np.stack(np.meshgrid(*(np.arange(a, b) for a, b in zip(lo, hi)), indexing="ij"), -1)
        sub = np.where(((zz - c) ** 2).sum(-1) <= r * r, m[tuple(slice(a, b) for a, b in zip(lo, hi))], -np.inf)
        k = np.unravel_index(int(np.argmax(sub)), sub.shape)
        p, v = lo + np.array(k), float(sub[k])
        if not v >= min_score or m[tuple(slice(q - 1, q + 2) for q in p)].max() > v:
            continue
        frac = np.zeros(3)
        for a in range(3):  # parabola through the logarithm: exact for a Gaussian
            e = np.eye(3, dtype=int)[a]
            left, mid, right = (float(np.log(max(m[tuple(q)], 1e-6))) for q in (p - e, p, p + e))
            den = left - 2 * mid + right
            frac[a] = np.clip(0.5 * (left - right) / den, -0.5, 0.5) if den < 0 else 0.0
        out[i] = p + frac
    return out


def combine(offsets: np.ndarray, classes: np.ndarray) -> Optional[dict]:
    """``offsets [N, 3]``, one class per row -> ``{"offset", "se", "n"}``: the mean over the classes with at least 5 rows
    of each class median, with its standard error; ``None`` below ``MIN_PARTICLES`` usable rows."""
    med, var, n = [], [], 0
    for c in np.unique(classes):
        o = offsets[classes == c]
        if len(o) < 5:
            continue
        m = np.median(o, axis=0)
        sd = 1.4826 * np.median(np.abs(o - m), axis=0)
        med.append(m)
        var.append(1.57 * sd ** 2 / len(o))  # variance of a median
        n += len(o)
    if n < MIN_PARTICLES:
        return None
    return {"offset": np.mean(med, axis=0), "se": np.sqrt(np.sum(var, axis=0)) / len(med), "n": n}


def draw_particles(stores: Sequence, members: Sequence[int], particle_rows: Sequence[int], n: int, rng) -> List[tuple]:
    """Up to ``n`` labels ``(store index, point index)`` of the stores ``members``, shared equally between the species."""
    by_class: Dict[int, list] = {}
    for si in members:
        s = stores[si]
        for j, c in enumerate(s.points[:, 3].astype(int)):
            if c in particle_rows and s.meta.class_available[c]:
                by_class.setdefault(int(c), []).append((si, j))
    out, left = [], n
    for k, c in enumerate(sorted(by_class, key=lambda c: len(by_class[c]))):  # rare species first: their share passes on
        rows = by_class[c]
        take = min(len(rows), left // (len(by_class) - k))
        out += [rows[i] for i in rng.permutation(len(rows))[:take]]
        left -= take
    return out


@torch.no_grad()
def estimate_offsets(model, stores: Sequence, particle_rows: Sequence[int], shifts: Dict[int, np.ndarray], device,
                     seed: int = 0, batch_size: int = 8, max_particles: int = MAX_PARTICLES, autocast=None) -> Dict[int, dict]:
    """``{dataset_id: {"offset" (A, z y x, relative to the labels as stored), "se" (A), "se_vox", "n"}}``. ``shifts``: the
    corrections in use (A), which centre the search. A dataset with too few usable peaks is left out."""
    autocast = autocast or contextlib.nullcontext
    was_training = model.training
    model.eval()
    out = {}
    try:
        for ds in sorted({int(s.meta.dataset_id) for s in stores}):
            rng = np.random.default_rng((seed, ds))
            members = [i for i, s in enumerate(stores) if int(s.meta.dataset_id) == ds]
            drawn = draw_particles(stores, members, particle_rows, max_particles, rng)
            shift = np.asarray(shifts.get(ds, np.zeros(3)), np.float64)
            found, cls, apixes = [], [], []
            for b in range(0, len(drawn), batch_size):
                vols, centres, raw, radii, rows, apix = [], [], [], [], [], []
                for si, j in drawn[b:b + batch_size]:
                    s = stores[si]
                    n, a, p = s.chunk_size, float(s.meta.apix_work), s.points[j]
                    at = p[:3].astype(np.float64) + shift / a
                    corner = np.round(at).astype(int) - n // 2 + rng.integers(-8, 9, 3)
                    corner = np.clip(corner, 0, np.maximum(np.array(s.shape) - n, 0))
                    vols.append(torch.from_numpy(s.crop(corner, n)))
                    centres.append(at - corner)
                    raw.append(p[:3].astype(np.float64) - corner)
                    radii.append(WINDOW_FRAC * float(p[4]) / 2)
                    rows.append(int(p[3]))
                    apix.append(a)
                x = torch.stack(vols)[:, None].to(device)
                ap = torch.tensor(apix, dtype=torch.float32, device=device)[:, None]
                avail = torch.tensor([s_.meta.class_available for s_ in (stores[si] for si, _ in drawn[b:b + batch_size])],
                                     dtype=torch.bool, device=device)
                last, centres, radii = x.shape[-1] - 1, np.stack(centres), np.array(radii)
                with autocast():
                    maps = [model.predict_step(v, apix=ap, classes=avail) for v in (x, x.flip((2, 3, 4)))]
                i = torch.arange(len(rows), device=device)
                peak = local_peaks(maps[0][i, rows], centres, radii)
                mirrored = last - local_peaks(maps[1][i, rows], last - centres, radii)
                found.append(((peak + mirrored) / 2 - np.stack(raw)) * np.array(apix)[:, None])
                cls += rows
                apixes += apix
            if not found:
                continue
            found, cls = np.concatenate(found), np.array(cls)
            ok = np.isfinite(found).all(1)
            est = combine(found[ok], cls[ok])
            if est is not None:
                est["se_vox"] = est["se"] / float(np.median(apixes))
                out[ds] = est
    finally:
        model.train(was_training)
    return out


class LabelRegistration(pl.Callback):
    """Measures the offsets at the start of ``updates`` epochs (from ``start_epoch``, every ``UPDATE_EVERY``) on the
    training tomograms and passes them to the data module (training and validation targets). With weight averaging the
    averaged weights are used: they are in the model from validation until the first training batch."""

    def __init__(self, start_epoch: int = 4, updates: int = 3):
        if int(start_epoch) < 1 or int(updates) < 1:
            raise ValueError("train.label_registration_start_epoch and label_registration_updates must be at least 1")
        self.start_epoch, self.updates = int(start_epoch), int(updates)
        self.shifts: Dict[int, list] = {}
        self.history: List[dict] = []

    def on_fit_start(self, trainer, pl_module):
        if not hasattr(trainer.datamodule, "set_label_shifts"):
            raise ValueError("train.label_registration needs train.sampling=on_the_fly")
        trainer.datamodule.set_label_shifts(self.shifts)  # not zero when a run resumes

    def due(self, epoch: int) -> bool:
        k = epoch - self.start_epoch
        return k >= 0 and k % UPDATE_EVERY == 0 and k // UPDATE_EVERY < self.updates

    def on_train_epoch_start(self, trainer, pl_module):
        epoch = int(trainer.current_epoch)
        if not self.due(epoch):
            return
        result = None
        if trainer.is_global_zero:
            result = self._measure(trainer, pl_module, epoch)
        self.shifts, entry = trainer.strategy.broadcast((result or (self.shifts, None)), src=0)
        self.history.append(entry)
        trainer.datamodule.set_label_shifts(self.shifts)

    def _measure(self, trainer, pl_module, epoch):
        data = trainer.datamodule
        rows = [c for c, r in enumerate(data.class_table) if str(getattr(r.kind, "value", r.kind)) == "particle"]
        est = estimate_offsets(pl_module, data.stores_train, rows, {k: np.array(v) for k, v in self.shifts.items()},
                               pl_module.device, seed=epoch, autocast=trainer.precision_plugin.forward_context)
        shifts, entry = dict(self.shifts), {"epoch": epoch, "datasets": {}}
        for ds in sorted({int(s.meta.dataset_id) for s in data.stores_train}):
            e = est.get(ds)
            used = e is not None and float(np.max(e["se_vox"])) <= MAX_SE_VOX
            if used:
                shifts[ds] = [float(v) for v in e["offset"]]
            entry["datasets"][ds] = {"used": used, **({} if e is None else {
                "offset": [float(v) for v in e["offset"]], "se": [float(v) for v in e["se"]], "n": int(e["n"])})}
            if e is None:
                logger.info(f"Label registration, epoch {epoch}, dataset {ds}: too few clear peaks; correction unchanged")
            else:
                logger.info(f"Label registration, epoch {epoch}, dataset {ds}: particles sit at "
                            f"{np.round(e['offset'], 2).tolist()} +- {np.round(e['se'], 2).tolist()} A (z, y, x) from the "
                            f"labels, {e['n']} particles; {'applied to the targets' if used else 'too uncertain, not applied'}")
        return shifts, entry

    def state_dict(self) -> dict:
        return {"shifts": self.shifts, "history": self.history}

    def load_state_dict(self, state: dict) -> None:
        self.shifts = {int(k): list(v) for k, v in state.get("shifts", {}).items()}
        self.history = list(state.get("history", []))
