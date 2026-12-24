"""Shape-embedding probe (docs/pretraining_overhaul_plan.md, Sections 5.2 and 7): E1/E3 reference
picking, E2 species organisation and E5 CZII, on dense stride-2 embedding maps. No training.

Arms (``--arms``):

* ``model``: the checkpoint (``--ckpt``), a pipeline-v2 picker with a contrastive head or a shape-embedding
  pre-training checkpoint (Gate 11);
* ``random``: the same architecture with untrained weights;
* ``oracle``: embeddings painted from the ground truth (one random unit vector per species, a Gaussian
  around each centre). It checks the coordinate chain and gives the ceiling of stride-2 localisation.

Features: ``head`` (contrastive head, plain cosine), ``head_c`` and ``dec2_c`` (head and ``decoder2``
output after subtraction of the mean embedding of the reference tomograms), ``head_w`` and ``dec2_w`` (centred, then
whitened with the covariance of the reference tomograms; the recommended ones for picking, plan 5.9). Default:
``head_c`` (comparable with earlier reports), ``head_w``, ``dec2_w``.

Protocol. Runs are split into reference, calibration and test runs (disjoint). For a species, the
reference is the median embedding of ``k`` random centres of the reference runs (``--draws`` draws).
The cosine map of every calibration and test run gives local maxima; the F1- (or F4-) optimal threshold
of the calibration runs is applied to the test runs. ``f1_oracle_thr`` uses the best test threshold.
A peak matches within half a particle radius, one to one, as in the picker benchmarks.

Usage (from the repository root)::

    python benchmarks/embed_probe.py --ckpt <picker.ckpt> --dataset ds10490 [--n_ref 10 --n_cal 10 --n_test 20]
    python benchmarks/embed_probe.py --ckpt <picker.ckpt> --dataset czii
    python benchmarks/embed_probe.py --ckpt <picker.ckpt> --dataset ds10490 --n_ref 1 --n_cal 1 --n_test 1 --arms oracle

``--heldout <json>`` (``{"heldout": [class numbers]}``) adds the means over held-out and over training species.

Output: ``<out>/report.json`` and ``report.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from benchmarks.common import _device, _log, isolated_main_config, save_json  # noqa: E402
from benchmarks.ssl_common import Embedder  # noqa: E402
from benchmarks.ssl_probe import DEFAULT_DIAMETERS, DEFAULT_NAMES, parse_classes  # noqa: E402

PATCH = 64
MAX_PEAKS = 12000  # strongest local maxima kept per cosine map
FEATURES = ("head", "head_c", "dec2_c", "head_w", "dec2_w")
DEFAULT_FEATURES = "head_c,head_w,dec2_w"
SHRINK = 0.1           # whitening: share of the mean eigenvalue added to every eigenvalue
CHUNK = 1 << 21        # voxels per matrix product


class Species(NamedTuple):
    number: int
    name: str
    diameter_ang: float


class Run(NamedTuple):
    name: str
    path: Path
    coords: Dict[int, np.ndarray]  # species number -> [N, 3] zyx, native voxels


class Centring(NamedTuple):
    """``x -> unit(x - mean)``, with ``white`` also ``-> unit(white x)``, for embeddings ``[E]`` (fitted on reference runs)."""
    mean: torch.Tensor
    white: Optional[torch.Tensor] = None  # [E, E]

    def rows(self, x: torch.Tensor) -> torch.Tensor:
        """Embeddings ``[N, E]``."""
        return self.whiten(F.normalize(x - self.mean, dim=1))

    def whiten(self, x: torch.Tensor) -> torch.Tensor:
        """Already centred embeddings ``[N, E]``."""
        return x if self.white is None else F.normalize(x @ self.white, dim=1)

    def reference(self, x: torch.Tensor) -> torch.Tensor:
        """Reference embedding ``[E]`` of the examples ``[k, E]``: the median of the centred examples, then whitened."""
        q = F.normalize(F.normalize(x - self.mean, dim=1).median(dim=0).values, dim=0)
        return self.whiten(q[None])[0]

    def map(self, m: torch.Tensor) -> torch.Tensor:
        """A float map ``[E, d, h, w]``."""
        m = m - self.mean[:, None, None, None]
        m /= m.norm(dim=0, keepdim=True).clamp_min(1e-6)
        if self.white is not None:
            flat = m.view(m.shape[0], -1)
            for s in range(0, flat.shape[1], CHUNK):
                x = self.white @ flat[:, s:s + CHUNK]
                flat[:, s:s + CHUNK] = x / x.norm(dim=0, keepdim=True).clamp_min(1e-6)
        return m


def whitening_matrix(maps: Sequence[torch.Tensor], mean: torch.Tensor) -> torch.Tensor:
    """``V diag(1 / sqrt(l + SHRINK mean(l))) V^T`` ``[E, E]`` of the covariance ``V diag(l) V^T`` of the centred, renormalised
    embeddings over all voxels of ``maps``."""
    e, dev = len(mean), mean.device
    n, s1, s2 = 0, torch.zeros(e, dtype=torch.float64, device=dev), torch.zeros(e, e, dtype=torch.float64, device=dev)
    for m in maps:
        flat = m.flatten(1)
        for s in range(0, flat.shape[1], CHUNK):
            x = flat[:, s:s + CHUNK].to(dev).float() - mean[:, None]
            x /= x.norm(dim=0, keepdim=True).clamp_min(1e-6)
            n += x.shape[1]
            s1 += x.sum(1, dtype=torch.float64)
            s2 += (x @ x.T).double()
    lam, v = torch.linalg.eigh(s2 / n - torch.outer(s1, s1) / n ** 2)
    lam = lam.clamp_min(0)
    return ((v * (lam + SHRINK * lam.mean()).rsqrt()) @ v.T).float()


class LevelMap(NamedTuple):
    apix: float
    scale: np.ndarray   # working = native * scale + offset (zyx), padding included in offset
    offset: np.ndarray
    maps: Dict[str, torch.Tensor]  # feature ("head", "dec2") -> [E, d, h, w] float16 CPU, unit length
    peaks: Optional[Tuple[np.ndarray, np.ndarray]] = None  # objectness peaks (zyx working, score), strongest first


# --------------------------------------------------------------------------------------
# networks
# --------------------------------------------------------------------------------------

class PickerEmbedder(Embedder):
    """``decoder2`` and contrastive-head features of a picker (trained or untrained weights)."""

    def __init__(self, ckpt: Path, device: torch.device, untrained: bool = False, seed: int = 0,
                 objectness: bool = False):
        from tomocpt.networks.embeddingModel import EmbeddingPretrainModel
        from tomocpt.networks.inference import InferenceModel

        with isolated_main_config():
            raw = torch.load(str(ckpt), map_location="cpu", weights_only=False)["hyper_parameters"]
            cls = EmbeddingPretrainModel if raw["config"].train.mode == "embedding" else InferenceModel
            if untrained:
                torch.manual_seed(seed)
                m = cls(lr=1e-3, config=raw["config"], constants_dict=raw.get("constants_dict"))
            else:
                m = cls.load_from_checkpoint(str(ckpt), map_location="cpu", strict=True)
        if m.contrastive_head is None:
            raise ValueError(f"{ckpt} has no contrastive head")
        self.device = device
        self.model = SimpleNamespace(model=m.model.to(device).eval(), dense_head=m.contrastive_head.to(device).eval())
        self.objectness = bool(objectness) and raw["config"].train.mode == "embedding"

    @torch.no_grad()
    def features(self, x: torch.Tensor, apix: float) -> Dict[str, torch.Tensor]:
        """With ``objectness`` (shape-embedding checkpoints) also the sigmoid of output channel 0, full resolution."""
        if not self.objectness:
            return super().features(x, apix)
        net = self.model.model
        logits, _, dec2 = net.forward_features(x, apix=torch.full((x.shape[0], 1), float(apix), device=x.device))
        return {"decoder2": dec2, "dense_head": self.model.dense_head(dec2), "objectness": torch.sigmoid(logits[:, :1].float())}


def working_volume(path: Path, apix_work: float, device) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Tomogram as ``predict`` reads it (normalise, Fourier resample, pad), padded to even axes so that
    every patch lies on the stride-2 grid; plus the native -> working coordinate map."""
    from tomocpt.dataManager.preprocessing import load_mrc, symmetrize_and_pad
    from tomocpt.dataManager.scaling import coordinate_map, read_apix, resample_volume, working_shape
    from tomocpt.predict.helpers import fpad_to_zyx

    apix_native = read_apix(path)
    x = torch.from_numpy(load_mrc(str(path), normalize=True)).to(device).float()
    native = tuple(int(s) for s in x.shape)
    shape = working_shape(native, apix_native, apix_work)
    if tuple(shape) != native:
        x = resample_volume(x, shape, "fourier")
    scale, offset = coordinate_map(native, shape, "fourier")
    x, padding = symmetrize_and_pad(x.float(), PATCH)
    before = np.array([p[0] for p in np.asarray(fpad_to_zyx(padding)).reshape(3, 2)], dtype=np.float64)
    odd = [int(s) % 2 for s in x.shape]
    if any(odd):
        x = F.pad(x[None, None], (0, odd[2], 0, odd[1], 0, odd[0]), mode="replicate")[0, 0]
    return x, scale, offset + before


@torch.inference_mode()
def embed_volume(emb: Embedder, vol: torch.Tensor, apix: float, overlap: int = 32, batch: int = 16):
    """Hann-weighted mean of the unit embeddings of overlapping 64^3 patches, renormalised."""
    from tomocpt.predict.multiclass import _hann_window, grid_locations

    hann = _hann_window(PATCH // 2).to(vol.device)
    hann_full = _hann_window(PATCH).to(vol.device)
    locs = grid_locations(tuple(vol.shape), PATCH, overlap)[:, :3]
    half = tuple(int(s) // 2 for s in vol.shape)
    acc: Dict[str, torch.Tensor] = {}
    obj = wsum = None
    for s in range(0, len(locs), batch):
        chunk = locs[s:s + batch].tolist()
        x = torch.stack([vol[i:i + PATCH, j:j + PATCH, k:k + PATCH] for i, j, k in chunk])[:, None]
        with torch.autocast(vol.device.type, dtype=torch.bfloat16, enabled=vol.device.type == "cuda"):
            out = emb.features(x, apix)
        for src, dst in (("dense_head", "head"), ("decoder2", "dec2")):
            f = F.normalize(out[src].float(), dim=1)
            if dst not in acc:
                acc[dst] = torch.zeros((f.shape[1],) + half, device=vol.device)
            for e, (i, j, k) in zip(f, chunk):
                i, j, k = i // 2, j // 2, k // 2
                acc[dst][:, i:i + PATCH // 2, j:j + PATCH // 2, k:k + PATCH // 2] += e * hann
        if "objectness" in out:
            if obj is None:
                obj, wsum = torch.zeros(vol.shape, device=vol.device), torch.zeros(vol.shape, device=vol.device)
            for o, (i, j, k) in zip(out["objectness"][:, 0].float(), chunk):
                obj[i:i + PATCH, j:j + PATCH, k:k + PATCH] += o * hann_full
                wsum[i:i + PATCH, j:j + PATCH, k:k + PATCH] += hann_full
    res = {n: a.div_(a.norm(dim=0, keepdim=True).clamp_min(1e-6)).half().cpu() for n, a in acc.items()}
    if obj is not None:
        res["objectness"] = obj / wsum.clamp_min(1e-6)  # full resolution, on the device; turned into peaks at once
    return res


def oracle_maps(shape, centres: Dict[int, np.ndarray], d_vox: Dict[int, float], dim: int = 64, seed: int = 0):
    """Ground-truth embeddings on the stride-2 grid: ``w * v_species + sqrt(1 - w^2) * v_background`` with
    ``w = exp(-r^2 / 2 sigma^2)``, ``sigma = R / 2``, of the centre with the largest ``w``."""
    half = tuple(int(s) // 2 for s in shape)
    best = np.zeros(half, np.float32)
    label = np.zeros(half, np.int64)
    for c, pts in centres.items():
        sigma = d_vox[c] / 4.0
        reach = int(np.ceil(1.5 * sigma)) + 1
        for p in pts:
            g = (p - 0.5) / 2.0
            lo = np.maximum(np.round(g).astype(int) - reach, 0)
            hi = np.minimum(np.round(g).astype(int) + reach + 1, half)
            if np.any(hi <= lo):
                continue
            ax = [(2.0 * np.arange(a, b) + 0.5 - q) ** 2 for a, b, q in zip(lo, hi, p)]
            w = np.exp(-(ax[0][:, None, None] + ax[1][None, :, None] + ax[2][None, None, :]) / (2 * sigma ** 2))
            box = tuple(slice(a, b) for a, b in zip(lo, hi))
            m = w > best[box]
            best[box][m] = w[m]
            label[box][m] = c
    rng = torch.Generator().manual_seed(seed)
    vecs = F.normalize(torch.randn(max(centres, default=0) + 2, dim, generator=rng), dim=1)
    w = torch.from_numpy(best)
    e = vecs[torch.from_numpy(label)] * w[..., None] + vecs[-1] * (1 - w ** 2).clamp_min(0).sqrt()[..., None]
    e = F.normalize(e, dim=-1).permute(3, 0, 1, 2).contiguous().half()
    return {"head": e}


# --------------------------------------------------------------------------------------
# reading embeddings and peaks
# --------------------------------------------------------------------------------------

def sample_at(m: torch.Tensor, pts: np.ndarray, device) -> torch.Tensor:
    """Trilinear, renormalised embeddings ``[N, E]`` at working coordinates ``pts`` (zyx)."""
    size = torch.tensor(m.shape[1:], device=device, dtype=torch.float32) * 2
    grid = (torch.as_tensor(pts, dtype=torch.float32, device=device) + 0.5) / size * 2 - 1
    e = F.grid_sample(m.to(device).float()[None], grid.flip(-1).reshape(1, 1, 1, -1, 3), mode="bilinear",
                      padding_mode="border", align_corners=False)
    return F.normalize(e[0, :, 0, 0].T, dim=1)


def find_peaks(cos: torch.Tensor, d_vox: float, stride: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """``(zyx working coordinates, scores)``, strongest first: maxima of a cube window (half-width 0.8 x the
    picker's minimum spacing of one radius), with a parabola fit per axis. ``stride``: working voxels per map voxel."""
    w = max(1, int(round(0.8 * d_vox / (2.0 * stride))))
    pooled = cos[None, None]
    for a in range(3):  # separable
        k = [1, 1, 1]
        pad = [0, 0, 0]
        k[a], pad[a] = 2 * w + 1, w
        pooled = F.max_pool3d(pooled, k, stride=1, padding=pad)
    idx = (cos == pooled[0, 0]).nonzero()
    val = cos[idx[:, 0], idx[:, 1], idx[:, 2]]
    val, order = torch.topk(val, min(MAX_PEAKS, len(val)))
    idx = idx[order]
    shift = torch.zeros(len(idx), 3, device=cos.device)
    for a in range(3):
        n = cos.shape[a]
        lo, hi = idx.clone(), idx.clone()
        lo[:, a] = (lo[:, a] - 1).clamp_min(0)
        hi[:, a] = (hi[:, a] + 1).clamp_max(n - 1)
        fl, fh = cos[lo[:, 0], lo[:, 1], lo[:, 2]], cos[hi[:, 0], hi[:, 1], hi[:, 2]]
        den = fl - 2 * val + fh
        inside = (idx[:, a] > 0) & (idx[:, a] < n - 1) & (den < -1e-8)
        shift[:, a] = torch.where(inside, 0.5 * (fl - fh) / den.clamp_max(-1e-8), shift[:, a]).clamp(-0.5, 0.5)
    return ((idx + shift) * stride + (stride - 1) / 2).cpu().numpy().astype(np.float64), val.float().cpu().numpy()


def true_positive_flags(pred: np.ndarray, truth: np.ndarray, radius: float) -> np.ndarray:
    """Greedy one-to-one matching in score order (``pred`` strongest first): every prediction takes the
    nearest free centre within ``radius``. A prefix of the flags is the matching at a higher threshold."""
    tp = np.zeros(len(pred), bool)
    if not len(pred) or not len(truth):
        return tp
    pairs = cKDTree(pred).sparse_distance_matrix(cKDTree(truth), radius, output_type="ndarray")
    used = np.zeros(len(truth), bool)
    for n in np.lexsort((pairs["v"], pairs["i"])):
        i, j = pairs["i"][n], pairs["j"][n]
        if not tp[i] and not used[j]:
            tp[i] = used[j] = True
    return tp


def fbeta(tp, n_pred, n_true: int, beta: float):
    b2 = beta ** 2
    return (1 + b2) * tp / np.maximum(n_pred + b2 * n_true, 1e-9)


def best_threshold(scores: np.ndarray, tp: np.ndarray, n_true: int, beta: float) -> Tuple[float, float]:
    """``(threshold, F-beta)`` that maximises F-beta over pooled scored peaks."""
    if not len(scores) or n_true == 0:
        return float("inf"), 0.0
    order = np.argsort(-scores, kind="stable")
    f = fbeta(np.cumsum(tp[order]), np.arange(1, len(order) + 1), n_true, beta)
    last = np.r_[np.diff(scores[order]) != 0, True]  # a threshold cannot split ties
    i = int(np.argmax(np.where(last, f, -1)))
    return float(scores[order][i]), float(f[i])


# --------------------------------------------------------------------------------------
# E1 / E3 / E5: reference picking
# --------------------------------------------------------------------------------------

class Probe:
    def __init__(self, species: Sequence[Species], runs: Dict[str, Run], levels: Sequence, device, seed: int,
                 ks: Sequence[int], draws: int, per_run_cap: int = 200):
        self.species, self.runs, self.levels = list(species), runs, levels
        self.level_of = {species[i].number: li for li, lv in enumerate(levels) for i in lv.assigned if i < len(species)}
        self.device, self.seed, self.ks, self.draws, self.cap = device, seed, list(ks), draws, per_run_cap
        self.cache: Dict[str, List[LevelMap]] = {}
        self.centres: Dict[str, Dict[str, Dict[int, np.ndarray]]] = {}  # feature -> run -> species -> [n, E]
        self._white: Dict = {}  # (feature, level, reference runs) -> whitening matrix

    def embed(self, arm: str, emb, names: Sequence[str]) -> None:
        self.cache, self.centres, self._white = {}, {}, {}
        for n, name in enumerate(names):
            t0 = time.time()
            run, maps = self.runs[name], []
            for lv in self.levels:
                vol, scale, offset = working_volume(run.path, lv.apix_work, self.device)
                if arm == "oracle":
                    d = {s.number: s.diameter_ang / lv.apix_work for s in self.species}
                    pts = {c: p * scale + offset for c, p in run.coords.items() if self.level_of.get(c) is not None}
                    m = oracle_maps(vol.shape, pts, d, seed=self.seed)
                else:
                    m = embed_volume(emb, vol, lv.apix_work)
                peaks = None
                if "objectness" in m:
                    d_min = min(self.species[i].diameter_ang for i in lv.assigned if i < len(self.species)) / lv.apix_work
                    peaks = find_peaks(m.pop("objectness"), d_min, stride=1)
                maps.append(LevelMap(lv.apix_work, scale, offset, m, peaks))
                del vol
            self.cache[name] = maps
            rng = np.random.default_rng([self.seed, n])
            for li, lm in enumerate(maps):
                mine = [(c, p) for c, p in run.coords.items() if self.level_of.get(c) == li and len(p)]
                mine = [(c, p[rng.permutation(len(p))[:self.cap]]) for c, p in mine]
                if not mine:
                    continue
                pts = np.concatenate([p for _, p in mine]) * lm.scale + lm.offset
                splits = np.cumsum([len(p) for _, p in mine])[:-1]
                for feat, m in lm.maps.items():
                    parts = np.split(sample_at(m, pts, self.device).cpu().numpy(), splits)
                    self.centres.setdefault(feat, {}).setdefault(name, {}).update({c: e for (c, _), e in zip(mine, parts)})
            _log(f"{arm}: embedded {name} ({n + 1}/{len(names)}) in {time.time() - t0:.1f} s")

    def _mean_embedding(self, base: str, li: int, refs: Sequence[str]) -> torch.Tensor:
        return torch.stack([self.cache[r][li].maps[base].to(self.device).float().mean(dim=(1, 2, 3))
                            for r in refs]).mean(0)

    def centring(self, feat: str, li: int, refs: Sequence[str]) -> Optional[Centring]:
        """The transform of ``feat`` at level ``li``, fitted on the runs ``refs`` only; None for a plain feature."""
        base, _, kind = feat.partition("_")
        if not kind:
            return None
        mean = self._mean_embedding(base, li, refs)
        if kind == "c":
            return Centring(mean)
        key = (base, li, tuple(refs))
        if key not in self._white:
            self._white[key] = whitening_matrix([self.cache[r][li].maps[base] for r in refs], mean)
        return Centring(mean, self._white[key])

    def features(self) -> List[str]:
        have = next(iter(self.cache.values()))[0].maps
        if len(have) == 1:  # painted (oracle) maps: the ceiling needs the plain feature only
            return ["head"]
        return [f for f in FEATURES if f.split("_")[0] in have]

    def picking(self, feat: str, splits: Sequence[Tuple[Sequence[str], Sequence[str], Sequence[str]]]) -> Dict:
        """Pooled test scores per species and k over ``(reference, calibration, test)`` splits."""
        base = feat.split("_")[0]
        test: Dict = {}   # (species, k, draw) -> list over runs of (score, tp, kept at f1 thr, kept at f4 thr)
        for si, (refs, cal, tests) in enumerate(splits):
            rng = np.random.default_rng([self.seed, 1000 + si])
            means = [self.centring(feat, li, refs) for li in range(len(self.levels))]
            queries: List[List[Tuple[Tuple[int, int, int], torch.Tensor]]] = [[] for _ in self.levels]
            for s in self.species:
                li = self.level_of[s.number]
                pool = [self.centres[base][r][s.number] for r in refs if s.number in self.centres[base].get(r, {})]
                pool = np.concatenate(pool) if pool else np.zeros((0, 1), np.float32)
                for k in self.ks:
                    if len(pool) < k:
                        continue
                    for d in range(self.draws):
                        e = torch.from_numpy(pool[rng.choice(len(pool), k, replace=False)]).to(self.device).float()
                        q = F.normalize(e.median(dim=0).values, dim=0) if means[li] is None else means[li].reference(e)
                        queries[li].append(((s.number, k, d), q))
            found: Dict = {}
            for name in list(cal) + list(tests):
                t0 = time.time()
                for li, qs in enumerate(queries):
                    if qs:
                        self._peaks(name, li, base, means[li], qs, found)
                _log(f"  {feat} split {si + 1}/{len(splits)}: {name} {time.time() - t0:.1f} s")
            for key in {k[0] for k in found}:
                pooled = [found[(key, r)] for r in cal]
                sc, tp = np.concatenate([a for a, _, _ in pooled]), np.concatenate([b for _, b, _ in pooled])
                n_true = sum(n for _, _, n in pooled)
                if n_true == 0:  # no threshold can be calibrated: the species is not scored
                    continue
                thr = {b: best_threshold(sc, tp, n_true, b)[0] for b in (1.0, 4.0)}
                for r in tests:
                    a, b, n = found[(key, r)]
                    test.setdefault(key, []).append((a, b, n, a >= thr[1.0], a >= thr[4.0]))
        out: Dict = {}
        for (c, k, d), rows in test.items():
            n_true = sum(r[2] for r in rows)
            if n_true == 0:
                continue
            res = {"n_true": int(n_true)}
            for tag, col, beta in (("f1", 3, 1.0), ("f4", 4, 4.0)):
                tp = sum(int(r[1][r[col]].sum()) for r in rows)
                n_pred = sum(int(r[col].sum()) for r in rows)
                res[tag] = float(fbeta(tp, n_pred, n_true, beta))
                if tag == "f1":
                    res["precision"], res["recall"] = tp / max(n_pred, 1), tp / n_true
            res["f1_oracle_thr"] = best_threshold(np.concatenate([r[0] for r in rows]),
                                                  np.concatenate([r[1] for r in rows]), n_true, 1.0)[1]
            out.setdefault(c, {}).setdefault(k, []).append(res)
        return {c: {k: {m: float(np.mean([r[m] for r in rs])) for m in rs[0]} for k, rs in ks.items()}
                for c, ks in out.items()}

    @torch.inference_mode()
    def _peaks(self, name, li, base, mean, queries, found) -> None:
        lm, run = self.cache[name][li], self.runs[name]
        m = lm.maps[base].to(self.device).float()
        if mean is not None:
            m = mean.map(m)
        shape, flat = m.shape[1:], m.flatten(1)
        diam = {s.number: s.diameter_ang for s in self.species}
        truth = {}
        for s in range(0, len(queries), 32):
            part = queries[s:s + 32]
            cos = (torch.stack([q for _, q in part]) @ flat).reshape(len(part), *shape)
            for (key, _), cm in zip(part, cos):
                c, d_vox = key[0], diam[key[0]] / lm.apix
                if c not in truth:
                    truth[c] = run.coords.get(c, np.zeros((0, 3))) * lm.scale + lm.offset
                xyz, score = find_peaks(cm, d_vox)
                found[(key, name)] = (score, true_positive_flags(xyz, truth[c], 0.5 * d_vox / 2.0), len(truth[c]))

    # ----------------------------------------------------------------------------------
    # Two-step picking: objectness peaks find particles, the embedding names them
    # ----------------------------------------------------------------------------------

    def _match_species(self, name: str, li: int, xyz: np.ndarray) -> Tuple[np.ndarray, Dict[int, int]]:
        """``(species matched by each peak or -1, true count per species)`` at level ``li``: one to one per species,
        within half a radius, in peak order (strongest first)."""
        lm, run = self.cache[name][li], self.runs[name]
        matched, n_true = np.full(len(xyz), -1, np.int64), {}
        for s in self.species:
            if self.level_of.get(s.number) != li:
                continue
            truth = run.coords.get(s.number, np.zeros((0, 3))) * lm.scale + lm.offset
            n_true[s.number] = len(truth)
            d = s.diameter_ang / lm.apix
            tp = true_positive_flags(xyz, truth, 0.5 * d / 2.0) & (matched < 0)
            matched[tp] = s.number
        return matched, n_true

    @torch.inference_mode()
    def two_step(self, feat: str, splits, k: int = 20) -> Dict:
        """Per species (means over the reference draws): ``find_recall`` (share of its particles hit by an objectness
        peak above the class-agnostic threshold, F1-calibrated on the calibration runs over all species),
        ``name_acc`` (share of those hits whose nearest reference among the level's species is the right one),
        and ``f1``, ``precision``, ``recall`` of the picks (objectness peak above threshold, named as the species,
        cosine above the species' F1 threshold of the calibration runs). Also the class-agnostic ``find`` summary."""
        base = feat.split("_")[0]
        per: Dict[int, Dict[str, List[float]]] = {}
        agnostic = []
        for si, (refs, cal, tests) in enumerate(splits):
            rng = np.random.default_rng([self.seed, 2000 + si])
            means = [self.centring(feat, li, refs) for li in range(len(self.levels))]
            for li, lv in enumerate(self.levels):
                names = [s.number for s in self.species if self.level_of.get(s.number) == li]
                pools = {}
                for c in names:
                    pool = [self.centres[base][r][c] for r in refs if c in self.centres[base].get(r, {})]
                    if pool and sum(len(p) for p in pool) >= k:
                        pools[c] = np.concatenate(pool)
                if not pools:
                    continue
                order = sorted(pools)
                rows = {}  # run -> (obj score, matched species, cos [draws, P, S])
                for name in list(cal) + list(tests):
                    lm = self.cache[name][li]
                    xyz, score = lm.peaks
                    matched, n_true = self._match_species(name, li, xyz)
                    m = lm.maps[base]
                    z = sample_at(m, xyz, self.device) if len(xyz) else torch.zeros(0, m.shape[0], device=self.device)
                    if means[li] is not None:
                        z = means[li].rows(z)
                    rows[name] = (score, matched, n_true, z)
                # class-agnostic objectness threshold from the calibration runs (all species of the level)
                sc = np.concatenate([rows[r][0] for r in cal])
                tp = np.concatenate([rows[r][1] >= 0 for r in cal])
                t_obj = best_threshold(sc, tp, sum(sum(rows[r][2].values()) for r in cal), 1.0)[0]
                for r in tests:
                    s_, m_, n_, _ = rows[r]
                    keep = s_ >= t_obj
                    agnostic.append((int((m_[keep] >= 0).sum()), int(keep.sum()), sum(n_.values()), int((m_ >= 0).sum())))
                for d in range(self.draws):
                    q = []
                    for c in order:
                        e = torch.from_numpy(pools[c][rng.choice(len(pools[c]), k, replace=False)]).to(self.device).float()
                        q.append(F.normalize(e.median(dim=0).values, dim=0) if means[li] is None else means[li].reference(e))
                    q = torch.stack(q)
                    named = {}
                    for name, (s_, m_, n_, z) in rows.items():
                        cos = z @ q.T
                        best, arg = cos.max(1) if len(z) else (torch.zeros(0), torch.zeros(0, dtype=torch.long))
                        named[name] = (np.asarray(order)[arg.cpu().numpy()], best.float().cpu().numpy())
                    for c in order:
                        def picks(r):
                            s_, m_, n_, _ = rows[r]
                            lab, cs = named[r]
                            sel = (s_ >= t_obj) & (lab == c)
                            return cs[sel], m_[sel] == c, n_.get(c, 0)
                        cal_rows = [picks(r) for r in cal]
                        n_cal = sum(n for _, _, n in cal_rows)
                        thr = best_threshold(np.concatenate([a for a, _, _ in cal_rows]), np.concatenate([b for _, b, _ in cal_rows]),
                                             n_cal, 1.0)[0] if n_cal else float("inf")
                        n_true = sum(rows[r][2].get(c, 0) for r in tests)
                        if n_true == 0:
                            continue
                        found = sum(int(((rows[r][0] >= t_obj) & (rows[r][1] == c)).sum()) for r in tests)
                        right = sum(int(((rows[r][0] >= t_obj) & (rows[r][1] == c) & (named[r][0] == c)).sum()) for r in tests)
                        test_rows = [picks(r) for r in tests]
                        tp_ = sum(int(b[a >= thr].sum()) for a, b, _ in test_rows)
                        n_pred = sum(int((a >= thr).sum()) for a, _, _ in test_rows)
                        res = per.setdefault(c, {})
                        for key, v in (("find_recall", found / n_true), ("name_acc", right / found if found else float("nan")),
                                       ("f1", float(fbeta(tp_, n_pred, n_true, 1.0))), ("precision", tp_ / max(n_pred, 1)),
                                       ("recall", tp_ / n_true), ("n_true", n_true)):
                            res.setdefault(key, []).append(v)
        out = {c: {k_: float(np.nanmean(v)) if not all(np.isnan(v)) else float("nan") for k_, v in r.items()} for c, r in per.items()}
        hit, kept, n_all, hit_all = (sum(a[i] for a in agnostic) for i in range(4))
        find = {"precision": hit / max(kept, 1), "recall": hit / max(n_all, 1), "recall_all_peaks": hit_all / max(n_all, 1)}
        return {"per_species": out, "find": find}

    # ----------------------------------------------------------------------------------
    # E2: species organisation at the true centres, within one level
    # ----------------------------------------------------------------------------------

    def organisation(self, feat: str, folds: Sequence[Tuple[Sequence[str], Sequence[str]]], cap: int = 50) -> Dict:
        from sklearn.cluster import KMeans
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import adjusted_mutual_info_score

        base = feat.split("_")[0]
        rng = np.random.default_rng([self.seed, 7])
        levels = []
        for li in range(len(self.levels)):
            nums = [s.number for s in self.species if self.level_of[s.number] == li]
            hits = {"knn": {}, "linear": {}}
            amis, ranks, coss = [], [], []
            for train, test in folds:
                def gather(names):
                    xs, ys = [], []
                    for c in nums:
                        e = [self.centres[base][r][c] for r in names if c in self.centres[base].get(r, {})]
                        if e:
                            e = np.concatenate(e)
                            e = e[rng.permutation(len(e))[:cap]]
                            xs.append(e)
                            ys.append(np.full(len(e), c))
                    return (np.concatenate(xs), np.concatenate(ys)) if xs else (np.zeros((0, 1)), np.zeros(0, int))

                xa, ya = gather(train)
                xb, yb = gather(test)
                keep = np.isin(yb, [c for c in np.unique(ya) if (ya == c).sum() >= 5])
                xa, ya = xa[np.isin(ya, yb[keep])], ya[np.isin(ya, yb[keep])]
                xb, yb = xb[keep], yb[keep]
                if len(np.unique(ya)) < 2:
                    continue
                centring = self.centring(feat, li, train)
                if centring is not None:
                    mu = centring.mean.cpu().numpy()
                    xa, xb = (x - mu for x in (xa, xb))
                    xa, xb = (x / np.linalg.norm(x, axis=1, keepdims=True) for x in (xa, xb))
                    if centring.white is not None:
                        xa, xb = (centring.whiten(torch.from_numpy(x).to(self.device)).cpu().numpy() for x in (xa, xb))
                nn = np.argsort(-(xb @ xa.T), axis=1)[:, :5]
                knn = np.array([np.bincount(ya[r]).argmax() for r in nn])
                sd = xa.std(0) + 1e-6
                lin = LogisticRegression(max_iter=2000, C=1.0).fit(xa / sd, ya).predict(xb / sd)
                for tag, pr in (("knn", knn), ("linear", lin)):
                    for c in np.unique(yb):
                        hits[tag].setdefault(int(c), []).extend((pr[yb == c] == c).tolist())
                km = KMeans(len(np.unique(yb)), n_init=4, random_state=self.seed).fit_predict(xb)
                amis.append(adjusted_mutual_info_score(yb, km))
                ev = np.clip(np.linalg.eigvalsh(np.cov(xb.T)), 0, None)
                ev = ev / ev.sum()
                ranks.append(float(np.exp(-(ev[ev > 0] * np.log(ev[ev > 0])).sum())))
                g = xb @ xb.T
                coss.append(float((g.sum() - np.trace(g)) / (len(g) * (len(g) - 1))))
            if not amis:
                continue
            acc = {t: {c: float(np.mean(v)) for c, v in h.items()} for t, h in hits.items()}
            levels.append({"apix": self.levels[li].apix_work, "n_species": len(acc["knn"]),
                           "chance": 1.0 / len(acc["knn"]),
                           "knn5_balanced": float(np.mean(list(acc["knn"].values()))),
                           "linear_balanced": float(np.mean(list(acc["linear"].values()))),
                           "kmeans_ami": float(np.mean(amis)), "effective_rank": float(np.mean(ranks)),
                           "mean_cosine": float(np.mean(coss)), "knn5_per_species": acc["knn"],
                           "linear_per_species": acc["linear"]})
        return {"levels": levels}


# --------------------------------------------------------------------------------------
# datasets
# --------------------------------------------------------------------------------------

def read_coords(star: Path, prefix: str = "") -> Dict[str, Dict[int, np.ndarray]]:
    from benchmarks.ssl_common import read_star

    _, df, stems = read_star(star)
    df = df.assign(_stem=stems.str.removeprefix(prefix))
    cols = ["rlnCoordinateZ", "rlnCoordinateY", "rlnCoordinateX"]
    out: Dict[str, Dict[int, np.ndarray]] = {}
    for (stem, c), g in df.groupby(["_stem", "rlnClassNumber"]):
        out.setdefault(stem, {})[int(c)] = g[cols].to_numpy(np.float64)
    return out


def load_dataset(args):
    """``(species, all class rows for the level plan, runs, picking splits, E2 folds)``."""
    from tomocpt.labels.multiclass import FILAMENT
    from tomocpt.predict.multiclass import read_checkpoint_settings

    if args.dataset == "ds10490":
        table = read_checkpoint_settings(args.ckpt).class_table
        is_particle = [str(getattr(r.kind, "value", r.kind)) != FILAMENT for r in table]
        species = [Species(r.number, r.name, float(r.diameter_ang)) for r, p in zip(table, is_particle) if p]
        if not all(is_particle[:len(species)]):
            raise ValueError("particle classes must come first in the class table")
        split = json.loads(args.split.read_text())
        refs, cal = split["val"][:args.n_ref], split["val"][args.n_ref:args.n_ref + args.n_cal]
        tests = split["test"][:args.n_test]
        coords = read_coords(args.star, "10490_")
        runs = {r: Run(r, args.tomo_dir / f"{r}.mrc", coords[r]) for r in refs + cal + tests}
        return species, table, runs, [(refs, cal, tests)], [(refs + cal, tests)]
    species = [Species(c.number, c.name, c.diameter_ang) for c in parse_classes(DEFAULT_DIAMETERS, DEFAULT_NAMES)]
    coords = read_coords(args.star)
    names = sorted(p.stem for p in args.tomo_dir.glob("*.mrc"))
    runs = {r: Run(r, args.tomo_dir / f"{r}.mrc", coords[r]) for r in names}
    n = len(names)
    rot = [[names[(i + j) % n] for j in range(n)] for i in range(n)]
    c = 3 if n > 4 else 2  # two calibration tomograms, or one when there are few
    return (species, species, runs, [(r[c:], r[1:c], r[:1]) for r in rot], [(r[1:], r[:1]) for r in rot])


def summarise(per_species: Dict, ks: Sequence[int], only=None) -> Dict:
    """Macro means over the species (of the set ``only``) that have a reference at every k (so the columns are
    comparable)."""
    common = [c for c, v in per_species.items() if all(k in v for k in ks) and (only is None or c in only)]
    return {"n_species": len(common),
            **{f"k{k}": {m: float(np.mean([per_species[c][k][m] for c in common]))
                         for m in ("f1", "f4", "precision", "recall", "f1_oracle_thr")} for k in ks if common}}


def render_markdown(rep: Dict) -> str:
    s = rep["settings"]
    lines = [f"# Embedding probe: {rep['dataset']}", "", f"Checkpoint `{s['ckpt']}`; runs (ref/cal/test) {s['n_runs']}.", "",
             "## Reference picking (macro over species)", "",
             "| arm | feature | k | species | F1 | F4 | precision | recall | F1 at best test threshold |",
             "|---|---|---|---|---|---|---|---|---|"]
    for arm, a in rep["arms"].items():
        for feat, f in a.items():
            for k in s["ks"]:
                r = f["picking_summary"].get(f"k{k}")
                if r:
                    lines.append(f"| {arm} | {feat} | {k} | {f['picking_summary']['n_species']} | {r['f1']:.3f} | {r['f4']:.3f} | "
                                 f"{r['precision']:.3f} | {r['recall']:.3f} | {r['f1_oracle_thr']:.3f} |")
    if any("heldout" in f for a in rep["arms"].values() for f in a.values()):
        lines += ["", "## Held-out against training species", "",
                  "| arm | feature | k | held-out F1 | training F1 | ratio | 5-NN held-out | 5-NN training |", "|---|---|---|---|---|---|---|---|"]
        for arm, a in rep["arms"].items():
            for feat, f in a.items():
                h, t = f["heldout"], f["training"]
                for k in s["ks"]:
                    if f"k{k}" in h and f"k{k}" in t:
                        hf, tf = h[f"k{k}"]["f1"], t[f"k{k}"]["f1"]
                        lines.append(f"| {arm} | {feat} | {k} | {hf:.3f} ({h['n_species']}) | {tf:.3f} ({t['n_species']}) | "
                                     f"{hf / max(tf, 1e-9):.2f} | {h['knn5']:.3f} | {t['knn5']:.3f} |")
    if any("two_step" in f for a in rep["arms"].values() for f in a.values()):
        lines += ["", "## Two-step picking: objectness finds, the embedding names (macro over species)", "",
                  "| arm | feature | species | n | find recall | naming accuracy of found | F1 | precision | recall |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for arm, a in rep["arms"].items():
            for feat, f in a.items():
                for g, r in f.get("two_step_summary", {}).items():
                    lines.append(f"| {arm} | {feat} | {g} | {r['n_species']} | {r['find_recall']:.3f} | {r['name_acc']:.3f} | "
                                 f"{r['f1']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} |")
                if "two_step" in f:
                    fd = f["two_step"]["find"]
                    lines.append(f"| {arm} | {feat} | class-agnostic find | | {fd['recall']:.3f} (all peaks {fd['recall_all_peaks']:.3f}) | "
                                 f"| | {fd['precision']:.3f} | |")
    lines += ["", "## Species organisation at true centres (balanced accuracy, split by run)", "",
              "| arm | feature | A/px | species | chance | 5-NN | linear | k-means AMI | eff. rank | mean cosine |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for arm, a in rep["arms"].items():
        for feat, f in a.items():
            for lv in f["organisation"]["levels"]:
                lines.append(f"| {arm} | {feat} | {lv['apix']:.2f} | {lv['n_species']} | {lv['chance']:.3f} | {lv['knn5_balanced']:.3f} | "
                             f"{lv['linear_balanced']:.3f} | {lv['kmeans_ami']:.3f} | {lv['effective_rank']:.1f} | {lv['mean_cosine']:.3f} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    from tomocpt.dataManager.scaling import plan_levels, read_apix

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--dataset", choices=["ds10490", "czii"], required=True)
    p.add_argument("--arms", default="model,random,oracle")
    p.add_argument("--tomo_dir", type=Path, default=None)
    p.add_argument("--star", type=Path, default=None)
    p.add_argument("--split", type=Path, default=REPO / "benchmarks/out/boss_20261122/split.json")
    p.add_argument("--heldout", type=Path, default=None)
    p.add_argument("--n_ref", type=int, default=10)
    p.add_argument("--n_cal", type=int, default=10)
    p.add_argument("--n_test", type=int, default=20)
    p.add_argument("--ks", default="1,5,20")
    p.add_argument("--draws", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--two_step", action="store_true",
                   help="also pick in two steps (objectness peaks, then the nearest reference); shape-embedding checkpoints")
    p.add_argument("--two_step_k", type=int, default=20)
    p.add_argument("--features", default=DEFAULT_FEATURES, help="comma-separated subset of " + ",".join(FEATURES))
    args = p.parse_args(argv)
    ds = args.dataset == "ds10490"
    args.tomo_dir = args.tomo_dir or REPO / ("data/filaments/10490/tomograms_denoised" if ds else "data/czii/tomograms")
    args.star = args.star or REPO / ("benchmarks/out/softmax_scope_20261115/boss_all_300runs.star" if ds
                                     else "data/czii/coords/all_objects.star")
    out = args.out or REPO / "benchmarks" / "out" / f"embed_probe_{args.dataset}_{time.strftime('%Y%m%d_%H%M%S')}"
    ks = [int(k) for k in args.ks.split(",")]

    with isolated_main_config():
        raw = torch.load(str(args.ckpt), map_location="cpu", weights_only=False)["hyper_parameters"]["config"]
    band = (float(raw.train.scale.band_min_vox), float(raw.train.scale.band_max_vox))
    species, table, runs, splits, folds = load_dataset(args)
    held = set(json.loads(args.heldout.read_text())["heldout"]) if args.heldout else None
    levels = plan_levels(read_apix(next(iter(runs.values())).path), table, *band)
    _log(f"{args.dataset}: {len(species)} species, {len(runs)} runs, levels "
         + ", ".join(f"{lv.apix_work:.2f} A/px ({len(lv.assigned)} classes)" for lv in levels))
    device = _device()
    report = {"benchmark": "embed_probe", "dataset": args.dataset,
              "species": {s.number: {"name": s.name, "diameter_ang": s.diameter_ang} for s in species},
              "settings": {"ckpt": str(args.ckpt), "ks": ks, "draws": args.draws, "seed": args.seed, "band": band,
                           "levels": [lv.apix_work for lv in levels], "splits": splits,
                           "n_runs": "/".join(str(len(x)) for x in splits[0]) + (f" x {len(splits)} rotations" if len(splits) > 1 else "")},
              "arms": {}}
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        t0 = time.time()
        emb = None if arm == "oracle" else PickerEmbedder(args.ckpt, device, untrained=arm == "random", seed=args.seed,
                                                          objectness=args.two_step)
        probe = Probe(species, runs, levels, device, args.seed, ks, args.draws)
        probe.embed(arm, emb, list(runs))
        del emb
        torch.cuda.empty_cache()
        res = {}
        for feat in [f for f in probe.features() if arm == "oracle" or f in args.features.split(",")]:
            org = probe.organisation(feat, folds)
            pick = probe.picking(feat, splits)
            res[feat] = {"organisation": org, "picking_summary": summarise(pick, ks), "picking": pick}
            if held is not None:
                for tag, only in (("heldout", held), ("training", {s.number for s in species} - held)):
                    knn = [v for lv in org["levels"] for c, v in lv["knn5_per_species"].items() if c in only]
                    res[feat][tag] = {**summarise(pick, ks, only), "knn5": float(np.mean(knn)) if knn else float("nan")}
            _log(f"{arm}/{feat}: {json.dumps(res[feat]['picking_summary'])}")
            if args.two_step and next(iter(probe.cache.values()))[0].peaks is not None:
                ts = probe.two_step(feat, splits, k=args.two_step_k)
                res[feat]["two_step"] = ts
                groups = {"all": {s.number for s in species}}
                if held is not None:
                    groups.update(heldout=held, training={s.number for s in species} - held)
                res[feat]["two_step_summary"] = {
                    g: {m: float(np.nanmean([v[m] for c, v in ts["per_species"].items() if c in only]))
                        for m in ("find_recall", "name_acc", "f1", "precision", "recall")}
                    | {"n_species": sum(c in only for c in ts["per_species"])} for g, only in groups.items()}
                _log(f"{arm}/{feat} two-step: find {json.dumps(ts['find'])} {json.dumps(res[feat]['two_step_summary'])}")
        report["arms"][arm] = res
        report["settings"][f"{arm}_seconds"] = time.time() - t0
        save_json(out / "report.json", report)
        (out / "report.md").write_text(render_markdown(report))
    print(f"Wrote {out / 'report.json'}")


if __name__ == "__main__":
    main()
