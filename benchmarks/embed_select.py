"""Does keeping only some embedding directions improve reference picking? (``embed_probe.py --select``; no training.)

For every level and every ``(reference, calibration, test)`` split of the probe, the centred, renormalised embedding
maps of the REFERENCE runs are eigendecomposed (covariance over all voxels). References and maps are projected on
``m`` of the ``E`` directions, renormalised, and picked with the cosine picking of the probe (k = 20). Directions and
their order never see a calibration or test run; ``m`` is chosen by the macro F1 of the calibration runs.

Arms: ``all`` (= the plain centred feature), ``variance`` (eigenvalue), ``random`` (5 orders), ``diversity`` (Uddin et al.,
CVPR 2026: only the score, not the merging procedure), ``repeat_scale`` (repeatability x particle-scale fraction),
``whiten`` (all directions, scaled by ``1 / sqrt(eigenvalue + 0.1 x mean eigenvalue)``).

The reference embedding is the median in the original axes, then projected: a median depends on the axes, so this
is what makes "all directions" equal to the plain feature.

Repeatability: Pearson correlation of a direction's map between two extra embeddings of the same tomogram. Every 64^3 patch
gets its own draw of the training missing wedge (``gpu_augment.fourier_degrade``, always applied) and noise
(``gpu_augment.optional_intensity``, std uniform in 0 .. ``noise_std``) just before the network. The training wedge
has one fixed angle and is blended in at a random place of the patch; that place and width are what differ between copies.
"""

from __future__ import annotations

import copy
import time
import zlib
from types import SimpleNamespace
from typing import Dict, List, NamedTuple, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.common import _log, save_json

ARMS = ("variance", "random", "diversity", "repeat_scale", "whiten")
MS = (4, 8, 16, 32)
N_RANDOM = 5
K = 20
SHRINK = 0.1
CHUNK = 1 << 21        # voxels per matrix product
TILE, PATCH2D, STRIDE2D = 32, 8, 4  # diversity: xy tiles of one network patch (64 voxels, stride 2)


# --------------------------------------------------------------------------------------
# maths
# --------------------------------------------------------------------------------------

def centre(m: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
    """``head_c``: subtract the mean embedding, renormalise. ``m [E, ...]``."""
    x = m.float() - mean.view(-1, *[1] * (m.dim() - 1))
    return x / x.norm(dim=0, keepdim=True).clamp_min(1e-6)


def _chunks(m: torch.Tensor, mean: torch.Tensor, device):
    flat = m.flatten(1)
    for s in range(0, flat.shape[1], CHUNK):
        yield centre(flat[:, s:s + CHUNK].to(device), mean)


def eigen_directions(maps: Sequence[torch.Tensor], mean: torch.Tensor):
    """``(eigenvalues [E], directions [E, E] in columns)``, largest first: covariance over all voxels of all maps."""
    e, dev = len(mean), mean.device
    n, s1 = 0, torch.zeros(e, dtype=torch.float64, device=dev)
    s2 = torch.zeros(e, e, dtype=torch.float64, device=dev)
    for m in maps:
        for x in _chunks(m, mean, dev):
            n += x.shape[1]
            s1 += x.sum(1, dtype=torch.float64)
            s2 += (x @ x.T).double()
    mu = s1 / n
    lam, v = torch.linalg.eigh(s2 / n - torch.outer(mu, mu))
    return lam.flip(0).clamp_min(0).float(), v.flip(1).float()


def rotate(m: torch.Tensor, mean: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Maps of all directions ``[E, d, h, w]``: the centred map projected on the columns of ``v``."""
    out = torch.empty((v.shape[1], m[0].numel()), device=mean.device)
    s = 0
    for x in _chunks(m, mean, mean.device):
        out[:, s:s + x.shape[1]] = v.T @ x
        s += x.shape[1]
    return out.view(v.shape[1], *m.shape[1:])


def repeatability(a: torch.Tensor, b: torch.Tensor, mean: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Pearson correlation ``[E]`` (clipped at 0) of every direction's map between two embeddings of a tomogram."""
    acc = torch.zeros(5, v.shape[1], dtype=torch.float64, device=mean.device)
    n = 0
    for xa, xb in zip(_chunks(a, mean, mean.device), _chunks(b, mean, mean.device)):
        ya, yb = (v.T @ xa).double(), (v.T @ xb).double()
        n += ya.shape[1]
        acc += torch.stack([ya.sum(1), yb.sum(1), (ya * ya).sum(1), (yb * yb).sum(1), (ya * yb).sum(1)])
    sa, sb, saa, sbb, sab = acc / n
    den = ((saa - sa ** 2) * (sbb - sb ** 2)).clamp_min(1e-24).sqrt()
    return ((sab - sa * sb) / den).clamp(0, 1).float()


def scale_fraction(m: torch.Tensor, d_min: float, d_max: float) -> torch.Tensor:
    """Share ``[E]`` of the non-DC power of the maps ``[E, d, h, w]`` at radial frequencies ``1 / (2 d_max) .. 1 / d_min``
    (diameters in map voxels), clipped at Nyquist."""
    lo, hi = 1.0 / (2.0 * d_max), min(1.0 / d_min, 0.5)
    ax = [torch.fft.fftfreq(s, device=m.device) for s in m.shape[1:3]] + [torch.fft.rfftfreq(m.shape[3], device=m.device)]
    r = (ax[0][:, None, None] ** 2 + ax[1][None, :, None] ** 2 + ax[2][None, None, :] ** 2).sqrt()
    w = torch.full((m.shape[3] // 2 + 1,), 2.0, device=m.device)  # rfft keeps one of each conjugate pair
    w[0] = 1.0
    if m.shape[3] % 2 == 0:
        w[-1] = 1.0
    band = ((r >= lo) & (r <= hi)).float() * w
    out = []
    for x in m:
        p = torch.fft.rfftn(x.float() - x.float().mean()).abs() ** 2
        p[0, 0, 0] = 0
        out.append((p * band).sum() / (p * w).sum().clamp_min(1e-20))
    return torch.stack(out)


def diversity_score(m: torch.Tensor) -> torch.Tensor:
    """Uddin et al.: standard deviation over patches of the patch standard deviation, ``[E]``, on unit-variance maps,
    averaged over the 2D xy tiles (``TILE`` wide; smaller maps are one tile)."""
    out = []
    for x in m.float():
        x = x / x.std().clamp_min(1e-12)
        th, tw = min(TILE, x.shape[1]), min(TILE, x.shape[2])
        t = x.unfold(1, th, th).unfold(2, tw, tw).reshape(-1, th, tw)
        p = t.unfold(1, PATCH2D, STRIDE2D).unfold(2, PATCH2D, STRIDE2D)
        sd = p.flatten(-2).std(-1, unbiased=False).flatten(1)
        out.append(sd.std(1, unbiased=False).mean())
    return torch.stack(out)


# --------------------------------------------------------------------------------------
# degraded copies of the reference tomograms
# --------------------------------------------------------------------------------------

class DegradedEmbedder:
    """An embedder that sees every patch with its own extra missing wedge and added noise."""

    def __init__(self, emb, augmentation):
        from tomocpt.dataManager.dataloading import build_fourier_degradation

        cfg = copy.copy(augmentation)
        cfg.use_mw_aug, cfg.use_fourier_aug, cfg.missing_wedge_prob = True, False, 1.0
        self.emb, self.deg = emb, build_fourier_degradation(cfg)
        self.noise = SimpleNamespace(noise_p=1.0, noise_std=float(augmentation.noise_std))

    def degrade(self, x: torch.Tensor) -> torch.Tensor:
        from tomocpt.dataManager.gpu_augment import draw_fourier_params, fourier_degrade, optional_intensity

        with torch.autocast(x.device.type, enabled=False):
            x = fourier_degrade(x.float(), draw_fourier_params(self.deg, len(x), tuple(x.shape[-3:])), self.deg)
            return optional_intensity(x, self.noise)

    def features(self, x: torch.Tensor, apix: float) -> Dict[str, torch.Tensor]:
        return self.emb.features(self.degrade(x), apix)


class seeded:
    """Seed numpy and torch inside the block and restore their states afterwards."""

    def __init__(self, *key):
        self.seed = zlib.crc32(repr(key).encode())

    def __enter__(self):
        self.np_state = np.random.get_state()
        self.fork = torch.random.fork_rng(devices=range(torch.cuda.device_count()))
        self.fork.__enter__()
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

    def __exit__(self, *a):
        self.fork.__exit__(*a)
        np.random.set_state(self.np_state)


def embed_degraded(probe, emb, augmentation, names: Sequence[str], copies: int = 2) -> Dict:
    """``run -> copy -> level -> {feature: map}``."""
    from benchmarks.embed_probe import embed_volume, working_volume

    out, deg = {}, DegradedEmbedder(emb, augmentation)
    for n, name in enumerate(names):
        t0 = time.time()
        out[name] = [[] for _ in range(copies)]
        for li, lv in enumerate(probe.levels):
            vol = working_volume(probe.runs[name].path, lv.apix_work, probe.device)[0]
            for c in range(copies):
                with seeded(probe.seed, name, li, c):
                    m = embed_volume(deg, vol, lv.apix_work)
                m.pop("objectness", None)
                out[name][c].append(m)
        _log(f"degraded copies of {name} ({n + 1}/{len(names)}) in {time.time() - t0:.1f} s")
    return out


# --------------------------------------------------------------------------------------
# directions of one split and level
# --------------------------------------------------------------------------------------

class Basis(NamedTuple):
    mean: torch.Tensor
    eigenvalues: torch.Tensor
    directions: torch.Tensor           # [E, E], columns
    orders: Dict[str, torch.Tensor]    # arm -> direction indices, best first
    scores: Dict[str, torch.Tensor]    # score -> [E]
    white: torch.Tensor                # [E] scale of the whiten arm


def random_arms() -> List[str]:
    return [f"random{i}" for i in range(N_RANDOM)]


def fit_basis(probe, base: str, li: int, refs: Sequence[str], arms: Sequence[str], degraded: Optional[Dict] = None) -> Basis:
    """Directions and their order. Reads the runs ``refs`` only."""
    mean = probe._mean_embedding(base, li, refs)
    lam, v = eigen_directions([probe.cache[r][li].maps[base] for r in refs], mean)
    e, dev = len(lam), lam.device
    orders, scores = {}, {"eigenvalue": lam}
    if "variance" in arms:
        orders["variance"] = torch.arange(e, device=dev)
    if "random" in arms:
        for i, name in enumerate(random_arms()):
            orders[name] = torch.randperm(e, generator=torch.Generator().manual_seed(1000 + i)).to(dev)
    if "diversity" in arms or "repeat_scale" in arms:
        apix = probe.levels[li].apix_work
        d = [s.diameter_ang / apix / 2.0 for s in probe.species if probe.level_of.get(s.number) == li]
        div, frac, rep = [], [], []
        for r in refs:
            y = rotate(probe.cache[r][li].maps[base], mean, v)
            if "diversity" in arms:
                div.append(diversity_score(y))
            if "repeat_scale" in arms:
                frac.append(scale_fraction(y, min(d), max(d)))
            del y
            if "repeat_scale" in arms:
                a, b = (degraded[r][c][li][base] for c in (0, 1))
                rep.append(repeatability(a, b, mean, v))
        if div:
            scores["diversity"] = torch.stack(div).mean(0)
            orders["diversity"] = scores["diversity"].argsort(descending=True, stable=True)
        if rep:
            scores["repeatability"], scores["scale_fraction"] = torch.stack(rep).mean(0), torch.stack(frac).mean(0)
            scores["repeat_scale"] = scores["repeatability"] * scores["scale_fraction"]
            orders["repeat_scale"] = scores["repeat_scale"].argsort(descending=True, stable=True)
    return Basis(mean, lam, v, orders, scores, (lam + SHRINK * lam.mean()).rsqrt())


def variants(basis: Basis, arms: Sequence[str]) -> Dict:
    """``(arm, m) -> (direction indices, scale or None)``; m = E of a ranked arm is the ``all`` arm."""
    e = len(basis.eigenvalues)
    every = torch.arange(e, device=basis.mean.device)
    out = {("all", e): (every, None)}
    for arm, order in basis.orders.items():
        out.update({(arm, m): (order[:m], None) for m in MS if m < e})
    if "whiten" in arms:
        out[("whiten", e)] = (every, basis.white)
    return out


def lookup(arm: str, m: int, e: int):
    """Where the result of ``(arm, m)`` is stored."""
    return ("all", e) if m == e and arm != "whiten" else (arm, m)


def project(x: torch.Tensor, basis: Basis, idx: torch.Tensor, scale: Optional[torch.Tensor]) -> torch.Tensor:
    """Centred embeddings ``[N, E]`` -> unit vectors in the kept directions ``[N, m]``."""
    y = x @ basis.directions[:, idx]
    return F.normalize(y if scale is None else y * scale[idx], dim=1)


def cosine_maps(q: torch.Tensor, y: torch.Tensor, basis: Basis, idx: torch.Tensor, scale: Optional[torch.Tensor]):
    """Cosines ``[Q, d, h, w]`` of the reference embeddings ``q [Q, E]`` with the rotated map ``y [E, d, h, w]``."""
    p = project(q, basis, idx, scale)
    num, sq = torch.zeros(len(q), y[0].numel(), device=y.device), torch.zeros(y[0].numel(), device=y.device)
    flat = y.flatten(1)
    for s in range(0, flat.shape[1], CHUNK):
        z = flat[idx, s:s + CHUNK] if len(idx) < len(flat) else flat[:, s:s + CHUNK][idx]
        if scale is not None:
            z = z * scale[idx][:, None]
        num[:, s:s + CHUNK] = p @ z
        sq[s:s + CHUNK] = (z * z).sum(0)
    return (num / sq.sqrt().clamp_min(1e-6)).view(len(q), *y.shape[1:])


# --------------------------------------------------------------------------------------
# picking
# --------------------------------------------------------------------------------------

def choose_m(cal_f1: Dict, arm: str, e: int, species: Sequence[int]) -> int:
    """m with the best macro F1 over ``species`` on the calibration runs; a tie goes to the larger m.
    ``cal_f1``: ``(arm, m) -> {species: F1}``."""
    cands = [e] if arm in ("all", "whiten") else [m for m in MS if m < e] + [e]
    val = {}
    for m in cands:
        f = cal_f1[lookup(arm, m, e)]
        val[m] = float(np.mean([f[c] for c in species if c in f])) if any(c in f for c in species) else 0.0
    return max(cands, key=lambda m: (val[m], m))


@torch.inference_mode()
def select_picking(probe, feat: str, splits, arms: Sequence[str], train_species=None, scenes=None) -> Dict:
    """Counts per ``(arm, m, species, draw, test run)`` at the calibrated thresholds, the chosen m and the bases.
    ``train_species``: species that may choose m (None = all). ``scenes``: a ``FalsePicks`` probe that supplies the
    objects of a run, to count accepted picks on the background."""
    from benchmarks.embed_probe import best_threshold, find_peaks, true_positive_flags

    base, dev = feat.split("_")[0], probe.device
    diam = {s.number: s.diameter_ang for s in probe.species}
    counts, chosen, bases = {}, [], []
    for si, (refs, cal, tests) in enumerate(splits):
        t0 = time.time()
        queries, means = probe.queries(feat, refs, si)
        chosen.append({})
        bases.append({})
        for li, qs in enumerate(queries):
            qs = [q for q in qs if q[0][1] == K]
            if not qs:
                continue
            basis = fit_basis(probe, base, li, refs, arms, probe.degraded)
            assert torch.equal(basis.mean, means[li])
            bases[si][li] = basis
            e, var = len(basis.eigenvalues), variants(basis, arms)
            keys, q = [(c, d) for (c, _, d), _ in qs], torch.stack([x for _, x in qs])
            found = {}
            for name in list(cal) + list(tests):
                lm, run = probe.cache[name][li], probe.runs[name]
                y = rotate(lm.maps[base], basis.mean, basis.directions)
                truth = {c: run.coords.get(c, np.zeros((0, 3))) * lm.scale + lm.offset for c, _ in keys}
                for v, (idx, scale) in var.items():
                    for s in range(0, len(q), 32):
                        for (c, d), cm in zip(keys[s:s + 32], cosine_maps(q[s:s + 32], y, basis, idx, scale)):
                            d_vox = diam[c] / lm.apix
                            xyz, score = find_peaks(cm, d_vox)
                            tp = true_positive_flags(xyz, truth[c], 0.25 * d_vox)
                            bg = _background(scenes, name, lm, xyz, tp, c) if scenes is not None and name in tests else None
                            found[(v, c, d, name)] = (score, tp, bg)
                del y
            n_true = {(c, r): len(probe.runs[r].coords.get(c, ())) for c, _ in keys for r in list(cal) + list(tests)}
            cal_f1 = {}
            for v in var:
                per = {}
                for c, d in keys:
                    n_cal = sum(n_true[(c, r)] for r in cal)
                    if n_cal == 0:
                        continue
                    sc = np.concatenate([found[(v, c, d, r)][0] for r in cal])
                    tp = np.concatenate([found[(v, c, d, r)][1] for r in cal])
                    (t1, f1), (t4, _) = best_threshold(sc, tp, n_cal, 1.0), best_threshold(sc, tp, n_cal, 4.0)
                    per.setdefault(c, []).append(f1)
                    for r in tests:
                        a, b, bg = found[(v, c, d, r)]
                        on, on4 = a >= t1, a >= t4
                        counts[(si, li) + v + (c, d, r)] = (n_true[(c, r)], int(b[on].sum()), int(on.sum()), int(b[on4].sum()),
                                                            int(on4.sum()), int(bg[on].sum()) if bg is not None else 0)
                cal_f1[v] = {c: float(np.mean(f)) for c, f in per.items()}
            allowed = [c for c in cal_f1[("all", e)] if train_species is None or c in train_species]
            names = ["all"] + list(basis.orders) + (["whiten"] if "whiten" in arms else [])
            chosen[si][li] = {arm: choose_m(cal_f1, arm, e, allowed) for arm in names}
            chosen[si][li]["_calibration_f1"] = {f"{a}/{m}": float(np.mean([f[c] for c in allowed])) if allowed else None
                                                 for (a, m), f in cal_f1.items()}
        _log(f"  {feat} selection split {si + 1}/{len(splits)}: {time.time() - t0:.0f} s, m = "
             + str({li: {a: m for a, m in c.items() if a[0] != '_'} for li, c in chosen[si].items()}))
    return {"counts": counts, "chosen": chosen, "bases": bases}


def _background(scenes, name, lm, xyz, tp, c) -> np.ndarray:
    from benchmarks.embed_false_picks import classify

    pts, rad, num, masks, _ = scenes._scene(name)
    native = torch.as_tensor((xyz - lm.offset) / lm.scale, dtype=torch.float32, device=pts.device)
    return (classify(native, torch.as_tensor(tp, device=pts.device), c, pts, rad, num, masks)[0] == 7).cpu().numpy()


# --------------------------------------------------------------------------------------
# summaries
# --------------------------------------------------------------------------------------

METRICS = ("f1", "f4", "precision", "recall", "background")


def per_species(res: Dict, arm: str, m: Optional[int] = None, run: Optional[str] = None) -> Dict[int, Dict[str, float]]:
    """Metrics per species (pooled over test runs and splits, then the mean over the draws). ``m=None``: the chosen m;
    an m that is at least the embedding dimension means all directions."""
    from benchmarks.embed_probe import fbeta

    pool: Dict = {}
    for (si, li, a, mm, c, d, r), v in res["counts"].items():
        e = len(res["bases"][si][li].eigenvalues)
        want = lookup(arm, res["chosen"][si][li][arm] if m is None else min(m, e), e)
        if (a, mm) == want and (run is None or r == run):
            pool[(c, d)] = pool.get((c, d), 0) + np.array(v, dtype=np.float64)
    out: Dict = {}
    for (c, _), (n, t1, p1, t4, p4, bg) in pool.items():
        if n:
            out.setdefault(c, []).append((fbeta(t1, p1, n, 1.0), fbeta(t4, p4, n, 4.0), t1 / max(p1, 1), t1 / n, bg / max(p1, 1)))
    return {c: {k: float(x) for k, x in zip(METRICS, np.mean(v, axis=0))} for c, v in out.items()}


def average(tables: Sequence[Dict]) -> Dict:
    return {c: {k: float(np.mean([t[c][k] for t in tables])) for k in tables[0][c]} for c in tables[0]}


def macro(per: Dict, only=None) -> Dict[str, float]:
    rows = [v for c, v in per.items() if only is None or c in only]
    return {"n_species": len(rows), **{k: float(np.mean([r[k] for r in rows])) for k in rows[0]}} if rows else {"n_species": 0}


def bootstrap(a: Dict, b: Dict, only=None, n: int = 10000, seed: int = 0) -> Dict[str, float]:
    """Paired bootstrap over species of the macro F1 difference ``a - b``."""
    d = np.array([a[c]["f1"] - b[c]["f1"] for c in sorted(a) if only is None or c in only])
    x = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    return {"diff": float(d.mean()), "low": float(np.percentile(x, 2.5)), "high": float(np.percentile(x, 97.5))}


def summarise_selection(probe, feat: str, res: Dict, splits, folds, arms: Sequence[str], held=None) -> Dict:
    numbers = {s.number for s in probe.species}
    groups = {"all": numbers} if held is None else {"all": numbers, "heldout": held, "training": numbers - held}
    names = ["all"] + [a for a in ARMS if a in arms]
    tests = [r for _, _, t in splits for r in t]

    def members(arm):
        return random_arms() if arm == "random" else [arm]

    def knn(arm):
        def transform(fi, li, x):
            basis = res["bases"][fi][li]
            e = len(basis.eigenvalues)
            idx, scale = variants(basis, arms)[lookup(arm, res["chosen"][fi][li][arm], e)]
            return project(torch.from_numpy(x).float().to(basis.mean.device), basis, idx, scale).cpu().numpy()
        org = probe.organisation(feat, folds, transform=transform, knn_only=True)
        return [(c, v) for lv in org["levels"] for c, v in lv["knn5_per_species"].items()]

    tables = {arm: average([per_species(res, a) for a in members(arm)]) for arm in names}
    out: Dict = {"arms": {}, "k": K}
    for arm in names:
        knns = [knn(a) for a in members(arm)]
        o = {"chosen_m": {a: [{li: c[a] for li, c in ch.items()} for ch in res["chosen"]] for a in members(arm)}, "groups": {},
             "per_species": tables[arm]}
        for g, only in groups.items():
            o["groups"][g] = {**macro(tables[arm], only),
                              "knn5": float(np.mean([np.mean([v for c, v in k if c in only]) for k in knns])),
                              "vs_all": bootstrap(tables[arm], tables["all"], only)}
            if "variance" in names:
                o["groups"][g]["vs_variance"] = bootstrap(tables[arm], tables["variance"], only)
            if arm == "random":
                f = [macro(per_species(res, a), only)["f1"] for a in members(arm)]
                o["groups"][g]["f1_sd_over_orders"] = float(np.std(f, ddof=1))
        if arm not in ("all", "whiten"):
            o["test_f1_per_m_diagnostic"] = {
                g: {str(m): float(np.mean([macro(per_species(res, a, m), only)["f1"] for a in members(arm)]))
                    for m in MS + (10 ** 6,)} for g, only in groups.items()}
        if len(splits) > 1:
            o["f1_per_tomogram"] = {r: float(np.mean([macro(per_species(res, a, run=r))["f1"] for a in members(arm)])) for r in tests}
        out["arms"][arm] = o
    out["calibration_f1"] = [{li: c["_calibration_f1"] for li, c in ch.items()} for ch in res["chosen"]]
    out["direction_scores"] = [{li: {k: v.cpu().tolist() for k, v in b.scores.items()} for li, b in bs.items()} for bs in res["bases"]]
    return out


def render(dataset: str, feat: str, s: Dict) -> str:
    def f(x):
        return f"{x['diff']:+.3f} [{x['low']:+.3f}, {x['high']:+.3f}]"

    lines = [f"# Direction selection: {dataset}, {feat}, k = {K}", "",
             "Differences: macro F1, 95 % interval of a paired bootstrap over species.", "",
             "| arm | species set (n) | F1 | F4 | precision | recall | background share | 5-NN | F1 - all | F1 - variance |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for arm, a in s["arms"].items():
        for g, r in a["groups"].items():
            sd = f" (sd {r['f1_sd_over_orders']:.3f})" if "f1_sd_over_orders" in r else ""
            bg = f"{r['background']:.3f}" if dataset == "czii" else ""
            lines.append(f"| {arm} | {g} ({r['n_species']}) | {r['f1']:.3f}{sd} | {r['f4']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} | "
                         f"{bg} | {r['knn5']:.3f} | {f(r['vs_all'])} | {f(r['vs_variance']) if 'vs_variance' in r else ''} |")
    lines += ["", "## Chosen m (calibration runs), per split and level", ""]
    for arm, a in s["arms"].items():
        for n, ms in a["chosen_m"].items():
            lines.append(f"- {n}: " + "; ".join("/".join(str(m) for m in c.values()) for c in ms))
    lines += ["", "## Diagnostic only: test F1 for every m", ""]
    for arm, a in s["arms"].items():
        for g, r in a.get("test_f1_per_m_diagnostic", {}).items():
            lines.append(f"- {arm}, {g}: " + ", ".join(f"{'all' if int(m) > 1000 else m}: {v:.3f}" for m, v in r.items()))
    if any("f1_per_tomogram" in a for a in s["arms"].values()):
        runs = list(s["arms"]["all"]["f1_per_tomogram"])
        lines += ["", "## Macro F1 per test tomogram (difference from all)", "", "| arm | " + " | ".join(runs) + " |",
                  "|---" * (len(runs) + 1) + "|"]
        ref = s["arms"]["all"]["f1_per_tomogram"]
        for arm, a in s["arms"].items():
            t = a["f1_per_tomogram"]
            lines.append(f"| {arm} | " + " | ".join(f"{t[r]:.3f} ({t[r] - ref[r]:+.3f})" for r in runs) + " |")
    return "\n".join(lines) + "\n"


def direction_pictures(probe, feat: str, res: Dict, splits, out) -> None:
    """The 4 best and 4 worst directions of ``repeat_scale`` beside the tomogram: first split, first reference run."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from benchmarks.embed_probe import working_volume

    name = splits[0][0][0]
    for li, basis in res["bases"][0].items():
        if "repeat_scale" not in basis.orders:
            continue
        lv = probe.levels[li]
        y = rotate(probe.cache[name][li].maps[feat.split("_")[0]], basis.mean, basis.directions)
        z = y.shape[1] // 2
        vol = working_volume(probe.runs[name].path, lv.apix_work, probe.device)[0][2 * z:2 * z + 2].mean(0).cpu().numpy()
        o = basis.orders["repeat_scale"].tolist()
        fig, ax = plt.subplots(2, 5, figsize=(20, 8.6), constrained_layout=True)
        for row, (tag, ids) in enumerate((("best", o[:4]), ("worst", o[-4:]))):
            lo, hi = np.percentile(vol, (1, 99))
            ax[row, 0].imshow(vol, cmap="gray", vmin=lo, vmax=hi)
            ax[row, 0].set_title(f"{name}, {lv.apix_work:.1f} Å/voxel")
            for col, i in enumerate(ids, 1):
                img = y[i, z].float().cpu().numpy()
                lo, hi = np.percentile(img, (1, 99))
                ax[row, col].imshow(img, cmap="gray", vmin=lo, vmax=hi)
                sc = basis.scores
                ax[row, col].set_title(f"{tag}: direction {i + 1} by variance\nrepeatability {sc['repeatability'][i]:.2f}, "
                                       f"scale {sc['scale_fraction'][i]:.2f}")
        for a in ax.flat:
            a.axis("off")
        fig.savefig(out / f"directions_{feat}_level{li}.png", dpi=90)
        plt.close(fig)


def run_selection(probe, feat: str, splits, folds, arms, dataset: str, held, out) -> Dict:
    t0, numbers = time.time(), {s.number for s in probe.species}
    scenes = None
    if dataset == "czii":
        from benchmarks.embed_false_picks import FalsePicks
        scenes = FalsePicks(probe.species, probe.runs, probe.levels, probe.device, probe.seed, [K], probe.draws)
    res = select_picking(probe, feat, splits, arms, None if held is None else numbers - held, scenes)
    s = summarise_selection(probe, feat, res, splits, folds, arms, held)
    save_json(out / f"select_{feat}.json", s)
    (out / f"select_{feat}.md").write_text(render(dataset, feat, s))
    direction_pictures(probe, feat, res, splits, out)
    if probe.device.type == "cuda":
        _log(f"{feat} selection: {time.time() - t0:.0f} s, peak GPU memory so far {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")
    return s
