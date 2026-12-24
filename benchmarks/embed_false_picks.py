"""Where do the wrong picks of the shape-embedding probe land? (Gate 11c; no training.)

Repeats the reference picking of ``benchmarks/embed_probe.py`` (feature ``head_w``, whitened, or ``--feature``; same splits, references and
thresholds) and puts every accepted pick (score above the F1 threshold of the calibration runs) in one category,
the first that applies (``R`` = radius of the object):

* ``correct``: the one-to-one match within 0.5 R of a centre of the species;
* ``same_duplicate`` / ``same_offcentre``: on the species, within 0.5 R of a centre that is already matched / 0.5-1.2 R off;
* ``other_centre`` / ``other_offcentre``: on another species, within 0.5 R / 0.5-1.2 R of its centre;
* ``filament`` / ``membrane``: within ``--mask_tol`` (30 A) of a filament or membrane mask (DS-10490 only);
* ``background``: none of these.

``random`` gives the same shares for uniformly random positions: what a picker without any information would hit.
``f1_without`` is the F1 after the picks of one group are deleted from the calibration and test runs and the
threshold is calibrated again: how much a perfect fix of that group alone would gain.

Usage::

    python benchmarks/embed_false_picks.py --ckpt <ckpt> --dataset ds10490 --n_test 40 --heldout <json> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from benchmarks.common import _device, _log, isolated_main_config, save_json  # noqa: E402
from benchmarks.embed_probe import (PickerEmbedder, Probe, best_threshold, fbeta, find_peaks, load_dataset,  # noqa: E402
                                    true_positive_flags)

CATEGORIES = ("correct", "same_duplicate", "same_offcentre", "other_centre", "other_offcentre", "filament", "membrane",
              "background")
GROUPS = {"off_centre_or_duplicate": (1, 2), "other_species": (3, 4), "filament_membrane": (5, 6), "background": (7,)}
INNER, OUTER = 0.5, 1.2
K = 20


def classify(pred: torch.Tensor, tp: torch.Tensor, number: int, centres: torch.Tensor, radii: torch.Tensor,
             numbers: torch.Tensor, masks=None):
    """``(category [N], species hit [N] (0 = none))`` of the picks ``pred`` (native zyx). ``masks``: ``[2, D, H, W]``
    bool, dilated filament and membrane masks."""
    cat = torch.full((len(pred),), 7, dtype=torch.long, device=pred.device)
    hit = torch.zeros(len(pred), dtype=torch.long, device=pred.device)
    if masks is not None and len(pred):
        i = pred.round().long()
        i = torch.minimum(i.clamp_min(0), torch.tensor(masks.shape[1:], device=pred.device) - 1)
        on = masks[:, i[:, 0], i[:, 1], i[:, 2]]
        cat[on[1]] = 6
        cat[on[0]] = 5
    for same in (False, True):  # the species itself has priority
        m = (numbers == number) == same
        if m.any() and len(pred):
            r, j = (torch.cdist(pred, centres[m]) / radii[m]).min(1)
            lo, hi = (1, 2) if same else (3, 4)
            near = r <= OUTER
            cat[near] = torch.where(r[near] <= INNER, lo, hi)
            hit[near] = numbers[m][j[near]]
    cat[tp] = 0
    hit[tp] = number
    return cat, hit


class FalsePicks(Probe):
    def __init__(self, *a, mask_dir: Path = None, mask_tol: float = 30.0, **kw):
        super().__init__(*a, **kw)
        self.mask_dir, self.mask_tol = mask_dir, mask_tol
        self.diam = {s.number: s.diameter_ang for s in self.species}
        self.splits_seen: List = []  # per split: (found, categories)
        self.scene: Dict = {}
        self.random: Dict = {}

    def _scene(self, name):
        """Centres, radii (native voxels), species numbers and dilated masks of one run."""
        if name in self.scene:
            return self.scene[name]
        import mrcfile
        from tomocpt.dataManager.scaling import read_apix

        run, dev = self.runs[name], self.device
        apix = float(read_apix(run.path))
        known = [(c, p) for c, p in run.coords.items() if c in self.diam and len(p)]
        pts = torch.as_tensor(np.concatenate([p for _, p in known]), dtype=torch.float32, device=dev)
        num = torch.as_tensor(np.concatenate([np.full(len(p), c) for c, p in known]), device=dev).long()
        rad = torch.as_tensor(np.concatenate([np.full(len(p), self.diam[c] / 2 / apix) for c, p in known]),
                              dtype=torch.float32, device=dev)
        masks = None
        with mrcfile.open(run.path, header_only=True) as h:
            shape = (int(h.header.nz), int(h.header.ny), int(h.header.nx))
        if self.mask_dir is not None:
            def read(kind):
                with mrcfile.open(self.mask_dir / kind / f"{name}.mrc") as h:
                    m = torch.from_numpy(np.asarray(h.data) > 0).to(dev).float()[None, None]
                w = int(round(self.mask_tol / apix))
                for a in range(3):  # separable cube dilation
                    k, pad = [1, 1, 1], [0, 0, 0]
                    k[a], pad[a] = 2 * w + 1, w
                    m = F.max_pool3d(m, k, stride=1, padding=pad)
                return m[0, 0] > 0
            masks = torch.stack([read("microtubule") | read("actin"), read("membrane")])
        self.scene = {name: (pts, rad, num, masks, shape)}  # one run at a time
        return self.scene[name]

    @torch.inference_mode()
    def _peaks(self, name, li, base, mean, queries, found) -> None:
        if not self.splits_seen or self.splits_seen[-1][0] is not found:
            self.splits_seen.append((found, {}))
        cats = self.splits_seen[-1][1]
        lm, run = self.cache[name][li], self.runs[name]
        pts, rad, num, masks, shape = self._scene(name)
        m = mean.map(lm.maps[base].to(self.device).float())
        dims, flat = m.shape[1:], m.flatten(1)
        rng = torch.Generator().manual_seed(0)
        uniform = (torch.rand(4000, 3, generator=rng) * torch.tensor(shape)).to(self.device)
        none = torch.zeros(len(uniform), dtype=torch.bool, device=self.device)
        queries = [q for q in queries if q[0][1] == K]
        for s in range(0, len(queries), 32):
            part = queries[s:s + 32]
            cos = (torch.stack([q for _, q in part]) @ flat).reshape(len(part), *dims)
            for (key, _), cm in zip(part, cos):
                c, d_vox = key[0], self.diam[key[0]] / lm.apix
                truth = run.coords.get(c, np.zeros((0, 3))) * lm.scale + lm.offset
                xyz, score = find_peaks(cm, d_vox)
                tp = true_positive_flags(xyz, truth, 0.25 * d_vox)
                native = torch.as_tensor((xyz - lm.offset) / lm.scale, dtype=torch.float32, device=self.device)
                cat, hit = classify(native, torch.as_tensor(tp, device=self.device), c, pts, rad, num, masks)
                found[(key, name)] = (score, tp, len(truth))
                cats[(key, name)] = (cat.cpu().numpy().astype(np.int8), hit.cpu().numpy().astype(np.int16))
                if key[2] == 0 and (c, name) not in self.random:
                    u = classify(uniform, none, c, pts, rad, num, masks)[0]
                    self.random[(c, name)] = np.bincount(u.cpu().numpy(), minlength=8) / len(u)

    def analyse(self, splits) -> Dict:
        counts: Dict = {}
        for (found, cats), (_, cal, tests) in zip(self.splits_seen, splits):
            for key in {k for k, _ in found}:
                def pool(names):
                    f = [found[(key, r)] for r in names]
                    g = [cats[(key, r)] for r in names]
                    return (np.concatenate([a for a, _, _ in f]), np.concatenate([b for _, b, _ in f]),
                            sum(n for _, _, n in f), np.concatenate([a for a, _ in g]), np.concatenate([b for _, b in g]))
                cs, ct, cn, cc, _ = pool(cal)
                if cn == 0:
                    continue
                ts, tt, tn, tc, th = pool(tests)
                thr = best_threshold(cs, ct, cn, 1.0)[0]
                e = counts.setdefault((key[0], key[2]), {"n_true": 0, "cat": np.zeros(8), "hit": Counter(), "present": 0,
                                                         "without": {g: np.zeros(2) for g in GROUPS}})
                on = ts >= thr
                e["n_true"] += tn
                e["present"] += int(tt.sum())
                e["cat"] += np.bincount(tc[on], minlength=8)
                e["hit"].update(th[on & ((tc == 3) | (tc == 4))].tolist())
                for g, ids in GROUPS.items():
                    a, b = ~np.isin(cc, ids), ~np.isin(tc, ids)
                    t = best_threshold(cs[a], ct[a], cn, 1.0)[0]
                    keep = b & (ts >= t)
                    e["without"][g] += (tt[keep].sum(), keep.sum())
        out: Dict = {}
        for (c, _), e in counts.items():
            if e["n_true"]:
                o = out.setdefault(c, {"rows": [], "hit": Counter()})
                o["hit"].update(e["hit"])
                n = max(e["cat"].sum(), 1)
                o["rows"].append({"n_true": e["n_true"], "n_pred": e["cat"].sum(), "recall": e["cat"][0] / e["n_true"],
                                  "recall_any_peak": e["present"] / e["n_true"],
                                  "f1": float(fbeta(e["cat"][0], e["cat"].sum(), e["n_true"], 1.0)),
                                  **{f"share_{k}": v / n for k, v in zip(CATEGORIES, e["cat"])},
                                  **{f"f1_without_{g}": float(fbeta(t, p, e["n_true"], 1.0))
                                     for g, (t, p) in e["without"].items()}})
        tests = {r for _, _, t in splits for r in t}
        res = {}
        for c, o in out.items():
            r = {k: float(np.mean([x[k] for x in o["rows"]])) for k in o["rows"][0]}
            rnd = np.mean([v for (s, n), v in self.random.items() if s == c and n in tests], axis=0)
            r.update({f"random_{k}": float(v) for k, v in zip(CATEGORIES, rnd)})
            r["top_hits"] = o["hit"].most_common(5)
            near = [n for h, n in o["hit"].items() if abs(np.log(self.diam[h] / self.diam[c])) <= np.log(1.25)]
            r["other_similar_size"] = sum(near) / max(sum(o["hit"].values()), 1)
            res[c] = r
        return res


def macro(per: Dict, only=None) -> Dict:
    rows = [r for c, r in per.items() if only is None or c in only]
    return {"n_species": len(rows), **{k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "top_hits"}}


def main(argv=None) -> None:
    from tomocpt.dataManager.scaling import plan_levels, read_apix

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--dataset", choices=["ds10490", "czii"], required=True)
    p.add_argument("--heldout", type=Path, default=None)
    p.add_argument("--n_ref", type=int, default=10)
    p.add_argument("--n_cal", type=int, default=10)
    p.add_argument("--n_test", type=int, default=40)
    p.add_argument("--feature", default="head_w", choices=["head_c", "dec2_c", "head_w", "dec2_w"])
    p.add_argument("--mask_tol", type=float, default=30.0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tomo_dir", type=Path, default=None, help="tomograms (default: the dataset's usual folder)")
    args = p.parse_args(argv)
    ds = args.dataset == "ds10490"
    args.split = REPO / "benchmarks/out/boss_20261122/split.json"
    args.tomo_dir = args.tomo_dir or REPO / ("data/filaments/10490/tomograms_denoised" if ds else "data/czii/tomograms")
    args.star = REPO / ("benchmarks/out/softmax_scope_20261115/boss_all_300runs.star" if ds
                        else "data/czii/coords/all_objects.star")
    with isolated_main_config():
        raw = torch.load(str(args.ckpt), map_location="cpu", weights_only=False)["hyper_parameters"]["config"]
    species, table, runs, splits, _ = load_dataset(args)
    levels = plan_levels(read_apix(next(iter(runs.values())).path), table, float(raw.train.scale.band_min_vox),
                         float(raw.train.scale.band_max_vox))
    device = _device()
    # the same ks and draws as the probe, so that the random references are the same
    probe = FalsePicks(species, runs, levels, device, 0, [1, 5, K], 3, mask_tol=args.mask_tol,
                       mask_dir=REPO / "data/filaments/10490/masks" if ds else None)
    probe.embed("model", PickerEmbedder(args.ckpt, device), list(runs))
    probe.picking(args.feature, splits)
    per = probe.analyse(splits)
    rep = {"ckpt": str(args.ckpt), "dataset": args.dataset, "feature": args.feature, "names": {s.number: s.name for s in species},
           "all": macro(per), "per_species": per}
    if args.heldout:
        held = set(json.loads(args.heldout.read_text())["heldout"])
        rep["heldout"], rep["training"] = macro(per, held), macro(per, set(per) - held)
    save_json(args.out / "false_picks.json", rep)
    _log(json.dumps(rep["all"]))


if __name__ == "__main__":
    main()
