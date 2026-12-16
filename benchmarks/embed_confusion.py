"""Which species the shape embedding confuses with which (DS-10490, true particle centres, no training).

For each species, the reference is the median of ``k`` embeddings at true centres in the reference runs
(``head_c`` feature of ``embed_probe``). Every true centre of the test runs is named by its nearest reference among
the species of its level. Reports the naming accuracy per species, by diameter, the confused pairs, and how close in
diameter a wrong name is (against a random wrong name). With ``--compare <ckpt>`` the same is done for a second
checkpoint (for example the boss picker, trained with labels of every species) to see whether its errors are the same.

Usage: python benchmarks/embed_confusion.py --ckpt <ckpt> --heldout <json> [--compare <ckpt>] --out <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.common import _device, _log, isolated_main_config, save_json  # noqa: E402
from benchmarks.embed_probe import PickerEmbedder, Probe, REPO as _R, load_dataset  # noqa: E402,F401


def name_centres(probe: Probe, refs, tests, k: int, draws: int, seed: int):
    """``{species: (true labels, predicted labels over draws)}`` arrays per level, pooled over the test runs."""
    rng = np.random.default_rng(seed)
    true, pred = [], []
    for li in range(len(probe.levels)):
        mean = probe._mean_embedding("head", li, refs)
        names = [s.number for s in probe.species if probe.level_of.get(s.number) == li]
        pools = {c: np.concatenate([probe.centres["head"][r][c] for r in refs if c in probe.centres["head"].get(r, {})] or
                                   [np.zeros((0, mean.shape[0]), np.float32)]) for c in names}
        order = [c for c in names if len(pools[c]) >= k]
        if not order:
            continue
        z, lab = [], []
        for r in tests:
            for c in order:
                e = probe.centres["head"][r].get(c)
                if e is not None and len(e):
                    z.append(torch.from_numpy(e))
                    lab.append(np.full(len(e), c))
        if not z:
            continue
        z = F.normalize(torch.cat(z).to(probe.device).float() - mean, dim=1)
        lab = np.concatenate(lab)
        for _ in range(draws):
            q = torch.stack([F.normalize(F.normalize(torch.from_numpy(pools[c][rng.choice(len(pools[c]), k, replace=False)])
                                                     .to(probe.device).float() - mean, dim=1).median(0).values, dim=0)
                             for c in order])
            pred.append(np.asarray(order)[(z @ q.T).argmax(1).cpu().numpy()])
            true.append(lab)
    return np.concatenate(true), np.concatenate(pred)


def analyse(true, pred, species, held):
    diam = {s.number: s.diameter_ang for s in species}
    names = {s.number: s.name for s in species}
    per = {}
    for c in np.unique(true):
        m = true == c
        wrong = pred[m][pred[m] != c]
        top = [(names[int(w)], float(n / m.sum())) for w, n in zip(*np.unique(wrong, return_counts=True))]
        top.sort(key=lambda t: -t[1])
        per[int(c)] = {"name": names[int(c)], "diameter": diam[int(c)], "heldout": int(c) in held, "n": int(m.sum()),
                       "acc": float((pred[m] == c).mean()), "top_confusions": top[:3]}
    err = pred != true
    ratio = np.abs(np.log(np.array([diam[int(p)] for p in pred[err]]) / np.array([diam[int(t)] for t in true[err]])))
    rng = np.random.default_rng(0)
    level_species = {}
    for t, p in zip(true, pred):
        level_species.setdefault(int(t), set()).add(int(p))
    pool = np.array([diam[int(c)] for c in np.unique(true)])
    rand = np.abs(np.log(rng.choice(pool, err.sum()) / np.array([diam[int(t)] for t in true[err]])))
    bins = [(0, 130), (130, 170), (170, 210), (210, 1e9)]
    by_size = {}
    for lo, hi in bins:
        for tag, sel in (("heldout", True), ("training", False)):
            v = [r["acc"] for r in per.values() if lo <= r["diameter"] < hi and r["heldout"] == sel]
            by_size[f"{tag} {lo}-{hi if hi < 1e9 else ''} A"] = (float(np.mean(v)) if v else float("nan"), len(v))
    return {"per_species": per, "by_size": by_size,
            "wrong_name_within_15pct_diameter": float((ratio < np.log(1.15)).mean()) if len(ratio) else float("nan"),
            "random_name_within_15pct_diameter": float((rand < np.log(1.15)).mean()) if len(rand) else float("nan"),
            "acc_heldout": float(np.mean([r["acc"] for r in per.values() if r["heldout"]])),
            "acc_training": float(np.mean([r["acc"] for r in per.values() if not r["heldout"]]))}


def run(ckpt: Path, args, held):
    from tomocpt.dataManager.scaling import plan_levels, read_apix

    args.ckpt = ckpt
    with isolated_main_config():
        raw = torch.load(str(ckpt), map_location="cpu", weights_only=False)["hyper_parameters"]["config"]
    band = (float(raw.train.scale.band_min_vox), float(raw.train.scale.band_max_vox))
    species, table, runs, splits, _ = load_dataset(args)
    refs, _, tests = splits[0]
    runs = {r: runs[r] for r in list(refs) + list(tests)}
    levels = plan_levels(read_apix(next(iter(runs.values())).path), table, *band)
    probe = Probe(species, runs, levels, _device(), args.seed, [args.k], args.draws)
    probe.embed("model", PickerEmbedder(ckpt, probe.device), list(runs))
    true, pred = name_centres(probe, refs, tests, args.k, args.draws, args.seed)
    return species, analyse(true, pred, species, held)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--compare", type=Path, default=None)
    p.add_argument("--heldout", type=Path, required=True)
    p.add_argument("--split", type=Path, default=REPO / "benchmarks/out/boss_20261122/split.json")
    p.add_argument("--tomo_dir", type=Path, default=REPO / "data/filaments/10490/tomograms_denoised")
    p.add_argument("--star", type=Path, default=REPO / "benchmarks/out/softmax_scope_20261115/boss_all_300runs.star")
    p.add_argument("--n_ref", type=int, default=10)
    p.add_argument("--n_test", type=int, default=40)
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--draws", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    args.dataset, args.n_cal = "ds10490", 0
    held = set(json.loads(args.heldout.read_text())["heldout"])
    report = {}
    for tag, ck in (("model", args.ckpt), ("compare", args.compare)):
        if ck is None:
            continue
        _, report[tag] = run(ck, args, held)
        report[tag]["ckpt"] = str(ck)
        _log(f"{tag}: held-out {report[tag]['acc_heldout']:.3f}, training {report[tag]['acc_training']:.3f}")
        save_json(args.out / "report.json", report)
    print(f"Wrote {args.out / 'report.json'}")


if __name__ == "__main__":
    main()
