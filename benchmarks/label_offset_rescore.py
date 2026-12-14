"""Scores finished ``embed_finetune`` runs on the CZII labels as stored and on labels moved onto the particles (Gate 12).

The same offset is used for every run: the one measured by hand on 5 and 14 Nov 2026, before ``train.label_registration``
existed, so no arm's own estimate enters its score. Reports, per run, F-beta and false picks on both label sets and the
median score of the matched picks.

Usage: python benchmarks/label_offset_rescore.py --out <json> <report.json> [<report.json> ...]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

OFFSET_XYZ = np.array([-0.43, -0.45, -1.50])  # native CZII voxels, particle minus label


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reports", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--test_tomos", default="TS_5_4,TS_69_2")
    a = p.parse_args(argv)
    from benchmarks.common import _device, _infer_config, isolated_main_config
    from benchmarks.czii_multiclass import split_by_tomogram
    from tomocpt.metrics import match_points, prf_beta
    from tomocpt.networks.inference import InferenceModel
    from tomocpt.predict.calibration import read_calibration
    from tomocpt.predict.multiclass import peaks_from_class_maps, predict_class_maps, resolve_thresholds

    a.out.parent.mkdir(parents=True, exist_ok=True)
    _, tests = split_by_tomogram(REPO / "data/czii/tomograms", REPO / "data/czii/coords/all_objects.star",
                                 a.test_tomos.split(","), a.out.parent / "rescore_data")
    dev, res = _device(), []
    for rep in a.reports:
        for run in json.loads(rep.read_text())["runs"]:
            for arm, r in run["arms"].items():
                with isolated_main_config():
                    m = InferenceModel.load_from_checkpoint(str(r["ckpt"]), map_location=dev, strict=True).eval()
                    table, cfg = m.class_table(), _infer_config(a.out.parent, confidence_threshold=0.3, cross_class_nms=True)
                    maps = [predict_class_maps(m, t.path, cfg, dev, classes=list(range(len(table)))) for t in tests]
                row = {"seed": run["seed"], "n_train": run["n_train"], "arm": arm}
                cal = {c: v[0] for c, v in resolve_thresholds(table, cfg, read_calibration(r["ckpt"])).items()}
                for mode, thr in (("global_0.3", {c: 0.3 for c in range(len(table))}), ("calibrated", cal)):
                    picks = [peaks_from_class_maps(mp, table, apix, cfg, thr, t.path.stem, dev)[0]
                             for (mp, apix), t in zip(maps, tests)]
                    for labels, off in (("stored", 0 * OFFSET_XYZ), ("moved", OFFSET_XYZ)):
                        per, scores = {}, []
                        for c, k in enumerate(table):
                            tp = fp = fn = 0
                            for q, t in zip(picks, tests):
                                q = np.asarray(q.get(c, np.zeros((0, 4)))).reshape(-1, 4)
                                i, f, n = match_points(q[:, [2, 1, 0]], t.coords.get(k.number, np.zeros((0, 3))) + off,
                                                       0.5 * k.diameter_ang / (2 * t.apix))
                                tp, fp, fn = tp + len(i), fp + len(f), fn + len(n)
                                scores += q[i[:, 0], 3].tolist()
                            per[k.name] = {**prf_beta(tp, fp, fn, beta=4.0), "tp": tp, "fp": fp, "fn": fn}
                        row[f"{mode}/{labels}"] = {
                            "fbeta": float(np.mean([v["fbeta"] for v in per.values()])),
                            "fp_per_tomogram": sum(v["fp"] for v in per.values()) / len(tests),
                            "median_score": float(np.median(scores)) if scores else None, "per_class": per}
                res.append(row)
                a.out.write_text(json.dumps(res, indent=1))
                print(row["seed"], arm, {k: (round(v["fbeta"], 3), v["fp_per_tomogram"], v["median_score"])
                                         for k, v in row.items() if isinstance(v, dict)}, flush=True)


if __name__ == "__main__":
    main()
