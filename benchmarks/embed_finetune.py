"""Does shape-embedding pre-training help the picker? (Gate 11c, experiment E4 of ``docs/pretraining_overhaul_plan.md``)

The CZII picker (pipeline v2, scale-conditioned, softmax head) is trained with the same tomograms and settings from:

* ``scratch``: random weights;
* ``pretrained``: the embedding checkpoint, default fine-tuning rates (Swin x0.01, encoder x0.1);
* ``pretrained_uniform``: the same checkpoint, full learning rate everywhere (``train.fine_tune_lr=uniform``);
* ``scratch_head``, ``pretrained_head``: the first two with the boss picker's embedding head in use (contrastive loss
  with hard negatives, embedding cross-entropy, prototype residual). ``pretrained_head`` also starts from the
  checkpoint's embedding head; its width must be ``HEAD["embed_dim"]``.

In the first three arms only the network weights transfer and the picker has no embedding head.
``n`` training tomograms and one validation tomogram are drawn per seed, as in ``benchmarks/ssl_finetune.py``.
Training itself is not seeded, so single runs of one arm differ.

Usage::

    python benchmarks/embed_finetune.py --ckpt <embedding.ckpt> --out <dir> [--n_train 2] [--seeds 0]
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from benchmarks.common import TrainSettings, _log, evaluate_v2_arm, isolated_main_config, save_json, train_v2  # noqa: E402
from benchmarks.czii_multiclass import split_by_tomogram  # noqa: E402
from benchmarks.ssl_common import subset_trainset, tomogram_stems  # noqa: E402
from benchmarks.ssl_probe import DEFAULT_DIAMETERS, DEFAULT_NAMES, parse_classes  # noqa: E402

# The boss run's embedding settings (experiments/run_boss_ds10490.sh); the ramp follows the shorter LR warmup here.
HEAD = {"contrastive_weight": 0.1, "contrastive_warmup_steps": 256, "bank_max_age": 5000, "embed_dim": 128,
        "embed_ce_weight": 0.1, "prototype_head": True}
ARMS = {"scratch": (False, {}), "pretrained": (True, {}), "pretrained_uniform": (True, {"fine_tune_lr": "uniform"}),
        "scratch_head": (False, {"discriminative": HEAD}), "pretrained_head": (True, {"discriminative": HEAD})}
MODES = ("global_0.3", "calibrated")


def recipe(samples: int) -> dict:
    """The boss recipe's training settings at CZII size."""
    return {"augmentation": {"rotation_mode": "flips", "flip_p": 0.5}, "early_stop_rel_delta": 0.007,
            "early_stop_patience": 10, "lr_plateau_match_early_stop": True, "lr_plateau_patience": 5,
            "weight_averaging": "ema", "sampling": "on_the_fly", "lr_warmup_steps": 256,
            "otf": {"samples_per_epoch": samples}, "scale": {"band_max_vox": 37.0}}


def summary(per_class: dict, n_tests: int) -> dict:
    rows = per_class.values()
    return {**{k: float(np.mean([r[k] for r in rows])) for k in ("fbeta", "precision", "recall")},
            "fp_per_tomogram": sum(r["fp"] for r in rows) / n_tests, "tp": sum(r["tp"] for r in rows),
            "fn": sum(r["fn"] for r in rows)}


def render(runs: list) -> str:
    lines = ["# Fine-tuning the CZII picker from the shape embedding", "", "Macro over 6 species (beta 4).", ""]
    for mode in MODES:
        lines += [f"## Thresholds: {mode}", "", "| n_train | seed | arm | F-beta | precision | recall | false picks / tomogram |",
                  "|---|---|---|---|---|---|---|"]
        for r in runs:
            for arm, a in r["arms"].items():
                s = a["summary"][mode]
                lines.append(f"| {r['n_train']} | {r['seed']} | {arm} | {s['fbeta']:.3f} | {s['precision']:.3f} | "
                             f"{s['recall']:.3f} | {s['fp_per_tomogram']:.0f} |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--test_tomos", default="TS_5_4,TS_69_2")
    p.add_argument("--n_train", default="2")
    p.add_argument("--seeds", default="0")
    p.add_argument("--arms", default="scratch,pretrained,pretrained_uniform", help=f"Any of {', '.join(ARMS)}")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--samples", type=int, default=2048, help="Training crops per epoch")
    args = p.parse_args(argv)
    out = args.out.resolve()
    data, tests = split_by_tomogram(REPO / "data/czii/tomograms", REPO / "data/czii/coords/all_objects.star",
                                    args.test_tomos.split(","), out / "data")
    with isolated_main_config():  # every arm gets the architecture of the checkpoint
        net = torch.load(str(args.ckpt), map_location="cpu", weights_only=False)["hyper_parameters"]["config"].train.network.SwinUNETR
        swin = {"feature_size": int(net.feature_size), "decoder2_upsampling": str(getattr(net.decoder2_upsampling, "value", net.decoder2_upsampling))}
    classes, stems = parse_classes(DEFAULT_DIAMETERS, DEFAULT_NAMES), tomogram_stems(data.tomo_dir)
    runs = []
    for n in args.n_train.split(","):
        for seed in (int(s) for s in args.seeds.split(",")):
            k = len(stems) if n == "all" else int(n) + 1
            chosen = sorted(np.random.default_rng(seed).choice(stems, size=k, replace=False).tolist())
            run_dir = out / f"n{n}_seed{seed}"
            subset = subset_trainset(data.tomo_dir, data.star_path, chosen, run_dir / "train")
            base = TrainSettings(n_epochs=args.epochs, batch_size=args.batch_size, seed=seed, n_cpus=8,
                                 calibration_min_particles=20, class_head="softmax", swin=swin, extra=recipe(args.samples))
            row = {"n_train": n, "seed": seed, "tomograms": chosen, "arms": {}}
            runs.append(row)
            for arm in args.arms.split(","):
                warm, extra = ARMS[arm]
                _log(f"n{n} seed{seed}: training {arm} on {chosen}")
                ckpt = train_v2(run_dir / arm, run_dir / "v2_data", subset, classes,
                                dataclasses.replace(base, extra={**base.extra, **extra}), True,
                                args.ckpt.resolve() if warm else None)
                with isolated_main_config():
                    res = evaluate_v2_arm(ckpt, tests, classes, run_dir / arm / "predictions")
                res["ckpt"] = str(ckpt)
                res["summary"] = {m: summary(res["scoring"][m]["per_class"], len(tests)) for m in MODES}
                row["arms"][arm] = res
                _log(f"{arm}: {res['summary']}")
                save_json(out / "report.json", {"benchmark": "embed_finetune", "ckpt": str(args.ckpt),
                                                "settings": {k: str(v) for k, v in vars(args).items()}, "runs": runs})
                (out / "report.md").write_text(render(runs))


if __name__ == "__main__":
    main()
