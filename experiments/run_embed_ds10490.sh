#!/usr/bin/env bash
# Gate 11c: shape-embedding pre-training on DS-10490 (32 held-out species), then the probe on DS-10490 and CZII.
# Reads the tomogram store of the boss run (experiments/run_boss_ds10490.sh) as it is, or the one in $BOSS.
# DS10490_TOMOS: other DS-10490 tomograms for the probe (e.g. data/filaments/10490/tomograms_denoised).
# CZII_TOMOS: folder of CZII tomograms for the probe, needed when others were trained on (experiments/prepare_embed_joint.py);
# scored at k = 1 and 5, because few tomograms do not hold 20 references of every species.
# decoder2 upsamples by interpolation (no checkerboard in the embeddings, plan 5.9); override with
# network.SwinUNETR.decoder2_upsampling=transposed.
# Usage: experiments/run_embed_ds10490.sh <out dir> [key=value overrides of `tomocpt train`]
set -euo pipefail
OUT=$1; shift
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"; export PYTHONPATH=$REPO
PY=${PYTHON:-python}
BOSS=${BOSS:-$REPO/benchmarks/out/boss_20261122/run/joint}
HELD=$REPO/experiments/configs/ds10490_heldout_species.json
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
$PY - "$BOSS/config.yaml" "$OUT" "$HELD" <<'P'
import sys, yaml
src, out, held = sys.argv[1:]
c = yaml.safe_load(open(src))
t = c["train"]
for k in ("particles", "discriminative", "chunk_sampling", "repeat_factor_threshold", "repeat_factor_max"):
    t.pop(k, None)
t.update(mode="embedding", model_dir=f"{out}/model", experiment_name="embed", lr_warmup_steps=1024, n_epochs=60,
         embedding={"heldout_species": held, "embed_dim": 128})
t.setdefault("network", {}).setdefault("SwinUNETR", {})["decoder2_upsampling"] = "interpolate"  # plan 5.9
yaml.safe_dump(c, open(f"{out}/config.yaml", "w"), sort_keys=False, width=10 ** 9)
P
$PY -W ignore -m tomocpt.main train --config_file "$OUT/config.yaml" "$@" 2>&1 | tee "$OUT/train.log"
CKPT=$(ls -t "$OUT"/model/embed/checkpoints/*.ckpt | head -1)
$PY -W ignore benchmarks/embed_probe.py --ckpt "$CKPT" --dataset ds10490 --n_test 40 --arms model --heldout "$HELD" ${DS10490_TOMOS:+--tomo_dir "$DS10490_TOMOS"} --out "$OUT/probe_ds10490"
$PY -W ignore benchmarks/embed_probe.py --ckpt "$CKPT" --dataset czii ${CZII_TOMOS:+--tomo_dir "$CZII_TOMOS" --ks 1,5} --arms model --out "$OUT/probe_czii"
