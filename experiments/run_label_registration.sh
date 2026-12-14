#!/usr/bin/env bash
# Gate 12: does train.label_registration help the CZII picker? The E4 recipe (2 training tomograms, seeds 0-2), from the
# shape embedding and from scratch; the reference runs are in embed_finetune_20261213 of the same benchmarks/out.
# Usage: run_label_registration.sh <benchmarks/out dir> <output dir>; PYTHON = interpreter
set -euo pipefail
cd "$(dirname "$0")/.."
B=$(realpath "$1"); O=$2; PY=${PYTHON:-python}
mkdir -p "$O"; O=$(realpath "$O")
for seed in 0 1 2; do
  "$PY" benchmarks/embed_finetune.py --ckpt "$B/embed_ds10490_20261212/model/embed/checkpoints/weights.ckpt" \
    --out "$O/seed$seed" --seeds "$seed" --arms pretrained_reg,scratch_reg
done
R="$B/embed_finetune_20261213"
"$PY" benchmarks/label_offset_rescore.py --out "$O/rescore.json" "$O"/seed{0,1,2}/report.json \
  "$R/run/report.json" "$R/run_seeds12/report.json"
