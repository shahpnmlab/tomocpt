#!/usr/bin/env bash
# Gate 11d: short shape-embedding pre-trainings that differ in one setting, each with the probes and the false-pick
# analysis. Usage: experiments/run_embed_ablation.sh <out dir> <epochs> <arm>[:key=value[,key=value]] ...
#   e.g. ... benchmarks/out/embed_heat_20261215 20 heat:embedding.species_heatmap_weight=1.0
set -uo pipefail
OUT=$1; EPOCHS=$2; shift 2
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"; export PYTHONPATH=$REPO
export PYTHON=${PYTHON:-python}
HELD=$REPO/experiments/configs/ds10490_heldout_species.json
for spec in "$@"; do
  arm=${spec%%:*}; keys=(); [[ $spec == *:* ]] && IFS=, read -ra keys <<< "${spec#*:}"
  [[ -e $OUT/$arm/done ]] && continue
  experiments/run_embed_ds10490.sh "$OUT/$arm" n_epochs="$EPOCHS" ${keys[@]+"${keys[@]}"} || { echo "$arm FAILED"; continue; }
  CKPT=$(ls -t "$OUT/$arm"/model/embed/checkpoints/*.ckpt | head -1)
  ok=1
  for d in ds10490 czii; do
    "$PYTHON" -W ignore benchmarks/embed_false_picks.py --ckpt "$CKPT" --dataset $d --heldout "$HELD" $([[ $d == ds10490 && -n ${DS10490_TOMOS:-} ]] && echo --tomo_dir "$DS10490_TOMOS") $([[ $d == czii && -n ${CZII_TOMOS:-} ]] && echo --tomo_dir "$CZII_TOMOS") --out "$OUT/$arm/false_picks_$d" || ok=0
  done
  [[ $ok == 1 ]] && touch "$OUT/$arm/done"
  echo "$arm finished (false-pick analysis ok: $ok)"
done
