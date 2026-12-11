#!/bin/sh
# usage: jobs/run_autostf.sh <dataset...>   (EPOCHS=n gives a short run with one seed, for a projection of the cost)
set -eu
. "$TFC_VENV_BASICTS/bin/activate"
for dataset in "$@"; do
  if [ -n "${EPOCHS:-}" ]; then
    python methods/autostf/run.py --dataset "$dataset" --phase search --epochs "$EPOCHS"
    python methods/autostf/run.py --dataset "$dataset" --phase train --seed 0 --epochs "$EPOCHS"
    python -m core.score "$TFC_OUT/$dataset/autostf/s0_e$EPOCHS"
    continue
  fi
  python methods/autostf/run.py --dataset "$dataset" --phase search
  for seed in 0 1 2; do
    python methods/autostf/run.py --dataset "$dataset" --phase train --seed "$seed"
    python -m core.score "$TFC_OUT/$dataset/autostf/s$seed"
  done
done
