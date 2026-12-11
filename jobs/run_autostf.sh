#!/bin/sh
# usage: jobs/run_autostf.sh <dataset...>   (EPOCHS=n gives a short run with one seed, for a projection of the cost)
set -eu
. "$TFC_VENV_BASICTS/bin/activate"
for dataset in "$@"; do
  # The released batch size of 64 needs more than 40 GB of GPU memory at 716 sensors.
  batch=""; [ "$dataset" = sd ] && batch="--batch-size 32"
  if [ -n "${EPOCHS:-}" ]; then
    python methods/autostf/run.py --dataset "$dataset" --phase search $batch --epochs "$EPOCHS"
    python methods/autostf/run.py --dataset "$dataset" --phase train $batch --seed 0 --epochs "$EPOCHS"
    python -m core.score "$TFC_OUT/$dataset/autostf/s0_e$EPOCHS"
    continue
  fi
  python methods/autostf/run.py --dataset "$dataset" --phase search $batch
  for seed in 0 1 2; do
    python methods/autostf/run.py --dataset "$dataset" --phase train $batch --seed "$seed"
    python -m core.score "$TFC_OUT/$dataset/autostf/s$seed"
  done
done
