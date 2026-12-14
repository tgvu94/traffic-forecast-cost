#!/bin/sh
# usage: jobs/run_autostf.sh <dataset...>   (EPOCHS=n gives a short run with one seed, for a projection of the cost)
# ONLY=search stops after the search; SEEDS="1" trains the given seeds only.
# NEW_SCHEDULE=1 trains with a new optimizer and learning-rate schedule (tag s<seed>_newlr).
set -eu
. "$TFC_VENV_BASICTS/bin/activate"
for dataset in "$@"; do
  # The released batch size of 64 does not fit in 40 GB of GPU memory at 524 sensors or more.
  batch=""; case "$dataset" in sd|chengdu) batch="--batch-size 32" ;; esac
  if [ -n "${EPOCHS:-}" ]; then
    python methods/autostf/run.py --dataset "$dataset" --phase search $batch --epochs "$EPOCHS"
    python methods/autostf/run.py --dataset "$dataset" --phase train $batch --seed 0 --epochs "$EPOCHS"
    python -m core.score "$TFC_OUT/$dataset/autostf/s0_e$EPOCHS"
    continue
  fi
  python methods/autostf/run.py --dataset "$dataset" --phase search $batch
  [ "${ONLY:-}" = search ] && continue
  for seed in ${SEEDS:-0 1 2}; do
    python methods/autostf/run.py --dataset "$dataset" --phase train $batch --seed "$seed" ${NEW_SCHEDULE:+--new-schedule}
    python -m core.score "$TFC_OUT/$dataset/autostf/s$seed${NEW_SCHEDULE:+_newlr}"
  done
done
