#!/bin/sh
# usage: jobs/run_basicts.sh <model> <dataset...>   (seeds 0 1 2; a finished run is skipped, a stopped run continues)
#        env DAYS="1 2 4" SEEDS=0 jobs/run_basicts.sh <model> <dataset...>   (a training on the first days of the training part)
#        CHECKS=20 with DAYS gives at most 20 checks of the stop part in the gradient steps of one full epoch
set -eu
. "$TFC_VENV_BASICTS/bin/activate"
model=$1; shift
for dataset in "$@"; do
  for seed in ${SEEDS:-0 1 2}; do
    for days in ${DAYS:-full}; do
      budget=; tag=s$seed
      if [ "$days" != full ]; then budget="--days $days ${CHECKS:+--checks $CHECKS}"; tag=days${days}_s$seed${CHECKS:+_finestop}; fi
      python -m methods.basicts.run --model "$model" --dataset "$dataset" --seed "$seed" $budget 2>&1 | grep -v "it/s\|s/it"
      python -m core.score "$TFC_OUT/$dataset/$model/$tag"
    done
  done
done
