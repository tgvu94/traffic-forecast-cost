#!/bin/sh
# usage: jobs/run_basicts.sh <model> <dataset...>   (seeds 0 1 2; a finished run is skipped, a stopped run continues)
set -eu
. "$TFC_VENV_BASICTS/bin/activate"
model=$1; shift
for dataset in "$@"; do
  for seed in 0 1 2; do
    python -m methods.basicts.run --model "$model" --dataset "$dataset" --seed "$seed" 2>&1 | grep -v "it/s\|s/it"
    python -m core.score "$TFC_OUT/$dataset/$model/s$seed"
  done
done
