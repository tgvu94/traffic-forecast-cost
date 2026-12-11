#!/bin/sh
# usage: jobs/run_flexst.sh <dataset...>   (one run with no fit, then a fit on 7 days with seeds 0 1 2)
set -eu
. "$TFC_VENV_BASICTS/bin/activate"
for dataset in "$@"; do
  python methods/flexst/run.py --dataset "$dataset" --mode eval
  python -m core.score "$TFC_OUT/$dataset/flexst/nofit"
  for seed in 0 1 2; do
    python methods/flexst/run.py --dataset "$dataset" --mode finetune --days 7 --seed "$seed"
    python -m core.score "$TFC_OUT/$dataset/flexst/days7_s$seed"
  done
done
