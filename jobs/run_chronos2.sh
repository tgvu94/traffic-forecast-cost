#!/bin/sh
# usage: jobs/run_chronos2.sh <dataset...>   (a stopped run continues from its stored parts)
set -eu
. "$TFC_VENV_CHRONOS/bin/activate"
export HF_HUB_OFFLINE=1
for dataset in "$@"; do
  python -m methods.chronos2.adapter --dataset "$dataset"
  python -m core.score "$TFC_OUT/$dataset/chronos2/zeroshot"
done
