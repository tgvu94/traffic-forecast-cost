#!/bin/sh
# usage: jobs/run_autoctspp.sh <dataset...>
# EPOCHS=n RANKS="0" SOURCES="random" gives a short run for a projection of the cost.
set -eu
. "$TFC_VENV_BASICTS/bin/activate"
epochs=${EPOCHS:-100}
for dataset in "$@"; do
  for source in ${SOURCES:-searched random}; do
    [ "$source" = searched ] && python methods/autoctspp/run.py --dataset "$dataset" --phase search
    for rank in ${RANKS:-0 1 2 3 4}; do
      python methods/autoctspp/run.py --dataset "$dataset" --phase train --source "$source" --rank "$rank" --seed 0 --epochs "$epochs"
    done
    if [ -z "${RANKS:-}" ]; then
      for seed in 1 2; do
        python methods/autoctspp/run.py --dataset "$dataset" --phase train --source "$source" --rank best --seed "$seed" --epochs "$epochs"
      done
    fi
  done
  for run in "$TFC_OUT/$dataset"/autoctspp/*/ "$TFC_OUT/$dataset"/random_search/*/; do
    [ -f "$run/run.json" ] && [ ! -f "$run/score.json" ] && python -m core.score "$run"
  done
done
