#!/bin/sh
# usage: jobs/run_chronos2.sh <dataset...>   (a stopped run continues from its stored parts)
#        env CONTEXT_DAYS="7 14" jobs/run_chronos2.sh <dataset...>   (the days of context; 7 without it)
#        WINDOWS_PER_FORWARD=1 lowers the memory; the forecast does not depend on it
set -eu
. "$TFC_VENV_CHRONOS/bin/activate"
export HF_HUB_OFFLINE=1
for dataset in "$@"; do
  for days in ${CONTEXT_DAYS:-7}; do
    tag=zeroshot; [ "$days" = 7 ] || tag=zeroshot_context${days}d
    python -m methods.chronos2.adapter --dataset "$dataset" --context-days "$days" ${WINDOWS_PER_FORWARD:+--windows-per-forward $WINDOWS_PER_FORWARD}
    python -m core.score "$TFC_OUT/$dataset/chronos2/$tag"
  done
done
