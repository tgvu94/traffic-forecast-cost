#!/bin/sh
# usage: jobs/submit.sh <hours> <name> <command...>   (TEST_ONLY=1 submits nothing; SBATCH_EXTRA adds flags for one call)
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
. "$root/env.local.sh"
MAX_JOBS=5
MAX_HOURS=${MAX_HOURS:-8}
hours=$1; name=$2; shift 2
if [ "$hours" -gt "$MAX_HOURS" ]; then echo "refused: more than $MAX_HOURS h" >&2; exit 1; fi
mine=$(squeue -u "$USER" -h -r | wc -l)
if [ "$mine" -ge "$MAX_JOBS" ] && [ -z "${TEST_ONLY:-}" ]; then echo "refused: $mine jobs in the queue (cap $MAX_JOBS)" >&2; exit 1; fi
mkdir -p "$TFC_OUT/slurm"
sbatch ${TEST_ONLY:+--test-only} $TFC_SBATCH_FLAGS ${SBATCH_EXTRA:-} --time="$hours:00:00" --job-name="$name" \
  --output="$TFC_OUT/slurm/%x-%j.out" --chdir="$root" --export=ALL \
  --wrap ". $root/env.local.sh; $*"
