#!/bin/sh
# A short run of each search method at each dataset, to project the cost of the full runs.
set -eu
EPOCHS=3 jobs/run_autostf.sh "$@"
EPOCHS=3 RANKS=0 SOURCES=random jobs/run_autoctspp.sh "$@"
. "$TFC_VENV_BASICTS/bin/activate"
python methods/autoctspp/run.py --dataset "$1" --phase search
