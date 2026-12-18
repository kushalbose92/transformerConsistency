#!/bin/bash
# One-time data preparation (needs internet; run on the login node).
# All data goes to /scratch/work/bosek1/datasets (hyptrans/paths.py), never into this project.
# Graph pickles (ZINC, SBM_PATTERN, SBM_CLUSTER) are already there; their processed cache is built automatically by the first graph_transformer.py run.
set -e
cd "$(dirname "$0")"
VENV=${VENV:-/scratch/work/bosek1/gnn}
[ -z "${VIRTUAL_ENV:-}" ] && source "$VENV/bin/activate"
python prepare_vision_data.py
python prepare_language_data.py
