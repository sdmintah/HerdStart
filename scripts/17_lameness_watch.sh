#!/bin/bash
#SBATCH -J mmcows_lameness
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -o logs/17_lameness_watch_%j.log
# Behaviour-based lameness watch (CPU, a few minutes). Needs results from steps 03-05.
#   sbatch scripts/17_lameness_watch.sh
set -euo pipefail
ROOT=${HERDSTART_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}  # project folder
[[ -d $ROOT/scripts ]] || ROOT=${SLURM_SUBMIT_DIR:-$PWD}  # under sbatch: submit from the project folder
PY=${PYTHON:-python3}  # run inside the herdstat conda env (environment.yml)
"$PY" -I $ROOT/scripts/17_lameness_watch.py
