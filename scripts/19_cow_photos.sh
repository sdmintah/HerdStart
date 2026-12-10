#!/bin/bash
#SBATCH -J mmcows_photos
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:30:00
#SBATCH -o logs/19_cow_photos_%j.log
# Profile pictures for the HerdStat app (CPU, a few minutes).
#   sbatch scripts/19_cow_photos.sh
set -euo pipefail
ROOT=${HERDSTART_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}  # project folder
[[ -d $ROOT/scripts ]] || ROOT=${SLURM_SUBMIT_DIR:-$PWD}  # under sbatch: submit from the project folder
PY=${PYTHON:-python3}  # run inside the herdstat conda env (environment.yml)
"$PY" -I $ROOT/scripts/19_cow_photos.py
