#!/bin/bash
#SBATCH -J mmcows_cam24
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o logs/24_camera_only_%j.log
# Camera + weather + milk vs wearables (needs step 23 output and results/21_daily_features.csv).
#   sbatch scripts/24_camera_only_eval.sh
set -euo pipefail
ROOT=${HERDSTART_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}  # project folder
[[ -d $ROOT/scripts ]] || ROOT=${SLURM_SUBMIT_DIR:-$PWD}  # under sbatch: submit from the project folder
PY=${PYTHON:-python3}  # run inside the herdstat conda env (environment.yml)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" -I -u $ROOT/scripts/24_camera_only_eval.py
