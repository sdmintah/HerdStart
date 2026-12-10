#!/bin/bash
#SBATCH -J mmcows_fc25
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH -o logs/25_forecast_eval_%j.log
# Step 25b: score the "tomorrow" decisions with the forecasts actually issued in July 2023.
# First, on a machine with internet access (~100 kB):
#   python -I scripts/25_forecast_download.py
# then:
#   sbatch scripts/25_forecast_eval.sh
set -euo pipefail
ROOT=${HERDSTART_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}  # project folder
[[ -d $ROOT/scripts ]] || ROOT=${SLURM_SUBMIT_DIR:-$PWD}  # under sbatch: submit from the project folder
PY=${PYTHON:-python3}  # run inside the herdstat conda env (environment.yml)
R=$ROOT/results
[[ -s $R/25_forecasts_hourly.csv ]] || { echo "run 25_forecast_download.py first (needs internet)"; exit 1; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" -I -u $ROOT/scripts/25_forecast_eval.py
