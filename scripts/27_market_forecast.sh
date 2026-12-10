#!/bin/bash
#SBATCH -J herdstart_mkt27
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:20:00
#SBATCH -o logs/27_market_forecast_%j.log
# Step 27b: weekly Class III/IV equivalents, next-week forecast + backtest, month outlook.
# First, on a machine with internet access (public USDA data, no login or key):
#   python -I scripts/27_market_download.py
# then:
#   sbatch scripts/27_market_forecast.sh
set -euo pipefail
ROOT=${HERDSTART_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}  # project folder
[[ -d $ROOT/scripts ]] || ROOT=${SLURM_SUBMIT_DIR:-$PWD}  # under sbatch: submit from the project folder
PY=${PYTHON:-python3}  # run inside the herdstat conda env (environment.yml)
R=$ROOT/results
[[ -s $R/27_ndpsr_weekly.csv ]] || { echo "run 27_market_download.py first (needs internet)"; exit 1; }
"$PY" -I -u $ROOT/scripts/27_market_forecast.py
