#!/bin/bash
#SBATCH -J herdstart_hourly28
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 00:15:00
#SBATCH -o logs/28_mockup_hourly_%j.log
# Step 28: hourly lying / eating / drinking / temperature for the mockup's "Her day" heatmap.
#   sbatch scripts/28_mockup_hourly.sh
set -euo pipefail
ROOT=${HERDSTART_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}  # project folder
[[ -d $ROOT/scripts ]] || ROOT=${SLURM_SUBMIT_DIR:-$PWD}  # under sbatch: submit from the project folder
"${PYTHON:-python3}" -I -u $ROOT/scripts/28_mockup_hourly.py
