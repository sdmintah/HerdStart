#!/bin/bash
#SBATCH -J mmcows_inspect
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -o logs/02_inspect_sensor_data_%j.txt
# Submit after 01_unzip_core.sh finishes:
#   sbatch scripts/02_inspect_sensor_data.sh
# or chain it:  sbatch --dependency=afterok:<unzip_jobid> .../02_inspect_sensor_data.sh
PY=${PYTHON:-python3}  # run inside the herdstat conda env (environment.yml)
set -euo pipefail
ROOT=${HERDSTART_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}  # project folder
[[ -d $ROOT/scripts ]] || ROOT=${SLURM_SUBMIT_DIR:-$PWD}  # under sbatch: submit from the project folder
"$PY" -I $ROOT/scripts/02_inspect_sensor_data.py
