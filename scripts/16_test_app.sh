#!/bin/bash
#SBATCH -J herdstart_test
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 01:30:00
#SBATCH -o logs/16_test_app_%j.log
# Open HerdStart headlessly in every view x tab x data setup and report errors (no browser).
#   sbatch scripts/16_test_app.sh
#   then: grep -E "^ERROR|OK, " logs/16_test_app_<job>.log
set -euo pipefail
ROOT=${HERDSTART_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}  # project folder
[[ -d $ROOT/scripts ]] || ROOT=${SLURM_SUBMIT_DIR:-$PWD}  # under sbatch: submit from the project folder
PY=${PYTHON:-python3}  # run inside the herdstat conda env (environment.yml)
export OMP_NUM_THREADS=1
"$PY" -I -u $ROOT/scripts/16_test_app.py 2>&1 | grep -v -E "^\s*pass$|Warning"
