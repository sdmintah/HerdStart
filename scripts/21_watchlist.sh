#!/bin/bash
#SBATCH -J mmcows_watchlist
#SBATCH -c 4
#SBATCH --mem=40G
#SBATCH -t 02:00:00
#SBATCH -o logs/21_watchlist_%j.log
# Morning cow watchlist (team model in scripts/lib/). Reads the raw sensor data
# directly, so it does not depend on steps 03-14.
#   a) neck activity per minute from the 10 Hz neck IMU, 4 cows at a time -> results/21_neck_activity/
#      (skipped if all 10 files already exist; delete the folder to rebuild)
#   b) 21_watchlist.py           -> daily features, watchlist, herd panel
#   c) 22_watchlist_evaluate.py  -> injection test by sensor set, real milk drops, figure
#   sbatch scripts/21_watchlist.sh
set -euo pipefail
ROOT=${HERDSTART_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}  # project folder
[[ -d $ROOT/scripts ]] || ROOT=${SLURM_SUBMIT_DIR:-$PWD}  # under sbatch: submit from the project folder
PY=${PYTHON:-python3}  # run inside the herdstat conda env (environment.yml)
S=$ROOT/scripts
N=$ROOT/results/21_neck_activity
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

mkdir -p "$N"
if (( $(ls "$N"/C*.csv.gz 2>/dev/null | wc -l) < 10 )); then
  echo "$(date '+%F %T') neck activity"
  printf "C%02d\n" $(seq 1 10) | xargs -P 4 -I{} "$PY" -I -u "$S/lib/neck_activity.py" {}
else
  echo "neck activity already built in $N - skipping"
fi
echo "$(date '+%F %T') 21_watchlist";          "$PY" -I -u "$S/21_watchlist.py"
echo "$(date '+%F %T') 22_watchlist_evaluate"; "$PY" -I -u "$S/22_watchlist_evaluate.py"
echo "$(date '+%F %T') DONE"
