#!/bin/bash
# Submit step 23 (GPU, 15 days in parallel) and step 24 (CPU) to start when all of 23 succeeded.
#   bash scripts/23_submit.sh
set -euo pipefail
ROOT=${HERDSTART_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}  # project folder
[[ -d $ROOT/scripts ]] || ROOT=${SLURM_SUBMIT_DIR:-$PWD}  # under sbatch: submit from the project folder
S=$ROOT/scripts
j=$(sbatch --parsable $S/23_camera_all_days.sh)
k=$(sbatch --parsable --dependency=afterok:$j $S/24_camera_only_eval.sh)
echo "23 camera (array): $j   24 evaluation: $k (waits for $j)"
echo "logs: $ROOT/logs/23_camera_${j}_*.log, 24_camera_only_${k}.log"
