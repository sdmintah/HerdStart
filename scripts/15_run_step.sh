#!/bin/bash
#SBATCH -J mmcows_step
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 03:00:00
#SBATCH -o logs/mmcows_%A_%a.out
# Array worker: SLURM_ARRAY_TASK_ID = step number (3..14). Submitted by 15_submit_pipeline.sh.
# Log per step: logs/NN_<step>_<arrayjobid>.log
PY=${PYTHON:-python3}  # run inside the herdstat conda env (environment.yml)
set -euo pipefail
ROOT=${HERDSTART_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}  # project folder
[[ -d $ROOT/scripts ]] || ROOT=${SLURM_SUBMIT_DIR:-$PWD}  # under sbatch: submit from the project folder

S=$ROOT/scripts
L=$ROOT/logs
R=$ROOT/results
declare -A STEP=([3]=03_build_minute_table [4]=04_behavior_classifier [5]=05_daily_table
                 [6]=06_heat_sensitivity [7]=07_daily_flags [8]=08_evaluation
                 [9]=09_camera_vs_wearable [10]=10_location_heat
                 [11]=11_production_weather [12]=12_workflow_diagram
                 [13]=13_yield_alerts_timing [14]=14_camera_replay)
i=${SLURM_ARRAY_TASK_ID:?run via 15_submit_pipeline.sh}
step=${STEP[$i]}
JOB=${SLURM_ARRAY_JOB_ID}
RUN=${PIPELINE_RUN:-$JOB}          # id shared by both arrays of one pipeline run
log="$L/${step}_${RUN}.log"
mkdir -p "$R/.done"

# sequential stage (03-07): refuse to run on stale inputs if the previous step failed
if (( i >= 4 && i <= 7 )); then
  prev=$(printf "%02d" $((i - 1)))
  [[ -f "$R/.done/${prev}_${RUN}" ]] || { echo "previous step $prev did not finish in run $RUN" > "$log"; exit 1; }
fi

echo "$(date '+%F %T') START $step on $(hostname) (run $RUN, task $i)" > "$log"
"$PY" -I "$S/$step.py" >> "$log" 2>&1
echo "$(date '+%F %T') DONE $step" >> "$log"
touch "$R/.done/$(printf "%02d" $i)_${RUN}"
