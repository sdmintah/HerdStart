#!/bin/bash
# Submit the whole pipeline as two SLURM job arrays (run with BASH, not sbatch):
#   bash scripts/15_submit_pipeline.sh
#   bash 15_submit_pipeline.sh 6        # restart from step 06 (steps 03-05 already done)
#
#   array 1: steps 03-07, one at a time in order (%1) - each needs the previous one
#   array 2: steps 08-14 in parallel, starts only if every array-1 task succeeded
# Logs: logs/NN_<step>_<run>.log   (run = job id of array 1)
# Watch: squeue -u $USER      Dashboard afterwards: bash scripts/16_run_app.sh
set -euo pipefail
ROOT=${HERDSTART_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}  # project folder
[[ -d $ROOT/scripts ]] || ROOT=${SLURM_SUBMIT_DIR:-$PWD}  # under sbatch: submit from the project folder
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  echo "Run this with bash (it submits the arrays), not sbatch." >&2; exit 1
fi
S=$ROOT/scripts
FROM=${1:-3}

if (( FROM <= 7 )); then
  # submit held, write the "previous step done" marker if restarting mid-way, then release
  A=$(sbatch --parsable --hold --array=${FROM}-7%1 -J mmcows_03_07 "$S/15_run_step.sh")
  if (( FROM > 3 )); then
    mkdir -p $ROOT/results/.done
    touch "$ROOT/results/.done/$(printf "%02d" $((FROM - 1)))_${A}"
  fi
  scontrol release "$A"
  B=$(sbatch --parsable --dependency=afterok:$A --kill-on-invalid-dep=yes \
        --export=ALL,PIPELINE_RUN=$A --array=8-14 -J mmcows_08_14 "$S/15_run_step.sh")
  echo "Submitted run $A: steps 0${FROM}-07 (array $A, sequential) -> 08-14 (array $B, parallel)"
else
  B=$(sbatch --parsable --array=${FROM}-14 -J mmcows_08_14 "$S/15_run_step.sh")
  echo "Submitted steps ${FROM}-14 in parallel (array $B)"
fi
echo "Logs: $ROOT/logs/NN_<step>_<run>.log"
