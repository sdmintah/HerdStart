#!/bin/bash
# Launch the separate WEB layout of HerdStart (the phone app is 16_run_app.sh) (light; reads results/, writes results/16_feedback.csv)
#   bash scripts/16_run_app.sh
# Open http://localhost:8502 (forward the port if the app runs on a remote machine). Ctrl-C to stop.
PY=${PYTHON:-python3}  # run inside the herdstat conda env (environment.yml)
PORT=${1:-8502}
ROOT=${HERDSTART_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}  # project folder
[[ -d $ROOT/scripts ]] || ROOT=${SLURM_SUBMIT_DIR:-$PWD}  # under sbatch: submit from the project folder
cd "$ROOT"; mkdir -p logs
"$PY" -I -W ignore::RuntimeWarning -m streamlit run scripts/16_app_web.py \
  --server.port "$PORT" --server.address localhost --server.headless true \
  --theme.base light --theme.primaryColor '#6b8f5e' --theme.backgroundColor '#f7f3ea' \
  --theme.secondaryBackgroundColor '#ece4d4' --theme.textColor '#3b3a30' \
  --browser.gatherUsageStats false 2>&1 | tee logs/16_app_web.log
