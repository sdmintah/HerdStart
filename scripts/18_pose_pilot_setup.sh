#!/bin/bash
# One-time setup for the posture pilot - run once on a machine with internet access:
#   bash scripts/18_pose_pilot_setup.sh
# 1) creates the 'herdstat-gpu' conda env (PyTorch + transformers)
# 2) downloads the ViTPose++ weights to CDA_2026/models/ (so the GPU job needs no internet)
set -euo pipefail
ROOT=${HERDSTART_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}  # project folder
[[ -d $ROOT/scripts ]] || ROOT=${SLURM_SUBMIT_DIR:-$PWD}  # under sbatch: submit from the project folder
BASE=$ROOT
ENV=herdstat-gpu
MODEL_ID=usyd-community/vitpose-plus-base
MODEL_DIR=$BASE/models/vitpose-plus-base
export PYTHONNOUSERSITE=1
mkdir -p "$BASE/logs" "$BASE/models"

if conda env list | awk '{print $1}' | grep -qx "$ENV"; then
  echo "env '$ENV' exists - updating"
  conda env update -n "$ENV" -f "$BASE/environment_gpu.yml" --prune
else
  echo "creating env '$ENV' (several minutes)"
  conda env create -f "$BASE/environment_gpu.yml"
fi
PY=$(conda run -n "$ENV" python -c "import sys; print(sys.executable)")
"$PY" -I -c "import torch, transformers; from transformers import VitPoseForPoseEstimation; \
print('torch', torch.__version__, '| transformers', transformers.__version__, '| ViTPose OK')"

echo "downloading $MODEL_ID -> $MODEL_DIR"
"$(dirname "$PY")/hf" download "$MODEL_ID" --local-dir "$MODEL_DIR"
ls -la "$MODEL_DIR"
echo
echo "Done. Now submit:  sbatch $BASE/scripts/18_pose_pilot.sh"
echo "Quick test first:  sbatch $BASE/scripts/18_pose_pilot.sh --test"
