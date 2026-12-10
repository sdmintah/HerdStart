#!/bin/bash
#SBATCH -J mmcows_pose
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH -o logs/18_pose_pilot_%j.log
# Posture pilot on the GPU. Run 18_pose_pilot_setup.sh first (once, needs internet).
#   sbatch scripts/18_pose_pilot.sh --test   # ~20 frames
#   sbatch scripts/18_pose_pilot.sh          # full 3 h
set -euo pipefail
ROOT=${HERDSTART_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}  # project folder
[[ -d $ROOT/scripts ]] || ROOT=${SLURM_SUBMIT_DIR:-$PWD}  # under sbatch: submit from the project folder
PY=${PYTHON:-python3}  # run inside the herdstat-gpu conda env (environment_gpu.yml)
command -v "$PY" >/dev/null || { echo "herdstat-gpu env missing - run 18_pose_pilot_setup.sh first"; exit 1; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1     # the job itself needs no internet
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
"$PY" -I $ROOT/scripts/18_pose_pilot.py "$@"
