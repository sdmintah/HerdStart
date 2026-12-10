#!/bin/bash
#SBATCH -J mmcows_cam23
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 03:00:00
#SBATCH --array=0-14
#SBATCH -o logs/23_camera_%A_%a.log
# Camera-only pipeline, one array task per day (0721..0804). Run 23_camera_setup.sh first (once).
#   sbatch scripts/23_camera_all_days.sh
#   quick check first:  sbatch --array=4 ... 23_camera_all_days.sh --test   (25 Jul, 20 frames)
set -euo pipefail
ROOT=${HERDSTART_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}  # project folder
[[ -d $ROOT/scripts ]] || ROOT=${SLURM_SUBMIT_DIR:-$PWD}  # under sbatch: submit from the project folder
B=$ROOT
PY=${PYTHON:-python3}  # run inside the herdstat-gpu conda env (environment_gpu.yml)
command -v "$PY" >/dev/null || { echo "herdstat-gpu env missing"; exit 1; }
export YOLO_CONFIG_DIR=$B/models/ultralytics_cfg YOLO_OFFLINE=1 OMP_NUM_THREADS=8
nvidia-smi --query-gpu=name,memory.total --format=csv || true
"$PY" -I -u $B/scripts/23_camera_all_days.py "$@"
