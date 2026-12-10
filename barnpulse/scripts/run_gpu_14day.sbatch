#!/bin/bash
#SBATCH --job-name=cda_cam_14d
#SBATCH --output=logs/cam14d_%A_%a.log
#SBATCH --error=logs/cam14d_%A_%a.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --array=0-14
# 14-day camera extraction, one array task per date. Submit from the barnpulse/ folder
# (sbatch scripts/run_gpu_14day.sbatch) inside a Python environment with requirements.txt.
# Add your cluster's partition / account / GPU options if it needs them.
set -uo pipefail
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8

DATES=(2023-07-21 2023-07-22 2023-07-23 2023-07-24 2023-07-25 2023-07-26 2023-07-27 2023-07-28 2023-07-29 2023-07-30 2023-07-31 2023-08-01 2023-08-02 2023-08-03 2023-08-04)
MMDD=(0721 0722 0723 0724 0725 0726 0727 0728 0729 0730 0731 0801 0802 0803 0804)
DATESTR="${DATES[$SLURM_ARRAY_TASK_ID]}"
DATE_MMDD="${MMDD[$SLURM_ARRAY_TASK_ID]}"

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p work/processed/shards
SHARD_OUT="work/processed/shards/frames_${DATE_MMDD}.parquet"

NO_GPU_FLAG="--no-gpu"
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "${CUDA_VISIBLE_DEVICES}" != "NoDevFiles" ]]; then
    NO_GPU_FLAG=""
fi

python3 src/camera_14day_extractor.py \
    --date "$DATESTR" \
    --shard "$SLURM_ARRAY_TASK_ID" \
    --n-shards 15 \
    --workers 4 \
    --threads-per-worker 8 \
    $NO_GPU_FLAG \
    --save-frames-only "$SHARD_OUT" \
    --out-dir work/processed/shards/
