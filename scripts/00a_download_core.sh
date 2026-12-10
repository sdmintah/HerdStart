#!/bin/bash
#SBATCH -J mmcows_dl
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 12:00:00
#SBATCH -o logs/00a_download_core_%j.log
# Download MmCows core files (top-level zips + README) from Hugging Face.
set -euo pipefail
ROOT=${HERDSTART_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}  # project folder
[[ -d $ROOT/scripts ]] || ROOT=${SLURM_SUBMIT_DIR:-$PWD}  # under sbatch: submit from the project folder
# needs the hf CLI (pip install huggingface_hub) on PATH, e.g. inside the herdstat env
export HF_HUB_ENABLE_HF_TRANSFER=0
mkdir -p "$ROOT/mmcows" "$ROOT/logs"; cd "$ROOT/mmcows"
hf download neis-lab/mmcows --repo-type dataset \
  visual_data.zip sensor_data.zip cropped_bboxes.zip cow_gallery.zip trained_models.zip sensor_model_weights.zip behavior_labels.zip pred_labels.zip README.md \
  --local-dir $ROOT/mmcows
echo "DONE"; ls -lh $ROOT/mmcows
