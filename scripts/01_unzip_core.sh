#!/bin/bash
#SBATCH -J mmcows_unzip
#SBATCH -c 2
#SBATCH --mem=4G
#SBATCH -t 04:00:00
#SBATCH -o logs/01_unzip_core_%j.log
# Unzip the MmCows core zips. No internet needed, so sbatch is fine.
#   sbatch scripts/01_unzip_core.sh
# Re-running is safe (-o overwrites, incl. any partial extraction).
set -euo pipefail
ROOT=${HERDSTART_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}  # project folder
[[ -d $ROOT/scripts ]] || ROOT=${SLURM_SUBMIT_DIR:-$PWD}  # under sbatch: submit from the project folder

D=$ROOT/mmcows
cd "$D"

# Needed for Challenge 1 (sensors, milk, THI, weather, CBT, UWB, behavior labels)
ZIPS=(sensor_data behavior_labels)

# Uncomment if you will use the images / pretrained models (~36 GB extra):
# ZIPS+=(pred_labels visual_data cropped_bboxes cow_gallery trained_models sensor_model_weights)

for z in "${ZIPS[@]}"; do
  echo "$(date '+%F %T') unzipping $z.zip"
  unzip -q -o "$z.zip" -d "$D"
  echo "$(date '+%F %T') done $z  ($(du -sh "$D/$z" 2>/dev/null | cut -f1))"
done
echo "ALL DONE"
