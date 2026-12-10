#!/bin/bash
# 23 setup - run ONCE on a machine with internet access.
# Adds what step 23 needs to the herdstat-gpu env (made by 18_pose_pilot_setup.sh):
#   torchvision (EfficientNet for the behaviour / cow-ID models), ultralytics (YOLOv8 detector),
#   OpenCV headless (reads the daily videos). Also unpacks the MmCows trained models.
#   bash scripts/23_camera_setup.sh
set -euo pipefail
ROOT=${HERDSTART_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}  # project folder
[[ -d $ROOT/scripts ]] || ROOT=${SLURM_SUBMIT_DIR:-$PWD}  # under sbatch: submit from the project folder
B=$ROOT
PY=${PYTHON:-python3}  # run inside the herdstat-gpu conda env (environment_gpu.yml)
command -v "$PY" >/dev/null || { echo "herdstat-gpu env missing - run 18_pose_pilot_setup.sh first"; exit 1; }
export PYTHONNOUSERSITE=1
"$PY" -m pip install --extra-index-url https://download.pytorch.org/whl/cu121 \
    "torchvision==0.19.1" "ultralytics==8.2.103" "opencv-python-headless==4.10.0.84"
# ultralytics pulls the GUI OpenCV, which needs libGL (missing on many servers): keep only headless
"$PY" -m pip uninstall -y opencv-python 2>/dev/null || true
"$PY" -m pip install --force-reinstall --no-deps "opencv-python-headless==4.10.0.84"
[[ -d $B/models/trained_models ]] || unzip -q $B/mmcows/trained_models.zip -d $B/models/
mkdir -p $B/models/ultralytics_cfg $B/logs
YOLO_CONFIG_DIR=$B/models/ultralytics_cfg HERDSTART_ROOT=$ROOT "$PY" -I - <<'EOF'
import os, cv2, torch, torchvision, ultralytics
from ultralytics import YOLO
m = YOLO(os.environ["HERDSTART_ROOT"] + "/models/trained_models/cow_detector/yolov8_fold_1.pt")
print("ok · opencv", cv2.__version__, "· torchvision", torchvision.__version__,
      "· ultralytics", ultralytics.__version__, "· detector classes", m.names)
EOF
echo "Next, from the project folder: sbatch scripts/23_camera_all_days.sh   (or bash scripts/23_submit.sh for 23 + 24)"
