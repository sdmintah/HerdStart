#!/usr/bin/env python3
"""23 - Camera-only pipeline on ALL 14 days (GPU): who is where, doing what, from video alone.

Why: the labelled camera data (pred_labels.zip) covers only 25 Jul. To test "camera + weather
instead of wearables" over the whole study, we run the dataset authors' own trained models
(mmcows/trained_models.zip, unpacked in models/trained_models/) on the daily 15-s videos.

Input  mmcows/15s_interval_combined_videos/MMDD.mp4
       3840x2400, one frame every 15 s, a 2x2 mosaic of the 4 barn cameras:
       cam 1 top-left, cam 2 top-right, cam 3 bottom-left, cam 4 bottom-right (as in step 14).
       Full days have 5760 frames starting 00:00 CDT. The first day (0721) has 2760 frames and
       ENDS at midnight (it starts 12:30, when the barn sensors start); other short files are
       taken to START at 00:00. Step 24 checks the timing on 25 Jul against pred_labels.
Models (MmCows benchmark, 5 cross-validation folds each; --fold picks one):
       cow_detector/yolov8_fold_K.pt              YOLOv8x, 1 class 'cow'
       behavior_classifier/best_model_fold_K.pt   EfficientNet-B0, 7 classes -> codes 1..7
                                                  (1 walk, 2 stand, 3/4 feed, 5 lick, 6 drink, 7 lie)
       lying_cow_classifier / non-lying_cow_classifier   EfficientNet-B0, 16 classes -> C01..C16
       Pipeline as in MmCows: detect -> crop -> behaviour -> ID model chosen by lying / not lying.
       Crop preprocessing (224x224 resize, ImageNet normalisation) is our assumption - step 24
       validates it on 25 Jul against the authors' pred_labels and the video ground truth.
Output results/23_camera/MMDD.parquet: one row per detected cow per sampled frame
       ts (unix), cam, x, y, w, h (box, fraction of the camera image), det_conf,
       beh_code, beh_conf, cow, id_conf

Run (on a GPU, after 23_camera_setup.sh once):
  sbatch scripts/23_camera_all_days.sh   # array 0-14, one task per day (0721..0804)
  python 23_camera_all_days.py --day 0725 --test            # 20 frames, quick check
Options: --every N   use every Nth 15-s frame (default 4 = one frame per minute)
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
VID = BASE / "mmcows/15s_interval_combined_videos"
MOD = BASE / "models/trained_models"
OUT = BASE / "results/23_camera"
DAYS = ["0721", "0722", "0723", "0724", "0725", "0726", "0727", "0728", "0729", "0730",
        "0731", "0801", "0802", "0803", "0804"]
FULL = 5760                    # frames in a full day (24 h / 15 s)
os.environ.setdefault("YOLO_CONFIG_DIR", str(BASE / "models/ultralytics_cfg"))


def frame_times(day, n):
    """Unix time of each frame (America/Chicago)."""
    midnight = pd.Timestamp(f"2023-{day[:2]}-{day[2:]}").tz_localize("America/Chicago")
    start = midnight + pd.Timedelta(seconds=15 * (FULL - n)) if (day == DAYS[0] and n < FULL) \
        else midnight
    return (start.timestamp() + 15 * np.arange(n)).astype("int64")


def load_classifier(path, n_cls, dev):
    import torch
    import torchvision
    m = torchvision.models.efficientnet_b0(weights=None, num_classes=n_cls)
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m.eval().to(dev).half()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", help="MMDD; default = SLURM_ARRAY_TASK_ID-th day")
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    day = a.day or DAYS[int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))]

    import cv2
    import torch
    from ultralytics import YOLO

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"day {day} · device {dev} · every {a.every} frame(s) · fold {a.fold}", flush=True)
    det = YOLO(str(MOD / f"cow_detector/yolov8_fold_{a.fold}.pt"))
    imgsz = (getattr(det, "ckpt", None) or {}).get("train_args", {}).get("imgsz", 1280)
    print(f"detector classes {det.names} · imgsz {imgsz}", flush=True)
    beh = load_classifier(MOD / f"behavior_classifier/best_model_fold_{a.fold}.pt", 7, dev)
    id_lie = load_classifier(MOD / f"lying_cow_classifier/best_model_fold_{a.fold}.pt", 16, dev)
    id_up = load_classifier(MOD / f"non-lying_cow_classifier/best_model_fold_{a.fold}.pt", 16, dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1).half()
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1).half()

    def classify(model, batch):
        x = torch.from_numpy(np.stack(batch)).to(dev).permute(0, 3, 1, 2).half() / 255
        with torch.no_grad():
            p = torch.softmax(model((x - mean) / std).float(), 1)
        c, k = p.max(1)
        return k.cpu().numpy(), c.cpu().numpy()

    cap = cv2.VideoCapture(str(VID / f"{day}.mp4"))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ts_all = frame_times(day, n)
    print(f"{n} frames · {pd.Timestamp(ts_all[0], unit='s', tz='UTC').tz_convert('America/Chicago')}"
          f" -> {pd.Timestamp(ts_all[-1], unit='s', tz='UTC').tz_convert('America/Chicago')}",
          flush=True)
    rows, t0, done = [], time.time(), 0
    for i in range(n):
        if i % a.every:
            if not cap.grab():
                break
            continue
        ok, fr = cap.read()
        if not ok:
            break
        H, W = fr.shape[:2]
        th, tw = H // 2, W // 2
        tiles = [fr[(c // 2) * th:(c // 2 + 1) * th, (c % 2) * tw:(c % 2 + 1) * tw] for c in range(4)]
        res = det.predict(tiles, imgsz=imgsz, conf=a.conf, half=dev != "cpu", verbose=False,
                          device=dev)
        crops, meta = [], []
        for c, r in enumerate(res):
            for (x0, y0, x1, y1), dc in zip(r.boxes.xyxyn.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                px = (np.array([x0, x1]) * tw).astype(int), (np.array([y0, y1]) * th).astype(int)
                crop = tiles[c][px[1][0]:max(px[1][1], px[1][0] + 2), px[0][0]:max(px[0][1], px[0][0] + 2)]
                crops.append(cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (224, 224)))
                meta.append((ts_all[i], c + 1, (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, float(dc)))
        if crops:
            bk, bc = classify(beh, crops)
            code = bk + 1
            cow = np.zeros(len(crops), int)
            idc = np.zeros(len(crops))
            for mask, model in [(code == 7, id_lie), (code != 7, id_up)]:
                if mask.any():
                    k, cf = classify(model, [crops[j] for j in np.flatnonzero(mask)])
                    cow[mask], idc[mask] = k, cf
            for j, m in enumerate(meta):
                rows.append((*m, int(code[j]), float(bc[j]), f"C{cow[j] + 1:02d}", float(idc[j])))
        done += 1
        if done % 200 == 0:
            print(f"  frame {i}/{n} · {len(rows):,} boxes · {(time.time() - t0) / done:.2f} s/frame",
                  flush=True)
        if a.test and done >= 20:
            break
    df = pd.DataFrame(rows, columns=["ts", "cam", "x", "y", "w", "h", "det_conf", "beh_code",
                                     "beh_conf", "cow", "id_conf"])
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{day}{'_test' if a.test else ''}.parquet"
    df.to_parquet(f, index=False)
    print(f"wrote {f} · {len(df):,} boxes from {done} frames in {(time.time() - t0) / 60:.1f} min")
    if len(df):
        print("behaviour codes:", df.beh_code.value_counts().sort_index().to_dict())
        print("boxes per cow:", df.cow.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
