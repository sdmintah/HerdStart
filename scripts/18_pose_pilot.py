#!/usr/bin/env python3
"""18 - Posture pilot (EXPLORATORY): body keypoints for every cow the cameras see, 25 Jul 12-15 h.

Why: lame cows often carry the head low and stand with an uneven stance. Those signs can show in
a single still frame - unlike gait (head bob, uneven steps), which needs ~25-30 frames/s video
that MmCows does not have (its images are 1 frame/s, its videos 1 frame/15 s).

How:
  - cow boxes + IDs come from the dataset's vision-model detections (pred_labels.zip, every 15 s)
  - each box is cropped from the full-resolution camera image (1s_interval_images_3hr)
  - ViTPose++ (usyd-community/vitpose-plus-base, weights downloaded by 18_pose_pilot_setup.sh)
    predicts 17 animal keypoints with its AP-10K head (dataset_index = 3)
  - posture measures for standing / walking / feeding cows (lying cows excluded):
      head_drop   nose distance BELOW the neck-to-tail-root line, / body length (+ = head low)
      hind_spread distance between the two back feet / body length
      front_spread distance between the two front feet / body length
    each centred on its camera's median (camera angle changes the numbers), then summarised
    per cow and set next to her lameness history (17_lameness_cow_profile.csv if present).
Caveats: oblique overhead cameras, no locomotion-score labels, no lameness diagnosed during the
study -> a feasibility pilot, not a detector. Check results/18_pose_examples/ by eye first.

Outputs: results/18_pose_keypoints.parquet, 18_pose_cow_summary.csv, 18_pose_examples/*.jpg
"""
import argparse
import io
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from transformers import AutoProcessor, VitPoseForPoseEstimation

BASE = Path(__file__).resolve().parents[1]
MM = BASE / "mmcows"
RES = BASE / "results"
MODEL_DIR = BASE / "models/vitpose-plus-base"
T0, T1 = 1690304400, 1690315200            # 25 Jul 12:00-15:00 CDT
AP10K_INDEX = 3                            # ViTPose++ heads: 0 COCO,1 AIC,2 MPII,3 AP-10K,4 APT-36K,5 WholeBody
KP = ["left_eye", "right_eye", "nose", "neck", "tail_root", "l_shoulder", "l_elbow",
      "l_front_paw", "r_shoulder", "r_elbow", "r_front_paw", "l_hip", "l_knee", "l_back_paw",
      "r_hip", "r_knee", "r_back_paw"]
SKELETON = [("nose", "neck"), ("neck", "tail_root"), ("neck", "l_shoulder"), ("neck", "r_shoulder"),
            ("l_shoulder", "l_elbow"), ("l_elbow", "l_front_paw"), ("r_shoulder", "r_elbow"),
            ("r_elbow", "r_front_paw"), ("tail_root", "l_hip"), ("tail_root", "r_hip"),
            ("l_hip", "l_knee"), ("l_knee", "l_back_paw"), ("r_hip", "r_knee"),
            ("r_knee", "r_back_paw")]
CODE2CLASS = {1: "walking", 2: "standing", 3: "feeding", 4: "feeding", 5: "standing",
              6: "drinking", 7: "lying"}
MIN_SCORE = 0.3


def detections():
    rows = []
    with zipfile.ZipFile(MM / "pred_labels.zip") as z:
        for name in z.namelist():
            if not name.endswith(".txt"):
                continue
            ts = int(name.split("/")[-1].split("_")[0])
            if not (T0 - 15 <= ts <= T1):
                continue
            cam = int(name.split("/")[-2].split("_")[1])
            for line in z.read(name).decode().splitlines():
                p = line.split()
                if len(p) >= 6:
                    rows.append((ts, cam, f"C{int(float(p[0])):02d}", *map(float, p[1:5]),
                                 CODE2CLASS.get(int(float(p[5])))))
    return pd.DataFrame(rows, columns=["ts", "cam", "cow", "xc", "yc", "w", "h", "behavior"])


def features(kp, sc):
    """posture measures from one cow's 17 keypoints (pixel coords) and scores"""
    k = dict(zip(KP, kp)); s = dict(zip(KP, sc))
    out = dict(head_drop=np.nan, hind_spread=np.nan, front_spread=np.nan, body_len=np.nan)
    if min(s["neck"], s["tail_root"]) < MIN_SCORE:
        return out
    neck, tail = np.array(k["neck"]), np.array(k["tail_root"])
    v = tail - neck
    L = float(np.hypot(*v))
    if L < 10:
        return out
    out["body_len"] = L
    n = np.array([-v[1], v[0]]) / L              # unit normal to the back line
    if n[1] < 0:                                  # make it point DOWN in the image (y grows down)
        n = -n
    if s["nose"] >= MIN_SCORE:
        out["head_drop"] = float(np.dot(np.array(k["nose"]) - neck, n)) / L
    if min(s["l_back_paw"], s["r_back_paw"]) >= MIN_SCORE:
        out["hind_spread"] = float(np.hypot(*(np.array(k["l_back_paw"]) - k["r_back_paw"]))) / L
    if min(s["l_front_paw"], s["r_front_paw"]) >= MIN_SCORE:
        out["front_spread"] = float(np.hypot(*(np.array(k["l_front_paw"]) - k["r_front_paw"]))) / L
    return out


def draw_example(crop, kp, sc, off, path, title):
    im = crop.copy()
    d = ImageDraw.Draw(im)
    k = {n: (x - off[0], y - off[1]) for n, (x, y) in zip(KP, kp)}
    s = dict(zip(KP, sc))
    for a, b in SKELETON:
        if min(s[a], s[b]) >= MIN_SCORE:
            d.line([k[a], k[b]], fill=(255, 215, 0), width=4)
    for n, (x, y) in k.items():
        if s[n] >= MIN_SCORE:
            d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(220, 30, 30))
    d.text((6, 6), title, fill=(255, 255, 255))
    im.save(path, quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="only ~20 frames, to check it runs")
    ap.add_argument("--batch", type=int, default=32, help="boxes per GPU batch")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev == "cuda" else
                              "  - WARNING: no GPU, this will be slow"), flush=True)
    proc = AutoProcessor.from_pretrained(MODEL_DIR)
    model = VitPoseForPoseEstimation.from_pretrained(MODEL_DIR).to(dev).eval()

    det = detections()
    frames = sorted(det.ts.unique())
    frames = [t for t in frames if T0 <= t <= T1]
    if args.test:
        frames = frames[::max(1, len(frames) // 20)][:20]
    print(f"{len(frames)} frames, {len(det[det.ts.isin(frames)])} cow boxes", flush=True)

    zips = {c: zipfile.ZipFile(MM / f"1s_interval_images_3hr/0725_cam_{c}_1200-1500.zip")
            for c in range(1, 5)}
    names = {c: {int(n.split("/")[-1].split("_")[0]): n for n in z.namelist() if n.endswith(".jpg")}
             for c, z in zips.items()}
    ex_dir = RES / "18_pose_examples"
    ex_dir.mkdir(parents=True, exist_ok=True)
    rows, n_ex, t_start = [], 0, time.time()
    for i, ts in enumerate(frames):
        for cam in range(1, 5):
            dd = det[(det.ts == ts) & (det.cam == cam)]
            nm = names[cam].get(ts) or names[cam].get(ts + 1) or names[cam].get(ts - 1)
            if dd.empty or nm is None:
                continue
            img = Image.open(io.BytesIO(zips[cam].read(nm))).convert("RGB")
            W, Hh = img.size
            boxes = []
            for r in dd.itertuples():
                x0 = max(0.0, (r.xc - r.w / 2) * W); y0 = max(0.0, (r.yc - r.h / 2) * Hh)
                x1 = min(W, (r.xc + r.w / 2) * W); y1 = min(Hh, (r.yc + r.h / 2) * Hh)
                boxes.append([x0, y0, x1 - x0, y1 - y0])          # COCO format x, y, w, h
            for b0 in range(0, len(boxes), args.batch):
                bb = boxes[b0:b0 + args.batch]
                sub = dd.iloc[b0:b0 + args.batch]
                inputs = proc(images=img, boxes=[bb], return_tensors="pt").to(dev)
                ds = torch.full((inputs["pixel_values"].shape[0],), AP10K_INDEX,
                                dtype=torch.long, device=dev)
                with torch.no_grad():
                    out = model(**inputs, dataset_index=ds)
                res = proc.post_process_pose_estimation(out, boxes=[bb])[0]
                for r, box, p in zip(sub.itertuples(), bb, res):
                    kp = p["keypoints"].cpu().numpy(); sc = p["scores"].cpu().numpy()
                    f = features(kp, sc)
                    row = dict(ts=ts, cam=cam, cow=r.cow, behavior=r.behavior,
                               box_w=box[2], box_h=box[3], mean_kp_score=float(sc.mean()), **f)
                    row.update({f"{n}_x": float(x) for n, (x, _) in zip(KP, kp)})
                    row.update({f"{n}_y": float(y) for n, (_, y) in zip(KP, kp)})
                    row.update({f"{n}_s": float(v) for n, v in zip(KP, sc)})
                    rows.append(row)
                    if n_ex < 24 and r.behavior != "lying" and box[2] * box[3] > 150 * 150 \
                            and sc.mean() > 0.4:
                        crop = img.crop((box[0], box[1], box[0] + box[2], box[1] + box[3]))
                        draw_example(crop, kp, sc, (box[0], box[1]),
                                     ex_dir / f"{r.cow}_cam{cam}_{ts}.jpg",
                                     f"{r.cow} {r.behavior} head_drop={f['head_drop']:.2f}")
                        n_ex += 1
        if i % 50 == 0:
            el = time.time() - t_start
            print(f"  frame {i + 1}/{len(frames)}  {len(rows)} boxes  {el / 60:.1f} min", flush=True)

    kp = pd.DataFrame(rows)
    kp.to_parquet(RES / "18_pose_keypoints.parquet", index=False)
    print(f"\nkeypoints for {len(kp)} cow boxes; median keypoint confidence "
          f"{kp.mean_kp_score.median():.2f}; usable head_drop {kp.head_drop.notna().mean():.0%}")

    # ---- per-cow summary (upright cows only), each measure centred per camera
    up = kp[kp.behavior.isin(["standing", "walking", "feeding", "drinking"])].copy()
    meas = ["head_drop", "hind_spread", "front_spread"]
    for m in meas:
        up[m + "_c"] = up[m] - up.groupby("cam")[m].transform("median")
    summ = up.groupby("cow").agg(
        n_boxes=("ts", "size"), **{m: (m + "_c", "median") for m in meas},
        head_drop_iqr=("head_drop_c", lambda x: x.quantile(.75) - x.quantile(.25)))
    hist = RES / "17_lameness_cow_profile.csv"
    if hist.exists():
        h = pd.read_csv(hist)[["cow", "lame_dx_total", "days_before", "days_after",
                               "profile_rank"]]
        summ = summ.reset_index().merge(h, on="cow", how="left").set_index("cow")
    summ = summ.sort_values("head_drop", ascending=False)
    summ.round(3).to_csv(RES / "18_pose_cow_summary.csv")
    print("\nPer cow (upright boxes, camera-centred; + head_drop = head carried lower than herd):")
    print(summ.round(3).to_string())
    print("\nEXPLORATORY: no locomotion labels; inspect results/18_pose_examples/ before "
          "reading anything into these numbers.")


if __name__ == "__main__":
    main()
