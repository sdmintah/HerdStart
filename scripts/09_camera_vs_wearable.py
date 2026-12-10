#!/usr/bin/env python3
"""09 - Camera vs wearables for behavior monitoring on the labeled day (07-25).

Camera: mmcows/pred_labels.zip -> pred_labels/0725/cam_{1..4}/<unix>_<hh-mm-ss>.txt,
  one image every 15 s per camera (02:57-23:57 CDT); each line =
  cow_id  x  y  w  h  behavior_code   (detections from the MmCows vision benchmark model)
  Behavior codes as in the labels: 1 walk, 2 stand, 3/4 feed, 5 lick, 6 drink, 7 lie.
Per cow-minute the camera behavior = majority over all 4 views and all frames in that minute.

Compared on the same cow-minutes against the video ground truth:
  camera                 (all 16 cows)
  wearables (all)        leave-one-cow-out predictions from step 04 (C01-C10)
  neck collar only       idem
  camera + wearables     camera when the cow is seen, wearables otherwise
Coverage = share of labeled minutes in which the camera saw the cow at all.
CAVEAT: the vision model was trained by the dataset authors, possibly on images from this
same day, so camera scores may be optimistic; wearable scores are leave-one-cow-out.

Outputs: results/09_camera_vs_wearable.csv, 09_per_class_f1.csv, 09_fig_camera_vs_wearable.png
"""
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"
ZIP = BASE / "mmcows/pred_labels.zip"
LAB = BASE / "mmcows/sensor_data/behavior_labels/individual"
CODE2CLASS = {1: "walking", 2: "standing", 3: "feeding", 4: "feeding",
              5: "standing", 6: "drinking", 7: "lying"}


def camera_minutes():
    rows = []
    with zipfile.ZipFile(ZIP) as z:
        for name in z.namelist():
            if not name.endswith(".txt"):
                continue
            cam = name.split("/")[-2]
            ts = int(name.split("/")[-1].split("_")[0])
            for line in z.read(name).decode().splitlines():
                p = line.split()
                if len(p) >= 6:
                    rows.append((cam, ts, int(float(p[0])), int(float(p[-1]))))
    df = pd.DataFrame(rows, columns=["cam", "ts", "cow_id", "code"])
    df["cow"] = df.cow_id.map(lambda i: f"C{i:02d}")
    df["cls"] = df.code.map(CODE2CLASS)
    df["minute"] = (df.ts // 60 * 60).astype("int64")
    print(f"camera detections: {len(df):,}; cams: {sorted(df.cam.unique())}")
    m = (df.dropna(subset=["cls"]).groupby(["cow", "minute"]).cls
         .agg(lambda x: x.value_counts().idxmax()).rename("camera").reset_index())
    return m


def gt_minutes():
    rows = []
    for f in sorted(LAB.glob("C*_0725.csv")):
        lab = pd.read_csv(f, usecols=["timestamp", "behavior"])
        lab = lab[lab.behavior != 0]
        lab["cls"] = lab.behavior.map(CODE2CLASS)
        lab["minute"] = (lab.timestamp // 60 * 60).astype("int64")
        cnt = lab.groupby(["minute", "cls"]).size().unstack(fill_value=0)
        keep = cnt.sum(axis=1) >= 30
        rows.append(pd.DataFrame({"cow": f.stem[:3], "minute": cnt.index[keep],
                                  "label": cnt[keep].idxmax(axis=1).values}))
    return pd.concat(rows, ignore_index=True)


def metrics(name, y, p, cows):
    ok = p.notna()
    return {"method": name, "cows": cows, "n_minutes": int(ok.sum()),
            "accuracy": accuracy_score(y[ok], p[ok]),
            "macro_f1": f1_score(y[ok], p[ok], average="macro", zero_division=0)}


def main():
    gt = gt_minutes()
    cam = camera_minutes()
    loco = pd.read_parquet(RES / "04_loco_predictions.parquet")
    wear_all = [c for c in loco if c.startswith("pred_all")][0]
    wear_imu = [c for c in loco if c.startswith("pred_neck_imu")][0]
    d = gt.merge(cam, on=["cow", "minute"], how="left").merge(
        loco[["cow", "minute", wear_all, wear_imu]], on=["cow", "minute"], how="left")
    cam_window = d.minute.between(cam.minute.min(), cam.minute.max())
    d = d[cam_window].copy()
    d["fused"] = d.camera.fillna(d[wear_all])

    cov = d.groupby(d.cow.isin([f"C{i:02d}" for i in range(1, 11)])).camera.apply(
        lambda x: x.notna().mean())
    print(f"Camera coverage of labeled minutes: {d.camera.notna().mean():.1%}")

    s10 = d[d[wear_all].notna()]
    rows = [metrics("camera", d.label, d.camera, "C01-C16"),
            metrics("camera", s10.label, s10.camera, "C01-C10"),
            metrics("wearables (all)", s10.label, s10[wear_all], "C01-C10"),
            metrics("neck collar only", s10.label, s10[wear_imu], "C01-C10"),
            metrics("camera + wearables", s10.label, s10.fused, "C01-C10")]
    both = s10[s10.camera.notna()]
    rows += [metrics("camera (minutes seen)", both.label, both.camera, "C01-C10 seen"),
             metrics("wearables (same minutes)", both.label, both[wear_all], "C01-C10 seen")]
    t = pd.DataFrame(rows)
    t["camera_coverage"] = [d.camera.notna().mean(), s10.camera.notna().mean()] + \
        [np.nan] * (len(t) - 2)
    t.round(3).to_csv(RES / "09_camera_vs_wearable.csv", index=False)
    print(t.round(3).to_string(index=False))

    classes = sorted(d.label.unique())
    pc = pd.DataFrame({m: f1_score(both.label, both[c], labels=classes, average=None,
                                   zero_division=0)
                       for m, c in [("camera", "camera"), ("wearables", wear_all),
                                    ("collar only", wear_imu)]}, index=classes)
    pc.round(3).to_csv(RES / "09_per_class_f1.csv", index_label="behavior")
    print("\nPer-class F1 on minutes where the camera saw the cow:\n", pc.round(2))

    ax = pc.plot.bar(figsize=(8, 4), rot=0)
    ax.set_ylabel("F1"); ax.set_ylim(0, 1)
    ax.set_title(f"Camera vs wearables, same cow-minutes (camera sees the cow "
                 f"{s10.camera.notna().mean():.0%} of the time)")
    plt.tight_layout(); plt.savefig(RES / "09_fig_camera_vs_wearable.png", dpi=150)


if __name__ == "__main__":
    main()
