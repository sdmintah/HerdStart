#!/usr/bin/env python3
"""14 - Camera replay: the hot afternoon of 07-25 (12:00-15:00) as if watched live.

Inputs
  mmcows/1s_interval_images_3hr/0725_cam_{1..4}_1200-1500.zip   1 Hz images, 4480x2800
  mmcows/pred_labels.zip   vision-model detections every 15 s per camera:
                           cow_id  x_c  y_c  w  h  behavior   (YOLO-normalised boxes)
  results/03_minute_features.parquet (barn THI, body temp, ankle lying - for baselines)
What it does, every 15 s ("live"):
  1. 2x2 camera mosaic with a box + "C04 lying" label on each detected cow -> JPEG frame
  2. each cow's status = majority behaviour across the 4 views
  3. camera alerts, using only the camera (works for all 16 cows, no wearables needed):
       NOT RESTING  lying < 50 % of her normal for this hour in the last 60 min
                    (normal = her ankle-lying on previous days 07-22..07-24 at this hour;
                    C11-C16 have no ankle tag -> herd median normal)
       AT WATER     drinking in >= 4 of the last 8 frames (2 min) - crowding the trough
     + bolus alert for C01-C10: body temp >= 39.2 C for >= 45 of the last 60 min
     Same cow + same alert not repeated within 60 min.
Outputs
  results/14_replay_frames/<HHMMSS>.jpg, 14_replay_index.csv, 14_camera_status.parquet,
  14_camera_alerts.csv
NB: detections are the dataset authors' vision model run on these recorded frames; the
live app would run the same model (mmcows/trained_models.zip) on the camera stream.
"""
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parents[1]
MM = BASE / "mmcows"
RES = BASE / "results"
OUT = RES / "14_replay_frames"
OUT.mkdir(parents=True, exist_ok=True)
T0, T1 = 1690304400, 1690315200          # 12:00:00 - 15:00:00 CDT on 07-25
TILE = (960, 600)
CODE2CLASS = {1: "walking", 2: "standing", 3: "feeding", 4: "feeding",
              5: "standing", 6: "drinking", 7: "lying"}
COLOR = {"lying": (46, 160, 67), "standing": (240, 170, 30), "feeding": (30, 120, 220),
         "drinking": (0, 190, 210), "walking": (160, 90, 200)}
TZ = "America/Chicago"


def load_detections():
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


def baselines():
    mf = pd.read_parquet(RES / "03_minute_features.parquet",
                         columns=["cow", "minute", "date", "hour", "ankle_lying", "cbt_C", "THI"])
    prev = mf[mf.date.isin(["2023-07-22", "2023-07-23", "2023-07-24"])]
    base = prev.groupby(["cow", "date", "hour"]).ankle_lying.sum().groupby(["cow", "hour"]).mean()
    thi = mf.drop_duplicates("minute").set_index("minute").THI
    cbt = mf[(mf.minute >= T0 - 3600) & (mf.minute <= T1)][["cow", "minute", "cbt_C"]]
    return base, thi, cbt


def font(size):
    for f in ["/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def main():
    det = load_detections()
    frames = sorted(det.ts.unique())
    print(f"{len(frames)} detection frames, {len(det):,} detections, "
          f"{det.cow.nunique()} cows")

    # ---- status per cow per frame (majority across views)
    status = (det.groupby(["ts", "cow"]).behavior
              .agg(lambda x: x.value_counts().idxmax()).rename("behavior").reset_index())
    status["n_views"] = det.groupby(["ts", "cow"]).size().values
    status.to_parquet(RES / "14_camera_status.parquet", index=False)

    # ---- alerts
    base, thi, cbt = baselines()
    herd_base = base.groupby("hour").median()
    piv = status.pivot(index="ts", columns="cow", values="behavior").reindex(frames)
    ev, last = [], {}

    def emit(ts, cow, code, reason, action):
        k = (cow, code)
        if k in last and ts - last[k] < 3600:
            return
        last[k] = ts
        ev.append({"ts": ts, "cow": cow, "code": code, "reason": reason, "action": action})

    for i, ts in enumerate(frames):
        hour = pd.Timestamp(ts, unit="s", tz="UTC").tz_convert(TZ).hour
        win = piv.loc[ts - 3600 + 1:ts]
        if ts - frames[0] >= 3600:  # need a full hour of camera history
            for cow in piv.columns:
                seen = win[cow].notna().sum()
                if seen < 0.6 * 240:   # 240 frames/hour; skip if mostly out of view
                    continue
                lying_min = (win[cow] == "lying").sum() / seen * 60
                normal = base.get((cow, hour), herd_base.get(hour, np.nan))
                if normal >= 20 and lying_min < 0.5 * normal:
                    emit(ts, cow, "REST",
                         f"Lay down {lying_min:.0f} min in the last hour (her normal {normal:.0f})",
                         "Check stalls are cool and free")
        last8 = piv.loc[:ts].tail(8)
        for cow in piv.columns:
            if (last8[cow] == "drinking").sum() >= 4:
                emit(ts, cow, "WATER", "Standing at the water trough for 2+ minutes",
                     "Check trough flow / crowding")
        # bolus (C01-C10)
        c = cbt[(cbt.minute > ts - 3600) & (cbt.minute <= ts)]
        hot = c.assign(h=c.cbt_C >= 39.2).groupby("cow").h.sum()
        for cow, n in hot.items():
            if n >= 45:
                emit(ts, cow, "HOT", f"Body temp ≥ 39.2 °C for {n} of the last 60 min",
                     "Cool her first: soakers / coolest stalls")
    al = pd.DataFrame(ev)
    if len(al):
        al["time"] = pd.to_datetime(al.ts, unit="s", utc=True).dt.tz_convert(TZ).dt.strftime("%H:%M:%S")
    al.to_csv(RES / "14_camera_alerts.csv", index=False)
    print(f"{len(al)} live alerts:\n", al.groupby("code").size().to_string() if len(al) else "")

    # ---- frames: 2x2 mosaic with boxes
    alerted = {}
    for r in al.itertuples():
        alerted.setdefault(r.cow, []).append(r.ts)
    zips = {c: zipfile.ZipFile(MM / f"1s_interval_images_3hr/0725_cam_{c}_1200-1500.zip")
            for c in range(1, 5)}
    names = {c: {int(n.split("/")[-1].split("_")[0]): n for n in z.namelist() if n.endswith(".jpg")}
             for c, z in zips.items()}
    fnt, fnt_big = font(18), font(26)
    idx = []
    for k, ts in enumerate(frames):
        if not (T0 <= ts <= T1):
            continue
        mosaic = Image.new("RGB", (TILE[0] * 2, TILE[1] * 2))
        for c in range(1, 5):
            n = names[c].get(ts) or names[c].get(ts + 1) or names[c].get(ts - 1)
            if n is None:
                continue
            im = Image.open(io.BytesIO(zips[c].read(n)))
            im.draft("RGB", (TILE[0] * 2, TILE[1] * 2))
            im = im.convert("RGB").resize(TILE)
            d = ImageDraw.Draw(im)
            for r in det[(det.ts == ts) & (det.cam == c)].itertuples():
                x0, y0 = (r.xc - r.w / 2) * TILE[0], (r.yc - r.h / 2) * TILE[1]
                x1, y1 = (r.xc + r.w / 2) * TILE[0], (r.yc + r.h / 2) * TILE[1]
                hot = any(0 <= ts - t < 1800 for t in alerted.get(r.cow, []))
                col = (220, 30, 30) if hot else COLOR.get(r.behavior, (200, 200, 200))
                d.rectangle([x0, y0, x1, y1], outline=col, width=5 if hot else 3)
                lab = f"{'! ' if hot else ''}{r.cow} {r.behavior}"
                d.rectangle([x0, y0 - 22, x0 + 9 * len(lab) + 6, y0], fill=col)
                d.text((x0 + 3, y0 - 21), lab, fill="white", font=fnt)
            d.text((10, 8), f"CAM {c}", fill="white", font=fnt_big)
            mosaic.paste(im, ((c - 1) % 2 * TILE[0], (c - 1) // 2 * TILE[1]))
        t = pd.Timestamp(ts, unit="s", tz="UTC").tz_convert(TZ)
        f = OUT / f"{t:%H%M%S}.jpg"
        mosaic.save(f, quality=70)
        m = (ts // 60) * 60
        idx.append({"ts": ts, "time": f"{t:%H:%M:%S}", "file": f.name,
                    "THI": float(thi.get(m, np.nan)),
                    "n_alerts_so_far": int((al.ts <= ts).sum()) if len(al) else 0})
        if k % 60 == 0:
            print(f"  frame {k}/{len(frames)} {t:%H:%M:%S}", flush=True)
    pd.DataFrame(idx).to_csv(RES / "14_replay_index.csv", index=False)
    print(f"Wrote {len(idx)} frames to {OUT}")


if __name__ == "__main__":
    main()
