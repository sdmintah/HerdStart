#!/usr/bin/env python3
"""19 - Profile picture for every cow (C01-C16), cut from the barn cameras (25 Jul 12-15 h).

How: the dataset's vision-model boxes (pred_labels.zip) say where each cow is in each frame.
For each cow we take her biggest, fully visible, upright boxes (standing / feeding / drinking),
crop them square from the full-resolution image and save 256 px pictures.

Outputs (results/19_cow_photos/):
  Cxx.jpg             the picture HerdStat shows (best candidate)
  candidates/Cxx_1..3.jpg   two more options - copy one over Cxx.jpg if you prefer it
  contact_sheet.jpg   all 16 side by side: CHECK the IDs by eye (boxes/IDs come from a model)
"""
import io
import zipfile
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

BASE = Path(__file__).resolve().parents[1]
MM = BASE / "mmcows"
OUT = BASE / "results/19_cow_photos"
T0, T1 = 1690304400, 1690315200            # 25 Jul 12:00-15:00 CDT (images available)
UPRIGHT = {2, 3, 4, 5, 6}                  # standing, feeding, licking, drinking
SIZE = 256
N_CAND = 3


def detections():
    rows = []
    with zipfile.ZipFile(MM / "pred_labels.zip") as z:
        for name in z.namelist():
            if not name.endswith(".txt"):
                continue
            ts = int(name.split("/")[-1].split("_")[0])
            if not (T0 <= ts <= T1):
                continue
            cam = int(name.split("/")[-2].split("_")[1])
            for line in z.read(name).decode().splitlines():
                p = line.split()
                if len(p) >= 6:
                    rows.append((ts, cam, f"C{int(float(p[0])):02d}", *map(float, p[1:5]),
                                 int(float(p[-1]))))
    return pd.DataFrame(rows, columns=["ts", "cam", "cow", "xc", "yc", "w", "h", "beh"])


def main():
    (OUT / "candidates").mkdir(parents=True, exist_ok=True)
    d = detections()
    # fully inside the frame (not cut by the edge), upright, reasonably cow-shaped
    inside = ((d.xc - d.w / 2 > 0.01) & (d.xc + d.w / 2 < 0.99) &
              (d.yc - d.h / 2 > 0.01) & (d.yc + d.h / 2 < 0.99))
    ok = d[inside & d.beh.isin(UPRIGHT)].copy()
    ok["area"] = ok.w * ok.h
    print(f"{len(d)} boxes, {len(ok)} usable upright boxes, cows: {sorted(ok.cow.unique())}")

    zips = {c: zipfile.ZipFile(MM / f"1s_interval_images_3hr/0725_cam_{c}_1200-1500.zip")
            for c in range(1, 5)}
    names = {c: {int(n.split("/")[-1].split("_")[0]): n for n in z.namelist()
                 if n.endswith(".jpg")} for c, z in zips.items()}
    sheet = []
    for cow in [f"C{i:02d}" for i in range(1, 17)]:
        g = ok[ok.cow == cow].sort_values("area", ascending=False)
        if g.empty:                                   # fall back: any box of hers
            g = d[d.cow == cow].assign(area=lambda x: x.w * x.h).sort_values("area",
                                                                             ascending=False)
        picks, used_ts = [], []
        for r in g.itertuples():                      # spread candidates >= 5 min apart
            if all(abs(r.ts - t) >= 300 for t in used_ts):
                picks.append(r); used_ts.append(r.ts)
            if len(picks) == N_CAND:
                break
        saved = []
        for k, r in enumerate(picks, 1):
            nm = names[r.cam].get(r.ts) or names[r.cam].get(r.ts + 1) or names[r.cam].get(r.ts - 1)
            if nm is None:
                continue
            img = Image.open(io.BytesIO(zips[r.cam].read(nm))).convert("RGB")
            W, H = img.size
            side = max(r.w * W, r.h * H) * 1.08
            cx, cy = r.xc * W, r.yc * H
            x0 = min(max(0, cx - side / 2), max(0, W - side))
            y0 = min(max(0, cy - side / 2), max(0, H - side))
            crop = img.crop((int(x0), int(y0), int(x0 + side), int(y0 + side))).resize((SIZE, SIZE))
            crop.save(OUT / "candidates" / f"{cow}_{k}.jpg", quality=88)
            saved.append(crop)
        if saved:
            saved[0].save(OUT / f"{cow}.jpg", quality=88)
            sheet.append((cow, saved[0]))
            print(f"{cow}: {len(saved)} picture(s), best from cam {picks[0].cam} at ts {picks[0].ts}")
        else:
            print(f"{cow}: no picture (not seen by the cameras 12-15 h)")

    if sheet:
        cols = 8
        rows_ = (len(sheet) + cols - 1) // cols
        cs = Image.new("RGB", (cols * SIZE, rows_ * (SIZE + 26)), "white")
        dr = ImageDraw.Draw(cs)
        for i, (cow, im) in enumerate(sheet):
            x, y = (i % cols) * SIZE, (i // cols) * (SIZE + 26)
            cs.paste(im, (x, y + 26))
            dr.text((x + 8, y + 6), f"Cow {cow[1:]}", fill="black")
        cs.save(OUT / "contact_sheet.jpg", quality=85)
        print(f"\ncontact sheet: {OUT / 'contact_sheet.jpg'}  <- check the IDs look right")


if __name__ == "__main__":
    main()
