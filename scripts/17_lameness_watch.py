#!/usr/bin/env python3
"""17 - Lameness watch from behaviour (sensors for C01-C10 over 14 days, cameras for all 16 cows
on 25 Jul).

Lameness is painful to stand and walk on, so a lame cow typically:
  lies down LONGER, in FEWER but LONGER bouts (getting up hurts), walks LESS and more SLOWLY,
  makes FEWER trips to the feed bunk, and bobs her head when walking (collar shakes more).
No cow was diagnosed lame during the 14 days, so this is an EARLY-WARNING INDICATOR, not a
validated detector. As a sanity check we compare cows with lameness diagnoses just before or
after the study (health records) with the rest - descriptive only.

A. Daily per cow (C01-C10, sensors):
   lying_h, lying_bouts, bout_len_min (ankle tag) | walk_m, walk_speed (UWB) |
   feed_visits, feed_min (behaviour classifier) | bob = collar shake while walking (neck IMU)
   Each measure vs HER OWN previous <= 7 days (past only) and with the herd's shift that day
   removed; signed so + = more lameness-like; score = mean of the signed z's (>= 4 measures).
   🦶 watch: score >= 1.0 on 3 or more days in a row.
B. Camera, 25 Jul, all 16 cows (incl. the 6 without wearables): lying %, lying bouts,
   feeding minutes, walking minutes (vision model labels, 15 s) and distance walked
   (camera 3-D positions, visual_location).
C. Lameness history (health records) next to each cow's profile.

Outputs: results/17_lameness_daily.csv, 17_lameness_watch.csv, 17_lameness_camera_0725.csv,
         17_lameness_cow_profile.csv, 17_fig_lameness.png
"""
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"
SD = BASE / "mmcows/sensor_data"
TZ = "America/Chicago"
STUDY = (pd.Timestamp("2023-07-21"), pd.Timestamp("2023-08-04"))
# measure: (+1 if MORE is lameness-like, -1 if LESS is), SD floor
MEAS = {"lying_h": (+1, 0.5), "lying_bouts": (-1, 1.0), "bout_len_min": (+1, 10.0),
        "walk_m": (-1, 50.0), "walk_speed": (-1, 1.0), "feed_visits": (-1, 1.0),
        "feed_min": (-1, 15.0), "bob": (+1, 0.05)}
CODE2CLASS = {1: "walking", 2: "standing", 3: "feeding", 4: "feeding", 5: "standing",
              6: "drinking", 7: "lying"}


def runs(flag):
    """number of runs of True in a boolean Series (gaps of missing data break runs)"""
    f = flag.fillna(False).astype(int).to_numpy()
    return int((np.diff(f) == 1).sum() + (f[:1] == 1).sum()) if len(f) else 0


# ----------------------------------------------------------------------------- A
def daily_sensors():
    mf = pd.read_parquet(RES / "03_minute_features.parquet",
                         columns=["cow", "minute", "date", "ankle_lying", "uwb_move_cm",
                                  "imu_acc_norm_std"])
    pr = pd.read_parquet(RES / "04_minute_predictions.parquet",
                         columns=["cow", "minute", "pred_behavior"])
    df = mf.merge(pr, on=["cow", "minute"], how="left").sort_values(["cow", "minute"])
    thi = pd.read_csv(RES / "05_daily_thi.csv").set_index("date")
    full = set(thi.index[thi.n_min_thi >= 0.9 * 1440])
    rows = []
    for (cw, d), g in df[df.date.isin(full)].groupby(["cow", "date"]):
        g = g.set_index("minute")
        lying = g.ankle_lying == 1
        bouts = runs(lying)
        feed = g.pred_behavior == "feeding"
        # a feeding 'visit' = feeding run of >= 2 min; gaps < 5 min merged
        fe = feed.astype(int).rolling(5, center=True, min_periods=1).max() > 0
        visits = runs(fe)
        moving = g.uwb_move_cm > 500                 # > 5 m in the minute = walking
        walking = g.pred_behavior == "walking"
        rows.append(dict(cow=cw, date=d,
                         lying_h=lying.sum() / 60, lying_bouts=bouts,
                         bout_len_min=lying.sum() / bouts if bouts else np.nan,
                         walk_m=g.uwb_move_cm.sum() / 100,
                         walk_speed=(g.uwb_move_cm[moving] / 100).median() if moving.any() else np.nan,
                         feed_visits=visits, feed_min=feed.sum(),
                         bob=g.imu_acc_norm_std[walking].mean() if walking.any() else np.nan))
    return pd.DataFrame(rows)


def score(d):
    d = d.sort_values(["cow", "date"]).copy()
    zc = []
    for m, (sign, floor) in MEAS.items():
        g = d.groupby("cow")[m]
        mu = g.transform(lambda x: x.shift(1).rolling(7, min_periods=3).mean())
        sd = np.maximum(g.transform(lambda x: x.shift(1).rolling(7, min_periods=3).std()), floor)
        z = sign * (d[m] - mu) / sd
        z = z - z.groupby(d.date).transform("median")       # remove herd-wide shift
        d[f"z_{m}"] = z
        zc.append(f"z_{m}")
    d["n_meas"] = d[zc].notna().sum(axis=1)
    d["score"] = d[zc].mean(axis=1).where(d.n_meas >= 4)
    d["high"] = d.score >= 1.0
    # 3+ consecutive high days
    d["streak"] = d.groupby("cow").high.transform(
        lambda x: x.astype(int).groupby((~x).cumsum()).cumsum())
    d["watch"] = d.streak >= 3
    return d


# ----------------------------------------------------------------------------- B
def camera_0725():
    det = []
    with zipfile.ZipFile(BASE / "mmcows/pred_labels.zip") as z:
        for name in z.namelist():
            if name.endswith(".txt"):
                ts = int(name.split("/")[-1].split("_")[0])
                for line in z.read(name).decode().splitlines():
                    p = line.split()
                    if len(p) >= 6:
                        det.append((ts, f"C{int(float(p[0])):02d}", CODE2CLASS.get(int(float(p[-1])))))
    det = pd.DataFrame(det, columns=["ts", "cow", "beh"]).dropna()
    st = (det.groupby(["cow", "ts"]).beh.agg(lambda x: x.value_counts().idxmax())
          .reset_index().sort_values(["cow", "ts"]))
    rows = []
    for cw, g in st.groupby("cow"):
        g = g.set_index("ts")
        lying = g.beh == "lying"
        hrs = len(g) * 15 / 3600
        loc = SD / f"sub_data/visual_location/{cw}/{cw}_0725.csv"
        walk_m = np.nan
        if loc.exists():
            v = pd.read_csv(loc).dropna().sort_values("timestamp")
            step = np.hypot(v.loc_x_cm.diff(), v.loc_y_cm.diff()).where(v.timestamp.diff() <= 30)
            walk_m = step[step > 30].sum() / 100              # ignore < 30 cm jitter
            walk_m = walk_m * 24 / max(hrs, 1e-6)            # per 24 h of view
        rows.append(dict(cow=cw, hours_seen=hrs, lying_pct=100 * lying.mean(),
                         lying_bouts_per_day=runs(lying) * 24 / max(hrs, 1e-6),
                         feed_min_per_day=(g.beh == "feeding").sum() * 0.25 * 24 / max(hrs, 1e-6),
                         walk_min_per_day=(g.beh == "walking").sum() * 0.25 * 24 / max(hrs, 1e-6),
                         walk_m_per_day=walk_m))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- C
def lameness_history():
    rows = []
    for f in sorted((SD / "sub_data/health_records").glob("C*.csv")):
        h = pd.read_csv(f, encoding="utf-8-sig")
        h["dt"] = pd.to_datetime(h.Date, format="%Y-%m-%d %I %p", errors="coerce")
        lame = h[h["Specific event"].astype(str).str.contains("Lame", case=False)
                 | h.Description.astype(str).str.contains(r"\bLame\b", case=False, regex=True)]
        lame = lame[lame.Event == "Medical diagnosis"]
        before = lame[lame.dt < STUDY[0]].dt
        after = lame[lame.dt > STUDY[1]].dt
        rows.append(dict(cow=f.stem, lame_dx_total=len(lame),
                         last_dx_before=before.max().date() if len(before) else None,
                         days_before=(STUDY[0] - before.max()).days if len(before) else None,
                         next_dx_after=after.min().date() if len(after) else None,
                         days_after=(after.min() - STUDY[1]).days if len(after) else None))
    return pd.DataFrame(rows)


def main():
    d = score(daily_sensors())
    d.round(3).to_csv(RES / "17_lameness_daily.csv", index=False)
    w = d[d.watch][["cow", "date", "score", "streak"] + [f"z_{m}" for m in MEAS]]
    w.round(2).to_csv(RES / "17_lameness_watch.csv", index=False)
    print(f"A. 🦶 lameness-watch days (score >= 1 for 3+ days): {len(w)}")
    print(w[["cow", "date", "score", "streak"]].round(2).to_string(index=False) if len(w) else "   none")

    cam = camera_0725()
    cam.round(2).to_csv(RES / "17_lameness_camera_0725.csv", index=False)
    print("\nB. Camera, 25 Jul (all cows):\n", cam.round(1).to_string(index=False))

    hist = lameness_history()
    prof = d.groupby("cow")[list(MEAS)].mean()
    # across-cow 'lameness-like' profile: z across cows, signed, averaged
    zc = pd.DataFrame({m: s * (prof[m] - prof[m].mean()) / prof[m].std()
                       for m, (s, _) in MEAS.items()})
    prof["profile_score"] = zc.mean(axis=1)
    prof["watch_days"] = d.groupby("cow").watch.sum()
    prof["mean_daily_score"] = d.groupby("cow").score.mean()
    out = hist.merge(prof.reset_index(), on="cow", how="left") \
              .merge(cam[["cow", "lying_pct", "lying_bouts_per_day", "walk_m_per_day"]]
                     .rename(columns=lambda c: c if c == "cow" else "cam_" + c), on="cow", how="left")
    out["profile_rank"] = out.profile_score.rank(ascending=False)
    out = out.sort_values("profile_score", ascending=False)
    out.round(2).to_csv(RES / "17_lameness_cow_profile.csv", index=False)
    print("\nC. Profile vs lameness history (rank 1 = most lameness-like over 14 days):")
    print(out[["cow", "profile_rank", "profile_score", "watch_days", "lame_dx_total",
               "days_before", "days_after", "cam_lying_pct"]].round(2).to_string(index=False))
    print("\nNB: n = 10 cows with sensors, no diagnosis during the study -> descriptive only.")

    piv = d.pivot(index="cow", columns="date", values="score")
    fig, ax = plt.subplots(figsize=(12, 4.5))
    im = ax.imshow(piv, cmap="RdYlGn_r", vmin=-1.5, vmax=1.5, aspect="auto")
    ax.set_yticks(range(len(piv)), piv.index)
    ax.set_xticks(range(piv.shape[1]), [c[5:] for c in piv.columns], rotation=45)
    for (i, j) in zip(*np.where(d.pivot(index="cow", columns="date", values="watch")
                                .reindex_like(piv).fillna(False).values)):
        ax.text(j, i, "W", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="lameness-like score (+ = more like lame)")
    ax.set_title("Daily lameness-like behaviour score vs her own previous week (W = 3+ day watch)")
    fig.tight_layout(); fig.savefig(RES / "17_fig_lameness.png", dpi=150)


if __name__ == "__main__":
    main()
