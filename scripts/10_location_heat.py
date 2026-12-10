#!/usr/bin/env python3
"""10 - Where do cows go when it is hot? (UWB location, C01-C10)

Barn THI-sensor coordinates are not provided, so instead of per-cow heat exposure we use
two location behaviours known to change under heat stress:
  1. Bunching: cows crowd together (e.g. around water / cooling). Per minute: mean
     nearest-neighbour distance between the 10 tagged cows (>= 6 located). Hourly mean
     regressed on THI with hour-of-day fixed effects (removes the daily routine, e.g.
     milking / feeding times); 90 % CI by resampling whole days.
  2. Water-zone time: the trough location is learned from the labeled day (07-25) as
     clusters of UWB positions in minutes labeled 'drinking'. Each cow-day: minutes
     within 150 cm of a trough centre. Slope vs daily THI per cow + herd.
Outputs: results/10_water_zones.csv, 10_location_heat_summary.csv,
         10_water_zone_daily.csv, 10_bunching_hourly.csv, 10_fig_location_heat.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"
ZONE_R = 150.0
B, SEED = 1000, 1
rng = np.random.default_rng(SEED)


def fe_slope(y, x, hour):
    X = np.column_stack([x, pd.get_dummies(hour).to_numpy(float)])
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    return np.linalg.lstsq(X[ok], y[ok], rcond=None)[0][0]


def boot_ci(df, fn):
    dates = df.date.unique()
    est = fn(df)
    bs = []
    for _ in range(B):
        pick = rng.choice(dates, len(dates), replace=True)
        bs.append(fn(pd.concat([df[df.date == x] for x in pick])))
    return est, np.nanpercentile(bs, 5), np.nanpercentile(bs, 95)


def main():
    mf = pd.read_parquet(RES / "03_minute_features.parquet",
                         columns=["cow", "minute", "date", "hour", "uwb_x_cm", "uwb_y_cm", "THI"])
    full = pd.read_csv(RES / "05_daily_cow.csv")
    full_dates = set(full.loc[full.full_day, "date"])
    mf = mf[mf.date.isin(full_dates)]

    # ---- 1. bunching
    pos = mf.dropna(subset=["uwb_x_cm", "uwb_y_cm"])
    nn = []
    for minute, g in pos.groupby("minute"):
        if len(g) < 6:
            continue
        D = cdist(g[["uwb_x_cm", "uwb_y_cm"]], g[["uwb_x_cm", "uwb_y_cm"]])
        np.fill_diagonal(D, np.inf)
        nn.append((minute, D.min(1).mean() / 100))
    nn = pd.DataFrame(nn, columns=["minute", "nn_dist_m"])
    meta = mf.drop_duplicates("minute")[["minute", "date", "hour", "THI"]]
    nn = nn.merge(meta, on="minute")
    nn["hr"] = nn.minute // 3600
    hb = nn.groupby("hr").agg(nn_dist_m=("nn_dist_m", "mean"), THI=("THI", "mean"),
                              date=("date", "first"), hour=("hour", "first")).reset_index()
    hb.round(3).to_csv(RES / "10_bunching_hourly.csv", index=False)
    b_est, b_lo, b_hi = boot_ci(hb, lambda d: fe_slope(d.nn_dist_m.to_numpy(),
                                                       d.THI.to_numpy(), d.hour))

    # ---- 2. water zone from labeled drinking minutes
    loco = pd.read_parquet(RES / "04_loco_predictions.parquet", columns=["cow", "minute", "label"])
    dr = loco[loco.label == "drinking"].merge(mf, on=["cow", "minute"]).dropna(
        subset=["uwb_x_cm"])
    cl = DBSCAN(eps=100, min_samples=8).fit(dr[["uwb_x_cm", "uwb_y_cm"]])
    dr["zone"] = cl.labels_
    zones = (dr[dr.zone >= 0].groupby("zone")[["uwb_x_cm", "uwb_y_cm"]].mean()
             .assign(n_minutes=dr[dr.zone >= 0].groupby("zone").size()))
    zones.round(1).to_csv(RES / "10_water_zones.csv")
    print(f"Water zones from {len(dr)} labeled drinking minutes:\n{zones.round(0)}\n")
    if zones.empty:
        raise SystemExit("no water zone found - adjust DBSCAN eps/min_samples")
    dz = cdist(pos[["uwb_x_cm", "uwb_y_cm"]], zones[["uwb_x_cm", "uwb_y_cm"]]).min(1)
    pos = pos.assign(at_water=dz <= ZONE_R)
    wd = pos.groupby(["cow", "date"]).at_water.mean().mul(1440).rename("water_zone_min")
    thi_d = pd.read_csv(RES / "05_daily_thi.csv").set_index("date").thi_mean
    wd = wd.reset_index().merge(thi_d, on="date")
    wd.round(2).to_csv(RES / "10_water_zone_daily.csv", index=False)

    def herd_slope(d):
        dm = d.cow.astype("category").cat.codes
        X = np.column_stack([d.thi_mean, pd.get_dummies(dm).to_numpy(float)])
        return np.linalg.lstsq(X, d.water_zone_min.to_numpy(), rcond=None)[0][0]
    w_est, w_lo, w_hi = boot_ci(wd, herd_slope)
    per_cow = wd.groupby("cow").apply(
        lambda g: np.polyfit(g.thi_mean, g.water_zone_min, 1)[0], include_groups=False)

    summ = pd.DataFrame([
        {"measure": "nearest-neighbour distance (m) per +1 THI, hour FE",
         "slope": b_est, "ci90_lo": b_lo, "ci90_hi": b_hi},
        {"measure": "water-zone minutes/day per +1 THI (cow FE)",
         "slope": w_est, "ci90_lo": w_lo, "ci90_hi": w_hi}])
    summ.round(4).to_csv(RES / "10_location_heat_summary.csv", index=False)
    print(summ.round(3).to_string(index=False))
    print("\nPer-cow water-zone slope (min/day per THI):\n", per_cow.round(1).to_string())

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].scatter(pos.uwb_x_cm[::50] / 100, pos.uwb_y_cm[::50] / 100, s=1, c="lightgrey")
    ax[0].scatter(dr.uwb_x_cm / 100, dr.uwb_y_cm / 100, s=4, c="tab:blue", label="drinking (labels)")
    for z in zones.itertuples():
        ax[0].add_patch(plt.Circle((z.uwb_x_cm / 100, z.uwb_y_cm / 100), ZONE_R / 100,
                                   fill=False, color="red"))
    ax[0].set_aspect("equal"); ax[0].set_title("Pen map: UWB positions + water zones (m)")
    ax[0].legend(fontsize=7)
    hb["bin"] = pd.cut(hb.THI, bins=np.arange(55, 86, 3))
    hb.groupby("bin", observed=True).nn_dist_m.mean().plot(ax=ax[1], marker="o")
    ax[1].set_xlabel("hourly THI"); ax[1].set_ylabel("mean nearest-neighbour distance (m)")
    ax[1].set_title(f"Bunching: {b_est:+.3f} m per THI (90% CI {b_lo:+.3f}..{b_hi:+.3f})",
                    fontsize=9)
    ax[1].tick_params(axis="x", rotation=45)
    ax[2].scatter(wd.thi_mean, wd.water_zone_min, s=10)
    ax[2].set_xlabel("daily mean THI"); ax[2].set_ylabel("minutes/day in water zone")
    ax[2].set_title(f"Water zone: {w_est:+.1f} min/day per THI "
                    f"(90% CI {w_lo:+.1f}..{w_hi:+.1f})", fontsize=9)
    fig.tight_layout(); fig.savefig(RES / "10_fig_location_heat.png", dpi=150)


if __name__ == "__main__":
    main()
