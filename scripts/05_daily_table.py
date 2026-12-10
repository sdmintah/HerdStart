#!/usr/bin/env python3
"""05 - Daily per-cow table: heat load, CBT, behavior time budgets, milk.

Inputs : results/03_minute_features.parquet, results/04_minute_predictions.parquet,
         mmcows/sensor_data/main_data/milk/Cxx.csv (daily, timestamp = 12:00 CDT of that date)
Outputs: results/05_daily_cow.csv     one row per cow x date (C01-C10)
         results/05_daily_thi.csv     pen THI per date
         results/05_milk_all16.csv    milk for all 16 cows (C11-C16 have no wearables)

Definitions (edit the constants below if you prefer other thresholds):
  CBT cleaning: readings < 37.5 C are water-intake drops (cold water hits the rumen
                bolus), not body temperature -> removed from CBT stats, counted as a
                drinking proxy (cbt_drop_min). Readings > 42 C removed as artefacts.
  Heat stress : THI >= 68 (onset of heat stress in lactating cows, Zimbelman et al. 2009)
                and THI >= 72 (classic threshold).
  Hyperthermia: CBT >= 39.2 C minutes.
  Night CBT   : mean CBT 00:00-05:59 (cooling-off after the previous day's heat);
                afternoon CBT 13:00-18:59; afternoon standing = predicted standing 12-18 h.
  Time budgets: minutes/day of ankle lying and of each predicted behavior, scaled to
                24 h by the fraction of the day observed. Days < 90% observed
                (07-21 starts 12:30, 08-04 ends 07:00) get full_day = False.
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"
MILK = BASE / "mmcows/sensor_data/main_data/milk"
TZ = "America/Chicago"
CBT_LOW, CBT_HIGH, CBT_HOT = 37.5, 42.0, 39.2
THI_1, THI_2 = 68, 72
MIN_COVER = 0.9


def main():
    mf = pd.read_parquet(RES / "03_minute_features.parquet")
    pr = pd.read_parquet(RES / "04_minute_predictions.parquet",
                         columns=["cow", "minute", "pred_behavior", "pred_conf", "sensor_mode",
                                  "pred_imu_ankle", "pred_imu"])
    df = mf.merge(pr, on=["cow", "minute"], how="left")

    cbt = df.cbt_C.where((df.cbt_C >= CBT_LOW) & (df.cbt_C <= CBT_HIGH))
    df["cbt_clean"] = cbt
    df["cbt_drop"] = (df.cbt_C < CBT_LOW).astype(float).where(df.cbt_C.notna())
    df["cbt_hot"] = (cbt >= CBT_HOT).astype(float).where(cbt.notna())

    g = df.groupby(["cow", "date"])
    day = pd.DataFrame({
        "n_min_ankle": g.ankle_lying.count(),
        "n_min_cbt": g.cbt_C.count(),
        "n_min_pred": g.pred_behavior.count(),
        "cbt_mean": g.cbt_clean.mean(),
        "cbt_max": g.cbt_clean.max(),
        "cbt_p95": g.cbt_clean.quantile(0.95),
        "cbt_hot_min": g.cbt_hot.sum(),
        "cbt_drop_min": g.cbt_drop.sum(),
        "lying_frac": g.ankle_lying.mean(),
        "move_m": g.uwb_move_cm.sum() / 100,
        "pred_conf_mean": g.pred_conf.mean(),
    })
    day["lying_min"] = day.lying_frac * 1440
    budgets = (df.dropna(subset=["pred_behavior"])
               .groupby(["cow", "date"]).pred_behavior.value_counts(normalize=True)
               .unstack(fill_value=0) * 1440)
    day = day.join(budgets.add_prefix("pred_").add_suffix("_min"))
    # night-time CBT (00:00-05:59): does she cool down after the day's heat?
    night = df[df.hour < 6].groupby(["cow", "date"]).cbt_clean.mean().rename("cbt_night")
    aft = df[(df.hour >= 13) & (df.hour < 19)].groupby(["cow", "date"])
    day = day.join(night).join(aft.cbt_clean.mean().rename("cbt_afternoon"))
    # afternoon (12:00-17:59) standing minutes, scaled to the 6-h window
    pm = df[(df.hour >= 12) & (df.hour < 18)].dropna(subset=["pred_behavior"])
    day = day.join((pm.groupby(["cow", "date"]).pred_behavior
                    .apply(lambda x: (x == "standing").mean() * 360)).rename("pm_standing_min"))
    # sensor availability: share of minutes classified with the full sensor set
    day = day.join(g.sensor_mode.apply(lambda x: (x == "all").mean()).rename("frac_full_sensors"))
    # reduced-sensor budgets (sensor-dropout comparison, step 08)
    for col in ["pred_imu_ankle", "pred_imu"]:
        b = (df.groupby(["cow", "date"])[col].value_counts(normalize=True)
             .unstack(fill_value=0) * 1440)
        day = day.join(b[["feeding", "lying"]].add_prefix(col + "_").add_suffix("_min"))
    n_uwb = g.uwb_x_cm.count()
    day["move_m"] = day.move_m * 1440 / n_uwb.where(n_uwb > 0)  # per 24 h of UWB data
    day["full_day"] = (day[["n_min_ankle", "n_min_cbt"]].min(axis=1) / 1440) >= MIN_COVER

    # pen THI per date (shared by all cows)
    thi = mf.drop_duplicates("minute").groupby("date").agg(
        thi_mean=("THI", "mean"), thi_max=("THI", "max"), thi_min=("THI", "min"),
        thi_hours_ge68=("THI", lambda x: (x >= THI_1).sum() / 60),
        thi_hours_ge72=("THI", lambda x: (x >= THI_2).sum() / 60),
        n_min_thi=("THI", "count"))
    thi.to_csv(RES / "05_daily_thi.csv")
    day = day.reset_index().merge(thi.reset_index(), on="date", how="left")

    # milk (all 16 cows)
    milk = []
    for f in sorted(MILK.glob("C*.csv")):
        m = pd.read_csv(f)
        m["cow"] = f.stem
        m["date"] = (pd.to_datetime(m.timestamp, unit="s", utc=True)
                     .dt.tz_convert(TZ).dt.date.astype(str))
        milk.append(m[["cow", "date", "milk_weight_kg", "DIM"]])
    milk = pd.concat(milk).rename(columns={"milk_weight_kg": "milk_kg"})
    milk = milk.merge(thi.reset_index()[["date", "thi_mean", "thi_max", "thi_hours_ge68"]],
                      on="date", how="left")
    milk.to_csv(RES / "05_milk_all16.csv", index=False)
    day = day.merge(milk[["cow", "date", "milk_kg", "DIM"]], on=["cow", "date"], how="left")

    day = day.sort_values(["cow", "date"])
    day.round(3).to_csv(RES / "05_daily_cow.csv", index=False)
    print(f"Wrote 05_daily_cow.csv {day.shape}; full days: {day.full_day.sum()}")
    print(thi.round(1).to_string())
    show = ["cow", "date", "full_day", "thi_mean", "cbt_mean", "cbt_hot_min",
            "lying_min", "milk_kg"] + [c for c in day.columns if c.startswith("pred_")
                                       and c.endswith("_min")]
    print(day[show].head(20).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
