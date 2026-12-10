#!/usr/bin/env python3
"""28 - Hour-by-hour numbers for the phone mockup's "Her day" heatmap.

Same rules as the app's hourly_cow() (16_app.py): per cow x date x hour from the minute tables -
body temperature (bolus, 37.5-42 °C kept), share of the hour lying (ankle tag), feeding and
drinking (behaviour model) - plus "her normal" = her mean at that hour on previous days.

Writes results/28_mockup_hourly.csv (cow, hour, body_C, body_C_normal, lying_pct, feeding_pct,
water_pct) for the cows and day in COWS / DAY below.
Run: sbatch scripts/28_mockup_hourly.sh
"""
from pathlib import Path

import pandas as pd

RES = (Path(__file__).resolve().parents[1] / "results")
COWS = ["C01", "C09"]
DAY = "2023-07-27"


def main():
    mf = pd.read_parquet(RES / "03_minute_features.parquet",
                         columns=["cow", "minute", "date", "hour", "cbt_C", "ankle_lying"])
    mf = mf[mf.cow.isin(COWS)]
    pr = pd.read_parquet(RES / "04_minute_predictions.parquet",
                         columns=["cow", "minute", "pred_behavior"])
    pr = pr[pr.cow.isin(COWS)]
    df = mf.merge(pr, on=["cow", "minute"], how="left")
    df["cbt"] = df.cbt_C.where(df.cbt_C.between(37.5, 42))
    for b in ["drinking", "feeding"]:
        df[b] = (df.pred_behavior == b).astype(float)
    h = df.groupby(["cow", "date", "hour"]).agg(
        body_C=("cbt", "mean"), lying_pct=("ankle_lying", "mean"),
        water_pct=("drinking", "mean"), feeding_pct=("feeding", "mean")).reset_index()
    for col in ["lying_pct", "water_pct", "feeding_pct"]:
        h[col] *= 100
    h = h.sort_values(["cow", "hour", "date"])
    h["body_C_normal"] = (h.groupby(["cow", "hour"]).body_C
                          .transform(lambda x: x.shift(1).expanding(min_periods=2).mean()))
    out = h[h.date == DAY][["cow", "hour", "body_C", "body_C_normal", "lying_pct", "feeding_pct",
                            "water_pct"]].round(2).sort_values(["cow", "hour"])
    out.to_csv(RES / "28_mockup_hourly.csv", index=False)
    print(out.to_string(index=False))
    print(f"\nwrote {RES / '28_mockup_hourly.csv'} ({len(out)} rows)")


if __name__ == "__main__":
    main()
