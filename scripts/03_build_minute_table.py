#!/usr/bin/env python3
"""03 - Build one 1-minute table for cows C01-C10 (the cows with wearable sensors).

Inputs (mmcows/sensor_data):
  main_data/cbt/Cxx.csv                 1 min   core body temperature
  main_data/ankle/Cxx/Cxx_MMDD.csv      1 min   lying (0/1) from ankle accelerometer
  main_data/thi/average.csv             1 min   indoor THI (pen average; shared by all cows)
  main_data/immu/Txx/Txx_MMDD.csv       10 Hz   neck acceleration (+ magnetometer)
  sub_data/head_direction/Txx/*.csv     10 Hz   neck roll / pitch / yaw
  main_data/uwb/Txx/Txx_MMDD.csv        15 s    3D neck location (cm)
Tag Txx is worn by cow Cxx (same number; per MmCows repo). T13/T14 are stationary -> ignored.
Timestamps are unix seconds; local time is America/Chicago (CDT).

Output: results/03_minute_features.parquet  (one row per cow x minute)
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
SD = BASE / "mmcows/sensor_data"
OUT = BASE / "results"
OUT.mkdir(exist_ok=True)
COWS = [f"C{i:02d}" for i in range(1, 11)]
TZ = "America/Chicago"


def minute(ts):
    return (np.floor(ts.astype(float) / 60) * 60).astype("int64")


def read_dir(d, usecols):
    files = sorted(Path(d).glob("*.csv"))
    if not files:
        return pd.DataFrame(columns=usecols)
    return pd.concat([pd.read_csv(f, usecols=usecols) for f in files], ignore_index=True)


def per_minute_mean(df, cols, prefix=""):
    df = df.assign(minute=minute(df["timestamp"]))
    g = df.groupby("minute")[cols]
    out = g.mean().add_suffix("_mean")
    out = out.join(g.std().add_suffix("_std"))
    return out.add_prefix(prefix)


def cow_table(cow):
    tag = "T" + cow[1:]
    parts = []

    cbt = pd.read_csv(SD / "main_data/cbt" / f"{cow}.csv")
    cbt["minute"] = minute(cbt["timestamp"])
    parts.append(cbt.groupby("minute")["temperature_C"].mean().rename("cbt_C"))

    ank = read_dir(SD / "main_data/ankle" / cow, ["timestamp", "lying"])
    ank["minute"] = minute(ank["timestamp"])
    parts.append(ank.groupby("minute")["lying"].max().rename("ankle_lying"))

    imu = read_dir(SD / "main_data/immu" / tag,
                   ["timestamp", "accel_x_mps2", "accel_y_mps2", "accel_z_mps2"])
    imu.columns = ["timestamp", "ax", "ay", "az"]
    imu["acc_norm"] = np.sqrt(imu.ax**2 + imu.ay**2 + imu.az**2)
    parts.append(per_minute_mean(imu, ["ax", "ay", "az", "acc_norm"], "imu_"))

    hd = read_dir(SD / "sub_data/head_direction" / tag, ["timestamp", "roll", "pitch"])
    parts.append(per_minute_mean(hd, ["roll", "pitch"], "head_"))

    uwb = read_dir(SD / "main_data/uwb" / tag,
                   ["timestamp", "coord_x_cm", "coord_y_cm", "coord_z_cm"])
    uwb = uwb.sort_values("timestamp")
    step = np.hypot(uwb.coord_x_cm.diff(), uwb.coord_y_cm.diff())
    # ignore steps across gaps > 60 s (missing fixes)
    uwb["step_cm"] = step.where(uwb.timestamp.diff() <= 60)
    uwb["minute"] = minute(uwb["timestamp"])
    g = uwb.groupby("minute")
    parts.append(g[["coord_x_cm", "coord_y_cm", "coord_z_cm"]].mean()
                 .rename(columns=lambda c: "uwb_" + c[6] + "_cm"))
    parts.append(g["step_cm"].sum(min_count=1).rename("uwb_move_cm"))

    df = pd.concat(parts, axis=1).sort_index()
    df.index.name = "minute"
    df = df.reset_index()
    df.insert(0, "cow", cow)
    return df


def main():
    thi = pd.read_csv(SD / "main_data/thi/average.csv")
    # NB: column is named temperature_F but values (~25-35) are deg C; we only use THI.
    thi["minute"] = minute(thi["timestamp"])
    thi = thi.groupby("minute")[["THI", "temperature_F", "humidity_per"]].mean()
    thi = thi.rename(columns={"temperature_F": "pen_temp", "humidity_per": "pen_rh"})

    tables = []
    for cow in COWS:
        t = cow_table(cow)
        print(f"{cow}: {len(t):,} minutes; non-missing -> "
              + ", ".join(f"{c}={t[c].notna().mean():.0%}"
                          for c in ["cbt_C", "ankle_lying", "imu_acc_norm_mean",
                                    "head_pitch_mean", "uwb_x_cm"]), flush=True)
        tables.append(t)
    df = pd.concat(tables, ignore_index=True).merge(thi, left_on="minute",
                                                    right_index=True, how="left")
    local = pd.to_datetime(df["minute"], unit="s", utc=True).dt.tz_convert(TZ)
    df.insert(2, "datetime_local", local)
    df.insert(3, "date", local.dt.date.astype(str))
    df.insert(4, "hour", local.dt.hour)
    df.to_parquet(OUT / "03_minute_features.parquet", index=False)
    print(f"\nWrote {OUT/'03_minute_features.parquet'}: {df.shape}")
    print("Date range:", df.datetime_local.min(), "->", df.datetime_local.max())
    print(df.groupby("cow").size().to_string())


if __name__ == "__main__":
    main()
