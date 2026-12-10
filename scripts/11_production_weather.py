#!/usr/bin/env python3
"""11 - Context: (A) who is heat-sensitive, (B) can outdoor weather warn us a day ahead?

A. Heat sensitivity vs cow traits (C01-C10, n = 10 -> descriptive only):
   mean milk during study, DIM, pregnancy status / days pregnant at the last check before
   or during the study, number of past calvings ('Freshen' events, parity proxy), number of
   past 'Medical diagnosis' records. Spearman correlations with the HSI from step 06.
B. Outdoor weather (mmcows/sensor_data/main_data/weather/MM_DD_YYYY.xlsx, 5-min, deg F):
   outdoor THI = T_F - (0.55 - 0.0055 * RH) * (T_F - 58)   (NRC 1971)
   - hourly barn THI vs outdoor THI (correlation, typical offset)
   - day-ahead rule: barn hours at THI >= 72 predicted from outdoor max THI of that day
     (stand-in for tomorrow's forecast); leave-one-day-out error
   - outdoor max THI on herd-event days (step 07) vs other days
Outputs: results/11_hsi_vs_traits.csv, 11_trait_correlations.csv, 11_outdoor_daily.csv,
         11_weather_forecast_rule.csv, 11_fig_weather.png
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"
SD = BASE / "mmcows/sensor_data"
START = pd.Timestamp("2023-07-21")
END = pd.Timestamp("2023-08-04")


def num(s):
    m = re.search(r"-?\d+(\.\d+)?", str(s))
    return float(m.group()) if m else np.nan


def traits():
    rows = []
    for i in range(1, 11):
        cow = f"C{i:02d}"
        h = pd.read_csv(SD / f"sub_data/health_records/{cow}.csv", encoding="utf-8-sig")
        h["dt"] = pd.to_datetime(h.Date, format="%Y-%m-%d %I %p", errors="coerce")
        fresh = h[(h.Event == "Freshen") & (h.dt <= END)].dt.max()
        pc = h[(h.Event == "Preg Check") & (h.dt <= END)].sort_values("dt")
        if pd.notna(fresh):  # only checks from the current lactation
            pc = pc[pc.dt > fresh]
        last = pc.iloc[-1] if len(pc) else None
        status, days = "unknown", np.nan
        if last is not None:
            desc = str(last["Description"])
            status = "pregnant" if desc.lower().startswith("preg") else "open"
            m = re.search(r"(\d+)\s*DAYS", desc)
            if m:
                mid = START + (END - START) / 2
                days = int(m.group(1)) + (mid - last["dt"]).days  # days pregnant mid-study
        rows.append({"cow": cow, "preg_status": status, "days_pregnant_mid": days,
                     "n_calvings_before": int(((h.Event == "Freshen") & (h.dt < START)).sum()),
                     "n_medical_before": int(((h.Event == "Medical diagnosis")
                                              & (h.dt < START)).sum())})
    t = pd.DataFrame(rows)
    milk = pd.read_csv(RES / "05_milk_all16.csv")
    t = t.merge(milk.groupby("cow").agg(milk_mean_kg=("milk_kg", "mean"),
                                        DIM_mid=("DIM", "median")).reset_index(), on="cow")
    hsi = pd.read_csv(RES / "06_hsi_ranking.csv")[["cow", "HSI", "rank"]]
    t = t.merge(hsi, on="cow").sort_values("rank")
    t.round(2).to_csv(RES / "11_hsi_vs_traits.csv", index=False)
    cors = []
    for c in ["milk_mean_kg", "DIM_mid", "days_pregnant_mid", "n_calvings_before",
              "n_medical_before"]:
        ok = t[c].notna()
        if ok.sum() >= 5 and t.loc[ok, c].nunique() > 1:
            r, p = spearmanr(t.loc[ok, "HSI"], t.loc[ok, c])
            cors.append({"trait": c, "n": int(ok.sum()), "spearman_rho": r, "p_value": p})
    cors = pd.DataFrame(cors)
    cors.round(3).to_csv(RES / "11_trait_correlations.csv", index=False)
    print("A. HSI vs cow traits (n = 10, descriptive)\n", t.round(2).to_string(index=False),
          "\n\n", cors.round(3).to_string(index=False), "\n")


def outdoor():
    rows = []
    for f in sorted((SD / "main_data/weather").glob("*.xlsx")):
        date = pd.to_datetime(f.stem, format="%m_%d_%Y")
        w = pd.read_excel(f)
        w["dt"] = date + pd.to_timedelta(w.Time.astype(str))
        w["T_F"] = w.Temperature.map(num)
        w["RH"] = w.Humidity.map(num)
        rows.append(w[["dt", "T_F", "RH"]])
    w = pd.concat(rows).dropna()
    w["THI_out"] = w.T_F - (0.55 - 0.0055 * w.RH) * (w.T_F - 58)
    w["date"] = w.dt.dt.strftime("%Y-%m-%d")
    w["hr"] = w.dt.dt.floor("h")
    return w


def weather():
    w = outdoor()
    # barn THI hourly (local time, naive) from step 03
    mf = pd.read_parquet(RES / "03_minute_features.parquet",
                         columns=["minute", "datetime_local", "THI"]).drop_duplicates("minute")
    mf["hr"] = mf.datetime_local.dt.tz_localize(None).dt.floor("h")
    barn = mf.groupby("hr").THI.mean().rename("THI_barn")
    hw = w.groupby("hr").THI_out.mean().to_frame().join(barn, how="inner").dropna()
    r_h = hw.corr().iloc[0, 1]
    offset = (hw.THI_barn - hw.THI_out).mean()

    daily = w.groupby("date").agg(thi_out_mean=("THI_out", "mean"), thi_out_max=("THI_out", "max"),
                                  T_out_max_F=("T_F", "max")).reset_index()
    barn_d = pd.read_csv(RES / "05_daily_thi.csv")
    herd = pd.read_csv(RES / "07_herd_days.csv")[["date", "herd_event"]]
    daily = daily.merge(barn_d[["date", "thi_mean", "thi_hours_ge72"]], on="date") \
                 .merge(herd, on="date", how="left")
    full = daily[daily.date.between("2023-07-22", "2023-08-03")].copy()
    full.round(2).to_csv(RES / "11_outdoor_daily.csv", index=False)

    # day-ahead rule: barn hours THI>=72 ~ outdoor max THI, leave-one-day-out
    preds = []
    for i in full.index:
        tr = full.drop(i)
        b, a = np.polyfit(tr.thi_out_max, tr.thi_hours_ge72, 1)
        preds.append(a + b * full.loc[i, "thi_out_max"])
    full["pred_hours_ge72"] = np.clip(preds, 0, 24)
    b, a = np.polyfit(full.thi_out_max, full.thi_hours_ge72, 1)
    x12 = (12 - a) / b
    mae = (full.pred_hours_ge72 - full.thi_hours_ge72).abs().mean()
    ev = full.groupby(full.herd_event.fillna(False)).thi_out_max.agg(["mean", "min", "max", "count"])
    rule = pd.DataFrame([
        {"item": "hourly corr(barn THI, outdoor THI)", "value": r_h},
        {"item": "mean barn - outdoor THI (hourly)", "value": offset},
        {"item": "barn h>=72 per +1 outdoor max THI", "value": b},
        {"item": "outdoor max THI giving >= 12 h barn THI>=72", "value": x12},
        {"item": "leave-one-day-out MAE (hours)", "value": mae}])
    rule.round(3).to_csv(RES / "11_weather_forecast_rule.csv", index=False)
    print("B. Outdoor weather\n", rule.round(2).to_string(index=False))
    print("\nOutdoor max THI on herd-event days (True) vs others:\n", ev.round(1))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(hw.index, hw.THI_out, label="outdoor", c="tab:orange")
    ax[0].plot(hw.index, hw.THI_barn, label="barn", c="tab:red")
    ax[0].axhline(72, ls=":", c="grey"); ax[0].legend(); ax[0].set_ylabel("THI")
    ax[0].set_title(f"Barn vs outdoor THI (hourly r = {r_h:.2f})")
    ax[0].tick_params(axis="x", rotation=30)
    c = np.where(full.herd_event.fillna(False), "red", "steelblue")
    ax[1].scatter(full.thi_out_max, full.thi_hours_ge72, c=c)
    xs = np.linspace(full.thi_out_max.min(), full.thi_out_max.max(), 10)
    ax[1].plot(xs, a + b * xs, c="grey")
    ax[1].axhline(12, ls=":", c="grey")
    ax[1].set_xlabel("outdoor max THI (forecast stand-in)")
    ax[1].set_ylabel("barn hours THI >= 72")
    ax[1].set_title(f"Day-ahead rule: outdoor max THI >= {x12:.0f} -> >= 12 h barn heat\n"
                    f"(red = herd-event day; LODO MAE {mae:.1f} h)", fontsize=9)
    fig.tight_layout(); fig.savefig(RES / "11_fig_weather.png", dpi=150)


def main():
    traits()
    weather()


if __name__ == "__main__":
    main()
