#!/usr/bin/env python3
"""13 - The farmer's view: milk lost to heat, alerts that come to him, and when to look.

A. Milk at risk from heat (16 cows, daily milk):
   next-day milk ~ today's mean barn THI, each cow compared with herself (cow fixed
   effects; SE clustered by cow). Per-cow sensitivity = mixed model with a random THI
   slope (shrunk toward the herd, so 13 noisy days per cow don't produce wild values).
   Milk at risk tomorrow (kg) = max(0, -slope) x max(0, THI - 68)   [68 = heat-stress onset]
A2. Pen milk prediction (what the app shows as "Milk tomorrow"):
   tomorrow's PEN milk change vs each cow's previous-week normal = a * (3-day mean THI) + b.
   Compared by leave-one-day-out (each day predicted by a model that never saw it) with
   "no change", the old rule (yesterday's THI x A's slope) and a 1-day-THI pen model.
   Per-cow daily prediction was tested separately and did not beat "no change", so only
   the pen total is predicted. Range = 1.28 x SD of the held-out errors (~80 %).
B. When does risk peak? Hour-of-day profiles of barn THI, body temp, lying, drinking,
   standing on hot (mean THI >= 72) vs cooler days -> peak window + best time to check.
C. Alert replay (C01-C10, hour by hour over 14 days, PAST-ONLY baselines - as if live):
   BARN   on hot days (daily mean THI >= 72; in practice from the weather forecast), at the
          first hour barn THI >= 72 -> "start cooling now (heat until ~HH:00)"
   HOT    cow: >= 45 min of the hour with body temp >= 39.2 C AND >= 0.3 C above her
          own previous days at that hour
   REST   cow: lying in the last 4 h < 50 % of her own previous days for that window
          (10:00-20:00 only; needs >= 60 min normal lying in that window)
   WATER  cow: no drinking predicted in the last 6 h (08:00-20:00)
   Same cow + same reason is not repeated within 6 h. Each alert carries her milk at risk.
   These are heat-strain/welfare alerts. Step 08 showed sensor signs do NOT predict which
   cow's milk drops tomorrow, so the app does not claim that.
Outputs: results/13_milk_heat_model.csv, 13_cow_milk_sensitivity.csv,
         13_milk_pen_model.csv, 13_milk_pen_eval.csv, 13_milk_pen_predictions.csv,
         13_hourly_profile.csv,
         13_peak_window.csv, 13_alert_log.csv, 13_alert_summary.csv, 13_fig_timing.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"
THI0, THI_HOT = 68.0, 72.0
DEDUP_H = 6


# ----------------------------------------------------------------------------- A
def milk_model():
    m = pd.read_csv(RES / "05_milk_all16.csv").sort_values(["cow", "date"])
    thi = pd.read_csv(RES / "05_daily_thi.csv")
    full = set(thi.loc[thi.n_min_thi >= 0.9 * 1440, "date"])
    m["milk_next"] = m.groupby("cow").milk_kg.shift(-1)
    m["DIM_next"] = m.groupby("cow").DIM.shift(-1)
    d = m[m.date.isin(full)].dropna(subset=["milk_next", "thi_mean"]).copy()
    fe = smf.ols("milk_next ~ thi_mean + C(cow)", d).fit(
        cov_type="cluster", cov_kwds={"groups": d.cow.astype("category").cat.codes})
    b, se = fe.params["thi_mean"], fe.bse["thi_mean"]
    herd = pd.DataFrame([{"model": "next-day milk ~ THI + cow FE (cluster SE)", "n": int(fe.nobs),
                          "kg_per_THI": b, "ci95_lo": b - 1.96 * se, "ci95_hi": b + 1.96 * se,
                          "p": fe.pvalues["thi_mean"], "thi_onset": THI0}])
    try:
        d["thi_c"] = d.thi_mean - THI0
        mm = smf.mixedlm("milk_next ~ thi_c", d, groups="cow", re_formula="~thi_c").fit()
        cow = (mm.fe_params["thi_c"] + pd.DataFrame(mm.random_effects).T["thi_c"]).rename("kg_per_THI")
    except Exception as e:  # fall back to herd slope for everyone
        print("mixedlm failed, using herd slope:", e)
        cow = pd.Series(b, index=sorted(d.cow.unique()), name="kg_per_THI")
    cow = cow.to_frame()
    cow["kg_lost_on_hot_day"] = (-cow.kg_per_THI).clip(lower=0) * (77 - THI0)
    cow = cow.sort_values("kg_per_THI")
    herd.round(4).to_csv(RES / "13_milk_heat_model.csv", index=False)
    cow.round(3).to_csv(RES / "13_cow_milk_sensitivity.csv", index_label="cow")
    print("A. Milk lost to heat\n", herd.round(3).to_string(index=False))
    print(f"   -> a THI-77 day costs ~{-b * (77 - THI0):.1f} kg/cow tomorrow "
          f"(~{-b * (77 - THI0) * 16:.0f} kg for the 16-cow pen)")
    print("\n   Per-cow (shrunk) kg per THI point; kg lost on a THI-77 day:\n",
          cow.round(2).to_string(), "\n")
    return cow.kg_per_THI


# ----------------------------------------------------------------------------- A2
def pen_model(herd_slope):
    m = pd.read_csv(RES / "05_milk_all16.csv")[["cow", "date", "milk_kg"]].sort_values(["cow", "date"])
    thi = pd.read_csv(RES / "05_daily_thi.csv").set_index("date")
    m["normal"] = m.groupby("cow").milk_kg.transform(
        lambda x: x.shift(1).rolling(7, min_periods=3).mean())
    pen = m.groupby("date").agg(milk=("milk_kg", "sum"), normal=("normal", "sum"),
                                n=("normal", "count"))
    n_cows = int(pen.n.max())
    pen["dev"] = (pen.milk - pen.normal).where(pen.n == n_cows)
    t = thi.thi_mean.reindex(pen.index)
    d = pd.DataFrame({"thi1": t, "thi3": t.rolling(3, min_periods=1).mean(),
                      "y": pen.dev.shift(-1)}).dropna()

    def lodo(col):
        pred = []
        for i in d.index:
            tr = d.drop(i)
            a, b = np.polyfit(tr[col], tr.y, 1)
            pred.append(a * d.loc[i, col] + b)
        return np.array(pred)

    preds = {"no change": np.zeros(len(d)),
             "old rule: yesterday's THI x herd slope":
                 -np.maximum(0, -herd_slope) * np.maximum(0, d.thi1.values - THI0) * n_cows,
             "pen model, 1-day THI": lodo("thi1"),
             "pen model, 3-day THI (used)": lodo("thi3")}
    ev = pd.DataFrame([{"model": k, "n_days": len(d),
                        "MAE_kg": np.abs(v - d.y.values).mean(),
                        "r": (np.corrcoef(v, d.y)[0, 1] if np.std(v) > 0 else np.nan)}
                       for k, v in preds.items()])
    ev["better_than_no_change"] = 1 - ev.MAE_kg / ev.MAE_kg.iloc[0]
    a, b = np.polyfit(d.thi3, d.y, 1)
    res = d.y.values - preds["pen model, 3-day THI (used)"]
    model = pd.DataFrame([{"a_kg_per_THI": a, "b_kg": b, "zero_at_THI3": -b / a,
                           "per_cow_kg_per_THI": a / n_cows, "heldout_MAE_kg": np.abs(res).mean(),
                           "heldout_SD_kg": res.std(ddof=1), "range80_kg": 1.28 * res.std(ddof=1),
                           "n_days": len(d), "n_cows": n_cows}])
    out = d.assign(pred_heldout=preds["pen model, 3-day THI (used)"]).rename(
        columns={"y": "actual_next_day_change"})
    model.round(4).to_csv(RES / "13_milk_pen_model.csv", index=False)
    ev.round(3).to_csv(RES / "13_milk_pen_eval.csv", index=False)
    out.round(2).to_csv(RES / "13_milk_pen_predictions.csv", index_label="date")
    print("A2. Pen milk prediction (leave-one-day-out)\n", ev.round(2).to_string(index=False))
    print(f"   used: change = {a:.2f} x THI3 {b:+.1f}  (zero at THI3 {-b / a:.1f}); "
          f"held-out MAE {np.abs(res).mean():.1f} kg, 80% range +/-{1.28 * res.std(ddof=1):.0f} kg\n")


# ----------------------------------------------------------------------------- data
def hourly_table():
    mf = pd.read_parquet(RES / "03_minute_features.parquet",
                         columns=["cow", "minute", "date", "hour", "cbt_C", "ankle_lying", "THI"])
    pr = pd.read_parquet(RES / "04_minute_predictions.parquet",
                         columns=["cow", "minute", "pred_behavior"])
    df = mf.merge(pr, on=["cow", "minute"], how="left")
    df["cbt"] = df.cbt_C.where(df.cbt_C.between(37.5, 42))
    df["hot_min"] = (df.cbt >= 39.2).astype(float).where(df.cbt.notna())
    for b in ["drinking", "standing", "feeding"]:
        df[b] = (df.pred_behavior == b).astype(float).where(df.pred_behavior.notna())
    df["hr"] = df.minute // 3600
    h = df.groupby(["cow", "hr"]).agg(
        date=("date", "first"), hour=("hour", "first"), THI=("THI", "mean"),
        cbt=("cbt", "mean"), hot_min=("hot_min", "sum"), lying_min=("ankle_lying", "sum"),
        drinking_min=("drinking", "sum"), standing_min=("standing", "sum"),
        feeding_min=("feeding", "sum"), n=("minute", "count")).reset_index()
    return h[h.n >= 45].copy()


# ----------------------------------------------------------------------------- B
def timing(h):
    thi_d = pd.read_csv(RES / "05_daily_thi.csv").set_index("date").thi_mean
    h = h.assign(hot_day=h.date.map(thi_d) >= THI_HOT)
    prof = h.groupby(["hot_day", "hour"]).agg(
        THI=("THI", "mean"), cbt=("cbt", "mean"), lying_min=("lying_min", "mean"),
        drinking_min=("drinking_min", "mean"), standing_min=("standing_min", "mean")
    ).reset_index()
    prof.round(3).to_csv(RES / "13_hourly_profile.csv", index=False)
    hot = prof[prof.hot_day].set_index("hour")
    hot_hours = hot.index[hot.THI >= THI_HOT].tolist()
    win = (min(hot_hours), max(hot_hours) + 1) if hot_hours else (np.nan, np.nan)
    peak = pd.DataFrame([{
        "hot_day_THI>=72_from": win[0], "hot_day_THI>=72_to": win[1],
        "THI_peak_hour": int(hot.THI.idxmax()), "body_temp_peak_hour": int(hot.cbt.idxmax()),
        "least_lying_hour_10_20": int(hot.loc[10:19].lying_min.idxmin()),
        "most_drinking_hour": int(hot.drinking_min.idxmax()),
        # behaviour signs (least lying, most drinking) peak mid-afternoon -> walk-through then;
        # body temp peaks later -> keep cooling into the evening
        "recommended_check_hour": int(hot.loc[10:19].lying_min.idxmin()),
        "keep_cooling_until_hour": int(hot.cbt.idxmax()) + 1,
    }])
    peak.to_csv(RES / "13_peak_window.csv", index=False)
    print("B. Timing on hot days\n", peak.to_string(index=False), "\n")
    return prof, peak


# ----------------------------------------------------------------------------- C
def alerts(h, cow_sens):
    h = h.sort_values(["cow", "hr"]).copy()
    days = sorted(h.date.unique())
    # rolling windows within each cow
    g = h.groupby("cow")
    h["lying_4h"] = g.lying_min.transform(lambda x: x.rolling(4, min_periods=3).sum())
    h["drink_6h"] = g.drinking_min.transform(lambda x: x.rolling(6, min_periods=5).sum())
    # past-only baselines per cow x hour-of-day (expanding mean over previous days)
    for col in ["cbt", "lying_4h"]:
        h[f"{col}_base"] = (h.groupby(["cow", "hour"])[col]
                            .transform(lambda x: x.shift(1).expanding(min_periods=3).mean()))
    sens = cow_sens.reindex(h.cow.unique()).fillna(cow_sens.median())
    thi_d = pd.read_csv(RES / "05_daily_thi.csv").set_index("date").thi_mean
    risk = lambda cow, date: max(0.0, -sens[cow]) * max(0.0, thi_d.get(date, THI0) - THI0)

    ev = []
    # barn alerts
    herd = h.groupby("hr").agg(THI=("THI", "mean"), date=("date", "first"),
                               hour=("hour", "first")).reset_index()
    for date, gd in herd.groupby("date"):
        hot = gd[gd.THI >= THI_HOT]
        # only on real hot days (forecast daily mean THI >= 72), not every brief afternoon peak
        if len(hot) and thi_d.get(date, 0) >= THI_HOT:
            first, last = hot.iloc[0], hot.iloc[-1]
            ev.append({"time_hr": first.hr, "date": date, "hour": int(first.hour), "cow": "BARN",
                       "reason": f"Barn THI {first.THI:.0f} - heat until ~{int(last.hour) + 1}:00",
                       "action": "Start fans + soakers now; check all water troughs",
                       "kg_at_risk": sum(max(0.0, -v) * max(0.0, thi_d.get(date, THI0) - THI0)
                                         for v in cow_sens.values)})  # all 16 cows
    # cow alerts
    rules = [
        ("HOT", (h.hot_min >= 45) & (h.cbt - h.cbt_base >= 0.3),
         lambda r: f"Body temp {r.cbt:.1f} °C ({r.cbt - r.cbt_base:+.1f} vs her normal)",
         "Move her to the coolest stalls / soak; check she can reach water"),
        ("REST", h.hour.between(10, 19) & (h.lying_4h_base >= 60)
         & (h.lying_4h < 0.5 * h.lying_4h_base),
         lambda r: f"Lay down {r.lying_4h:.0f} min in last 4 h (normal {r.lying_4h_base:.0f})",
         "Check stalls are cool & free; look for lameness or bullying"),
        ("WATER", h.hour.between(8, 19) & (h.drink_6h == 0),
         lambda r: "No drinking seen in the last 6 h",
         "Check her trough / access to water"),
    ]
    for code, mask, why, act in rules:
        for r in h[mask.fillna(False)].itertuples():
            ev.append({"time_hr": r.hr, "date": r.date, "hour": int(r.hour), "cow": r.cow,
                       "reason": why(r), "action": act, "kg_at_risk": risk(r.cow, r.date),
                       "code": code})
    log = pd.DataFrame(ev).sort_values("time_hr")
    log["code"] = log.code.fillna("BARN")
    # de-duplicate: same cow + code within DEDUP_H hours
    keep, last = [], {}
    for r in log.itertuples():
        k = (r.cow, r.code)
        keep.append(k not in last or r.time_hr - last[k] >= DEDUP_H)
        if keep[-1]:
            last[k] = r.time_hr
    log = log[keep]
    log["time"] = pd.to_datetime(log.time_hr * 3600, unit="s", utc=True).dt.tz_convert(
        "America/Chicago").dt.strftime("%m-%d %H:%M")
    log = log[log.date.isin(days)]
    log[["time", "date", "hour", "cow", "code", "reason", "action", "kg_at_risk"]].round(2) \
        .to_csv(RES / "13_alert_log.csv", index=False)

    summ = log.groupby(["date", "code"]).size().unstack(fill_value=0)
    summ["total_cow_alerts"] = summ.drop(columns="BARN", errors="ignore").sum(axis=1)
    summ = summ.join(thi_d.rename("thi_mean"))
    summ.to_csv(RES / "13_alert_summary.csv")
    print("C. Alerts per day (replayed hour by hour, past-only baselines)\n", summ.round(1))
    print("\nCow alerts by hour of day:\n",
          log[log.cow != "BARN"].groupby("hour").size().to_string())
    return log


def main():
    sens = milk_model()
    herd_slope = float(pd.read_csv(RES / "13_milk_heat_model.csv").kg_per_THI.iloc[0])
    pen_model(herd_slope)
    h = hourly_table()
    prof, peak = timing(h)
    log = alerts(h, sens)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for hot, c in [(False, "steelblue"), (True, "firebrick")]:
        p = prof[prof.hot_day == hot]
        lab = "hot days (THI ≥ 72)" if hot else "cooler days"
        ax[0].plot(p.hour, p.THI, c=c, label=lab); ax[1].plot(p.hour, p.cbt, c=c, label=lab)
        ax[2].plot(p.hour, p.lying_min, c=c, label=lab)
    ax[0].axhline(THI_HOT, ls=":", c="grey"); ax[0].set_title("Barn THI by hour")
    ax[1].set_title("Body temperature by hour (°C)"); ax[2].set_title("Minutes lying per hour")
    for a in ax:
        a.set_xlabel("hour of day"); a.legend(fontsize=8); a.set_xticks(range(0, 24, 3))
        if not np.isnan(peak.iloc[0, 0]):
            a.axvspan(peak.iloc[0, 0], peak.iloc[0, 1], color="orange", alpha=0.15)
    fig.tight_layout(); fig.savefig(RES / "13_fig_timing.png", dpi=150)


if __name__ == "__main__":
    main()
