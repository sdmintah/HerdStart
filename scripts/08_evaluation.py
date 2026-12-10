#!/usr/bin/env python3
"""08 - Does the tool work? Early-warning evaluation, next-day milk forecast, sensor dropout.

A. Early warning (cows C01-C10): do today's SENSOR flags (body temp, night temp, lying,
   feeding - milk itself excluded) pick out cows whose milk drops TOMORROW?
   Outcome: next-day milk >= 5 % below her own expected (past-only baseline), two versions:
     raw      (any drop, incl. herd-wide)      cow (herd change removed, as in step 07)
   Strategies compared:
     THI rule        - check every cow when daily mean THI >= 72   (what a farm does today)
     HSI top-3       - on THI >= 72 days check the 3 most heat-sensitive cows (step 06)
                       NB: HSI uses all 13 days -> slightly optimistic
     sensor flags    - any step-07 sensor flag today
     sensor score    - continuous: sum of adverse herd-adjusted z's (AUC reported)
   Metrics: #checks, precision, recall, lift (= precision / base rate).

B. Next-day milk forecast (features only from day d -> predict d+1). Ridge models are
   evaluated by FORWARD-CHAINING: for each target day, trained only on (all cows')
   earlier target days - as on a real farm. (Leave-one-cow-out would leak, because other
   cows' milk on the same target day shares the herd-wide change.)
     persistence     milk(d+1) = milk(d)
     own-curve       her milk ~ DIM line fitted on her days <= d
     ridge THI-only  own-curve + ridge on residual with THI features (no wearables)
     ridge +sensors  own-curve + ridge on residual with THI + CBT/night CBT/lying/feeding z's
   Metrics: MAE, RMSE (kg); skill = 1 - MAE/MAE(persistence).

C. Sensor dropout: daily feeding / lying minutes from collar+ankle and collar-only
   models vs the full model (correlation, mean absolute difference). NB: the "full"
   budgets already use the collar+ankle fallback for the ~5 % of minutes without UWB,
   so agreement is slightly inflated.

Outputs: results/08_early_warning_eval.csv, 08_milk_forecast_eval.csv,
         08_milk_forecast_predictions.csv, 08_sensor_dropout.csv, 08_fig_forecast.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"
DROP = -5.0
SENSOR_FLAGS = ["cbt_high", "cbt_hot_time", "night_cbt_high", "lying_low", "feeding_low"]
ADVERSE = {"cbt_z_cow": 1, "cbt_hot_z_cow": 1, "night_cbt_z_cow": 1,
           "lying_z_cow": -1, "feeding_z_cow": -1}


def next_day(df, cols):
    df = df.sort_values(["cow", "date"]).copy()
    for c in cols:
        df[f"next_{c}"] = df.groupby("cow")[c].shift(-1)
    return df


def score(name, flag, y):
    ok = y.notna()
    f, yy = flag[ok].astype(bool), y[ok].astype(bool)
    base = yy.mean()
    tp = (f & yy).sum()
    prec = tp / f.sum() if f.sum() else np.nan
    return {"strategy": name, "n_cow_days": int(ok.sum()), "base_rate": base,
            "n_checks": int(f.sum()), "hits": int(tp), "precision": prec,
            "recall": tp / yy.sum() if yy.sum() else np.nan,
            "lift": prec / base if base else np.nan}


def part_a(fl):
    d = fl[fl.confidence.str.startswith(("high", "medium"))].copy()
    d = next_day(fl, ["milk_dev", "milk_dev_cow"]).loc[d.index]
    d["sensor_score"] = sum(np.clip(s * d[c].fillna(0), 0, None) for c, s in ADVERSE.items())
    d["any_sensor_flag"] = d[SENSOR_FLAGS].any(axis=1)
    hot = d.thi_mean >= 72
    rows = []
    for outcome, col in [("raw next-day drop", "next_milk_dev"),
                         ("cow-specific next-day drop", "next_milk_dev_cow")]:
        y = (d[col] <= DROP).where(d[col].notna())
        for r in [score("THI rule (all cows if THI>=72)", hot, y),
                  score("HSI top-3 on THI>=72 days", hot & (d.hsi_rank <= 3), y),
                  score("sensor flags (ours)", d.any_sensor_flag, y),
                  score("sensor flags on THI>=72 days", d.any_sensor_flag & hot, y)]:
            rows.append({"outcome": outcome, **r})
        ok = y.notna()
        for nm, sc in [("AUC: sensor score", d.sensor_score), ("AUC: THI", d.thi_mean)]:
            try:
                auc = roc_auc_score(y[ok].astype(int), sc[ok])
            except ValueError:
                auc = np.nan
            rows.append({"outcome": outcome, "strategy": nm, "n_cow_days": int(ok.sum()),
                         "base_rate": y[ok].mean(), "auc": auc})
    t = pd.DataFrame(rows)
    t.round(3).to_csv(RES / "08_early_warning_eval.csv", index=False)
    print("A. Early warning (outcome = next-day milk drop >= 5 %)\n",
          t.round(3).to_string(index=False), "\n")


def own_curve_expectation(g):
    """expected milk for day i+1 from her days <= i (milk ~ DIM line)."""
    out = []
    for i in range(len(g)):
        hist = g.iloc[max(0, i - 6):i + 1].dropna(subset=["milk_kg", "DIM"])
        if len(hist) < 3 or i + 1 >= len(g):
            out.append(np.nan); continue
        b, a = np.polyfit(hist.DIM, hist.milk_kg, 1)
        out.append(a + b * g.DIM.iloc[i + 1])
    return pd.Series(out, index=g.index)


def part_b(fl):
    d = fl[fl.cow.isin([f"C{i:02d}" for i in range(1, 11)])].sort_values(["cow", "date"]).copy()
    d = next_day(d, ["milk_kg", "thi_mean", "thi_hours_ge72", "date"])
    d["own_curve"] = d.groupby("cow", group_keys=False)[["milk_kg", "DIM"]].apply(
        own_curve_expectation)
    d = d.dropna(subset=["next_milk_kg", "own_curve", "milk_kg"])
    d["resid_target"] = d.next_milk_kg - d.own_curve
    thi_feats = ["thi_mean", "thi_hours_ge72", "next_thi_mean", "milk_dev"]
    sens_feats = thi_feats + ["cbt_z", "night_cbt_z_cow", "lying_z", "feeding_z_cow",
                              "cbt_hot_z_cow"]
    d[sens_feats] = d[sens_feats].fillna(0)
    preds = {"persistence": d.milk_kg, "own-curve": d.own_curve}
    for name, feats in [("ridge THI-only", thi_feats), ("ridge +sensors", sens_feats)]:
        p = pd.Series(np.nan, index=d.index)
        for t in sorted(d.next_date.unique()):
            tr, te = d.next_date < t, d.next_date == t
            if tr.sum() < 20:
                continue
            m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))
            m.fit(d.loc[tr, feats], d.loc[tr, "resid_target"])
            p[te] = d.loc[te, "own_curve"] + m.predict(d.loc[te, feats])
        preds[name] = p
    # compare every model on the same rows (those the ridge could forecast)
    keep = preds["ridge +sensors"].notna()
    d = d[keep]
    preds = {k: v[keep] for k, v in preds.items()}
    y = d.next_milk_kg
    mae0 = (preds["persistence"] - y).abs().mean()
    rows = [{"model": k, "n": int(p.notna().sum()), "MAE_kg": (p - y).abs().mean(),
             "RMSE_kg": np.sqrt(((p - y) ** 2).mean()),
             "skill_vs_persistence": 1 - (p - y).abs().mean() / mae0} for k, p in preds.items()]
    t = pd.DataFrame(rows)
    t.round(3).to_csv(RES / "08_milk_forecast_eval.csv", index=False)
    out = d[["cow", "date", "milk_kg", "next_milk_kg", "thi_mean", "next_thi_mean"]].copy()
    for k, p in preds.items():
        out[f"pred_{k.replace(' ', '_')}"] = p
    out.round(3).to_csv(RES / "08_milk_forecast_predictions.csv", index=False)
    print("B. Next-day milk forecast (forward-chaining by target day)\n", t.round(3).to_string(index=False),
          "\n   note: next_thi_mean = tomorrow's THI, standing in for a weather forecast\n")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].bar(t.model, t.MAE_kg, color=["grey", "grey", "steelblue", "firebrick"])
    ax[0].set_ylabel("MAE (kg/day)"); ax[0].set_title("Next-day milk error (lower = better)")
    ax[0].tick_params(axis="x", rotation=20)
    ax[1].scatter(y, preds["ridge +sensors"], s=12)
    lo, hi = y.min() - 1, y.max() + 1
    ax[1].plot([lo, hi], [lo, hi], c="grey"); ax[1].set_xlabel("actual next-day milk (kg)")
    ax[1].set_ylabel("predicted (ridge +sensors)")
    fig.tight_layout(); fig.savefig(RES / "08_fig_forecast.png", dpi=150)


def part_c():
    d = pd.read_csv(RES / "05_daily_cow.csv")
    d = d[d.full_day]
    rows = []
    for beh in ["feeding", "lying"]:
        full = d[f"pred_{beh}_min"] if f"pred_{beh}_min" in d else None
        for red, label in [("pred_imu_ankle", "collar + ankle (no UWB)"),
                           ("pred_imu", "collar only")]:
            c = f"{red}_{beh}_min"
            if full is None or c not in d:
                continue
            rows.append({"behavior": beh, "reduced_sensors": label,
                         "corr_with_full": d[[f"pred_{beh}_min", c]].corr().iloc[0, 1],
                         "mean_abs_diff_min_per_day": (d[c] - full).abs().mean(),
                         "mean_bias_min_per_day": (d[c] - full).mean()})
    t = pd.DataFrame(rows)
    t.round(3).to_csv(RES / "08_sensor_dropout.csv", index=False)
    print("C. Sensor dropout - daily time budgets vs full sensor set\n",
          t.round(2).to_string(index=False))


def main():
    fl = pd.read_csv(RES / "07_daily_flags.csv")
    part_a(fl)
    part_b(fl)
    part_c()


if __name__ == "__main__":
    main()
