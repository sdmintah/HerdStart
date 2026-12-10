#!/usr/bin/env python3
"""07 - Morning attention list: which cows changed, and is it the cow or the whole barn?

Deployable design - on date D we only use data from days BEFORE D:
  baseline  = each cow's previous up-to-7 full days (needs >= 3 days -> first flags ~07-25)
  raw z     = (today - her baseline mean) / her baseline SD (SD floored to avoid tiny-SD blowups)
  herd z    = median raw z across cows that day   -> "barn-level" change (heat, management)
  cow z     = raw z - herd z                       -> what is specific to this cow
Milk: expected = her milk ~ DIM line fitted on previous days only; deviation in %,
      herd-adjusted the same way. Milk covers all 16 cows (C11-C16 have milk only).

Flags
  Herd event (per day): herd cbt_z >= 1.5, or herd lying_z <= -1.5, or herd milk dev <= -5 %
  Cow flags (herd-adjusted): milk_drop <= -10 %; cbt_high z >= 2; cbt_hot_time z >= 2;
                             night_cbt_high z >= 2 (not cooling off overnight);
                             lying_low z <= -2; feeding_low z <= -2
Confidence: high (>= 6 baseline days, >= 80 % of minutes with all sensors), medium,
  "medium (reduced sensors)" when a sensor dropped out (fallback classifier used),
  "milk only" (C11-C16), "no baseline yet".
THI out of range: day's max THI above anything seen on earlier days -> warn that the
  baselines/rankings are extrapolating.
Priority within a day = number of cow flags, ties broken by heat-sensitivity rank (step 06).
This is a "go look at this cow" list, not a diagnosis.

Inputs : results/05_daily_cow.csv, 05_milk_all16.csv, 06_hsi_ranking.csv
Outputs: results/07_daily_flags.csv   one row per cow x date (16 cows; 11-16 milk only)
         results/07_herd_days.csv     one row per date: herd z's, herd event yes/no
         results/07_fig_priority_heatmap.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"
WINDOW, MIN_HIST = 7, 3
# indicator: (column in 05_daily_cow, SD floor in column units)
IND = {"cbt": ("cbt_mean", 0.05), "cbt_hot": ("cbt_hot_min", 10.0),
       "night_cbt": ("cbt_night", 0.05),
       "lying": ("lying_min", 30.0), "feeding": ("pred_feeding_min", 15.0)}
COW_RULES = {  # flag: (column, test)
    "milk_drop": ("milk_dev_cow", lambda x: x <= -10),
    "cbt_high": ("cbt_z_cow", lambda x: x >= 2),
    "cbt_hot_time": ("cbt_hot_z_cow", lambda x: x >= 2),
    "night_cbt_high": ("night_cbt_z_cow", lambda x: x >= 2),
    "lying_low": ("lying_z_cow", lambda x: x <= -2),
    "feeding_low": ("feeding_z_cow", lambda x: x <= -2),
}


def past_z(s, floor):
    """z of each day vs. the previous WINDOW days (needs MIN_HIST)."""
    out, nh = [], []
    for i in range(len(s)):
        hist = s.iloc[max(0, i - WINDOW):i].dropna()
        nh.append(len(hist))
        if len(hist) < MIN_HIST or pd.isna(s.iloc[i]):
            out.append(np.nan); continue
        out.append((s.iloc[i] - hist.mean()) / max(hist.std(), floor))
    return pd.Series(out, index=s.index), pd.Series(nh, index=s.index)


def past_milk_dev(g):
    out = []
    for i in range(len(g)):
        hist = g.iloc[max(0, i - WINDOW):i].dropna(subset=["milk_kg", "DIM"])
        if len(hist) < MIN_HIST + 1 or pd.isna(g.milk_kg.iloc[i]):
            out.append(np.nan); continue
        b, a = np.polyfit(hist.DIM, hist.milk_kg, 1)
        exp = a + b * g.DIM.iloc[i]
        out.append(100 * (g.milk_kg.iloc[i] - exp) / exp)
    return pd.Series(out, index=g.index)


def main():
    d = pd.read_csv(RES / "05_daily_cow.csv")
    full_dates = sorted(d.loc[d.full_day, "date"].unique())
    d = d[d.date.isin(full_dates)].sort_values(["cow", "date"])

    # sensor indicators (C01-C10)
    parts = []
    for cow, g in d.groupby("cow"):
        g = g.copy()
        nh = []
        for k, (col, floor) in IND.items():
            g[f"{k}_z"], n = past_z(g[col], floor)
            nh.append(n)
        g["n_hist"] = pd.concat(nh, axis=1).min(axis=1)  # weakest indicator's history
        parts.append(g)
    sens = pd.concat(parts)

    # milk for all 16 cows, same full dates
    milk = pd.read_csv(RES / "05_milk_all16.csv")
    milk = milk[milk.date.isin(full_dates)].sort_values(["cow", "date"])
    milk["milk_dev"] = milk.groupby("cow", group_keys=False).apply(past_milk_dev)

    df = milk[["cow", "date", "milk_kg", "DIM", "milk_dev"]].merge(
        sens.drop(columns=["milk_kg", "DIM"]), on=["cow", "date"], how="left")
    df["has_sensors"] = df.cbt_mean.notna()
    thi = pd.read_csv(RES / "05_daily_thi.csv")[["date", "thi_mean", "thi_max", "thi_hours_ge72"]]
    df = df.drop(columns=[c for c in thi.columns if c != "date" and c in df]).merge(
        thi, on="date", how="left")

    # herd component = median across cows that day; cow component = raw - herd
    zcols = [f"{k}_z" for k in IND]
    herd = df.groupby("date").agg(**{f"herd_{c}": (c, "median") for c in zcols},
                                  herd_milk_dev=("milk_dev", "median"),
                                  n_cows_scored=("cbt_z", "count")).reset_index()
    herd = herd.merge(thi, on="date", how="left")
    reasons = []
    for _, r in herd.iterrows():
        why = []
        if r.herd_cbt_z >= 1.5: why.append(f"herd CBT up (median z={r.herd_cbt_z:.1f})")
        if r.herd_lying_z <= -1.5: why.append(f"herd lying down (median z={r.herd_lying_z:.1f})")
        if r.herd_milk_dev <= -5: why.append(f"herd milk down ({r.herd_milk_dev:.1f}%)")
        reasons.append("; ".join(why))
    herd["herd_event"] = [bool(x) for x in reasons]
    # outside the range seen so far -> thresholds/rankings are extrapolating
    herd = herd.sort_values("date")
    herd["thi_max_seen_before"] = herd.thi_max.cummax().shift(1)
    herd["thi_out_of_range"] = herd.thi_max > herd.thi_max_seen_before
    herd["herd_evidence"] = reasons
    herd.round(3).to_csv(RES / "07_herd_days.csv", index=False)

    df = df.merge(herd[["date"] + [f"herd_{c}" for c in zcols] + ["herd_milk_dev", "herd_event",
                                                                  "herd_evidence",
                                                                  "thi_out_of_range"]],
                  on="date", how="left")
    for k in IND:
        df[f"{k}_z_cow"] = df[f"{k}_z"] - df[f"herd_{k}_z"]
    df["milk_dev_cow"] = df.milk_dev - df.herd_milk_dev

    for name, (col, test) in COW_RULES.items():
        df[name] = test(df[col]).fillna(False)
    df["n_flags"] = df[list(COW_RULES)].sum(axis=1)
    df["evidence"] = df.apply(lambda r: "; ".join(
        f"{n} ({COW_RULES[n][0]}={r[COW_RULES[n][0]]:.1f})" for n in COW_RULES if r[n]), axis=1)
    df["baseline_days"] = df.n_hist
    df["confidence"] = np.select(
        [~df.has_sensors, df.n_hist < MIN_HIST, df.frac_full_sensors < 0.8, df.n_hist >= 6],
        ["milk only", "no baseline yet", "medium (reduced sensors)", "high"], "medium")

    try:
        hsi = pd.read_csv(RES / "06_hsi_ranking.csv")[["cow", "rank"]]
        df = df.merge(hsi.rename(columns={"rank": "hsi_rank"}), on="cow", how="left")
    except FileNotFoundError:
        df["hsi_rank"] = np.nan

    keep = ["date", "cow", "n_flags", "evidence", "confidence", "baseline_days", "hsi_rank",
            "herd_event", "herd_evidence", "thi_out_of_range", "thi_mean", "thi_hours_ge72",
            "frac_full_sensors", "cbt_night", "night_cbt_z_cow", "pm_standing_min",
            "pred_drinking_min",
            "milk_kg", "DIM", "milk_dev", "milk_dev_cow", "cbt_mean", "cbt_z", "cbt_z_cow",
            "cbt_hot_min", "cbt_hot_z_cow", "lying_min", "lying_z", "lying_z_cow",
            "pred_feeding_min", "feeding_z_cow", "pred_conf_mean"] + list(COW_RULES)
    out = df[keep].sort_values(["date", "n_flags", "hsi_rank"], ascending=[True, False, True])
    out.round(3).to_csv(RES / "07_daily_flags.csv", index=False)

    print("Herd days:\n", herd[["date", "thi_mean", "herd_cbt_z", "herd_lying_z",
                                "herd_milk_dev", "n_cows_scored", "herd_event",
                                "herd_evidence"]].round(2).to_string(index=False))
    fl = out[out.n_flags > 0]
    scored = out[out.confidence != "no baseline yet"]
    ms = scored.confidence == "milk only"
    print(f"\n{len(fl)} of {len(scored)} scored cow-days flagged (herd-adjusted): "
          f"{(fl.confidence != 'milk only').sum()} of {(~ms).sum()} sensor cow-days, "
          f"{(fl.confidence == 'milk only').sum()} of {ms.sum()} milk-only cow-days\n")
    print(fl[["date", "cow", "n_flags", "evidence", "confidence"]].to_string(index=False))

    piv = out.pivot(index="cow", columns="date", values="n_flags")
    fig, a = plt.subplots(figsize=(12, 5.5))
    im = a.imshow(piv, cmap="Reds", vmin=0, vmax=max(2, piv.max().max()), aspect="auto")
    a.set_yticks(range(len(piv)), piv.index)
    a.set_xticks(range(piv.shape[1]), [c[5:] for c in piv.columns], rotation=45)
    hd = herd.set_index("date").reindex(piv.columns)
    for j, ev in enumerate(hd.herd_event):
        if ev:
            a.axvspan(j - 0.5, j + 0.5, color="orange", alpha=0.25, lw=0)
    a2 = a.twiny(); a2.set_xlim(a.get_xlim())
    a2.set_xticks(range(len(hd)), [f"{v:.0f}" for v in hd.thi_mean], fontsize=7)
    a2.set_xlabel("daily mean THI   (orange = herd-wide event)")
    fig.colorbar(im, ax=a, label="# cow-specific flags")
    a.set_title("Cow-specific flags after removing the herd-wide change "
                "(baseline = her previous days only)", pad=30)
    fig.tight_layout(); fig.savefig(RES / "07_fig_priority_heatmap.png", dpi=150)
    print("\nWrote 07_daily_flags.csv, 07_herd_days.csv, 07_fig_priority_heatmap.png")


if __name__ == "__main__":
    main()
