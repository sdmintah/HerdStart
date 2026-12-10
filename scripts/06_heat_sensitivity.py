#!/usr/bin/env python3
"""06 - Per-cow heat sensitivity: how strongly does each cow respond to THI?

Responses per cow (C01-C10), each a slope vs THI:
  night_cbt mean CBT 00:00-05:59 ~ previous-day mean THI  (failure to cool off overnight)
  drinking / pm_standing: predicted drinking min/day and afternoon standing min ~ THI
           (reported but NOT in the index: more drinking/standing can mean coping)
  cbt      hourly CBT  ~ THI(lagged L h) + hour-of-day fixed effects
           (hour FE removes the normal circadian CBT rhythm, so the slope is driven
            by hot vs cool days at the same clock hour; L chosen once, pooled over cows)
  lying    daily lying min (ankle)      ~ daily mean THI
  feeding  daily predicted feeding min  ~ daily mean THI
  milk     daily milk kg ~ previous-day mean THI + DIM (DIM absorbs the lactation trend)
Uncertainty: day-block bootstrap (resample whole days, same days for every cow in a
replicate) -> 90% CI per slope, and a 90% interval on each cow's rank.

Heat Sensitivity Index (HSI): mean of z-scored slopes across cows, signed so that
higher = more heat-sensitive (CBT up, night CBT up, lying down, feeding down, milk down).
With 10 cows x ~13 days this is a screening ranking, not a genetic/clinical evaluation.

Outputs: results/06_lag_selection.csv, 06_cow_slopes.csv, 06_hsi_ranking.csv,
         06_mixedlm_cbt.txt, 06_fig_thi_cbt.png, 06_fig_slopes.png, 06_fig_hsi.png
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
TZ = "America/Chicago"
B = 1000
SEED = 1
LAGS = range(0, 7)
SIGN = {"cbt": 1, "night_cbt": 1, "lying": -1, "feeding": -1, "milk": -1}  # + = more sensitive
DESC = ["drinking", "pm_standing"]  # reported, not in the index (direction is ambiguous)
rng = np.random.default_rng(SEED)


def slope(y, X):
    """OLS coefficient of column 0 of X (X must include intercept/FE columns)."""
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    if ok.sum() < X.shape[1] + 3:
        return np.nan
    return np.linalg.lstsq(X[ok], y[ok], rcond=None)[0][0]


def hourly_table():
    mf = pd.read_parquet(RES / "03_minute_features.parquet",
                         columns=["cow", "minute", "date", "hour", "cbt_C", "THI"])
    mf["cbt"] = mf.cbt_C.where(mf.cbt_C.between(37.5, 42.0))
    mf["hr"] = mf.minute // 3600
    h = mf.groupby(["cow", "hr"]).agg(cbt=("cbt", "mean"), thi=("THI", "mean"),
                                      date=("date", "first"), hour=("hour", "first"),
                                      n=("cbt", "count")).reset_index()
    h = h[h.n >= 30]
    # lagged THI from the pen series (same for all cows)
    thi = mf.drop_duplicates("minute").groupby("hr").THI.mean()
    for L in LAGS:
        h[f"thi_l{L}"] = h.hr.map(lambda x, L=L: thi.get(x - L, np.nan))
    return h


def pick_lag(h):
    rows = []
    for L in LAGS:
        m = smf.ols(f"cbt ~ thi_l{L} + C(hour) + C(cow)", data=h).fit()
        rows.append({"lag_h": L, "slope": m.params[f"thi_l{L}"], "r2": m.rsquared})
    t = pd.DataFrame(rows)
    t.to_csv(RES / "06_lag_selection.csv", index=False)
    return int(t.loc[t.r2.idxmax(), "lag_h"]), t


def cow_slopes(h, d, lag, dates):
    """All four slopes for every cow using only `dates` (may contain repeats)."""
    hd = pd.concat([h[h.date == x] for x in dates])
    dd = pd.concat([d[d.date == x] for x in dates])
    out = {}
    for cow in sorted(h.cow.unique()):
        hc, dc = hd[hd.cow == cow], dd[dd.cow == cow]
        hourFE = pd.get_dummies(hc.hour.astype(int)).to_numpy(float)
        r = {"cbt": slope(hc.cbt.to_numpy(), np.column_stack([hc[f"thi_l{lag}"], hourFE]))}
        one = np.ones(len(dc))
        r["lying"] = slope(dc.lying_min.to_numpy(), np.column_stack([dc.thi_mean, one]))
        r["feeding"] = (slope(dc.pred_feeding_min.to_numpy(),
                              np.column_stack([dc.thi_mean, one]))
                        if "pred_feeding_min" in dc else np.nan)
        r["night_cbt"] = slope(dc.cbt_night.to_numpy(), np.column_stack([dc.thi_prev, one]))
        r["drinking"] = (slope(dc.pred_drinking_min.to_numpy(), np.column_stack([dc.thi_mean, one]))
                         if "pred_drinking_min" in dc else np.nan)
        r["pm_standing"] = slope(dc.pm_standing_min.to_numpy(), np.column_stack([dc.thi_mean, one]))
        r["milk"] = slope(dc.milk_kg.to_numpy(),
                          np.column_stack([dc.thi_prev, dc.DIM, one]))
        out[cow] = r
    return pd.DataFrame(out).T


def hsi(s):
    z = pd.DataFrame({k: SIGN[k] * (s[k] - s[k].mean()) / s[k].std() for k in SIGN})
    return z.mean(axis=1, skipna=True)


def main():
    h = hourly_table()
    lag, lagtab = pick_lag(h)
    print("Lag selection (pooled):\n", lagtab.round(4).to_string(index=False))
    print(f"-> using THI lag = {lag} h for CBT\n")

    d = pd.read_csv(RES / "05_daily_cow.csv")
    thi = pd.read_csv(RES / "05_daily_thi.csv").sort_values("date")
    prev_ok = (thi.n_min_thi.shift(1) >= 0.9 * 1440) & (
        pd.to_datetime(thi.date) - pd.to_datetime(thi.date.shift(1)) == pd.Timedelta(days=1))
    thi["thi_prev"] = thi.thi_mean.shift(1).where(prev_ok)  # partial 07-21 -> NaN
    d = d.merge(thi[["date", "thi_prev"]], on="date", how="left")
    d = d[d.full_day]
    dates = sorted(d.date.unique())
    h = h[h.date.isin(dates)]
    print(f"Using {len(dates)} full days: {dates[0]} .. {dates[-1]}")

    est = cow_slopes(h, d, lag, dates)
    est["HSI"] = hsi(est)
    boots, ranks = [], []
    for b in range(B):
        sb = cow_slopes(h, d, lag, list(rng.choice(dates, len(dates), replace=True)))
        sb["HSI"] = hsi(sb)
        boots.append(sb.assign(rep=b))
        ranks.append(sb.HSI.rank(ascending=False))
        if (b + 1) % 200 == 0:
            print(f"  bootstrap {b+1}/{B}", flush=True)
    bt = pd.concat(boots)
    rk = pd.concat(ranks, axis=1)

    rows = []
    for cow in est.index:
        for k in list(SIGN) + DESC + ["HSI"]:
            v = bt.loc[cow, k].dropna()
            lo, hi = (v.quantile(0.05), v.quantile(0.95)) if len(v) else (np.nan, np.nan)
            rows.append({"cow": cow, "response": k, "slope": est.loc[cow, k],
                         "ci90_lo": lo, "ci90_hi": hi,
                         "ci_excludes_0": bool(lo > 0 or hi < 0) if k != "HSI" else None})
    sl = pd.DataFrame(rows)
    sl.to_csv(RES / "06_cow_slopes.csv", index=False)

    rank = pd.DataFrame({"HSI": est.HSI, "rank": est.HSI.rank(ascending=False).astype(int),
                         "rank_ci90_lo": rk.quantile(0.05, axis=1),
                         "rank_ci90_hi": rk.quantile(0.95, axis=1)})
    rank = rank.join(est[list(SIGN)].add_prefix("slope_")).sort_values("rank")
    rank.round(4).to_csv(RES / "06_hsi_ranking.csv", index_label="cow")
    print("\nHeat Sensitivity ranking (1 = most sensitive):\n", rank.round(3).to_string())
    print("\nUnits: cbt = degC per THI unit; lying/feeding = min/day per THI unit; "
          "milk = kg/day per THI unit (previous day); night_cbt = degC per THI unit (previous day)")

    # population CBT model with random cow slopes (shrinks noisy per-cow slopes)
    try:
        m = smf.mixedlm(f"cbt ~ thi_l{lag} + C(hour)", h.dropna(subset=["cbt", f"thi_l{lag}"]),
                        groups="cow", re_formula=f"~thi_l{lag}").fit(reml=True)
        re = pd.DataFrame(m.random_effects).T
        txt = (m.summary().as_text() + "\n\nPer-cow CBT slope (fixed + random):\n"
               + (m.fe_params[f"thi_l{lag}"] + re[f"thi_l{lag}"]).round(4).to_string())
    except Exception as e:
        txt = f"mixedlm failed: {e}"
    (RES / "06_mixedlm_cbt.txt").write_text(txt)

    # ---- figures
    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    tt = h.drop_duplicates("hr").sort_values("hr")
    ax[0].plot(pd.to_datetime(tt.hr * 3600, unit="s", utc=True).dt.tz_convert(TZ), tt.thi_l0, color="tab:red")
    ax[0].axhline(68, ls="--", c="grey"); ax[0].axhline(72, ls=":", c="grey")
    ax[0].set_ylabel("Pen THI")
    for cow, hc in h.groupby("cow"):
        ax[1].plot(pd.to_datetime(hc.hr * 3600, unit="s", utc=True).dt.tz_convert(TZ), hc.cbt, lw=0.7, label=cow)
    ax[1].set_ylabel("CBT (°C)"); ax[1].legend(ncol=5, fontsize=7)
    ax[1].set_xlabel("local time (CDT)")
    fig.tight_layout(); fig.savefig(RES / "06_fig_thi_cbt.png", dpi=150); plt.close(fig)

    fig, axs = plt.subplots(1, len(SIGN), figsize=(17, 4), sharey=True)
    order = rank.index.tolist()
    for a, k in zip(axs, SIGN):
        s = sl[sl.response == k].set_index("cow").loc[order]
        y = np.arange(len(order))
        a.errorbar(s.slope, y, xerr=[np.clip(s.slope - s.ci90_lo, 0, None), np.clip(s.ci90_hi - s.slope, 0, None)], fmt="o")
        a.axvline(0, c="grey"); a.set_title(k); a.set_yticks(y, order)
    axs[0].invert_yaxis()
    fig.suptitle("Per-cow response to THI (slope, 90% day-bootstrap CI); cows ordered by HSI")
    fig.tight_layout(); fig.savefig(RES / "06_fig_slopes.png", dpi=150); plt.close(fig)

    fig, a = plt.subplots(figsize=(6, 4))
    y = np.arange(len(rank))
    a.barh(y, rank.HSI); a.set_yticks(y, rank.index); a.invert_yaxis()
    for i, (lo, hi) in enumerate(zip(rank.rank_ci90_lo, rank.rank_ci90_hi)):
        a.text(rank.HSI.max() * 1.05, i, f"rank {lo:.0f}-{hi:.0f}", va="center", fontsize=8)
    a.set_xlabel("Heat Sensitivity Index (higher = more sensitive)")
    fig.tight_layout(); fig.savefig(RES / "06_fig_hsi.png", dpi=150); plt.close(fig)
    print("\nFigures written to results/06_fig_*.png")


if __name__ == "__main__":
    main()
