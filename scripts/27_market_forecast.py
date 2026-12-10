#!/usr/bin/env python3
"""27b - Next week's milk price, and the month's likely milk check, from weekly USDA prices.

Input results/27_ndpsr_weekly.csv (27a).
1. Weekly Class III / IV EQUIVALENT = the federal order formulas applied to each week's NDPSR
   prices (pre-June-2025 formulas and make allowances, valid for 2019-2023):
     butterfat  = (butter - 0.1715) x 1.211
     protein    = (cheese - 0.2003) x 1.383 + ((cheese - 0.2003) x 1.572 - butterfat x 0.9) x 1.17
     other sol. = (dry whey - 0.1991) x 1.03          nonfat sol. = (NFDM - 0.1678) x 0.99
     Class III  = 0.965 x (3.1 x protein + 5.9 x other solids) + 3.5 x butterfat
     Class IV   = 0.965 x (9 x nonfat solids) + 3.5 x butterfat
   cheese = volume-weighted 40-lb blocks and 500-lb barrels (+0.03). CHECK: monthly averages
   of these vs the announced Jun-Aug 2023 Class III / IV (in the app's MARKET table).
2. Forecast next week's Class III / IV (and each product), trained on 2012-2022, tested on 2023 - May 2025:
     a) "same as this week" (persistence - the honest baseline)
     b) momentum: this week + k x last week's change (k fitted on 2019-22, usually small)
   80% range = 10th-90th percentile of 2019-22 one-week errors. Reported: test-set error of
   each, and how often the direction (up / down) was called right.
3. Month estimate ("milk check outlook"): weeks so far this month + forecast for the rest,
   vs the announced price - what a farmer would have known mid-month.

Writes results/27_market_weekly.csv (week, Class III/IV equivalent, products),
       results/27_market_forecast.csv (week, target, forecast, low, high, actual, model),
       results/27_market_report.txt, results/27_fig_market.png
Run: sbatch scripts/27_market_forecast.sh
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES = (Path(__file__).resolve().parents[1] / "results")
ANNOUNCED = {"2023-06": (14.91, 18.26), "2023-07": (13.77, 18.26), "2023-08": (17.19, 18.91)}
TRAIN_END, TEST_START = "2022-12-31", "2023-01-01"
LAST_WEEK = "2025-05-31"   # federal formulas / make allowances changed in June 2025
REPORT = []


def log(*p):
    s = " ".join(str(x) for x in p)
    print(s, flush=True)
    REPORT.append(s)


def classes(w):
    bf = (w.butter - 0.1715) * 1.211
    prot = (w.cheese - 0.2003) * 1.383 + ((w.cheese - 0.2003) * 1.572 - bf * 0.9) * 1.17
    other = (w.whey - 0.1991) * 1.03
    nfs = (w.nfdm - 0.1678) * 0.99
    return (0.965 * (3.1 * prot + 5.9 * other) + 3.5 * bf,
            0.965 * (9 * nfs) + 3.5 * bf)


def main():
    raw = pd.read_csv(RES / "27_ndpsr_weekly.csv", parse_dates=["week"])
    p = raw.pivot_table(index="week", columns="product", values="price_usd_lb")
    v = raw.pivot_table(index="week", columns="product", values="volume_lb")
    if {"cheese_block", "cheese_barrel"} <= set(p):
        wb = v.get("cheese_block").fillna(1)
        wr = v.get("cheese_barrel").fillna(1)
        p["cheese"] = (p.cheese_block * wb + (p.cheese_barrel + 0.03) * wr) / (wb + wr)
    else:
        p["cheese"] = p.get("cheese_block", p.get("cheese_barrel"))
    need = ["cheese", "butter", "whey", "nfdm"]
    miss = [c for c in need if c not in p]
    if miss:
        raise SystemExit(f"missing products {miss} - check 27_ndpsr_weekly.csv")
    w = p[need].dropna().sort_index().loc[:LAST_WEEK]
    w["class3"], w["class4"] = classes(w)
    w.round(4).to_csv(RES / "27_market_weekly.csv")
    log(f"{len(w)} weeks · {w.index.min():%d %b %Y} -> {w.index.max():%d %b %Y}")

    # ---- 1. formula check against announced prices
    log("\n1. Formula check: monthly average of weekly equivalents vs announced price ($/cwt)")
    mon = w.groupby(w.index.to_period("M"))[["class3", "class4"]].mean()
    for m, (c3, c4) in ANNOUNCED.items():
        if pd.Period(m) in mon.index:
            r = mon.loc[pd.Period(m)]
            log(f"  {m}: Class III {r.class3:.2f} vs announced {c3:.2f} ({r.class3 - c3:+.2f}) · "
                f"Class IV {r.class4:.2f} vs {c4:.2f} ({r.class4 - c4:+.2f})")
    log("  (small gaps are expected: USDA uses the weeks reported in the month, and revisions)")

    # ---- 2. one-week-ahead forecasts
    log("\n2. Next week's price: trained 2012-2022, tested 2023 - May 2025")
    out = []
    for tgt in ["class3", "class4", "cheese", "butter", "whey", "nfdm"]:
        y = w[tgt]
        d1 = y.diff()
        tr = (y.index <= TRAIN_END)
        x, z = d1.shift(1)[tr].dropna(), d1[tr].reindex(d1.shift(1)[tr].dropna().index)
        k = float(np.dot(x, z) / np.dot(x, x)) if (x ** 2).sum() > 0 else 0.0
        k = float(np.clip(k, -0.5, 0.8))
        f_pers = y.shift(1)
        f_mom = y.shift(1) + k * d1.shift(1)
        res = {}
        for name, f in [("same as this week", f_pers), ("momentum", f_mom)]:
            e = (y - f)
            q10, q90 = np.nanquantile(e[tr], [0.10, 0.90])
            te = ~tr & f.notna() & y.notna()
            mae = float(np.abs(e[te]).mean())
            dir_ok = float((np.sign(f[te] - y.shift(1)[te]) == np.sign(d1[te]))[d1[te] != 0].mean()) \
                if name == "momentum" else np.nan
            res[name] = mae
            out.append(pd.DataFrame({"week": y.index, "target": tgt, "model": name,
                                     "forecast": f.values, "low": (f + q10).values,
                                     "high": (f + q90).values, "actual": y.values}))
            log(f"  {tgt:7s} {name:18s} test error {mae:.3f}"
                + ("" if np.isnan(dir_ok) else f" · direction right {dir_ok:.0%} · k={k:+.2f}"))
        best = min(res, key=res.get)
        log(f"  {tgt:7s} -> use '{best}'")
    F = pd.concat(out, ignore_index=True)
    F.round(4).to_csv(RES / "27_market_forecast.csv", index=False)
    log("units: Class III / IV in $/cwt; products in $/lb. 'same as this week' is the honest "
        "baseline - weekly dairy prices are close to a random walk, so beating it is hard.")

    # ---- 3. month outlook (milk check), mid-month
    log("\n3. Milk check outlook, made mid-month (weeks so far + forecast for the rest)")
    for m, (c3, c4) in ANNOUNCED.items():
        mm = w[w.index.to_period("M") == pd.Period(m)]
        if len(mm) < 2:
            continue
        half = mm.iloc[: len(mm) // 2]
        est3 = (half.class3.sum() + half.class3.iloc[-1] * (len(mm) - len(half))) / len(mm)
        log(f"  {m}: after {len(half)} of {len(mm)} weeks -> Class III ≈ {est3:.2f} "
            f"(announced {c3:.2f}, off by {est3 - c3:+.2f})")

    # ---- figure
    fig, ax = plt.subplots(figsize=(10, 3.4))
    s = w.loc["2022-07-01":, "class3"]
    ax.plot(s.index, s, color="#0b0b0b", lw=1.6, label="Class III equivalent (weekly)")
    g = F[(F.target == "class3") & (F.model == "same as this week")].set_index("week").loc["2023-01-01":]
    ax.fill_between(g.index, g.low, g.high, color="#eb6834", alpha=0.2, label="next-week 80% range")
    for m, (c3, _) in ANNOUNCED.items():
        ax.scatter(pd.Timestamp(m + "-15"), c3, color="#2a78d6", zorder=3)
    ax.scatter([], [], color="#2a78d6", label="announced monthly Class III")
    ax.set_ylabel("$/cwt")
    ax.set_title("Milk price: weekly equivalent, next-week range, announced price", loc="left",
                 fontsize=10.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RES / "27_fig_market.png", dpi=160)
    (RES / "27_market_report.txt").write_text("\n".join(REPORT) + "\n")
    print(f"\nreport: {RES / '27_market_report.txt'}")


if __name__ == "__main__":
    main()
