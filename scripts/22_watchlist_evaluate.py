"""Step 22 - Test the morning watchlist (team code from scripts/lib/).

Build the morning watchlist and test it.

1. Watchlist for every morning (all sensors), plus the herd panel.
2. Test: add realistic problem patterns to single cow-days and check whether each sensor set
   catches them, with every sensor set held to the same false-alarm workload on untouched data.
   Baseline = milk meter only (what most farms already have).
3. Real milk drops: what did the other sensors show that day and the day before?

Needs results/21_daily_features.csv (step 21). Writes results/22_*.
Run: sbatch scripts/21_watchlist.sh (runs 21 then 22)
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))
import mmcows as mc  # noqa: E402
import watchlist as wl  # noqa: E402

OUT = mc.ROOT / "results"
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 9.5, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False,
})
lines = []


def log(*p):
    s = " ".join(str(x) for x in p)
    print(s)
    lines.append(s)


def section(t):
    log("\n" + "=" * 90 + "\n" + t + "\n" + "=" * 90)


daily = pd.read_csv(OUT / "21_daily_features.csv", parse_dates=["date"])
FULL = pd.date_range("2023-07-22", "2023-08-03")
daily = daily[daily["date"].isin(FULL)].reset_index(drop=True)  # partial first/last days dropped
ALL = [m for m in wl.METRICS if m in daily and daily[m].notna().any()]  # neck only if built

# ---- 1. the watchlist -----------------------------------------------------------------------
section("1. Morning watchlist, all sensors")
W = wl.build_watchlist(daily, ALL)
herd = wl.herd_panel(W, daily, ALL)
keep = ["date", "cow", "rank", "score", "n_signals", "confidence", "reasons", "check"]
# (the watchlist and herd panel themselves are written by step 21: results/21_watchlist.csv)
scored = W[W["score"].notna()]
log(f"Scored cow-days: {len(scored)} (first scorable morning needs {wl.MIN_BASELINE} previous days)")
log("Confidence mix: " + scored["confidence"].value_counts().to_dict().__str__())
tails = pd.DataFrame({wl.METRICS[m].label: scored[f"{m}__concern"].quantile([0.5, 0.9, 0.95, 0.99])
                      for m in ALL}).T
tails.columns = ["median", "90th", "95th", "99th"]
log("\nConcern on real (normal) cow-days, by measurement - similar tails mean no single noisy "
    "measurement dominates the watchlist:")
log(tails.round(2).to_string())
for day in ["2023-07-29", "2023-08-02"]:
    log(f"\nWatchlist for {day} (top 4):")
    t = W[W["date"] == day].sort_values("rank").head(4)
    for r in t.itertuples():
        log(f"  {int(r.rank)}. {r.cow}  score {r.score:.1f}  [{r.confidence}]  {r.reasons}")
        if r.check:
            log(f"     -> {r.check}")

# ---- 2. injection test ----------------------------------------------------------------------
section("2. Do the sensors catch realistic problem patterns? (same false-alarm workload)")
CONFIGS = {
    "Milk meter only": ["milk_kg"],
    "+ ankle sensor": ["milk_kg", "lying_min", "lying_bouts"],
    "+ location tag": ["milk_kg", "lying_min", "lying_bouts", "feed_min", "trough_visits", "move_m"],
    "+ body temperature": ["milk_kg", "lying_min", "lying_bouts", "feed_min", "trough_visits",
                           "move_m", "cbt_mean_c", "cbt_min_above_39_5"],
    "+ neck motion (all)": ALL,  # equals "+ body temperature" if neck activity was not built
}
# Assumed effect sizes for one day, in the direction reported in the literature. The domain lead
# should review the magnitudes; "mild" applies half of each change.
SCENARIOS = {
    "Lameness-like": {"lying_min": ("add", 90), "lying_bouts": ("add", -2), "move_m": ("mult", 0.80),
                      "feed_min": ("mult", 0.90), "milk_kg": ("mult", 0.97)},
    "Illness-like": {"feed_min": ("mult", 0.75), "cbt_mean_c": ("add", 0.4),
                     "cbt_min_above_39_5": ("add", 120), "milk_kg": ("mult", 0.90),
                     "lying_min": ("add", -30), "neck_activity": ("mult", 0.90)},
    "Oestrus-like": {"move_m": ("mult", 1.6), "lying_min": ("add", -90), "lying_bouts": ("add", 3),
                     "neck_activity": ("mult", 1.3), "feed_min": ("mult", 0.90),
                     "milk_kg": ("mult", 0.97)},
    "Milk drop only": {"milk_kg": ("mult", 0.88)},
}
# drop changes to metrics we have no data for (neck activity if lib/neck_activity.py was not run)
SCENARIOS = {s: {m: e for m, e in eff.items() if m in ALL} for s, eff in SCENARIOS.items()}
SEVERITY = {"mild": 0.5, "moderate": 1.0}
log("Assumed one-day changes (moderate; mild = half):")
for s, eff in SCENARIOS.items():
    log(f"  {s:15s} " + ", ".join(f"{wl.METRICS[m].label} {'+' if k == 'add' and v > 0 else ''}"
                                  f"{v if k == 'add' else f'x{v}'}" for m, (k, v) in eff.items()))

wear = mc.WEARABLE_COWS
TARGET_ALERT_RATE = 0.10  # ~0.7 alerts per cow per week
# every sensor set is tested on the same cow-days: wearable cows, days where all metrics score
rz_all = wl.raw_z(daily, ALL)
ok = rz_all["cow"].isin(wear) & rz_all[[f"{m}__z" for m in ALL]].notna().all(axis=1)
EVAL = rz_all.loc[ok, ["cow", "date"]]
RULE = "Simple rule (lying -20% or body temp +0.5 °C)"
LANES = "Milk lane + all sensors (recommended)"


def rule_alert(r) -> bool:
    """The plan's simple threshold baseline, against the cow's own normal."""
    lying = r["lying_min__value"] < 0.8 * r["lying_min__base"]
    temp = r["cbt_mean_c__value"] > r["cbt_mean_c__base"] + 0.5
    return bool(lying or temp)


# clean (untouched) scores on the test cow-days, and thresholds giving the same alert rate
clean = {c: wl.score(rz_all, m).loc[EVAL.index] for c, m in CONFIGS.items()}
thr = {c: float(np.quantile(clean[c]["score"], 1 - TARGET_ALERT_RATE)) for c in CONFIGS}
# milk lane: half the budget to milk drops alone, the rest to the all-sensor score
milk_c = clean["+ neck motion (all)"]["milk_kg__concern"]
all_s = clean["+ neck motion (all)"]["score"]
t_milk = float(np.quantile(milk_c, 1 - TARGET_ALERT_RATE / 2))
cands = np.sort(all_s.unique())
t_all = next(t for t in cands if ((milk_c >= t_milk) | (all_s >= t)).mean() <= TARGET_ALERT_RATE)
rule_rate = np.mean([rule_alert(rz_all.loc[i]) for i in EVAL.index])
for c in CONFIGS:
    log(f"{c}: alert threshold {thr[c]:.2f} (alerts on {(clean[c]['score'] >= thr[c]).mean():.0%} "
        f"of normal cow-days)")
log(f"{LANES}: milk lane >= {t_milk:.2f}, all-sensor score >= {t_all:.2f} "
    f"(alerts on {((milk_c >= t_milk) | (all_s >= t_all)).mean():.0%} of normal cow-days)")
log(f"{RULE}: fixed thresholds, alerts on {rule_rate:.0%} of normal cow-days")
log(f"Test cow-days: {len(EVAL)} (10 wearable cows x days with full history)")


def perturb(day_rows, j, eff, f):
    for m, (kind, v) in eff.items():
        old = day_rows.at[j, f"{m}__value"]
        new = old + f * v if kind == "add" else old * (1 - f * (1 - v))
        if m in ("cbt_min_above_39_5", "lying_bouts"):
            new = max(new, 0)
        day_rows.at[j, f"{m}__value"] = new
        day_rows.at[j, f"{m}__z"] = np.clip(
            (new - day_rows.at[j, f"{m}__base"]) / day_rows.at[j, f"{m}__spread"], -8, 8)


ORDER = [RULE] + list(CONFIGS) + [LANES]
counts = {(c, s, v): [0, 0] for c in ORDER for s in SCENARIOS for v in SEVERITY}
for i in EVAL.index:
    cow, day = rz_all.at[i, "cow"], rz_all.at[i, "date"]
    base_rows = rz_all[rz_all["date"] == day]
    for sname, eff in SCENARIOS.items():
        for sev, f in SEVERITY.items():
            day_rows = base_rows.copy()
            perturb(day_rows, i, eff, f)
            for c, metrics in CONFIGS.items():
                s = wl.score(day_rows, metrics)
                sw = s[s["cow"].isin(wear)]
                sc = s.at[i, "score"]
                counts[(c, sname, sev)][0] += sc >= thr[c]
                counts[(c, sname, sev)][1] += (sw["score"] > sc).sum() < 2
                if c == "+ neck motion (all)":
                    lane_hit = (s.at[i, "milk_kg__concern"] >= t_milk) or (sc >= t_all)
                    counts[(LANES, sname, sev)][0] += lane_hit
                    counts[(LANES, sname, sev)][1] += (sw["score"] > sc).sum() < 2
            counts[(RULE, sname, sev)][0] += rule_alert(day_rows.loc[i])
            counts[(RULE, sname, sev)][1] = np.nan  # a yes/no rule gives no ranking
n = len(EVAL)
results = []
for (c, sname, sev), (hits, top2) in counts.items():
    lo, hi = stats.binomtest(int(hits), n).proportion_ci(method="wilson")
    results.append(dict(config=c, scenario=sname, severity=sev, detected=hits / n, ci_low=lo,
                        ci_high=hi, in_top2=top2 / n if top2 == top2 else np.nan, n=n))
R = pd.DataFrame(results)
R.to_csv(OUT / "22_injection_test.csv", index=False)
log("\nShare of injected problem days caught (alert raised):")
log((R.pivot_table(index=["scenario", "severity"], columns="config", values="detected", sort=False)
     [ORDER] * 100).round(0).to_string())
log("\nShare where the cow is in the top 2 of the 10-cow watchlist that morning:")
log((R.pivot_table(index=["scenario", "severity"], columns="config", values="in_top2", sort=False)
     [list(CONFIGS)] * 100).round(0).to_string())

# ---- 3. real milk drops --------------------------------------------------------------------
section("3. Real milk drops during the study: what else changed?")
real = W[W["cow"].isin(wear)].copy()
drops = real[real["milk_kg__zi"] <= -2.0].sort_values("milk_kg__zi")
others = [m for m in ALL if m != "milk_kg"]
log(f"{len(drops)} cow-days with an individual milk drop (herd-adjusted z <= -2):")
for r in drops.itertuples():
    prev = real[(real["cow"] == r.cow) & (real["date"] == r.date - pd.Timedelta(days=1))]
    same = sorted(((getattr(r, f'{m}__concern'), m) for m in others
                   if not np.isnan(getattr(r, f'{m}__concern'))), reverse=True)[:2]
    pv = []
    if len(prev):
        p = prev.iloc[0]
        pv = sorted(((p[f"{m}__concern"], m) for m in others if not np.isnan(p[f"{m}__concern"])),
                    reverse=True)[:2]
    log(f"  {r.cow} {r.date.date()}: milk {r.milk_kg__value:.1f} kg vs usual {r.milk_kg__base:.1f}; "
        f"same day strongest other: " + ", ".join(f"{wl.METRICS[m].label} {c:.1f}" for c, m in same)
        + "; day before: " + (", ".join(f"{wl.METRICS[m].label} {c:.1f}" for c, m in pv) or "n/a"))

# ---- figure: detection by sensor set ---------------------------------------------------------
mod = R[R["severity"] == "moderate"]
scen = list(SCENARIOS)
fig, ax = plt.subplots(figsize=(11.6, 4.8))
w = 0.12
for k, (cname, col) in enumerate(zip(ORDER, CAT)):
    sub = mod[mod["config"] == cname].set_index("scenario").reindex(scen)
    x = np.arange(len(scen)) + (k - (len(ORDER) - 1) / 2) * w
    ax.bar(x, sub["detected"] * 100, width=w - 0.02, color=col, label=cname, zorder=3)
    ax.errorbar(x, sub["detected"] * 100,
                yerr=[(sub["detected"] - sub["ci_low"]) * 100, (sub["ci_high"] - sub["detected"]) * 100],
                fmt="none", ecolor=INK2, elinewidth=0.9, capsize=0, zorder=4)
ax.axhline(TARGET_ALERT_RATE * 100, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=2,
           label="Alert rate on normal days")
ax.set_xticks(range(len(scen)), scen)
ax.set_ylim(0, 105)
ax.set_ylabel("Problem days caught (%)")
ax.tick_params(length=0)
ax.set_title("Which sensors catch which problems, at the same false-alarm workload")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=8.5, labelcolor=INK2)
fig.text(0.01, 0.01, "Moderate one-day patterns added to 10 cows' real data; bars = 95% interval. "
         "Every option except the simple rule alerts on 10% of normal cow-days "
         f"(simple rule: {rule_rate:.0%}).", color=MUTED, fontsize=8)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(OUT / "22_fig_detection_by_sensor_set.png", dpi=200)
plt.close(fig)

(OUT / "22_watchlist_eval_report.txt").write_text("\n".join(lines) + "\n")
print(f"\nwrote {OUT}/22_*")
