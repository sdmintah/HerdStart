"""Step 21 - Morning cow watchlist (team model, wired into the pipeline).

Ranks the 10 wearable cows each morning by how unusual yesterday was compared with each cow's
own previous 7 days, after removing what the whole herd did that day (e.g. a hot day). Model and
daily features are in scripts/lib/ (watchlist.py, mmcows.py). See scripts/lib/watchlist.py for the scoring.

Inputs : mmcows/sensor_data (milk, cbt, ankle, uwb, thi) and, if present,
         results/21_neck_activity/C*.csv.gz from lib/neck_activity.py (run by 21_watchlist.sh).
         Without neck activity the neck metric is simply left out.
Outputs: results/21_daily_features.csv   per cow-day features (her mmcows_daily.csv)
         results/21_hourly_features.parquet
         results/21_watchlist.csv         date, cow, rank, score, confidence, reasons, check
         results/21_watchlist_full.parquet every z / baseline / concern column
         results/21_herd_panel.csv        herd-wide shift per metric per day + barn THI
         results/21_watchlist_report.txt
Run    : sbatch scripts/21_watchlist.sh   (does neck activity -> 21 -> 22)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))
import mmcows as mc  # noqa: E402
import watchlist as wl  # noqa: E402

RES = mc.ROOT / "results"
FIRST, LAST = "2023-07-22", "2023-08-03"   # full days only (study starts 07-21 12:30, ends 08-04 07:00)
lines = []


def log(*p):
    s = " ".join(str(x) for x in p)
    print(s, flush=True)
    lines.append(s)


# ---- 1. daily features (her build_tables) ---------------------------------------------------
hourly, daily, thr = mc.build_tables()
log(f"movement noise threshold from stationary tags: {thr:.2f} m per minute")
hourly.to_parquet(RES / "21_hourly_features.parquet", index=False)
daily["date"] = pd.to_datetime(daily["date"])
daily.to_csv(RES / "21_daily_features.csv", index=False)
log(f"daily features: {len(daily)} cow-days, hourly: {len(hourly)} rows")

daily = daily[daily["date"].between(FIRST, LAST)].reset_index(drop=True)
metrics = [m for m in wl.METRICS if m in daily and daily[m].notna().any()]
missing = [m for m in wl.METRICS if m not in metrics]
log(f"metrics used: {', '.join(metrics)}")
if missing:
    log(f"NOT used (no data - run lib/neck_activity.py first for neck_activity): {', '.join(missing)}")

# ---- 2. watchlist + herd panel ------------------------------------------------------------------
W = wl.build_watchlist(daily, metrics)
herd = wl.herd_panel(W, daily, metrics)
keep = ["date", "cow", "rank", "score", "n_signals", "confidence", "reasons", "check"]
W.to_parquet(RES / "21_watchlist_full.parquet", index=False)
W[keep].sort_values(["date", "rank"]).to_csv(RES / "21_watchlist.csv", index=False)
herd.to_csv(RES / "21_herd_panel.csv")

scored = W[W["score"].notna()]
log(f"\nscored cow-days: {len(scored)} (a cow needs {wl.MIN_BASELINE} previous days before she is scored)")
log(f"confidence mix: {scored['confidence'].value_counts().to_dict()}")
log(f"cow-days with score >= 2 (a suggested check is given): {(scored['score'] >= 2).sum()}")
for day in sorted(scored["date"].unique())[-3:]:
    log(f"\nWatchlist for {pd.Timestamp(day).date()} (top 3):")
    for r in W[W["date"] == day].sort_values("rank").head(3).itertuples():
        log(f"  {int(r.rank)}. {r.cow}  score {r.score:.1f}  [{r.confidence}]  {r.reasons}")
        if r.check:
            log(f"     -> {r.check}")

(RES / "21_watchlist_report.txt").write_text("\n".join(lines) + "\n")
print(f"\nwrote results/21_*")
