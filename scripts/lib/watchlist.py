"""Morning cow watchlist: rank cows by how unusual yesterday was compared with their own recent
normal, after removing what the whole herd did that day (for example a hot day).

Only past days are used for each cow's normal (no peeking at the future), so the same code can
run each morning on a real farm.

Score for one cow-day
1. For each measurement: robust z = (value - median of her previous days) / spread, where spread
   = max(1.4826 x MAD of her previous days, floor). The floor is the smallest change we treat as
   meaningful, so a very steady cow does not raise alarms over tiny wobbles.
2. Subtract the herd's median z for that day, so herd-wide shifts (heat, management) do not flag
   everyone. The herd-wide shift is reported separately on the herd panel.
3. Turn z into "concern": milk and time at the feed bunk only count when they drop, body
   temperature only when it rises, the rest count in either direction.
4. Score = strongest concern + half of the second strongest (two signals agreeing rank higher).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Metric:
    label: str
    unit: str
    sensor: str
    floor: float           # smallest meaningful change, in the metric's unit
    concern: int           # -1: drop is concerning, +1: rise is concerning, 0: both
    rel_floor: float = 0.0  # floor as a fraction of the cow's median (used if larger)
    fmt: str = "{:.0f}"


METRICS = {
    "milk_kg": Metric("milk yield", "kg", "milk meter", 1.0, -1, rel_floor=0.03, fmt="{:.1f}"),
    "lying_min": Metric("lying time", "min", "ankle sensor", 30, 0, rel_floor=0.05),
    "lying_bouts": Metric("lying bouts", "", "ankle sensor", 2, 0, rel_floor=0.15),
    "feed_min": Metric("time at feed bunk", "min", "location tag", 15, -1, rel_floor=0.05),
    "trough_visits": Metric("water-trough visits", "", "location tag", 2, 0, rel_floor=0.20),
    "move_m": Metric("walking distance", "m", "location tag", 40, 0, rel_floor=0.10),
    "cbt_mean_c": Metric("body temperature", "°C", "body-temperature sensor", 0.1, +1, fmt="{:.2f}"),
    "cbt_min_above_39_5": Metric("time above 39.5 °C", "min", "body-temperature sensor", 15, +1),
    "neck_activity": Metric("neck activity", "", "neck motion sensor", 0.0, 0, rel_floor=0.05,
                            fmt="{:.2f}"),
}

SENSOR_COVERAGE = {"ankle sensor": "lying_cov", "location tag": "uwb_cov",
                   "body-temperature sensor": "cbt_cov", "neck motion sensor": "neck_cov"}

BASELINE_WINDOW = 7   # days of history used for a cow's normal
MIN_BASELINE = 3      # fewer previous days than this: no score for that metric
SHRINK_DAYS = 4       # weight of the herd's typical spread, in days of history
MIN_COVERAGE = 0.5    # a sensor with less data than this on a day is treated as missing


def raw_z(daily: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Per cow-day robust z against the cow's previous BASELINE_WINDOW days, plus the baseline."""
    d = daily.sort_values(["cow", "date"]).reset_index(drop=True)
    out = d[["cow", "date"]].copy()
    for m in metrics:
        spec = METRICS[m]
        vals = d[m].astype(float).copy()
        cov_col = SENSOR_COVERAGE.get(spec.sensor)
        if cov_col and cov_col in d:
            vals = vals.where(d[cov_col] >= MIN_COVERAGE)
        base = np.full(len(d), np.nan)
        s_cow = np.full(len(d), np.nan)
        nbase = np.zeros(len(d), dtype=int)
        # pass 1: each cow's median and spread from her previous days only
        for _, idx in d.groupby("cow").groups.items():
            idx = np.asarray(sorted(idx, key=lambda i: d.at[i, "date"]))
            v = vals.to_numpy()[idx]
            for k in range(len(idx)):
                hist = v[max(0, k - BASELINE_WINDOW):k]
                hist = hist[~np.isnan(hist)]
                nbase[idx[k]] = len(hist)
                if len(hist) < MIN_BASELINE:
                    continue
                base[idx[k]] = np.median(hist)
                s_cow[idx[k]] = 1.4826 * np.median(np.abs(hist - base[idx[k]]))
        # pass 2: with only 3-7 days of history a cow's own spread is unreliable, so blend it with
        # the herd's typical spread that morning (as if the herd added SHRINK_DAYS of history)
        s_herd = pd.Series(s_cow).groupby(d["date"].to_numpy()).transform("median").to_numpy()
        spread = np.sqrt((nbase * s_cow ** 2 + SHRINK_DAYS * s_herd ** 2) / (nbase + SHRINK_DAYS))
        spread = np.maximum.reduce([spread, np.full(len(d), spec.floor),
                                    spec.rel_floor * np.abs(base)])
        v_all = vals.to_numpy()
        z = np.where(np.isnan(base) | np.isnan(v_all), np.nan, (v_all - base) / spread)
        spr = np.where(np.isnan(base), np.nan, spread)
        out[f"{m}__z"] = np.clip(z, -8, 8)
        out[f"{m}__base"] = base
        out[f"{m}__spread"] = spr
        out[f"{m}__value"] = vals.to_numpy()
        out[f"{m}__nbase"] = nbase
    return out


def score(rz: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Herd-adjust, convert to concern, score. Returns rz with score columns added."""
    s = rz.copy()
    for m in metrics:
        herd = s.groupby("date")[f"{m}__z"].transform("median")
        s[f"{m}__herd"] = herd
        zi = s[f"{m}__z"] - herd
        s[f"{m}__zi"] = zi
        c = METRICS[m].concern
        s[f"{m}__concern"] = (zi.abs() if c == 0 else c * zi).clip(lower=0)
    conc = s[[f"{m}__concern" for m in metrics]].to_numpy()
    conc_sorted = -np.sort(-np.nan_to_num(conc, nan=-1), axis=1)
    top1 = np.where(conc_sorted[:, 0] < 0, np.nan, conc_sorted[:, 0])
    top2 = np.where(conc_sorted[:, 1] < 0, 0, conc_sorted[:, 1]) if conc.shape[1] > 1 else 0
    s["score"] = top1 + 0.5 * top2
    s["n_signals"] = (np.nan_to_num(conc) >= 2).sum(axis=1)
    s["rank"] = s.groupby("date")["score"].rank(ascending=False, method="first")
    return s


def confidence(row: pd.Series, daily_row: pd.Series, metrics: list[str]) -> str:
    sensors = {METRICS[m].sensor for m in metrics}
    covs = [daily_row.get(SENSOR_COVERAGE[x], np.nan) for x in sensors if x in SENSOR_COVERAGE]
    nb = min(row.get(f"{m}__nbase", 0) for m in metrics)
    missing = sum(1 for c in covs if not (c >= MIN_COVERAGE))
    if np.isnan(row["score"]):
        return "no score"
    if nb >= 5 and missing == 0 and all(c >= 0.9 for c in covs):
        return "high"
    if missing >= 2:
        return "low"
    return "medium"


def reasons(row: pd.Series, metrics: list[str], k: int = 3, min_concern: float = 1.5) -> list[str]:
    items = sorted(((row[f"{m}__concern"], m) for m in metrics
                    if not np.isnan(row[f"{m}__concern"])), reverse=True)
    out = []
    for c, m in items[:k]:
        if c < min_concern:
            break
        spec = METRICS[m]
        v, b = row[f"{m}__value"], row[f"{m}__base"]
        direction = "up" if v > b else "down"
        unit = f" {spec.unit}" if spec.unit else ""
        out.append(f"{spec.label} {direction}: {spec.fmt.format(v)}{unit} vs usual "
                   f"{spec.fmt.format(b)}{unit}")
    return out


def suggested_check(row: pd.Series, metrics: list[str]) -> str:
    """Plain next step for the stockperson. Patterns, not diagnoses."""
    def zi(m):
        return row.get(f"{m}__zi", np.nan) if m in metrics else np.nan

    def big(m, sign):  # strong individual change in the given direction
        v = zi(m)
        return not np.isnan(v) and sign * v >= 2

    moving_more = big("move_m", +1) or big("neck_activity", +1)
    if moving_more and big("lying_min", -1):
        return "Observe for heat (oestrus) or restlessness (moving more, lying less)"
    if moving_more and big("lying_bouts", +1):
        return "Look her over: restless (walking more and getting up and down more often)"
    if big("lying_min", +1) and not moving_more and (big("move_m", -1) or big("feed_min", -1)):
        return "Watch her walk and check feet and legs (more lying, less moving or eating)"
    if big("feed_min", -1) and (big("cbt_mean_c", +1) or big("cbt_min_above_39_5", +1)
                                or big("milk_kg", -1)):
        return "Check appetite, temperature and udder (eating less with a temperature or milk change)"
    if big("cbt_mean_c", +1) or big("cbt_min_above_39_5", +1):
        return "Take a rectal temperature and look her over"
    if big("milk_kg", -1):
        return "Check the milk record and the udder at next milking"
    if big("trough_visits", +1):
        return "Check for individual heat stress or water access"
    if big("lying_min", -1) or big("lying_bouts", +1):
        return "Check stall comfort and whether she is being displaced"
    return "Observe at next milking"


def build_watchlist(daily: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    rz = raw_z(daily, metrics)
    s = score(rz, metrics)
    d = daily.set_index(["cow", "date"])
    s["confidence"] = [confidence(s.loc[i], d.loc[(s.at[i, "cow"], s.at[i, "date"])], metrics)
                       for i in s.index]
    s["reasons"] = [" · ".join(reasons(s.loc[i], metrics)) for i in s.index]
    s["check"] = [suggested_check(s.loc[i], metrics) if s.at[i, "score"] >= 2 else ""
                  for i in s.index]
    return s


def herd_panel(scored: pd.DataFrame, daily: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """One row per day: herd-wide shift of each measurement plus barn heat load."""
    herd = scored.groupby("date")[[f"{m}__herd" for m in metrics]].first()
    herd.columns = [c.replace("__herd", "") for c in herd.columns]
    heat = daily.groupby("date")[["thi_mean", "thi_max", "thi_min_ge_72"]].first()
    heat["hours_thi_ge_72"] = heat.pop("thi_min_ge_72") / 60
    return herd.join(heat)
