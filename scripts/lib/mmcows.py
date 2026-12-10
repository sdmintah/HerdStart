"""Load the MmCows sensor data (Challenge 1) and summarise it per cow per hour and per day.

Source: Vu et al. (2024), MmCows, NeurIPS Datasets and Benchmarks Track.
https://huggingface.co/datasets/neis-lab/mmcows (CC BY-NC-SA 4.0)

Facts used here (from the dataset README and its code at github.com/neis-lab/mmcows):
- Study window 21 July 12:30 PM to 4 August 7:00 AM 2023, Central Daylight Time.
- Wearables on cows 1-10 only (UWB/neck tags T01-T10, ankle and body-temperature C01-C10).
  T13 and T14 are stationary reference tags. Milk and health records cover all 16 cows.
- Timestamps are unix seconds; we convert to America/Chicago.
- Behaviour codes in behavior_labels (25 July, 1 s): 2 standing, 3 feeding head up,
  4 feeding head down, 6 drinking, 7 lying are named in the dataset code; 1 walking, 5 licking
  and 0 not visible/unlabelled are inferred from the paper's class list and label counts.
- Pen layout in metres from benchmarks/1_behavior_cls/rgb/eval/utils/pen_model.py.
- The THI average.csv column called temperature_F actually holds degrees C (values ~25).
"""
from pathlib import Path

import numpy as np
import pandas as pd

# Paths point at the HerdStart layout
ROOT = Path(__file__).resolve().parents[2]
SENSOR = ROOT / "mmcows" / "sensor_data"
NECK_DIR = ROOT / "results" / "21_neck_activity"
TZ = "America/Chicago"

WEARABLE_COWS = [f"C{i:02d}" for i in range(1, 11)]
ALL_COWS = [f"C{i:02d}" for i in range(1, 17)]
REFERENCE_TAGS = ["T13", "T14"]

BEHAVIOR = {0: "not visible", 1: "walking", 2: "standing", 3: "feeding (head up)",
            4: "feeding (head down)", 5: "licking", 6: "drinking", 7: "lying"}

# pen layout, metres
PEN_X, PEN_Y = (-8.79, 10.42), (-6.46, 5.33)
FEED_LOCK_Y = -6.46                                  # feed bunk runs along this edge, full width
STALLS = {"x": (-4.0, 6.27), "y": (-2.375, 2.375)}   # resting stalls in the middle of the pen
TROUGHS = [{"x": (9.82, 10.42), "y": (-0.9, 0.9)},   # water troughs at each end
           {"x": (-9.09, -8.49), "y": (-0.9, 0.9)}]

# zone rules for the neck tag. Tuned on the camera-labelled day (25 July) with cows 1-5 vs 6-10
# held out in turn (analysis/explore_mmcows.py): both halves picked these values. On held-out
# cows the feed zone finds 97.5% of labelled feeding at 91% precision; the water zone finds 94% of
# drinking but only 39% of water-zone time is drinking, so treat it as "time near the trough".
ZONE_RULES = {"feed_margin_m": 0.3, "trough_margin_m": 0.5}

FULL_DAY_MIN = 1440
UWB_PER_DAY = 5760  # one sample every 15 s


def local_time(ts: pd.Series) -> pd.Series:
    return pd.to_datetime(ts, unit="s", utc=True).dt.tz_convert(TZ)


def _concat_days(folder: Path, prefix: str) -> pd.DataFrame:
    files = sorted(folder.glob(f"{prefix}_*.csv"))
    if not files:
        raise FileNotFoundError(f"no {prefix}_*.csv files in {folder}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def _finish(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    df["time"] = local_time(df["timestamp"])
    return df


# ---- loaders --------------------------------------------------------------------------------
def load_milk() -> pd.DataFrame:
    rows = []
    for cow in ALL_COWS:
        d = pd.read_csv(SENSOR / "main_data" / "milk" / f"{cow}.csv")
        d["cow"] = cow
        rows.append(d)
    m = pd.concat(rows, ignore_index=True)
    m["date"] = local_time(m["timestamp"]).dt.date
    return m.rename(columns={"milk_weight_kg": "milk_kg", "DIM": "dim"})[["cow", "date", "milk_kg", "dim"]]


def load_cbt(cow: str) -> pd.DataFrame:
    d = _finish(pd.read_csv(SENSOR / "main_data" / "cbt" / f"{cow}.csv"))
    d = d.rename(columns={"temperature_C": "cbt_c"})
    # drop physically impossible readings (e.g. a 21.9 C glitch for C09); a live cow is 35-42 C
    return d[d["cbt_c"].between(35.0, 42.0)].reset_index(drop=True)


def load_lying(cow: str) -> pd.DataFrame:
    d = _concat_days(SENSOR / "main_data" / "ankle" / cow, cow)
    return _finish(d[["timestamp", "lying"]])


def load_thi() -> pd.DataFrame:
    d = _finish(pd.read_csv(SENSOR / "main_data" / "thi" / "average.csv"))
    return d.rename(columns={"temperature_F": "air_temp_c", "humidity_per": "humidity_pct",
                             "THI": "thi"})


def load_uwb(tag_or_cow: str) -> pd.DataFrame:
    tag = "T" + tag_or_cow[1:]
    d = _concat_days(SENSOR / "main_data" / "uwb" / tag, tag)
    d = d.rename(columns={"coord_x_cm": "x", "coord_y_cm": "y", "coord_z_cm": "z"})
    d[["x", "y", "z"]] = d[["x", "y", "z"]] / 100.0
    return _finish(d)


def load_behavior(cow: str, day: str = "0725") -> pd.DataFrame:
    d = pd.read_csv(SENSOR / "behavior_labels" / "individual" / f"{cow}_{day}.csv")
    d["behavior"] = d["behavior"].astype(float).astype(int)
    d["timestamp"] = d["timestamp"].astype(float)  # labels use integer seconds, sensors use floats
    return _finish(d[["timestamp", "behavior"]])


# ---- location zones -------------------------------------------------------------------------
def _in_box(x, y, box, margin=0.0):
    return ((x >= box["x"][0] - margin) & (x <= box["x"][1] + margin)
            & (y >= box["y"][0] - margin) & (y <= box["y"][1] + margin))


def assign_zone(x: pd.Series, y: pd.Series, rules: dict = ZONE_RULES) -> pd.Series:
    """feed bunk / water / stalls / alley / outside, from neck-tag position in metres."""
    feed = y <= FEED_LOCK_Y + rules["feed_margin_m"]
    water = np.zeros(len(x), dtype=bool)
    for t in TROUGHS:
        water |= _in_box(x, y, t, rules["trough_margin_m"]).to_numpy()
    stalls = _in_box(x, y, STALLS)
    inside = _in_box(x, y, {"x": PEN_X, "y": PEN_Y}, margin=0.5)
    zone = np.select([feed, water, stalls, inside], ["feed", "water", "stalls", "alley"], "outside")
    return pd.Series(zone, index=x.index)


def movement_threshold_m() -> float:
    """Apparent per-minute movement of the two stationary tags (95th percentile) = UWB noise."""
    steps = []
    for tag in REFERENCE_TAGS:
        p = load_uwb(tag).set_index("time")[["x", "y"]].resample("1min").median().dropna()
        steps.append(np.hypot(p["x"].diff(), p["y"].diff()).dropna())
    return float(np.quantile(pd.concat(steps), 0.95))


# ---- per-cow summaries ----------------------------------------------------------------------
def summarise_cow(cow: str, move_thr: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (hourly, daily) feature tables for one wearable cow."""
    cbt = load_cbt(cow).set_index("time")["cbt_c"]
    lying = load_lying(cow).set_index("time")["lying"]
    uwb = load_uwb(cow)
    uwb["zone"] = assign_zone(uwb["x"], uwb["y"])
    u = uwb.set_index("time")

    # movement: per-minute median position, steps above the stationary-tag noise level
    pm = u[["x", "y"]].resample("1min").median()
    step = np.hypot(pm["x"].diff(), pm["y"].diff())
    step = step.where(step > move_thr, 0.0)

    # drinking visits: entries into the water zone lasting at least 2 samples (30 s)
    is_w = (u["zone"] == "water").astype(int)
    run_id = (is_w.diff().fillna(0) != 0).cumsum()
    runs = is_w.groupby(run_id).agg(["first", "size"])
    entry_times = u.index.to_series().groupby(run_id).first()
    visit_times = entry_times[(runs["first"] == 1) & (runs["size"] >= 2)]

    # lying bouts: 0 -> 1 transitions
    bout_start = (lying.diff() == 1).astype(int)

    def agg(freq):
        z = pd.get_dummies(u["zone"]).reindex(columns=["feed", "water", "stalls", "alley", "outside"],
                                               fill_value=False).astype(int)
        t = pd.DataFrame({
            "cbt_mean_c": cbt.resample(freq).mean(),
            "cbt_p95_c": cbt.resample(freq).quantile(0.95),
            "cbt_min_above_39_5": (cbt >= 39.5).resample(freq).sum(),
            "cbt_minutes": cbt.resample(freq).count(),
            "lying_min": lying.resample(freq).sum(),
            "lying_bouts": bout_start.resample(freq).sum(),
            "lying_minutes_obs": lying.resample(freq).count(),
            "uwb_samples": u["x"].resample(freq).count(),
            "move_m": step.resample(freq).sum(),
            "trough_visits": pd.Series(1, index=visit_times).resample(freq).sum()
            if len(visit_times) else 0,
        })
        for zname in z.columns:
            t[f"{zname}_min"] = z[zname].resample(freq).sum() * 15 / 60
        return t

    hourly = agg("1h")
    daily = agg("1D")
    for t in (hourly, daily):
        t.insert(0, "cow", cow)
        t["trough_visits"] = t["trough_visits"].fillna(0)
    return hourly, daily


def load_neck_activity():
    """Hourly and daily neck activity from src/neck_activity.py output (None if not built yet)."""
    folder = NECK_DIR
    files = sorted(folder.glob("C*.csv.gz"))
    if not files:
        return None, None
    n = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    n = n[n["samples"] >= 300]  # at least half of the 600 samples expected in a minute
    n["time"] = local_time(n["minute"])
    hourly, daily = [], []
    for cow, g in n.groupby("cow"):
        s = g.set_index("time")["odba_mean"]
        h = s.resample("1h").mean().rename("neck_activity").to_frame()
        d = pd.DataFrame({"neck_activity": s.resample("1D").mean(),
                          "neck_cov": s.resample("1D").count() / FULL_DAY_MIN})
        h["cow"], d["cow"] = cow, cow
        hourly.append(h.reset_index())
        daily.append(d.reset_index())
    daily = pd.concat(daily, ignore_index=True)
    daily["date"] = daily.pop("time").dt.date
    return pd.concat(hourly, ignore_index=True), daily


def build_tables() -> tuple[pd.DataFrame, pd.DataFrame, float]:
    move_thr = movement_threshold_m()
    hourly, daily = [], []
    for cow in WEARABLE_COWS:
        h, d = summarise_cow(cow, move_thr)
        hourly.append(h)
        daily.append(d)
    hourly = pd.concat(hourly).reset_index(names="time")
    daily = pd.concat(daily).reset_index(names="time")
    daily["date"] = daily["time"].dt.date

    thi = load_thi().set_index("time")
    thi_h = thi[["air_temp_c", "humidity_pct", "thi"]].resample("1h").mean()
    thi_d = pd.DataFrame({
        "thi_mean": thi["thi"].resample("1D").mean(),
        "thi_max": thi["thi"].resample("1D").max(),
        "thi_min_ge_68": (thi["thi"] >= 68).resample("1D").sum(),
        "thi_min_ge_72": (thi["thi"] >= 72).resample("1D").sum(),
        "air_temp_max_c": thi["air_temp_c"].resample("1D").max(),
    })
    thi_d["date"] = thi_d.index.date
    hourly = hourly.merge(thi_h, left_on="time", right_index=True, how="left")

    neck_h, neck_d = load_neck_activity()
    if neck_h is not None:
        hourly = hourly.merge(neck_h, on=["cow", "time"], how="left")
        daily = daily.merge(neck_d, on=["cow", "date"], how="left")

    milk = load_milk()
    daily = milk.merge(daily.drop(columns="time"), on=["cow", "date"], how="outer")
    daily = daily.merge(thi_d.reset_index(drop=True), on="date", how="left")

    # completeness of each stream that day (0-1), for confidence
    daily["cbt_cov"] = daily["cbt_minutes"] / FULL_DAY_MIN
    daily["lying_cov"] = daily["lying_minutes_obs"] / FULL_DAY_MIN
    daily["uwb_cov"] = daily["uwb_samples"] / UWB_PER_DAY
    daily = daily.sort_values(["cow", "date"]).reset_index(drop=True)
    return hourly, daily, move_thr


if __name__ == "__main__":
    out = ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    hourly, daily, thr = build_tables()
    hourly.to_csv(out / "mmcows_hourly.csv", index=False)
    daily.to_csv(out / "mmcows_daily.csv", index=False)
    print(f"movement noise threshold from stationary tags: {thr:.2f} m per minute")
    print(f"hourly: {len(hourly)} rows, daily: {len(daily)} rows")
    cov = daily[daily.cow.isin(WEARABLE_COWS)].pivot_table(
        index="date", values=["cbt_cov", "lying_cov", "uwb_cov"], aggfunc="mean").round(2)
    print("\nmean data completeness per day across the 10 wearable cows:")
    print(cov.to_string())
