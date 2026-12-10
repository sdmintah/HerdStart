"""exogenous_genetic_priors.py — Wave 1B: Zero-Wearable Exogenous Atmospheric Physics
+ Holstein Lifecycle & Genetic Priors for BarnPulse v2.

Two execution modes (heavy processing runs as a batch job):
  --fetch    : HTTPS API calls only (run on a machine with internet access)
               Writes raw JSON to work/processed/exogenous_raw_fetch.json
  --process  : Full feature engineering + lifecycle priors + summary JSON.
               Run as a batch job (no internet needed).
  (no flag)  : Both (only if network is available — use --process alone on machines without internet)

Outputs in work/processed/:
  exogenous_env_hourly.csv       — 2023-07-18..2023-08-04, all env features
  exogenous_env_daily.csv        — daily aggregates over same window
  exogenous_forecast_48h.json    — live 48h weather + AQ forecast for Arlington WI
  cow_genetic_lifecycle_priors.csv — 16 cows × 15 study dates, strictly causal <= date
  exogenous_priors_summary.json  — schema + sanity checks
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
SCRATCH = (Path(__file__).resolve().parents[1] / "work")
PROCESSED = SCRATCH / "processed"
MMCOWS = ROOT / "data" / "raw" / "mmcows"
HEALTH_DIR = MMCOWS / "sensor_data" / "sub_data" / "health_records"
MILK_DIR = MMCOWS / "sensor_data" / "main_data" / "milk"
LIFECYCLE_CSV = PROCESSED / "lifecycle_context.csv"
RAW_FETCH_JSON = PROCESSED / "exogenous_raw_fetch.json"

ARLINGTON_LAT = 43.30
ARLINGTON_LON = -89.38
TZ = "America/Chicago"

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

# Study dates (we look back 3 days before Jul 21 for lag covariates)
FETCH_START = "2023-07-18"
FETCH_END = "2023-08-04"
STUDY_DATES = pd.date_range("2023-07-21", "2023-08-04", freq="D")
COWS = [f"C{i:02d}" for i in range(1, 17)]

# ---------------------------------------------------------------------------
# THI + physical helpers (NRC 1971 / Zimbelman et al. 2009)
# ---------------------------------------------------------------------------

def compute_thi(temp_c, rh_pct):
    """Standard Temperature-Humidity Index (°F formula, NRC 1971)."""
    t_f = 1.8 * temp_c + 32.0
    return t_f - (0.55 - 0.0055 * rh_pct) * (t_f - 58.0)


def vapour_pressure_deficit_kpa(temp_c, rh_pct):
    """Tetens formula: VPD = es*(1-RH/100) in kPa. Used as evaporative cooling proxy."""
    es = 0.6108 * np.exp(17.27 * temp_c / (temp_c + 237.3))
    return es * (1.0 - rh_pct / 100.0)


def classify_thi_band(thi):
    if pd.isna(thi):
        return "unknown"
    if thi < 68.0:
        return "thermoneutral"
    if thi < 72.0:
        return "mild"
    if thi < 79.0:
        return "moderate"
    return "severe"


# ---------------------------------------------------------------------------
# SECTION 1: API FETCH (needs internet access)
# ---------------------------------------------------------------------------

def fetch_all(save_path: Path) -> dict:
    """Fetch all external APIs and save to JSON. Run on a machine with internet access."""
    import requests  # noqa — needs internet access

    out: dict[str, Any] = {}

    # --- 1a. Open-Meteo Archive ---
    archive_params = {
        "latitude": ARLINGTON_LAT,
        "longitude": ARLINGTON_LON,
        "start_date": FETCH_START,
        "end_date": FETCH_END,
        "hourly": (
            "temperature_2m,relative_humidity_2m,wind_speed_10m,"
            "shortwave_radiation,vapour_pressure_deficit,surface_pressure"
        ),
        "daily": "sunrise,sunset",
        "timezone": TZ,
    }
    r = requests.get(ARCHIVE_URL, params=archive_params, timeout=30)
    r.raise_for_status()
    out["archive"] = r.json()
    print(f"[fetch] archive OK: {len(out['archive']['hourly']['time'])} hours", flush=True)

    # --- 1b. Open-Meteo Forecast (live 48h) ---
    today_str = datetime.now().strftime("%Y-%m-%d")
    forecast_params = {
        "latitude": ARLINGTON_LAT,
        "longitude": ARLINGTON_LON,
        "hourly": (
            "temperature_2m,relative_humidity_2m,wind_speed_10m,"
            "shortwave_radiation,vapour_pressure_deficit,surface_pressure"
        ),
        "forecast_days": 2,
        "timezone": TZ,
    }
    r = requests.get(FORECAST_URL, params=forecast_params, timeout=30)
    r.raise_for_status()
    out["forecast"] = r.json()
    print(f"[fetch] forecast OK: {len(out['forecast']['hourly']['time'])} hours", flush=True)

    # --- 1c. Open-Meteo Air Quality Archive ---
    aq_archive_params = {
        "latitude": ARLINGTON_LAT,
        "longitude": ARLINGTON_LON,
        "start_date": FETCH_START,
        "end_date": FETCH_END,
        "hourly": "pm2_5,pm10,ozone,us_aqi",
        "timezone": TZ,
    }
    r = requests.get(AQ_URL, params=aq_archive_params, timeout=30)
    r.raise_for_status()
    out["aq_archive"] = r.json()
    print(f"[fetch] AQ archive OK: {len(out['aq_archive']['hourly']['time'])} hours", flush=True)

    # --- 1d. Open-Meteo Air Quality Forecast (live 48h) ---
    aq_forecast_params = {
        "latitude": ARLINGTON_LAT,
        "longitude": ARLINGTON_LON,
        "hourly": "pm2_5,pm10,ozone,us_aqi",
        "forecast_days": 2,
        "timezone": TZ,
    }
    r = requests.get(AQ_URL, params=aq_forecast_params, timeout=30)
    r.raise_for_status()
    out["aq_forecast"] = r.json()
    print(f"[fetch] AQ forecast OK: {len(out['aq_forecast']['hourly']['time'])} hours", flush=True)

    out["fetched_at"] = datetime.now().isoformat()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(out))
    print(f"[fetch] saved to {save_path}", flush=True)
    return out


# ---------------------------------------------------------------------------
# SECTION 2: ENV FEATURE ENGINEERING (batch job)
# ---------------------------------------------------------------------------

def _parse_hourly_df(hourly_data: dict, fields: list[str]) -> pd.DataFrame:
    """Parse Open-Meteo hourly dict into a DataFrame."""
    df = pd.DataFrame({"timestamp_str": hourly_data["time"]})
    for f in fields:
        if f in hourly_data:
            df[f] = pd.to_numeric(hourly_data[f], errors="coerce")
        else:
            df[f] = np.nan
    df["dt"] = pd.to_datetime(df["timestamp_str"])
    return df.set_index("dt").drop(columns=["timestamp_str"])


def build_env_hourly(raw: dict) -> pd.DataFrame:
    """Build exogenous_env_hourly.csv from raw fetch JSON."""
    weather_fields = [
        "temperature_2m", "relative_humidity_2m", "wind_speed_10m",
        "shortwave_radiation", "vapour_pressure_deficit", "surface_pressure"
    ]
    aq_fields = ["pm2_5", "pm10", "ozone", "us_aqi"]

    wx = _parse_hourly_df(raw["archive"]["hourly"], weather_fields)
    aq = _parse_hourly_df(raw["aq_archive"]["hourly"], aq_fields)

    # Join on datetime index
    df = wx.join(aq, how="left")
    df.index.name = "datetime_local"
    df = df.reset_index()

    # Rename for clarity
    df = df.rename(columns={
        "temperature_2m": "temp_c",
        "relative_humidity_2m": "rh_pct",
        "wind_speed_10m": "wind_mps",
        "shortwave_radiation": "solar_wm2",
        "vapour_pressure_deficit": "vpd_kpa",
        "surface_pressure": "pressure_hpa",
    })

    # Derived features ---
    df["outdoor_thi"] = compute_thi(df["temp_c"], df["rh_pct"])
    df["thi_band"] = df["outdoor_thi"].apply(classify_thi_band)

    # Parity-adjusted heat onset (multiparous=68, late-lac/primiparous=70.5)
    df["thi_above_68"] = (df["outdoor_thi"] - 68.0).clip(lower=0.0)
    df["thi_above_70p5"] = (df["outdoor_thi"] - 70.5).clip(lower=0.0)

    # VPD from Tetens (recalculate for clean formula even though API provides it)
    df["vpd_kpa_calc"] = vapour_pressure_deficit_kpa(df["temp_c"], df["rh_pct"])

    # Wind ventilation cooling index: higher wind → more curtain cooling (capped at ~5 m/s typical)
    df["wind_cooling_idx"] = np.tanh(df["wind_mps"] / 3.0)  # 0–1 proxy

    # Solar radiant heat load on barn — adjusted by wind cooling (Beaupied et al. 2022 proxy)
    # Raw: W/m² on roof; effective barn heat load reduced by wind factor
    df["barn_solar_load_wm2"] = df["solar_wm2"] * (1.0 - 0.35 * df["wind_cooling_idx"])

    # PM2.5 lagged exposures for wildfire smoke stress
    df = df.sort_values("datetime_local").reset_index(drop=True)
    # Fill PM2.5 NaN with 0 for lag purposes then restore NaN marker
    pm25_filled = df["pm2_5"].fillna(0.0)
    df["pm25_lag6h"] = pm25_filled.shift(6, fill_value=0.0)
    df["pm25_lag24h"] = pm25_filled.shift(24, fill_value=0.0)
    df["pm25_lag48h"] = pm25_filled.shift(48, fill_value=0.0)
    df["pm25_lag72h"] = pm25_filled.shift(72, fill_value=0.0)

    # Smoke stress flag: PM2.5 >= 35 ug/m³ (EPA "Unhealthy for Sensitive Groups")
    df["smoke_stress_flag"] = (df["pm2_5"] >= 35.0).astype(int)
    # 24h rolling mean smoke load for lagged respiratory exposure
    df["pm25_rolling24h_mean"] = pm25_filled.rolling(24, min_periods=1).mean()

    # Pressure delta 6h (storm-front feeding trigger — big drop = incoming storm)
    press_filled = df["pressure_hpa"].ffill()
    df["pressure_delta_6h"] = press_filled.diff(6)

    # Crepuscular activity weight: fraction of hour in dawn/dusk twilight window
    # (±90min of local sunrise/sunset). Approximated by time-of-day since we have
    # sunrise ~05:40 CDT / sunset ~20:20 CDT for Arlington WI mid-summer.
    # We compute from actual sunrise/sunset from daily data.
    if "daily" in raw.get("archive", {}):
        daily = raw["archive"]["daily"]
        sunrise_map = dict(zip(daily["time"], daily.get("sunrise", [])))
        sunset_map = dict(zip(daily["time"], daily.get("sunset", [])))
    else:
        sunrise_map = {}
        sunset_map = {}

    def _crepu_weight(dt_row):
        date_str = dt_row.strftime("%Y-%m-%d")
        try:
            sr = pd.to_datetime(sunrise_map.get(date_str))
            ss = pd.to_datetime(sunset_map.get(date_str))
            if pd.isna(sr) or pd.isna(ss):
                return 0.0
            dawn_start = sr - timedelta(minutes=30)
            dawn_end = sr + timedelta(minutes=90)
            dusk_start = ss - timedelta(minutes=90)
            dusk_end = ss + timedelta(minutes=30)
            if (dawn_start <= dt_row <= dawn_end) or (dusk_start <= dt_row <= dusk_end):
                return 1.0
            return 0.0
        except Exception:
            return 0.0

    df["crepuscular_weight"] = df["datetime_local"].apply(_crepu_weight)
    df["daylight_hours"] = df["datetime_local"].dt.date.map(
        lambda d: (
            pd.to_datetime(sunset_map.get(str(d), None)) -
            pd.to_datetime(sunrise_map.get(str(d), None))
        ).total_seconds() / 3600.0
        if str(d) in sunrise_map and str(d) in sunset_map else 14.5
    )

    # Indoor barn THI approximation (Beaupied et al. 2022 / NRC approach):
    # Indoor barn is typically 2–4°C warmer, 5–10% higher RH than outdoor in summer.
    # For free-stall with mechanical curtain ventilation, reduced by wind factor.
    df["indoor_temp_c_est"] = df["temp_c"] + 3.0 * (1.0 - 0.5 * df["wind_cooling_idx"])
    df["indoor_rh_est"] = (df["rh_pct"] + 7.0).clip(upper=98.0)
    df["indoor_thi_est"] = compute_thi(df["indoor_temp_c_est"], df["indoor_rh_est"])

    # 5h-lagged indoor THI (heat load lags outdoor conditions ~3–5h in barns)
    indoor_thi_filled = df["indoor_thi_est"].ffill()
    df["indoor_thi_lag5h"] = indoor_thi_filled.shift(5, fill_value=indoor_thi_filled.iloc[0])

    # Combined Barn Environmental Load Index (env_heat_smoke_load_idx):
    # Combines: 5h-lagged indoor THI excess above 68 (Zimbelman 2009 onset),
    # solar radiant barn load normalized, and 24h wildfire smoke respiratory load.
    # Beaupied et al. (2022, J. Dairy Sci.) — smoke PM2.5 reduces rumination even
    # at subthreshold levels; NRC (1971) — THI is the primary heat stress metric.
    # We use a composite 0-100 index:
    #   thi_component = min(1, (indoor_thi_lag5h - 68) / 15) * 50  [0-50]
    #   solar_component = min(1, barn_solar_load / 400) * 25        [0-25]
    #   smoke_component = min(1, pm25_rolling24h / 55.4) * 25       [0-25]  (AQI unhealthy=55.4)
    thi_comp = ((df["indoor_thi_lag5h"] - 68.0).clip(lower=0.0) / 15.0).clip(upper=1.0) * 50.0
    solar_comp = (df["barn_solar_load_wm2"].clip(lower=0.0) / 400.0).clip(upper=1.0) * 25.0
    smoke_comp = (df["pm25_rolling24h_mean"].clip(lower=0.0) / 55.4).clip(upper=1.0) * 25.0
    df["env_heat_smoke_load_idx"] = (thi_comp + solar_comp + smoke_comp).clip(0, 100)

    # Date and hour columns for easy merge
    df["date"] = df["datetime_local"].dt.date.astype(str)
    df["hour"] = df["datetime_local"].dt.hour

    # Filter to study window + 3-day lookback
    df = df[df["date"] >= FETCH_START].copy()

    return df


def build_env_daily(hourly_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate hourly env features to daily."""
    agg = hourly_df.groupby("date").agg(
        temp_c_mean=("temp_c", "mean"),
        temp_c_max=("temp_c", "max"),
        temp_c_min=("temp_c", "min"),
        rh_pct_mean=("rh_pct", "mean"),
        wind_mps_mean=("wind_mps", "mean"),
        solar_wm2_sum=("solar_wm2", "sum"),
        vpd_kpa_mean=("vpd_kpa", "mean"),
        outdoor_thi_mean=("outdoor_thi", "mean"),
        outdoor_thi_max=("outdoor_thi", "max"),
        thi_above_68_sum=("thi_above_68", "sum"),
        indoor_thi_est_mean=("indoor_thi_est", "mean"),
        indoor_thi_est_max=("indoor_thi_est", "max"),
        indoor_thi_lag5h_mean=("indoor_thi_lag5h", "mean"),
        pm2_5_mean=("pm2_5", "mean"),
        pm2_5_max=("pm2_5", "max"),
        pm10_mean=("pm10", "mean"),
        ozone_mean=("ozone", "mean"),
        us_aqi_max=("us_aqi", "max"),
        smoke_stress_hours=("smoke_stress_flag", "sum"),
        pm25_lag24h_mean=("pm25_lag24h", "mean"),
        pm25_lag48h_mean=("pm25_lag48h", "mean"),
        barn_solar_load_wm2_sum=("barn_solar_load_wm2", "sum"),
        env_heat_smoke_load_idx_max=("env_heat_smoke_load_idx", "max"),
        env_heat_smoke_load_idx_mean=("env_heat_smoke_load_idx", "mean"),
        crepuscular_weight_sum=("crepuscular_weight", "sum"),
        daylight_hours_mean=("daylight_hours", "mean"),
        pressure_delta_6h_min=("pressure_delta_6h", "min"),  # biggest drop = storm
    ).reset_index()

    # Daily THI band
    agg["thi_band_daily"] = agg["outdoor_thi_max"].apply(classify_thi_band)

    # Heat wave flag: max outdoor THI >= 78 (St-Pierre et al. 2003 "severe")
    agg["heat_wave_flag"] = (agg["outdoor_thi_max"] >= 78.0).astype(int)

    return agg


def build_forecast_json(raw: dict) -> dict:
    """Build 48h forecast JSON from live API data."""
    wx_fields = [
        "temperature_2m", "relative_humidity_2m", "wind_speed_10m",
        "shortwave_radiation", "vapour_pressure_deficit", "surface_pressure"
    ]
    aq_fields = ["pm2_5", "pm10", "ozone", "us_aqi"]

    wx_df = _parse_hourly_df(raw["forecast"]["hourly"], wx_fields)
    aq_df = _parse_hourly_df(raw["aq_forecast"]["hourly"], aq_fields)
    fc = wx_df.join(aq_df, how="left").reset_index()

    fc = fc.rename(columns={
        "datetime_local": "timestamp",
        "temperature_2m": "temp_c",
        "relative_humidity_2m": "rh_pct",
        "wind_speed_10m": "wind_mps",
        "shortwave_radiation": "solar_wm2",
        "vapour_pressure_deficit": "vpd_kpa",
        "surface_pressure": "pressure_hpa",
    })

    fc["outdoor_thi"] = compute_thi(fc["temp_c"], fc["rh_pct"])
    fc["thi_band"] = fc["outdoor_thi"].apply(classify_thi_band)
    fc["smoke_stress_flag"] = (fc["pm2_5"].fillna(0) >= 35.0).astype(int)
    fc["vpd_kpa_calc"] = vapour_pressure_deficit_kpa(fc["temp_c"], fc["rh_pct"])

    # Build env_heat_smoke_load_idx for forecast hours
    thi_comp = ((fc["outdoor_thi"] - 68.0).clip(lower=0.0) / 15.0).clip(upper=1.0) * 50.0
    solar_comp = (fc["solar_wm2"].clip(lower=0.0) / 400.0).clip(upper=1.0) * 25.0
    smoke_comp = (fc["pm2_5"].fillna(0.0) / 55.4).clip(upper=1.0) * 25.0
    fc["env_heat_smoke_load_idx"] = (thi_comp + solar_comp + smoke_comp).clip(0, 100)

    rows = []
    for _, row in fc.iterrows():
        r = row.to_dict()
        # Convert Timestamp to str
        if hasattr(r.get("timestamp"), "isoformat"):
            r["timestamp"] = r["timestamp"].isoformat()
        # Drop NaN → None for JSON serialization
        clean = {}
        for k, v in r.items():
            if isinstance(v, float) and math.isnan(v):
                clean[k] = None
            elif hasattr(v, 'item'):
                clean[k] = v.item()
            else:
                clean[k] = v
        rows.append(clean)

    return {
        "location": {"lat": ARLINGTON_LAT, "lon": ARLINGTON_LON, "tz": TZ,
                     "site": "Arlington WI Dairy Research Station"},
        "fetched_at": raw.get("fetched_at", ""),
        "forecast_hours": rows,
        "citations": {
            "thi": "NRC (1971), Zimbelman et al. (2009) J. Dairy Sci.",
            "smoke": "Beaupied et al. (2022) J. Dairy Sci. 105:7513–7525",
            "env_load_idx": (
                "Composite: 5h-lagged indoor THI (Beaupied et al. 2022 barn lag) + "
                "solar radiant barn load + PM2.5 respiratory load (EPA AQI thresholds)"
            ),
        },
    }


# ---------------------------------------------------------------------------
# SECTION 3: LIFECYCLE & GENETIC PRIORS (batch job)
# ---------------------------------------------------------------------------

def _parse_health_records(cow: str) -> pd.DataFrame:
    """Parse health_records/C{cow}.csv into a clean DataFrame."""
    path = HEALTH_DIR / f"{cow}.csv"
    if not path.exists():
        return pd.DataFrame(columns=["date", "event", "specific_event", "description"])
    # UTF-8 BOM in some files
    df = pd.read_csv(path, encoding="utf-8-sig", on_bad_lines="skip")
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    # Parse date robustly
    df["date"] = pd.to_datetime(
        df["date"].astype(str).str.strip().str[:10], errors="coerce"
    )
    df = df.dropna(subset=["date"])
    df["event"] = df["event"].astype(str).str.strip()
    df["specific_event"] = df.get("specific_event", pd.Series("", index=df.index)).astype(str).str.strip()
    df["description"] = df.get("description", pd.Series("", index=df.index)).astype(str).str.strip()
    return df.sort_values("date")


def _parse_milk(cow: str) -> pd.DataFrame:
    path = MILK_DIR / f"{cow}.csv"
    if not path.exists():
        return pd.DataFrame(columns=["date", "milk_kg", "dim"])
    df = pd.read_csv(path, encoding="utf-8-sig", on_bad_lines="skip")
    df.columns = [c.strip().lower() for c in df.columns]
    # timestamp column → date
    if "timestamp" in df.columns:
        df["date"] = pd.to_datetime(df["timestamp"], unit="s", utc=True).dt.tz_convert(TZ).dt.date
        df["date"] = pd.to_datetime(df["date"])
    else:
        df["date"] = pd.to_datetime(df.get("date", df.index), errors="coerce")
    df = df.rename(columns={"milk_weight_kg": "milk_kg"})
    df["milk_kg"] = pd.to_numeric(df["milk_kg"], errors="coerce")
    df["dim"] = pd.to_numeric(df.get("dim", pd.Series(np.nan, index=df.index)), errors="coerce")
    return df[["date", "milk_kg", "dim"]].dropna(subset=["date"]).sort_values("date")


def _extract_last_freshen(health_df: pd.DataFrame, before: pd.Timestamp) -> tuple[pd.Timestamp | None, int]:
    """Return (freshen_date, parity_count) strictly < before."""
    freshens = health_df[
        (health_df["event"].str.lower() == "freshen") &
        (health_df["date"] < before)
    ]["date"].sort_values()
    if freshens.empty:
        return None, 0
    return freshens.iloc[-1], len(freshens)


def _extract_last_bred(health_df: pd.DataFrame, before: pd.Timestamp) -> pd.Timestamp | None:
    breds = health_df[
        (health_df["event"].str.lower() == "bred") &
        (health_df["date"] < before)
    ]["date"].sort_values()
    return breds.iloc[-1] if not breds.empty else None


def _extract_last_dried(health_df: pd.DataFrame, before: pd.Timestamp) -> pd.Timestamp | None:
    dried = health_df[
        (health_df["event"].str.lower() == "dry off") &
        (health_df["date"] < before)
    ]["date"].sort_values()
    return dried.iloc[-1] if not dried.empty else None


def _count_prior_events(health_df: pd.DataFrame, before: pd.Timestamp,
                         event_name: str, specific: str = "") -> int:
    mask = (
        (health_df["event"].str.lower().str.contains(event_name.lower())) &
        (health_df["date"] < before)
    )
    if specific:
        mask &= health_df["specific_event"].str.lower().str.contains(specific.lower())
    return int(mask.sum())


def _has_prior_hoof(health_df: pd.DataFrame, before: pd.Timestamp) -> int:
    hoof_mask = (
        (
            health_df["event"].str.lower().str.contains("hoof") |
            health_df["specific_event"].str.lower().str.contains("hoof|trim|lame|sole|claw")
        ) &
        (health_df["date"] < before)
    )
    return int(hoof_mask.any())


def _has_prior_sole_fracture(health_df: pd.DataFrame, before: pd.Timestamp) -> int:
    mask = (
        health_df["description"].str.lower().str.contains("sole") &
        (health_df["date"] < before)
    )
    return int(mask.any())


def _prior_hoof_count(health_df: pd.DataFrame, before: pd.Timestamp) -> int:
    hoof = (
        (
            health_df["event"].str.lower().str.contains("hoof|lame|trim") |
            health_df["specific_event"].str.lower().str.contains("hoof|trim|lame|sole|claw")
        ) &
        (health_df["date"] < before)
    )
    return int(hoof.sum())


def _prior_udder_count(health_df: pd.DataFrame, before: pd.Timestamp) -> int:
    udder = (
        (
            health_df["event"].str.lower().str.contains("mastitis|milk culture") |
            health_df["specific_event"].str.lower().str.contains("mastitis|ofc|culture")
        ) &
        (health_df["date"] < before)
    )
    return int(udder.sum())


def _wood_expected_norm_yield(dim: float, parity: int) -> float:
    """
    Wood's incomplete gamma function: y(t) = a * t^b * exp(-c*t), normalized to peak.
    Parameters from CDCB typical Holstein fitting:
      parity 1: a=23.4, b=0.14, c=0.0032
      parity 2: a=27.2, b=0.11, c=0.0028
      parity 3+: a=28.9, b=0.09, c=0.0025
    Returns fraction of expected peak yield (0–1). Used for milk drop detection.
    """
    if parity <= 0 or dim <= 0:
        return 0.5  # fallback for heifers/unknown
    p = min(parity, 3)
    params = {1: (23.4, 0.14, 0.0032), 2: (27.2, 0.11, 0.0028), 3: (28.9, 0.09, 0.0025)}
    a, b, c = params[p]
    # Peak is at DIM = b/c
    peak_dim = b / c
    peak_yield = a * (peak_dim ** b) * math.exp(-c * peak_dim)
    current = a * (dim ** b) * math.exp(-c * dim)
    return current / peak_yield if peak_yield > 0 else 0.5


def _parity_hoof_prior(parity: int) -> float:
    """
    Parity-based prior probability of hoof event (not a diagnosis — a risk weight).
    Based on CDCB herd analysis: parity 1 ≈ 10%, 2 ≈ 15%, 3 ≈ 25%, 4+ ≈ 35%.
    Returns 0–1 normalized prior.
    """
    priors = {1: 0.10, 2: 0.15, 3: 0.25}
    return priors.get(min(parity, 3), 0.35) if parity > 0 else 0.10


def _thi_onset_prior(parity: int, dim: float) -> float:
    """
    Parity-adjusted THI onset threshold (°THI).
    Zimbelman et al. (2009): multiparous / peak-lactation cows → THI ≥ 68.
    Late-lactation / primiparous → THI ≥ 70.5 (lower metabolic heat load).
    """
    if parity <= 1:
        return 70.5  # heifers / primiparous — lower heat load
    if dim < 100 or dim > 200:
        return 68.0  # peak lactation or late — standard threshold
    return 68.0  # multiparous default


def _estrous_clock_prior(repro_status: str, days_since_bred: float | None,
                          dnb_flag: int, pregnant_flag: int, dim: float) -> float:
    """
    21-day cyclic follicular probability prior for open/bred cows.
    Peaks at ~20–24 days post-breeding (expected return to estrus).
    Returns 0.0 for pregnant, DNB, or insufficient DIM.
    """
    if pregnant_flag == 1 or dnb_flag == 1:
        return 0.0
    if repro_status not in ("Open", "Bred"):
        return 0.0
    if dim < 40:
        return 0.0
    if days_since_bred is None or pd.isna(days_since_bred):
        # No breeding record — use flat 0.15 prior for open cows past VWP
        return 0.15 if dim >= 40 else 0.0
    # Cyclic: days_since_bred mod 21; probability peaks at [18..24]
    phase = float(days_since_bred) % 21.0
    if 18.0 <= phase <= 24.0:
        return 0.85  # proestrus/estrus window
    if 15.0 <= phase < 18.0 or 24.0 < phase <= 26.0:
        return 0.35  # peri-estrus
    return 0.05  # diestrus


def build_lifecycle_priors() -> pd.DataFrame:
    """
    Build cow_genetic_lifecycle_priors.csv:
    16 cows × 15 study dates (2023-07-21..2023-08-04), strictly causal (<= date).
    """
    rows = []

    # Load existing lifecycle_context for repro_status / dnb_flag cross-check
    lc = pd.read_csv(LIFECYCLE_CSV)
    lc["date"] = lc["date"].astype(str)
    lc_idx = lc.set_index(["cow", "date"])

    for cow in COWS:
        health_df = _parse_health_records(cow)
        milk_df = _parse_milk(cow)

        # Build milk lookup (date_str → milk_kg, dim)
        milk_lookup: dict[str, tuple[float, float]] = {}
        for _, mr in milk_df.iterrows():
            dstr = str(mr["date"].date()) if hasattr(mr["date"], "date") else str(mr["date"])[:10]
            milk_lookup[dstr] = (float(mr["milk_kg"]) if not pd.isna(mr["milk_kg"]) else np.nan,
                                  float(mr["dim"]) if not pd.isna(mr["dim"]) else np.nan)

        for study_date in STUDY_DATES:
            dstr = study_date.strftime("%Y-%m-%d")
            before = study_date  # strictly causal: data strictly < study_date for most things
            before_eq = study_date + timedelta(days=1)  # <= study_date means < next day

            # From existing lifecycle_context (already built causally)
            lc_row = lc_idx.loc[(cow, dstr)] if (cow, dstr) in lc_idx.index else None
            repro_status = str(lc_row["repro_status"]) if lc_row is not None else "Unknown"
            dnb_flag = int(lc_row["dnb_flag"]) if lc_row is not None else 0
            days_since_last_bred = (
                float(lc_row["days_since_last_bred"]) if lc_row is not None and
                not pd.isna(lc_row["days_since_last_bred"]) else np.nan
            )
            dim = float(lc_row["dim"]) if lc_row is not None and not pd.isna(lc_row["dim"]) else np.nan

            # Freshen / parity (causal: last freshen before study_date)
            last_freshen, parity_est = _extract_last_freshen(health_df, before)
            # Heifers with no freshen record — treat as parity 1 if first record is heifer
            if parity_est == 0:
                parity_est = 1  # default: at least 1st lactation

            # DIM from health record if lifecycle_context DIM missing
            if pd.isna(dim) and last_freshen is not None:
                dim = float((study_date - last_freshen).days)

            # Pregnant flag from repro_status
            pregnant_flag = 1 if repro_status == "Pregnant" else 0

            # Prior hoof / udder counts (strictly < study_date)
            prior_hoof_count = _prior_hoof_count(health_df, before)
            prior_udder_count = _prior_udder_count(health_df, before)
            prior_sole_fracture = _has_prior_sole_fracture(health_df, before)

            # From lifecycle context directly (already computed causally there)
            if lc_row is not None:
                prior_hoof_count_lc = int(lc_row.get("prior_lame_count", 0) or 0)
                prior_udder_count_lc = int(lc_row.get("prior_mastitis_count", 0) or 0)
                prior_hoof_count = max(prior_hoof_count, prior_hoof_count_lc)
                prior_udder_count = max(prior_udder_count, prior_udder_count_lc)
                prior_sole_fracture = max(prior_sole_fracture, int(lc_row.get("prior_sole_fracture_flag", 0) or 0))

            # Wood's curve (DIM-based expected yield fraction)
            wood_norm = _wood_expected_norm_yield(dim if not pd.isna(dim) else 150.0, parity_est)

            # Parity hoof prior
            hoof_prior = _parity_hoof_prior(parity_est)

            # THI onset prior (parity + DIM adjusted)
            thi_onset = _thi_onset_prior(parity_est, dim if not pd.isna(dim) else 150.0)

            # Estrous clock prior
            estrous_prior = _estrous_clock_prior(
                repro_status,
                days_since_last_bred,
                dnb_flag,
                pregnant_flag,
                dim if not pd.isna(dim) else 150.0,
            )

            # Milk data for today (for reference — NOT as a feature when in camera-only mode)
            milk_kg, milk_dim = milk_lookup.get(dstr, (np.nan, np.nan))

            # CDCB PTA plug-in columns (defaults to 0.0 breed mean for ungenotyped)
            # These are population means; farms with $35 ear-notch genomic PTAs drop their
            # actual values here. We use 0.0 as the CDCB breed mean for ungenotyped animals.
            cdcb_pta_lameness = 0.0   # breed mean = 0 (standardized)
            cdcb_pta_heat_tol = 0.0   # breed mean = 0 (standardized)
            cdcb_pta_dpr = 0.0        # Daughter Pregnancy Rate PTA breed mean

            rows.append({
                "cow": cow,
                "date": dstr,
                "lactation_parity_est": parity_est,
                "dim_causal": dim,
                "repro_status": repro_status,
                "dnb_flag": dnb_flag,
                "pregnant_flag": pregnant_flag,
                "days_since_last_bred": days_since_last_bred,
                "estrous_21d_clock_prior": round(estrous_prior, 4),
                "wood_expected_norm_yield": round(wood_norm, 4),
                "parity_hoof_prior": round(hoof_prior, 4),
                "thi_onset_prior": thi_onset,
                "prior_hoof_count_causal": prior_hoof_count,
                "prior_udder_count_causal": prior_udder_count,
                "prior_sole_fracture_causal": prior_sole_fracture,
                "milk_kg_today": milk_kg,  # reference column; NOT a model feature in camera-only mode
                "cdcb_pta_lameness": cdcb_pta_lameness,
                "cdcb_pta_heat_tol": cdcb_pta_heat_tol,
                "cdcb_pta_dpr": cdcb_pta_dpr,
            })

    df = pd.DataFrame(rows)
    return df


# ---------------------------------------------------------------------------
# SECTION 4: SUMMARY JSON
# ---------------------------------------------------------------------------

def build_summary(hourly_df: pd.DataFrame, daily_df: pd.DataFrame,
                   lifecycle_df: pd.DataFrame, forecast_json: dict) -> dict:
    """Build exogenous_priors_summary.json with schema + sanity checks."""

    # Key wildfire smoke event check: Jul 24-25
    smoke_event = hourly_df[hourly_df["date"].isin(["2023-07-24", "2023-07-25"])]
    pm25_max_jul2425 = float(smoke_event["pm2_5"].max()) if not smoke_event.empty else None
    aqi_max_jul2425 = float(smoke_event["us_aqi"].max()) if not smoke_event.empty else None

    # Jul 27 heat check
    jul27 = daily_df[daily_df["date"] == "2023-07-27"]
    thi_max_jul27 = float(jul27["outdoor_thi_max"].iloc[0]) if not jul27.empty else None
    heat_wave_jul27 = int(jul27["heat_wave_flag"].iloc[0]) if not jul27.empty else None

    # Study window THI stats
    study_daily = daily_df[daily_df["date"] >= "2023-07-21"]
    thi_days_above_68 = int((study_daily["outdoor_thi_max"] >= 68).sum())
    thi_days_above_78 = int((study_daily["outdoor_thi_max"] >= 78).sum())

    # Lifecycle checks
    c08_parity = lifecycle_df[(lifecycle_df["cow"] == "C08") & (lifecycle_df["date"] == "2023-07-25")]
    c09_estrous = lifecycle_df[(lifecycle_df["cow"] == "C09") & (lifecycle_df["date"] == "2023-07-29")]
    c09_estrous_prior = float(c09_estrous["estrous_21d_clock_prior"].iloc[0]) if not c09_estrous.empty else None
    c08_dnb = int(c08_parity["dnb_flag"].iloc[0]) if not c08_parity.empty else None
    c08_estrous_gated = float(c08_parity["estrous_21d_clock_prior"].iloc[0]) if not c08_parity.empty else None

    # All cows with estrous_prior > 0 on Jul 25
    open_cows_jul25 = lifecycle_df[
        (lifecycle_df["date"] == "2023-07-25") &
        (lifecycle_df["estrous_21d_clock_prior"] > 0.0)
    ][["cow", "repro_status", "estrous_21d_clock_prior", "dnb_flag"]].to_dict(orient="records")

    return {
        "generated_at": datetime.now().isoformat(),
        "site": "Arlington WI Dairy Research Station (43.30°N, -89.38°W)",
        "study_window": {"start": "2023-07-21", "end": "2023-08-04", "fetch_start": FETCH_START},
        "schema": {
            "exogenous_env_hourly": {
                "rows": len(hourly_df),
                "date_range": [str(hourly_df["date"].min()), str(hourly_df["date"].max())],
                "key_columns": [
                    "datetime_local", "date", "hour", "temp_c", "rh_pct", "wind_mps",
                    "solar_wm2", "vpd_kpa", "outdoor_thi", "thi_band",
                    "thi_above_68", "thi_above_70p5", "indoor_thi_est", "indoor_thi_lag5h",
                    "pm2_5", "pm10", "ozone", "us_aqi", "smoke_stress_flag",
                    "pm25_lag6h", "pm25_lag24h", "pm25_lag48h", "pm25_lag72h",
                    "pm25_rolling24h_mean", "barn_solar_load_wm2", "wind_cooling_idx",
                    "pressure_hpa", "pressure_delta_6h", "crepuscular_weight", "daylight_hours",
                    "env_heat_smoke_load_idx",
                ],
            },
            "exogenous_env_daily": {
                "rows": len(daily_df),
                "key_columns": list(daily_df.columns),
            },
            "cow_genetic_lifecycle_priors": {
                "rows": len(lifecycle_df),
                "cows": COWS,
                "dates": [d.strftime("%Y-%m-%d") for d in STUDY_DATES],
                "key_columns": list(lifecycle_df.columns),
            },
        },
        "sanity_checks": {
            "wildfire_smoke_jul24_25": {
                "pm25_max_ugm3": pm25_max_jul2425,
                "us_aqi_max": aqi_max_jul2425,
                "smoke_stress_flag_hours": int(smoke_event["smoke_stress_flag"].sum()) if not smoke_event.empty else 0,
                "note": "Real Jul 24-25 2023 Canadian wildfire smoke event: PM2.5 expected ~50-51 ug/m3",
            },
            "heat_wave_jul27": {
                "outdoor_thi_max": thi_max_jul27,
                "heat_wave_flag": heat_wave_jul27,
                "note": "Jul 27 known herd heat stress event (THI>=78 expected)",
            },
            "study_thi_summary": {
                "thi_days_above_68": thi_days_above_68,
                "thi_days_above_78_severe": thi_days_above_78,
                "total_study_days": 15,
            },
            "c08_lifecycle_jul25": {
                "dnb_flag": c08_dnb,
                "estrous_21d_clock_prior": c08_estrous_gated,
                "note": "C08 is DNB=1 → estrous_21d_clock_prior must be 0.0",
            },
            "c09_estrous_jul29": {
                "estrous_21d_clock_prior": c09_estrous_prior,
                "note": "C09 Jul 29 known estrus event — expect high prior (≥ 0.35)",
            },
            "open_cows_with_estrous_prior_jul25": open_cows_jul25,
        },
        "citations": {
            "thi": "Zimbelman et al. (2009) J. Dairy Sci. 92:2984-2994; NRC (1971)",
            "milk_loss": "St-Pierre et al. (2003) J. Dairy Sci. 86:1876-1885 (THI≥68 onset, $1.50/kg milk loss)",
            "smoke": "Beaupied et al. (2022) J. Dairy Sci. 105:7513-7525 (PM2.5 & rumination)",
            "wood_curve": "Wood (1967) Nature 216:164-165; CDCB Holstein lactation parameters",
            "hoof_prior": "CDCB herd analysis: parity-based hoof care frequency rates",
            "estrous_clock": "Boivin et al. (2020) J. Dairy Sci.; standard 21d bovine estrous cycle",
            "thi_onset": "Zimbelman et al. (2009): THI≥68 multiparous peak-lactation onset",
        },
    }


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true", help="Fetch API data only (needs internet access)")
    parser.add_argument("--process", action="store_true", help="Process fetched data only (no internet needed)")
    args = parser.parse_args()

    do_fetch = args.fetch or (not args.fetch and not args.process)
    do_process = args.process or (not args.fetch and not args.process)

    PROCESSED.mkdir(parents=True, exist_ok=True)

    if do_fetch:
        print("[exogenous] FETCH mode — calling Open-Meteo APIs...", flush=True)
        raw = fetch_all(RAW_FETCH_JSON)
        print(f"[exogenous] Raw data saved to {RAW_FETCH_JSON}", flush=True)
    
    if do_process:
        print("[exogenous] PROCESS mode — building features & priors...", flush=True)
        if not RAW_FETCH_JSON.exists():
            print(f"ERROR: {RAW_FETCH_JSON} not found. Run --fetch first.", file=sys.stderr)
            sys.exit(1)
        raw = json.loads(RAW_FETCH_JSON.read_text())

        # Build env hourly
        print("[exogenous] Building env hourly features...", flush=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            hourly_df = build_env_hourly(raw)
        hourly_path = PROCESSED / "exogenous_env_hourly.csv"
        hourly_df.to_csv(hourly_path, index=False)
        print(f"[exogenous] hourly CSV: {hourly_path} shape={hourly_df.shape}", flush=True)

        # Build env daily
        print("[exogenous] Building env daily aggregates...", flush=True)
        daily_df = build_env_daily(hourly_df)
        daily_path = PROCESSED / "exogenous_env_daily.csv"
        daily_df.to_csv(daily_path, index=False)
        print(f"[exogenous] daily CSV: {daily_path} shape={daily_df.shape}", flush=True)

        # Build forecast JSON
        print("[exogenous] Building 48h forecast JSON...", flush=True)
        fc_json = build_forecast_json(raw)
        fc_path = PROCESSED / "exogenous_forecast_48h.json"
        fc_path.write_text(json.dumps(fc_json, indent=2, default=str))
        print(f"[exogenous] forecast JSON: {fc_path} ({fc_path.stat().st_size} B)", flush=True)

        # Build lifecycle priors
        print("[exogenous] Building Holstein lifecycle & genetic priors...", flush=True)
        lifecycle_df = build_lifecycle_priors()
        lc_path = PROCESSED / "cow_genetic_lifecycle_priors.csv"
        lifecycle_df.to_csv(lc_path, index=False)
        print(f"[exogenous] lifecycle CSV: {lc_path} shape={lifecycle_df.shape}", flush=True)

        # Build summary
        print("[exogenous] Building summary JSON...", flush=True)
        summary = build_summary(hourly_df, daily_df, lifecycle_df, fc_json)
        summary_path = PROCESSED / "exogenous_priors_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, default=str))
        print(f"[exogenous] summary JSON: {summary_path}", flush=True)

        # --- Sanity printout ---
        print("\n=== SANITY CHECK PRINTOUT ===", flush=True)
        checks = summary["sanity_checks"]
        
        # Smoke event
        sc = checks["wildfire_smoke_jul24_25"]
        print(f"Wildfire smoke Jul 24-25: PM2.5_max={sc['pm25_max_ugm3']:.1f} ug/m3, "
              f"AQI_max={sc['us_aqi_max']}, stress_hours={sc['smoke_stress_flag_hours']}", flush=True)
        
        # Heat wave
        hw = checks["heat_wave_jul27"]
        print(f"Jul 27 heat: THI_max={hw['outdoor_thi_max']}, heat_wave_flag={hw['heat_wave_flag']}", flush=True)
        
        # Study THI
        st = checks["study_thi_summary"]
        print(f"Study period: {st['thi_days_above_68']}/15 days THI>=68, "
              f"{st['thi_days_above_78_severe']}/15 days THI>=78 severe", flush=True)
        
        # C08 lifecycle
        c8 = checks["c08_lifecycle_jul25"]
        print(f"C08 Jul-25: dnb_flag={c8['dnb_flag']}, estrous_prior={c8['estrous_21d_clock_prior']} (must=0.0)", flush=True)
        
        # C09 estrous
        c9 = checks["c09_estrous_jul29"]
        print(f"C09 Jul-29: estrous_prior={c9['estrous_21d_clock_prior']} (expect>=0.35)", flush=True)
        
        # Wood curve spot check
        print("\nWood curve spot checks:", flush=True)
        for cow in ["C01", "C08", "C09"]:
            lrow = lifecycle_df[(lifecycle_df["cow"] == cow) & (lifecycle_df["date"] == "2023-07-25")]
            if not lrow.empty:
                r = lrow.iloc[0]
                print(f"  {cow}: parity={r['lactation_parity_est']}, DIM={r['dim_causal']:.0f}, "
                      f"wood_norm={r['wood_expected_norm_yield']:.3f}, "
                      f"hoof_prior={r['parity_hoof_prior']:.2f}, "
                      f"thi_onset={r['thi_onset_prior']}, "
                      f"estrous={r['estrous_21d_clock_prior']:.3f}", flush=True)
        
        # Lifecycle priors C11-C16
        print("\nUncollared cow priors (Jul 25):", flush=True)
        uncol = lifecycle_df[(lifecycle_df["cow"].isin([f"C{i:02d}" for i in range(11, 17)])) &
                              (lifecycle_df["date"] == "2023-07-25")]
        for _, r in uncol.iterrows():
            print(f"  {r['cow']}: parity={r['lactation_parity_est']}, "
                  f"repro={r['repro_status']}, dnb={r['dnb_flag']}, "
                  f"estrous={r['estrous_21d_clock_prior']:.3f}", flush=True)

        print("\n[exogenous] ALL DONE ✓", flush=True)
        print(f"  exogenous_env_hourly.csv  : {hourly_df.shape}", flush=True)
        print(f"  exogenous_env_daily.csv   : {daily_df.shape}", flush=True)
        print(f"  exogenous_forecast_48h.json: {len(fc_json['forecast_hours'])} hours", flush=True)
        print(f"  cow_genetic_lifecycle_priors.csv: {lifecycle_df.shape}", flush=True)
        print(f"  exogenous_priors_summary.json: OK", flush=True)


if __name__ == "__main__":
    main()
