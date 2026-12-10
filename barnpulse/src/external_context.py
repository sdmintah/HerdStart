"""External public data integration for BarnPulse / Morning Herd Check v2.

Combines:
1. Open-Meteo Archive API (2023-07-19 to 2023-08-06, Arlington, WI dairy research station
   coordinates 43.30 N, -89.38 W) + Open-Meteo Live 48h Forecast API.
2. Causal outdoor-to-indoor barn THI estimation validated against MmCows indoor barn THI.
3. Peer-reviewed dairy science literature benchmarks (Zimbelman et al. 2009,
   St-Pierre et al. 2003, Cook et al. 2004), USDA NASS/AMS milk pricing, and commercial
   sensor hardware CapEx / annualized per-cow economics across herd sizes (100, 300, 1000).
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

ARLINGTON_LAT = 43.30
ARLINGTON_LON = -89.38
TZ = "America/Chicago"

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HOURLY_VARS = "temperature_2m,relative_humidity_2m,wind_speed_10m,shortwave_radiation"

CWT_TO_KG = 45.359237


def compute_thi(temp_c: pd.Series | np.ndarray | float,
                rh_pct: pd.Series | np.ndarray | float) -> pd.Series | np.ndarray | float:
    """Standard NRC (1971) / Zimbelman et al. (2009) Temperature-Humidity Index from C and % RH."""
    t_f = 1.8 * temp_c + 32.0
    return t_f - (0.55 - 0.0055 * rh_pct) * (t_f - 58.0)


def classify_thi_band(thi: float) -> str:
    if pd.isna(thi):
        return "unknown"
    if thi < 68.0:
        return "thermoneutral"
    if thi < 72.0:
        return "mild"
    if thi < 79.0:
        return "moderate"
    return "severe"


def _query_open_meteo(url: str, params: dict[str, Any], timeout: int = 20) -> pd.DataFrame:
    resp = requests.get(url, params=params, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    hourly = payload["hourly"]
    df = pd.DataFrame({
        "time_str": hourly["time"],
        "outdoor_temp_c": pd.to_numeric(hourly["temperature_2m"], errors="coerce"),
        "outdoor_rh_pct": pd.to_numeric(hourly["relative_humidity_2m"], errors="coerce"),
        "wind_speed_10m_ms": pd.to_numeric(hourly["wind_speed_10m"], errors="coerce"),
        "shortwave_radiation_wm2": pd.to_numeric(hourly["shortwave_radiation"], errors="coerce"),
    })
    df["time"] = pd.to_datetime(df["time_str"]).dt.tz_localize(TZ, ambiguous="infer")
    df["outdoor_thi"] = compute_thi(df["outdoor_temp_c"], df["outdoor_rh_pct"])
    return df


def fetch_open_meteo_archive(start_date: str = "2023-07-19",
                             end_date: str = "2023-08-06") -> pd.DataFrame:
    """Fetch hourly historical reanalysis from Open-Meteo Archive for Arlington, WI."""
    params = {
        "latitude": ARLINGTON_LAT,
        "longitude": ARLINGTON_LON,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": HOURLY_VARS,
        "wind_speed_unit": "ms",
        "timezone": TZ,
    }
    df = _query_open_meteo(ARCHIVE_URL, params=params)
    df["source_mode"] = "historical_archive"
    return df


def fetch_open_meteo_forecast_48h(forecast_days: int = 3) -> pd.DataFrame:
    """Fetch live 48-72h hourly forecast from Open-Meteo for Arlington, WI."""
    params = {
        "latitude": ARLINGTON_LAT,
        "longitude": ARLINGTON_LON,
        "hourly": HOURLY_VARS,
        "wind_speed_unit": "ms",
        "timezone": TZ,
        "forecast_days": forecast_days,
    }
    df = _query_open_meteo(FORECAST_URL, params=params)
    now_local = pd.Timestamp.now(tz=TZ).floor("h")
    df = df[(df["time"] >= now_local) & (df["time"] < now_local + pd.Timedelta(hours=48))].copy()
    if len(df) == 0:
        df = _query_open_meteo(FORECAST_URL, params=params).iloc[:48].copy()
    df["source_mode"] = "live_forecast"
    return df


def load_indoor_thi_hourly(thi_csv_path: Path) -> pd.DataFrame:
    """Load MmCows indoor barn THI and aggregate to local CDT 1-hour bins."""
    raw = pd.read_csv(thi_csv_path)
    raw["time"] = (
        pd.to_datetime(raw["timestamp"], unit="s", utc=True)
        .dt.tz_convert(TZ)
        .dt.floor("h")
    )
    hourly = (
        raw.groupby("time", as_index=False)
        .agg(
            indoor_temp_c=("temperature_F", "mean"),  # MmCows column named temperature_F holds deg C
            indoor_rh_pct=("humidity_per", "mean"),
            indoor_thi_actual=("THI", "mean"),
        )
    )
    return hourly


def build_weather_archive_and_forecast(
    thi_csv_path: Path,
    cached_csv_path: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build combined hourly Open-Meteo archive + indoor calibration + live 48h forecast table."""
    archive = fetch_open_meteo_archive()
    try:
        forecast = fetch_open_meteo_forecast_48h()
        live_status = "ok"
    except Exception as exc:
        live_status = f"fallback_cached ({exc})"
        if cached_csv_path and cached_csv_path.exists():
            prev = pd.read_csv(cached_csv_path)
            forecast = prev[prev["source_mode"] == "live_forecast"].copy()
            forecast["time"] = pd.to_datetime(forecast["time"]).dt.tz_localize(TZ)
        else:
            forecast = pd.DataFrame(columns=archive.columns)

    indoor = load_indoor_thi_hourly(thi_csv_path)
    arch = archive.merge(indoor, on="time", how="left")
    arch["date"] = arch["time"].dt.date.astype(str)
    arch["hour"] = arch["time"].dt.hour.astype(int)

    # Strictly causal hour-of-day indoor-minus-outdoor THI offset:
    # For date d and hour h, use only historical hours on dates < d where indoor THI was observed.
    arch = arch.sort_values("time").reset_index(drop=True)
    arch["thi_delta_actual"] = arch["indoor_thi_actual"] - arch["outdoor_thi"]
    causal_offset = np.zeros(len(arch), dtype=float)
    global_running: dict[int, list[float]] = {h: [] for h in range(24)}
    for dt_str, grp_idx in arch.groupby("date", sort=True).groups.items():
        idx_list = sorted(grp_idx)
        for idx in idx_list:
            h = int(arch.at[idx, "hour"])
            hist = global_running[h]
            if len(hist) >= 1:
                causal_offset[idx] = float(np.mean(hist))
            else:
                all_hist = [v for vals in global_running.values() for v in vals]
                causal_offset[idx] = float(np.mean(all_hist)) if all_hist else 0.0
        for idx in idx_list:
            h = int(arch.at[idx, "hour"])
            d_val = arch.at[idx, "thi_delta_actual"]
            if pd.notna(d_val):
                global_running[h].append(float(d_val))

    arch["causal_barn_offset_thi"] = np.round(causal_offset, 3)
    arch["indoor_thi_est"] = arch["outdoor_thi"] + arch["causal_barn_offset_thi"]

    # Full-study learned diurnal offset (used only for live future forecast mode)
    learned_hourly_offset = (
        arch.dropna(subset=["thi_delta_actual"])
        .groupby("hour")["thi_delta_actual"]
        .mean()
        .to_dict()
    )

    if len(forecast) > 0:
        fc = forecast.copy()
        fc["date"] = fc["time"].dt.date.astype(str)
        fc["hour"] = fc["time"].dt.hour.astype(int)
        fc["indoor_temp_c"] = np.nan
        fc["indoor_rh_pct"] = np.nan
        fc["indoor_thi_actual"] = np.nan
        fc["thi_delta_actual"] = np.nan
        fc["causal_barn_offset_thi"] = fc["hour"].map(
            lambda h: round(float(learned_hourly_offset.get(h, 1.1)), 3)
        )
        fc["indoor_thi_est"] = fc["outdoor_thi"] + fc["causal_barn_offset_thi"]
        combined = pd.concat([arch, fc[arch.columns]], ignore_index=True)
    else:
        combined = arch

    combined["heat_load_band"] = combined["indoor_thi_est"].map(classify_thi_band)
    combined["time_iso"] = combined["time"].dt.strftime("%Y-%m-%d %H:%M")

    # Validation metrics on overlapping study hours
    ov = arch.dropna(subset=["indoor_thi_actual"]).copy()
    valid_causal = ov[ov["date"] >= "2023-07-22"]
    validation = {
        "matched_hours": int(len(ov)),
        "outdoor_vs_indoor_pearson_r": round(float(ov["outdoor_thi"].corr(ov["indoor_thi_actual"])), 4),
        "raw_outdoor_mae_thi": round(float((ov["outdoor_thi"] - ov["indoor_thi_actual"]).abs().mean()), 3),
        "mean_indoor_minus_outdoor_thi": round(float((ov["indoor_thi_actual"] - ov["outdoor_thi"]).mean()), 3),
        "overnight_00_05_mean_offset_thi": round(
            float(ov[ov["hour"].between(0, 5)]["thi_delta_actual"].mean()), 3
        ),
        "evening_18_23_mean_offset_thi": round(
            float(ov[ov["hour"].between(18, 23)]["thi_delta_actual"].mean()), 3
        ),
        "causal_offset_mae_thi_jul22_aug04": round(
            float((valid_causal["indoor_thi_est"] - valid_causal["indoor_thi_actual"]).abs().mean()), 3
        ),
        "causal_offset_rmse_thi_jul22_aug04": round(
            float(np.sqrt(((valid_causal["indoor_thi_est"] - valid_causal["indoor_thi_actual"]) ** 2).mean())), 3
        ),
        "live_forecast_fetch_status": live_status,
        "live_forecast_generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    return combined, validation


def _summarize_48h_window(win: pd.DataFrame) -> dict[str, Any]:
    if len(win) == 0:
        return {}
    thi_est = win["indoor_thi_est"]
    overnight = win[win["hour"].between(0, 5)]["indoor_thi_est"]
    mean_thi = float(thi_est.mean())
    hrs_ge_68 = int((thi_est >= 68.0).sum())
    hrs_ge_72 = int((thi_est >= 72.0).sum())
    hrs_ge_79 = int((thi_est >= 79.0).sum())
    # Literature-grounded expected daily milk impact (Zimbelman et al., 2009):
    # Onset at THI >= 68 (~0.21 kg/cow/day per unit above 68, anchored at ~2.2 kg/d when >=17 h/d above 68)
    excess_thi = float(np.maximum(thi_est - 68.0, 0.0).mean())
    est_milk_loss = round(min(4.5, 0.21 * excess_thi + (0.6 if hrs_ge_68 >= 34 else 0.0)), 2)
    overnight_min = float(overnight.min()) if len(overnight) else float(thi_est.min())
    return {
        "window_start": str(win["time_iso"].iloc[0]),
        "window_end": str(win["time_iso"].iloc[-1]),
        "hours_count": int(len(win)),
        "outdoor_thi_max": round(float(win["outdoor_thi"].max()), 2),
        "outdoor_thi_mean": round(float(win["outdoor_thi"].mean()), 2),
        "indoor_thi_est_max": round(float(thi_est.max()), 2),
        "indoor_thi_est_mean": round(mean_thi, 2),
        "indoor_thi_est_overnight_min": round(overnight_min, 2),
        "hours_thi_ge_68": hrs_ge_68,
        "hours_thi_ge_72": hrs_ge_72,
        "hours_thi_ge_79": hrs_ge_79,
        "peak_band": classify_thi_band(float(thi_est.max())),
        "overnight_recovery_risk": bool(overnight_min >= 68.0 or hrs_ge_72 >= 16),
        "lit_est_milk_loss_kg_per_cow_day": est_milk_loss,
    }


def compute_study_and_live_48h_outlooks(weather_df: pd.DataFrame) -> dict[str, Any]:
    """For every morning herd-check date (Jul 22 - Aug 03), compute a 48h-ahead weather outlook."""
    outlooks: dict[str, Any] = {}
    arch = weather_df[weather_df["source_mode"] == "historical_archive"].copy()
    study_dates = pd.date_range("2023-07-22", "2023-08-03", freq="D").strftime("%Y-%m-%d")
    for d in study_dates:
        t0 = pd.Timestamp(f"{d} 05:00", tz=TZ)
        t1 = t0 + pd.Timedelta(hours=48)
        win = arch[(arch["time"] >= t0) & (arch["time"] < t1)]
        outlooks[d] = _summarize_48h_window(win)

    live = weather_df[weather_df["source_mode"] == "live_forecast"].copy()
    if len(live) > 0:
        outlooks["LIVE_48H"] = _summarize_48h_window(live)
    return outlooks


def build_hardware_economics() -> dict[str, Any]:
    """Commercial dairy sensor CapEx & annualized per-cow economics across herd sizes."""
    components = {
        "parlor_milk_meter": {
            "label": "Existing Parlor Milk Meter (Incremental $0)",
            "barn_fixed_capex_usd": 0.0,
            "per_cow_capex_usd": 0.0,
            "useful_life_yr": 10.0,
            "annual_saas_per_barn_usd": 0.0,
            "annual_saas_per_cow_usd": 0.0,
            "notes": "Assumes inline parlor milk weights already logged; greenfield meter retrofit ~$1,200/stall.",
        },
        "barn_thi_logger": {
            "label": "$50 Barn THI Logger",
            "barn_fixed_capex_usd": 50.0,
            "per_cow_capex_usd": 0.0,
            "useful_life_yr": 5.0,
            "annual_saas_per_barn_usd": 0.0,
            "annual_saas_per_cow_usd": 0.0,
            "notes": "One $50 logger per pen/100 cows (~$50 at 100 cows, $150 at 300, $500 at 1000).",
        },
        "ankle_tag": {
            "label": "Ankle Activity / Lying Tag",
            "barn_fixed_capex_usd": 2000.0,
            "per_cow_capex_usd": 110.0,
            "useful_life_yr": 5.0,
            "annual_saas_per_barn_usd": 0.0,
            "annual_saas_per_cow_usd": 8.0,
            "notes": "Commercial leg pedometer/accelerometer (~$110/cow + barn reader, 5-yr life + $8/cow/yr SaaS).",
        },
        "neck_imu_uwb_collar": {
            "label": "Neck IMU / UWB Location Collar",
            "barn_fixed_capex_usd": 3500.0,
            "per_cow_capex_usd": 155.0,
            "useful_life_yr": 5.0,
            "annual_saas_per_barn_usd": 0.0,
            "annual_saas_per_cow_usd": 18.0,
            "notes": "Activity/rumination/locating collar (~$155/cow + gateways, 5-yr life + $18/cow/yr SaaS).",
        },
        "cbt_bolus": {
            "label": "Core Body Temp (CBT) Rumen Bolus",
            "barn_fixed_capex_usd": 3000.0,
            "per_cow_capex_usd": 135.0,
            "useful_life_yr": 3.5,
            "annual_saas_per_barn_usd": 0.0,
            "annual_saas_per_cow_usd": 15.0,
            "notes": "Internal temperature bolus (~$135/cow, ~3.5-yr battery/cow life + receiver + $15/cow/yr SaaS).",
        },
        "barn_camera_system": {
            "label": "4-Camera Overhead Barn Vision System",
            "barn_fixed_capex_usd": 10000.0,
            "per_cow_capex_usd": 0.0,
            "useful_life_yr": 5.0,
            "annual_saas_per_barn_usd": 1200.0,
            "annual_saas_per_cow_usd": 1.5,
            "notes": "Per-pen fixed PoE camera + edge inference box (~$10k base + $5.5k/extra 150-cow pen), zero cow tags.",
        },
    }

    kits = {
        "milk_only": ["parlor_milk_meter"],
        "camera_only_0725": ["barn_camera_system"],
        "milk_thi": ["parlor_milk_meter", "barn_thi_logger"],
        "milk_thi_ankle": ["parlor_milk_meter", "barn_thi_logger", "ankle_tag"],
        "milk_thi_ankle_uwb": ["parlor_milk_meter", "barn_thi_logger", "ankle_tag", "neck_imu_uwb_collar"],
        "milk_thi_ankle_uwb_cbt": ["parlor_milk_meter", "barn_thi_logger", "ankle_tag", "neck_imu_uwb_collar", "cbt_bolus"],
        "full_rig": ["parlor_milk_meter", "barn_thi_logger", "ankle_tag", "neck_imu_uwb_collar", "cbt_bolus", "barn_camera_system"],
    }

    herd_sizes = [100, 300, 1000]
    kit_costs_by_herd: dict[str, dict[str, Any]] = {}
    for kit_id, comp_list in kits.items():
        by_n: dict[str, Any] = {}
        for n in herd_sizes:
            n_pens = max(1, int(np.ceil(n / 150.0)))
            capex = 0.0
            annual = 0.0
            for comp_name in comp_list:
                c = components[comp_name]
                if comp_name == "barn_thi_logger":
                    fixed = 50.0 * max(1, int(np.ceil(n / 100.0)))
                elif comp_name == "barn_camera_system":
                    fixed = 10000.0 + max(0, n_pens - 1) * 5500.0
                else:
                    fixed = c["barn_fixed_capex_usd"] * (1.0 + 0.35 * max(0, n_pens - 1))
                cow_capex = c["per_cow_capex_usd"] * n
                tot_c = fixed + cow_capex
                capex += tot_c
                annual += tot_c / c["useful_life_yr"] + c["annual_saas_per_barn_usd"] * n_pens + c["annual_saas_per_cow_usd"] * n
            by_n[str(n)] = {
                "herd_size": n,
                "total_capex_usd": round(capex, 0),
                "capex_per_cow_usd": round(capex / n, 2),
                "annualized_total_usd": round(annual, 0),
                "annualized_per_cow_yr_usd": round(annual / n, 2),
            }
        kit_costs_by_herd[kit_id] = {
            "components": comp_list,
            "by_herd_size": by_n,
        }

    return {
        "components": components,
        "kits": kit_costs_by_herd,
    }


def build_external_weather_econ_payload(
    weather_df: pd.DataFrame,
    weather_validation: dict[str, Any],
) -> dict[str, Any]:
    """Assemble full external public data + literature + USDA economics JSON payload."""
    outlooks = compute_study_and_live_48h_outlooks(weather_df)
    hardware = build_hardware_economics()
    return {
        "metadata": {
            "location_name": "Arlington Agricultural Research Station Dairy (WI)",
            "latitude": ARLINGTON_LAT,
            "longitude": ARLINGTON_LON,
            "timezone": TZ,
            "thi_formula": "NRC (1971) / Zimbelman et al. (2009): (1.8*T_c + 32) - (0.55 - 0.0055*RH)*(1.8*T_c - 26)",
            "archive_window": ["2023-07-19", "2023-08-06"],
            "study_window": ["2023-07-22", "2023-08-03"],
        },
        "weather_validation": weather_validation,
        "study_date_48h_outlooks": outlooks,
        "literature_benchmarks": {
            "zimbelman_2009": {
                "citation": "Zimbelman, R. B., Rhoads, R. P., Rhoads, M. L., Duff, G. C., Baumgard, L. H., & Collier, R. J. (2009). A re-evaluation of the impact of temperature humidity index (THI) and black globe humidity index (BGHI) on milk production in high producing dairy cows. J. Dairy Sci. 92(Suppl. 1):347.",
                "thi_onset_threshold": 68.0,
                "legacy_thi_threshold": 72.0,
                "high_producer_cutoff_kg_day": 35.0,
                "mean_milk_loss_kg_day_sustained_thi68": 2.2,
                "marginal_milk_loss_kg_per_thi_unit_above_68": 0.21,
                "note": "High-producing cows (>35 kg/d) experience physiological heat load and yield decline starting at THI >= 68 rather than legacy 72.",
            },
            "st_pierre_2003": {
                "citation": "St-Pierre, N. R., Cobanov, B., & Schnitkey, G. (2003). Economic losses from heat stress by US livestock industries. J. Dairy Sci., 86(Suppl. 1), E52-E77.",
                "us_dairy_annual_loss_usd_millions": [897, 1500],
                "us_livestock_total_loss_usd_millions": [1690, 2360],
                "thi_severity_bands": {
                    "thermoneutral": {"max_exclusive": 68.0},
                    "mild": {"min_inclusive": 68.0, "max_exclusive": 72.0},
                    "moderate": {"min_inclusive": 72.0, "max_exclusive": 79.0},
                    "severe": {"min_inclusive": 79.0},
                },
            },
            "cook_2004": {
                "citation": "Cook, N. B., Bennett, T. B., & Nordlund, K. V. (2004). Effect of free stall surface on daily activity patterns in dairy cows with relevance to lameness prevalence. J. Dairy Sci., 87(9), 2912-2922.",
                "healthy_lying_hours_per_day": [10.0, 12.0],
                "healthy_lying_min_per_day": [600.0, 720.0],
                "excess_stall_standing_hours_mattress_vs_sand": {
                    "non_lame": 0.73,
                    "slightly_lame": 2.32,
                    "moderately_lame": 4.31,
                },
                "note": "Elevated standing time in free stalls (perching/stall-standing) paired with disrupted lying bouts is a primary behavioral indicator of hoof/stall discomfort.",
            },
        },
        "usda_economics": {
            "sources": [
                "USDA NASS Agricultural Prices: US All-Milk annual average $21.18/cwt (2025), $22.61/cwt (2024).",
                "USDA AMS Federal Milk Order Class III (3.5% BF): Jul 2023 $13.77/cwt ($0.304/kg), 2024-2025 range $15.17-$23.34/cwt.",
            ],
            "cwt_to_kg": CWT_TO_KG,
            "all_milk_2025_usd_per_cwt": 21.18,
            "all_milk_2025_usd_per_kg": round(21.18 / CWT_TO_KG, 4),
            "all_milk_2024_usd_per_cwt": 22.61,
            "all_milk_2024_usd_per_kg": round(22.61 / CWT_TO_KG, 4),
            "class_iii_jul2023_usd_per_cwt": 13.77,
            "class_iii_jul2023_usd_per_kg": round(13.77 / CWT_TO_KG, 4),
            "default_milk_price_usd_per_kg": round(21.18 / CWT_TO_KG, 4),
            "labor_and_routing_assumptions": {
                "labor_cost_usd_per_hr": 22.0,
                "labor_cost_usd_per_min": round(22.0 / 60.0, 3),
                "parlor_check_min_per_cow": 1.5,
                "pen_walk_min_per_cow": 4.0,
                "milk_days_per_year_lactating": 305,
            },
        },
        "hardware_economics": hardware,
    }


def run_external_pipeline(
    thi_csv_path: Path,
    app_data_dir: Path,
    processed_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch Open-Meteo data (needs internet), calibrate causal indoor THI, and export CSV + JSON."""
    app_data_dir.mkdir(parents=True, exist_ok=True)
    csv_out = app_data_dir / "weather_hourly_archive_and_forecast.csv"
    json_out = app_data_dir / "external_weather_econ.json"

    weather_df, validation = build_weather_archive_and_forecast(
        thi_csv_path=thi_csv_path,
        cached_csv_path=csv_out,
    )
    export_cols = [
        "time_iso", "date", "hour", "source_mode",
        "outdoor_temp_c", "outdoor_rh_pct", "wind_speed_10m_ms", "shortwave_radiation_wm2",
        "outdoor_thi", "indoor_thi_actual", "causal_barn_offset_thi", "indoor_thi_est",
        "heat_load_band",
    ]
    weather_df[export_cols].rename(columns={"time_iso": "time"}).to_csv(csv_out, index=False)

    payload = build_external_weather_econ_payload(weather_df, validation)
    with open(json_out, "w") as fh:
        json.dump(payload, fh, indent=2)

    if processed_dir is not None:
        processed_dir.mkdir(parents=True, exist_ok=True)
        weather_df[export_cols].rename(columns={"time_iso": "time"}).to_csv(
            processed_dir / "weather_hourly_archive_and_forecast.csv", index=False
        )
        with open(processed_dir / "external_weather_econ.json", "w") as fh:
            json.dump(payload, fh, indent=2)

    return weather_df, payload
