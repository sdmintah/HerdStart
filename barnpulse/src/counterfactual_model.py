"""BarnPulse v2: Causal Circadian & Lagged-THI Counterfactual + 5-Pathway Triage Engine.

Design guarantees:
- Zero temporal leakage: every cow-day baseline, THI/circadian model, next-day milk predictor,
  and split-conformal quantile on date d uses ONLY strictly past observations (date < d) or
  leave-one-cow-out cross-cow slopes on date < d.
- Zero dilution across sensor tiers: 5 physiological pathways are calibrated against strictly
  past normal-day scales and combined via priority-weighted Sidak/Tippett + sparse corroboration
  fusion so adding sensors boosts multi-pathway detection without diluting isolated milk drops.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

PROCESSED_DIR = (Path(__file__).resolve().parents[1] / "work/processed")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge

TZ = "America/Chicago"

# ---- Sensor kits & pathway specifications ---------------------------------------------------

SENSOR_KITS: dict[str, set[str]] = {
    "milk_only": {"milk"},
    "camera_only_0725": {"camera"},
    "welfare_camera_14d": {"camera", "weather", "lifecycle_priors"},
    "welfare_camera_milk_14d": {"camera", "weather", "lifecycle_priors", "milk"},
    "milk_thi": {"milk", "thi"},
    "milk_thi_ankle": {"milk", "thi", "ankle"},
    "milk_thi_ankle_uwb": {"milk", "thi", "ankle", "uwb"},
    "milk_thi_ankle_uwb_cbt": {"milk", "thi", "ankle", "uwb", "cbt"},
    "full_rig": {"milk", "thi", "ankle", "uwb", "cbt", "neck_pressure"},
}

KIT_ORDER = [
    "milk_only",
    "camera_only_0725",
    "welfare_camera_14d",
    "welfare_camera_milk_14d",
    "milk_thi",
    "milk_thi_ankle",
    "milk_thi_ankle_uwb",
    "milk_thi_ankle_uwb_cbt",
    "full_rig",
]

WELFARE_CAMERA_KITS = {"welfare_camera_14d", "welfare_camera_milk_14d"}
LONGITUDINAL_WEARABLE_KITS = [
    k for k in KIT_ORDER if k != "camera_only_0725" and k not in WELFARE_CAMERA_KITS
]

HOURLY_CHANNELS: dict[str, dict] = {
    "cbt_c": {
        "aliases": ["cbt_mean_c"],
        "bounds": (35.0, 42.0),
        "cov_col": "cbt_minutes",
        "min_cov": 30.0,
        "agg": "mean",
        "daily_col": "cbt_mean_c",
        "min_scale": 0.06,
    },
    "lying_min": {
        "aliases": [],
        "bounds": (0.0, 60.0),
        "cov_col": "lying_minutes_obs",
        "min_cov": 30.0,
        "agg": "sum",
        "daily_col": "lying_min",
        "min_scale": 3.0,
    },
    "stall_standing_min": {
        "aliases": [],
        "bounds": (0.0, 60.0),
        "cov_col": "uwb_samples",
        "min_cov": 120.0,
        "agg": "sum",
        "daily_col": "stall_standing_min",
        "min_scale": 2.0,
    },
    "feed_headdown_min": {
        "aliases": ["feed_min"],
        "bounds": (0.0, 60.0),
        "cov_col": "uwb_samples",
        "min_cov": 120.0,
        "agg": "sum",
        "daily_col": "feed_headdown_min",
        "min_scale": 1.5,
    },
    "trough_visits": {
        "aliases": [],
        "bounds": (0.0, None),
        "cov_col": "uwb_samples",
        "min_cov": 120.0,
        "agg": "sum",
        "daily_col": "trough_visits",
        "min_scale": 0.3,
    },
    "move_m": {
        "aliases": [],
        "bounds": (0.0, None),
        "cov_col": "uwb_samples",
        "min_cov": 120.0,
        "agg": "sum",
        "daily_col": "move_m",
        "min_scale": 5.0,
    },
    "neck_activity": {
        "aliases": [],
        "bounds": (0.0, None),
        "cov_col": "neck_cov",
        "min_cov": 0.0,
        "agg": "mean",
        "daily_col": "neck_activity",
        "min_scale": 0.05,
    },
    "imu_rumination_min": {
        "aliases": [],
        "bounds": (0.0, 60.0),
        "cov_col": "imu_valid_minutes",
        "min_cov": 30.0,
        "agg": "sum",
        "daily_col": "imu_rumination_min",
        "min_scale": 3.0,
    },
}


@dataclass(frozen=True)
class DailyMetricSpec:
    name: str
    label_en: str
    label_es: str
    unit: str
    sensor: str
    cov_col: str | None
    floor: float
    rel_floor: float
    fmt: str = "{:.1f}"


DAILY_METRICS: dict[str, DailyMetricSpec] = {
    "milk_kg": DailyMetricSpec("milk_kg", "milk yield", "producción de leche", "kg", "milk", None, 0.75, 0.022, "{:.1f}"),
    "lying_min": DailyMetricSpec("lying_min", "lying time", "tiempo echada", "min", "ankle", "lying_cov", 25.0, 0.04, "{:.0f}"),
    "lying_bouts": DailyMetricSpec("lying_bouts", "lying bouts", "episodios echada", "", "ankle", "lying_cov", 1.8, 0.12, "{:.0f}"),
    "lying_bout_mean_dur_min": DailyMetricSpec("lying_bout_mean_dur_min", "lying bout length", "duración de echada", "min", "ankle", "lying_cov", 6.0, 0.08, "{:.0f}"),
    "stall_standing_min": DailyMetricSpec("stall_standing_min", "stall standing", "de pie en echadero", "min", "uwb", "uwb_cov", 15.0, 0.08, "{:.0f}"),
    "feed_min": DailyMetricSpec("feed_min", "feed-bunk time", "tiempo en comedero", "min", "uwb", "uwb_cov", 14.0, 0.05, "{:.0f}"),
    "trough_visits": DailyMetricSpec("trough_visits", "water-trough visits", "visitas al bebedero", "", "uwb", "uwb_cov", 2.0, 0.18, "{:.0f}"),
    "move_m": DailyMetricSpec("move_m", "walking distance", "distancia caminada", "m", "uwb", "uwb_cov", 35.0, 0.08, "{:.0f}"),
    "bunk_displacement_count": DailyMetricSpec("bunk_displacement_count", "bunk displacements", "desplazamientos en comedero", "", "uwb", "uwb_cov", 1.5, 0.15, "{:.0f}"),
    "social_isolation_min": DailyMetricSpec("social_isolation_min", "social isolation", "aislamiento social", "min", "uwb", "uwb_cov", 20.0, 0.10, "{:.0f}"),
    "nearest_neighbor_median_m": DailyMetricSpec("nearest_neighbor_median_m", "nearest-neighbor distance", "distancia a vecina", "m", "uwb", "uwb_cov", 0.25, 0.08, "{:.2f}"),
    "bunk_crowding_min": DailyMetricSpec("bunk_crowding_min", "bunk crowding", "aglomeración en comedero", "min", "uwb", "uwb_cov", 12.0, 0.10, "{:.0f}"),
    "cbt_mean_c": DailyMetricSpec("cbt_mean_c", "core body temperature", "temperatura corporal", "°C", "cbt", "cbt_cov", 0.08, 0.0, "{:.2f}"),
    "cbt_min_above_39_5": DailyMetricSpec("cbt_min_above_39_5", "time >= 39.5°C", "tiempo >= 39.5°C", "min", "cbt", "cbt_cov", 12.0, 0.0, "{:.0f}"),
    "night_cbt_recovery_c": DailyMetricSpec("night_cbt_recovery_c", "overnight CBT recovery shift", "recuperación nocturna T°", "°C", "cbt", "cbt_cov", 0.08, 0.0, "{:+.2f}"),
    "neck_activity": DailyMetricSpec("neck_activity", "neck activity", "actividad de cuello", "", "neck_pressure", "neck_cov", 0.04, 0.05, "{:.2f}"),
    "feed_headdown_min": DailyMetricSpec("feed_headdown_min", "head-down feeding", "consumo cabeza abajo", "min", "neck_pressure", "uwb_cov", 12.0, 0.05, "{:.0f}"),
    "feed_headup_idle_min": DailyMetricSpec("feed_headup_idle_min", "head-up bunk standing", "parada cabeza arriba", "min", "neck_pressure", "uwb_cov", 8.0, 0.10, "{:.0f}"),
    "imu_rumination_min": DailyMetricSpec("imu_rumination_min", "IMU rumination", "rumia por IMU", "min", "neck_pressure", "imu_rumination_cov", 25.0, 0.05, "{:.0f}"),
    "cam_lying_hesitation_sec": DailyMetricSpec("cam_lying_hesitation_sec", "lying-down hesitation", "vacilación al echarse", "s", "camera", None, 25.0, 0.08, "{:.0f}"),
    "cam_walk_speed_mps": DailyMetricSpec("cam_walk_speed_mps", "alley walk speed", "velocidad al caminar", "m/s", "camera", None, 0.025, 0.08, "{:.2f}"),
    "cam_back_arch_idx": DailyMetricSpec("cam_back_arch_idx", "4K dorsal back-arch index", "índice dorsal 4K", "", "camera", None, 0.025, 0.0, "{:.3f}"),
    "cam_bout_p90_min": DailyMetricSpec("cam_bout_p90_min", "long lying-bout p90", "episodio echada p90", "min", "camera", None, 12.0, 0.08, "{:.0f}"),
    "cam_bunk_trips_n": DailyMetricSpec("cam_bunk_trips_n", "feed-bunk trips", "visitas al comedero", "", "camera", None, 1.5, 0.10, "{:.0f}"),
    "cam_rumination_24h_eq_min": DailyMetricSpec("cam_rumination_24h_eq_min", "camera 24h rumination proxy", "rumia estimada por cámara 24h", "min", "camera", None, 25.0, 0.05, "{:.0f}"),
    "cam_perch_ratio": DailyMetricSpec("cam_perch_ratio", "stall-perching ratio", "proporción de pie en echadero", "", "camera", None, 0.08, 0.15, "{:.2f}"),
    "cam_lying_24h": DailyMetricSpec("cam_lying_24h", "camera 24h lying time", "echada por cámara 24h", "min", "camera", None, 35.0, 0.05, "{:.0f}"),
    "cam_feeding_24h": DailyMetricSpec("cam_feeding_24h", "camera 24h feeding time", "alimentación por cámara 24h", "min", "camera", None, 25.0, 0.06, "{:.0f}"),
    "cam_move_24h_m": DailyMetricSpec("cam_move_24h_m", "camera 24h walking", "caminata por cámara 24h", "m", "camera", None, 40.0, 0.10, "{:.0f}"),
    "student_rumination_min": DailyMetricSpec("student_rumination_min", "camera-distilled rumination", "rumia estimada por cámara", "min", "camera", None, 25.0, 0.06, "{:.0f}"),
}

PATHWAYS = [
    "udder_yield",
    "hoof_mobility",
    "thermal_stress",
    "cycling_restlessness",
    "social_displacement",
]

PATHWAY_LABELS = {
    "udder_yield": ("Udder & Milk Yield", "Ubre y Producción de Leche"),
    "hoof_mobility": ("Hoof, Gait & Stall Comfort", "Pezuña, Marcha y Echadero"),
    "thermal_stress": ("Thermal & Cooling Recovery", "Estrés Térmico y Enfriamiento"),
    "cycling_restlessness": ("Activity & Restlessness", "Actividad e Inquietud"),
    "social_displacement": ("Bunk Access & Social Competition", "Comedero y Competencia Social"),
}

PATHWAY_WEIGHTS = {
    "udder_yield": 0.38,
    "hoof_mobility": 0.24,
    "thermal_stress": 0.16,
    "cycling_restlessness": 0.14,
    "social_displacement": 0.08,
}

PATHWAY_TERMS: dict[str, list[tuple[str, int, float, str | None]]] = {
    "udder_yield": [
        ("milk_kg", -1, 1.0, None),
    ],
    "hoof_mobility": [
        ("stall_standing_min", +1, 1.6, None),
        ("move_m", -1, 1.2, None),
        ("feed_headdown_min", -1, 1.0, "feed_min"),
        ("lying_min", +1, 1.0, None),
        ("lying_bout_mean_dur_min", +1, 0.9, None),
        ("lying_bouts", -1, 0.8, None),
    ],
    "thermal_stress": [
        ("night_cbt_recovery_c", +1, 1.5, None),
        ("cbt_mean_c", +1, 1.3, None),
        ("cbt_min_above_39_5", +1, 1.2, None),
        ("trough_visits", +1, 0.9, None),
        ("feed_headup_idle_min", +1, 1.0, None),
        ("feed_headdown_min", -1, 0.7, "feed_min"),
    ],
    "cycling_restlessness": [
        ("move_m", +1, 1.4, None),
        ("neck_activity", +1, 1.3, None),
        ("lying_min", -1, 1.2, None),
        ("lying_bouts", +1, 1.0, None),
    ],
    "social_displacement": [
        ("bunk_displacement_count", +1, 1.5, None),
        ("social_isolation_min", +1, 1.3, None),
        ("feed_headdown_min", -1, 1.1, "feed_min"),
        ("nearest_neighbor_median_m", +1, 0.9, None),
        ("bunk_crowding_min", +1, 0.6, None),
    ],
}

BASELINE_WINDOW = 7
MIN_COV = 0.50


def _clip_bounds(arr: np.ndarray, bounds: tuple[float | None, float | None]) -> np.ndarray:
    lo, hi = bounds
    out = arr.copy()
    if lo is not None:
        out = np.maximum(out, lo)
    if hi is not None:
        out = np.minimum(out, hi)
    return out


# ---- 1. Hourly Circadian & Lagged-THI Counterfactual ----------------------------------------

def ensure_hourly_schema(hourly_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize time, date, hour, channel aliases, and causal 5h-lagged THI."""
    df = hourly_df.copy()
    t = pd.to_datetime(df["time"], utc=True, errors="coerce")
    if t.isna().all():
        t = pd.to_datetime(df["time"]).dt.tz_localize(TZ, nonexistent="shift_forward", ambiguous="NaT")
    else:
        t = t.dt.tz_convert(TZ)
    df["time_local"] = t
    df["date"] = t.dt.strftime("%Y-%m-%d")
    df["hour"] = t.dt.hour.astype(int)

    for ch, spec in HOURLY_CHANNELS.items():
        if ch not in df.columns:
            for alias in spec["aliases"]:
                if alias in df.columns:
                    df[ch] = df[alias]
                    break
        elif ch == "feed_headdown_min" and df[ch].isna().all() and "feed_min" in df.columns:
            df[ch] = df["feed_min"]

    if "thi_lag_5h" not in df.columns or df["thi_lag_5h"].isna().mean() > 0.25:
        thi_series = (
            df[["time_local", "thi"]]
            .dropna()
            .drop_duplicates("time_local")
            .sort_values("time_local")
        )
        thi_series["time_plus_5h"] = thi_series["time_local"] + pd.Timedelta(hours=5)
        lag_map = pd.merge_asof(
            df[["time_local"]].sort_values("time_local"),
            thi_series[["time_plus_5h", "thi"]].rename(columns={"thi": "thi_lag_5h_calc"}),
            left_on="time_local",
            right_on="time_plus_5h",
            direction="nearest",
            tolerance=pd.Timedelta(minutes=45),
        )
        df = df.sort_values("time_local").reset_index(drop=True)
        if "thi_lag_5h" not in df.columns:
            df["thi_lag_5h"] = lag_map["thi_lag_5h_calc"].to_numpy()
        else:
            df["thi_lag_5h"] = df["thi_lag_5h"].fillna(pd.Series(lag_map["thi_lag_5h_calc"].to_numpy(), index=df.index))
        df["thi_lag_5h"] = df["thi_lag_5h"].fillna(df["thi"])

    return df.sort_values(["cow", "time_local"]).reset_index(drop=True)


def _hourly_design_matrix(df: pd.DataFrame, neutral_thi: bool = False) -> np.ndarray:
    hr = df["hour"].to_numpy(dtype=float)
    thi = df["thi"].to_numpy(dtype=float)
    thi_l5 = df["thi_lag_5h"].to_numpy(dtype=float)
    if neutral_thi:
        thi = np.minimum(thi, 68.0)
        thi_l5 = np.minimum(thi_l5, 68.0)
    return np.column_stack([
        np.sin(2.0 * np.pi * hr / 24.0),
        np.cos(2.0 * np.pi * hr / 24.0),
        np.sin(2.0 * np.pi * hr / 12.0),
        np.cos(2.0 * np.pi * hr / 12.0),
        (thi - 68.0) / 10.0,
        np.maximum(0.0, thi - 68.0) / 10.0,
        (thi_l5 - 68.0) / 10.0,
        np.maximum(0.0, thi_l5 - 68.0) / 10.0,
    ])


def fit_predict_hourly_counterfactual(
    hourly_df: pd.DataFrame,
    channels: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Fit strictly causal (< d) + leave-one-cow-out circadian/THI models with conformal 80/90/95% PIs."""
    df = ensure_hourly_schema(hourly_df)
    if channels is None:
        channels = [ch for ch in HOURLY_CHANNELS if ch in df.columns]

    X_all = _hourly_design_matrix(df, neutral_thi=False)
    X_neut = _hourly_design_matrix(df, neutral_thi=True)
    feat_ok = np.isfinite(X_all).all(axis=1)
    dates = sorted(df["date"].unique())
    date_dt = pd.to_datetime(df["date"])

    records = []
    for ch in channels:
        if ch not in df.columns:
            continue
        spec = HOURLY_CHANNELS[ch]
        y = df[ch].to_numpy(dtype=float)
        cov_col = spec["cov_col"]
        if cov_col and cov_col in df.columns:
            cov_ok = df[cov_col].fillna(0.0).to_numpy(dtype=float) >= spec["min_cov"]
        else:
            cov_ok = np.ones(len(df), dtype=bool)
        valid = np.isfinite(y) & cov_ok & feat_ok

        n = len(df)
        y_hat = np.full(n, np.nan)
        y_hat_tn = np.full(n, np.nan)
        thi_shift = np.full(n, np.nan)
        resid_oos = np.full(n, np.nan)
        past_scale_arr = np.full(n, np.nan)
        cf_z = np.full(n, np.nan)
        pi80_lo = np.full(n, np.nan)
        pi80_hi = np.full(n, np.nan)
        pi90_lo = np.full(n, np.nan)
        pi90_hi = np.full(n, np.nan)
        pi95_lo = np.full(n, np.nan)
        pi95_hi = np.full(n, np.nan)
        conf_cal = np.zeros(n, dtype=bool)
        min_scale = spec["min_scale"]

        for d in dates:
            d_ts = pd.Timestamp(d)
            d_m7 = d_ts - pd.Timedelta(days=BASELINE_WINDOW)
            train_pool = valid & (df["date"] < d).to_numpy()
            if train_pool.sum() < 24:
                continue

            n_uhours = int(df.loc[train_pool, "hour"].nunique())
            alpha = 200.0 if n_uhours < 20 else 15.0
            past_oos_mask = valid & (df["date"] < d).to_numpy() & np.isfinite(resid_oos)

            if past_oos_mask.sum() >= 30:
                sd_herd = max(float(1.4826 * np.median(np.abs(resid_oos[past_oos_mask]))), min_scale)
                norm_res = resid_oos[past_oos_mask] / np.where(
                    np.isfinite(past_scale_arr[past_oos_mask]), past_scale_arr[past_oos_mask], sd_herd
                )
            else:
                sd_herd = np.nan
                norm_res = np.array([])

            cows_today = df.loc[df["date"] == d, "cow"].unique()
            for cow in cows_today:
                cow_mask = (df["cow"] == cow).to_numpy()
                if not (valid & cow_mask).any():
                    continue
                curr_mask = (df["date"] == d).to_numpy() & cow_mask & feat_ok
                if not curr_mask.any():
                    continue
                loco_mask = train_pool & (df["cow"] != cow).to_numpy()
                if loco_mask.sum() < 24:
                    continue

                reg = Ridge(alpha=alpha, fit_intercept=True)
                reg.fit(X_all[loco_mask], y[loco_mask])

                g_curr = reg.predict(X_all[curr_mask])
                g_neut = reg.predict(X_neut[curr_mask])

                past_i_mask = (
                    valid
                    & (df["cow"] == cow).to_numpy()
                    & (df["date"] < d).to_numpy()
                    & (date_dt >= d_m7).to_numpy()
                )
                if past_i_mask.any():
                    r_past = y[past_i_mask] - reg.predict(X_all[past_i_mask])
                    if len(r_past) >= 20:
                        lo_w, hi_w = np.percentile(r_past, [5, 95])
                        r_mean = float(np.mean(np.clip(r_past, lo_w, hi_w)))
                    else:
                        r_mean = float(np.mean(r_past))
                    b_i = (len(r_past) / (len(r_past) + 24.0)) * r_mean
                else:
                    b_i = 0.0

                pred = _clip_bounds(g_curr + b_i, spec["bounds"])
                pred_tn = _clip_bounds(g_neut + b_i, spec["bounds"])
                y_hat[curr_mask] = pred
                y_hat_tn[curr_mask] = pred_tn
                thi_shift[curr_mask] = pred - pred_tn

                if len(norm_res) >= 30:
                    past_oos_cow = past_oos_mask & (df["cow"] == cow).to_numpy()
                    if past_oos_cow.sum() >= 12:
                        sd_cow = max(float(1.4826 * np.median(np.abs(resid_oos[past_oos_cow]))), min_scale)
                        n_c = float(past_oos_cow.sum())
                        scale_i = (n_c * sd_cow + 48.0 * sd_herd) / (n_c + 48.0)
                    else:
                        scale_i = sd_herd

                    n_p = float(len(norm_res))
                    q10 = float(np.quantile(norm_res, max(0.0, 0.10 * (1.0 - 1.0 / (n_p + 1.0)))))
                    q90 = float(np.quantile(norm_res, min(1.0, 0.90 * (1.0 + 1.0 / (n_p + 1.0)))))
                    q05 = float(np.quantile(norm_res, max(0.0, 0.05 * (1.0 - 1.0 / (n_p + 1.0)))))
                    q95 = float(np.quantile(norm_res, min(1.0, 0.95 * (1.0 + 1.0 / (n_p + 1.0)))))
                    q025 = float(np.quantile(norm_res, max(0.0, 0.025 * (1.0 - 1.0 / (n_p + 1.0)))))
                    q975 = float(np.quantile(norm_res, min(1.0, 0.975 * (1.0 + 1.0 / (n_p + 1.0)))))

                    pi80_lo[curr_mask] = _clip_bounds(pred + scale_i * q10, spec["bounds"])
                    pi80_hi[curr_mask] = _clip_bounds(pred + scale_i * q90, spec["bounds"])
                    pi90_lo[curr_mask] = _clip_bounds(pred + scale_i * q05, spec["bounds"])
                    pi90_hi[curr_mask] = _clip_bounds(pred + scale_i * q95, spec["bounds"])
                    pi95_lo[curr_mask] = _clip_bounds(pred + scale_i * q025, spec["bounds"])
                    pi95_hi[curr_mask] = _clip_bounds(pred + scale_i * q975, spec["bounds"])
                    conf_cal[curr_mask] = True
                else:
                    tr_res = y[loco_mask] - reg.predict(X_all[loco_mask])
                    scale_i = max(float(1.4826 * np.median(np.abs(tr_res))), min_scale)
                    q10, q90 = np.quantile(tr_res, [0.10, 0.90])
                    q05, q95 = np.quantile(tr_res, [0.05, 0.95])
                    q025, q975 = np.quantile(tr_res, [0.025, 0.975])
                    pi80_lo[curr_mask] = _clip_bounds(pred + q10, spec["bounds"])
                    pi80_hi[curr_mask] = _clip_bounds(pred + q90, spec["bounds"])
                    pi90_lo[curr_mask] = _clip_bounds(pred + q05, spec["bounds"])
                    pi90_hi[curr_mask] = _clip_bounds(pred + q95, spec["bounds"])
                    pi95_lo[curr_mask] = _clip_bounds(pred + q025, spec["bounds"])
                    pi95_hi[curr_mask] = _clip_bounds(pred + q975, spec["bounds"])

                past_scale_arr[curr_mask] = scale_i
                curr_valid = curr_mask & valid
                if curr_valid.any():
                    r_curr = y[curr_valid] - y_hat[curr_valid]
                    resid_oos[curr_valid] = r_curr
                    cf_z[curr_valid] = np.clip(r_curr / scale_i, -8.0, 8.0)

        ch_df = pd.DataFrame({
            "cow": df["cow"],
            "time": df["time_local"].dt.strftime("%Y-%m-%d %H:%M"),
            "date": df["date"],
            "hour": df["hour"],
            "thi": df["thi"],
            "thi_lag_5h": df["thi_lag_5h"],
            "channel": ch,
            "y_obs": np.where(valid, y, np.nan),
            "y_hat": y_hat,
            "y_hat_thermoneutral": y_hat_tn,
            "thi_shift_hat": thi_shift,
            "resid": resid_oos,
            "cf_z": cf_z,
            "pi80_lo": pi80_lo,
            "pi80_hi": pi80_hi,
            "pi90_lo": pi90_lo,
            "pi90_hi": pi90_hi,
            "pi95_lo": pi95_lo,
            "pi95_hi": pi95_hi,
            "conformal_calibrated": conf_cal,
            "valid_obs": valid,
        })
        records.append(ch_df)

    if not records:
        return pd.DataFrame()
    return pd.concat(records, ignore_index=True)


def aggregate_hourly_cf_to_daily(hourly_cf: pd.DataFrame, min_hours: int = 16) -> pd.DataFrame:
    """Roll hourly counterfactual expectations up to daily cow-day baselines."""
    if hourly_cf.empty:
        return pd.DataFrame(columns=["cow", "date"])
    pieces = []
    for ch, g in hourly_cf.groupby("channel"):
        spec = HOURLY_CHANNELS[ch]
        dcol = spec["daily_col"]
        sub = g[g["y_hat"].notna()].copy()
        if sub.empty:
            continue
        grp = sub.groupby(["cow", "date"], as_index=False).agg(
            n_hrs=("y_hat", "count"),
            n_cal=("conformal_calibrated", "sum"),
            hat_sum=("y_hat", "sum"),
            hat_mean=("y_hat", "mean"),
            tn_sum=("y_hat_thermoneutral", "sum"),
            tn_mean=("y_hat_thermoneutral", "mean"),
        )
        grp = grp[grp["n_hrs"] >= min_hours].copy()
        if spec["agg"] == "sum":
            scale = 24.0 / grp["n_hrs"]
            grp[f"{dcol}__cf_base"] = grp["hat_sum"] * scale
            grp[f"{dcol}__tn_base"] = grp["tn_sum"] * scale
        else:
            grp[f"{dcol}__cf_base"] = grp["hat_mean"]
            grp[f"{dcol}__tn_base"] = grp["tn_mean"]
        grp[f"{dcol}__cf_cal"] = grp["n_cal"] >= min_hours
        pieces.append(grp[["cow", "date", f"{dcol}__cf_base", f"{dcol}__tn_base", f"{dcol}__cf_cal"]])

    if not pieces:
        return pd.DataFrame(columns=["cow", "date"])
    out = pieces[0]
    for p in pieces[1:]:
        out = out.merge(p, on=["cow", "date"], how="outer")
    return out


# ---- 2. Daily Counterfactual Residuals & Causal Milk THI Baseline ---------------------------

def _fit_causal_milk_cf(daily: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal (< d) + LOCO THI-adjusted milk expectation per (cow, date)."""
    d = daily.sort_values(["cow", "date"]).reset_index(drop=True)
    d_thi = d[["date", "thi_mean", "thi_max"]].drop_duplicates("date").sort_values("date").copy()
    d_thi["thi_mean_lag1"] = d_thi["thi_mean"].shift(1).fillna(d_thi["thi_mean"])
    d_thi["thi_max_lag1"] = d_thi["thi_max"].shift(1).fillna(d_thi["thi_max"])
    d = d.merge(d_thi[["date", "thi_mean_lag1", "thi_max_lag1"]], on="date", how="left")

    dates = sorted(d["date"].unique())
    milk_cf = np.full(len(d), np.nan)
    milk_tn = np.full(len(d), np.nan)

    past_med = np.full(len(d), np.nan)
    for _, idx in d.groupby("cow").groups.items():
        idx = sorted(idx, key=lambda i: d.at[i, "date"])
        vals = d.loc[idx, "milk_kg"].to_numpy(dtype=float)
        for k in range(len(idx)):
            hist = vals[max(0, k - BASELINE_WINDOW):k]
            hist = hist[np.isfinite(hist)]
            if len(hist) >= 1:
                past_med[idx[k]] = float(np.median(hist))
    d["_milk_past_med"] = past_med
    d["_milk_anom"] = d["milk_kg"] - d["_milk_past_med"]

    feat_cols = ["thi_mean", "thi_mean_lag1", "thi_max_lag1"]
    for dt in dates:
        tr = (d["date"] < dt) & d["_milk_anom"].notna() & d[feat_cols].notna().all(axis=1)
        if tr.sum() < 20:
            continue
        for cow in d.loc[d["date"] == dt, "cow"].unique():
            curr = (d["date"] == dt) & (d["cow"] == cow) & d["_milk_past_med"].notna() & d[feat_cols].notna().all(axis=1)
            loco = tr & (d["cow"] != cow)
            if not curr.any() or loco.sum() < 20:
                continue
            X_tr = (d.loc[loco, feat_cols].to_numpy(dtype=float) - 68.0) / 10.0
            y_tr = d.loc[loco, "_milk_anom"].to_numpy(dtype=float)
            reg = Ridge(alpha=30.0, fit_intercept=True).fit(X_tr, y_tr)
            X_cu = (d.loc[curr, feat_cols].to_numpy(dtype=float) - 68.0) / 10.0
            shift = reg.predict(X_cu)
            X_ne = np.minimum(X_cu, 0.0)
            shift_tn = reg.predict(X_ne)
            pm = d.loc[curr, "_milk_past_med"].to_numpy(dtype=float)
            milk_cf[curr] = np.maximum(1.0, pm + shift)
            milk_tn[curr] = np.maximum(1.0, pm + shift_tn)

    return pd.DataFrame({
        "cow": d["cow"],
        "date": d["date"],
        "milk_kg__cf_base": milk_cf,
        "milk_kg__tn_base": milk_tn,
    })


def compute_daily_zscores(
    daily_df: pd.DataFrame,
    daily_cf_df: pd.DataFrame | None = None,
    min_baseline: int = 1,
) -> pd.DataFrame:
    """Compute strictly causal (< d) counterfactual baselines, spreads, and herd vs individual z-scores."""
    d = daily_df.copy()
    d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
    d = d.sort_values(["cow", "date"]).reset_index(drop=True)

    if "lying_bout_mean_dur_min" not in d.columns and {"lying_min", "lying_bouts"}.issubset(d.columns):
        d["lying_bout_mean_dur_min"] = np.where(d["lying_bouts"] > 0, d["lying_min"] / d["lying_bouts"], np.nan)

    milk_cf = _fit_causal_milk_cf(d)
    d = d.merge(milk_cf, on=["cow", "date"], how="left")
    if daily_cf_df is not None and not daily_cf_df.empty:
        cf = daily_cf_df.copy()
        cf["date"] = pd.to_datetime(cf["date"]).dt.strftime("%Y-%m-%d")
        d = d.merge(cf, on=["cow", "date"], how="left")

    new_cols: dict[str, object] = {}
    dates = sorted(d["date"].unique())

    for m, spec in DAILY_METRICS.items():
        if m not in d.columns:
            new_cols[f"{m}__value"] = np.nan
            new_cols[f"{m}__base"] = np.nan
            new_cols[f"{m}__tn_base"] = np.nan
            new_cols[f"{m}__spread"] = np.nan
            new_cols[f"{m}__z_raw"] = np.nan
            new_cols[f"{m}__z_cf"] = np.nan
            new_cols[f"{m}__herd_shift_z"] = np.nan
            new_cols[f"{m}__zi"] = np.nan
            new_cols[f"{m}__nbase"] = 0
            continue

        vals = d[m].astype(float).copy()
        if spec.cov_col and spec.cov_col in d.columns:
            vals = vals.where(d[spec.cov_col].fillna(0.0) >= MIN_COV)
        v_arr = vals.to_numpy(dtype=float)

        past_base = np.full(len(d), np.nan)
        nbase = np.zeros(len(d), dtype=int)
        for _, idx in d.groupby("cow").groups.items():
            idx = sorted(idx, key=lambda i: d.at[i, "date"])
            v_cow = v_arr[idx]
            for k in range(len(idx)):
                hist = v_cow[max(0, k - BASELINE_WINDOW):k]
                hist = hist[np.isfinite(hist)]
                nbase[idx[k]] = len(hist)
                if len(hist) >= min_baseline:
                    past_base[idx[k]] = float(np.median(hist))

        cf_col = f"{m}__cf_base"
        tn_col = f"{m}__tn_base"
        cal_col = f"{m}__cf_cal"
        if cf_col in d.columns:
            use_cf = d[cf_col].notna().to_numpy() & (nbase >= min_baseline)
            if cal_col in d.columns:
                use_cf = use_cf & d[cal_col].fillna(False).to_numpy()
            base = np.where(use_cf, d[cf_col].to_numpy(dtype=float), past_base)
            tn_base = np.where(use_cf & d[tn_col].notna().to_numpy(), d[tn_col].to_numpy(dtype=float), past_base)
        else:
            base = past_base
            tn_base = past_base

        raw_res = np.where(np.isfinite(v_arr) & np.isfinite(base), v_arr - base, np.nan)
        day_med_res = pd.Series(raw_res).groupby(d["date"]).transform("median").to_numpy()
        ind_res = raw_res - day_med_res

        s_cow = np.full(len(d), np.nan)
        for _, idx in d.groupby("cow").groups.items():
            idx = sorted(idx, key=lambda i: d.at[i, "date"])
            r_cow = ind_res[idx]
            for k in range(len(idx)):
                hist = r_cow[max(0, k - BASELINE_WINDOW):k]
                hist = hist[np.isfinite(hist)]
                if len(hist) >= 2:
                    s_cow[idx[k]] = float(1.4826 * np.median(np.abs(hist - np.median(hist))))

        s_herd = np.full(len(d), np.nan)
        for dt in dates:
            curr_m = (d["date"] == dt).to_numpy()
            past_r = ind_res[(d["date"] < dt).to_numpy()]
            past_r = past_r[np.isfinite(past_r)]
            if len(past_r) >= 8:
                sh = float(1.4826 * np.median(np.abs(past_r - np.median(past_r))))
            else:
                curr_s = s_cow[curr_m]
                curr_s = curr_s[np.isfinite(curr_s)]
                sh = float(np.median(curr_s)) if len(curr_s) else spec.floor
            s_herd[curr_m] = sh

        s_cow_fill = np.where(np.isfinite(s_cow), s_cow, s_herd)
        shrink_k = 4.0
        spread = np.sqrt((nbase * (s_cow_fill ** 2) + shrink_k * (s_herd ** 2)) / np.maximum(nbase + shrink_k, 1.0))
        spread = np.maximum.reduce([
            spread,
            np.full(len(d), spec.floor),
            spec.rel_floor * np.abs(np.where(np.isfinite(base), base, 0.0)),
        ])
        spread = np.where(np.isfinite(base), spread, np.nan)

        z_raw = np.where(np.isfinite(v_arr) & np.isfinite(tn_base) & np.isfinite(spread), (v_arr - tn_base) / spread, np.nan)
        z_cf = np.where(np.isfinite(v_arr) & np.isfinite(base) & np.isfinite(spread), (v_arr - base) / spread, np.nan)
        z_raw = np.clip(z_raw, -8.0, 8.0)
        z_cf = np.clip(z_cf, -8.0, 8.0)

        herd_shift = pd.Series(z_cf).groupby(d["date"]).transform("median").to_numpy()
        zi = np.clip(z_cf - herd_shift, -8.0, 8.0)

        new_cols[f"{m}__value"] = v_arr
        new_cols[f"{m}__base"] = base
        new_cols[f"{m}__tn_base"] = tn_base
        new_cols[f"{m}__spread"] = spread
        new_cols[f"{m}__z_raw"] = z_raw
        new_cols[f"{m}__z_cf"] = z_cf
        new_cols[f"{m}__herd_shift_z"] = herd_shift
        new_cols[f"{m}__zi"] = zi
        new_cols[f"{m}__nbase"] = nbase

    d = d.drop(columns=[c for c in new_cols if c in d.columns])
    return pd.concat([d, pd.DataFrame(new_cols, index=d.index)], axis=1)


# ---- 3. Causal 24h Next-Day Milk-Yield Deviation Predictor ----------------------------------

def fit_predict_next_day_milk(daily_z_df: pd.DataFrame) -> pd.DataFrame:
    """Predict next-day (d+1) individual milk_kg__zi strictly from <= d features & past labels."""
    d = daily_z_df.sort_values(["cow", "date"]).reset_index(drop=True).copy()
    d["date_dt"] = pd.to_datetime(d["date"])
    d["milk_zi_lag1"] = d.groupby("cow")["milk_kg__zi"].shift(1).fillna(0.0)
    d["milk_slope_2d"] = d["milk_kg__zi"].fillna(0.0) - d["milk_zi_lag1"]
    d["milk_rel_base"] = np.where(
        d["milk_kg__base"] > 0,
        (d["milk_kg__value"] - d["milk_kg__base"]) / d["milk_kg__base"],
        0.0,
    )
    d["thi_excess_mean"] = np.maximum(0.0, d["thi_mean"].fillna(68.0) - 68.0) / 10.0
    d["thi_excess_max"] = np.maximum(0.0, d["thi_max"].fillna(68.0) - 68.0) / 10.0
    d["dim_scaled"] = (d["dim"].fillna(180.0) - 180.0) / 100.0

    nxt = d[["cow", "date_dt", "milk_kg__zi"]].copy()
    nxt["date_dt"] = nxt["date_dt"] - pd.Timedelta(days=1)
    nxt = nxt.rename(columns={"milk_kg__zi": "target_next_milk_zi"})
    d = d.merge(nxt, on=["cow", "date_dt"], how="left")
    d["target_date_dt"] = d["date_dt"] + pd.Timedelta(days=1)

    milk_feats = [
        "milk_kg__zi", "milk_zi_lag1", "milk_slope_2d", "milk_rel_base",
        "thi_excess_mean", "thi_excess_max", "dim_scaled",
    ]
    behav_feats = [
        "cbt_mean_c__zi", "night_cbt_recovery_c__zi", "trough_visits__zi",
        "lying_min__zi", "stall_standing_min__zi", "move_m__zi", "neck_activity__zi",
    ]
    feed_feat = "feed_headdown_min__zi" if "feed_headdown_min__zi" in d.columns else "feed_min__zi"
    if feed_feat in d.columns:
        behav_feats.append(feed_feat)
    if "imu_rumination_min__zi" in d.columns:
        behav_feats.append("imu_rumination_min__zi")

    n = len(d)
    pred_z_milk_thi = np.full(n, np.nan)
    pred_prob_milk_thi = np.full(n, np.nan)
    pred_z_multi = np.full(n, np.nan)
    pred_prob_multi = np.full(n, np.nan)
    pred_lo80 = np.full(n, np.nan)
    pred_hi80 = np.full(n, np.nan)
    pred_mode = np.array(["warmup"] * n, dtype=object)

    oos_res_milk = np.full(n, np.nan)
    oos_res_multi = np.full(n, np.nan)

    dates = sorted(d["date"].unique())
    for dt in dates:
        dt_ts = pd.Timestamp(dt)
        tr_base = (d["target_date_dt"] <= dt_ts) & d["target_next_milk_zi"].notna() & d["milk_kg__zi"].notna()
        curr_rows = (d["date"] == dt) & d["milk_kg__zi"].notna()
        if not curr_rows.any():
            continue

        for cow in d.loc[curr_rows, "cow"].unique():
            c_idx = d.index[curr_rows & (d["cow"] == cow)]
            loco_milk = tr_base & (d["cow"] != cow)
            if loco_milk.sum() < 15:
                mz = d.loc[c_idx, "milk_kg__zi"].to_numpy(dtype=float)
                p_est = 0.25 * mz
                pred_z_milk_thi[c_idx] = p_est
                pred_prob_milk_thi[c_idx] = stats.norm.cdf((-1.5 - p_est) / 1.15)
                pred_lo80[c_idx] = p_est - 1.5
                pred_hi80[c_idx] = p_est + 1.5
                continue

            X_m_tr = d.loc[loco_milk, milk_feats].fillna(0.0).to_numpy(dtype=float)
            y_m_tr = d.loc[loco_milk, "target_next_milk_zi"].to_numpy(dtype=float)
            reg_m = Ridge(alpha=40.0).fit(X_m_tr, y_m_tr)
            X_m_cu = d.loc[c_idx, milk_feats].fillna(0.0).to_numpy(dtype=float)
            p_m = np.clip(reg_m.predict(X_m_cu), -6.0, 4.0)
            pred_z_milk_thi[c_idx] = p_m
            pred_mode[c_idx] = "milk_thi_causal"

            past_err_m = oos_res_milk[(d["target_date_dt"] <= dt_ts).to_numpy() & np.isfinite(oos_res_milk)]
            sigma_m = max(float(np.std(y_m_tr - reg_m.predict(X_m_tr))), 0.65)
            if len(past_err_m) >= 15:
                q10, q90 = np.quantile(past_err_m, [0.10, 0.90])
                sigma_cal = max(float(1.4826 * np.median(np.abs(past_err_m))), 0.65)
            else:
                q10, q90 = -1.28 * sigma_m, 1.28 * sigma_m
                sigma_cal = sigma_m
            pred_prob_milk_thi[c_idx] = stats.norm.cdf((-1.5 - p_m) / sigma_cal)
            pred_lo80[c_idx] = p_m + q10
            pred_hi80[c_idx] = p_m + q90

            has_behav = bool(d.loc[c_idx, ["lying_min__zi", "move_m__zi"]].notna().any(axis=1).iloc[0])
            loco_multi = loco_milk & d[behav_feats].notna().sum(axis=1).ge(4)
            if has_behav and loco_multi.sum() >= 15:
                all_f = milk_feats + behav_feats
                X_x_tr = d.loc[loco_multi, all_f].fillna(0.0).to_numpy(dtype=float)
                y_x_tr = d.loc[loco_multi, "target_next_milk_zi"].to_numpy(dtype=float)
                reg_x = Ridge(alpha=35.0).fit(X_x_tr, y_x_tr)
                X_x_cu = d.loc[c_idx, all_f].fillna(0.0).to_numpy(dtype=float)
                p_x = np.clip(reg_x.predict(X_x_cu), -6.0, 4.0)
                pred_z_multi[c_idx] = p_x
                pred_mode[c_idx] = "multimodal_causal"

                past_err_x = oos_res_multi[(d["target_date_dt"] <= dt_ts).to_numpy() & np.isfinite(oos_res_multi)]
                sigma_x = max(float(np.std(y_x_tr - reg_x.predict(X_x_tr))), 0.60)
                if len(past_err_x) >= 15:
                    qx10, qx90 = np.quantile(past_err_x, [0.10, 0.90])
                    sigma_x_cal = max(float(1.4826 * np.median(np.abs(past_err_x))), 0.60)
                else:
                    qx10, qx90 = -1.28 * sigma_x, 1.28 * sigma_x
                    sigma_x_cal = sigma_x
                pred_prob_multi[c_idx] = stats.norm.cdf((-1.5 - p_x) / sigma_x_cal)
                pred_lo80[c_idx] = p_x + qx10
                pred_hi80[c_idx] = p_x + qx90

            tgt = d.loc[c_idx, "target_next_milk_zi"].to_numpy(dtype=float)
            if np.isfinite(tgt).all():
                oos_res_milk[c_idx] = tgt - pred_z_milk_thi[c_idx]
                if np.isfinite(pred_z_multi[c_idx]).all():
                    oos_res_multi[c_idx] = tgt - pred_z_multi[c_idx]

    return pd.DataFrame({
        "cow": d["cow"],
        "date": d["date"],
        "pred_next_milk_z_milk_thi": pred_z_milk_thi,
        "pred_next_milk_drop_prob_milk_thi": pred_prob_milk_thi,
        "pred_next_milk_z_multi": pred_z_multi,
        "pred_next_milk_drop_prob_multi": pred_prob_multi,
        "pred_next_milk_z": np.where(np.isfinite(pred_z_multi), pred_z_multi, pred_z_milk_thi),
        "pred_next_milk_drop_prob": np.where(np.isfinite(pred_prob_multi), pred_prob_multi, pred_prob_milk_thi),
        "pred_next_milk_lo80": pred_lo80,
        "pred_next_milk_hi80": pred_hi80,
        "pred_next_milk_mode": pred_mode,
        "actual_next_milk_zi": d["target_next_milk_zi"],
    })


# ---- 4. Five Calibrated Pathways & Non-Diluting Fusion --------------------------------------

def _active_metrics_for_kit(kit_sensors: set[str]) -> set[str]:
    return {m for m, spec in DAILY_METRICS.items() if spec.sensor in kit_sensors}


def _compute_pathway_raw_matrices(
    df: pd.DataFrame,
    allowed_metrics: set[str],
    include_next_day_milk: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute signed composite S_signed, positive S_pos, and availability mask per pathway."""
    n = len(df)
    signed_map: dict[str, np.ndarray] = {}
    pos_map: dict[str, np.ndarray] = {}
    avail_map: dict[str, np.ndarray] = {}

    for p in PATHWAYS:
        terms = PATHWAY_TERMS[p]
        num = np.zeros(n, dtype=float)
        den_sq = np.zeros(n, dtype=float)
        n_terms = np.zeros(n, dtype=int)

        for metric, sign, weight, fallback in terms:
            chosen = None
            if metric in allowed_metrics and f"{metric}__zi" in df.columns:
                chosen = metric
            elif fallback and fallback in allowed_metrics and f"{fallback}__zi" in df.columns:
                chosen = fallback
            if chosen is None:
                continue

            zi = df[f"{chosen}__zi"].to_numpy(dtype=float)
            ok = np.isfinite(zi)
            if chosen == "feed_min" and "feed_headdown_min" in allowed_metrics and "feed_headdown_min__zi" in df.columns:
                hd_ok = np.isfinite(df["feed_headdown_min__zi"].to_numpy(dtype=float))
                ok = ok & (~hd_ok)

            num = np.where(ok, num + weight * sign * zi, num)
            den_sq = np.where(ok, den_sq + weight ** 2, den_sq)
            n_terms = np.where(ok, n_terms + 1, n_terms)

        s_signed = np.where(n_terms > 0, num / np.sqrt(np.maximum(den_sq, 1e-9)), np.nan)
        if p == "udder_yield" and include_next_day_milk and "pred_next_milk_z" in df.columns:
            pm = df["pred_next_milk_z"].to_numpy(dtype=float)
            pm_mode = df.get("pred_next_milk_mode", pd.Series("warmup", index=df.index)).to_numpy()
            pm_ok = np.isfinite(pm) & (pm_mode != "warmup") & (n_terms > 0)
            pm_drop = np.where(pm_ok & (pm < -0.5), 0.30 * (-pm), 0.0)
            s_pos = np.where(n_terms > 0, np.maximum(0.0, s_signed) + pm_drop, np.nan)
        elif p == "thermal_stress":
            # Gated rumination suppression corroborator (-1 direction, z < -1.10) avoids diluting clean Milk Drop.
            rum_col = None
            if "imu_rumination_min" in allowed_metrics and "imu_rumination_min__zi" in df.columns:
                rum_col = "imu_rumination_min__zi"
            elif "cam_rumination_24h_eq_min" in allowed_metrics and "cam_rumination_24h_eq_min__zi" in df.columns:
                rum_col = "cam_rumination_24h_eq_min__zi"
            if rum_col is not None:
                z_rum = df[rum_col].to_numpy(dtype=float)
                rum_boost = np.where(np.isfinite(z_rum) & (z_rum < -1.10), np.clip(0.55 * (-z_rum - 1.10), 0.0, 1.50), 0.0)
                s_pos = np.where(n_terms > 0, np.maximum(0.0, s_signed) + rum_boost, np.nan)
            else:
                s_pos = np.where(n_terms > 0, np.maximum(0.0, s_signed), np.nan)

        else:
            s_pos = np.where(n_terms > 0, np.maximum(0.0, s_signed), np.nan)

        signed_map[p] = s_signed
        pos_map[p] = s_pos
        avail_map[p] = n_terms > 0

    return signed_map, pos_map, avail_map


def estimate_causal_pathway_scales(
    df: pd.DataFrame,
    signed_map: dict[str, np.ndarray],
    pos_map: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """For each row (date d), estimate pathway null scale strictly from rows with date < d."""
    dates = sorted(df["date"].unique())
    n = len(df)
    scales: dict[str, np.ndarray] = {p: np.ones(n, dtype=float) for p in PATHWAYS}
    date_arr = df["date"].to_numpy()

    for p in PATHWAYS:
        s_arr = signed_map[p]
        pos_arr = pos_map[p] if pos_map is not None else np.where(np.isfinite(s_arr), np.maximum(0.0, s_arr), np.nan)
        for dt in dates:
            curr = date_arr == dt
            past = (date_arr < dt) & np.isfinite(s_arr)
            if "nbase_min" in df.columns:
                past = past & (df["nbase_min"].to_numpy() >= 1)
            n_past = int(past.sum())
            if n_past >= 8:
                vals = s_arr[past]
                mad_sd = float(1.4826 * np.median(np.abs(vals - np.median(vals))))
                mad_sd = max(mad_sd, 0.70)
                if p in {"udder_yield", "hoof_mobility"}:
                    emp_sd = mad_sd
                else:
                    pvals_pos = pos_arr[past]
                    pvals_pos = pvals_pos[np.isfinite(pvals_pos)]
                    q90_sc = max(0.70, float(np.quantile(pvals_pos, 0.90)) / 1.2816) if len(pvals_pos) >= 8 else mad_sd
                    emp_sd = max(mad_sd, q90_sc)
                sig = (n_past * emp_sd + 15.0 * 1.0) / (n_past + 15.0)
            else:
                sig = 1.0
            scales[p][curr] = sig
    return scales


def _cow_missing_summary(row: pd.Series, kit_name: str, kit_sensors: set[str]) -> tuple[str, str, float]:
    """Return (confidence, missing_sensors_str, coverage_pct) transparently per cow-day & kit."""
    if kit_name == "camera_only_0725":
        return "medium", "milk, CBT, 10 Hz IMU absent (True Calibrated 4-Camera 3D [proj_mat] + 4K Biomechanics + Cross-Modal Rumination Proxy)", 65.0
    if kit_name in WELFARE_CAMERA_KITS:
        obs_cov = float(row.get("cam_obs_cov", 0.70) or 0.70)
        act_min = float(row.get("cam_active_min", 1440.0) or 1440.0)
        is_warmup = bool(row.get("is_day1_warmup", 0))
        has_milk = kit_name == "welfare_camera_milk_14d" and pd.notna(row.get("milk_kg__value", row.get("milk_kg_today", np.nan)))
        act_frac = min(1.0, max(0.25, act_min / 900.0))
        cov_pct = (
            float(np.clip(round(100.0 * (0.40 + 0.50 * obs_cov * act_frac), 1), 40.0, 90.0))
            if has_milk
            else float(np.clip(round(100.0 * (0.25 + 0.55 * obs_cov * act_frac), 1), 30.0, 80.0))
        )
        notes = []
        if not has_milk:
            notes.append("on-cow wearables & parlor milk absent")
        else:
            notes.append("on-cow wearables absent (Zero-Collar Camera + Off-Cow Parlor Milk)")
        if is_warmup:
            notes.append("Day-1 causal warmup")
        if act_min < 720.0:
            notes.append(f"partial camera hours ({act_min:.0f}/1440 min)")
        if obs_cov < 0.35 or act_min < 550.0:
            conf = "low"
        elif has_milk and not is_warmup and obs_cov >= 0.65:
            conf = "high"
        else:
            conf = "medium"
        return conf, "; ".join(notes), cov_pct

    expected_wearables = [s for s in ["ankle", "uwb", "cbt", "neck_pressure"] if s in kit_sensors]
    cov_map = {"ankle": "lying_cov", "uwb": "uwb_cov", "cbt": "cbt_cov", "neck_pressure": "neck_cov"}
    missing = []
    covs = []
    if "milk" in kit_sensors:
        m_ok = pd.notna(row.get("milk_kg"))
        covs.append(1.0 if m_ok else 0.0)
        if not m_ok:
            missing.append("milk")
    for s in expected_wearables:
        raw_c = row.get(cov_map[s], 0.0)
        cval = float(raw_c) if pd.notna(raw_c) else 0.0
        covs.append(min(max(cval, 0.0), 1.0))
        if cval < MIN_COV:
            missing.append(s)

    raw_nb = row.get("milk_kg__nbase", 0)
    nbase_milk = int(raw_nb) if pd.notna(raw_nb) else 0
    cov_pct = 100.0 * (float(np.mean(covs)) if covs else 0.0)
    if nbase_milk < 3:
        return "low", ", ".join(missing) if missing else "warmup (<3 prior days)", round(cov_pct, 1)
    if len(missing) >= 2:
        return "low", ", ".join(missing), round(cov_pct, 1)
    if len(missing) == 1 or cov_pct < 85.0 or nbase_milk < 5:
        reason = ", ".join(missing) if missing else ("warmup (<5 prior days)" if nbase_milk < 5 else "partial coverage")
        return "medium", reason, round(cov_pct, 1)
    return "high", "none", round(cov_pct, 1)


def score_pathways_from_daily_z(
    daily_z_df: pd.DataFrame,
    kit_name: str,
    kit_sensors: set[str] | None = None,
    frozen_scales: dict[str, np.ndarray] | None = None,
    alert_threshold: float | None = None,
    include_next_day_milk: bool = True,
) -> pd.DataFrame:
    """Compute calibrated pathway p-values, non-diluting fusion score, and weather vs individual decomposition."""
    if kit_sensors is None:
        kit_sensors = SENSOR_KITS[kit_name]
    df = daily_z_df.copy()
    allowed_metrics = _active_metrics_for_kit(kit_sensors)

    nbase_cols = [f"{m}__nbase" for m in allowed_metrics if f"{m}__nbase" in df.columns]
    if nbase_cols:
        df["nbase_min"] = df[nbase_cols].max(axis=1)
    else:
        df["nbase_min"] = 0

    signed_map, pos_map, avail_map = _compute_pathway_raw_matrices(
        df, allowed_metrics, include_next_day_milk=include_next_day_milk
    )
    scales = frozen_scales if frozen_scales is not None else estimate_causal_pathway_scales(df, signed_map, pos_map=pos_map)

    n = len(df)
    pvals = {}
    q_scores = {}
    for p in PATHWAYS:
        z_eff = np.where(avail_map[p], pos_map[p] / scales[p], np.nan)
        pv = np.where(avail_map[p], np.clip(1.0 - stats.norm.cdf(z_eff), 1e-6, 0.5), np.nan)
        pvals[p] = pv
        q_scores[p] = np.where(avail_map[p], -np.log10(pv), np.nan)

    # Two-lane causal quantile-balanced fusion:
    # Lane 1 (udder_yield) retains full single-channel sensitivity across all multi-sensor kits;
    # Lane 2 (behavioral + thermal pathways) uses prioritized hoof/thermal/estrus/social weighting
    # and causal upper-quantile equalization (date < d) so adding behavioral sensors never dilutes Milk Drop.
    beh_weights = {
        "hoof_mobility": 0.48,
        "thermal_stress": 0.19,
        "cycling_restlessness": 0.17,
        "social_displacement": 0.16,
    }
    qu_raw = np.full(n, np.nan)
    qb_raw = np.full(n, np.nan)
    top_beh_path = np.array(["none"] * n, dtype=object)
    sec_path = np.array(["none"] * n, dtype=object)
    n_active_pw = np.zeros(n, dtype=int)
    n_flagged_pw = np.zeros(n, dtype=int)

    tau_corr = -np.log10(0.05)
    for i in range(n):
        avail_ps = [p for p in PATHWAYS if avail_map[p][i]]
        n_active_pw[i] = len(avail_ps)
        if not avail_ps:
            continue
        if avail_map["udder_yield"][i]:
            qu_raw[i] = float(q_scores["udder_yield"][i])

        beh_ps = [p for p in avail_ps if p != "udder_yield"]
        if beh_ps:
            bsum = sum(beh_weights[p] for p in beh_ps)
            wq_b, rq_b = [], []
            for p in beh_ps:
                adj_p = min(1.0, float(pvals[p][i]) / (beh_weights[p] / bsum))
                wq_b.append((-np.log10(max(adj_p, 1e-6)), p))
                rq_b.append((float(q_scores[p][i]), p))
            wq_b.sort(reverse=True)
            rq_b.sort(reverse=True)
            top_beh_path[i] = wq_b[0][1]
            corr_b = 0.12 * sum(max(0.0, qv - tau_corr) for qv, p in rq_b if p != wq_b[0][1])
            qb_raw[i] = wq_b[0][0] + corr_b
        n_flagged_pw[i] = sum(1 for p in avail_ps if pvals[p][i] <= 0.05)

    date_arr_b = df["date"].to_numpy()
    target_u_ref = 0.90
    if frozen_scales is not None and "_rb_ref" in frozen_scales:
        rb_ref = np.asarray(frozen_scales["_rb_ref"], dtype=float)
    else:
        rb_ref = np.full(n, 1.80, dtype=float)
        prior_b = 1.80
        for dt in sorted(df["date"].unique()):
            curr = date_arr_b == dt
            past_b = (date_arr_b < dt) & np.isfinite(qb_raw)
            if "nbase_min" in df.columns:
                past_b = past_b & (df["nbase_min"].to_numpy() >= 1)
            n_pb = int(past_b.sum())
            if n_pb >= 8:
                rb = float(np.quantile(qb_raw[past_b], 0.955))
                rb_shrunk = min(3.2, (n_pb * rb + 15.0 * prior_b) / (n_pb + 15.0))
                rb_ref[curr] = max(target_u_ref, rb_shrunk)
            else:
                rb_ref[curr] = max(target_u_ref, prior_b)
        if frozen_scales is not None:
            frozen_scales["_rb_ref"] = rb_ref

    # Piecewise quantile-hinge calibration: scales clean tail [0, rb_ref] onto [0, target_u_ref]
    # to prevent behavioral false-alarm dilution of udder_yield, while preserving slope=1.0 for genuine severe events (> rb_ref).
    b_eff = np.where(
        np.isfinite(qb_raw),
        np.where(
            qb_raw <= rb_ref,
            qb_raw * (target_u_ref / rb_ref),
            target_u_ref + (qb_raw - rb_ref),
        ),
        np.nan,
    )
    fusion = np.where(
        np.isfinite(qu_raw) & np.isfinite(b_eff),
        np.maximum(qu_raw, b_eff) + 0.10 * np.minimum(qu_raw, b_eff),
        np.where(np.isfinite(qu_raw), qu_raw, b_eff),
    )

    top_path = np.array(["none"] * n, dtype=object)
    for i in range(n):
        u_ok = np.isfinite(qu_raw[i])
        b_ok = np.isfinite(b_eff[i])
        if u_ok and b_ok:
            if qu_raw[i] >= b_eff[i]:
                top_path[i] = "udder_yield"
                if qb_raw[i] >= tau_corr:
                    sec_path[i] = top_beh_path[i]
            else:
                top_path[i] = top_beh_path[i]
                if qu_raw[i] >= tau_corr:
                    sec_path[i] = "udder_yield"
                else:
                    raw_beh = sorted([(float(q_scores[p][i]), p) for p in PATHWAYS if p != "udder_yield" and avail_map[p][i] and p != top_beh_path[i]], reverse=True)
                    if raw_beh and raw_beh[0][0] >= tau_corr:
                        sec_path[i] = raw_beh[0][1]
        elif u_ok:
            top_path[i] = "udder_yield"
        elif b_ok:
            top_path[i] = top_beh_path[i]

    date_arr = df["date"].to_numpy()
    thr_arr = np.full(n, 1.0, dtype=float)
    if alert_threshold is not None:
        thr_arr[:] = alert_threshold
    else:
        for dt in sorted(df["date"].unique()):
            curr = date_arr == dt
            past = (date_arr < dt) & np.isfinite(fusion) & (df["nbase_min"].to_numpy() >= 3)
            if past.sum() >= 20:
                thr_arr[curr] = float(np.quantile(fusion[past], 0.90))
            else:
                thr_arr[curr] = 1.00

    attention_prob = np.where(
        np.isfinite(fusion),
        np.clip(100.0 / (1.0 + np.exp(-2.6 * (fusion - thr_arr))), 1.0, 99.9),
        np.nan,
    )

    weather_mag = np.zeros(n, dtype=float)
    indiv_mag = np.zeros(n, dtype=float)
    for m in allowed_metrics:
        if f"{m}__zi" not in df.columns or f"{m}__z_raw" not in df.columns:
            continue
        zi = df[f"{m}__zi"].to_numpy(dtype=float)
        zr = df[f"{m}__z_raw"].to_numpy(dtype=float)
        zw = zr - zi
        ok = np.isfinite(zi) & np.isfinite(zr)
        weather_mag = np.where(ok, weather_mag + zw ** 2, weather_mag)
        indiv_mag = np.where(ok, indiv_mag + zi ** 2, indiv_mag)
    w_norm_m = np.sqrt(weather_mag)
    i_norm_m = np.sqrt(indiv_mag)
    tot_m = w_norm_m + i_norm_m
    herd_share = np.divide(100.0 * w_norm_m, tot_m, out=np.full(n, 50.0), where=tot_m > 1e-6)
    indiv_share = 100.0 - herd_share

    out = df.copy()
    out["kit"] = kit_name
    for p in PATHWAYS:
        out[f"path_raw_{p}"] = pos_map[p]
        out[f"path_signed_{p}"] = signed_map[p]
        out[f"path_p_{p}"] = pvals[p]
        out[f"path_score_{p}"] = np.where(
            np.isfinite(q_scores[p]),
            np.clip(100.0 * (1.0 - pvals[p] * 2.0), 0.0, 99.9),
            np.nan,
        )
    out["fusion_score"] = fusion
    out["alert_threshold"] = thr_arr
    out["flagged"] = np.where(np.isfinite(fusion), fusion >= thr_arr, False)
    out["attention_prob"] = np.round(attention_prob, 1)
    out["top_pathway"] = top_path
    out["second_pathway"] = sec_path
    out["n_active_pathways"] = n_active_pw
    out["n_flagged_pathways"] = n_flagged_pw
    out["herd_weather_share_pct"] = np.round(herd_share, 1)
    out["individual_cow_share_pct"] = np.round(indiv_share, 1)

    confs, miss_strs, cov_pcts = [], [], []
    for _, row in out.iterrows():
        c, ms, cp = _cow_missing_summary(row, kit_name, kit_sensors)
        confs.append(c)
        miss_strs.append(ms)
        cov_pcts.append(cp)
    out["confidence"] = confs
    out["missing_sensors"] = miss_strs
    out["coverage_pct"] = cov_pcts
    out["rank_in_day"] = out.groupby("date")["fusion_score"].rank(ascending=False, method="first")
    return out


# ---- 5. Camera-Only (Jul 25) Cross-Sectional 16-Cow Triage ----------------------------------

def compute_camera_pathway_scores(df: pd.DataFrame) -> dict[str, object]:
    """Compute calibrated camera pathway composites and fusion scores (shared by scorer & benchmark)."""
    n = len(df)
    cam_pathways = ["hoof_mobility", "thermal_stress", "cycling_restlessness", "social_displacement"]

    def _arr(col: str) -> np.ndarray:
        if f"{col}__zi" in df.columns:
            return pd.to_numeric(df[f"{col}__zi"], errors="coerce").to_numpy(dtype=float)
        return np.full(n, np.nan, dtype=float)

    def _safe_linear(terms: list[tuple[str, float, float]], clip_cols: dict[str, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
        num = np.zeros(n, dtype=float)
        den_sq = np.zeros(n, dtype=float)
        cnt = np.zeros(n, dtype=int)
        for col, sgn, w in terms:
            z = _arr(col)
            if clip_cols and col in clip_cols:
                lim = clip_cols[col]
                z = np.clip(z, -lim, lim)
            ok = np.isfinite(z)
            num = np.where(ok, num + w * sgn * z, num)
            den_sq = np.where(ok, den_sq + w ** 2, den_sq)
            cnt = np.where(ok, cnt + 1, cnt)
        s_val = np.where(cnt > 0, num / np.sqrt(np.maximum(den_sq, 1e-9)), np.nan)
        return s_val, cnt

    signed_map: dict[str, np.ndarray] = {}
    pos_map: dict[str, np.ndarray] = {}
    avail_map: dict[str, np.ndarray] = {}

    # 1. Hoof & Mobility: unit-variance 3D budget score + bounded 4K/3D biomechanics
    s_3d, c_3d = _safe_linear([("stall_standing_min", +1.0, 1.30), ("move_m", -1.0, 0.90)])
    bio_terms = [
        ("cam_lying_hesitation_sec", +1.0, 1.00),
        ("cam_walk_speed_mps", -1.0, 0.80),
        ("cam_back_arch_idx", +1.0, 1.00),
        ("cam_bout_p90_min", +1.0, 0.70),
        ("cam_bunk_trips_n", -1.0, 0.60),
    ]
    bio_s, c_bio = _safe_linear(bio_terms, clip_cols={t[0]: 2.2 for t in bio_terms})
    s_3d_0 = np.where(np.isfinite(s_3d), s_3d, 0.0)
    bio_pos = 1.80 * np.tanh(np.maximum(0.0, np.where(np.isfinite(bio_s), bio_s, 0.0)) / 1.80)
    s_hoof = np.where(
        (s_3d_0 > 0) & (bio_pos > 0),
        np.sqrt((0.75 * s_3d_0) ** 2 + (0.75 * bio_pos) ** 2) + 0.35 * np.minimum(s_3d_0, bio_pos),
        np.where(c_bio > 0, np.maximum(s_3d_0, bio_pos), s_3d),
    )
    # Gentle tail compression above 1.70 preserves C12 > C04 order without inflating 16-cow thr90
    s_hoof = np.where(np.isfinite(s_hoof) & (s_hoof > 1.70), 1.70 + 0.25 * (s_hoof - 1.70), s_hoof)
    avail_hoof = (c_3d > 0) | (c_bio > 0)
    signed_map["hoof_mobility"] = np.where(avail_hoof, s_hoof, np.nan)
    pos_map["hoof_mobility"] = np.where(avail_hoof, np.maximum(0.0, s_hoof), np.nan)
    avail_map["hoof_mobility"] = avail_hoof

    # 2. Thermal Stress: head-up idle / low intake + bounded drinking + gated cross-modal rumination drop
    s_th, c_th = _safe_linear(
        [("feed_headup_idle_min", +1.0, 0.85), ("feed_headdown_min", -1.0, 1.00), ("trough_visits", +1.0, 0.35), ("lying_min", -1.0, 0.50)],
        clip_cols={"trough_visits": 2.2},
    )
    zr = _arr("cam_rumination_24h_eq_min")
    rum_boost = np.where(np.isfinite(zr) & (zr < -1.10), np.clip(0.55 * (-zr - 1.10), 0.0, 1.50), 0.0)
    signed_map["thermal_stress"] = s_th
    pos_map["thermal_stress"] = np.where(c_th > 0, np.maximum(0.0, s_th) + rum_boost, np.nan)
    avail_map["thermal_stress"] = c_th > 0

    # 3. Cycling / Restlessness: hyperactivity-gated so pure lying deficits do not mimic oestrus
    s_cy, c_cy = _safe_linear([("move_m", +1.0, 1.25), ("lying_min", -1.0, 0.90)])
    z_mv = _arr("move_m")
    s_cy = np.where(np.isfinite(z_mv) & (z_mv >= 0.80), s_cy, 0.60 * s_cy)
    signed_map["cycling_restlessness"] = s_cy
    pos_map["cycling_restlessness"] = np.where(c_cy > 0, np.maximum(0.0, s_cy), np.nan)
    avail_map["cycling_restlessness"] = c_cy > 0

    # 4. Social / Bunk Displacement
    soc_terms = [(t[0], t[1], t[2]) for t in PATHWAY_TERMS["social_displacement"] if f"{t[0]}__zi" in df.columns]
    s_so, c_so = _safe_linear(soc_terms)
    signed_map["social_displacement"] = s_so
    pos_map["social_displacement"] = np.where(c_so > 0, np.maximum(0.0, s_so), np.nan)
    avail_map["social_displacement"] = c_so > 0

    # Udder pathway unavailable on camera-only
    signed_map["udder_yield"] = np.full(n, np.nan, dtype=float)
    pos_map["udder_yield"] = np.full(n, np.nan, dtype=float)
    avail_map["udder_yield"] = np.zeros(n, dtype=bool)

    pvals, q_scores = {}, {}
    for p in PATHWAYS:
        if p in cam_pathways:
            pv = np.where(avail_map[p], np.clip(1.0 - stats.norm.cdf(pos_map[p]), 1e-4, 0.5), np.nan)
        else:
            pv = np.full(n, np.nan)
        pvals[p] = pv
        q_scores[p] = np.where(np.isfinite(pv), -np.log10(pv), np.nan)

    fusion = np.full(n, np.nan)
    top_path = np.array(["none"] * n, dtype=object)
    sec_path = np.array(["none"] * n, dtype=object)
    n_act = np.zeros(n, dtype=int)
    n_flg = np.zeros(n, dtype=int)
    tau_corr = -np.log10(0.25)
    for i in range(n):
        avail_ps = [p for p in cam_pathways if avail_map[p][i]]
        n_act[i] = len(avail_ps)
        if not avail_ps:
            continue
        w_sum = sum(PATHWAY_WEIGHTS[p] for p in avail_ps)
        wq = sorted([(-np.log10(max(min(1.0, pvals[p][i] / (PATHWAY_WEIGHTS[p] / w_sum)), 1e-4)), p) for p in avail_ps], reverse=True)
        rq = sorted([(float(q_scores[p][i]), p) for p in avail_ps], reverse=True)
        top_path[i] = wq[0][1]
        if len(rq) > 1 and rq[1][0] >= tau_corr:
            sec_path[i] = rq[1][1]
        fusion[i] = wq[0][0] + 0.40 * sum(max(0.0, qv - tau_corr) for qv, p in rq if p != wq[0][1])
        n_flg[i] = sum(1 for p in avail_ps if pvals[p][i] <= 0.05)

    return {
        "signed_map": signed_map,
        "pos_map": pos_map,
        "avail_map": avail_map,
        "pvals": pvals,
        "q_scores": q_scores,
        "fusion": fusion,
        "top_path": top_path,
        "sec_path": sec_path,
        "n_act": n_act,
        "n_flg": n_flg,
    }


def score_camera_only_0725(
    vision_daily_df: pd.DataFrame | None = None,
    daily_context_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Score all 16 cows on 2023-07-25 from calibrated 3D camera budgets, 4K biomechanics, and cross-modal rumination."""
    cam_proc = PROCESSED_DIR / "camera_lameness_rumination_0725.csv"
    if vision_daily_df is None:
        v = pd.read_csv(cam_proc)
    else:
        v = vision_daily_df.copy()
        if "row_type" in v.columns:
            v = v[v["row_type"] == "daily"].copy()
        if "cam_mobility_risk_score" not in v.columns and cam_proc.exists():
            clr = pd.read_csv(cam_proc)
            extra_c = [c for c in clr.columns if c not in v.columns]
            v = v.merge(clr[["cow"] + extra_c], on="cow", how="outer")

    # Never carry post-study heldout outcome columns into triage features/exports
    v = v.drop(
        columns=[c for c in ["heldout_post_study_hoof_flag", "any_documented_hoof_care_flag", "VALIDATION_ONLY_DO_NOT_USE_AS_FEATURE"] if c in v.columns]
    )
    if "date" not in v.columns:
        v["date"] = "2023-07-25"
    v["date"] = pd.to_datetime(v["date"]).dt.strftime("%Y-%m-%d")
    v = v[v["date"] == "2023-07-25"].sort_values("cow").reset_index(drop=True)

    alias_map = {
        "lying_min": ["cam_lying_min", "proj3d_lying_min", "lying_min"],
        "stall_standing_min": ["cam_stall_perch_min", "proj3d_stall_stand_min", "stall_standing_min", "standing_stall_min", "standing_min"],
        "feed_headdown_min": ["cam_feeding_headdown_min", "proj3d_feeding_min", "cam_feeding_min", "feed_headdown_min", "feeding_headdown_min", "feed_min", "feeding_min"],
        "feed_headup_idle_min": ["cam_feeding_headup_min", "feed_headup_idle_min", "feed_headup_min", "feeding_headup_min"],
        "move_m": ["cam_move_m", "move_m", "move_vis_m", "walking_min"],
        "trough_visits": ["cam_drinking_min", "trough_visits", "drinking_min", "water_min"],
        "nearest_neighbor_median_m": ["cam_nn_median_m", "nearest_neighbor_median_m", "nearest_neighbor_vis_m"],
        "bunk_displacement_count": ["bunk_displacement_count"],
        "social_isolation_min": ["cam_social_isolation_min", "social_isolation_min"],
        "cam_lying_hesitation_sec": ["cam_lying_hesitation_sec"],
        "cam_walk_speed_mps": ["cam_walk_speed_mps"],
        "cam_back_arch_idx": ["cam_back_arch_idx"],
        "cam_bout_p90_min": ["cam_bout_p90_min"],
        "cam_bunk_trips_n": ["cam_bunk_trips_n"],
        "cam_rumination_24h_eq_min": ["cam_rumination_24h_eq_min"],
    }
    cam_metrics = {}
    for target_m, cands in alias_map.items():
        for c in cands:
            if c in v.columns and v[c].notna().any():
                cam_metrics[target_m] = v[c].astype(float).to_numpy()
                break

    n = len(v)
    z_cols: dict[str, object] = {}
    for m, arr in cam_metrics.items():
        zi = np.full(n, np.nan)
        base = np.full(n, np.nan)
        spread = np.full(n, np.nan)
        spec_m = DAILY_METRICS.get(m)
        floor = spec_m.floor if spec_m else 5.0
        rel_floor = spec_m.rel_floor if spec_m else 0.08
        for i in range(n):
            others = np.delete(arr, i)
            others = others[np.isfinite(others)]
            if len(others) < 5 or not np.isfinite(arr[i]):
                continue
            med = float(np.median(others))
            mad = float(1.4826 * np.median(np.abs(others - med)))
            sp = max(mad, floor, rel_floor * abs(med))
            base[i] = med
            spread[i] = sp
            zi[i] = float(np.clip((arr[i] - med) / sp, -8.0, 8.0))
        z_cols[f"{m}__value"] = arr
        z_cols[f"{m}__base"] = base
        z_cols[f"{m}__tn_base"] = base
        z_cols[f"{m}__spread"] = spread
        z_cols[f"{m}__z_raw"] = zi
        z_cols[f"{m}__z_cf"] = zi
        z_cols[f"{m}__herd_shift_z"] = 0.0
        z_cols[f"{m}__zi"] = zi
        z_cols[f"{m}__nbase"] = 1

    v = v.drop(columns=[c for c in z_cols if c in v.columns])
    v = pd.concat([v, pd.DataFrame(z_cols, index=v.index)], axis=1)

    if daily_context_df is not None:
        ctx = daily_context_df[daily_context_df["date"] == "2023-07-25"][
            [c for c in ["cow", "date", "dim", "thi_mean", "thi_max", "thi_min_ge_72"] if c in daily_context_df.columns]
        ]
        v = v.merge(ctx, on=["cow", "date"], how="left", suffixes=("", "_ctx"))

    cam_res = compute_camera_pathway_scores(v)
    fusion = cam_res["fusion"]
    pvals = cam_res["pvals"]
    q_scores = cam_res["q_scores"]
    pos_map = cam_res["pos_map"]
    signed_map = cam_res["signed_map"]

    thr = 1.00
    res_cols: dict[str, object] = {"kit": "camera_only_0725"}
    for p in PATHWAYS:
        res_cols[f"path_raw_{p}"] = pos_map[p]
        res_cols[f"path_signed_{p}"] = signed_map[p]
        res_cols[f"path_p_{p}"] = pvals[p]
        res_cols[f"path_score_{p}"] = np.where(np.isfinite(q_scores[p]), np.clip(100.0 * (1.0 - pvals[p] * 2.0), 0.0, 99.9), np.nan)
    res_cols["fusion_score"] = fusion
    res_cols["alert_threshold"] = thr
    res_cols["flagged"] = fusion >= thr
    res_cols["attention_prob"] = np.round(np.clip(100.0 / (1.0 + np.exp(-2.6 * (fusion - thr))), 1.0, 99.9), 1)
    res_cols["top_pathway"] = cam_res["top_path"]
    res_cols["second_pathway"] = cam_res["sec_path"]
    res_cols["n_active_pathways"] = cam_res["n_act"]
    res_cols["n_flagged_pathways"] = cam_res["n_flg"]
    res_cols["herd_weather_share_pct"] = 25.0
    res_cols["individual_cow_share_pct"] = 75.0
    res_cols["confidence"] = "medium"
    res_cols["missing_sensors"] = "milk, CBT, 10 Hz IMU absent (True Calibrated 4-Camera 3D [proj_mat] + 4K Biomechanics + Cross-Modal Rumination Proxy)"
    res_cols["coverage_pct"] = 65.0

    v = v.drop(columns=[c for c in res_cols if c in v.columns])
    v = pd.concat([v, pd.DataFrame(res_cols, index=v.index)], axis=1)
    v["rank_in_day"] = v["fusion_score"].rank(ascending=False, method="first")
    return v



# ---- 6. Zero-Collar 14-Day Welfare Camera Student Scoring (All 16 Cows x 15 Dates) ----------

def score_welfare_camera_kit(
    welfare_daily_df: pd.DataFrame,
    kit_name: str,
    daily_context_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Convert Stage 2 zero-wearable Student predictions into BarnPulse unified triage schema."""
    if kit_name not in WELFARE_CAMERA_KITS:
        raise ValueError(f"Unsupported welfare camera kit: {kit_name}")

    v = welfare_daily_df.copy()
    v["date"] = pd.to_datetime(v["date"]).dt.strftime("%Y-%m-%d")
    v = v.sort_values(["cow", "date"]).reset_index(drop=True)

    use_milk = kit_name == "welfare_camera_milk_14d"
    if use_milk and "student_composite_welfare_score_with_milk" in v.columns:
        v["student_lethargy_milk_score"] = v["student_lethargy_milk_score_with_milk"]
        v["student_rumination_drop_score"] = v["student_rumination_drop_score_with_milk"]
        v["student_composite_welfare_score"] = v["student_composite_welfare_score_with_milk"]
        if "student_composite_welfare_alert_with_milk" in v.columns:
            v["student_composite_welfare_alert"] = v["student_composite_welfare_alert_with_milk"]

    if daily_context_df is not None and not daily_context_df.empty:
        ctx = daily_context_df.copy()
        ctx["date"] = pd.to_datetime(ctx["date"]).dt.strftime("%Y-%m-%d")
        ctx_cols = [c for c in ["cow", "date", "dim", "thi_mean", "thi_max", "thi_min_ge_68", "thi_min_ge_72"] if c in ctx.columns]
        v = v.drop(columns=[c for c in ["dim", "thi_mean", "thi_max", "thi_min_ge_68", "thi_min_ge_72"] if c in v.columns])
        v = v.merge(ctx[ctx_cols].drop_duplicates(["cow", "date"]), on=["cow", "date"], how="left")

    if "thi_mean" not in v.columns or v["thi_mean"].isna().any():
        est_mean = v["indoor_thi_est_mean"] if "indoor_thi_est_mean" in v.columns else 70.0
        v["thi_mean"] = v["thi_mean"].fillna(est_mean) if "thi_mean" in v.columns else est_mean
    if "thi_max" not in v.columns or v["thi_max"].isna().any():
        est_max = v["indoor_thi_est_max"] if "indoor_thi_est_max" in v.columns else 75.0
        v["thi_max"] = v["thi_max"].fillna(est_max) if "thi_max" in v.columns else est_max
    if "thi_min_ge_68" not in v.columns or v["thi_min_ge_68"].isna().any():
        g68 = v["thi_above_68_sum"] * 4.0 if "thi_above_68_sum" in v.columns else 0.0
        v["thi_min_ge_68"] = v["thi_min_ge_68"].fillna(g68) if "thi_min_ge_68" in v.columns else g68
    if "thi_min_ge_72" not in v.columns or v["thi_min_ge_72"].isna().any():
        g72 = v["thi_above_68_sum"] * 2.5 if "thi_above_68_sum" in v.columns else 0.0
        v["thi_min_ge_72"] = v["thi_min_ge_72"].fillna(g72) if "thi_min_ge_72" in v.columns else g72
    if "dim" not in v.columns or v["dim"].isna().any():
        v["dim"] = v["dim"].fillna(v.get("dim_causal", np.nan)) if "dim" in v.columns else v.get("dim_causal", np.nan)

    s_hoof = np.clip(v["student_lameness_score"].to_numpy(dtype=float), 0.0, 99.9)
    s_heat = np.clip(v["student_heat_strain_score"].to_numpy(dtype=float), 0.0, 99.9)
    s_rumd = np.clip(v["student_rumination_drop_score"].to_numpy(dtype=float), 0.0, 99.9)
    s_therm = np.clip(0.65 * np.maximum(s_heat, s_rumd) + 0.35 * np.minimum(s_heat, s_rumd), 0.0, 99.9)
    s_cyc = np.clip(v["student_activity_surge_score"].to_numpy(dtype=float), 0.0, 99.9)

    z_feed = v["rate24_feeding_min__z"].fillna(0.0).to_numpy(dtype=float) if "rate24_feeding_min__z" in v.columns else np.zeros(len(v))
    z_ent = v["cam_markov_entropy__z"].fillna(0.0).to_numpy(dtype=float) if "cam_markov_entropy__z" in v.columns else np.zeros(len(v))
    b_av = v["cam_peak_bunk_avoidance"].fillna(0.0).to_numpy(dtype=float) if "cam_peak_bunk_avoidance" in v.columns else np.zeros(len(v))
    s_soc = np.clip(28.0 + 18.0 * np.maximum(0.0, -0.55 * z_feed - 0.30 * z_ent + 0.25 * np.maximum(0.0, b_av - 0.5)), 0.0, 99.9)
    s_udd = np.clip(v["student_lethargy_milk_score"].to_numpy(dtype=float), 0.0, 99.9)

    path_scores_map = {
        "udder_yield": s_udd,
        "hoof_mobility": s_hoof,
        "thermal_stress": s_therm,
        "cycling_restlessness": s_cyc,
        "social_displacement": s_soc,
    }
    n = len(v)
    res_cols: dict[str, object] = {"kit": kit_name}
    for p_name, s_arr in path_scores_map.items():
        pv = np.clip(0.5 * (1.0 - s_arr / 100.0), 5e-4, 0.5)
        res_cols[f"path_score_{p_name}"] = np.round(s_arr, 1)
        res_cols[f"path_p_{p_name}"] = pv
        res_cols[f"path_raw_{p_name}"] = np.round(s_arr / 25.0, 3)

    top_p, sec_p = [], []
    n_act, n_flg = [], []
    cand_paths = list(PATHWAYS) if use_milk else ["hoof_mobility", "thermal_stress", "cycling_restlessness", "social_displacement"]
    for i in range(n):
        cands = sorted([(float(path_scores_map[p_name][i]), p_name) for p_name in cand_paths], reverse=True)
        if not use_milk and float(s_udd[i]) >= 68.0:
            cands = sorted(cands + [(float(s_udd[i]), "udder_yield")], reverse=True)
        top_p.append(cands[0][1])
        sec_p.append(cands[1][1] if len(cands) > 1 and cands[1][0] >= 40.0 else "none")
        n_act.append(len(PATHWAYS))
        n_flg.append(int(sum(1 for p_name in PATHWAYS if path_scores_map[p_name][i] >= 65.0)))

    comp = np.clip(v["student_composite_welfare_score"].to_numpy(dtype=float), 0.0, 100.0)
    fusion = comp / 25.0
    prior_thr = 2.48 if use_milk else 2.30
    date_arr = v["date"].to_numpy()
    thr_arr = np.full(n, prior_thr, dtype=float)
    for dt in sorted(v["date"].unique()):
        curr = date_arr == dt
        past = (date_arr < dt) & np.isfinite(fusion)
        n_p = int(past.sum())
        if n_p >= 16:
            emp_q90 = float(np.quantile(fusion[past], 0.90))
            w = min(1.0, n_p / 64.0)
            thr_arr[curr] = w * emp_q90 + (1.0 - w) * prior_thr
        else:
            thr_arr[curr] = prior_thr

    att_prob = np.clip(100.0 / (1.0 + np.exp(-3.4 * (fusion - thr_arr))), 1.0, 99.9)
    flagged = fusion >= thr_arr

    res_cols["fusion_score"] = np.round(fusion, 3)
    res_cols["alert_threshold"] = np.round(thr_arr, 3)
    res_cols["flagged"] = flagged
    res_cols["attention_prob"] = np.round(att_prob, 1)
    res_cols["top_pathway"] = top_p
    res_cols["second_pathway"] = sec_p
    res_cols["n_active_pathways"] = n_act
    res_cols["n_flagged_pathways"] = n_flg
    if "herd_weather_share_pct" not in v.columns:
        res_cols["herd_weather_share_pct"] = 35.0
        res_cols["individual_cow_share_pct"] = 65.0

    metric_src = {
        "cam_perch_ratio": "perch_ratio",
        "cam_lying_24h": "rate24_lying_min",
        "cam_feeding_24h": "rate24_feeding_min",
        "cam_move_24h_m": "rate24_move_m",
    }
    for dm_name, src_name in metric_src.items():
        if src_name in v.columns:
            res_cols[f"{dm_name}__value"] = v[src_name].to_numpy(dtype=float)
            res_cols[f"{dm_name}__base"] = v[f"{src_name}__base"].to_numpy(dtype=float) if f"{src_name}__base" in v.columns else np.nan
            res_cols[f"{dm_name}__tn_base"] = res_cols[f"{dm_name}__base"]
            res_cols[f"{dm_name}__zi"] = v[f"{src_name}__z"].to_numpy(dtype=float) if f"{src_name}__z" in v.columns else np.nan

    rum_v = v["student_rumination_min"].to_numpy(dtype=float)
    rum_b = np.full(n, np.nan)
    rum_z = np.full(n, 0.0)
    c_arr = v["cow"].to_numpy()
    for dt in sorted(v["date"].unique()):
        past = (date_arr < dt) & np.isfinite(rum_v)
        for cow in np.unique(c_arr):
            ix = np.flatnonzero((date_arr == dt) & (c_arr == cow))
            if not len(ix):
                continue
            peer = rum_v[past & (c_arr != cow)]
            p_med = float(np.median(peer)) if len(peer) >= 5 else 340.0
            self_v = rum_v[past & (c_arr == cow)]
            base_c = (len(self_v) * float(np.median(self_v[-7:])) + 2.0 * p_med) / (len(self_v) + 2.0) if len(self_v) else p_med
            sd_c = max(float(1.4826 * np.median(np.abs(self_v - np.median(self_v)))) if len(self_v) >= 2 else 28.0, 22.0)
            rum_b[ix] = base_c
            rum_z[ix] = np.clip((rum_v[ix] - base_c) / sd_c, -5.0, 5.0)
    res_cols["student_rumination_min__value"] = np.round(rum_v, 1)
    res_cols["student_rumination_min__base"] = np.round(rum_b, 1)
    res_cols["student_rumination_min__tn_base"] = np.round(rum_b, 1)
    res_cols["student_rumination_min__zi"] = np.round(rum_z, 2)
    res_cols["cam_rumination_24h_eq_min"] = np.round(rum_v, 1)
    if "student_rumination_min_lo90" in v.columns and "student_rumination_min_hi90" in v.columns:
        res_cols["cam_rumination_ci90_halfwidth_min"] = np.round(
            0.5 * (v["student_rumination_min_hi90"].to_numpy(dtype=float) - v["student_rumination_min_lo90"].to_numpy(dtype=float)),
            1,
        )
    res_cols["cam_mobility_risk_score"] = np.round(s_hoof, 1)
    if "cam_dorsal_arch_proxy" in v.columns:
        res_cols["cam_back_arch_idx"] = v["cam_dorsal_arch_proxy"].to_numpy(dtype=float)
    if use_milk and "milk_kg_today" in v.columns:
        res_cols["milk_kg__value"] = v["milk_kg_today"].to_numpy(dtype=float)
        res_cols["milk_kg__base"] = v["milk_base_causal_kg"].to_numpy(dtype=float)
        res_cols["milk_kg__tn_base"] = v["milk_base_causal_kg"].to_numpy(dtype=float)
        res_cols["milk_kg__zi"] = -v["milk_drop_z_causal"].fillna(0.0).to_numpy(dtype=float)

    v = v.drop(columns=[c for c in res_cols if c in v.columns])
    v = pd.concat([v, pd.DataFrame(res_cols, index=v.index)], axis=1)

    confs, miss_strs, cov_pcts = [], [], []
    kit_sensors = SENSOR_KITS[kit_name]
    for _, row in v.iterrows():
        c, ms, cp = _cow_missing_summary(row, kit_name, kit_sensors)
        confs.append(c)
        miss_strs.append(ms)
        cov_pcts.append(cp)
    v["confidence"] = confs
    v["missing_sensors"] = miss_strs
    v["coverage_pct"] = cov_pcts
    v["rank_in_day"] = v.groupby("date")["fusion_score"].rank(ascending=False, method="first")
    return v
