"""Stage 1 Non-Camera Multi-Sensor Stressor Teacher (BarnPulse / Morning Herd Check).

Strictly non-camera and strictly zero-leakage privileged multi-sensor teacher used
ONLY during Stage 2 training and offline evaluation:
- Allowed inputs: enriched_hourly.csv, enriched_daily.csv, imu_rumination_hourly.csv,
  imu_rumination_daily.csv, and lifecycle_context.csv (all causal <= date).
- Forbidden inputs/columns: ZERO camera/vision tables, ZERO post_study_outcomes.csv
  or future (> date) columns.
- Causality: Every circadian, thermal, and cow-deviation baseline on date d uses
  strictly past observations (date < d) + leave-one-cow-out (cow != i) structural
  Ridge slopes, falling back cleanly on days 1-2 (and unseen hours) to strictly
  <= date Leave-One-Cow-Out cohort hour-of-day priors so all study days and valid
  hours carry continuous, leak-free stressor scores (0-100) and calibrated binary
  alert flags (@10% normal-day FPR).
- Non-diagnostic framing: Emits continuous behavioral stressor proxy targets for
  subsequent visual distillation; never makes clinical veterinary diagnoses.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PROCESSED_DIR = (Path(__file__).resolve().parents[1] / "work/processed")

ALLOWED_INPUT_FILES = {
    "enriched_hourly.csv",
    "enriched_daily.csv",
    "imu_rumination_hourly.csv",
    "imu_rumination_daily.csv",
    "lifecycle_context.csv",
}

FORBIDDEN_SUBSTRINGS = (
    "camera_",
    "vision_",
    "proj3d",
    "cam_",
    "post_study",
    "validation_only",
    "heldout",
)

HOURLY_TEACHER_SPECS: dict[str, dict[str, Any]] = {
    "cbt_mean_c": {
        "raw": "cbt_mean_c", "obs": "cbt_minutes", "min_obs": 20.0,
        "rate60": False, "bounds": (35.0, 42.0), "min_scale": 0.12, "cool": True,
    },
    "cbt_p95_c": {
        "raw": "cbt_p95_c", "obs": "cbt_minutes", "min_obs": 20.0,
        "rate60": False, "bounds": (35.0, 42.5), "min_scale": 0.14, "cool": True,
    },
    "lying_min": {
        "raw": "lying_min", "obs": "lying_minutes_obs", "min_obs": 20.0,
        "rate60": True, "bounds": (0.0, 60.0), "min_scale": 6.0, "cool": False,
    },
    "lying_bouts": {
        "raw": "lying_bouts", "obs": "lying_minutes_obs", "min_obs": 20.0,
        "rate60": True, "bounds": (0.0, 12.0), "min_scale": 0.45, "cool": False,
    },
    "stall_standing_min": {
        "raw": "stall_standing_min", "obs": "uwb_obs_min", "min_obs": 12.0,
        "rate60": True, "bounds": (0.0, 60.0), "min_scale": 3.5, "cool": False,
    },
    "stalls_min": {
        "raw": "stalls_min", "obs": "uwb_obs_min", "min_obs": 12.0,
        "rate60": True, "bounds": (0.0, 60.0), "min_scale": 6.0, "cool": False,
    },
    "perch_ratio": {
        "raw": "perch_ratio", "obs": "stalls_min", "min_obs": 5.0,
        "rate60": False, "bounds": (0.0, 1.0), "min_scale": 0.10, "cool": False,
    },
    "move_m": {
        "raw": "move_m", "obs": "uwb_obs_min", "min_obs": 12.0,
        "rate60": True, "bounds": (0.0, 1500.0), "min_scale": 14.0, "cool": False,
    },
    "alley_min": {
        "raw": "alley_min", "obs": "uwb_obs_min", "min_obs": 12.0,
        "rate60": True, "bounds": (0.0, 60.0), "min_scale": 3.5, "cool": False,
    },
    "neck_activity": {
        "raw": "neck_activity", "obs": "uwb_obs_min", "min_obs": 12.0,
        "rate60": False, "bounds": (0.0, 10.0), "min_scale": 0.14, "cool": False,
    },
    "feed_headdown_min": {
        "raw": "feed_headdown_min", "obs": "uwb_obs_min", "min_obs": 12.0,
        "rate60": True, "bounds": (0.0, 60.0), "min_scale": 3.5, "cool": False,
    },
    "feed_headup_idle_min": {
        "raw": "feed_headup_idle_min", "obs": "uwb_obs_min", "min_obs": 12.0,
        "rate60": True, "bounds": (0.0, 60.0), "min_scale": 2.0, "cool": False,
    },
    "trough_visits": {
        "raw": "trough_visits", "obs": "uwb_obs_min", "min_obs": 12.0,
        "rate60": True, "bounds": (0.0, 20.0), "min_scale": 0.55, "cool": False,
    },
    "bunk_displacement_count": {
        "raw": "bunk_displacement_count", "obs": "uwb_obs_min", "min_obs": 12.0,
        "rate60": True, "bounds": (0.0, 20.0), "min_scale": 0.35, "cool": False,
    },
    "social_isolation_min": {
        "raw": "social_isolation_min", "obs": "uwb_obs_min", "min_obs": 12.0,
        "rate60": True, "bounds": (0.0, 60.0), "min_scale": 4.0, "cool": False,
    },
    "imu_rumination_min": {
        "raw": "imu_rumination_min", "obs": "imu_valid_minutes", "min_obs": 20.0,
        "rate60": True, "bounds": (0.0, 60.0), "min_scale": 6.5, "cool": False,
    },
}


def _assert_no_forbidden_columns(df: pd.DataFrame, table_name: str) -> None:
    """Enforce zero camera columns and zero held-out/post-study leakage columns."""
    bad = [
        c for c in df.columns
        if any(tok in str(c).lower() for tok in FORBIDDEN_SUBSTRINGS)
    ]
    if bad:
        raise ValueError(f"Forbidden camera/leakage columns detected in {table_name}: {bad}")


def _verify_input_paths(paths: list[Path]) -> None:
    """Verify only strictly permitted non-camera input files are read."""
    for p in paths:
        if p.name not in ALLOWED_INPUT_FILES or any(
            tok in str(p).lower() for tok in FORBIDDEN_SUBSTRINGS
        ):
            raise ValueError(f"Disallowed input path for Stage 1 non-camera teacher: {p}")


def _robust_mad(x: np.ndarray, floor: float) -> float:
    """Compute MAD-based Gaussian-equivalent scale with floor."""
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return floor
    med = float(np.median(x))
    mad = float(1.4826 * np.median(np.abs(x - med)))
    return max(mad, floor)


def _winsorized_mean(x: np.ndarray, q_lo: float = 5.0, q_hi: float = 95.0) -> float:
    """Compute winsorized mean over finite values."""
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return 0.0
    if len(x) < 10:
        return float(np.mean(x))
    lo, hi = np.percentile(x, [q_lo, q_hi])
    return float(np.mean(np.clip(x, lo, hi)))


def _design_matrix(df: pd.DataFrame, neutral_thi: bool = False) -> np.ndarray:
    """Build 8-column circadian harmonic + lagged THI design matrix."""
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


def _load_non_camera_inputs(processed_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and reconcile all allowed non-camera datasets."""
    paths = [
        processed_dir / "enriched_hourly.csv",
        processed_dir / "enriched_daily.csv",
        processed_dir / "imu_rumination_hourly.csv",
        processed_dir / "imu_rumination_daily.csv",
        processed_dir / "lifecycle_context.csv",
    ]
    _verify_input_paths(paths)
    eh = pd.read_csv(paths[0])
    ed = pd.read_csv(paths[1])
    ih = pd.read_csv(paths[2])
    idly = pd.read_csv(paths[3])
    lc = pd.read_csv(paths[4])

    for name, frame in [
        ("enriched_hourly", eh), ("enriched_daily", ed),
        ("imu_rumination_hourly", ih), ("imu_rumination_daily", idly),
        ("lifecycle_context", lc),
    ]:
        _assert_no_forbidden_columns(frame, name)

    eh["_time_dt"] = pd.to_datetime(eh["time"], utc=False).dt.tz_convert("America/Chicago")
    eh["date"] = eh["date"].astype(str)
    eh["hour"] = eh["hour"].astype(int)
    ih["date"] = ih["date"].astype(str)
    ih["hour"] = ih["hour"].astype(int)
    imu_hr_cols = [c for c in ["imu_rumination_min", "imu_rumination_prob_sum", "imu_mast_prominence", "imu_valid_minutes"] if c in ih.columns]
    eh = eh.drop(columns=[c for c in imu_hr_cols if c in eh.columns], errors="ignore")
    eh = eh.merge(ih[["cow", "date", "hour"] + imu_hr_cols], on=["cow", "date", "hour"], how="left")

    ed["date"] = ed["date"].astype(str)
    idly["date"] = idly["date"].astype(str)
    imu_day_cols = [c for c in idly.columns if c not in {"cow", "date"}]
    ed = ed.drop(columns=[c for c in imu_day_cols if c in ed.columns], errors="ignore")
    ed = ed.merge(idly[["cow", "date"] + imu_day_cols], on=["cow", "date"], how="left")

    eh = eh.sort_values(["cow", "date", "hour"]).reset_index(drop=True)
    eh["thi_lag_5h"] = eh["thi_lag_5h"].fillna(eh["thi"])
    eh["uwb_obs_min"] = np.clip(eh["uwb_samples"].fillna(0.0) / 4.0, 0.0, 60.0)
    eh["perch_ratio"] = np.where(
        eh["stalls_min"].fillna(0.0) >= 5.0,
        np.clip(eh["stall_standing_min"] / eh["stalls_min"].clip(lower=1.0), 0.0, 1.0),
        np.nan,
    )

    lc["date"] = lc["date"].astype(str)
    lc["pregnant_flag"] = (lc["repro_status"].astype(str) == "Pregnant").astype(int)
    lc["dnb_flag"] = lc["dnb_flag"].fillna(0).astype(int)
    lc_cols = [
        "cow", "date", "dim", "repro_status", "dnb_flag", "pregnant_flag",
        "days_since_last_bred", "lockup_flag_today", "prior_lame_count",
        "prior_sole_fracture_flag", "prior_mastitis_count", "prior_ketosis_flag",
    ]
    lc_sub = lc[lc_cols].copy()

    ed = ed.merge(lc_sub, on=["cow", "date"], how="left", suffixes=("", "_lc"))
    if "dim_lc" in ed.columns:
        ed["dim"] = ed["dim"].fillna(ed["dim_lc"])
        ed = ed.drop(columns=["dim_lc"])
    ed = ed.sort_values(["cow", "date"]).reset_index(drop=True)

    eh = eh.merge(lc_sub, on=["cow", "date"], how="left")
    eh = eh.sort_values(["cow", "date", "hour"]).reset_index(drop=True)
    return eh, ed


def _fit_causal_hourly_channels(wh: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """Compute strictly causal (< date, plus Day 1-2 LOCO hour-of-day priors) z_within and z_peer."""
    df = wh.sort_values(["cow", "date", "hour"]).reset_index(drop=True)
    n = len(df)
    dates = sorted(df["date"].unique())
    cows = sorted(df["cow"].unique())
    date_dt = pd.to_datetime(df["date"])
    X_thi = _design_matrix(df, neutral_thi=False)
    X_cool = _design_matrix(df, neutral_thi=True)
    feat_ok = np.isfinite(X_thi).all(axis=1)

    date_arr = df["date"].to_numpy()
    cow_arr = df["cow"].to_numpy()
    hour_arr = df["hour"].to_numpy(dtype=int)
    thi_arr = df["thi"].to_numpy(dtype=float)

    out: dict[str, dict[str, np.ndarray]] = {}
    for ch, spec in HOURLY_TEACHER_SPECS.items():
        raw = df[spec["raw"]].to_numpy(dtype=float)
        obs = df[spec["obs"]].fillna(0.0).to_numpy(dtype=float)
        valid = np.isfinite(raw) & (obs >= spec["min_obs"]) & feat_ok
        if spec["rate60"]:
            y = raw * (60.0 / np.clip(obs, 1.0, 60.0))
        else:
            y = raw.copy()
        lo_b, hi_b = spec["bounds"]
        y = np.clip(y, lo_b, hi_b)

        z_within = np.full(n, np.nan)
        z_peer = np.full(n, np.nan)
        base_within = np.full(n, np.nan)
        base_peer = np.full(n, np.nan)
        obs_rate = np.where(valid, y, np.nan)

        min_scale = float(spec["min_scale"])
        is_cool = bool(spec["cool"])
        resid_peer_all = np.full(n, np.nan)
        resid_within_all = np.full(n, np.nan)

        for d in dates:
            d_ts = pd.Timestamp(d)
            d_m10 = d_ts - pd.Timedelta(days=10)
            past_pool = valid & (date_arr < d)
            n_uhours = int(len(np.unique(hour_arr[past_pool]))) if past_pool.any() else 0
            le_pool = valid & (date_arr <= d)

            for cow in cows:
                curr_mask = (date_arr == d) & (cow_arr == cow) & feat_ok
                if not curr_mask.any():
                    continue
                curr_idx = np.flatnonzero(curr_mask)
                loco_past = past_pool & (cow_arr != cow)

                ridge_ready = loco_past.sum() >= 72 and n_uhours >= 20
                if ridge_ready:
                    reg = Ridge(alpha=15.0, fit_intercept=True)
                    reg.fit(X_thi[loco_past], y[loco_past])
                    X_eval = X_cool if is_cool else X_thi
                    g_curr = reg.predict(X_eval[curr_idx])
                    hr_past_counts = np.array([
                        int((loco_past & (hour_arr == hour_arr[ix])).sum()) for ix in curr_idx
                    ])
                else:
                    reg = None
                    g_curr = np.full(len(curr_idx), np.nan)
                    hr_past_counts = np.zeros(len(curr_idx), dtype=int)

                loco_le = le_pool & (cow_arr != cow)
                for pos, ix in enumerate(curr_idx):
                    if ridge_ready and hr_past_counts[pos] >= 9:
                        continue
                    h_ix = hour_arr[ix]
                    peer_h = loco_le & (hour_arr == h_ix)
                    if is_cool:
                        peer_cool = peer_h & (thi_arr < 72.0)
                        if peer_cool.sum() >= 3:
                            peer_h = peer_cool
                    if peer_h.sum() < 3:
                        dh = np.minimum(np.abs(hour_arr - h_ix), 24 - np.abs(hour_arr - h_ix))
                        peer_h = loco_le & (dh <= 1)
                    if peer_h.sum() == 0:
                        peer_h = loco_le
                    prior_h = float(np.median(y[peer_h])) if peer_h.any() else 0.0
                    if not ridge_ready or hr_past_counts[pos] == 0 or not np.isfinite(g_curr[pos]):
                        g_curr[pos] = prior_h
                    else:
                        w_ridge = hr_past_counts[pos] / 9.0
                        g_curr[pos] = w_ridge * g_curr[pos] + (1.0 - w_ridge) * prior_h

                g_curr = np.clip(g_curr, lo_b, hi_b)

                past_self = valid & (cow_arr == cow) & (date_arr < d) & (date_dt >= d_m10).to_numpy()
                if past_self.any():
                    if is_cool:
                        cool_self = past_self & (thi_arr < 72.0)
                        use_self = cool_self if cool_self.sum() >= 6 else past_self
                    else:
                        use_self = past_self
                    if reg is not None:
                        X_eval_self = X_cool[use_self] if is_cool else X_thi[use_self]
                        g_self = reg.predict(X_eval_self)
                    else:
                        g_self = base_peer[use_self]
                        miss_g = ~np.isfinite(g_self)
                        if miss_g.any():
                            g_self[miss_g] = float(np.median(y[use_self]))
                    r_self = y[use_self] - g_self
                    k_shr = 18.0 if not is_cool else 12.0
                    b_self = (len(r_self) / (len(r_self) + k_shr)) * _winsorized_mean(r_self)
                else:
                    b_self = 0.0

                w_curr = np.clip(g_curr + b_self, lo_b, hi_b)
                base_peer[curr_idx] = g_curr
                base_within[curr_idx] = w_curr

                past_peer_res = resid_peer_all[valid & (date_arr < d) & (cow_arr != cow)]
                past_peer_res = past_peer_res[np.isfinite(past_peer_res)]
                if len(past_peer_res) >= 24:
                    sd_p = _robust_mad(past_peer_res, min_scale)
                else:
                    sd_p = _robust_mad(
                        y[loco_le] - float(np.median(y[loco_le])) if loco_le.any() else np.array([]),
                        min_scale,
                    )

                past_w_self = resid_within_all[valid & (date_arr < d) & (cow_arr == cow)]
                past_w_self = past_w_self[np.isfinite(past_w_self)]
                past_w_herd = resid_within_all[valid & (date_arr < d) & (cow_arr != cow)]
                past_w_herd = past_w_herd[np.isfinite(past_w_herd)]
                sd_h = _robust_mad(past_w_herd, min_scale) if len(past_w_herd) >= 24 else sd_p
                if len(past_w_self) >= 12:
                    sd_i = _robust_mad(past_w_self, min_scale)
                    nc = float(len(past_w_self))
                    sd_w = (nc * sd_i + 36.0 * sd_h) / (nc + 36.0)
                else:
                    sd_w = sd_h

                cv_mask = valid[curr_idx]
                if cv_mask.any():
                    v_ix = curr_idx[cv_mask]
                    rp = y[v_ix] - g_curr[cv_mask]
                    rw = y[v_ix] - w_curr[cv_mask]
                    resid_peer_all[v_ix] = rp
                    resid_within_all[v_ix] = rw
                    z_peer[v_ix] = np.clip(rp / sd_p, -6.0, 6.0)
                    z_within[v_ix] = np.clip(rw / sd_w, -6.0, 6.0)

        out[ch] = {
            "obs": obs_rate,
            "valid": valid,
            "base_peer": base_peer,
            "base_within": base_within,
            "z_peer": z_peer,
            "z_within": z_within,
        }
    return out


def _causal_milk_drop_z(ed: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal (< d) + LOCO THI-adjusted daily milk drop across all 16 cows."""
    d = ed.sort_values(["cow", "date"]).reset_index(drop=True).copy()
    d_thi = d[["date", "thi_mean", "thi_max"]].drop_duplicates("date").sort_values("date")
    d_thi["thi_mean_lag1"] = d_thi["thi_mean"].shift(1).fillna(d_thi["thi_mean"])
    d_thi["thi_max_lag1"] = d_thi["thi_max"].shift(1).fillna(d_thi["thi_max"])
    d = d.merge(d_thi[["date", "thi_mean_lag1", "thi_max_lag1"]], on="date", how="left")

    n = len(d)
    milk = d["milk_kg"].to_numpy(dtype=float)
    cow_arr = d["cow"].to_numpy()
    date_arr = d["date"].to_numpy()
    dates = sorted(d["date"].unique())

    past_med = np.full(n, np.nan)
    n_past_arr = np.zeros(n, dtype=int)
    for cow in d["cow"].unique():
        ix = np.flatnonzero(cow_arr == cow)
        ix = sorted(ix, key=lambda i: date_arr[i])
        for k, row_i in enumerate(ix):
            hist = milk[ix[max(0, k - 7):k]]
            hist = hist[np.isfinite(hist)]
            n_past_arr[row_i] = len(hist)
            if len(hist) >= 1:
                past_med[row_i] = float(np.median(hist))

    raw_anom = milk - past_med
    feat_cols = ["thi_mean", "thi_mean_lag1", "thi_max_lag1"]
    X_feat = (d[feat_cols].to_numpy(dtype=float) - 68.0) / 10.0
    milk_base = np.copy(past_med)

    for dt in dates:
        tr = (date_arr < dt) & np.isfinite(raw_anom) & np.isfinite(X_feat).all(axis=1)
        if tr.sum() < 20:
            continue
        for cow in d.loc[date_arr == dt, "cow"].unique():
            curr = (date_arr == dt) & (cow_arr == cow) & np.isfinite(past_med) & np.isfinite(X_feat).all(axis=1)
            loco = tr & (cow_arr != cow)
            if not curr.any() or loco.sum() < 20:
                continue
            reg = Ridge(alpha=30.0, fit_intercept=True).fit(X_feat[loco], raw_anom[loco])
            shift = reg.predict(X_feat[curr])
            milk_base[curr] = np.maximum(1.0, past_med[curr] + shift)

    resid = np.where(np.isfinite(milk) & np.isfinite(milk_base), milk - milk_base, np.nan)
    z_milk_drop = np.zeros(n, dtype=float)
    spread_arr = np.full(n, np.nan)
    for dt in dates:
        past_r = resid[date_arr < dt]
        past_r = past_r[np.isfinite(past_r)]
        sh = _robust_mad(past_r, 1.8) if len(past_r) >= 10 else 2.4
        for cow in d.loc[date_arr == dt, "cow"].unique():
            curr_idx = np.flatnonzero((date_arr == dt) & (cow_arr == cow))
            for ix in curr_idx:
                if not np.isfinite(milk_base[ix]) or not np.isfinite(milk[ix]):
                    z_milk_drop[ix] = 0.0
                    spread_arr[ix] = sh
                    continue
                self_r = resid[(date_arr < dt) & (cow_arr == cow)]
                self_r = self_r[np.isfinite(self_r)]
                si = _robust_mad(self_r, 1.8) if len(self_r) >= 2 else sh
                nc = float(len(self_r))
                sp = max((nc * si + 4.0 * sh) / (nc + 4.0), 1.8, 0.05 * milk_base[ix])
                spread_arr[ix] = sp
                shrink_d2 = min(1.0, n_past_arr[ix] / 2.0)
                z_milk_drop[ix] = float(np.clip(-resid[ix] / sp * shrink_d2, -5.0, 6.0))

    return pd.DataFrame({
        "cow": d["cow"],
        "date": d["date"],
        "teacher_milk_kg": milk,
        "teacher_milk_base_kg": np.where(np.isfinite(milk_base), milk_base, milk),
        "teacher_milk_drop_z": z_milk_drop,
        "teacher_milk_spread_kg": spread_arr,
        "milk_has_baseline": (n_past_arr >= 1).astype(int),
    })


def _causal_standardize_and_score(
    raw_idx: np.ndarray,
    dates_col: np.ndarray,
    cows_col: np.ndarray,
    valid_mask: np.ndarray,
    thi_col: np.ndarray | None = None,
    normal_max_thi: float = 78.0,
    cal_pool_mask: np.ndarray | None = None,
    min_sd: float = 0.45,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal standardization -> smooth 0-100 logistic score & @10% normal-day alert."""
    n = len(raw_idx)
    z_std = np.full(n, np.nan)
    score = np.full(n, np.nan)
    alert = np.zeros(n, dtype=float)
    alert[~valid_mask] = np.nan

    cal_ok = valid_mask if cal_pool_mask is None else (valid_mask & cal_pool_mask)
    dates = sorted(np.unique(dates_col))
    cows = sorted(np.unique(cows_col))

    for d in dates:
        past_cal = cal_ok & (dates_col < d)
        le_cal = cal_ok & (dates_col <= d)
        for cow in cows:
            curr_idx = np.flatnonzero((dates_col == d) & (cows_col == cow) & valid_mask)
            if len(curr_idx) == 0:
                continue
            pool = past_cal & (cows_col != cow)
            if pool.sum() >= 24:
                vals = raw_idx[pool]
                if thi_col is not None:
                    calm = vals[thi_col[pool] < normal_max_thi]
                    if len(calm) >= 20:
                        vals = calm
            else:
                peer_le = le_cal & (cows_col != cow)
                vals = raw_idx[peer_le] if peer_le.sum() >= 5 else np.array([])
            vals = vals[np.isfinite(vals)]
            if len(vals) < 6:
                med0, sd0 = 0.0, max(min_sd, 0.85)
            else:
                med0 = float(np.median(vals))
                q_hi = float(np.quantile(vals, 0.90)) if len(vals) >= 10 else float(np.max(vals))
                calm_vals = vals[vals <= q_hi]
                if len(calm_vals) >= 6:
                    sym_mad = float(1.4826 * np.median(np.abs(calm_vals - med0)))
                    iqr_sd = float((np.quantile(calm_vals, 0.75) - np.quantile(calm_vals, 0.25)) / 1.349)
                    sd0 = max(sym_mad, iqr_sd, min_sd)
                else:
                    sd0 = _robust_mad(vals, min_sd)
            zc = np.clip((raw_idx[curr_idx] - med0) / sd0, -4.0, 6.0)
            z_std[curr_idx] = zc
            score[curr_idx] = 100.0 / (1.0 + np.exp(-1.35 * (zc - 0.85)))

    default_thr = float(100.0 / (1.0 + np.exp(-1.35 * (1.2816 - 0.85))))
    for d in dates:
        past_cal = cal_ok & (dates_col < d) & np.isfinite(score)
        le_cal = cal_ok & (dates_col <= d) & np.isfinite(score)
        for cow in cows:
            curr_idx = np.flatnonzero((dates_col == d) & (cows_col == cow) & valid_mask & np.isfinite(score))
            if len(curr_idx) == 0:
                continue
            pool = past_cal & (cows_col != cow)
            if pool.sum() >= 24:
                s_pool = score[pool]
                if thi_col is not None:
                    s_calm = s_pool[thi_col[pool] < normal_max_thi]
                    if len(s_calm) >= 20:
                        s_pool = s_calm
                emp_q90 = float(np.quantile(s_pool, 0.90))
                w = min(1.0, len(s_pool) / 80.0)
                thr = float(np.clip(w * emp_q90 + (1.0 - w) * default_thr, 60.0, 84.0))
            else:
                peer_le = le_cal & (cows_col != cow)
                if peer_le.sum() >= 10:
                    emp_q90 = float(np.quantile(score[peer_le], 0.90))
                    thr = float(np.clip(0.35 * emp_q90 + 0.65 * default_thr, 58.0, 78.0))
                else:
                    thr = default_thr
            alert[curr_idx] = (score[curr_idx] >= thr).astype(float)

    return z_std, np.round(score, 2), alert


def _causal_trailing_ema(df: pd.DataFrame, vals: np.ndarray, valid: np.ndarray, alpha: float = 0.50) -> np.ndarray:
    """Strictly within-cow causal trailing EMA (never looks forward; resets across gaps)."""
    out = np.copy(vals)
    times = pd.to_datetime(df["_time_dt"])
    for cow in df["cow"].unique():
        ix = np.flatnonzero((df["cow"] == cow).to_numpy())
        ema = np.nan
        prev_t = None
        for row_i in ix:
            if not valid[row_i] or not np.isfinite(vals[row_i]):
                continue
            t = times.iloc[row_i]
            if prev_t is None or (t - prev_t).total_seconds() > 7200.0 or not np.isfinite(ema):
                ema = float(vals[row_i])
            else:
                ema = alpha * float(vals[row_i]) + (1.0 - alpha) * ema
            out[row_i] = 0.5 * float(vals[row_i]) + 0.5 * ema
            prev_t = t
    return out


def _compose_hourly_teacher(
    wh: pd.DataFrame,
    ch_stats: dict[str, dict[str, np.ndarray]],
    milk_daily: pd.DataFrame,
) -> pd.DataFrame:
    """Assemble hourly 0-100 teacher targets and calibrated binary alerts for C01-C10."""
    df = wh.sort_values(["cow", "date", "hour"]).reset_index(drop=True).copy()
    dates_col = df["date"].to_numpy()
    cows_col = df["cow"].to_numpy()
    thi_col = np.maximum(df["thi"].to_numpy(dtype=float), df["thi_lag_5h"].to_numpy(dtype=float))

    def zw(name: str) -> np.ndarray:
        return np.nan_to_num(ch_stats[name]["z_within"], nan=0.0)

    def zp(name: str) -> np.ndarray:
        return np.nan_to_num(ch_stats[name]["z_peer"], nan=0.0)

    def vmask(name: str) -> np.ndarray:
        return ch_stats[name]["valid"]

    valid_hr = vmask("cbt_mean_c") & vmask("lying_min") & vmask("move_m") & vmask("imu_rumination_min")

    has_stall = vmask("perch_ratio").astype(float)
    perch_amt = 0.55 * zp("stall_standing_min") + 0.45 * zw("stall_standing_min")
    perch_rat = has_stall * (0.55 * zp("perch_ratio") + 0.45 * zw("perch_ratio"))
    walk_supp = (
        0.70 * np.maximum(0.0, -(0.50 * zp("move_m") + 0.50 * zw("move_m")))
        + 0.30 * np.maximum(0.0, -(0.50 * zp("alley_min") + 0.50 * zw("alley_min")))
    )
    bout_frag = np.maximum(0.0, 0.50 * zp("lying_bouts") + 0.50 * zw("lying_bouts"))
    lie_disp = np.maximum(0.0, -zw("lying_min")) * (perch_amt > 0.25).astype(float)
    raw_lame = 0.42 * perch_amt + 0.24 * perch_rat + 0.20 * walk_supp + 0.08 * bout_frag + 0.06 * lie_disp
    raw_lame = _causal_trailing_ema(df, raw_lame, valid_hr, alpha=0.50)

    is_night = df["hour"].isin([22, 23, 0, 1, 2, 3, 4, 5]).to_numpy(dtype=float)
    night_mult = np.where(is_night > 0.5, 1.20, 1.0)
    move_s = 0.70 * zw("move_m") + 0.30 * zp("move_m")
    neck_s = 0.65 * zw("neck_activity") + 0.35 * zp("neck_activity")
    alley_s = 0.65 * zw("alley_min") + 0.35 * zp("alley_min")
    lie_drop = np.maximum(0.0, -zw("lying_min"))
    raw_surge = night_mult * (0.45 * move_s + 0.23 * neck_s + 0.18 * alley_s + 0.14 * lie_drop)
    raw_surge = _causal_trailing_ema(df, raw_surge, valid_hr, alpha=0.55)

    heat_gate = np.clip((thi_col - 68.0) / 8.0, 0.0, 1.0)
    cbt_z = 0.62 * zw("cbt_mean_c") + 0.38 * zw("cbt_p95_c")
    cbt_abs_bonus = (
        np.maximum(0.0, df["cbt_mean_c"].fillna(38.5).to_numpy() - 38.80) / 0.22
        + np.sqrt(np.maximum(0.0, df["cbt_min_above_39_5"].fillna(0.0).to_numpy())) * 0.22
    )
    rum_heat_drop = heat_gate * np.maximum(0.0, -zw("imu_rumination_min"))
    bunk_pant = heat_gate * (
        0.55 * np.maximum(0.0, zw("feed_headup_idle_min"))
        + 0.45 * np.maximum(0.0, zw("trough_visits"))
    )
    raw_heat = 0.62 * cbt_z + 0.16 * cbt_abs_bonus + 0.14 * rum_heat_drop + 0.08 * bunk_pant

    rum_def = 0.70 * (-zw("imu_rumination_min")) + 0.30 * (-zp("imu_rumination_min"))
    feed_hd_def = 0.65 * (-zw("feed_headdown_min")) + 0.35 * (-zp("feed_headdown_min"))
    raw_rum_drop = 0.72 * rum_def + 0.28 * feed_hd_def
    raw_rum_drop = _causal_trailing_ema(df, raw_rum_drop, valid_hr, alpha=0.45)

    m_prev = milk_daily[["cow", "date", "teacher_milk_drop_z"]].sort_values(["cow", "date"]).copy()
    m_prev["prev_milk_drop_z"] = m_prev.groupby("cow")["teacher_milk_drop_z"].shift(1).fillna(0.0)
    df = df.merge(m_prev[["cow", "date", "prev_milk_drop_z"]], on=["cow", "date"], how="left")
    prev_milk_z = df["prev_milk_drop_z"].fillna(0.0).to_numpy(dtype=float)
    bunk_def = (
        0.40 * (-zw("feed_headdown_min"))
        + 0.25 * (-zw("trough_visits"))
        + 0.20 * np.maximum(0.0, zw("bunk_displacement_count"))
        + 0.15 * np.maximum(0.0, zw("social_isolation_min"))
    )
    leth_mv = np.maximum(0.0, -zw("move_m"))
    raw_leth = 0.55 * bunk_def + 0.25 * leth_mv + 0.20 * prev_milk_z
    raw_leth = _causal_trailing_ema(df, raw_leth, valid_hr, alpha=0.45)

    _, s_lame, a_lame = _causal_standardize_and_score(raw_lame, dates_col, cows_col, valid_hr, thi_col=thi_col, min_sd=0.45)
    _, s_surge, a_surge = _causal_standardize_and_score(raw_surge, dates_col, cows_col, valid_hr, thi_col=thi_col, min_sd=0.45)
    _, s_heat, a_heat = _causal_standardize_and_score(raw_heat, dates_col, cows_col, valid_hr, thi_col=thi_col, normal_max_thi=74.0, min_sd=0.45)
    _, s_rum, a_rum = _causal_standardize_and_score(raw_rum_drop, dates_col, cows_col, valid_hr, thi_col=thi_col, min_sd=0.45)
    _, s_leth, a_leth = _causal_standardize_and_score(raw_leth, dates_col, cows_col, valid_hr, thi_col=thi_col, min_sd=0.45)

    preg = df["pregnant_flag"].fillna(0).to_numpy(dtype=int)
    dnb = df["dnb_flag"].fillna(0).to_numpy(dtype=int)
    safe_mask = (preg == 0) & (dnb == 0)

    s_safe_estrus = np.where(valid_hr, np.where(safe_mask, s_surge, 0.0), np.nan)
    a_safe_estrus = np.where(valid_hr, np.where(safe_mask, a_surge, 0.0), np.nan)
    s_dnb_restless = np.where(valid_hr, np.where(dnb == 1, s_surge, 0.0), np.nan)
    a_dnb_restless = np.where(valid_hr, np.where(dnb == 1, a_surge, 0.0), np.nan)

    stack = np.column_stack([s_lame, s_surge, s_heat, s_rum, s_leth])
    stack_sorted = np.sort(stack, axis=1)
    raw_comp = np.where(valid_hr, 0.72 * stack_sorted[:, -1] + 0.28 * stack_sorted[:, -2], np.nan)
    _, _, a_comp = _causal_standardize_and_score(
        np.nan_to_num(raw_comp, nan=0.0), dates_col, cows_col, valid_hr, thi_col=thi_col, min_sd=8.0
    )

    return pd.DataFrame({
        "cow": df["cow"],
        "time": df["time"],
        "date": df["date"],
        "hour": df["hour"],
        "has_wearables": 1,
        "teacher_valid_hour_flag": valid_hr.astype(int),
        "thi": np.round(df["thi"], 2),
        "thi_lag_5h": np.round(df["thi_lag_5h"], 2),
        "dim": df["dim"],
        "repro_status": df["repro_status"],
        "pregnant_flag": preg,
        "dnb_flag": dnb,
        "lockup_flag_today": df["lockup_flag_today"].fillna(0).astype(int),
        "teacher_rumination_min": np.round(df["imu_rumination_min"], 2),
        "teacher_rumination_rate60_min": np.round(ch_stats["imu_rumination_min"]["obs"], 2),
        "teacher_cbt_excess_c": np.round(df["cbt_mean_c"] - ch_stats["cbt_mean_c"]["base_within"], 3),
        "teacher_lameness_score": s_lame,
        "teacher_lameness_alert": a_lame,
        "teacher_activity_surge_score": s_surge,
        "teacher_activity_surge_alert": a_surge,
        "teacher_estrus_score": s_surge,
        "teacher_estrus_alert": a_surge,
        "teacher_safe_estrus_score": s_safe_estrus,
        "teacher_safe_estrus_alert": a_safe_estrus,
        "teacher_dnb_restless_score": s_dnb_restless,
        "teacher_dnb_restless_alert": a_dnb_restless,
        "teacher_heat_strain_score": s_heat,
        "teacher_heat_strain_alert": a_heat,
        "teacher_rumination_drop_score": s_rum,
        "teacher_rumination_drop_alert": a_rum,
        "teacher_lethargy_milk_score": s_leth,
        "teacher_lethargy_milk_alert": a_leth,
        "teacher_composite_welfare_score": np.round(raw_comp, 2),
        "teacher_composite_welfare_alert": a_comp,
    })


def _daily_agg_from_hourly(
    wh: pd.DataFrame,
    ch_stats: dict[str, dict[str, np.ndarray]],
    key_df: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate causal hourly z-residuals per (cow, date) so partial edge days stay scale-invariant."""
    tmp = wh[["cow", "date", "hour"]].copy()
    for ch, d in ch_stats.items():
        tmp[f"{ch}_zw"] = d["z_within"]
        tmp[f"{ch}_zp"] = d["z_peer"]
    tmp["cbt_excess_c"] = wh["cbt_mean_c"].to_numpy(dtype=float) - ch_stats["cbt_mean_c"]["base_within"]

    def _top3_mean(s: pd.Series) -> float:
        arr = np.sort(s.dropna().to_numpy(dtype=float))
        if len(arr) == 0:
            return 0.0
        return float(np.mean(arr[-min(3, len(arr)):]))

    night_mask = tmp["hour"].isin([22, 23, 0, 1, 2, 3, 4, 5])
    tmp["move_night_zw"] = np.where(night_mask, tmp["move_m_zw"], np.nan)

    grp = tmp.groupby(["cow", "date"], as_index=False).agg(
        stall_stand_zw=("stall_standing_min_zw", "mean"),
        stall_stand_zp=("stall_standing_min_zp", "mean"),
        perch_rat_zw=("perch_ratio_zw", "mean"),
        perch_rat_zp=("perch_ratio_zp", "mean"),
        stalls_zp=("stalls_min_zp", "mean"),
        move_zw=("move_m_zw", "mean"),
        move_zp=("move_m_zp", "mean"),
        move_peak_zw=("move_m_zw", _top3_mean),
        move_night_zw=("move_night_zw", "mean"),
        alley_zw=("alley_min_zw", "mean"),
        alley_zp=("alley_min_zp", "mean"),
        neck_zw=("neck_activity_zw", "mean"),
        neck_zp=("neck_activity_zp", "mean"),
        lying_zw=("lying_min_zw", "mean"),
        lying_zp=("lying_min_zp", "mean"),
        bouts_zw=("lying_bouts_zw", "mean"),
        bouts_zp=("lying_bouts_zp", "mean"),
        rum_zw=("imu_rumination_min_zw", "mean"),
        rum_zp=("imu_rumination_min_zp", "mean"),
        feed_hd_zw=("feed_headdown_min_zw", "mean"),
        feed_hd_zp=("feed_headdown_min_zp", "mean"),
        feed_hu_zw=("feed_headup_idle_min_zw", "mean"),
        trough_zw=("trough_visits_zw", "mean"),
        disp_zw=("bunk_displacement_count_zw", "mean"),
        iso_zw=("social_isolation_min_zw", "mean"),
        cbt_cool_zw=("cbt_mean_c_zw", "mean"),
        cbt_p95_peak_zw=("cbt_p95_c_zw", _top3_mean),
        cbt_excess_c_mean=("cbt_excess_c", "mean"),
    )
    return key_df.merge(grp, on=["cow", "date"], how="left")


def _causal_feature_z(vals: np.ndarray, dates_col: np.ndarray, cows_col: np.ndarray, floor: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute within-cow and peer-cohort causal z-scores for daily scale-invariant ratios."""
    n = len(vals)
    z_p = np.zeros(n, dtype=float)
    z_w = np.zeros(n, dtype=float)
    dates = sorted(np.unique(dates_col))
    cows = sorted(np.unique(cows_col))
    for d in dates:
        past = (dates_col < d) & np.isfinite(vals)
        le = (dates_col <= d) & np.isfinite(vals)
        for cow in cows:
            ix = np.flatnonzero((dates_col == d) & (cows_col == cow) & np.isfinite(vals))
            if len(ix) == 0:
                continue
            peer_p = past & (cows_col != cow)
            p_vals = vals[peer_p] if peer_p.sum() >= 10 else vals[le & (cows_col != cow)]
            if len(p_vals) == 0:
                continue
            p_med = float(np.median(p_vals))
            p_sd = _robust_mad(p_vals, floor)
            z_p[ix] = np.clip((vals[ix] - p_med) / p_sd, -5.0, 5.0)

            self_p = past & (cows_col == cow)
            if self_p.sum() >= 2:
                s_med = float(np.median(vals[self_p]))
                s_sd = _robust_mad(vals[self_p], floor)
                nc = float(self_p.sum())
                comb_sd = (nc * s_sd + 4.0 * p_sd) / (nc + 4.0)
                w_med = (nc * s_med + 2.0 * p_med) / (nc + 2.0)
                z_w[ix] = np.clip((vals[ix] - w_med) / comb_sd, -5.0, 5.0)
            else:
                z_w[ix] = z_p[ix]
    return z_w, z_p


def _compose_daily_teacher(
    ed: pd.DataFrame,
    wh: pd.DataFrame,
    ch_stats: dict[str, dict[str, np.ndarray]],
    milk_daily: pd.DataFrame,
) -> pd.DataFrame:
    """Build Stage 1 daily teacher for all 16 cows x 15 dates (full 5-target C01-C10 + milk C11-C16)."""
    df = ed.sort_values(["cow", "date"]).reset_index(drop=True).copy()
    df = df.merge(
        milk_daily[["cow", "date", "teacher_milk_kg", "teacher_milk_base_kg", "teacher_milk_drop_z", "milk_has_baseline"]],
        on=["cow", "date"], how="left",
    )

    is_w = df["has_wearables"].fillna(0).astype(int).to_numpy() == 1
    w_df = df.loc[is_w, [
        "cow", "date", "thi_mean", "thi_lag_5h_max", "cbt_min_above_39_5",
        "night_cbt_recovery_c", "lying_min", "lying_bouts", "stalls_min",
        "stall_standing_min", "imu_rumination_min", "imu_rumination_cov",
        "teacher_milk_drop_z", "milk_has_baseline",
    ]].copy().reset_index(drop=True)
    agg = _daily_agg_from_hourly(wh, ch_stats, w_df[["cow", "date"]])
    w = w_df.merge(agg, on=["cow", "date"], how="left")

    dates_w = w["date"].to_numpy()
    cows_w = w["cow"].to_numpy()
    thi_eff_w = np.maximum(w["thi_mean"].fillna(68.0).to_numpy(), w["thi_lag_5h_max"].fillna(68.0).to_numpy())
    valid_w = np.ones(len(w), dtype=bool)
    w_milk_cal = w["milk_has_baseline"].fillna(0).to_numpy(dtype=int) == 1

    perch_ratio_day = np.where(
        w["stalls_min"].fillna(0.0) >= 30.0,
        np.clip(w["stall_standing_min"] / w["stalls_min"].clip(lower=1.0), 0.0, 1.0),
        np.nan,
    )
    bout_frag_day = np.where(
        (w["lying_min"].fillna(0.0) >= 60.0) & w["lying_bouts"].notna(),
        w["lying_bouts"] / (w["lying_min"] / 60.0),
        np.nan,
    )
    pr_zw, pr_zp = _causal_feature_z(perch_ratio_day, dates_w, cows_w, floor=0.04)
    bf_zw, bf_zp = _causal_feature_z(bout_frag_day, dates_w, cows_w, floor=0.18)

    perch_ex = 0.55 * (0.55 * w["stall_stand_zp"].fillna(0.0) + 0.45 * w["stall_stand_zw"].fillna(0.0)) + 0.45 * (0.55 * pr_zp + 0.45 * pr_zw)
    walk_supp_d = (
        0.70 * np.maximum(0.0, -(0.55 * w["move_zp"].fillna(0.0) + 0.45 * w["move_zw"].fillna(0.0)))
        + 0.30 * np.maximum(0.0, -(0.55 * w["alley_zp"].fillna(0.0) + 0.45 * w["alley_zw"].fillna(0.0)))
    )
    bout_disrupt = (
        0.45 * np.maximum(0.0, 0.50 * bf_zp + 0.50 * bf_zw)
        + 0.30 * np.maximum(0.0, -w["lying_zw"].fillna(0.0)) * (perch_ex > 0.25).astype(float)
        + 0.25 * np.maximum(0.0, w["stalls_zp"].fillna(0.0)) * (walk_supp_d > 0.1).astype(float)
    )
    raw_lame_w = 0.50 * perch_ex.to_numpy() + 0.28 * walk_supp_d.to_numpy() + 0.22 * bout_disrupt.to_numpy()

    move_night = w["move_night_zw"].fillna(w["move_zw"]).fillna(0.0).to_numpy()
    raw_surge_w = (
        0.34 * (0.70 * w["move_zw"].fillna(0.0).to_numpy() + 0.30 * w["move_zp"].fillna(0.0).to_numpy())
        + 0.22 * w["move_peak_zw"].fillna(0.0).to_numpy()
        + 0.14 * move_night
        + 0.14 * (0.65 * w["neck_zw"].fillna(0.0).to_numpy() + 0.35 * w["neck_zp"].fillna(0.0).to_numpy())
        + 0.10 * (0.65 * w["alley_zw"].fillna(0.0).to_numpy() + 0.35 * w["alley_zp"].fillna(0.0).to_numpy())
        + 0.06 * np.maximum(0.0, -w["lying_zw"].fillna(0.0).to_numpy())
    )

    heat_gate_d = np.clip((thi_eff_w - 70.0) / 8.0, 0.0, 1.0)
    night_rec = w["night_cbt_recovery_c"].to_numpy(dtype=float)
    has_rec = np.isfinite(night_rec)
    night_rec_z = np.where(has_rec, np.clip(night_rec / 0.14, -4.0, 5.0), 0.0)
    cbt_comb = 0.58 * w["cbt_cool_zw"].fillna(0.0).to_numpy() + 0.42 * w["cbt_p95_peak_zw"].fillna(0.0).to_numpy()
    cbt_hyper = np.sqrt(np.maximum(0.0, w["cbt_min_above_39_5"].fillna(0.0).to_numpy())) * 0.20
    rum_heat_d = heat_gate_d * np.maximum(0.0, -w["rum_zw"].fillna(0.0).to_numpy())
    pant_d = heat_gate_d * (
        0.55 * np.maximum(0.0, w["feed_hu_zw"].fillna(0.0).to_numpy())
        + 0.45 * np.maximum(0.0, w["trough_zw"].fillna(0.0).to_numpy())
    )
    raw_heat_w = np.where(
        has_rec,
        0.54 * cbt_comb + 0.24 * night_rec_z + 0.12 * rum_heat_d + 0.06 * pant_d + 0.04 * cbt_hyper,
        0.74 * cbt_comb + 0.14 * rum_heat_d + 0.08 * pant_d + 0.04 * cbt_hyper,
    )

    rum_def_d = 0.72 * (-w["rum_zw"].fillna(0.0).to_numpy()) + 0.28 * (-w["rum_zp"].fillna(0.0).to_numpy())
    fhd_def_d = 0.65 * (-w["feed_hd_zw"].fillna(0.0).to_numpy()) + 0.35 * (-w["feed_hd_zp"].fillna(0.0).to_numpy())
    raw_rum_drop_w = 0.72 * rum_def_d + 0.28 * fhd_def_d

    milk_dz_w = w["teacher_milk_drop_z"].fillna(0.0).to_numpy()
    bunk_d = (
        0.40 * (-w["feed_hd_zw"].fillna(0.0).to_numpy())
        + 0.25 * (-w["trough_zw"].fillna(0.0).to_numpy())
        + 0.20 * np.maximum(0.0, w["disp_zw"].fillna(0.0).to_numpy())
        + 0.15 * np.maximum(0.0, w["iso_zw"].fillna(0.0).to_numpy())
    )
    leth_mv_d = np.maximum(0.0, -w["move_zw"].fillna(0.0).to_numpy())
    raw_leth_w = 0.50 * milk_dz_w + 0.32 * bunk_d + 0.18 * leth_mv_d

    _, s_lame_w, a_lame_w = _causal_standardize_and_score(raw_lame_w, dates_w, cows_w, valid_w, thi_col=thi_eff_w, min_sd=0.35)
    _, s_surge_w, a_surge_w = _causal_standardize_and_score(raw_surge_w, dates_w, cows_w, valid_w, thi_col=thi_eff_w, min_sd=0.35)
    _, s_heat_w, a_heat_w = _causal_standardize_and_score(raw_heat_w, dates_w, cows_w, valid_w, thi_col=thi_eff_w, normal_max_thi=74.0, min_sd=0.35)
    _, s_rum_w, a_rum_w = _causal_standardize_and_score(raw_rum_drop_w, dates_w, cows_w, valid_w, thi_col=thi_eff_w, min_sd=0.34)
    _, s_leth_w, a_leth_w = _causal_standardize_and_score(
        raw_leth_w, dates_w, cows_w, valid_w, thi_col=thi_eff_w, cal_pool_mask=w_milk_cal, min_sd=0.55
    )

    all_milk_z = df["teacher_milk_drop_z"].fillna(0.0).to_numpy()
    all_dates = df["date"].to_numpy()
    all_cows = df["cow"].to_numpy()
    all_thi = np.maximum(df["thi_mean"].fillna(68.0).to_numpy(), df["thi_lag_5h_max"].fillna(68.0).to_numpy())
    valid_milk = df["milk_kg"].notna().to_numpy()
    milk_cal_mask = df["milk_has_baseline"].fillna(0).to_numpy(dtype=int) == 1
    _, s_milk_ref, a_milk_ref = _causal_standardize_and_score(
        all_milk_z, all_dates, all_cows, valid_milk, thi_col=all_thi, cal_pool_mask=milk_cal_mask, min_sd=0.80
    )

    w_scores = pd.DataFrame({
        "cow": w["cow"],
        "date": w["date"],
        "teacher_rumination_min": np.round(w["imu_rumination_min"], 1),
        "teacher_rumination_24h_eq_min": np.round(
            w["imu_rumination_min"] / w["imu_rumination_cov"].clip(lower=0.10), 1
        ),
        "teacher_cbt_excess_c": np.round(w["cbt_excess_c_mean"], 3),
        "teacher_perch_ratio": np.round(perch_ratio_day, 4),
        "teacher_bout_frag": np.round(bout_frag_day, 3),
        "teacher_lameness_score": s_lame_w,
        "teacher_lameness_alert": a_lame_w,
        "teacher_activity_surge_score": s_surge_w,
        "teacher_activity_surge_alert": a_surge_w,
        "teacher_estrus_score": s_surge_w,
        "teacher_estrus_alert": a_surge_w,
        "teacher_heat_strain_score": s_heat_w,
        "teacher_heat_strain_alert": a_heat_w,
        "teacher_rumination_drop_score": s_rum_w,
        "teacher_rumination_drop_alert": a_rum_w,
        "teacher_lethargy_milk_score_w": s_leth_w,
        "teacher_lethargy_milk_alert_w": a_leth_w,
    })

    out = df[[
        "cow", "date", "has_wearables", "dim", "repro_status", "pregnant_flag",
        "dnb_flag", "days_since_last_bred", "lockup_flag_today",
        "prior_lame_count", "prior_sole_fracture_flag", "prior_mastitis_count",
        "prior_ketosis_flag", "thi_mean", "thi_max", "thi_lag_5h_max",
        "teacher_milk_kg", "teacher_milk_base_kg", "teacher_milk_drop_z",
    ]].copy()
    out = out.merge(w_scores, on=["cow", "date"], how="left")

    out["teacher_milk_only_drop_score"] = s_milk_ref
    out["teacher_milk_only_drop_alert"] = a_milk_ref
    out["teacher_lethargy_milk_score"] = np.where(
        out["has_wearables"] == 1, out["teacher_lethargy_milk_score_w"], s_milk_ref
    )
    out["teacher_lethargy_milk_alert"] = np.where(
        out["has_wearables"] == 1, out["teacher_lethargy_milk_alert_w"], a_milk_ref
    )
    out = out.drop(columns=["teacher_lethargy_milk_score_w", "teacher_lethargy_milk_alert_w"])

    safe_mask = (out["pregnant_flag"].fillna(0) == 0) & (out["dnb_flag"].fillna(0) == 0)
    dnb_mask = out["dnb_flag"].fillna(0) == 1
    has_w = out["has_wearables"] == 1

    out["teacher_safe_estrus_score"] = np.where(
        has_w, np.where(safe_mask, out["teacher_activity_surge_score"], 0.0), np.nan
    )
    out["teacher_safe_estrus_alert"] = np.where(
        has_w, np.where(safe_mask, out["teacher_activity_surge_alert"], 0.0), np.nan
    )
    out["teacher_dnb_restless_score"] = np.where(
        has_w, np.where(dnb_mask, out["teacher_activity_surge_score"], 0.0), np.nan
    )
    out["teacher_dnb_restless_alert"] = np.where(
        has_w, np.where(dnb_mask, out["teacher_activity_surge_alert"], 0.0), np.nan
    )

    w_cols = [
        "teacher_lameness_score",
        "teacher_activity_surge_score",
        "teacher_heat_strain_score",
        "teacher_rumination_drop_score",
        "teacher_lethargy_milk_score",
    ]
    mat = out.loc[has_w, w_cols].to_numpy(dtype=float)
    mat_sorted = np.sort(mat, axis=1)
    comp_w = np.round(0.72 * mat_sorted[:, -1] + 0.28 * mat_sorted[:, -2], 2)
    out["teacher_composite_welfare_score"] = np.nan
    out.loc[has_w, "teacher_composite_welfare_score"] = comp_w

    comp_dates = out.loc[has_w, "date"].to_numpy()
    comp_cows = out.loc[has_w, "cow"].to_numpy()
    comp_alert_w = np.zeros(len(comp_w), dtype=float)
    for dt_c in sorted(np.unique(comp_dates)):
        for cw_c in sorted(np.unique(comp_cows)):
            ix_c = np.flatnonzero((comp_dates == dt_c) & (comp_cows == cw_c))
            if len(ix_c) == 0:
                continue
            pool_c = (comp_dates < dt_c) & (comp_cows != cw_c)
            if pool_c.sum() >= 20:
                thr_c = float(np.clip(np.quantile(comp_w[pool_c], 0.90), 74.0, 92.0))
            else:
                le_c = (comp_dates <= dt_c) & (comp_cows != cw_c)
                thr_c = float(np.clip(np.quantile(comp_w[le_c], 0.90), 76.0, 90.0)) if le_c.sum() >= 5 else 82.0
            comp_alert_w[ix_c] = (comp_w[ix_c] >= thr_c).astype(float)
    out["teacher_composite_welfare_alert"] = np.nan
    out.loc[has_w, "teacher_composite_welfare_alert"] = comp_alert_w

    return out.rename(columns={
        "thi_mean": "thi_daily_mean",
        "thi_max": "thi_daily_max",
    })


def build_stage1_sensor_teacher(out_dir: Path | None = None) -> dict[str, Any]:
    """Build and persist Stage 1 hourly & daily non-camera multi-sensor stressor teacher."""
    target_dir = Path(out_dir) if out_dir is not None else PROCESSED_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    eh, ed = _load_non_camera_inputs(target_dir)
    wh = eh[eh["has_wearables"] == 1].copy().reset_index(drop=True)

    ch_stats = _fit_causal_hourly_channels(wh)
    milk_daily = _causal_milk_drop_z(ed)

    hourly_teacher = _compose_hourly_teacher(wh, ch_stats, milk_daily)
    daily_teacher = _compose_daily_teacher(ed, wh, ch_stats, milk_daily)

    _assert_no_forbidden_columns(hourly_teacher, "stage1_teacher_hourly")
    _assert_no_forbidden_columns(daily_teacher, "stage1_teacher_daily")

    assert len(hourly_teacher) == 3320, f"Expected 3320 hourly rows, got {len(hourly_teacher)}"
    assert len(daily_teacher) == 240, f"Expected 240 daily rows, got {len(daily_teacher)}"
    w_daily = daily_teacher[daily_teacher["has_wearables"] == 1]
    u_daily = daily_teacher[daily_teacher["has_wearables"] == 0]
    score_cols = [
        "teacher_lameness_score", "teacher_activity_surge_score", "teacher_estrus_score",
        "teacher_safe_estrus_score", "teacher_dnb_restless_score", "teacher_heat_strain_score",
        "teacher_rumination_drop_score", "teacher_lethargy_milk_score",
        "teacher_composite_welfare_score",
    ]
    for col in score_cols:
        assert w_daily[col].notna().all(), f"Wearable daily NaNs in {col}"
        assert ((w_daily[col] >= 0.0) & (w_daily[col] <= 100.0)).all(), f"Out-of-bounds [0,100] in {col}"
    assert u_daily["teacher_lethargy_milk_score"].notna().all(), "Un-collared milk reference missing"
    assert u_daily["teacher_lameness_score"].isna().all(), "Un-collared wearable score must stay NaN"

    hourly_path = target_dir / "stage1_teacher_hourly.csv"
    daily_path = target_dir / "stage1_teacher_daily.csv"
    summary_path = target_dir / "stage1_teacher_summary.json"

    hourly_teacher.to_csv(hourly_path, index=False)
    daily_teacher.to_csv(daily_path, index=False)

    alert_cols = [
        "teacher_lameness_alert", "teacher_activity_surge_alert", "teacher_safe_estrus_alert",
        "teacher_dnb_restless_alert", "teacher_heat_strain_alert", "teacher_rumination_drop_alert",
        "teacher_lethargy_milk_alert", "teacher_composite_welfare_alert",
    ]
    daily_alert_rates = {c: round(float(w_daily[c].mean()), 4) for c in alert_cols}
    cool_w = w_daily[w_daily["thi_daily_mean"] < 72.0]
    daily_cool_alert_rates = {c: round(float(cool_w[c].mean()), 4) for c in alert_cols}
    vh = hourly_teacher[hourly_teacher["teacher_valid_hour_flag"] == 1]
    hourly_alert_rates = {c: round(float(vh[c].mean()), 4) for c in alert_cols}

    c08_aug02_03 = w_daily[(w_daily["cow"] == "C08") & (w_daily["date"].isin(["2023-08-02", "2023-08-03"]))][
        ["date", "teacher_rumination_min", "teacher_rumination_drop_score", "teacher_dnb_restless_score",
         "teacher_safe_estrus_score", "teacher_lameness_score", "teacher_heat_strain_score", "teacher_composite_welfare_score"]
    ].to_dict(orient="records")
    c09_jul29 = w_daily[(w_daily["cow"] == "C09") & (w_daily["date"] == "2023-07-29")][
        ["date", "teacher_activity_surge_score", "teacher_estrus_score", "teacher_safe_estrus_score",
         "teacher_dnb_restless_score", "teacher_lameness_score", "teacher_composite_welfare_score"]
    ].to_dict(orient="records")
    c01_aug02 = w_daily[(w_daily["cow"] == "C01") & (w_daily["date"] == "2023-08-02")][
        ["date", "teacher_rumination_min", "teacher_rumination_drop_score", "teacher_lethargy_milk_score",
         "teacher_composite_welfare_score"]
    ].to_dict(orient="records")

    heat_by_date = (
        w_daily.groupby("date")["teacher_heat_strain_score"].mean().sort_values(ascending=False).head(5).round(2).to_dict()
    )
    lame_by_cow = (
        w_daily.groupby("cow")["teacher_lameness_score"].mean().sort_values(ascending=False).round(2).to_dict()
    )
    top_lame_days = (
        w_daily.sort_values("teacher_lameness_score", ascending=False)[
            ["cow", "date", "teacher_lameness_score", "teacher_perch_ratio", "teacher_bout_frag"]
        ].head(10).to_dict(orient="records")
    )
    top_rum_drop = (
        w_daily.sort_values("teacher_rumination_drop_score", ascending=False)[
            ["cow", "date", "teacher_rumination_min", "teacher_rumination_24h_eq_min", "teacher_rumination_drop_score"]
        ].head(8).to_dict(orient="records")
    )
    top_surge_days = (
        w_daily.sort_values("teacher_activity_surge_score", ascending=False)[
            ["cow", "date", "repro_status", "teacher_activity_surge_score", "teacher_safe_estrus_score", "teacher_dnb_restless_score"]
        ].head(8).to_dict(orient="records")
    )
    top_uncollared_milk = (
        u_daily.sort_values("teacher_lethargy_milk_score", ascending=False)[
            ["cow", "date", "teacher_milk_kg", "teacher_milk_base_kg", "teacher_lethargy_milk_score", "teacher_lethargy_milk_alert"]
        ].head(8).to_dict(orient="records")
    )

    summary = {
        "stage": "stage1_non_camera_sensor_teacher",
        "non_diagnostic_framing": "Privileged multi-sensor behavioral stressor proxy targets only; no clinical diagnosis claims.",
        "strict_non_camera_inputs": sorted(ALLOWED_INPUT_FILES),
        "zero_camera_verified": True,
        "zero_post_study_leakage_verified": True,
        "outputs": {
            "stage1_teacher_hourly": {"path": str(hourly_path), "rows": int(len(hourly_teacher)), "cols": int(len(hourly_teacher.columns)), "valid_hours": int(len(vh))},
            "stage1_teacher_daily": {"path": str(daily_path), "rows": int(len(daily_teacher)), "cols": int(len(daily_teacher.columns)), "wearable_rows": int(len(w_daily)), "uncollared_milk_rows": int(len(u_daily))},
        },
        "hourly_columns": list(hourly_teacher.columns),
        "daily_columns": list(daily_teacher.columns),
        "daily_wearable_score_summary": {
            c: {
                "mean": round(float(w_daily[c].mean()), 2),
                "median": round(float(w_daily[c].median()), 2),
                "p90": round(float(w_daily[c].quantile(0.90)), 2),
                "max": round(float(w_daily[c].max()), 2),
            }
            for c in score_cols
        },
        "daily_wearable_alert_rates": daily_alert_rates,
        "daily_cool_day_alert_rates": daily_cool_alert_rates,
        "hourly_wearable_alert_rates": hourly_alert_rates,
        "sanity_checks": {
            "c08_aug02_03": c08_aug02_03,
            "c09_jul29": c09_jul29,
            "c01_aug02": c01_aug02,
            "top_heat_dates_herd_mean": heat_by_date,
            "lameness_cow_mean_ranking": lame_by_cow,
            "top_10_lameness_cow_days": top_lame_days,
            "top_8_rumination_drop_cow_days": top_rum_drop,
            "top_8_activity_surge_cow_days": top_surge_days,
            "top_8_uncollared_milk_drop_cow_days": top_uncollared_milk,
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Stage 1 non-camera multi-sensor stressor teacher tables.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (defaults to processed dir)")
    args = parser.parse_args()
    res = build_stage1_sensor_teacher(out_dir=args.out_dir)
    print(json.dumps({
        "outputs": res["outputs"],
        "daily_wearable_score_summary": res["daily_wearable_score_summary"],
        "daily_wearable_alert_rates": res["daily_wearable_alert_rates"],
        "daily_cool_day_alert_rates": res["daily_cool_day_alert_rates"],
        "hourly_wearable_alert_rates": res["hourly_wearable_alert_rates"],
        "sanity_checks": res["sanity_checks"],
    }, indent=2))
