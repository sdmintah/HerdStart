"""Physics-Grounded 10 Hz Neck-IMU Rumination Teacher (C01-C10, All 14 Days).

Nyquist motivation:
- Dairy cattle chew a regurgitated cud bolus at ~1.0-1.35 Hz (60-80 chews/min), generating both a
  fundamental rotational head/neck oscillation f1 in [0.85, 1.50] Hz and a symmetrical bilateral
  jaw-reversal second harmonic f2 in [1.75, 2.75] Hz.
- Overhead barn cameras sampled every 15 s (0.067 Hz, Nyquist 0.033 Hz) or 1 s (1.0 Hz, Nyquist 0.5 Hz)
  cannot directly count 1.1 Hz jaw strokes without aliasing.
- The 10.0 Hz 3-axis neck accelerometer (immu, Nyquist = 5.0 Hz) easily resolves both f1 and f2
  once the 2.5 s static gravity vector is subtracted per axis (preserving rotational tilt dynamics
  that vector norm ||a|| cancels out) and projected onto each minute's dominant motion axis (PC1).

Outputs (to data/processed/):
- imu_rumination_minute_0725.csv.gz : minute-level teacher labels on 2023-07-25 (C01-C10)
- imu_rumination_hourly.csv         : hourly rumination minutes across all 14 study days
- imu_rumination_daily.csv          : daily rumination minutes, bouts, night share & coverage
- imu_rumination_validation.json    : physical/physiological sanity & specificity audit
"""
from __future__ import annotations

import concurrent.futures
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal
from scipy.special import expit

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import mmcows as mc  # noqa: E402

ROOT = SRC_DIR.parent
PROCESSED_DIR = ROOT / "data" / "processed"
AX_COLS = ["accel_x_mps2", "accel_y_mps2", "accel_z_mps2"]
FS_HZ = 10.0
MIN_SAMPLES_PER_MIN = 420  # >= 70% of expected 600 samples at 10 Hz


def _extract_cow_spectral_minutes(cow: str) -> pd.DataFrame:
    """Stream all 14 daily 10 Hz immu CSVs for one cow into 1-minute spectral features."""
    tag = "T" + cow[1:]
    folder = mc.SENSOR / "main_data" / "immu" / tag
    files = sorted(folder.glob(f"{tag}_*.csv"))
    if not files:
        return pd.DataFrame()

    minute_rows: list[tuple] = []
    for fpath in files:
        df = pd.read_csv(
            fpath,
            usecols=["timestamp", *AX_COLS],
            dtype={"timestamp": "float64", "accel_x_mps2": "float32", "accel_y_mps2": "float32", "accel_z_mps2": "float32"},
        )
        df = df.dropna(subset=["timestamp", *AX_COLS]).drop_duplicates("timestamp").sort_values("timestamp")
        if len(df) < MIN_SAMPLES_PER_MIN:
            continue

        # Subtract 2.5-second (25-sample) centered rolling mean per axis to isolate dynamic + rotational tilt
        ax_arr = df[AX_COLS].to_numpy(dtype=np.float32)
        grav = pd.DataFrame(ax_arr).rolling(25, center=True, min_periods=5).mean().to_numpy(dtype=np.float32)
        dyn = ax_arr - grav

        ts = df["timestamp"].to_numpy(dtype=np.float64)
        min_ts = (ts.astype(np.int64) // 60) * 60
        cuts = np.flatnonzero(np.diff(min_ts)) + 1
        starts = np.r_[0, cuts]
        ends = np.r_[cuts, len(min_ts)]

        for s, e in zip(starts, ends):
            n_samp = int(e - s)
            if n_samp < MIN_SAMPLES_PER_MIN:
                continue
            mt = int(min_ts[s])
            X = dyn[s:e]
            odba = float(np.mean(np.sum(np.abs(X), axis=1)))

            # Dominant 3D dynamic oscillation axis in this minute
            cov = (X.T @ X) / float(n_samp)
            eigvals, eigvecs = np.linalg.eigh(cov)
            rms_pc1 = float(np.sqrt(max(float(eigvals[-1]), 1e-12)))
            linearity = float(eigvals[-1] / max(float(np.sum(eigvals)), 1e-12))
            pc1 = X @ eigvecs[:, -1]

            # Welch PSD (12.8 s Hann segments, 50% overlap -> 0.078 Hz bin width)
            f, Pxx = signal.welch(pc1, fs=FS_HZ, nperseg=min(128, n_samp), noverlap=min(64, n_samp // 2))
            m_tot = (f >= 0.30) & (f <= 4.50)
            m_f1 = (f >= 0.85) & (f <= 1.50)   # fundamental chew rate (51-90 chews/min)
            m_f2 = (f >= 1.75) & (f <= 2.75)   # bilateral jaw-strike 2nd harmonic
            m_low = (f >= 0.30) & (f < 0.80)   # slow postural sway / breathing

            p_tot = float(np.trapezoid(Pxx[m_tot], f[m_tot])) + 1e-12
            p_f1 = float(np.trapezoid(Pxx[m_f1], f[m_f1]))
            p_f2 = float(np.trapezoid(Pxx[m_f2], f[m_f2]))
            p_low = float(np.trapezoid(Pxx[m_low], f[m_low]))

            mast_ratio = (p_f1 + 0.85 * p_f2) / p_tot
            f1_ratio = p_f1 / p_tot
            low_ratio = p_low / p_tot

            med_bg = float(np.median(Pxx[m_tot])) + 1e-12
            prom_f1 = float(np.max(Pxx[m_f1]) / med_bg)
            prom_mast = float(max(np.max(Pxx[m_f1]), 0.85 * np.max(Pxx[m_f2])) / med_bg)
            pk_freq = float(f[m_tot][int(np.argmax(Pxx[m_tot]))])

            # Normalized spectral entropy (lower = concentrated rhythmic harmonic; ~1.0 = flat sleep noise)
            p_norm = Pxx[m_tot] / (float(np.sum(Pxx[m_tot])) + 1e-12)
            spec_ent = float(-np.sum(p_norm * np.log(p_norm + 1e-12)) / np.log(len(p_norm)))

            # 5-second envelope modulation CV (captures ~45-60s bolus swallow-regurgitation pause!)
            env5s = pd.Series(np.abs(pc1)).rolling(50, min_periods=15).mean().dropna().to_numpy()
            bolus_pause_frac = float(np.mean(env5s < 0.55 * (np.median(env5s) + 1e-6))) if len(env5s) >= 20 else 0.0

            minute_rows.append((
                cow, mt, n_samp, rms_pc1, odba, linearity,
                p_f1, p_f2, f1_ratio, mast_ratio, low_ratio,
                prom_f1, prom_mast, pk_freq, spec_ent, bolus_pause_frac,
            ))

    cols = [
        "cow", "minute_ts", "n_samples", "rms_pc1", "odba_mean", "axis_linearity",
        "p_f1", "p_f2", "f1_ratio", "mast_band_ratio", "low_band_ratio",
        "prom_f1", "mast_prominence", "peak_freq_hz", "spectral_entropy", "bolus_pause_frac",
    ]
    out = pd.DataFrame(minute_rows, columns=cols)
    if out.empty:
        return out
    # Deduplicate midnight overlaps across daily files
    out = out.sort_values(["minute_ts", "n_samples"], ascending=[True, False]).drop_duplicates("minute_ts").sort_values("minute_ts").reset_index(drop=True)
    return out


def _attach_quiescence_and_score_cow(df_min: pd.DataFrame, move_thr_m: float) -> pd.DataFrame:
    """Gate out active walking / bunk head-down eating and score per-cow rhythmic mastication bouts."""
    if df_min.empty:
        return df_min
    cow = str(df_min["cow"].iloc[0])
    df = df_min.copy()
    df["time_utc"] = pd.to_datetime(df["minute_ts"], unit="s", utc=True)
    df["time_local"] = df["time_utc"].dt.tz_convert(mc.TZ)
    df["date"] = df["time_local"].dt.strftime("%Y-%m-%d")
    df["hour"] = df["time_local"].dt.hour.astype(int)

    # Align UWB 1-minute zone & movement + ankle lying
    uwb = mc.load_uwb(cow)
    uwb["zone"] = mc.assign_zone(uwb["x"], uwb["y"])
    uwb["minute_ts"] = (uwb["timestamp"].astype(np.int64) // 60) * 60
    u_min = uwb.groupby("minute_ts", as_index=False).agg(
        uwb_x=("x", "median"),
        uwb_y=("y", "median"),
        uwb_zone=("zone", lambda s: s.mode().iloc[0] if len(s) else "outside"),
    )
    u_min["step_m"] = np.hypot(u_min["uwb_x"].diff(), u_min["uwb_y"].diff()).fillna(0.0)

    ank = mc.load_lying(cow)
    ank["minute_ts"] = (ank["timestamp"].astype(np.int64) // 60) * 60
    a_min = ank.groupby("minute_ts", as_index=False)["lying"].median().rename(columns={"lying": "ank_lying"})

    df = df.merge(u_min, on="minute_ts", how="left").merge(a_min, on="minute_ts", how="left")

    # Behavioral quiescence gate:
    # Cows ruminate while lying (~80-85%) or standing quietly in stalls/alleys (~15-20%),
    # NEVER while walking across the pen or actively feeding at the feed bunk / drinking at trough.
    is_lying = df["ank_lying"] >= 0.5
    is_walking = (~is_lying) & (df["step_m"] > max(move_thr_m * 1.35, 1.10))
    is_bunk_or_water = (~is_lying) & df["uwb_zone"].isin(["feed", "water"])
    # High-energy head tossing / licking / active foraging bursts even if UWB is missing
    rms_q88 = float(df["rms_pc1"].quantile(0.88))
    violent_motion = (~is_lying) & (df["rms_pc1"] > max(1.15, rms_q88))

    quiescent = (~is_walking) & (~is_bunk_or_water) & (~violent_motion)
    df["is_quiescent"] = quiescent.astype(int)

    # Per-cow adaptive baseline on quiescent minutes (handles collar strap tightness differences across T01..T10):
    # Inside quiescent lying/standing, minutes split into:
    #   (a) Motionless sleep / quiet rest: low rms_pc1, flat spectrum (high entropy ~0.975, low mast_prominence < 1.8)
    #   (b) Rhythmic cud chewing: moderate rms_pc1 above sleep noise floor + elevated f1/f2 harmonic prominence
    #       + rhythmic peak in [0.85, 2.75] Hz + lower spectral entropy.
    q_sub = df[quiescent]
    if len(q_sub) >= 60:
        rms_sleep_p30 = float(q_sub["rms_pc1"].quantile(0.30))
        rms_rum_p65 = float(q_sub["rms_pc1"].quantile(0.65))
        prom_med = float(q_sub["mast_prominence"].quantile(0.42))
        prom_iqr = max(float(q_sub["mast_prominence"].quantile(0.75) - q_sub["mast_prominence"].quantile(0.25)), 0.45)
        rat_med = float(q_sub["mast_band_ratio"].quantile(0.42))
        rat_iqr = max(float(q_sub["mast_band_ratio"].quantile(0.75) - q_sub["mast_band_ratio"].quantile(0.25)), 0.04)
        ent_med = float(q_sub["spectral_entropy"].quantile(0.58))
    else:
        rms_sleep_p30, rms_rum_p65 = 0.32, 0.58
        prom_med, prom_iqr = 1.95, 0.80
        rat_med, rat_iqr = 0.28, 0.06
        ent_med = 0.968

    # Smooth physical evidence terms
    # 1) Above motionless sleep floor, below erratic thrashing ceiling
    rms_span = max(rms_rum_p65 - rms_sleep_p30, 0.10)
    z_energy_up = (df["rms_pc1"].to_numpy() - (rms_sleep_p30 + 0.15 * rms_span)) / (0.35 * rms_span)
    gate_above_sleep = expit(z_energy_up)
    gate_not_thrash = expit((1.35 - df["rms_pc1"].to_numpy()) / 0.20)

    # 2) Rhythmic mastication harmonic prominence & band share (f1 [0.85-1.50 Hz] + f2 [1.75-2.75 Hz])
    z_prom = (df["mast_prominence"].to_numpy() - prom_med) / prom_iqr
    z_rat = (df["mast_band_ratio"].to_numpy() - rat_med) / rat_iqr
    z_ent = (ent_med - df["spectral_entropy"].to_numpy()) / 0.015
    in_chew_band = ((df["peak_freq_hz"] >= 0.80) & (df["peak_freq_hz"] <= 2.85)).to_numpy(dtype=float)

    logit_rhythm = 0.95 * z_prom + 0.85 * z_rat + 0.45 * z_ent + 0.55 * (in_chew_band - 0.35)
    raw_prob = quiescent.to_numpy(dtype=float) * gate_above_sleep * gate_not_thrash * expit(logit_rhythm)

    # Causal-friendly bout persistence filter: real rumination bouts last 15-55 min (not isolated 1-min spikes)
    # Use trailing/short-window 5-min smoothed probability (strictly within each day, causal rolling 5 min)
    s_prob = (
        pd.Series(raw_prob)
        .groupby(df["date"])
        .transform(lambda s: s.rolling(5, min_periods=1).mean())
        .to_numpy()
    )
    # Re-apply instantaneous quiescence gate so walking/feeding transition cuts off immediately!
    s_prob = s_prob * quiescent.to_numpy(dtype=float)

    df["rumination_prob_raw"] = np.round(raw_prob, 4)
    df["rumination_prob"] = np.round(s_prob, 4)
    df["is_ruminating"] = (s_prob >= 0.48).astype(int)
    return df


def build_imu_rumination_teacher(max_workers: int = 8, out_dir: Path | None = None) -> dict[str, Any]:
    out = out_dir or PROCESSED_DIR
    out.mkdir(parents=True, exist_ok=True)
    move_thr = mc.movement_threshold_m()

    cow_frames: list[pd.DataFrame] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as pool:
        for cow, spec_df in zip(mc.WEARABLE_COWS, pool.map(_extract_cow_spectral_minutes, mc.WEARABLE_COWS)):
            scored = _attach_quiescence_and_score_cow(spec_df, move_thr)
            cow_frames.append(scored)

    all_min = pd.concat(cow_frames, ignore_index=True).sort_values(["cow", "minute_ts"]).reset_index(drop=True)

    # 1. Save Jul 25 minute-level teacher table for Camera Student supervision & validation
    jul25_min = all_min[all_min["date"] == "2023-07-25"].copy()
    p_jul25 = out / "imu_rumination_minute_0725.csv.gz"
    jul25_min.to_csv(p_jul25, index=False)

    # 2. Aggregate Hourly (aligned to study hourly schema)
    all_min["hour_start"] = all_min["time_local"].dt.floor("1h")
    hourly = (
        all_min.groupby(["cow", "hour_start"], as_index=False)
        .agg(
            imu_rumination_min=("is_ruminating", "sum"),
            imu_rumination_prob_sum=("rumination_prob", "sum"),
            imu_mast_prominence=("mast_prominence", "median"),
            imu_valid_minutes=("n_samples", "count"),
        )
        .rename(columns={"hour_start": "time"})
    )
    hourly["date"] = hourly["time"].dt.strftime("%Y-%m-%d")
    hourly["hour"] = hourly["time"].dt.hour.astype(int)
    p_hourly = out / "imu_rumination_hourly.csv"
    hourly.to_csv(p_hourly, index=False)

    # 3. Aggregate Daily (with bout counts, nocturnal fraction, afternoon heat-window rumination)
    daily_rows = []
    for (cow, dt), g in all_min.groupby(["cow", "date"], sort=True):
        g = g.sort_values("minute_ts")
        rum = g["is_ruminating"].to_numpy()
        bouts = int(np.sum((rum[1:] == 1) & (rum[:-1] == 0)) + (1 if len(rum) and rum[0] == 1 else 0)) if len(rum) else 0
        rum_min = float(np.sum(rum))
        n_obs = int(len(g))
        night_mask = g["hour"].isin([0, 1, 2, 3, 4, 5, 21, 22, 23]).to_numpy()
        aft_mask = g["hour"].isin([12, 13, 14, 15, 16, 17]).to_numpy()
        night_rum = float(np.sum(rum[night_mask]))
        aft_rum = float(np.sum(rum[aft_mask]))
        daily_rows.append({
            "cow": cow,
            "date": dt,
            "imu_rumination_min": round(rum_min, 1),
            "imu_rumination_prob_min": round(float(g["rumination_prob"].sum()), 1),
            "imu_rumination_bouts": bouts,
            "imu_rumination_bout_mean_min": round(rum_min / bouts, 1) if bouts > 0 else 0.0,
            "imu_rumination_night_frac": round(night_rum / rum_min, 3) if rum_min > 0 else np.nan,
            "imu_rumination_afternoon_min": round(aft_rum, 1),
            "imu_rumination_cov": round(n_obs / 1440.0, 3),
        })
    daily = pd.DataFrame(daily_rows).sort_values(["cow", "date"]).reset_index(drop=True)
    p_daily = out / "imu_rumination_daily.csv"
    daily.to_csv(p_daily, index=False)

    # 4. Physical & Physiological Validation Audit against Jul 25 GT Behaviors + Heat Waves + Post-Feeding Surge
    beh_audit_rows = []
    post_meal_rates = {"post_15_90m": [], "late_gt_180m": []}
    for cow in mc.WEARABLE_COWS:
        b_path = mc.SENSOR / "behavior_labels" / "individual" / f"{cow}_0725.csv"
        if not b_path.exists():
            continue
        bdf = pd.read_csv(b_path)
        bmap = dict(zip(bdf["timestamp"].astype(int), bdf["behavior"].astype(int)))
        sub = jul25_min[jul25_min["cow"] == cow].copy()
        sub["gt_beh"] = [bmap.get(int(mt + 30), 0) for mt in sub["minute_ts"]]
        beh_audit_rows.append(sub)

        # Compute minutes since last ground-truth feeding bout (beh in {3, 4})
        last_feed_ts = None
        for _, r in sub.iterrows():
            if r["gt_beh"] in (3, 4):
                last_feed_ts = int(r["minute_ts"])
            elif last_feed_ts is not None and r["gt_beh"] in (2, 7):
                dt_m = (int(r["minute_ts"]) - last_feed_ts) / 60.0
                if 15.0 <= dt_m <= 90.0:
                    post_meal_rates["post_15_90m"].append(int(r["is_ruminating"]))
                elif dt_m >= 180.0:
                    post_meal_rates["late_gt_180m"].append(int(r["is_ruminating"]))

    j25_gt = pd.concat(beh_audit_rows, ignore_index=True)
    vis_gt = j25_gt[j25_gt["gt_beh"] > 0]
    rum_detected = vis_gt[vis_gt["is_ruminating"] == 1]
    beh_share = (
        rum_detected["gt_beh"].map(mc.BEHAVIOR).value_counts(normalize=True).mul(100.0).round(2).to_dict()
        if len(rum_detected) else {}
    )
    false_active_rate = (
        float(vis_gt[vis_gt["gt_beh"].isin([1, 4, 6])]["is_ruminating"].mean()) * 100.0
        if len(vis_gt) else 0.0
    )

    full_days = daily[daily["imu_rumination_cov"] >= 0.85]
    thi_d = mc.load_thi().set_index("time")["thi"].resample("1D").max()
    thi_map = {d.strftime("%Y-%m-%d"): float(v) for d, v in thi_d.items()}
    full_days = full_days.copy()
    full_days["thi_max"] = full_days["date"].map(thi_map)

    cool_aft = full_days[full_days["thi_max"] < 74.0]["imu_rumination_afternoon_min"]
    hot_aft = full_days[full_days["thi_max"] >= 78.0]["imu_rumination_afternoon_min"]

    val_summary = {
        "nyquist_note": "10.0 Hz neck IMU (Nyquist 5.0 Hz) resolves fundamental chew f1 [0.85-1.50 Hz] + bilateral jaw harmonic f2 [1.75-2.75 Hz]; cameras at 15s (0.067 Hz) cannot count chews directly and require teacher-student distillation.",
        "full_day_count": int(len(full_days)),
        "daily_rumination_min_stats": {
            "mean": round(float(full_days["imu_rumination_min"].mean()), 1),
            "median": round(float(full_days["imu_rumination_min"].median()), 1),
            "p25": round(float(full_days["imu_rumination_min"].quantile(0.25)), 1),
            "p75": round(float(full_days["imu_rumination_min"].quantile(0.75)), 1),
            "healthy_dairy_literature_ref_min": [380, 560],
        },
        "nocturnal_share_median_pct": round(float(full_days["imu_rumination_night_frac"].median() * 100.0), 1),
        "jul25_behavior_specificity": {
            "detected_rumination_share_by_gt_behavior_pct": beh_share,
            "lying_plus_standing_share_pct": round(
                float(rum_detected["gt_beh"].isin([2, 7]).mean() * 100.0) if len(rum_detected) else 0.0, 2
            ),
            "false_positive_rate_during_walk_feeddn_drink_pct": round(false_active_rate, 2),
        },
        "post_prandial_physiology_check": {
            "rumination_rate_15_90m_after_feeding_pct": round(float(np.mean(post_meal_rates["post_15_90m"]) * 100.0), 1),
            "rumination_rate_gt_180m_after_feeding_pct": round(float(np.mean(post_meal_rates["late_gt_180m"]) * 100.0), 1),
        },
        "heat_wave_suppression_check": {
            "afternoon_rumination_cool_days_min": round(float(cool_aft.mean()), 1) if len(cool_aft) else None,
            "afternoon_rumination_peak_heat_days_min": round(float(hot_aft.mean()), 1) if len(hot_aft) else None,
        },
    }
    p_val = out / "imu_rumination_validation.json"
    p_val.write_text(json.dumps(val_summary, indent=2))
    return val_summary


if __name__ == "__main__":
    summary = build_imu_rumination_teacher(max_workers=8)
    print(json.dumps(summary, indent=2))
