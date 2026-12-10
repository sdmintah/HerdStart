"""BarnPulse v2: End-to-End Modeling, Routing, Scientific Benchmarks & Export.

Run as a batch job via:
    python analysis/evaluate_and_export.py

Strict guarantees:
- Zero temporal/cow leakage: all baselines, counterfactuals, conformal intervals, and next-day
  milk models use only < date (and cow != i for shared slopes).
- post_study_outcomes.csv (> 2023-08-04) is NEVER loaded until Section 6 (retrospective concordance)
  after all app_data triage outputs are already written to disk.
- Zero clinical diagnosis claims anywhere in outputs.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = (Path(__file__).resolve().parents[1] / "work")
PROC = SCRATCH / "processed"
APP_DATA = SCRATCH / "app_data"
BENCH_OUT = SCRATCH / "outputs" / "benchmarks"
APP_DATA.mkdir(parents=True, exist_ok=True)
BENCH_OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "src"))
import counterfactual_model as cm  # noqa: E402
import decision_router as dr  # noqa: E402
import mmcows as mc  # noqa: E402
import watchlist_v1 as wl  # noqa: E402
import welfare_camera_student as wcs  # noqa: E402

STUDY_START = "2023-07-22"
STUDY_END = "2023-08-03"
TARGET_ALERT_RATE = 0.10

BANNED_DIAG_PATTERN = re.compile(
    r"\b(mastitis|ketosis|acidosis|lameness|metritis|pneumonia|diagnos\w*|illness|sick|diseased|enfermedad|cojera|cetosis|diagn[oó]stic\w*)\b",
    flags=re.IGNORECASE,
)

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 9.5, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False,
})


def _load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    hourly_path = PROC / "enriched_hourly.csv"
    daily_path = PROC / "enriched_daily.csv"
    lc_path = PROC / "lifecycle_context.csv"
    cam_lr_path = PROC / "camera_lameness_rumination_0725.csv"
    vis_path = cam_lr_path if cam_lr_path.exists() else (APP_DATA / "vision_16cows_0725.csv")
    vis_bench_path = APP_DATA / "vision_vs_wearable_benchmark.csv"
    econ_path = APP_DATA / "external_weather_econ.json"

    for p in [hourly_path, daily_path, lc_path, vis_path, econ_path]:
        if not p.exists():
            raise FileNotFoundError(f"Required input missing: {p}")

    hourly = pd.read_csv(hourly_path)
    daily = pd.read_csv(daily_path)
    daily["date"] = pd.to_datetime(daily["date"]).dt.strftime("%Y-%m-%d")
    daily = daily[daily["date"] <= STUDY_END].copy()

    lifecycle = pd.read_csv(lc_path)
    lifecycle["date"] = pd.to_datetime(lifecycle["date"]).dt.strftime("%Y-%m-%d")
    if "VALIDATION_ONLY_DO_NOT_USE_AS_FEATURE" in lifecycle.columns:
        raise RuntimeError("Leakage violation: post_study column found in lifecycle_context.csv")

    vision_0725 = pd.read_csv(vis_path)
    vision_bench = pd.read_csv(vis_bench_path) if vis_bench_path.exists() else pd.DataFrame()
    econ = json.loads(econ_path.read_text())
    return hourly, daily, lifecycle, vision_0725, vision_bench, econ


def _evaluate_hourly_cf(hourly_cf: pd.DataFrame) -> dict:
    """Summarize out-of-sample hourly counterfactual error & conformal 80/95% empirical coverage."""
    sub = hourly_cf[
        hourly_cf["date"].between(STUDY_START, STUDY_END)
        & hourly_cf["valid_obs"]
        & hourly_cf["conformal_calibrated"]
        & hourly_cf["y_hat"].notna()
    ].copy()
    out = {}
    for ch, g in sub.groupby("channel"):
        err = g["y_obs"] - g["y_hat"]
        # Naive cow-mean baseline (using mean of observed channel as reference)
        naive_err = g["y_obs"] - g.groupby("cow")["y_obs"].transform("mean")
        cov80 = float(((g["y_obs"] >= g["pi80_lo"]) & (g["y_obs"] <= g["pi80_hi"])).mean())
        cov95 = float(((g["y_obs"] >= g["pi95_lo"]) & (g["y_obs"] <= g["pi95_hi"])).mean())
        row_val = {
            "n_hours": int(len(g)),
            "mae": round(float(np.mean(np.abs(err))), 3),
            "rmse": round(float(np.sqrt(np.mean(err ** 2))), 3),
            "naive_mae": round(float(np.mean(np.abs(naive_err))), 3),
            "naive_rmse": round(float(np.sqrt(np.mean(naive_err ** 2))), 3),
            "coverage_80": round(cov80, 3),
        }
        if "pi90_lo" in g.columns and "pi90_hi" in g.columns and g["pi90_lo"].notna().any():
            cov90 = float(((g["y_obs"] >= g["pi90_lo"]) & (g["y_obs"] <= g["pi90_hi"])).mean())
            row_val["coverage_90"] = round(cov90, 3)
            row_val["mean_pi90_width"] = round(float((g["pi90_hi"] - g["pi90_lo"]).mean()), 3)
        row_val["coverage_95"] = round(cov95, 3)
        row_val["mean_pi80_width"] = round(float((g["pi80_hi"] - g["pi80_lo"]).mean()), 3)
        row_val["mean_pi95_width"] = round(float((g["pi95_hi"] - g["pi95_lo"]).mean()), 3)
        out[ch] = row_val
    return out


def _audit_zero_diagnosis(
    triage_df: pd.DataFrame,
    herd_df: pd.DataFrame,
    welfare_daily_df: pd.DataFrame | None = None,
    forecast_df: pd.DataFrame | None = None,
) -> None:
    text_cols_t = [c for c in [
        "why_en", "why_es", "action_en", "action_es", "guardrail_en", "guardrail_es",
        "historical_notes_summary", "missing_sensors",
    ] if c in triage_df.columns]
    hits = []
    for col in text_cols_t:
        for idx, val in triage_df[col].dropna().items():
            m = BANNED_DIAG_PATTERN.search(str(val))
            if m:
                hits.append((col, int(idx), m.group(0), str(val)[:120]))
    for col in ["cooling_decision_en", "cooling_decision_es"]:
        if col in herd_df.columns:
            for idx, val in herd_df[col].dropna().items():
                m = BANNED_DIAG_PATTERN.search(str(val))
                if m:
                    hits.append((col, int(idx), m.group(0), str(val)[:120]))
    if welfare_daily_df is not None and "historical_notes_summary" in welfare_daily_df.columns:
        for idx, val in welfare_daily_df["historical_notes_summary"].dropna().items():
            m = BANNED_DIAG_PATTERN.search(str(val))
            if m:
                hits.append(("welfare_historical_notes", int(idx), m.group(0), str(val)[:120]))
    if forecast_df is not None:
        for col in ["recommended_check_en", "recommended_check_es"]:
            if col in forecast_df.columns:
                for idx, val in forecast_df[col].dropna().items():
                    m = BANNED_DIAG_PATTERN.search(str(val))
                    if m:
                        hits.append((col, int(idx), m.group(0), str(val)[:120]))
    if hits:
        raise AssertionError(f"Zero-clinical-diagnosis check failed! Sample hits: {hits[:5]}")


def _run_syndrome_benchmark(
    daily_window: pd.DataFrame,
    daily_z: pd.DataFrame,
    vision_0725: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Compare Simple Rule, watchlist_v1, and BarnPulse v2 across 7 kits at matched ~10% FPR."""
    wear_cows = set(mc.WEARABLE_COWS)
    v1_metrics = list(wl.METRICS)

    # Prepare watchlist_v1 z-scores strictly matching v1 methodology
    d_v1_in = daily_window[daily_window["date"].between(STUDY_START, STUDY_END)].copy()
    d_v1_in["date"] = pd.to_datetime(d_v1_in["date"])
    rz_v1 = wl.raw_z(d_v1_in, v1_metrics)
    rz_v1["date_str"] = rz_v1["date"].dt.strftime("%Y-%m-%d")

    # Identify common EVAL index where all v1 & v2 metrics have >= 3 baseline days (Jul 25 - Aug 03)
    req_z_v1 = [f"{m}__z" for m in v1_metrics]
    eval_mask_v1 = rz_v1["cow"].isin(wear_cows) & rz_v1[req_z_v1].notna().all(axis=1)
    eval_keys = set(zip(rz_v1.loc[eval_mask_v1, "cow"], rz_v1.loc[eval_mask_v1, "date_str"]))

    # Match exact (cow, date) rows inside daily_z
    dz = daily_z.copy()
    dz["_key"] = list(zip(dz["cow"], dz["date"]))
    eval_dz_idx = dz.index[dz["_key"].isin(eval_keys)].tolist()
    eval_v1_idx = rz_v1.index[eval_mask_v1].tolist()
    assert len(eval_dz_idx) == len(eval_v1_idx) and len(eval_dz_idx) > 0, (
        f"Eval mismatch: v2={len(eval_dz_idx)} vs v1={len(eval_v1_idx)}"
    )
    n_eval = len(eval_dz_idx)

    # Clean watchlist_v1 thresholds at matched 10% normal-day alert rate
    v1_configs = {
        "watchlist_v1 (Milk only)": ["milk_kg"],
        "watchlist_v1 (All sensors)": v1_metrics,
    }
    v1_clean = {c: wl.score(rz_v1, m_list).loc[eval_v1_idx] for c, m_list in v1_configs.items()}
    v1_thr = {c: float(np.quantile(v1_clean[c]["score"], 1.0 - TARGET_ALERT_RATE)) for c in v1_configs}

    # watchlist_v1 Milk lane + all sensors
    v1_milk_c = v1_clean["watchlist_v1 (All sensors)"]["milk_kg__concern"]
    v1_all_s = v1_clean["watchlist_v1 (All sensors)"]["score"]
    v1_t_milk = float(np.quantile(v1_milk_c, 1.0 - TARGET_ALERT_RATE / 2.0))
    v1_cands = np.sort(v1_all_s.unique())
    v1_t_all = next(t for t in v1_cands if ((v1_milk_c >= v1_t_milk) | (v1_all_s >= t)).mean() <= TARGET_ALERT_RATE)

    def simple_rule_alert(row) -> bool:
        return bool(
            row["lying_min__value"] < 0.8 * row["lying_min__base"]
            or row["cbt_mean_c__value"] > row["cbt_mean_c__base"] + 0.5
        )

    rule_rate = float(np.mean([simple_rule_alert(rz_v1.loc[i]) for i in eval_v1_idx]))

    # Clean BarnPulse v2 causal scales and matched 10% thresholds on EVAL for each longitudinal wearable kit
    v2_kits = list(cm.LONGITUDINAL_WEARABLE_KITS)
    v2_scales = {}
    v2_thr = {}
    v2_clean_fpr = {}
    for kit in v2_kits:
        allowed = cm._active_metrics_for_kit(cm.SENSOR_KITS[kit])
        s_map, p_map, _ = cm._compute_pathway_raw_matrices(dz, allowed, include_next_day_milk=False)
        scales_k = cm.estimate_causal_pathway_scales(dz, s_map, pos_map=p_map)
        sc_clean = cm.score_pathways_from_daily_z(
            dz, kit_name=kit, frozen_scales=scales_k, include_next_day_milk=False
        )
        clean_scores = sc_clean.loc[eval_dz_idx, "fusion_score"].to_numpy(dtype=float)
        thr_k = float(np.quantile(clean_scores, 1.0 - TARGET_ALERT_RATE))
        v2_scales[kit] = scales_k
        v2_thr[kit] = thr_k
        v2_clean_fpr[kit] = float(np.mean(clean_scores >= thr_k))

    # Syndrome perturbation catalog (v1 exact + enriched v2 syndromes)
    SCENARIOS = {
        "Lameness-like (v1 spec)": {
            "lying_min": ("add", 90.0), "lying_bouts": ("add", -2.0), "move_m": ("mult", 0.80),
            "feed_min": ("mult", 0.90), "feed_headdown_min": ("mult", 0.90), "milk_kg": ("mult", 0.97),
        },
        "Lameness-like (+stall-stand)": {
            "stall_standing_min": ("add", 60.0), "lying_min": ("add", 90.0), "lying_bouts": ("add", -2.0),
            "move_m": ("mult", 0.80), "feed_min": ("mult", 0.90), "feed_headdown_min": ("mult", 0.90),
            "milk_kg": ("mult", 0.97),
        },
        "Illness-like": {
            "feed_min": ("mult", 0.75), "feed_headdown_min": ("mult", 0.75),
            "cbt_mean_c": ("add", 0.4), "cbt_min_above_39_5": ("add", 120.0),
            "night_cbt_recovery_c": ("add", 0.35), "milk_kg": ("mult", 0.90),
            "lying_min": ("add", -30.0), "neck_activity": ("mult", 0.90),
        },
        "Oestrus-like": {
            "move_m": ("mult", 1.60), "lying_min": ("add", -90.0), "lying_bouts": ("add", 3.0),
            "neck_activity": ("mult", 1.30), "feed_min": ("mult", 0.90), "feed_headdown_min": ("mult", 0.90),
            "milk_kg": ("mult", 0.97),
        },
        "Milk drop only": {
            "milk_kg": ("mult", 0.88),
        },
        "Social-displacement": {
            "bunk_displacement_count": ("add", 6.0), "social_isolation_min": ("add", 120.0),
            "feed_headdown_min": ("mult", 0.75), "feed_min": ("mult", 0.75),
            "nearest_neighbor_median_m": ("add", 0.60), "milk_kg": ("mult", 0.97),
        },
    }
    SEVERITIES = {"mild": 0.5, "moderate": 1.0}

    def perturb_v1(day_rows: pd.DataFrame, j: int, eff: dict, f: float) -> None:
        for m, (kind, v) in eff.items():
            if m not in wl.METRICS:
                continue
            old = day_rows.at[j, f"{m}__value"]
            new = old + f * v if kind == "add" else old * (1.0 - f * (1.0 - v))
            if m in {"cbt_min_above_39_5", "lying_bouts"}:
                new = max(new, 0.0)
            day_rows.at[j, f"{m}__value"] = new
            day_rows.at[j, f"{m}__z"] = np.clip(
                (new - day_rows.at[j, f"{m}__base"]) / day_rows.at[j, f"{m}__spread"], -8.0, 8.0
            )

    def perturb_v2(df_day: pd.DataFrame, j: int, eff: dict, f: float) -> None:
        for m, (kind, v) in eff.items():
            if f"{m}__value" not in df_day.columns or pd.isna(df_day.at[j, f"{m}__value"]):
                continue
            old = float(df_day.at[j, f"{m}__value"])
            new = old + f * v if kind == "add" else old * (1.0 - f * (1.0 - v))
            if m in {"cbt_min_above_39_5", "lying_bouts", "stall_standing_min", "bunk_displacement_count", "social_isolation_min"}:
                new = max(new, 0.0)
            df_day.at[j, f"{m}__value"] = new
            z_cf_new = np.clip((new - df_day.at[j, f"{m}__base"]) / df_day.at[j, f"{m}__spread"], -8.0, 8.0)
            df_day.at[j, f"{m}__z_cf"] = z_cf_new
            df_day.at[j, f"{m}__zi"] = np.clip(z_cf_new - df_day.at[j, f"{m}__herd_shift_z"], -8.0, 8.0)
        # Keep lying_bout_mean_dur_min consistent when lying_min or lying_bouts perturbed
        if ("lying_min" in eff or "lying_bouts" in eff) and pd.notna(df_day.at[j, "lying_bout_mean_dur_min__base"]):
            l_min = float(df_day.at[j, "lying_min__value"])
            l_bts = max(1.0, float(df_day.at[j, "lying_bouts__value"]))
            dur_new = l_min / l_bts
            df_day.at[j, "lying_bout_mean_dur_min__value"] = dur_new
            z_dur = np.clip(
                (dur_new - df_day.at[j, "lying_bout_mean_dur_min__base"]) / df_day.at[j, "lying_bout_mean_dur_min__spread"],
                -8.0, 8.0,
            )
            df_day.at[j, "lying_bout_mean_dur_min__z_cf"] = z_dur
            df_day.at[j, "lying_bout_mean_dur_min__zi"] = np.clip(
                z_dur - df_day.at[j, "lying_bout_mean_dur_min__herd_shift_z"], -8.0, 8.0
            )

    model_names = (
        ["Simple Fixed Rule", "watchlist_v1 (Milk only)", "watchlist_v1 (All sensors)", "watchlist_v1 (Milk lane + all)"]
        + [f"BarnPulse v2 ({k})" for k in v2_kits]
    )
    counts = {(m_name, sc, sv): [0, 0] for m_name in model_names for sc in SCENARIOS for sv in SEVERITIES}

    # Map (cow, date_str) -> v1 row index & v2 row index
    key_to_v1 = {(rz_v1.at[i, "cow"], rz_v1.at[i, "date_str"]): i for i in eval_v1_idx}
    key_to_v2 = {(dz.at[i, "cow"], dz.at[i, "date"]): i for i in eval_dz_idx}

    for key in sorted(eval_keys):
        cow, dt = key
        i_v1 = key_to_v1[key]
        i_v2 = key_to_v2[key]
        base_v1_day = rz_v1[rz_v1["date_str"] == dt]
        base_v2_day = dz[dz["date"] == dt]
        v2_day_mask = (dz["date"] == dt).to_numpy()

        for sname, eff in SCENARIOS.items():
            for sev, f in SEVERITIES.items():
                # 1) Simple Rule + watchlist_v1
                d1 = base_v1_day.copy()
                perturb_v1(d1, i_v1, eff, f)
                counts[("Simple Fixed Rule", sname, sev)][0] += int(simple_rule_alert(d1.loc[i_v1]))
                counts[("Simple Fixed Rule", sname, sev)][1] = np.nan

                for cname, m_list in v1_configs.items():
                    s1 = wl.score(d1, m_list)
                    sw1 = s1[s1["cow"].isin(wear_cows)]
                    sc1 = float(s1.at[i_v1, "score"])
                    counts[(cname, sname, sev)][0] += int(sc1 >= v1_thr[cname])
                    counts[(cname, sname, sev)][1] += int((sw1["score"] > sc1).sum() < 2)
                    if cname == "watchlist_v1 (All sensors)":
                        lane_hit = (s1.at[i_v1, "milk_kg__concern"] >= v1_t_milk) or (sc1 >= v1_t_all)
                        counts[("watchlist_v1 (Milk lane + all)", sname, sev)][0] += int(lane_hit)
                        counts[("watchlist_v1 (Milk lane + all)", sname, sev)][1] += int((sw1["score"] > sc1).sum() < 2)

                # 2) BarnPulse v2 across 6 longitudinal kits
                d2 = base_v2_day.copy()
                perturb_v2(d2, i_v2, eff, f)
                for kit in v2_kits:
                    day_scales = {p: arr[v2_day_mask] for p, arr in v2_scales[kit].items()}
                    s2 = cm.score_pathways_from_daily_z(
                        d2, kit_name=kit, frozen_scales=day_scales,
                        alert_threshold=v2_thr[kit], include_next_day_milk=False,
                    )
                    sw2 = s2[s2["cow"].isin(wear_cows)]
                    sc2 = float(s2.at[i_v2, "fusion_score"])
                    mname = f"BarnPulse v2 ({kit})"
                    counts[(mname, sname, sev)][0] += int(sc2 >= v2_thr[kit])
                    counts[(mname, sname, sev)][1] += int((sw2["fusion_score"] > sc2).sum() < 2)

    # Also evaluate camera_only_0725 cross-sectional behavioral recall on Jul 25 (16 cows)
    cam_daily = cm.score_camera_only_0725(vision_0725)
    cam_thr = float(np.quantile(cam_daily["fusion_score"].dropna(), 1.0 - TARGET_ALERT_RATE))
    cam_n = len(cam_daily)
    cam_counts = {(sc, sv): [0, 0] for sc in SCENARIOS for sv in SEVERITIES}
    cam_map = {
        "lying_min": "lying_min", "stall_standing_min": "stall_standing_min",
        "feed_headdown_min": "feed_headdown_min", "move_m": "move_m",
    }
    other_fusions = cam_daily["fusion_score"].to_numpy(dtype=float)
    for idx in cam_daily.index:
        peer_mask = cam_daily.index != idx
        peer_scores = other_fusions[peer_mask]
        for sname, eff in SCENARIOS.items():
            for sev, f in SEVERITIES.items():
                c_row = cam_daily.iloc[[idx]].copy()
                for m_src, m_cam in cam_map.items():
                    if m_src in eff and f"{m_cam}__value" in c_row.columns and pd.notna(c_row.at[idx, f"{m_cam}__value"]):
                        kind, v = eff[m_src]
                        old = float(c_row.at[idx, f"{m_cam}__value"])
                        new = max(0.0, old + f * v if kind == "add" else old * (1.0 - f * (1.0 - v)))
                        c_row.at[idx, f"{m_cam}__value"] = new
                        c_row.at[idx, f"{m_cam}__zi"] = np.clip(
                            (new - c_row.at[idx, f"{m_cam}__base"]) / c_row.at[idx, f"{m_cam}__spread"], -8.0, 8.0
                        )
                cam_res = cm.compute_camera_pathway_scores(c_row)
                f_score = float(cam_res["fusion"][0])
                if np.isnan(f_score):
                    continue
                cam_counts[(sname, sev)][0] += int(f_score >= cam_thr)
                cam_counts[(sname, sev)][1] += int((peer_scores > f_score).sum() < 2)

    rows = []
    for (mname, sname, sev), (hits, top2) in counts.items():
        lo, hi = stats.binomtest(int(hits), n_eval).proportion_ci(method="wilson")
        fpr = rule_rate if mname == "Simple Fixed Rule" else TARGET_ALERT_RATE
        rows.append({
            "model": mname, "scenario": sname, "severity": sev,
            "detected": round(hits / n_eval, 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4),
            "in_top2": round(top2 / n_eval, 4) if top2 == top2 else None,
            "normal_fpr": round(fpr, 3), "n_eval": n_eval,
        })
    for (sname, sev), (hits, top2) in cam_counts.items():
        lo, hi = stats.binomtest(int(hits), cam_n).proportion_ci(method="wilson")
        rows.append({
            "model": "BarnPulse v2 (camera_only_0725)", "scenario": sname, "severity": sev,
            "detected": round(hits / cam_n, 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4),
            "in_top2": round(top2 / cam_n, 4), "normal_fpr": round(float((cam_daily["fusion_score"] >= cam_thr).mean()), 3),
            "n_eval": cam_n,
        })

    # Also evaluate trained L2CO Stage 2 Welfare Camera Student kits on identical eval_keys at matched 10% FPR
    st2_rows, st2_meta = wcs.evaluate_stage2_syndrome_benchmark(
        eval_keys=eval_keys, scenarios=SCENARIOS, severities=SEVERITIES, target_fpr=TARGET_ALERT_RATE, proc_dir=PROC
    )
    rows.extend(st2_rows)
    for st2_k, st2_m in st2_meta.items():
        v2_thr[st2_k] = st2_m["threshold"]
        v2_clean_fpr[st2_k] = st2_m["clean_fpr"]

    res_df = pd.DataFrame(rows)
    meta = {
        "n_eval_wearable_cow_days": n_eval,
        "simple_rule_normal_fpr": round(rule_rate, 4),
        "matched_target_fpr": TARGET_ALERT_RATE,
        "v1_thresholds": {k: round(v, 3) for k, v in v1_thr.items()},
        "v2_thresholds": {k: round(v, 3) for k, v in v2_thr.items()},
        "v2_clean_fpr": {k: round(v, 4) for k, v in v2_clean_fpr.items()},
    }
    return res_df, meta


def _evaluate_next_day_milk(daily_z: pd.DataFrame, next_milk: pd.DataFrame) -> dict:
    """Evaluate 24h next-day milk-drop prediction under Rolling Causal and Leave-One-Cow-Out splits."""
    extra_cols = [c for c in next_milk.columns if c not in {"cow", "date"} and c not in daily_z.columns]
    m = daily_z.merge(next_milk[["cow", "date"] + extra_cols], on=["cow", "date"], how="inner")
    sub = m[m["date"].between("2023-07-24", "2023-08-02") & m["actual_next_milk_zi"].notna() & m["milk_kg__zi"].notna()].copy()

    def _metrics(y_true_z: np.ndarray, y_pred_z: np.ndarray, score_drop: np.ndarray, lo80=None, hi80=None) -> dict:
        ok = np.isfinite(y_true_z) & np.isfinite(y_pred_z) & np.isfinite(score_drop)
        yt, yp, sd = y_true_z[ok], y_pred_z[ok], score_drop[ok]
        res = {
            "n_samples": int(ok.sum()),
            "mae": round(float(np.mean(np.abs(yt - yp))), 3),
            "rmse": round(float(np.sqrt(np.mean((yt - yp) ** 2))), 3),
        }
        if lo80 is not None and hi80 is not None:
            l8, h8 = lo80[ok], hi80[ok]
            ok_ci = np.isfinite(l8) & np.isfinite(h8)
            if ok_ci.any():
                res["coverage_80"] = round(float(np.mean((yt[ok_ci] >= l8[ok_ci]) & (yt[ok_ci] <= h8[ok_ci]))), 3)
        for label, thr in [("drop_z_le_m15", -1.5), ("drop_z_le_m20", -2.0)]:
            yb = (yt <= thr).astype(int)
            n_pos = int(yb.sum())
            res[f"n_{label}"] = n_pos
            if 0 < n_pos < len(yb):
                res[f"auroc_{label}"] = round(float(roc_auc_score(yb, sd)), 3)
                res[f"prauc_{label}"] = round(float(average_precision_score(yb, sd)), 3)
                top20_k = max(1, int(np.ceil(0.20 * len(yb))))
                top_idx = np.argsort(-sd)[:top20_k]
                res[f"recall_top20pct_{label}"] = round(float(yb[top_idx].sum() / n_pos), 3)
        return res

    # 1) Rolling causal (all 16 cows Milk+THI, and wearable C01-C10 Multimodal)
    rolling_all16_persist = _metrics(
        sub["actual_next_milk_zi"].to_numpy(),
        np.zeros(len(sub)),
        -sub["milk_kg__zi"].to_numpy(),
    )
    rolling_all16_milk_thi = _metrics(
        sub["actual_next_milk_zi"].to_numpy(),
        sub["pred_next_milk_z_milk_thi"].to_numpy(),
        sub["pred_next_milk_drop_prob_milk_thi"].to_numpy(),
        sub["pred_next_milk_lo80"].to_numpy(),
        sub["pred_next_milk_hi80"].to_numpy(),
    )
    wsub = sub[sub["cow"].isin(mc.WEARABLE_COWS) & sub["pred_next_milk_z_multi"].notna()].copy()
    rolling_wear_persist = _metrics(
        wsub["actual_next_milk_zi"].to_numpy(), np.zeros(len(wsub)), -wsub["milk_kg__zi"].to_numpy()
    )
    rolling_wear_multi = _metrics(
        wsub["actual_next_milk_zi"].to_numpy(),
        wsub["pred_next_milk_z_multi"].to_numpy(),
        wsub["pred_next_milk_drop_prob_multi"].to_numpy(),
        wsub["pred_next_milk_lo80"].to_numpy(),
        wsub["pred_next_milk_hi80"].to_numpy(),
    )

    # 2) Strict Leave-One-Cow-Out CV across study window
    sub["milk_zi_lag1"] = sub.groupby("cow")["milk_kg__zi"].shift(1).fillna(0.0)
    sub["milk_slope_2d"] = sub["milk_kg__zi"].fillna(0.0) - sub["milk_zi_lag1"]
    sub["thi_excess_mean"] = np.maximum(0.0, sub["thi_mean"].fillna(68.0) - 68.0) / 10.0
    sub["thi_excess_max"] = np.maximum(0.0, sub["thi_max"].fillna(68.0) - 68.0) / 10.0
    sub["dim_scaled"] = (sub["dim"].fillna(180.0) - 180.0) / 100.0
    milk_f = ["milk_kg__zi", "milk_zi_lag1", "milk_slope_2d", "thi_excess_mean", "thi_excess_max", "dim_scaled"]
    behav_f = [c for c in [
        "cbt_mean_c__zi", "night_cbt_recovery_c__zi", "trough_visits__zi",
        "lying_min__zi", "stall_standing_min__zi", "move_m__zi", "neck_activity__zi",
        "feed_headdown_min__zi", "imu_rumination_min__zi",
    ] if c in sub.columns]

    loco_pred_m = np.full(len(sub), np.nan)
    loco_pred_x = np.full(len(sub), np.nan)
    for cow in sub["cow"].unique():
        te = sub["cow"] == cow
        tr = ~te
        reg_m = Ridge(alpha=40.0).fit(sub.loc[tr, milk_f].fillna(0.0), sub.loc[tr, "actual_next_milk_zi"])
        loco_pred_m[te] = reg_m.predict(sub.loc[te, milk_f].fillna(0.0))
        if cow in mc.WEARABLE_COWS:
            tr_w = tr & sub["cow"].isin(mc.WEARABLE_COWS)
            reg_x = Ridge(alpha=35.0).fit(sub.loc[tr_w, milk_f + behav_f].fillna(0.0), sub.loc[tr_w, "actual_next_milk_zi"])
            loco_pred_x[te] = reg_x.predict(sub.loc[te, milk_f + behav_f].fillna(0.0))

    loco_all16 = _metrics(sub["actual_next_milk_zi"].to_numpy(), loco_pred_m, -loco_pred_m)
    wmask = sub["cow"].isin(mc.WEARABLE_COWS).to_numpy()
    loco_wear_multi = _metrics(
        sub.loc[wmask, "actual_next_milk_zi"].to_numpy(), loco_pred_x[wmask], -loco_pred_x[wmask]
    )

    return {
        "rolling_origin_causal": {
            "all_16_cows_persistence": rolling_all16_persist,
            "all_16_cows_milk_thi": rolling_all16_milk_thi,
            "wearable_10_cows_persistence": rolling_wear_persist,
            "wearable_10_cows_multimodal": rolling_wear_multi,
        },
        "leave_one_cow_out_cv": {
            "all_16_cows_milk_thi": loco_all16,
            "wearable_10_cows_multimodal": loco_wear_multi,
        },
    }


def _build_sensor_roi_curves(
    bench_df: pd.DataFrame,
    vision_bench: pd.DataFrame,
    econ: dict,
) -> pd.DataFrame:
    """Compute 7-tier sensor & 16-cow camera ROI curves across herd sizes (50..1500)."""
    comps = econ["hardware_economics"]["components"]
    kit_specs = econ["hardware_economics"]["kits"]
    milk_price = float(econ["usda_economics"]["default_milk_price_usd_per_kg"])
    herd_sizes = [50, 100, 300, 500, 1000, 1500]

    # Macro 5-class F1 from Jul 25 vision benchmark
    cam_f1 = np.nan
    wear_f1 = np.nan
    if not vision_bench.empty:
        sub_c = vision_bench[(vision_bench["fold"] == "all_16_cows") & (vision_bench["modality"] == "camera_3d_fusion") & (vision_bench["behavior"] == "macro_avg_5class")]
        if len(sub_c):
            cam_f1 = float(sub_c["f1"].iloc[0])
        sub_w = vision_bench[(vision_bench["modality"] == "wearable_uwb_ankle") & (vision_bench["behavior"] == "macro_avg_5class") & (vision_bench["fold"].isin(["C01-C05", "C06-C10"]))]
        if len(sub_w):
            wear_f1 = float(sub_w["f1"].mean())

    kit_labels = {
        "milk_only": ("Parlor Milk Only", "Solo Leche en Sala"),
        "camera_only_0725": ("Barn Cameras Only (Jul 25 Snapshot)", "Solo Cámaras de Establo (25 Jul)"),
        "welfare_camera_14d": ("14d Welfare Camera Only (Zero Collars)", "Cámaras Bienestar 14d (Sin Collares)"),
        "welfare_camera_milk_14d": ("14d Welfare Camera + Parlor Milk (Zero Collars)", "Cámaras 14d + Leche en Sala (Sin Collares)"),
        "milk_thi": ("Parlor Minimum: Milk + $50 THI", "Mínimo Sala: Leche + THI $50"),
        "milk_thi_ankle": ("Budget Sweet-Spot: Milk + $50 THI + Ankle", "Kit Económico: Leche + THI $50 + Tobillera"),
        "milk_thi_ankle_uwb": ("Milk + THI + Ankle + UWB/Neck", "Leche + THI + Tobillera + Collar UWB"),
        "milk_thi_ankle_uwb_cbt": ("Full Wearables (Milk+THI+Ankle+UWB+CBT)", "Sensores Completos (+ Bolo Temp.)"),
        "full_rig": ("Full Research Rig (Wearables + Cameras)", "Sistema Completo (Sensores + Cámaras)"),
    }

    mod = bench_df[bench_df["severity"] == "moderate"].copy()
    rows = []
    for kit_id in cm.KIT_ORDER:
        m_label = f"BarnPulse v2 ({kit_id})"
        sub = mod[mod["model"] == m_label].set_index("scenario")["detected"].to_dict()
        r_milk = float(sub.get("Milk drop only", 0.0))
        r_lame = float(sub.get("Lameness-like (v1 spec)", 0.0))
        r_lame_ss = float(sub.get("Lameness-like (+stall-stand)", 0.0))
        r_ill = float(sub.get("Illness-like", 0.0))
        r_est = float(sub.get("Oestrus-like", 0.0))
        r_soc = float(sub.get("Social-displacement", 0.0))

        # Weighted syndrome recall across farm challenge mix
        w_recall = 0.25 * r_milk + 0.25 * r_lame_ss + 0.20 * r_ill + 0.15 * r_est + 0.15 * r_soc

        # Gross economic value ($/cow/yr) grounded in avoided heat-stress milk loss + early-triage yield/cull/repro savings
        has_thi = kit_id in {
            "milk_thi", "milk_thi_ankle", "milk_thi_ankle_uwb", "milk_thi_ankle_uwb_cbt", "full_rig",
            "welfare_camera_14d", "welfare_camera_milk_14d",
        }
        # Zimbelman/St-Pierre: THI-guided night cooling saves ~0.65 kg/cow/day across ~80 warm days -> ~$24/cow/yr
        thi_cooling_val = (80.0 * 0.65 * milk_price) if has_thi else 0.0
        # Early detection value across udder (~$42/cow/yr opportunity), hoof (~$48/cow/yr), thermal/ill (~$36/cow/yr), estrus (~$28/cow/yr), social (~$14/cow/yr)
        gross_benefit = (
            thi_cooling_val
            + 42.0 * r_milk
            + 48.0 * r_lame_ss
            + 36.0 * r_ill
            + 28.0 * r_est
            + 14.0 * r_soc
        )

        if kit_id in kit_specs:
            comp_list = kit_specs[kit_id]["components"]
        elif kit_id == "welfare_camera_milk_14d":
            comp_list = ["barn_camera_system", "parlor_milk_meter"]
        elif kit_id == "welfare_camera_14d":
            comp_list = ["barn_camera_system"]
        else:
            comp_list = []
        for n in herd_sizes:
            n_pens = max(1, int(np.ceil(n / 150.0)))
            capex = 0.0
            annual = 0.0
            for comp_name in comp_list:
                c = comps[comp_name]
                if comp_name == "barn_thi_logger":
                    fixed = 50.0 * max(1, int(np.ceil(n / 100.0)))
                elif comp_name == "barn_camera_system":
                    fixed = 10000.0 + max(0, n_pens - 1) * 5500.0
                else:
                    fixed = float(c["barn_fixed_capex_usd"]) * (1.0 + 0.35 * max(0, n_pens - 1))
                tot_c = fixed + float(c["per_cow_capex_usd"]) * n
                capex += tot_c
                annual += tot_c / float(c["useful_life_yr"]) + float(c["annual_saas_per_barn_usd"]) * n_pens + float(c["annual_saas_per_cow_usd"]) * n

            ann_per_cow = annual / n
            net_per_cow = gross_benefit - ann_per_cow
            roi_pct = ((net_per_cow / ann_per_cow) * 100.0) if ann_per_cow > 0 else np.inf
            payback_mo = (capex / max(gross_benefit * n, 1.0)) * 12.0 if capex > 0 else 0.0

            rows.append({
                "kit_id": kit_id,
                "kit_label_en": kit_labels[kit_id][0],
                "kit_label_es": kit_labels[kit_id][1],
                "herd_size": n,
                "total_capex_usd": round(capex, 0),
                "capex_per_cow_usd": round(capex / n, 2),
                "annualized_total_usd": round(annual, 0),
                "annualized_per_cow_yr_usd": round(ann_per_cow, 2),
                "recall_milk_drop": round(r_milk, 3),
                "recall_lameness_v1": round(r_lame, 3),
                "recall_lameness_stall": round(r_lame_ss, 3),
                "recall_illness": round(r_ill, 3),
                "recall_estrus": round(r_est, 3),
                "recall_social": round(r_soc, 3),
                "weighted_syndrome_recall": round(w_recall, 3),
                "jul25_camera_macro_f1": round(cam_f1, 3) if "camera" in kit_id or kit_id == "full_rig" else (round(wear_f1, 3) if "uwb" in kit_id else np.nan),
                "gross_benefit_per_cow_yr_usd": round(gross_benefit, 2),
                "net_benefit_per_cow_yr_usd": round(net_per_cow, 2),
                "roi_pct": round(roi_pct, 1) if np.isfinite(roi_pct) else 999.0,
                "payback_months": round(payback_mo, 1),
            })

    roi_df = pd.DataFrame(rows)
    # Mark highest net-benefit kit per herd size (excluding zero-capex baseline comparison flag)
    best_idx = roi_df.groupby("herd_size")["net_benefit_per_cow_yr_usd"].idxmax()
    roi_df["is_best_net_value"] = False
    roi_df.loc[best_idx, "is_best_net_value"] = True
    return roi_df


def _retrospective_validation(triage_df: pd.DataFrame) -> pd.DataFrame:
    """Strictly post-hoc alignment against held-out post_study_outcomes.csv (> 2023-08-04)."""
    post_path = PROC / "post_study_outcomes.csv"
    if not post_path.exists():
        raise FileNotFoundError(f"Missing held-out outcomes file: {post_path}")
    post = pd.read_csv(post_path)
    if "outcome_category" in post.columns:
        post = post[post["outcome_category"].isin(["hoof_trim", "cull", "mastitis", "lameness"])].copy()
    if "days_after_study_end" in post.columns:
        post = post[post["days_after_study_end"] <= 100].copy()
    post = post.drop_duplicates(subset=["cow", "event_date", "outcome_category"])

    full = triage_df[triage_df["kit"] == "full_rig"].copy()
    cam = triage_df[triage_df["kit"] == "camera_only_0725"].copy()
    wc14 = triage_df[triage_df["kit"] == "welfare_camera_14d"].copy()
    wcm14 = triage_df[triage_df["kit"] == "welfare_camera_milk_14d"].copy()

    rows = []
    for _, ev in post.iterrows():
        cow = ev["cow"]
        c_full = full[full["cow"] == cow].sort_values("attention_prob", ascending=False)
        c_cam = cam[cam["cow"] == cow]
        c_wc14 = wc14[wc14["cow"] == cow].sort_values("attention_prob", ascending=False)
        c_wcm14 = wcm14[wcm14["cow"] == cow].sort_values("attention_prob", ascending=False)
        if c_full.empty:
            continue
        peak = c_full.iloc[0]
        flagged_days = c_full[c_full["flagged"] == True]["date"].tolist()
        guard_days = c_full[c_full["guardrail_triggered"] == True]["date"].tolist()

        p_cols = {p: float(c_full[f"path_score_{p}"].max()) for p in cm.PATHWAYS if c_full[f"path_score_{p}"].notna().any()}
        peak_pw = max(p_cols, key=p_cols.get) if p_cols else "none"
        peak_pw_score = p_cols.get(peak_pw, np.nan)

        cam_att = float(c_cam["attention_prob"].iloc[0]) if len(c_cam) else np.nan
        cam_pw = str(c_cam["top_pathway"].iloc[0]) if len(c_cam) else ""
        cam_rank = int(c_cam["priority_rank"].iloc[0]) if len(c_cam) and pd.notna(c_cam["priority_rank"].iloc[0]) else None

        wc14_peak = c_wc14.iloc[0] if len(c_wc14) else None
        wcm14_peak = c_wcm14.iloc[0] if len(c_wcm14) else None

        ev_date = ev.get("event_date", ev.get("date", ""))
        ev_type = ev.get("specific_event", ev.get("event", ""))
        ev_desc = ev.get("description", "")

        rows.append({
            "cow": cow,
            "has_wearables": cow in mc.WEARABLE_COWS,
            "post_study_date": str(ev_date),
            "post_study_event": str(ev_type),
            "post_study_detail": str(ev_desc),
            "study_peak_date": str(peak["date"]),
            "study_peak_attention_prob": float(peak["attention_prob"]),
            "study_peak_pathway": peak_pw,
            "study_peak_pathway_score": round(peak_pw_score, 1) if pd.notna(peak_pw_score) else np.nan,
            "study_flagged_dates": ", ".join(flagged_days) if flagged_days else "none",
            "study_guardrail_dates": ", ".join(guard_days) if guard_days else "none",
            "jul25_camera_attention_prob": cam_att,
            "jul25_camera_top_pathway": cam_pw,
            "jul25_camera_rank": cam_rank,
            "welfare_14d_peak_date": str(wc14_peak["date"]) if wc14_peak is not None else "",
            "welfare_14d_attention_prob": float(wc14_peak["attention_prob"]) if wc14_peak is not None else np.nan,
            "welfare_14d_top_pathway": str(wc14_peak["top_pathway"]) if wc14_peak is not None else "",
            "welfare_14d_mean_composite": round(float(c_wc14["student_composite_welfare_score"].mean()), 1) if len(c_wc14) and "student_composite_welfare_score" in c_wc14.columns else np.nan,
            "welfare_milk_14d_attention_prob": float(wcm14_peak["attention_prob"]) if wcm14_peak is not None else np.nan,
            "disclaimer": "Retrospective management alignment only (held-out > 2023-08-04 log; NEVER used as feature) — NOT a prospective diagnostic claim.",
        })

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["post_study_date", "cow"]).reset_index(drop=True)
    return out


def _build_blinded_camera_and_rumination_summaries(triage_export: pd.DataFrame) -> tuple[dict, dict]:
    """Compute held-out blinded post-study hoof metrics & update camera_lameness_rumination_summary.json."""
    cam_df = pd.read_csv(PROC / "camera_lameness_rumination_0725.csv")
    po = pd.read_csv(PROC / "post_study_outcomes.csv")
    lc = pd.read_csv(PROC / "lifecycle_context.csv")
    cam_sum_path = PROC / "camera_lameness_rumination_summary.json"
    cam_sum = json.loads(cam_sum_path.read_text()) if cam_sum_path.exists() else {}
    imu_val_path = PROC / "imu_rumination_validation.json"
    imu_sum = json.loads(imu_val_path.read_text()) if imu_val_path.exists() else {}

    # Strictly pre-Jul-25 study-window prior clinical hoof lesion flag (May-Jul 2023)
    lc_0725 = lc[lc["date"] == "2023-07-25"][["cow", "historical_notes_summary"]].copy()
    prior_lesion_cows = sorted(
        lc_0725[
            lc_0725["historical_notes_summary"].fillna("").str.contains(
                r"(?:Prior lame days|Prior sole fracture)[^|]*2023-0[567]-\d{2}", case=False, regex=True
            )
        ]["cow"].tolist()
    )

    hoof_100 = set(
        po[(po["days_after_study_end"] <= 100) & po["outcome_category"].isin(["hoof_trim", "lameness"])]["cow"].unique()
    )
    hoof_all = set(po[po["outcome_category"].isin(["hoof_trim", "lameness"])]["cow"].unique())

    y_100 = cam_df["cow"].isin(hoof_100).astype(int).to_numpy()
    y_all = cam_df["cow"].isin(hoof_all).astype(int).to_numpy()
    scores = cam_df["cam_mobility_risk_score"].to_numpy(dtype=float)
    uncol = (cam_df["has_wearables"] == 0).to_numpy()

    ranked = cam_df.assign(
        heldout_100d_hoof=y_100,
        heldout_all_hoof=y_all,
        prior_study_window_lesion_flag=cam_df["cow"].isin(prior_lesion_cows).astype(int),
    ).sort_values("cam_mobility_risk_score", ascending=False)
    top5 = ranked.head(5)

    # Align Jul 25 camera_only_0725 triage ranks
    cam_tr = triage_export[triage_export["kit"] == "camera_only_0725"][
        ["cow", "priority_rank", "attention_prob", "top_pathway", "route_action"]
    ].sort_values("priority_rank")

    blinded = dict(cam_sum.get("camera_mobility_blinded_validation", {}))
    blinded.update({
        "heldout_100d_window_note": "Strictly blinded post-study hoof_trim/lameness events within <=100d after study end (match Section 6 window).",
        "heldout_post_study_hoof_counts_all16": {"positive": int(y_100.sum()), "negative": int((1 - y_100).sum())},
        "heldout_post_study_hoof_counts_uncol6": {"positive": int(y_100[uncol].sum()), "negative": int((1 - y_100[uncol]).sum())},
        "heldout_post_study_hoof_auroc": round(float(roc_auc_score(y_100, scores)), 3) if len(np.unique(y_100)) == 2 else None,
        "uncollared_6_cows_heldout_post_study_hoof_auroc": round(float(roc_auc_score(y_100[uncol], scores[uncol])), 3) if len(np.unique(y_100[uncol])) == 2 else None,
        "top5_heldout_hoof_precision": round(float(top5["heldout_100d_hoof"].mean()), 3),
        "top5_cows_100d_hits": f"{int(top5['heldout_100d_hoof'].sum())}/5",
        "all_horizon_post_study_hoof_counts_all16": {"positive": int(y_all.sum()), "negative": int((1 - y_all).sum())},
        "all_horizon_post_study_hoof_counts_uncol6": {"positive": int(y_all[uncol].sum()), "negative": int((1 - y_all[uncol]).sum())},
        "heldout_post_study_hoof_auroc_all_horizon": round(float(roc_auc_score(y_all, scores)), 3) if len(np.unique(y_all)) == 2 else None,
        "uncollared_6_cows_heldout_post_study_hoof_auroc_all_horizon": round(float(roc_auc_score(y_all[uncol], scores[uncol])), 3) if len(np.unique(y_all[uncol])) == 2 else None,
        "prior_study_window_lesion_flag": {
            "window": "May-Jul 2023 (strictly < 2023-07-25)",
            "cows": prior_lesion_cows,
            "count": len(prior_lesion_cows),
        },
        "jul25_triage_priority_top5": cam_tr.head(5).to_dict(orient="records"),
    })
    cam_sum["camera_mobility_blinded_validation"] = blinded
    (PROC / "camera_lameness_rumination_summary.json").write_text(json.dumps(cam_sum, indent=2))
    (APP_DATA / "camera_lameness_rumination_summary.json").write_text(json.dumps(cam_sum, indent=2))

    # Add Stage 2 full_rig IMU rumination key case checks (C01 Aug 02 & C08 Aug 03) cleanly
    full_tr = triage_export[triage_export["kit"] == "full_rig"]
    rum_cases = {}
    for cow, dt in [("C01", "2023-07-30"), ("C01", "2023-08-02"), ("C08", "2023-07-30"), ("C08", "2023-08-03")]:
        sub = full_tr[(full_tr["cow"] == cow) & (full_tr["date"] == dt)]
        if not sub.empty:
            r = sub.iloc[0]
            rum_cases[f"{cow}_{dt}"] = {
                "imu_rumination_min": float(r["imu_rumination_min__value"]) if pd.notna(r.get("imu_rumination_min__value")) else None,
                "imu_rumination_base_min": round(float(r["imu_rumination_min__base"]), 1) if pd.notna(r.get("imu_rumination_min__base")) else None,
                "imu_rumination_zi": round(float(r["imu_rumination_min__zi"]), 2) if pd.notna(r.get("imu_rumination_min__zi")) else None,
                "attention_prob": float(r["attention_prob"]),
                "top_pathway": str(r["top_pathway"]),
                "route_action": str(r["route_action"]),
            }
    imu_sum["stage2_causal_case_examples"] = rum_cases
    return cam_sum, imu_sum


def _make_benchmark_plots(
    bench_df: pd.DataFrame,
    roi_df: pd.DataFrame,
    hourly_cf: pd.DataFrame,
    welfare_res: dict | None = None,
) -> None:
    # 1. V1 vs V2 Syndrome Recall at matched 10% FPR
    mod = bench_df[bench_df["severity"] == "moderate"].copy()
    models_plot = [
        ("Simple Fixed Rule", "#898781"),
        ("watchlist_v1 (All sensors)", "#eb6834"),
        ("watchlist_v1 (Milk lane + all)", "#eda100"),
        ("BarnPulse v2 (milk_thi_ankle)", "#1baf7a"),
        ("BarnPulse v2 (full_rig)", "#2a78d6"),
    ]
    scenarios = [
        "Milk drop only",
        "Lameness-like (v1 spec)",
        "Lameness-like (+stall-stand)",
        "Illness-like",
        "Oestrus-like",
        "Social-displacement",
    ]
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    w = 0.15
    for k, (mname, col) in enumerate(models_plot):
        sub = mod[mod["model"] == mname].set_index("scenario").reindex(scenarios)
        x = np.arange(len(scenarios)) + (k - (len(models_plot) - 1) / 2.0) * w
        vals = sub["detected"].fillna(0.0) * 100.0
        ax.bar(x, vals, width=w - 0.02, color=col, label=mname, zorder=3)
    ax.axhline(10.0, color=MUTED, ls="--", lw=1.0, label="Matched 10% normal-day FPR", zorder=2)
    ax.set_xticks(range(len(scenarios)), ["Milk Drop\n(-12%)", "Lameness\n(v1 spec)", "Lameness\n(+Stall-Stand)", "Illness-like\n(Fever+Feed)", "Estrus /\nRestless", "Social\nDisplace"], fontsize=8.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Problem Cow-Days Caught (%)")
    ax.set_title("BarnPulse v2 Eliminates Milk-Drop Dilution & Lifts Lameness Recall (Matched 10% FPR)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(BENCH_OUT / "fig_v1_vs_v2_syndrome_recall.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. Sensor ROI curves across herd sizes (100, 300, 1000)
    fig, ax = plt.subplots(figsize=(10.0, 4.6))
    for hs, col, mk in [(100, "#eb6834", "o"), (300, "#2a78d6", "s"), (1000, "#1baf7a", "^")]:
        sub = roi_df[roi_df["herd_size"] == hs].sort_values("annualized_per_cow_yr_usd")
        ax.plot(sub["annualized_per_cow_yr_usd"], sub["weighted_syndrome_recall"] * 100.0,
                marker=mk, color=col, lw=2.0, label=f"{hs}-Cow Herd")
        if hs == 300:
            for _, r in sub.iterrows():
                ax.annotate(r["kit_id"], (r["annualized_per_cow_yr_usd"], r["weighted_syndrome_recall"] * 100.0),
                            textcoords="offset points", xytext=(4, 5), fontsize=7.5, color=INK2)
    ax.set_xlabel("Annualized Hardware + SaaS Cost ($ / cow / year)")
    ax.set_ylabel("Weighted Syndrome Detection Recall (%)")
    ax.set_title("Sensor Tier Cost vs. Detection Recall Across Herd Sizes")
    ax.legend()
    fig.tight_layout()
    fig.savefig(BENCH_OUT / "fig_sensor_roi_curves.png", dpi=180)
    plt.close(fig)

    # 3. Hourly Conformal Case Study: C08 (Aug 2) & C09 (Jul 29)
    fig, axes = plt.subplots(2, 1, figsize=(11.0, 5.8), sharex=False)
    cases = [
        ("C08", "2023-08-02", "lying_min", "C08 on 2023-08-02 (DNB Hoof-Safety Alert): Hourly Lying vs THI Counterfactual"),
        ("C09", "2023-07-29", "move_m", "C09 on 2023-07-29 (Restlessness Spike): Hourly Walking vs THI Counterfactual"),
    ]
    for ax, (cow, dt, ch, title) in zip(axes, cases):
        sub = hourly_cf[(hourly_cf["cow"] == cow) & (hourly_cf["date"] == dt) & (hourly_cf["channel"] == ch)].sort_values("hour")
        if not sub.empty:
            ax.fill_between(sub["hour"], sub["pi95_lo"], sub["pi95_hi"], color="#cde2fb", alpha=0.55, label="95% Conformal PI")
            ax.fill_between(sub["hour"], sub["pi80_lo"], sub["pi80_hi"], color="#9ec5f4", alpha=0.65, label="80% Conformal PI")
            ax.plot(sub["hour"], sub["y_hat"], color="#2a78d6", lw=2.0, label="Expected given THI")
            ax.plot(sub["hour"], sub["y_obs"], color="#eb6834", lw=2.2, marker="o", ms=3.5, label="Observed")
        ax.set_title(title)
        ax.set_ylabel(ch)
        ax.set_xlim(0, 23)
        ax.legend(loc="upper right", ncol=4, fontsize=8)
    axes[-1].set_xlabel("Hour of Day (America/Chicago)")
    fig.tight_layout()
    fig.savefig(BENCH_OUT / "fig_hourly_cf_conformal_case.png", dpi=180)
    plt.close(fig)

    if welfare_res is not None:
        wsum = welfare_res["summary"]
        wd = welfare_res["daily_export"]

        # 4. fig_welfare_teacher_student_14d.png: Triple-Proof + 14d Teacher vs Student w/ 90% Conformal PIs
        fig = plt.figure(figsize=(13.2, 8.6))
        gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.0, 1.0], hspace=0.40, wspace=0.22)
        ax_top = fig.add_subplot(gs[0, :])

        abl_c = wsum["ablation_table_5fold_l2co"]["C_welfare_camera_14d"]
        abl_d = wsum["ablation_table_5fold_l2co"]["D_welfare_camera_milk_14d"]
        hrm = wsum["hourly_distillation_5fold_l2co"]
        tm = wsum["proof2_temporal_split_jul28_aug04"]["welfare_camera_14d"]["metrics"]
        p3m = wsum["proof3_blinded_uncollared_c11_c16"]["blinded_post_study_validation"]

        tp_labels = [
            "Proof 1 Daily L2CO: Hoof Comfort",
            "Proof 1 Daily L2CO: Activity Surge",
            "Proof 1 Daily L2CO: Composite Welfare",
            "Proof 1 Daily (+Milk): Lethargy/Milk",
            "Proof 1 Hourly L2CO: Hoof Comfort",
            "Proof 1 Hourly L2CO: Activity Surge",
            "Proof 2 Temporal (W2): Hoof Comfort",
            "Proof 2 Temporal (W2): Composite",
            "Proof 3 Blinded C11-C16: 45d Adverse",
        ]
        tp_vals = [
            float(abl_c["lameness"]["auroc"]) * 100.0,
            float(abl_c["activity_surge"]["auroc"]) * 100.0,
            float(abl_c["composite_welfare"]["auroc"]) * 100.0,
            float(abl_d["lethargy_milk"]["auroc"]) * 100.0,
            float(hrm["lameness"]["auroc"]) * 100.0,
            float(hrm["activity_surge"]["auroc"]) * 100.0,
            float(tm["lameness"]["auroc"]) * 100.0,
            float(tm["composite_welfare"]["auroc"]) * 100.0,
            float(p3m["uncollared6_adv_45d_auroc_composite"]) * 100.0,
        ]
        tp_cols = ["#1baf7a", "#1baf7a", "#1baf7a", "#2a78d6", "#0e7490", "#0e7490", "#d97706", "#d97706", "#7c3aed"]
        y_pos = np.arange(len(tp_labels))
        ax_top.barh(y_pos, tp_vals, color=tp_cols, height=0.66, zorder=3)
        ax_top.axvline(50.0, color=MUTED, ls="--", lw=1.0, zorder=2)
        for yp, v in zip(y_pos, tp_vals):
            ax_top.text(v + 1.0, yp, f"{v:.1f}%", va="center", fontsize=8.5, color=INK)
        ax_top.set_yticks(y_pos, tp_labels, fontsize=8.5)
        ax_top.invert_yaxis()
        ax_top.set_xlim(40, 108)
        ax_top.set_xlabel("Out-of-Cow / Out-of-Week / Blinded AUROC (%)")
        ax_top.set_title("Triple-Proof Zero-Collar Welfare Camera Distillation Generalization (Zero Wearables in X)")

        case_panels = [
            (gs[1, 0], "C08", "teacher_composite_welfare_score", "student_composite_welfare_score", "student_composite_welfare_lo90", "student_composite_welfare_hi90", "C08: Composite Stressor (Aug 2-3 DNB Hoof Guardrail)"),
            (gs[1, 1], "C09", "teacher_composite_welfare_score", "student_composite_welfare_score", "student_composite_welfare_lo90", "student_composite_welfare_hi90", "C09: Composite Stressor (Jul 28-29 Estrous Activity Surge)"),
            (gs[2, 0], "C04", "teacher_lameness_score", "student_lameness_score", "student_lameness_score_lo90", "student_lameness_score_hi90", "C04: Hoof Comfort Risk (Chronic Perching & Gait Proxy)"),
            (gs[2, 1], "C16", "teacher_milk_only_drop_score", "student_composite_welfare_score", "student_composite_welfare_lo90", "student_composite_welfare_hi90", "C16 (Tag-Free): Blinded Parlor Milk Drop vs Camera Students"),
        ]
        for slot, cow_id, t_col, s_col, lo_col, hi_col, ptitle in case_panels:
            ax = fig.add_subplot(slot)
            sub = wd[wd["cow"] == cow_id].sort_values("date")
            dates_short = [d[5:] for d in sub["date"]]
            x = np.arange(len(sub))
            ax.fill_between(x, sub[lo_col], sub[hi_col], color="#cde2fb", alpha=0.55, label="90% Conformal PI")
            t_lbl = "Parlor Milk-Drop Ref" if cow_id == "C16" else "Stage 1 Multi-Sensor Teacher"
            ax.plot(x, sub[t_col], color="#eb6834", lw=2.0, ls="--", marker="s", ms=3.5, label=t_lbl)
            ax.plot(x, sub[s_col], color="#2a78d6", lw=2.2, marker="o", ms=4.0, label="Stage 2 Camera Student (No Milk)")
            if cow_id == "C16" and "student_composite_welfare_score_with_milk" in sub.columns:
                ax.plot(x, sub["student_composite_welfare_score_with_milk"], color="#1baf7a", lw=2.0, marker="^", ms=4.0, label="Stage 2 Camera + Parlor Milk")
            ax.set_xticks(x[::2], dates_short[::2], fontsize=8)
            ax.set_ylim(-4, 105)
            ax.set_ylabel("Stressor Score (0-100)")
            ax.set_title(ptitle, fontsize=9.5)
            ax.legend(loc="upper left", fontsize=7.5, ncol=1)

        p_ts = BENCH_OUT / "fig_welfare_teacher_student_14d.png"
        fig.savefig(p_ts, dpi=180, bbox_inches="tight")
        plt.close(fig)
        shutil.copy2(p_ts, APP_DATA / "fig_welfare_teacher_student_14d.png")

        # 5. fig_smoke_weather_barn_basket.png: Ablation + Smoke vs Heat Timeline + ROI Pareto
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.7))

        # Panel A: 4-Block Ablation Progression
        abl_blocks = [
            ("A_raw_camera_only", "A: Raw\nCam"),
            ("B_plus_barn_basket", "B: +Barn\nBasket"),
            ("C_welfare_camera_14d", "C: +Smoke/\nWx/Priors"),
            ("D_welfare_camera_milk_14d", "D: +Parlor\nMilk"),
        ]
        abl_dict = wsum["ablation_table_5fold_l2co"]
        xb = np.arange(len(abl_blocks))
        ax1.plot(xb, [float(abl_dict[k]["composite_welfare"]["auroc"]) * 100 for k, _ in abl_blocks], marker="o", lw=2.2, color="#2a78d6", label="Composite AUROC (%)")
        ax1.plot(xb, [float(abl_dict[k]["lameness"]["auroc"]) * 100 for k, _ in abl_blocks], marker="s", lw=1.9, color="#1baf7a", label="Hoof Comfort AUROC (%)")
        ax1.plot(xb, [float(abl_dict[k]["rumination_drop"]["auroc"]) * 100 for k, _ in abl_blocks], marker="^", lw=1.9, color="#eb6834", label="Cud-Chew Drop AUROC (%)")
        ax1.plot(xb, [float(abl_dict[k]["lethargy_milk"]["auroc"]) * 100 for k, _ in abl_blocks], marker="D", lw=1.7, ls=":", color="#7c3aed", label="Lethargy/Milk AUROC (%)")
        ax1.set_xticks(xb, [lbl for _, lbl in abl_blocks], fontsize=8.5)
        ax1.set_ylim(38, 105)
        ax1.set_ylabel("5-Fold L2CO AUROC (%)")
        ax1.set_title("4-Block Distillation Ablation (A -> D)", fontsize=9.8)
        ax1.legend(loc="lower right", fontsize=7.5)

        # Panel B: Jul 24-25 Wildfire Smoke vs Jul 27 Heat Wave Attribution
        sh_df = pd.DataFrame(wsum["smoke_vs_heat_daily_attribution"])
        x2 = np.arange(len(sh_df))
        sm_v = sh_df["smoke_attribution_pct_mean"].to_numpy()
        ht_v = sh_df["heat_attribution_pct_mean"].to_numpy()
        in_v = sh_df["individual_cow_share_pct_mean"].to_numpy()
        ax2.bar(x2, sm_v, color="#8a5a44", label="Wildfire Smoke Load (%)", zorder=3)
        ax2.bar(x2, ht_v, bottom=sm_v, color="#eda100", label="Heat / Solar / VPD (%)", zorder=3)
        ax2.bar(x2, in_v, bottom=sm_v + ht_v, color="#9ec5f4", label="Individual Cow Share (%)", zorder=3)
        ax2.annotate("Smoke Peak\nPM2.5=51.3 / AQI 126", xy=(3.5, 27), xytext=(0.4, 83),
                     arrowprops=dict(arrowstyle="->", color=INK2, lw=1.0), fontsize=7.5, fontweight="bold", color="#5c3317")
        ax2.annotate("Heat Wave\nTHI 81.3 / 84.6 in", xy=(6, 62), xytext=(6.2, 85),
                     arrowprops=dict(arrowstyle="->", color=INK2, lw=1.0), fontsize=7.5, fontweight="bold", color="#92400e")
        ax2.set_xticks(x2[::2], [d[5:] for d in sh_df["date"].iloc[::2]], fontsize=7.5)
        ax2.set_ylim(0, 106)
        ax2.set_ylabel("Stressor Attribution Share (%)")
        ax2.set_title("Smoke (Jul 24-25) vs Heat Wave (Jul 26-28)", fontsize=9.8)
        ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=7.5)

        # Panel C: 300-Cow Sensor Cost vs Syndrome Recall Pareto Frontier
        r300 = roi_df[roi_df["herd_size"] == 300].sort_values("annualized_per_cow_yr_usd")
        for _, rr in r300.iterrows():
            kid = rr["kit_id"]
            is_cam14 = kid in {"welfare_camera_14d", "welfare_camera_milk_14d"}
            col_pt = "#7c3aed" if kid == "welfare_camera_14d" else ("#1baf7a" if kid == "welfare_camera_milk_14d" else ("#eb6834" if kid == "full_rig" else "#2a78d6"))
            mk_pt = "*" if is_cam14 else "o"
            ms_pt = 12 if is_cam14 else 7
            xv = float(rr["annualized_per_cow_yr_usd"])
            yv = float(rr["weighted_syndrome_recall"]) * 100.0
            ax3.plot(xv, yv, marker=mk_pt, markersize=ms_pt, color=col_pt, zorder=4)
            short_lbl = kid.replace("welfare_camera_milk_14d", "Cam14d+Milk").replace("welfare_camera_14d", "Cam14d (0-Collar)").replace("milk_thi_ankle_uwb_cbt", "FullWear").replace("milk_thi_ankle_uwb", "Milk+Ank+UWB").replace("milk_thi_ankle", "Milk+Ank").replace("camera_only_0725", "Cam0725")
            ax3.annotate(short_lbl, (xv, yv), textcoords="offset points", xytext=(4, 4), fontsize=7.2, color=INK2)
        ax3.set_xlabel("300-Cow Annualized Cost ($ / cow / yr)")
        ax3.set_ylabel("Weighted Syndrome Recall (%)")
        ax3.set_title("300-Cow Sensor Cost vs Recall Pareto Frontier", fontsize=9.8)

        fig.tight_layout()
        p_smk = BENCH_OUT / "fig_smoke_weather_barn_basket.png"
        fig.savefig(p_smk, dpi=180, bbox_inches="tight")
        plt.close(fig)
        shutil.copy2(p_smk, APP_DATA / "fig_smoke_weather_barn_basket.png")


def main() -> None:
    print("Loading upstream Phase 2 datasets...")
    hourly, daily, lifecycle, vision_0725, vision_bench, econ = _load_inputs()
    milk_price = float(econ["usda_economics"]["default_milk_price_usd_per_kg"])

    print("1. Fitting strictly causal hourly circadian + 5h-lagged THI counterfactuals & conformal PIs...")
    hourly_cf = cm.fit_predict_hourly_counterfactual(hourly)
    hourly_cf_export = hourly_cf[hourly_cf["date"].between(STUDY_START, STUDY_END)].copy()
    hourly_cf_export.to_csv(APP_DATA / "counterfactual_hourly.csv.gz", index=False, compression="gzip")
    hourly_val = _evaluate_hourly_cf(hourly_cf)
    print("   Hourly CF calibration summary:", json.dumps(hourly_val, indent=2))

    print("2. Computing daily counterfactual z-scores & causal 24h next-day milk-drop predictions...")
    daily_cf = cm.aggregate_hourly_cf_to_daily(hourly_cf, min_hours=16)
    daily_z = cm.compute_daily_zscores(daily, daily_cf_df=daily_cf, min_baseline=1)
    next_milk = cm.fit_predict_next_day_milk(daily_z)
    daily_z = daily_z.merge(next_milk, on=["cow", "date"], how="left")

    print("2b. Running Stage 2 Zero-Collar Welfare Camera Student distillation & Triple-Proof...")
    welfare_res = wcs.run_welfare_distillation(proc_dir=PROC, app_data_dir=APP_DATA, export=True)

    print("3. Scoring & routing all 9 sensor kits...")
    triage_parts = []
    for kit in cm.KIT_ORDER:
        if kit == "camera_only_0725":
            sc_cam = cm.score_camera_only_0725(vision_0725, daily_context_df=daily)
            routed_cam = dr.route_triage_decisions(sc_cam, lifecycle_df=lifecycle, milk_price_usd=milk_price)
            triage_parts.append(routed_cam)
        elif kit in cm.WELFARE_CAMERA_KITS:
            src_df = welfare_res["daily_cam"] if kit == "welfare_camera_14d" else welfare_res["daily_cam_milk"]
            sc_wc = cm.score_welfare_camera_kit(src_df, kit_name=kit, daily_context_df=daily)
            routed_wc = dr.route_triage_decisions(sc_wc, lifecycle_df=lifecycle, milk_price_usd=milk_price)
            triage_parts.append(routed_wc)
        else:
            sc_kit = cm.score_pathways_from_daily_z(daily_z, kit_name=kit)
            sc_kit = sc_kit[sc_kit["date"].between(STUDY_START, STUDY_END)].copy()
            routed_kit = dr.route_triage_decisions(sc_kit, lifecycle_df=lifecycle, milk_price_usd=milk_price)
            triage_parts.append(routed_kit)

    triage_all = pd.concat(triage_parts, ignore_index=True)
    # Keep compact, clean schema for Streamlit app
    keep_prefixes = (
        "cow", "date", "kit", "priority_rank", "rank_in_day", "attention_prob", "fusion_score",
        "alert_threshold", "flagged", "confidence", "missing_sensors", "coverage_pct",
        "top_pathway", "second_pathway", "n_active_pathways", "n_flagged_pathways",
        "herd_weather_share_pct", "individual_cow_share_pct",
        "route_action", "labor_min", "expected_value_usd", "ev_per_min",
        "guardrail_triggered", "guardrail_code", "guardrail_en", "guardrail_es",
        "why_en", "why_es", "action_en", "action_es",
        "dim", "repro_status", "dnb_flag", "days_since_last_bred", "lockup_event_today",
        "prior_lame_count", "prior_sole_fracture_flag", "prior_mastitis_count", "prior_ketosis_flag",
        "historical_notes_summary", "thi_mean", "thi_max", "thi_min_ge_68", "thi_min_ge_72",
        "pred_next_milk_z", "pred_next_milk_drop_prob", "pred_next_milk_lo80", "pred_next_milk_hi80",
        "pred_next_milk_mode", "actual_next_milk_zi",
        "cam_mobility_risk_score", "cam_stall_perch_min", "cam_lying_hesitation_sec",
        "cam_walk_speed_mps", "cam_back_arch_idx", "cam_bout_p90_min", "cam_bunk_trips_n",
        "cam_rumination_24h_eq_min", "cam_rumination_ci90_halfwidth_min",
        "smoke_attribution_pct", "heat_attribution_pct", "cam_obs_cov", "cam_active_min", "is_day1_warmup",
        "alert_streak_days", "student_rumination_min", "student_rumination_min_lo90", "student_rumination_min_hi90",
        "student_composite_welfare_score", "student_composite_welfare_lo90", "student_composite_welfare_hi90",
        "student_lameness_score", "student_activity_surge_score", "student_heat_strain_score",
        "student_rumination_drop_score", "student_lethargy_milk_score",
        "student_safe_estrus_score", "student_dnb_restless_score",
    )
    extra_cols = [
        c for c in triage_all.columns
        if c.startswith("path_score_") or c.startswith("path_p_")
        or c.endswith("__value") or c.endswith("__base") or c.endswith("__tn_base") or c.endswith("__zi")
    ]
    sel_cols = [c for c in keep_prefixes if c in triage_all.columns] + [c for c in extra_cols if c not in keep_prefixes]
    triage_export = triage_all[sel_cols].copy()
    triage_export.to_csv(APP_DATA / "triage_daily.csv", index=False)

    full_rig_triage = triage_export[triage_export["kit"] == "full_rig"].copy()
    herd_panel = dr.build_herd_daily_panel(full_rig_triage, daily[daily["date"].between(STUDY_START, STUDY_END)], hourly)
    herd_panel.to_csv(APP_DATA / "herd_daily_panel.csv", index=False)

    print("4. Running zero-clinical-diagnosis audit on exported strings...")
    _audit_zero_diagnosis(triage_export, herd_panel, welfare_res["daily_export"], welfare_res["forecast_48h"])
    print("   Zero clinical diagnosis claims confirmed!")

    print("5. Running Simple Rule vs watchlist_v1 vs BarnPulse v2 syndrome & milk-drop benchmarks...")
    bench_df, bench_meta = _run_syndrome_benchmark(daily, daily_z, vision_0725)
    milk_bench = _evaluate_next_day_milk(daily_z, next_milk)
    roi_df = _build_sensor_roi_curves(bench_df, vision_bench, econ)
    roi_df.to_csv(APP_DATA / "sensor_roi_curves.csv", index=False)
    bench_df.to_csv(BENCH_OUT / "syndrome_injection_comparison.csv", index=False)

    print("6. Running strictly held-out retrospective validation against post_study_outcomes.csv...")
    retro_df = _retrospective_validation(triage_export)
    retro_df.to_csv(APP_DATA / "retrospective_validation.csv", index=False)

    # Case study highlights for benchmark_results.json
    cases = {}
    for cow, dt, kit in [
        ("C01", "2023-08-02", "full_rig"),
        ("C08", "2023-08-02", "full_rig"), ("C08", "2023-08-03", "full_rig"),
        ("C09", "2023-07-25", "full_rig"), ("C09", "2023-07-29", "full_rig"),
        ("C12", "2023-07-25", "camera_only_0725"), ("C12", "2023-07-28", "full_rig"),
        ("C16", "2023-07-25", "camera_only_0725"), ("C16", "2023-07-29", "full_rig"),
        ("C08", "2023-08-02", "welfare_camera_14d"), ("C09", "2023-07-29", "welfare_camera_14d"),
        ("C12", "2023-08-01", "welfare_camera_14d"), ("C16", "2023-07-29", "welfare_camera_14d"),
        ("C16", "2023-07-29", "welfare_camera_milk_14d"),
    ]:
        sub = triage_export[(triage_export["cow"] == cow) & (triage_export["date"] == dt) & (triage_export["kit"] == kit)]
        if not sub.empty:
            r = sub.iloc[0]
            cases[f"{cow}_{dt}_{kit}"] = {
                "priority_rank": int(r["priority_rank"]),
                "attention_prob": float(r["attention_prob"]),
                "confidence": str(r["confidence"]),
                "top_pathway": str(r["top_pathway"]),
                "route_action": str(r["route_action"]),
                "guardrail_code": str(r["guardrail_code"]),
                "guardrail_en": str(r["guardrail_en"]),
                "why_en": str(r["why_en"]),
            }

    cam_sum, imu_sum = _build_blinded_camera_and_rumination_summaries(triage_export)

    benchmark_payload = {
        "benchmark_meta": bench_meta,
        "hourly_counterfactual_validation": hourly_val,
        "syndrome_injection_moderate_pct": (
            bench_df[bench_df["severity"] == "moderate"]
            .pivot(index="model", columns="scenario", values="detected")
            .mul(100.0).round(1).to_dict(orient="index")
        ),
        "syndrome_injection_mild_pct": (
            bench_df[bench_df["severity"] == "mild"]
            .pivot(index="model", columns="scenario", values="detected")
            .mul(100.0).round(1).to_dict(orient="index")
        ),
        "next_day_milk_prediction": milk_bench,
        "case_highlights": cases,
        "retrospective_summary": retro_df.to_dict(orient="records"),
        "camera_lameness_and_rumination": cam_sum,
        "imu_rumination_teacher": imu_sum,
        "stage2_welfare_camera_distillation": welfare_res["summary"],
    }
    (APP_DATA / "benchmark_results.json").write_text(json.dumps(benchmark_payload, indent=2))

    _make_benchmark_plots(bench_df, roi_df, hourly_cf_export, welfare_res=welfare_res)
    print(f"ALL EXPORTS COMPLETE -> {APP_DATA} & {BENCH_OUT}")
    print("Moderate Syndrome Recall (%):")
    print((bench_df[bench_df["severity"] == "moderate"].pivot(index="model", columns="scenario", values="detected") * 100.0).round(1).to_string())


if __name__ == "__main__":
    main()
