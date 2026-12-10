"""Multimodal causal feature engineering for BarnPulse / Morning Herd Check v2.

Builds strictly causal daily/hourly sensor, behavioral, social, microclimate,
spatial, lifecycle context, and post-study validation tables from the MmCows
dataset without touching the original project folder.
"""
from __future__ import annotations

import concurrent.futures
import csv
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import mmcows as mc  # noqa: E402

ROOT = SRC_DIR.parent
RAW_SENSOR = mc.SENSOR
HEALTH_DIR = RAW_SENSOR / "sub_data" / "health_records"
PRESSURE_DIR = RAW_SENSOR / "main_data" / "pressure"
HEAD_DIR = RAW_SENSOR / "sub_data" / "head_direction"
BEHAV_DIR = RAW_SENSOR / "behavior_labels" / "individual"
PROCESSED_DIR = ROOT / "data" / "processed"

STUDY_START_STR = "2023-07-21"
STUDY_END_STR = "2023-08-04"
STUDY_DATES = [d.strftime("%Y-%m-%d") for d in pd.date_range(STUDY_START_STR, STUDY_END_STR, freq="1D")]
STUDY_DAY_CODES = [d[5:7] + d[8:10] for d in STUDY_DATES]

# UWB packets occur every 15 s at timestamp % 15 == 11
UWB_PHASE_OFFSET_S = 11.0
UWB_STEP_S = 15.0
FEED_BASELINE_WINDOW = "6h"
COOL_NIGHT_THI_THRESHOLD = 68.0
GESTATION_STALE_DAYS = 305


def _snap_to_15s_tick(ts: np.ndarray | pd.Series) -> np.ndarray:
    arr = np.asarray(ts, dtype=np.float64)
    return np.round((arr - UWB_PHASE_OFFSET_S) / UWB_STEP_S) * UWB_STEP_S + UWB_PHASE_OFFSET_S


def _bin_15s_median(df: pd.DataFrame, value_cols: list[str]) -> pd.DataFrame:
    """Reduce high-rate (10 Hz) sensor stream onto synchronized 15s UWB ticks."""
    if df.empty:
        return pd.DataFrame(columns=["tick_15s", *value_cols])
    work = df[["timestamp", *value_cols]].copy()
    work["tick_15s"] = _snap_to_15s_tick(work["timestamp"].to_numpy())
    out = work.groupby("tick_15s", sort=True, as_index=False)[value_cols].median()
    return out


def compute_nrc_thi(air_temp_c: np.ndarray | pd.Series, humidity_pct: np.ndarray | pd.Series) -> np.ndarray:
    """Standard NRC (1971) dairy THI using air temperature in Celsius and RH%."""
    t_f = 1.8 * np.asarray(air_temp_c, dtype=np.float64) + 32.0
    rh = np.asarray(humidity_pct, dtype=np.float64)
    return t_f - (0.55 - 0.0055 * rh) * (t_f - 58.0)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n": int(len(y_true)),
        "pos_count": int(np.sum(y_true == 1)),
        "neg_count": int(np.sum(y_true == 0)),
        "accuracy": float(accuracy_score(y_true, y_pred)) if len(y_true) else float("nan"),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)) if len(y_true) else float("nan"),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)) if len(y_true) else float("nan"),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)) if len(y_true) else float("nan"),
    }
    if y_prob is not None and len(np.unique(y_true)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    else:
        out["roc_auc"] = None
    return out


# ---------------------------------------------------------------------------
# 1. Strictly causal lifecycle context & post-study validation outcomes
# ---------------------------------------------------------------------------
def _parse_health_csv(cow: str) -> list[dict[str, Any]]:
    path = HEALTH_DIR / f"{cow}.csv"
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for idx, raw in enumerate(reader):
            date_str = (raw.get("Date") or "").strip()
            if not date_str:
                continue
            dt = pd.to_datetime(date_str, format="%Y-%m-%d %I %p", errors="coerce")
            if pd.isna(dt):
                dt = pd.to_datetime(date_str, errors="coerce")
            if pd.isna(dt):
                continue
            rows.append({
                "cow": cow,
                "event_dt": dt,
                "event_date": dt.date(),
                "event_date_str": dt.strftime("%Y-%m-%d"),
                "event": (raw.get("Event") or "").strip(),
                "specific_event": (raw.get("Specific event") or "").strip(),
                "description": " / ".join(
                    part.strip() for part in (raw.get("Description") or "").splitlines() if part.strip()
                ),
                "raw_order": idx,
            })
    # Raw files are reverse-chronological; sort ascending chronologically.
    rows.sort(key=lambda r: (r["event_dt"], -r["raw_order"]))
    return rows


def _classify_post_outcome(ev: str, sev: str, desc: str) -> str | None:
    txt = f"{ev} | {sev} | {desc}".upper()
    if ev == "Sold Cull":
        return "cull"
    if ev == "Hoof Maintenance":
        return "hoof_trim"
    if ev == "Medical diagnosis":
        if sev == "Lame":
            return "lameness"
        if sev == "Clinical Mastitis":
            return "mastitis"
        if sev == "Ketosis":
            return "ketosis_metabolic"
        return "other_clinical"
    if ev == "Milk Culture":
        return "mastitis"
    if ev == "DNB" or "DNB" in txt:
        return "dnb"
    if ev in {"Dry Off", "Freshen", "Abortion"}:
        return "lactation_lifecycle"
    if ev in {"Preg Check", "Bred"}:
        return "repro_event"
    if ev == "Injury":
        return "injury"
    if ev == "Other" and sev in {"Ofc", "Offfeed", "Expsurg", "Svm", "Cut"}:
        return "other_clinical"
    return None


def build_lifecycle_and_outcomes() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build strictly causal lifecycle_context (<= date) & post_study_outcomes (> 2023-08-04)."""
    study_dates = [pd.Timestamp(d).date() for d in STUDY_DATES]
    study_end_date = pd.Timestamp(STUDY_END_STR).date()
    milk_df = mc.load_milk()
    milk_dim_map = {
        (r["cow"], r["date"].strftime("%Y-%m-%d")): int(round(r["dim"]))
        for _, r in milk_df.iterrows()
    }

    lifecycle_rows: list[dict[str, Any]] = []
    outcome_rows: list[dict[str, Any]] = []
    dim_mismatches: list[dict[str, Any]] = []

    for cow in mc.ALL_COWS:
        events = _parse_health_csv(cow)

        # Post-study validation outcomes strictly > 2023-08-04
        for r in events:
            if r["event_date"] > study_end_date:
                cat = _classify_post_outcome(r["event"], r["specific_event"], r["description"])
                if cat is None:
                    continue
                outcome_rows.append({
                    "cow": cow,
                    "event_date": r["event_date_str"],
                    "days_after_study_end": int((r["event_date"] - study_end_date).days),
                    "event": r["event"],
                    "specific_event": r["specific_event"],
                    "description": r["description"],
                    "outcome_category": cat,
                    "VALIDATION_ONLY_DO_NOT_USE_AS_FEATURE": True,
                })

        # Strictly causal daily replay for each target_date in Jul 21..Aug 04
        for target_date in study_dates:
            target_str = target_date.strftime("%Y-%m-%d")
            last_freshen_date = None
            last_dry_off_date = None
            last_bred_date = None
            last_preg_date = None
            dnb_date = None
            dnb_flag = 0
            repro_status = "Open"

            lame_dates: set[Any] = set()
            mastitis_dates: set[Any] = set()
            sole_fracture_flag = 0
            sole_fracture_date = None
            ketosis_flag = 0
            recent_clinical_notes: list[str] = []
            lockup_parts: list[str] = []

            for r in events:
                ev_date = r["event_date"]
                if ev_date > target_date:
                    break
                ev = r["event"]
                sev = r["specific_event"]
                desc = r["description"]
                up = f"{ev} | {sev} | {desc}".upper()

                if ev == "Freshen":
                    last_freshen_date = ev_date
                    repro_status = "Open"
                    dnb_flag = 0
                elif ev == "Abortion":
                    repro_status = "Open"
                    if (target_date - ev_date).days <= 180:
                        recent_clinical_notes.append(f"Abortion {ev_date}")
                elif ev == "Dry Off":
                    last_dry_off_date = ev_date
                elif ev == "Bred":
                    last_bred_date = ev_date
                elif ev == "Preg Check":
                    if "DNB" in up:
                        dnb_flag = 1
                        dnb_date = ev_date
                        repro_status = "DNB"
                    elif "OPEN" in up:
                        if not dnb_flag:
                            repro_status = "Open"
                    elif "PREG" in up:
                        if not dnb_flag:
                            repro_status = "Pregnant"
                        last_preg_date = ev_date
                elif ev == "DNB" or sev == "DNB":
                    dnb_flag = 1
                    dnb_date = ev_date
                    repro_status = "DNB"
                elif ev == "Medical diagnosis":
                    if sev == "Lame":
                        lame_dates.add(ev_date)
                        if "SOLE" in up:
                            sole_fracture_flag = 1
                            sole_fracture_date = ev_date
                    elif sev == "Clinical Mastitis":
                        mastitis_dates.add(ev_date)
                    elif sev == "Ketosis":
                        ketosis_flag = 1
                    elif sev in {"Metritis", "DA", "Milk Fever", "Pneumonia"} and (target_date - ev_date).days <= 365:
                        recent_clinical_notes.append(f"{sev} {ev_date}")

                if ev_date == target_date:
                    is_lockup = (
                        ev in {"Preg Check", "Bred", "Hoof Maintenance", "Vaccination", "DNB"}
                        or (ev == "Other" and sev in {"Rechk", "Ok", "Measure", "Expsurg"})
                    )
                    if is_lockup:
                        detail = desc if desc else sev
                        if sev and sev.lower() not in detail.lower():
                            lockup_parts.append(f"{ev}: {sev} ({detail})")
                        elif detail:
                            lockup_parts.append(f"{ev}: {detail}")
                        else:
                            lockup_parts.append(ev)

            # Gestation length guard so stale 2021 preg records (e.g. C09) do not falsely persist
            if repro_status == "Pregnant" and last_preg_date is not None:
                anchor = (
                    last_bred_date
                    if (
                        last_bred_date is not None
                        and last_bred_date <= last_preg_date
                        and (last_preg_date - last_bred_date).days <= 250
                    )
                    else last_preg_date
                )
                if (target_date - anchor).days > GESTATION_STALE_DAYS:
                    repro_status = "Open"
                elif last_dry_off_date is not None and last_dry_off_date > anchor and (target_date - anchor).days > 290:
                    repro_status = "Open"

            freshen_dim = int((target_date - last_freshen_date).days) if last_freshen_date is not None else np.nan
            milk_dim = milk_dim_map.get((cow, target_str), np.nan)
            dim_match = int(pd.notna(freshen_dim) and pd.notna(milk_dim) and int(freshen_dim) == int(milk_dim))
            if not dim_match and pd.notna(freshen_dim) and pd.notna(milk_dim):
                if target_str == STUDY_START_STR:
                    dim_mismatches.append({
                        "cow": cow,
                        "date": target_str,
                        "freshen_dim": int(freshen_dim),
                        "last_freshen_date": str(last_freshen_date),
                        "milk_csv_dim": int(milk_dim),
                        "last_dry_off_date": str(last_dry_off_date) if last_dry_off_date else None,
                    })

            days_since_bred = int((target_date - last_bred_date).days) if last_bred_date is not None else np.nan
            dry_before = int(
                last_dry_off_date is not None
                and (last_freshen_date is None or last_dry_off_date > last_freshen_date)
            )
            lockup_str = "; ".join(dict.fromkeys(lockup_parts))

            note_parts = [f"DIM {freshen_dim}" if pd.notna(freshen_dim) else "DIM NA"]
            if dnb_flag:
                note_parts.append(f"DNB ({dnb_date})")
            else:
                note_parts.append(f"Repro: {repro_status}")
            if dry_before:
                note_parts.append(f"Dry Off recorded {last_dry_off_date} (stale milk DIM {milk_dim})")
            if sole_fracture_flag:
                note_parts.append(f"Prior sole fracture RR ({sole_fracture_date})")
            if lame_dates:
                note_parts.append(f"Prior lame days: {len(lame_dates)} (last {max(lame_dates)})")
            if mastitis_dates:
                note_parts.append(f"Prior mastitis days: {len(mastitis_dates)} (last {max(mastitis_dates)})")
            if ketosis_flag:
                note_parts.append("Prior ketosis")
            if recent_clinical_notes:
                note_parts.append("; ".join(dict.fromkeys(recent_clinical_notes)))
            if lockup_str:
                note_parts.append(f"Today: {lockup_str}")

            lifecycle_rows.append({
                "cow": cow,
                "date": target_str,
                "dim": int(freshen_dim) if pd.notna(freshen_dim) else np.nan,
                "milk_dim": int(milk_dim) if pd.notna(milk_dim) else np.nan,
                "dim_matches_milk_flag": dim_match,
                "repro_status": repro_status,
                "dnb_flag": int(dnb_flag),
                "days_since_last_bred": days_since_bred,
                "dry_off_before_study_flag": dry_before,
                "lockup_event_today": lockup_str,
                "lockup_flag_today": int(bool(lockup_str)),
                "prior_lame_count": len(lame_dates),
                "prior_sole_fracture_flag": int(sole_fracture_flag),
                "prior_mastitis_count": len(mastitis_dates),
                "prior_ketosis_flag": int(ketosis_flag),
                "historical_notes_summary": " | ".join(note_parts),
            })

    lc_df = pd.DataFrame(lifecycle_rows).sort_values(["cow", "date"]).reset_index(drop=True)
    out_df = pd.DataFrame(outcome_rows)
    if not out_df.empty:
        out_df = out_df.sort_values(["event_date", "cow", "outcome_category"]).reset_index(drop=True)
    meta = {
        "lifecycle_rows": int(len(lc_df)),
        "post_study_outcome_rows": int(len(out_df)),
        "dim_mismatches_on_day1": dim_mismatches,
        "lockup_events_in_study": lc_df[lc_df["lockup_flag_today"] == 1][["cow", "date", "lockup_event_today"]].to_dict(orient="records"),
    }
    return lc_df, out_df, meta


# ---------------------------------------------------------------------------
# 2. Sensor stream alignment & posture / stall / bout feature extraction
# ---------------------------------------------------------------------------
def _load_ref_pressure_15s() -> pd.DataFrame:
    """Load stationary T13 and T14 barometric pressure at synchronized 15s ticks."""
    frames = []
    for tag in mc.REFERENCE_TAGS:
        d = mc._concat_days(PRESSURE_DIR / tag, tag)
        b = _bin_15s_median(d, ["pressure_Pa"]).rename(columns={"pressure_Pa": f"p_{tag}"})
        frames.append(b)
    ref = frames[0].merge(frames[1], on="tick_15s", how="outer").sort_values("tick_15s").reset_index(drop=True)
    ref["ref_pressure_Pa"] = ref[["p_T13", "p_T14"]].mean(axis=1)
    return ref[["tick_15s", "ref_pressure_Pa"]]


def _extract_lying_bouts(lying_df: pd.DataFrame) -> pd.DataFrame:
    """Extract contiguous lying bouts (lying == 1, gap <= 120s) without fragmenting midnight crossings."""
    if lying_df.empty:
        return pd.DataFrame(columns=["start_ts", "end_ts", "dur_min", "mid_time", "mid_date", "mid_hour"])
    df = lying_df.sort_values("timestamp").reset_index(drop=True)
    ts = df["timestamp"].to_numpy(dtype=np.float64)
    ly = (df["lying"].to_numpy(dtype=np.float64) == 1.0)
    new_seg = np.zeros(len(df), dtype=bool)
    new_seg[1:] = (ly[1:] != ly[:-1]) | ((ts[1:] - ts[:-1]) > 120.0)
    seg_id = np.cumsum(new_seg)

    bouts = []
    for sid in np.unique(seg_id[ly]):
        mask = (seg_id == sid) & ly
        idx = np.flatnonzero(mask)
        dur_min = float(len(idx))
        s_ts = float(ts[idx[0]])
        e_ts = float(ts[idx[-1]] + 60.0)
        mid_ts = 0.5 * (s_ts + e_ts)
        bouts.append({
            "start_ts": s_ts,
            "end_ts": e_ts,
            "dur_min": dur_min,
            "mid_ts": mid_ts,
        })
    bdf = pd.DataFrame(bouts)
    if bdf.empty:
        return bdf
    bdf["mid_time"] = mc.local_time(bdf["mid_ts"])
    bdf["mid_date"] = bdf["mid_time"].dt.strftime("%Y-%m-%d")
    bdf["mid_hour"] = bdf["mid_time"].dt.floor("1h")
    return bdf


def _process_single_cow_raw(args: tuple[str, pd.DataFrame, pd.DataFrame]) -> dict[str, Any]:
    """Load and align UWB + ankle + pressure + head_direction + CBT + Jul 25 labels for one cow."""
    cow, ref_pressure, thi_df = args
    tag = "T" + cow[1:]

    cbt = mc.load_cbt(cow)
    assert bool(cbt["cbt_c"].between(35.0, 42.0).all()), f"Invalid CBT outside [35, 42] for {cow}"

    lying = mc.load_lying(cow)
    bouts = _extract_lying_bouts(lying)

    uwb = mc.load_uwb(cow)
    uwb = uwb.dropna(subset=["x", "y"]).copy()
    uwb["tick_15s"] = _snap_to_15s_tick(uwb["timestamp"].to_numpy())
    uwb = uwb.drop_duplicates("tick_15s").sort_values("tick_15s").reset_index(drop=True)
    uwb["zone"] = mc.assign_zone(uwb["x"], uwb["y"])

    # Attach 1-minute ankle lying status via nearest timestamp within 45s
    uwb = pd.merge_asof(
        uwb.sort_values("tick_15s"),
        lying[["timestamp", "lying"]].sort_values("timestamp"),
        left_on="tick_15s",
        right_on="timestamp",
        direction="nearest",
        tolerance=45.0,
        suffixes=("", "_ankle"),
    ).drop(columns=["timestamp_ankle"], errors="ignore")

    # Attach ambient THI (mean 1-min THI within 45s)
    uwb = pd.merge_asof(
        uwb.sort_values("tick_15s"),
        thi_df[["timestamp", "thi"]].sort_values("timestamp"),
        left_on="tick_15s",
        right_on="timestamp",
        direction="nearest",
        tolerance=90.0,
        suffixes=("", "_thi"),
    ).drop(columns=["timestamp_thi"], errors="ignore")

    # Align 10 Hz pressure & head_direction onto synchronized 15s ticks
    p_raw = mc._concat_days(PRESSURE_DIR / tag, tag)
    p_15 = _bin_15s_median(p_raw, ["pressure_Pa", "elevation_m"])
    p_15 = p_15.merge(ref_pressure, on="tick_15s", how="left").sort_values("tick_15s").reset_index(drop=True)
    p_15["dp_atm"] = p_15["pressure_Pa"] - p_15["ref_pressure_Pa"]
    p_15["dt_utc"] = pd.to_datetime(p_15["tick_15s"], unit="s", utc=True)
    p_indexed = p_15.set_index("dt_utc")
    # Strictly causal 6h trailing median baseline (only past & present samples)
    dp_base_6h = p_indexed["dp_atm"].rolling(FEED_BASELINE_WINDOW, min_periods=4).median()
    p_15["dp_causal"] = (p_indexed["dp_atm"] - dp_base_6h).to_numpy()

    h_raw = mc._concat_days(HEAD_DIR / tag, tag)
    h_15 = _bin_15s_median(h_raw, ["pitch", "roll", "relative_angle"])

    uwb = uwb.merge(p_15[["tick_15s", "dp_atm", "dp_causal"]], on="tick_15s", how="left")
    uwb = uwb.merge(h_15[["tick_15s", "pitch", "roll", "relative_angle"]], on="tick_15s", how="left")

    # Local CDT calendar tags
    uwb["time_cdt"] = mc.local_time(uwb["tick_15s"])
    uwb["date"] = uwb["time_cdt"].dt.strftime("%Y-%m-%d")
    uwb["hour"] = uwb["time_cdt"].dt.floor("1h")
    uwb["cow"] = cow

    # Attach Jul 25 1s camera behavior labels strictly for validation
    beh_path = BEHAV_DIR / f"{cow}_0725.csv"
    beh = pd.read_csv(beh_path)
    beh["behavior"] = beh["behavior"].astype(float).astype(int)
    beh["timestamp"] = beh["timestamp"].astype(float)
    beh_sub = beh.sort_values("timestamp")[["timestamp", "behavior"]]
    uwb_0725 = uwb[uwb["date"] == "2023-07-25"].sort_values("tick_15s").copy()
    uwb_0725 = pd.merge_asof(
        uwb_0725,
        beh_sub,
        left_on="tick_15s",
        right_on="timestamp",
        direction="nearest",
        tolerance=2.0,
        suffixes=("", "_beh"),
    ).drop(columns=["timestamp_beh"], errors="ignore")

    return {
        "cow": cow,
        "cbt": cbt,
        "lying": lying,
        "bouts": bouts,
        "uwb": uwb,
        "uwb_0725": uwb_0725,
    }


def fit_and_validate_jul25_models(cow_data: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate stall_standing & feed head-down/up on Jul 25 with strict CV, then fit deployable posture heads."""
    val_frames = [cow_data[c]["uwb_0725"] for c in mc.WEARABLE_COWS]
    vdf = pd.concat(val_frames, ignore_index=True)
    vdf_vis = vdf[vdf["behavior"].notna() & (vdf["behavior"] > 0)].copy()

    # 1) Validate stall_standing: (zone == 'stalls') & (lying == 0)
    in_stall = vdf_vis[(vdf_vis["zone"] == "stalls") & vdf_vis["lying"].notna()].copy()
    pred_stall_stand = (in_stall["lying"].to_numpy() == 0).astype(int)
    y_stand_exact = (in_stall["behavior"].to_numpy() == 2).astype(int)
    y_non_lying = (in_stall["behavior"].to_numpy() != 7).astype(int)

    all_vis = vdf_vis[vdf_vis["lying"].notna()].copy()
    pred_stall_stand_global = ((all_vis["zone"] == "stalls") & (all_vis["lying"] == 0)).to_numpy().astype(int)
    y_stand_all = (all_vis["behavior"].to_numpy() == 2).astype(int)

    stall_val = {
        "within_stall_zone_vs_behavior2_standing": _compute_metrics(y_stand_exact, pred_stall_stand),
        "within_stall_zone_vs_nonlying_not7": _compute_metrics(y_non_lying, pred_stall_stand),
        "all_visible_samples_vs_behavior2_standing": _compute_metrics(y_stand_all, pred_stall_stand_global),
    }

    # 2) Validate feed head-down (4) vs head-up (3) inside zone == 'feed'
    feed_df = vdf_vis[(vdf_vis["zone"] == "feed") & vdf_vis["behavior"].isin([3, 4])].copy()
    feed_df["y_headdown"] = (feed_df["behavior"] == 4).astype(int)
    feed_clean = feed_df.dropna(subset=["dp_causal", "pitch"]).copy()

    def _run_cv(df_sub: pd.DataFrame, feat_cols: list[str], split_mode: str) -> dict[str, Any]:
        y_all = df_sub["y_headdown"].to_numpy()
        cows = df_sub["cow"].to_numpy()
        oof_prob = np.full(len(df_sub), np.nan)
        oof_pred = np.full(len(df_sub), -1)

        if split_mode == "half_split":
            half1 = set(mc.WEARABLE_COWS[:5])
            folds = [np.isin(cows, list(half1)), ~np.isin(cows, list(half1))]
        else:
            folds = [(cows == c) for c in mc.WEARABLE_COWS]

        for test_mask in folds:
            train_mask = ~test_mask
            if not np.any(test_mask) or len(np.unique(y_all[train_mask])) < 2:
                continue
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(df_sub.loc[train_mask, feat_cols].to_numpy())
            X_te = scaler.transform(df_sub.loc[test_mask, feat_cols].to_numpy())
            clf = LogisticRegression(C=1.0, max_iter=500, random_state=42)
            clf.fit(X_tr, y_all[train_mask])
            oof_prob[test_mask] = clf.predict_proba(X_te)[:, 1]
            oof_pred[test_mask] = (oof_prob[test_mask] >= 0.5).astype(int)

        ok = oof_pred >= 0
        return _compute_metrics(y_all[ok], oof_pred[ok], oof_prob[ok])

    feed_cv = {
        "n_feed_samples_3v4": int(len(feed_clean)),
        "pos_headdown4_rate": float(feed_clean["y_headdown"].mean()),
        "loco_10fold": {
            "dp_causal_only": _run_cv(feed_clean, ["dp_causal"], "loco"),
            "pitch_only": _run_cv(feed_clean, ["pitch"], "loco"),
            "dp_causal_plus_pitch": _run_cv(feed_clean, ["dp_causal", "pitch"], "loco"),
        },
        "cow_half_cv": {
            "dp_causal_only": _run_cv(feed_clean, ["dp_causal"], "half_split"),
            "pitch_only": _run_cv(feed_clean, ["pitch"], "half_split"),
            "dp_causal_plus_pitch": _run_cv(feed_clean, ["dp_causal", "pitch"], "half_split"),
        },
    }

    # Fit deployable posture heads (joint + single-sensor fallbacks) on Jul 25 feed classes 3 vs 4
    models: dict[str, Any] = {}
    for name, cols in [
        ("joint", ["dp_causal", "pitch"]),
        ("pressure_only", ["dp_causal"]),
        ("pitch_only", ["pitch"]),
    ]:
        sub = feed_df.dropna(subset=cols)
        scaler = StandardScaler()
        X = scaler.fit_transform(sub[cols].to_numpy())
        y = sub["y_headdown"].to_numpy()
        clf = LogisticRegression(C=1.0, max_iter=500, random_state=42)
        clf.fit(X, y)
        models[name] = {
            "cols": cols,
            "scaler": scaler,
            "clf": clf,
            "coef_standardized": [float(v) for v in clf.coef_[0]],
            "intercept": float(clf.intercept_[0]),
        }

    validation_report = {
        "stall_standing_jul25": stall_val,
        "feed_headdown_jul25": feed_cv,
        "learned_feed_posture_weights": {
            k: {
                "cols": v["cols"],
                "coef_standardized": v["coef_standardized"],
                "intercept": v["intercept"],
            }
            for k, v in models.items()
        },
    }
    return models, validation_report


def _score_feed_posture(uwb: pd.DataFrame, models: dict[str, Any]) -> np.ndarray:
    """Predict P(head-down feeding) inside feed zone with single-sensor fallbacks."""
    probs = np.full(len(uwb), np.nan, dtype=np.float64)
    in_feed = (uwb["zone"] == "feed").to_numpy()
    has_dp = uwb["dp_causal"].notna().to_numpy()
    has_pitch = uwb["pitch"].notna().to_numpy()

    masks_and_keys = [
        (in_feed & has_dp & has_pitch, "joint"),
        (in_feed & has_dp & ~has_pitch, "pressure_only"),
        (in_feed & ~has_dp & has_pitch, "pitch_only"),
    ]
    for mask, key in masks_and_keys:
        if not np.any(mask):
            continue
        m = models[key]
        X = m["scaler"].transform(uwb.loc[mask, m["cols"]].to_numpy())
        probs[mask] = m["clf"].predict_proba(X)[:, 1]
    return probs


# ---------------------------------------------------------------------------
# 3. Social proximity, bunk displacement, and 1m x 1m spatial grids
# ---------------------------------------------------------------------------
def compute_pairwise_social_and_displacements(
    uwb_by_cow: dict[str, pd.DataFrame],
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Compute synchronized 15s nearest-neighbor distances & bunk displacements across C01..C10."""
    cows = mc.WEARABLE_COWS
    all_ticks = np.unique(np.concatenate([uwb_by_cow[c]["tick_15s"].to_numpy() for c in cows]))
    all_ticks.sort()
    tick_to_idx = pd.Series(np.arange(len(all_ticks)), index=all_ticks)

    n_ticks = len(all_ticks)
    n_cows = len(cows)
    X = np.full((n_ticks, n_cows), np.nan, dtype=np.float64)
    Y = np.full((n_ticks, n_cows), np.nan, dtype=np.float64)

    for ci, cow in enumerate(cows):
        df = uwb_by_cow[cow]
        idx = tick_to_idx.loc[df["tick_15s"].to_numpy()].to_numpy()
        X[idx, ci] = df["x"].to_numpy(dtype=np.float64)
        Y[idx, ci] = df["y"].to_numpy(dtype=np.float64)

    dx = X[:, :, None] - X[:, None, :]
    dy = Y[:, :, None] - Y[:, None, :]
    dist = np.hypot(dx, dy)
    # Mask self and missing tags as +inf before taking nanmin across neighbors
    eye = np.eye(n_cows, dtype=bool)[None, :, :]
    dist = np.where(eye | ~np.isfinite(dist), np.inf, dist)
    nn_mat = np.min(dist, axis=2)
    nn_mat[~np.isfinite(nn_mat)] = np.nan

    total_displacements_30s = {}
    total_displacements_15s = {}

    enriched_uwb: dict[str, pd.DataFrame] = {}
    for ci, cow in enumerate(cows):
        df = uwb_by_cow[cow].sort_values("tick_15s").reset_index(drop=True).copy()
        idx = tick_to_idx.loc[df["tick_15s"].to_numpy()].to_numpy()
        d_nn = nn_mat[idx, ci]
        df["d_nn_m"] = d_nn
        df["is_isolated"] = np.where(np.isfinite(d_nn), (d_nn > 4.0).astype(float), np.nan)
        df["is_bunk_crowded"] = np.where(
            (df["zone"] == "feed") & np.isfinite(d_nn),
            (d_nn < 1.5).astype(float),
            0.0,
        )

        # Detect bunk displacements: feed visit < 120s terminated into non-feed zone within <= 45s while neighbor < 1.5 m
        ts = df["tick_15s"].to_numpy(dtype=np.float64)
        is_f = (df["zone"] == "feed").to_numpy()
        disp_30s = np.zeros(len(df), dtype=int)
        disp_15s = np.zeros(len(df), dtype=int)

        i = 0
        n_rows = len(df)
        while i < n_rows:
            if not is_f[i]:
                i += 1
                continue
            j = i
            while j + 1 < n_rows and is_f[j + 1] and (ts[j + 1] - ts[j]) <= 45.0:
                j += 1
            n_samp = j - i + 1
            dur_s = (ts[j] - ts[i]) + UWB_STEP_S
            # Must cleanly exit feed zone rather than dropping offline / hitting end of study
            clean_exit = (j + 1 < n_rows) and (not is_f[j + 1]) and ((ts[j + 1] - ts[j]) <= 45.0)
            if clean_exit and dur_s < 120.0:
                d_end = d_nn[j]
                d_after = d_nn[j + 1]
                close_vals = [v for v in (d_end, d_after) if np.isfinite(v)]
                if close_vals and min(close_vals) < 1.5:
                    disp_15s[j] = 1
                    if n_samp >= 2:
                        disp_30s[j] = 1
            i = j + 1

        df["bunk_displacement_event"] = disp_30s
        df["bunk_displacement_event_incl_15s"] = disp_15s
        total_displacements_30s[cow] = int(disp_30s.sum())
        total_displacements_15s[cow] = int(disp_15s.sum())
        enriched_uwb[cow] = df

    social_meta = {
        "total_sync_ticks_15s": int(n_ticks),
        "bunk_displacements_30s_to_105s_by_cow": total_displacements_30s,
        "bunk_displacements_15s_to_105s_by_cow": total_displacements_15s,
    }
    return enriched_uwb, social_meta


def build_barn_spatial_tables(enriched_uwb: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build 1m x 1m daily & heat-hour spatial grids plus zone summaries for C01..C10."""
    grid_parts: list[pd.DataFrame] = []
    zone_parts: list[pd.DataFrame] = []

    for cow in mc.WEARABLE_COWS:
        df = enriched_uwb[cow].dropna(subset=["x", "y"]).copy()
        df["x_bin"] = np.floor(df["x"]).astype(int)
        df["y_bin"] = np.floor(df["y"]).astype(int)
        df["lying_num"] = df["lying"].fillna(0.0).to_numpy(dtype=np.float64)
        df["standing_num"] = np.where(df["lying"].notna(), (df["lying"] == 0).astype(float), 0.0)
        df["is_heat"] = df["thi"].fillna(-1.0) >= 72.0

        regime_masks = {
            "all": np.ones(len(df), dtype=bool),
            "heat_thi_ge_72": df["is_heat"].to_numpy(),
            "cool_thi_lt_72": (~df["is_heat"] & df["thi"].notna()).to_numpy(),
        }

        for regime, rmask in regime_masks.items():
            sub = df.loc[rmask]
            if sub.empty:
                continue
            total_regime_samples = float(len(sub))

            g = (
                sub.groupby(["cow", "date", "x_bin", "y_bin"], as_index=False)
                .agg(
                    samples=("tick_15s", "count"),
                    lying_samples=("lying_num", "sum"),
                    standing_samples=("standing_num", "sum"),
                )
            )
            g["regime"] = regime
            g["x_center_m"] = g["x_bin"] + 0.5
            g["y_center_m"] = g["y_bin"] + 0.5
            g["zone"] = mc.assign_zone(g["x_center_m"], g["y_center_m"]).to_numpy()
            g["minutes"] = g["samples"] * 0.25
            g["lying_minutes"] = g["lying_samples"] * 0.25
            g["standing_minutes"] = g["standing_samples"] * 0.25

            day_tot = g.groupby("date")["samples"].transform("sum")
            g["pct_of_cow_regime_time"] = np.round(100.0 * g["samples"] / np.maximum(day_tot, 1), 3)
            grid_parts.append(
                g[
                    [
                        "cow", "date", "regime", "x_bin", "y_bin", "x_center_m", "y_center_m",
                        "zone", "samples", "minutes", "lying_minutes", "standing_minutes",
                        "pct_of_cow_regime_time",
                    ]
                ]
            )

            # Zone summary by (cow, date, regime)
            z = sub.copy()
            z["stall_standing"] = ((z["zone"] == "stalls") & (z["lying"] == 0)).astype(int)
            z["stall_lying"] = ((z["zone"] == "stalls") & (z["lying"] == 1)).astype(int)
            zc = z.pivot_table(index=["cow", "date"], columns="zone", values="tick_15s", aggfunc="count", fill_value=0)
            for zn in ["feed", "water", "stalls", "alley", "outside"]:
                if zn not in zc.columns:
                    zc[zn] = 0
            zc = zc[["feed", "water", "stalls", "alley", "outside"]].reset_index()
            for zn in ["feed", "water", "stalls", "alley", "outside"]:
                zc[f"{zn}_min"] = zc[zn] * 0.25
            tot_z = zc[["feed", "water", "stalls", "alley", "outside"]].sum(axis=1)
            zc["total_uwb_min"] = tot_z * 0.25
            st_extra = z.groupby(["cow", "date"], as_index=False).agg(
                stall_standing_samples=("stall_standing", "sum"),
                stall_lying_samples=("stall_lying", "sum"),
                thi_mean_regime=("thi", "mean"),
            )
            zc = zc.merge(st_extra, on=["cow", "date"], how="left")
            zc["stall_standing_min"] = zc["stall_standing_samples"] * 0.25
            zc["stall_lying_min"] = zc["stall_lying_samples"] * 0.25
            zc["regime"] = regime
            for zn in ["feed", "water", "stalls", "alley", "outside"]:
                zc[f"{zn}_pct"] = np.round(100.0 * zc[f"{zn}_min"] / np.maximum(zc["total_uwb_min"], 1e-6), 2)
            zone_parts.append(
                zc[
                    [
                        "cow", "date", "regime", "total_uwb_min", "thi_mean_regime",
                        "feed_min", "water_min", "stalls_min", "alley_min", "outside_min",
                        "feed_pct", "water_pct", "stalls_pct", "alley_pct", "outside_pct",
                        "stall_standing_min", "stall_lying_min",
                    ]
                ]
            )

    pos_df = pd.concat(grid_parts, ignore_index=True).sort_values(["cow", "date", "regime", "x_bin", "y_bin"]).reset_index(drop=True)
    zone_df = pd.concat(zone_parts, ignore_index=True).sort_values(["cow", "date", "regime"]).reset_index(drop=True)
    return pos_df, zone_df


# ---------------------------------------------------------------------------
# 4. Build enriched_hourly.csv & enriched_daily.csv for all 16 cows
# ---------------------------------------------------------------------------
def build_enriched_hourly_and_daily(
    cow_data: dict[str, dict[str, Any]],
    enriched_uwb: dict[str, pd.DataFrame],
    thi_df: pd.DataFrame,
    base_hourly: pd.DataFrame,
    base_daily: pd.DataFrame,
    imu_hourly: pd.DataFrame | None = None,
    imu_daily: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build enriched_hourly (all 16 cows x study hours) & enriched_daily (all 16 cows x 15 days)."""
    # Ambient THI hourly series with NRC check and strictly causal 5h lag
    t_df = thi_df.copy()
    t_df["thi_nrc"] = compute_nrc_thi(t_df["air_temp_c"], t_df["humidity_pct"])
    max_thi_nrc_diff = float(np.nanmax(np.abs(t_df["thi_nrc"] - t_df["thi"])))
    t_df["hour_cdt"] = t_df["time"].dt.floor("1h")
    thi_h = (
        t_df.groupby("hour_cdt", as_index=False)
        .agg(
            air_temp_c=("air_temp_c", "mean"),
            humidity_pct=("humidity_pct", "mean"),
            thi=("thi", "mean"),
            thi_nrc=("thi_nrc", "mean"),
        )
        .sort_values("hour_cdt")
        .reset_index(drop=True)
    )
    # Causal 5-hour lagged THI: lookup THI at (t - 5h) cleanly via exact hour index
    thi_lookup = thi_h.set_index("hour_cdt")["thi"]
    thi_h["thi_lag_5h"] = (thi_h["hour_cdt"] - pd.Timedelta(hours=5)).map(thi_lookup)

    study_hours = thi_h["hour_cdt"].tolist()

    # Daily ambient THI summary + overnight (00:00-05:00 CDT) mean THI
    t_df["date"] = t_df["time"].dt.strftime("%Y-%m-%d")
    t_df["hour_of_day"] = t_df["time"].dt.hour
    thi_d = t_df.groupby("date", as_index=False).agg(
        thi_nrc_mean=("thi_nrc", "mean"),
        thi_nrc_max=("thi_nrc", "max"),
    )
    thi_h["date"] = thi_h["hour_cdt"].dt.strftime("%Y-%m-%d")
    thi_lag_d = thi_h.groupby("date", as_index=False).agg(
        thi_lag_5h_mean=("thi_lag_5h", "mean"),
        thi_lag_5h_max=("thi_lag_5h", "max"),
    )
    night_thi_d = (
        t_df[t_df["hour_of_day"] < 5]
        .groupby("date", as_index=False)["thi"]
        .mean()
        .rename(columns={"thi": "night_thi_00_05_mean"})
    )

    # Aggregate UWB + posture + social + bout + night CBT per wearable cow
    wear_hourly_parts: list[pd.DataFrame] = []
    wear_daily_parts: list[pd.DataFrame] = []

    for cow in mc.WEARABLE_COWS:
        u = enriched_uwb[cow].copy()
        u["stall_standing"] = ((u["zone"] == "stalls") & (u["lying"] == 0)).astype(int)
        u["stall_lying"] = ((u["zone"] == "stalls") & (u["lying"] == 1)).astype(int)
        u["feed_obs"] = ((u["zone"] == "feed") & u["pred_headdown"].notna()).astype(int)
        u["feed_hd"] = ((u["zone"] == "feed") & (u["pred_headdown"] == 1)).astype(int)
        u["feed_hu"] = ((u["zone"] == "feed") & (u["pred_headdown"] == 0)).astype(int)
        u["iso_flag"] = u["is_isolated"].fillna(0.0)
        u["iso_obs"] = u["is_isolated"].notna().astype(int)

        u["feed_zone_flag"] = (u["zone"] == "feed").astype(int)
        uh = u.groupby("hour", as_index=False).agg(
            uwb_valid_samples=("tick_15s", "count"),
            feed_zone_samples=("feed_zone_flag", "sum"),
            stall_standing_samples=("stall_standing", "sum"),
            stall_lying_samples=("stall_lying", "sum"),
            feed_posture_obs_samples=("feed_obs", "sum"),
            feed_headdown_samples=("feed_hd", "sum"),
            feed_headup_samples=("feed_hu", "sum"),
            nearest_neighbor_median_m=("d_nn_m", "median"),
            social_isolation_samples=("iso_flag", "sum"),
            social_isolation_obs=("iso_obs", "sum"),
            bunk_crowding_samples=("is_bunk_crowded", "sum"),
            bunk_displacement_count=("bunk_displacement_event", "sum"),
        )
        uh["cow"] = cow
        uh = uh.rename(columns={"hour": "hour_cdt"})
        uh["stall_standing_min"] = uh["stall_standing_samples"] * 0.25
        uh["stall_lying_min"] = uh["stall_lying_samples"] * 0.25
        uh["feed_posture_obs_min"] = uh["feed_posture_obs_samples"] * 0.25
        no_feed_visit = (uh["uwb_valid_samples"] > 0) & (uh["feed_zone_samples"] == 0)
        uh["feed_headdown_min"] = np.where(
            uh["feed_posture_obs_samples"] > 0,
            uh["feed_headdown_samples"] * 0.25,
            np.where(no_feed_visit, 0.0, np.nan),
        )
        uh["feed_headup_idle_min"] = np.where(
            uh["feed_posture_obs_samples"] > 0,
            uh["feed_headup_samples"] * 0.25,
            np.where(no_feed_visit, 0.0, np.nan),
        )
        uh["social_isolation_min"] = np.where(
            uh["social_isolation_obs"] > 0, uh["social_isolation_samples"] * 0.25, np.nan
        )
        uh["bunk_crowding_min"] = uh["bunk_crowding_samples"] * 0.25

        # Lying bouts by midpoint hour & date
        bouts = cow_data[cow]["bouts"]
        if not bouts.empty:
            bh = bouts.groupby("mid_hour", as_index=False)["dur_min"].mean().rename(
                columns={"mid_hour": "hour_cdt", "dur_min": "lying_bout_mean_dur_min"}
            )
            bd = bouts.groupby("mid_date", as_index=False).agg(
                lying_bout_mean_dur_min=("dur_min", "mean"),
                lying_bout_max_dur_min=("dur_min", "max"),
                lying_bout_count_true=("dur_min", "count"),
            ).rename(columns={"mid_date": "date"})
            uh = uh.merge(bh, on="hour_cdt", how="left")
        else:
            uh["lying_bout_mean_dur_min"] = np.nan
            bd = pd.DataFrame(columns=["date", "lying_bout_mean_dur_min", "lying_bout_max_dur_min", "lying_bout_count_true"])

        wear_hourly_parts.append(
            uh[
                [
                    "cow", "hour_cdt", "stall_standing_min", "stall_lying_min",
                    "feed_headdown_min", "feed_headup_idle_min", "feed_posture_obs_min",
                    "nearest_neighbor_median_m", "social_isolation_min",
                    "bunk_crowding_min", "bunk_displacement_count",
                    "lying_bout_mean_dur_min",
                ]
            ]
        )

        # Daily UWB + posture + social aggregation
        ud = u.groupby("date", as_index=False).agg(
            stall_standing_samples=("stall_standing", "sum"),
            stall_lying_samples=("stall_lying", "sum"),
            feed_posture_obs_samples=("feed_obs", "sum"),
            feed_headdown_samples=("feed_hd", "sum"),
            feed_headup_samples=("feed_hu", "sum"),
            nearest_neighbor_median_m=("d_nn_m", "median"),
            nearest_neighbor_p10_m=("d_nn_m", lambda s: float(np.nanpercentile(s.dropna(), 10)) if s.notna().any() else np.nan),
            social_isolation_samples=("iso_flag", "sum"),
            social_isolation_obs=("iso_obs", "sum"),
            bunk_crowding_samples=("is_bunk_crowded", "sum"),
            bunk_displacement_count=("bunk_displacement_event", "sum"),
        )
        ud["cow"] = cow
        ud["stall_standing_min"] = ud["stall_standing_samples"] * 0.25
        ud["stall_lying_min"] = ud["stall_lying_samples"] * 0.25
        tot_st = ud["stall_standing_min"] + ud["stall_lying_min"]
        ud["stall_standing_pct"] = np.where(tot_st > 0, np.round(100.0 * ud["stall_standing_min"] / tot_st, 2), np.nan)
        ud["feed_posture_obs_min"] = ud["feed_posture_obs_samples"] * 0.25
        ud["feed_headdown_min"] = np.where(
            ud["feed_posture_obs_samples"] > 0, ud["feed_headdown_samples"] * 0.25, np.nan
        )
        ud["feed_headup_idle_min"] = np.where(
            ud["feed_posture_obs_samples"] > 0, ud["feed_headup_samples"] * 0.25, np.nan
        )
        ud["feed_headdown_pct"] = np.where(
            ud["feed_posture_obs_samples"] > 0,
            np.round(100.0 * ud["feed_headdown_samples"] / ud["feed_posture_obs_samples"], 2),
            np.nan,
        )
        ud["social_isolation_min"] = np.where(
            ud["social_isolation_obs"] > 0, ud["social_isolation_samples"] * 0.25, np.nan
        )
        ud["bunk_crowding_min"] = ud["bunk_crowding_samples"] * 0.25

        # Strictly causal night_cbt_recovery_c: mean CBT 00:00-05:00 minus strictly prior cool-night (THI < 68) mean CBT
        cbt_c = cow_data[cow]["cbt"].copy()
        cbt_c["date"] = cbt_c["time"].dt.strftime("%Y-%m-%d")
        cbt_c["hod"] = cbt_c["time"].dt.hour
        nc = (
            cbt_c[cbt_c["hod"] < 5]
            .groupby("date", as_index=False)
            .agg(night_cbt_00_05_c=("cbt_c", "mean"), night_cbt_min=("cbt_c", "count"))
        )
        # Require at least 60 minutes in 00:00-05:00 window
        nc.loc[nc["night_cbt_min"] < 60, "night_cbt_00_05_c"] = np.nan

        day_frame = pd.DataFrame({"date": STUDY_DATES}).merge(night_thi_d, on="date", how="left").merge(nc, on="date", how="left")
        day_frame = day_frame.sort_values("date").reset_index(drop=True)
        bases = []
        recovs = []
        cool_vals: list[float] = []
        for _, dr in day_frame.iterrows():
            base_val = float(np.mean(cool_vals)) if cool_vals else np.nan
            cur_cbt = dr["night_cbt_00_05_c"]
            recov = float(cur_cbt - base_val) if (pd.notna(cur_cbt) and pd.notna(base_val)) else np.nan
            bases.append(base_val)
            recovs.append(recov)
            # Only append AFTER scoring target date so baseline is strictly causal (< date)
            if pd.notna(cur_cbt) and pd.notna(dr["night_thi_00_05_mean"]) and float(dr["night_thi_00_05_mean"]) < COOL_NIGHT_THI_THRESHOLD:
                cool_vals.append(float(cur_cbt))
        day_frame["cow_cool_night_cbt_base_c"] = bases
        day_frame["night_cbt_recovery_c"] = recovs
        day_frame["cow"] = cow

        ud = ud.merge(
            day_frame[["cow", "date", "night_cbt_00_05_c", "cow_cool_night_cbt_base_c", "night_cbt_recovery_c"]],
            on=["cow", "date"],
            how="outer",
        )
        ud = ud.merge(bd, on="date", how="left")
        wear_daily_parts.append(
            ud[
                [
                    "cow", "date", "stall_standing_min", "stall_lying_min", "stall_standing_pct",
                    "feed_headdown_min", "feed_headup_idle_min", "feed_posture_obs_min", "feed_headdown_pct",
                    "nearest_neighbor_median_m", "nearest_neighbor_p10_m", "social_isolation_min",
                    "bunk_crowding_min", "bunk_displacement_count",
                    "night_cbt_00_05_c", "cow_cool_night_cbt_base_c", "night_cbt_recovery_c",
                    "lying_bout_mean_dur_min", "lying_bout_max_dur_min", "lying_bout_count_true",
                ]
            ]
        )

    wear_h = pd.concat(wear_hourly_parts, ignore_index=True)
    wear_h["hour_cdt"] = pd.to_datetime(wear_h["hour_cdt"]).dt.as_unit("us")
    wear_d = pd.concat(wear_daily_parts, ignore_index=True)

    # Full 16-cow hourly skeleton across all study hours
    thi_h["hour_cdt"] = pd.to_datetime(thi_h["hour_cdt"]).dt.as_unit("us")
    bh = base_hourly.copy()
    bh["hour_cdt"] = pd.to_datetime(bh["time"], utc=True).dt.tz_convert(mc.TZ).dt.as_unit("us")
    grid_h = pd.MultiIndex.from_product([mc.ALL_COWS, thi_h["hour_cdt"].tolist()], names=["cow", "hour_cdt"]).to_frame(index=False)
    grid_h["hour_cdt"] = pd.to_datetime(grid_h["hour_cdt"]).dt.as_unit("us")
    grid_h = grid_h.merge(
        thi_h[["hour_cdt", "air_temp_c", "humidity_pct", "thi", "thi_nrc", "thi_lag_5h"]],
        on="hour_cdt",
        how="left",
    )
    bh_sensor_cols = [c for c in bh.columns if c not in {"time", "air_temp_c", "humidity_pct", "thi"}]
    eh = grid_h.merge(bh[bh_sensor_cols], on=["cow", "hour_cdt"], how="left")
    eh = eh.merge(wear_h, on=["cow", "hour_cdt"], how="left")
    if imu_hourly is not None and not imu_hourly.empty:
        ih = imu_hourly.copy()
        ih["hour_cdt"] = pd.to_datetime(ih["time"], utc=True).dt.tz_convert(mc.TZ).dt.as_unit("us")
        ih_cols = [
            c for c in [
                "cow", "hour_cdt", "imu_rumination_min", "imu_rumination_prob_sum",
                "imu_mast_prominence", "imu_valid_minutes",
            ] if c in ih.columns
        ]
        eh = eh.merge(ih[ih_cols].drop_duplicates(["cow", "hour_cdt"]), on=["cow", "hour_cdt"], how="left")
    eh["has_wearables"] = eh["cow"].isin(mc.WEARABLE_COWS).astype(int)
    eh["time"] = eh["hour_cdt"].dt.strftime("%Y-%m-%d %H:%M:%S%z").str.replace(r"(\+|\-)(\d{2})(\d{2})$", r"\1\2:\3", regex=True)
    eh["date"] = eh["hour_cdt"].dt.strftime("%Y-%m-%d")
    eh["hour"] = eh["hour_cdt"].dt.hour.astype(int)

    # Enforce strict [35, 42] CBT bounds and physical IMU rumination bounds on hourly summary
    if eh["cbt_mean_c"].notna().any():
        assert bool(eh["cbt_mean_c"].dropna().between(35.0, 42.0).all()), "Hourly CBT out of bounds!"
    if "imu_rumination_min" in eh.columns and eh["imu_rumination_min"].notna().any():
        valid_imu = eh["imu_rumination_min"].notna()
        assert bool(eh.loc[valid_imu, "imu_rumination_min"].between(0.0, 60.0).all()), "Hourly IMU rumination out of [0, 60]!"
        assert bool((eh.loc[valid_imu, "imu_rumination_min"] <= eh.loc[valid_imu, "imu_valid_minutes"]).all()), "Hourly IMU rumination exceeds valid minutes!"
        assert bool(eh.loc[eh["has_wearables"] == 0, "imu_rumination_min"].isna().all()), "Non-wearable cow has hourly IMU rumination!"

    lead_cols = ["time", "date", "hour", "cow", "has_wearables"]
    other_cols = [c for c in eh.columns if c not in set(lead_cols) | {"hour_cdt"}]
    eh = eh[lead_cols + other_cols].sort_values(["cow", "time"]).reset_index(drop=True)

    # Full 16-cow x 15-day enriched daily table
    bd_base = base_daily.copy()
    bd_base["date"] = pd.to_datetime(bd_base["date"]).dt.strftime("%Y-%m-%d")
    grid_d = pd.MultiIndex.from_product([mc.ALL_COWS, STUDY_DATES], names=["cow", "date"]).to_frame(index=False)
    ed = grid_d.merge(bd_base, on=["cow", "date"], how="left")
    ed = ed.merge(thi_d, on="date", how="left")
    ed = ed.merge(thi_lag_d, on="date", how="left")
    ed = ed.merge(night_thi_d, on="date", how="left")
    ed = ed.merge(wear_d, on=["cow", "date"], how="left")
    if imu_daily is not None and not imu_daily.empty:
        id_df = imu_daily.copy()
        id_df["date"] = pd.to_datetime(id_df["date"]).dt.strftime("%Y-%m-%d")
        id_cols = [
            c for c in [
                "cow", "date", "imu_rumination_min", "imu_rumination_prob_min",
                "imu_rumination_bouts", "imu_rumination_bout_mean_min",
                "imu_rumination_night_frac", "imu_rumination_afternoon_min",
                "imu_rumination_cov",
            ] if c in id_df.columns
        ]
        ed = ed.merge(id_df[id_cols].drop_duplicates(["cow", "date"]), on=["cow", "date"], how="left")
    ed["has_wearables"] = ed["cow"].isin(mc.WEARABLE_COWS).astype(int)

    # Fill missing lying_bout_mean_dur_min from lying_min / lying_bouts only if bout count > 0 and midpoint had none
    fallback_dur = np.where(ed["lying_bouts"] > 0, ed["lying_min"] / ed["lying_bouts"], np.nan)
    ed["lying_bout_mean_dur_min"] = ed["lying_bout_mean_dur_min"].fillna(pd.Series(fallback_dur, index=ed.index))

    if ed["cbt_mean_c"].notna().any():
        assert bool(ed["cbt_mean_c"].dropna().between(35.0, 42.0).all()), "Daily CBT out of bounds!"
    if "imu_rumination_min" in ed.columns:
        w_req = [
            "imu_rumination_min", "imu_rumination_bouts",
            "imu_rumination_afternoon_min", "imu_rumination_night_frac", "imu_rumination_cov",
        ]
        assert bool(ed.loc[ed["has_wearables"] == 1, w_req].notna().all().all()), "Missing daily IMU rumination fields for wearable cows!"
        assert bool(ed["imu_rumination_min"].dropna().between(0.0, 1440.0).all()), "Daily IMU rumination out of [0, 1440]!"
        assert bool(ed["imu_rumination_cov"].dropna().between(0.0, 1.0).all()), "Daily IMU coverage out of [0, 1]!"
        assert bool(ed["imu_rumination_night_frac"].dropna().between(0.0, 1.0).all()), "Daily IMU night frac out of [0, 1]!"
        assert bool(ed.loc[ed["has_wearables"] == 0, "imu_rumination_min"].isna().all()), "Non-wearable cow has daily IMU rumination!"

    ed = ed.sort_values(["cow", "date"]).reset_index(drop=True)

    stats = {
        "max_abs_diff_thi_vs_nrc": max_thi_nrc_diff,
        "hourly_rows": int(len(eh)),
        "hourly_cols": int(len(eh.columns)),
        "daily_rows": int(len(ed)),
        "daily_cols": int(len(ed.columns)),
        "study_hours_count": int(len(study_hours)),
    }
    return eh, ed, stats


def build_all_enriched_features(max_workers: int = 4, out_dir: Path | None = None) -> dict[str, Any]:
    """Orchestrate full Phase 2 multimodal feature generation and write CSVs to processed dir."""
    out = out_dir or PROCESSED_DIR
    out.mkdir(parents=True, exist_ok=True)

    # Verify raw C09 CBT glitch filter directly
    raw_c09_cbt = pd.read_csv(RAW_SENSOR / "main_data" / "cbt" / "C09.csv")
    c09_glitches = int((~raw_c09_cbt["temperature_C"].between(35.0, 42.0)).sum())

    base_hourly = pd.read_csv(out / "mmcows_hourly.csv")
    base_daily = pd.read_csv(out / "mmcows_daily.csv")

    lc_df, outcomes_df, lc_meta = build_lifecycle_and_outcomes()
    ref_pressure = _load_ref_pressure_15s()
    thi_df = mc.load_thi()

    tasks = [(cow, ref_pressure, thi_df) for cow in mc.WEARABLE_COWS]
    cow_data: dict[str, dict[str, Any]] = {}
    if max_workers > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            for res in pool.map(_process_single_cow_raw, tasks):
                cow_data[res["cow"]] = res
    else:
        for t in tasks:
            res = _process_single_cow_raw(t)
            cow_data[res["cow"]] = res

    posture_models, val_report = fit_and_validate_jul25_models(cow_data)

    uwb_scored: dict[str, pd.DataFrame] = {}
    for cow in mc.WEARABLE_COWS:
        u = cow_data[cow]["uwb"].copy()
        probs = _score_feed_posture(u, posture_models)
        u["prob_headdown"] = probs
        u["pred_headdown"] = np.where(np.isfinite(probs), (probs >= 0.5).astype(float), np.nan)
        uwb_scored[cow] = u

    imu_h_path = out / "imu_rumination_hourly.csv"
    imu_d_path = out / "imu_rumination_daily.csv"
    imu_val_path = out / "imu_rumination_validation.json"
    imu_min0725_path = out / "imu_rumination_minute_0725.csv.gz"
    if not (imu_h_path.exists() and imu_d_path.exists()):
        import rumination_imu_teacher as rit
        rit.build_imu_rumination_teacher(max_workers=max_workers, out_dir=out)
    imu_hourly_df = pd.read_csv(imu_h_path)
    imu_daily_df = pd.read_csv(imu_d_path)
    imu_val = json.loads(imu_val_path.read_text()) if imu_val_path.exists() else {}

    enriched_uwb, social_meta = compute_pairwise_social_and_displacements(uwb_scored)
    pos_df, zone_df = build_barn_spatial_tables(enriched_uwb)
    eh_df, ed_df, ed_stats = build_enriched_hourly_and_daily(
        cow_data, enriched_uwb, thi_df, base_hourly, base_daily,
        imu_hourly=imu_hourly_df, imu_daily=imu_daily_df,
    )

    # Audit IMU rumination physiological range, zero feeding leakage, heat suppression, and C01 Jul 29-Aug 03 shift
    full_rum = ed_df[(ed_df["has_wearables"] == 1) & (ed_df["imu_rumination_cov"] >= 0.85)].copy()
    cool_rum = full_rum[full_rum["thi_max"] < 74.0]
    mod_rum = full_rum[(full_rum["thi_max"] >= 74.0) & (full_rum["thi_max"] < 78.0)]
    hot_rum = full_rum[full_rum["thi_max"] >= 78.0]
    c01_window = ed_df[(ed_df["cow"] == "C01") & (ed_df["date"] >= "2023-07-26") & (ed_df["date"] <= "2023-08-03")][
        ["date", "milk_kg", "cbt_mean_c", "thi_max", "imu_rumination_min", "imu_rumination_afternoon_min", "imu_rumination_bouts", "imu_rumination_night_frac", "imu_rumination_cov"]
    ]
    leakage_audit: dict[str, Any] = {}
    if imu_min0725_path.exists():
        rm = pd.read_csv(imu_min0725_path)
        beh_frames = []
        for cow in mc.WEARABLE_COWS:
            bp = BEHAV_DIR / f"{cow}_0725.csv"
            if bp.exists():
                bdf = pd.read_csv(bp)
                bdf["minute_ts"] = (bdf["timestamp"].astype(int) // 60) * 60
                bm = bdf.groupby("minute_ts")["behavior"].agg(lambda s: int(s.mode().iloc[0])).reset_index()
                bm["cow"] = cow
                beh_frames.append(bm)
        rm_gt = rm.merge(pd.concat(beh_frames, ignore_index=True), on=["cow", "minute_ts"], how="left")
        vis = rm_gt[rm_gt["behavior"] > 0]
        feed_vis = vis[vis["behavior"].isin([3, 4])]
        walk_vis = vis[vis["behavior"] == 1]
        rum_rows = rm_gt[rm_gt["is_ruminating"] == 1]
        leakage_audit = {
            "uwb_feed_or_water_quiescence_violations": int(((rm["is_ruminating"] == 1) & (rm["ank_lying"] < 0.5) & rm["uwb_zone"].isin(["feed", "water"])).sum()),
            "gt_modal_active_feeding_minutes_total": int(len(feed_vis)),
            "gt_modal_active_feeding_flagged_rum": int((feed_vis["is_ruminating"] == 1).sum()),
            "gt_modal_active_feeding_leakage_pct": round(100.0 * float((feed_vis["is_ruminating"] == 1).mean()), 3) if len(feed_vis) else 0.0,
            "gt_modal_walking_minutes_total": int(len(walk_vis)),
            "gt_modal_walking_flagged_rum": int((walk_vis["is_ruminating"] == 1).sum()),
            "gt_modal_walking_share_of_all_rum_pct": round(100.0 * float((rum_rows["behavior"] == 1).mean()), 3) if len(rum_rows) else 0.0,
            "gt_modal_lying_or_standing_share_of_visible_rum_pct": round(100.0 * float(vis.loc[vis["is_ruminating"] == 1, "behavior"].isin([2, 7]).mean()), 2),
        }
    imu_audit = {
        "teacher_validation_json": imu_val,
        "hourly_matched_rows": int(eh_df["imu_rumination_min"].notna().sum()),
        "daily_wearable_rows_nonnull": int(ed_df["imu_rumination_min"].notna().sum()),
        "full_day_count_cov_ge_085": int(len(full_rum)),
        "full_day_daily_min_range": [float(full_rum["imu_rumination_min"].min()), float(full_rum["imu_rumination_min"].max())],
        "full_day_mean_min": round(float(full_rum["imu_rumination_min"].mean()), 1),
        "full_day_median_min": round(float(full_rum["imu_rumination_min"].median()), 1),
        "heat_wave_afternoon_audit": {
            "cool_days_thi_lt_74_n": int(len(cool_rum)),
            "cool_days_afternoon_mean_min": round(float(cool_rum["imu_rumination_afternoon_min"].mean()), 1),
            "moderate_days_thi_74_78_n": int(len(mod_rum)),
            "moderate_days_afternoon_mean_min": round(float(mod_rum["imu_rumination_afternoon_min"].mean()), 1),
            "peak_heat_days_thi_ge_78_n": int(len(hot_rum)),
            "peak_heat_days_afternoon_mean_min": round(float(hot_rum["imu_rumination_afternoon_min"].mean()), 1),
        },
        "c01_late_july_early_aug_rumination_trajectory": c01_window.round(3).to_dict(orient="records"),
        "lowest_full_days": full_rum.nsmallest(5, "imu_rumination_min")[["cow", "date", "imu_rumination_min", "imu_rumination_afternoon_min", "thi_max", "milk_kg", "cbt_mean_c", "stall_standing_min"]].round(3).to_dict(orient="records"),
        "jul25_modal_leakage_audit": leakage_audit,
    }

    paths = {
        "lifecycle_context": out / "lifecycle_context.csv",
        "post_study_outcomes": out / "post_study_outcomes.csv",
        "enriched_hourly": out / "enriched_hourly.csv",
        "enriched_daily": out / "enriched_daily.csv",
        "barn_positions": out / "barn_positions.csv",
        "barn_zone_summary": out / "barn_zone_summary.csv",
        "validation_summary": out / "feature_validation_summary.json",
    }

    lc_df.to_csv(paths["lifecycle_context"], index=False)
    outcomes_df.to_csv(paths["post_study_outcomes"], index=False)
    eh_df.to_csv(paths["enriched_hourly"], index=False)
    ed_df.to_csv(paths["enriched_daily"], index=False)
    pos_df.to_csv(paths["barn_positions"], index=False)
    zone_df.to_csv(paths["barn_zone_summary"], index=False)

    summary = {
        "outputs": {k: str(v) for k, v in paths.items()},
        "shapes": {
            "lifecycle_context": list(lc_df.shape),
            "post_study_outcomes": list(outcomes_df.shape),
            "enriched_hourly": list(eh_df.shape),
            "enriched_daily": list(ed_df.shape),
            "barn_positions": list(pos_df.shape),
            "barn_zone_summary": list(zone_df.shape),
        },
        "columns": {
            "lifecycle_context": lc_df.columns.tolist(),
            "post_study_outcomes": outcomes_df.columns.tolist(),
            "enriched_hourly": eh_df.columns.tolist(),
            "enriched_daily": ed_df.columns.tolist(),
            "barn_positions": pos_df.columns.tolist(),
            "barn_zone_summary": zone_df.columns.tolist(),
        },
        "cbt_c09_glitches_filtered": c09_glitches,
        "thi_and_table_stats": ed_stats,
        "lifecycle_audit": lc_meta,
        "jul25_validation": val_report,
        "social_proximity_audit": social_meta,
        "imu_rumination_audit": imu_audit,
    }
    with open(paths["validation_summary"], "w") as f:
        json.dump(summary, f, indent=2)
    return summary
