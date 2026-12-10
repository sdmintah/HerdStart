"""16-cow Jul 25 Camera-Only Vision Benchmark and 4-Camera Visual Proof Strip.

Evaluates neis-lab/mmcows predicted labels (pred_labels/0725/cam_1..4) fused with
camera-derived 3D body localization (visual_data/visual_location/C01..C16) against
Jul 25 ground-truth behavior labels (behavior_labels/individual/C01..C16_0725.csv),
and benchmarks Camera-Only vs Wearable (UWB + Ankle) across held-out cow folds
(C01-C05 vs C06-C10, plus un-collared C11-C16 for Camera-Only).

Also renders lightweight (< 120 KB) 4-camera annotated JPEG evidence cards into
app_data/visual_proof/ indexed by app_data/visual_proof_manifest.json.
"""
from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.ensemble import HistGradientBoostingClassifier

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
import camera_lameness_rumination as clr  # noqa: E402
import mmcows as mc  # noqa: E402

BEH_SHORT = {
    0: "Unk",
    1: "Walk",
    2: "Stand",
    3: "FeedUp",
    4: "FeedDn",
    5: "Lick",
    6: "Drink",
    7: "Lie",
}

BEH_NAME = {
    "lying": [7],
    "standing": [2],
    "feeding": [3, 4],
    "feeding_head_up": [3],
    "feeding_head_down": [4],
    "drinking": [6],
    "walking": [1],
}


def _load_jul25_grid(raw_root: Path) -> tuple[np.ndarray, list[str], dict[int, np.ndarray]]:
    """Load canonical 5040 timestamps (15s cadence, 02:57:26..23:57:11 CDT) from visual_location."""
    c1 = pd.read_csv(raw_root / "visual_data" / "visual_location" / "C01" / "C01_0725.csv")
    ts_grid = c1["timestamp"].astype(int).to_numpy()
    vis_locs: dict[int, np.ndarray] = {}
    for cid in range(1, 17):
        cow = f"C{cid:02d}"
        df = pd.read_csv(raw_root / "visual_data" / "visual_location" / cow / f"{cow}_0725.csv")
        df["ts"] = df["timestamp"].astype(int)
        df = df.set_index("ts").reindex(ts_grid)
        vis_locs[cid] = df[["loc_x_cm", "loc_y_cm", "loc_z_cm"]].to_numpy(dtype=float) / 100.0
    cam1_files = sorted(os.listdir(raw_root / "pred_labels" / "0725" / "cam_1"))
    ts_to_fname = {int(f.split("_")[0]): f for f in cam1_files}
    fnames = [ts_to_fname[int(t)] for t in ts_grid]
    return ts_grid, fnames, vis_locs


def _load_pred_labels_tensor(raw_root: Path, ts_grid: np.ndarray, fnames: list[str]) -> dict[str, np.ndarray]:
    """Parse all 4 cameras' pred_labels into aligned (16, T, ...) tensors."""
    n_cows = 16
    n_t = len(ts_grid)
    votes = np.zeros((n_cows, n_t, 8), dtype=np.float32)
    n_cams = np.zeros((n_cows, n_t), dtype=np.int8)
    max_area = np.zeros((n_cows, n_t), dtype=np.float32)

    pred_base = raw_root / "pred_labels" / "0725"
    cams = ["cam_1", "cam_2", "cam_3", "cam_4"]
    for t_idx, fname in enumerate(fnames):
        seen_cams = np.zeros(n_cows, dtype=np.int8)
        for cam in cams:
            fpath = pred_base / cam / fname
            if not fpath.exists():
                continue
            per_cow_best: dict[int, tuple[float, int]] = {}
            with open(fpath, "r") as fh:
                for line in fh:
                    parts = line.strip().split()
                    if len(parts) < 6:
                        continue
                    cid = int(float(parts[0]))
                    w = float(parts[3])
                    h = float(parts[4])
                    beh = int(float(parts[5]))
                    if not (1 <= cid <= 16 and 1 <= beh <= 7):
                        continue
                    area = w * h
                    if cid not in per_cow_best or area > per_cow_best[cid][0]:
                        per_cow_best[cid] = (area, beh)
            for cid, (area, beh) in per_cow_best.items():
                ci = cid - 1
                votes[ci, t_idx, beh] += area
                seen_cams[ci] += 1
                if area > max_area[ci, t_idx]:
                    max_area[ci, t_idx] = area
        n_cams[:, t_idx] = seen_cams

    return {"votes": votes, "n_cams": n_cams, "max_area": max_area}


def _load_gt_behaviors(raw_root: Path, ts_grid: np.ndarray) -> np.ndarray:
    """Load ground-truth behaviors (16, T) aligned to ts_grid."""
    gt = np.zeros((16, len(ts_grid)), dtype=np.int8)
    for cid in range(1, 17):
        cow = f"C{cid:02d}"
        df = pd.read_csv(raw_root / "behavior_labels" / "individual" / f"{cow}_0725.csv")
        s = df.set_index(df["timestamp"].astype(int))["behavior"].astype(int)
        gt[cid - 1] = s.reindex(ts_grid, fill_value=0).to_numpy(dtype=np.int8)
    return gt


def _load_wearables_aligned(ts_grid: np.ndarray) -> dict[int, pd.DataFrame]:
    """Align UWB (15s) and Ankle lying (1min) onto ts_grid for C01-C10."""
    grid_df = pd.DataFrame({"timestamp": ts_grid.astype(float)})
    out: dict[int, pd.DataFrame] = {}
    for cid in range(1, 11):
        cow = f"C{cid:02d}"
        u = mc.load_uwb(cow)
        u = u[(u["timestamp"] >= ts_grid[0] - 60) & (u["timestamp"] <= ts_grid[-1] + 60)].copy()
        u["uwb_step_m"] = np.hypot(u["x"].diff(), u["y"].diff())
        u_m = pd.merge_asof(
            grid_df,
            u[["timestamp", "x", "y", "uwb_step_m"]].sort_values("timestamp"),
            on="timestamp",
            direction="nearest",
            tolerance=8.0,
        )
        ank = mc.load_lying(cow)
        ank = ank[(ank["timestamp"] >= ts_grid[0] - 90) & (ank["timestamp"] <= ts_grid[-1] + 90)].copy()
        a_m = pd.merge_asof(
            grid_df,
            ank[["timestamp", "lying"]].sort_values("timestamp"),
            on="timestamp",
            direction="nearest",
            tolerance=35.0,
        )
        u_m["lying"] = a_m["lying"].to_numpy()
        out[cid] = u_m
    return out


def _dist_to_troughs(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    dists = []
    for t in mc.TROUGHS:
        dx = np.maximum(0.0, np.maximum(t["x"][0] - x, x - t["x"][1]))
        dy = np.maximum(0.0, np.maximum(t["y"][0] - y, y - t["y"][1]))
        dists.append(np.hypot(dx, dy))
    return np.minimum(dists[0], dists[1])


def _causal_ffill_1d(arr: np.ndarray, limit: int = 4) -> np.ndarray:
    return pd.Series(arr).ffill(limit=limit).to_numpy()


def _build_camera_feature_table(
    ts_grid: np.ndarray,
    vis_locs: dict[int, np.ndarray],
    tensor: dict[str, np.ndarray],
    gt: np.ndarray,
) -> pd.DataFrame:
    """Build strictly camera-only feature dataframe for all 16 cows x 5040 timestamps."""
    votes = tensor["votes"]
    n_cams = tensor["n_cams"]
    max_area = tensor["max_area"]
    n_t = len(ts_grid)

    # Precompute pairwise 3D visual nearest-neighbor distance across all 16 cows per timestamp
    coords = np.stack([vis_locs[cid][:, :2] for cid in range(1, 17)], axis=0)  # (16, T, 2)
    nn_dist = np.full((16, n_t), np.nan, dtype=np.float32)
    for t in range(n_t):
        xy = coords[:, t, :]
        valid = ~np.isnan(xy[:, 0])
        if valid.sum() >= 2:
            sub = xy[valid]
            dmat = np.hypot(sub[:, None, 0] - sub[None, :, 0], sub[:, None, 1] - sub[None, :, 1])
            np.fill_diagonal(dmat, np.inf)
            nn_dist[valid, t] = dmat.min(axis=1)

    frames = []
    times_local = pd.to_datetime(ts_grid, unit="s", utc=True).tz_convert(mc.TZ)
    for cid in range(1, 17):
        ci = cid - 1
        cow = f"C{cid:02d}"
        v = votes[ci]  # (T, 8)
        v_sum = v[:, 1:8].sum(axis=1, keepdims=True)
        raw_pred = np.where(v_sum[:, 0] > 0, np.argmax(v[:, 1:8], axis=1) + 1, 0)
        p_cam = np.divide(v[:, 1:8], np.maximum(v_sum, 1e-9))

        # Causal 4-frame (1 min) trailing mean of p_cam (no future peeking!)
        p_smooth = pd.DataFrame(p_cam).rolling(4, min_periods=1).mean().to_numpy()

        xyz_raw = vis_locs[cid]
        x = _causal_ffill_1d(xyz_raw[:, 0], limit=4)
        y = _causal_ffill_1d(xyz_raw[:, 1], limit=4)
        z = _causal_ffill_1d(xyz_raw[:, 2], limit=4)
        z_med = pd.Series(z).rolling(4, min_periods=1).median().to_numpy()
        raw_dx = pd.Series(xyz_raw[:, 0]).diff().to_numpy()
        raw_dy = pd.Series(xyz_raw[:, 1]).diff().to_numpy()
        step_m = np.hypot(raw_dx, raw_dy)
        step_m = np.where(np.isnan(step_m), 0.0, np.clip(step_m, 0.0, 20.0))
        speed_1m = pd.Series(step_m).rolling(4, min_periods=1).sum().to_numpy()

        # Camera 3D visual_location tracks body center (~0.8m behind collar/head)
        body_zone_rules = {"feed_margin_m": 1.25, "trough_margin_m": 1.20}
        zone = mc.assign_zone(pd.Series(x), pd.Series(y), rules=body_zone_rules)
        in_stalls = ((x >= mc.STALLS["x"][0]) & (x <= mc.STALLS["x"][1])
                     & (y >= mc.STALLS["y"][0]) & (y <= mc.STALLS["y"][1])).astype(float)
        in_feed = (y <= mc.FEED_LOCK_Y + body_zone_rules["feed_margin_m"]).astype(float)
        d_water = _dist_to_troughs(x, y)
        in_water = (d_water <= body_zone_rules["trough_margin_m"]).astype(float)

        df = pd.DataFrame({
            "cow": cow,
            "cow_id": cid,
            "has_wearables": cid <= 10,
            "timestamp": ts_grid,
            "time_local": times_local,
            "hour": times_local.hour,
            "gt_beh": gt[ci],
            "pred_raw": raw_pred,
            "n_cams": n_cams[ci],
            "cam_detected": (n_cams[ci] > 0).astype(float),
            "max_area": max_area[ci],
            "vis_valid": (~np.isnan(xyz_raw[:, 0])).astype(float),
            "vis_x_m": xyz_raw[:, 0],
            "vis_y_m": xyz_raw[:, 1],
            "vis_z_m": xyz_raw[:, 2],
            "x_cf": x,
            "y_cf": y,
            "z_cf": z,
            "z_med_1m": z_med,
            "step_15s_m": step_m,
            "speed_1m_m": speed_1m,
            "dist_feed_m": y - mc.FEED_LOCK_Y,
            "dist_water_m": d_water,
            "in_stalls": np.where(np.isnan(x), np.nan, in_stalls),
            "in_feed": np.where(np.isnan(x), np.nan, in_feed),
            "in_water": np.where(np.isnan(x), np.nan, in_water),
            "vis_zone": np.where(np.isnan(x), "unknown", zone.to_numpy()),
            "nn_dist_m": nn_dist[ci],
        })
        for b in range(1, 8):
            df[f"p_cam_{b}"] = p_cam[:, b - 1]
            df[f"p_cam_sm_{b}"] = p_smooth[:, b - 1]
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


CAM_FEAT_COLS = (
    [f"p_cam_{b}" for b in range(1, 8)]
    + [f"p_cam_sm_{b}" for b in range(1, 8)]
    + [
        "n_cams", "cam_detected", "max_area", "vis_valid",
        "x_cf", "y_cf", "z_cf", "z_med_1m", "step_15s_m", "speed_1m_m",
        "dist_feed_m", "dist_water_m", "in_stalls", "in_feed", "in_water",
    ]
)


def _fit_predict_camera_3d(df: pd.DataFrame, train_cows: list[str], test_cows: list[str]) -> np.ndarray:
    """Fit HistGradientBoostingClassifier strictly on train_cows (gt_beh in 1..7) and predict test_cows."""
    tr = df[df["cow"].isin(train_cows) & (df["gt_beh"] > 0)]
    te = df[df["cow"].isin(test_cows)]
    clf = HistGradientBoostingClassifier(
        max_iter=150,
        max_depth=6,
        learning_rate=0.08,
        min_samples_leaf=40,
        random_state=42,
    )
    clf.fit(tr[CAM_FEAT_COLS], tr["gt_beh"])
    preds = clf.predict(te[CAM_FEAT_COLS])
    return preds.astype(int)


def _eval_wearable_fold(
    df: pd.DataFrame,
    wear_map: dict[int, pd.DataFrame],
    train_cows: list[str],
    test_cows: list[str],
) -> tuple[pd.Series, dict[str, float]]:
    """Tune UWB zone margins and walking threshold strictly on train_cows; predict test_cows."""
    def get_wear_sub(cows: list[str]) -> pd.DataFrame:
        parts = []
        for c in cows:
            cid = int(c[1:])
            sub = df[df["cow"] == c][["cow", "timestamp", "gt_beh"]].reset_index(drop=True)
            w = wear_map[cid].reset_index(drop=True)
            sub["uwb_x"] = w["x"]
            sub["uwb_y"] = w["y"]
            sub["uwb_step"] = w["uwb_step_m"]
            sub["ank_lying"] = w["lying"]
            parts.append(sub)
        return pd.concat(parts, ignore_index=True)

    tr = get_wear_sub(train_cows)
    tr_vis = tr[tr["gt_beh"] > 0].copy()

    def f1_bin(pred: np.ndarray, truth: np.ndarray) -> float:
        tp = int((pred & truth).sum())
        pr = tp / max(int(pred.sum()), 1)
        rc = tp / max(int(truth.sum()), 1)
        return 2 * pr * rc / max(pr + rc, 1e-9)

    # Tune feed_margin_m
    best_feed_m, best_feed_f1 = 0.3, -1.0
    truth_feed = tr_vis["gt_beh"].isin([3, 4]).to_numpy()
    not_lying = (tr_vis["ank_lying"] == 0).to_numpy()
    for fm in [0.2, 0.3, 0.5, 0.7, 1.0, 1.2]:
        pred_f = not_lying & (tr_vis["uwb_y"].to_numpy() <= mc.FEED_LOCK_Y + fm)
        score = f1_bin(pred_f, truth_feed)
        if score > best_feed_f1:
            best_feed_f1, best_feed_m = score, fm

    # Tune trough_margin_m
    best_water_m, best_water_f1 = 0.5, -1.0
    truth_water = (tr_vis["gt_beh"] == 6).to_numpy()
    d_w_tr = _dist_to_troughs(tr_vis["uwb_x"].to_numpy(), tr_vis["uwb_y"].to_numpy())
    for wm in [0.25, 0.5, 0.75, 1.0, 1.5]:
        pred_w = not_lying & (d_w_tr <= wm)
        score = f1_bin(pred_w, truth_water)
        if score > best_water_f1:
            best_water_f1, best_water_m = score, wm

    # Tune walking 15s step threshold
    best_walk_thr, best_walk_f1 = 0.75, -1.0
    truth_walk = (tr_vis["gt_beh"] == 1).to_numpy()
    in_feed_tr = tr_vis["uwb_y"].to_numpy() <= mc.FEED_LOCK_Y + best_feed_m
    in_water_tr = d_w_tr <= best_water_m
    for wt in [0.4, 0.6, 0.8, 1.0, 1.2, 1.5]:
        pred_wk = not_lying & (~in_feed_tr) & (~in_water_tr) & (tr_vis["uwb_step"].to_numpy() >= wt)
        score = f1_bin(pred_wk, truth_walk)
        if score > best_walk_f1:
            best_walk_f1, best_walk_thr = score, wt

    # Predict on test_cows
    te = get_wear_sub(test_cows)
    x = te["uwb_x"].to_numpy()
    y = te["uwb_y"].to_numpy()
    ly = te["ank_lying"].to_numpy()
    stp = te["uwb_step"].to_numpy()
    d_w = _dist_to_troughs(x, y)

    pred = np.zeros(len(te), dtype=int)
    valid_ank = ~np.isnan(ly)
    valid_uwb = ~np.isnan(x)

    is_lying = valid_ank & (ly == 1)
    is_not_lying = valid_ank & (ly == 0)
    in_feed = valid_uwb & (y <= mc.FEED_LOCK_Y + best_feed_m)
    in_water = valid_uwb & (d_w <= best_water_m)
    is_walk = valid_uwb & (stp >= best_walk_thr)

    pred[is_lying] = 7
    pred[is_not_lying & in_feed] = 4  # wearable collapses 3 & 4 into feeding
    pred[is_not_lying & (~in_feed) & in_water] = 6
    pred[is_not_lying & (~in_feed) & (~in_water) & is_walk] = 1
    pred[is_not_lying & (~in_feed) & (~in_water) & (~is_walk)] = 2

    uwb_stalls = valid_uwb & (x >= mc.STALLS["x"][0]) & (x <= mc.STALLS["x"][1]) & (y >= mc.STALLS["y"][0]) & (y <= mc.STALLS["y"][1])
    te["pred_wear"] = pred
    te["uwb_in_stalls"] = uwb_stalls
    return te, {
        "feed_margin_m": best_feed_m,
        "trough_margin_m": best_water_m,
        "walk_step_thr_m": best_walk_thr,
    }


def _compute_fold_metrics(
    sub: pd.DataFrame,
    fold_name: str,
    modality: str,
    pred_col: str,
    stall_col: str,
    gt_stall_col: str,
    can_split_feed_head: bool,
    notes: str,
) -> list[dict[str, Any]]:
    """Compute Precision, Recall, F1 (frame-level on gt_beh > 0) and daily duration MAE (min)."""
    vis = sub[sub["gt_beh"] > 0].copy()
    n_tot = len(vis)
    cov = float((vis[pred_col] > 0).mean() * 100.0) if n_tot else 0.0
    rows: list[dict[str, Any]] = []

    macro_f1s = []
    macro_maes = []
    for beh_label, codes in BEH_NAME.items():
        if not can_split_feed_head and beh_label in ("feeding_head_up", "feeding_head_down"):
            rows.append({
                "fold": fold_name, "modality": modality, "behavior": beh_label,
                "n_gt_samples": int(vis["gt_beh"].isin(codes).sum()),
                "n_pred_samples": 0,
                "precision": np.nan, "recall": np.nan, "f1": np.nan,
                "daily_mae_min": np.nan, "daily_bias_min": np.nan,
                "coverage_pct": round(cov, 2),
                "notes": "Wearable UWB+Ankle cannot separate head-up vs head-down without pressure/cam",
            })
            continue
        truth = vis["gt_beh"].isin(codes).to_numpy()
        pred = vis[pred_col].isin(codes).to_numpy()
        tp = int((truth & pred).sum())
        n_gt = int(truth.sum())
        n_pr = int(pred.sum())
        prec = tp / max(n_pr, 1)
        rec = tp / max(n_gt, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)

        # Daily duration MAE across cows in fold (minutes)
        cow_df = vis.assign(_t=truth.astype(float), _p=pred.astype(float)).groupby("cow")[["_t", "_p"]].sum() * (15.0 / 60.0)
        diff = cow_df["_p"] - cow_df["_t"]
        mae = float(diff.abs().mean())
        bias = float(diff.mean())
        if beh_label in ("lying", "standing", "feeding", "drinking", "walking"):
            macro_f1s.append(f1)
            macro_maes.append(mae)

        rows.append({
            "fold": fold_name, "modality": modality, "behavior": beh_label,
            "n_gt_samples": n_gt, "n_pred_samples": n_pr,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "daily_mae_min": round(mae, 2), "daily_bias_min": round(bias, 2),
            "coverage_pct": round(cov, 2), "notes": notes,
        })

    # Stall standing (standing while inside STALLS)
    truth_ss = ((vis["gt_beh"] == 2) & vis[gt_stall_col].fillna(False)).to_numpy()
    pred_ss = ((vis[pred_col] == 2) & vis[stall_col].fillna(False)).to_numpy()
    tp_ss = int((truth_ss & pred_ss).sum())
    pr_ss = tp_ss / max(int(pred_ss.sum()), 1)
    rc_ss = tp_ss / max(int(truth_ss.sum()), 1)
    f1_ss = 2 * pr_ss * rc_ss / max(pr_ss + rc_ss, 1e-9)
    cow_ss = vis.assign(_t=truth_ss.astype(float), _p=pred_ss.astype(float)).groupby("cow")[["_t", "_p"]].sum() * (15.0 / 60.0)
    rows.append({
        "fold": fold_name, "modality": modality, "behavior": "stall_standing",
        "n_gt_samples": int(truth_ss.sum()), "n_pred_samples": int(pred_ss.sum()),
        "precision": round(pr_ss, 4), "recall": round(rc_ss, 4), "f1": round(f1_ss, 4),
        "daily_mae_min": round(float((cow_ss["_p"] - cow_ss["_t"]).abs().mean()), 2),
        "daily_bias_min": round(float((cow_ss["_p"] - cow_ss["_t"]).mean()), 2),
        "coverage_pct": round(cov, 2), "notes": notes,
    })

    rows.append({
        "fold": fold_name, "modality": modality, "behavior": "macro_avg_5class",
        "n_gt_samples": int(n_tot), "n_pred_samples": int((vis[pred_col] > 0).sum()),
        "precision": np.nan, "recall": np.nan,
        "f1": round(float(np.mean(macro_f1s)), 4),
        "daily_mae_min": round(float(np.mean(macro_maes)), 2),
        "daily_bias_min": np.nan,
        "coverage_pct": round(cov, 2), "notes": notes,
    })
    return rows


def run_vision_benchmark(raw_root: Path, out_proc_dir: Path, out_app_dir: Path) -> dict[str, Any]:
    """Run full Jul 25 16-cow vision benchmark, export CSVs, and return summary."""
    out_proc_dir.mkdir(parents=True, exist_ok=True)
    out_app_dir.mkdir(parents=True, exist_ok=True)

    ts_grid, fnames, vis_locs = _load_jul25_grid(raw_root)
    tensor = _load_pred_labels_tensor(raw_root, ts_grid, fnames)
    gt = _load_gt_behaviors(raw_root, ts_grid)
    df = _build_camera_feature_table(ts_grid, vis_locs, tensor, gt)

    # Strictly held-out cow-fold CV for camera_3d_fusion
    c1_5 = [f"C{i:02d}" for i in range(1, 6)]
    c6_10 = [f"C{i:02d}" for i in range(6, 11)]
    c1_10 = c1_5 + c6_10
    c11_16 = [f"C{i:02d}" for i in range(11, 17)]

    df["pred_cam_3d"] = 0
    for tr_cows, te_cows in [(c6_10, c1_5), (c1_5, c6_10), (c1_10, c11_16)]:
        mask = df["cow"].isin(te_cows)
        preds = _fit_predict_camera_3d(df, tr_cows, te_cows)
        # If neither camera detects the cow nor recent 1-min 3D localization exists, mark 0 (not in barn view / parlor)
        out_of_view = (df.loc[mask, "cam_detected"].to_numpy() == 0) & np.isnan(df.loc[mask, "x_cf"].to_numpy())
        preds = np.where(out_of_view, 0, preds)
        df.loc[mask, "pred_cam_3d"] = preds

    # Calibrated proj_mat_cam1..4 DLT + ray-cast 3D + pred_labels (zero manual 3D!)
    proj3d_cache = out_proc_dir.parent / "camera_proj3d_frames_0725.csv.gz"
    if proj3d_cache.exists():
        df_p3d = pd.read_csv(proj3d_cache)
    else:
        df_p3d = clr.compute_calibrated_proj3d(raw_root)["df_all"]
        proj3d_cache.parent.mkdir(parents=True, exist_ok=True)
        df_p3d[
            ["cow", "timestamp", "pred_proj3d", "in_stalls_cam", "n_cams", "cam_x", "cam_y", "cam_zone"]
        ].to_csv(proj3d_cache, index=False, compression="gzip")

    df = df.merge(
        df_p3d[["cow", "timestamp", "pred_proj3d", "in_stalls_cam"]],
        on=["cow", "timestamp"],
        how="left",
        validate="one_to_one",
    )
    assert df["pred_proj3d"].notna().all(), "Unaligned pred_proj3d rows after merge"
    df["pred_proj3d"] = df["pred_proj3d"].astype(int)

    # Post-zone helper for gt_in_stalls, cam_in_stalls (manual 3D upper bound), and cam_proj3d_in_stalls (pure calibrated proj_mat)
    df["gt_in_stalls"] = df["in_stalls"].fillna(0.0) >= 0.5
    df["cam_in_stalls"] = df["in_stalls"].fillna(0.0) >= 0.5
    df["cam_proj3d_in_stalls"] = df["in_stalls_cam"].fillna(0.0) >= 0.5

    # Strictly held-out cow-fold CV for Wearable (UWB + Ankle) on C01-C10
    wear_map = _load_wearables_aligned(ts_grid)
    w_te_1, w_params_1 = _eval_wearable_fold(df, wear_map, c6_10, c1_5)
    w_te_2, w_params_2 = _eval_wearable_fold(df, wear_map, c1_5, c6_10)
    w_pooled = pd.concat([w_te_1, w_te_2], ignore_index=True)
    # Attach gt_in_stalls from df
    w_pooled = w_pooled.merge(
        df[["cow", "timestamp", "gt_in_stalls"]], on=["cow", "timestamp"], how="left"
    )

    # Build vision_vs_wearable_benchmark.csv (3-tier camera progression vs wearable)
    bench_rows: list[dict[str, Any]] = []
    for fold_name, cow_list in [
        ("C01-C05", c1_5),
        ("C06-C10", c6_10),
        ("C01-C10_pooled", c1_10),
        ("C11-C16_uncollared", c11_16),
        ("all_16_cows", mc.ALL_COWS),
    ]:
        sub_cam = df[df["cow"].isin(cow_list)]
        bench_rows.extend(_compute_fold_metrics(
            sub_cam, fold_name, "camera_raw_pred", "pred_raw",
            "cam_in_stalls", "gt_in_stalls", True,
            "Zero-shot 4-cam area-weighted vote from neis-lab/mmcows pred_labels",
        ))
        bench_rows.extend(_compute_fold_metrics(
            sub_cam, fold_name, "camera_proj3d_calibrated", "pred_proj3d",
            "cam_proj3d_in_stalls", "gt_in_stalls", True,
            "True end-to-end camera-only: proj_mat_cam1..4 DLT/ray-cast 3D + pred_labels (zero manual 3D)",
        ))
        bench_rows.extend(_compute_fold_metrics(
            sub_cam, fold_name, "camera_3d_fusion", "pred_cam_3d",
            "cam_in_stalls", "gt_in_stalls", True,
            "Out-of-fold camera pred_labels + manual 3D visual_location upper bound",
        ))
        if fold_name in ("C01-C05", "C06-C10", "C01-C10_pooled"):
            sub_w = w_pooled[w_pooled["cow"].isin(cow_list)]
            bench_rows.extend(_compute_fold_metrics(
                sub_w, fold_name, "wearable_uwb_ankle", "pred_wear",
                "uwb_in_stalls", "gt_in_stalls", False,
                f"Out-of-fold UWB+Ankle (params: {w_params_1 if fold_name=='C01-C05' else w_params_2})",
            ))
        else:
            bench_rows.append({
                "fold": fold_name, "modality": "wearable_uwb_ankle", "behavior": "macro_avg_5class",
                "n_gt_samples": int((sub_cam["gt_beh"] > 0).sum()), "n_pred_samples": 0,
                "precision": np.nan, "recall": np.nan, "f1": np.nan,
                "daily_mae_min": np.nan, "daily_bias_min": np.nan,
                "coverage_pct": 0.0,
                "notes": "Un-collared cows C11-C16 have 0% wearable coverage",
            })

    bench_df = pd.DataFrame(bench_rows)
    bench_path = out_proc_dir / "vision_vs_wearable_benchmark.csv"
    bench_df.to_csv(bench_path, index=False)
    bench_df.to_csv(out_app_dir / "vision_vs_wearable_benchmark.csv", index=False)

    # Build vision_16cows_0725.csv (hourly + daily for all 16 cows)
    df["date"] = "2023-07-25"
    df["is_uncollared_highlight"] = df["cow"].isin(["C12", "C16"])

    def _agg_budget(grp_cols: list[str], row_type: str) -> pd.DataFrame:
        step_min = 15.0 / 60.0
        tmp = df.copy()
        tmp["obs"] = (tmp["cam_detected"] > 0) | (tmp["vis_valid"] > 0)
        tmp["gt_obs"] = tmp["gt_beh"] > 0
        tmp["lie"] = (tmp["pred_cam_3d"] == 7).astype(float) * step_min
        tmp["stand"] = (tmp["pred_cam_3d"] == 2).astype(float) * step_min
        tmp["stall_stand"] = ((tmp["pred_cam_3d"] == 2) & tmp["cam_in_stalls"]).astype(float) * step_min
        tmp["feed_up"] = (tmp["pred_cam_3d"] == 3).astype(float) * step_min
        tmp["feed_dn"] = (tmp["pred_cam_3d"] == 4).astype(float) * step_min
        tmp["feed"] = tmp["pred_cam_3d"].isin([3, 4]).astype(float) * step_min
        tmp["drink"] = (tmp["pred_cam_3d"] == 6).astype(float) * step_min
        tmp["walk"] = (tmp["pred_cam_3d"] == 1).astype(float) * step_min
        tmp["lick"] = (tmp["pred_cam_3d"] == 5).astype(float) * step_min
        for z in ["feed", "water", "stalls", "alley", "outside"]:
            tmp[f"z_{z}"] = (tmp["vis_zone"] == z).astype(float) * step_min
        tmp["gt_lie"] = (tmp["gt_beh"] == 7).astype(float) * step_min
        tmp["gt_stand"] = (tmp["gt_beh"] == 2).astype(float) * step_min
        tmp["gt_stall_stand"] = ((tmp["gt_beh"] == 2) & tmp["gt_in_stalls"]).astype(float) * step_min
        tmp["gt_feed"] = tmp["gt_beh"].isin([3, 4]).astype(float) * step_min
        tmp["gt_drink"] = (tmp["gt_beh"] == 6).astype(float) * step_min
        tmp["gt_walk"] = (tmp["gt_beh"] == 1).astype(float) * step_min
        tmp["obs_m"] = tmp["obs"].astype(float) * step_min
        tmp["gt_obs_m"] = tmp["gt_obs"].astype(float) * step_min
        tmp["move_vis_m"] = np.where(tmp["vis_valid"] > 0, tmp["step_15s_m"], 0.0)

        g = tmp.groupby(grp_cols, as_index=False).agg(
            has_wearables=("has_wearables", "first"),
            is_uncollared_highlight=("is_uncollared_highlight", "first"),
            observed_min=("obs_m", "sum"),
            gt_observed_min=("gt_obs_m", "sum"),
            lying_min=("lie", "sum"),
            standing_min=("stand", "sum"),
            stall_standing_min=("stall_stand", "sum"),
            feed_headup_min=("feed_up", "sum"),
            feed_headdown_min=("feed_dn", "sum"),
            feeding_min=("feed", "sum"),
            drinking_min=("drink", "sum"),
            walking_min=("walk", "sum"),
            licking_min=("lick", "sum"),
            zone_feed_min=("z_feed", "sum"),
            zone_water_min=("z_water", "sum"),
            zone_stalls_min=("z_stalls", "sum"),
            zone_alley_min=("z_alley", "sum"),
            zone_outside_min=("z_outside", "sum"),
            gt_lying_min=("gt_lie", "sum"),
            gt_standing_min=("gt_stand", "sum"),
            gt_stall_standing_min=("gt_stall_stand", "sum"),
            gt_feeding_min=("gt_feed", "sum"),
            gt_drinking_min=("gt_drink", "sum"),
            gt_walking_min=("gt_walk", "sum"),
            move_vis_m=("move_vis_m", "sum"),
            nearest_neighbor_vis_m=("nn_dist_m", "median"),
        )
        g.insert(1, "row_type", row_type)
        if "hour" not in g.columns:
            g.insert(3, "hour", -1)
        return g

    daily_v = _agg_budget(["cow", "date"], "daily")
    hourly_v = _agg_budget(["cow", "date", "hour"], "hourly")
    vision_16 = pd.concat([daily_v, hourly_v], ignore_index=True)
    num_cols = vision_16.select_dtypes(include=[np.number]).columns
    vision_16[num_cols] = vision_16[num_cols].round(2)
    v16_path = out_proc_dir / "vision_16cows_0725.csv"
    vision_16.to_csv(v16_path, index=False)
    vision_16.to_csv(out_app_dir / "vision_16cows_0725.csv", index=False)

    # Build vision_positions_0725.csv (1m x 1m grid for ALL 16 cows)
    pos_src = df.dropna(subset=["vis_x_m", "vis_y_m"]).copy()
    pos_src["xb"] = np.floor(pos_src["vis_x_m"]).astype(int)
    pos_src["yb"] = np.floor(pos_src["vis_y_m"]).astype(int)
    step_min = 15.0 / 60.0
    pos_src["lying_flag"] = (pos_src["pred_cam_3d"] == 7).astype(float) * step_min
    pos_src["stall_stand_flag"] = ((pos_src["pred_cam_3d"] == 2) & pos_src["cam_in_stalls"]).astype(float) * step_min
    pos_src["feed_flag"] = pos_src["pred_cam_3d"].isin([3, 4]).astype(float) * step_min
    pos_src["drink_flag"] = (pos_src["pred_cam_3d"] == 6).astype(float) * step_min
    pos_df = (
        pos_src.groupby(["cow", "has_wearables", "date", "xb", "yb"], as_index=False)
        .agg(
            samples=("timestamp", "size"),
            lying_minutes=("lying_flag", "sum"),
            stall_standing_minutes=("stall_stand_flag", "sum"),
            feeding_minutes=("feed_flag", "sum"),
            drinking_minutes=("drink_flag", "sum"),
        )
    )
    pos_df["minutes"] = (pos_df["samples"] * step_min).round(2)
    for c in ["lying_minutes", "stall_standing_minutes", "feeding_minutes", "drinking_minutes"]:
        pos_df[c] = pos_df[c].round(2)
    pos_df = pos_df[
        ["cow", "has_wearables", "date", "xb", "yb", "minutes",
         "lying_minutes", "stall_standing_minutes", "feeding_minutes", "drinking_minutes"]
    ]
    vpos_path = out_proc_dir / "vision_positions_0725.csv"
    pos_df.to_csv(vpos_path, index=False)
    pos_df.to_csv(out_app_dir / "vision_positions_0725.csv", index=False)

    return {
        "df_frames": df,
        "bench_df": bench_df,
        "vision_16": vision_16,
        "pos_df": pos_df,
        "paths": {
            "vision_16cows_0725": str(v16_path),
            "vision_positions_0725": str(vpos_path),
            "vision_vs_wearable_benchmark": str(bench_path),
        },
    }


def _find_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    mpl_ttf = Path(matplotlib.__file__).resolve().parent / "mpl-data" / "fonts" / "ttf"
    fname = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    p = mpl_ttf / fname
    if p.exists():
        return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()


def _save_under_kb(img: Image.Image, out_path: Path, max_bytes: int = 115_000) -> int:
    for scale in (1.0, 0.9, 0.8):
        im = img if scale == 1.0 else img.resize(
            (int(img.width * scale), int(img.height * scale)), Image.Resampling.LANCZOS
        )
        for q in (82, 75, 68, 60, 52):
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=q, optimize=True)
            data = buf.getvalue()
            if len(data) <= max_bytes:
                out_path.write_bytes(data)
                return len(data)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=45, optimize=True)
    data = buf.getvalue()
    out_path.write_bytes(data)
    return len(data)


PROOF_CARD_SPECS = [
    {
        "card_id": "card_01_overnight_hydration_0349",
        "fname_stem": "1690274996_03-49-56",
        "focus": "drinking",
        "highlight_cows": [16, 8, 12, 5, 10],
        "title_en": "03:50 CDT · Pre-Dawn Trough Visit (Un-collared C16) & Walking (C08)",
        "title_es": "03:50 CDT · Bebedero de Madrugada (C16 sin collar) y Caminata (C08)",
        "caption_en": "Camera tracking catches un-collared C16 drinking at the trough and C08 walking in the alley while C05/C10/C12 feed head-up.",
        "caption_es": "Las cámaras detectan a C16 (sin collar) bebiendo y a C08 caminando mientras C05/C10/C12 comen en el comedero.",
    },
    {
        "card_id": "card_02_morning_rest_0635",
        "fname_stem": "1690284926_06-35-26",
        "focus": "lying",
        "highlight_cows": [5, 8, 9, 10, 12, 16],
        "title_en": "06:35 CDT · Cool-Hour Stall Rest Across Collared & Un-collared Cows",
        "title_es": "06:35 CDT · Descanso en Cubículos (Vacas con y sin Collar)",
        "caption_en": "Early-morning thermoneutral rest (THI 68.6): C05, C08, C09, C10, C12, and C16 resting calmly inside free stalls.",
        "caption_es": "Descanso matutino (THI 68.6): C05, C08, C09, C10, C12 y C16 echadas en los cubículos.",
    },
    {
        "card_id": "card_03_all16_morning_stall_stand_0720",
        "fname_stem": "1690287656_07-20-56",
        "focus": "stall_standing",
        "highlight_cows": [12, 9, 5, 8, 10, 16],
        "title_en": "07:21 CDT · All 16 Cows Visible: Un-collared C12 Standing vs C09 Feeding",
        "title_es": "07:21 CDT · 16 Vacas Visibles: C12 (sin collar) de Pie vs C09 Comiendo",
        "caption_en": "All 16 cows localized simultaneously; un-collared C12 stands while collared C09 feeds head-down at the bunk.",
        "caption_es": "Las 16 vacas localizadas a la vez; C12 (sin collar) permanece de pie mientras C09 come con cabeza abajo.",
    },
    {
        "card_id": "card_04_all16_morning_feeding_0802",
        "fname_stem": "1690290146_08-02-26",
        "focus": "feeding",
        "highlight_cows": [5, 8, 9, 10, 12, 16],
        "title_en": "08:02 CDT · Morning Feed-Bunk Wave (Head-Down vs Head-Up Separation)",
        "title_es": "08:02 CDT · Comedero Matutino (Cabeza Abajo vs Cabeza Arriba)",
        "caption_en": "All 16 cows active: cameras separate head-down eating (C05, C09, C16) from head-up bunk idling (C08) and standing (C10, C12).",
        "caption_es": "Las 16 vacas activas: las cámaras distinguen comer cabeza abajo (C05, C09, C16) de cabeza arriba (C08) y de pie (C10, C12).",
    },
    {
        "card_id": "card_05_midmorning_all16_1058",
        "fname_stem": "1690300721_10-58-41",
        "focus": "stall_standing",
        "highlight_cows": [16, 12, 10, 8, 9, 5],
        "title_en": "10:59 CDT · Rising Heat Load (THI 77.3): C16 Standing While Herd Rests",
        "title_es": "10:59 CDT · Subida de Calor (THI 77.3): C16 de Pie Mientras el Hato Descansa",
        "caption_en": "As barn THI reaches 77.3, all 16 cows are tracked: C08, C09, C12 lie down while un-collared C16 and C05 stand.",
        "caption_es": "Con THI 77.3, se rastrean las 16 vacas: C08, C09 y C12 echadas mientras C16 (sin collar) y C05 siguen de pie.",
    },
    {
        "card_id": "card_06_afternoon_trough_c08_1316",
        "fname_stem": "1690308986_13-16-26",
        "focus": "drinking",
        "highlight_cows": [8, 9, 12, 16, 5, 10],
        "title_en": "13:16 CDT · Severe Heat (THI 79.4): C08 Drinking at Water Trough",
        "title_es": "13:16 CDT · Calor Severo (THI 79.4): C08 Bebiendo en el Bebedero",
        "caption_en": "Under afternoon heat load (THI 79.4), C08 visits the water trough while C09 and un-collared C12 stand in the pen.",
        "caption_es": "Bajo carga térmica (THI 79.4), C08 acude al bebedero mientras C09 y C12 (sin collar) permanecen de pie.",
    },
    {
        "card_id": "card_07_peak_heat_c12_drink_1416",
        "fname_stem": "1690312571_14-16-11",
        "focus": "drinking",
        "highlight_cows": [12, 16, 5, 8, 9, 10],
        "title_en": "14:16 CDT · Peak Heat (THI 79.8): Un-collared C12 at Water Trough",
        "title_es": "14:16 CDT · Pico de Calor (THI 79.8): C12 (sin collar) en el Bebedero",
        "caption_en": "Peak afternoon THI 79.8: cameras capture un-collared C12 drinking while C05, C08, C10, and C16 stand off-bedding.",
        "caption_es": "Pico de THI 79.8: las cámaras captan a C12 (sin collar) bebiendo mientras C05, C08, C10 y C16 siguen de pie.",
    },
    {
        "card_id": "card_08_peak_heat_all16_1614",
        "fname_stem": "1690319651_16-14-11",
        "focus": "feeding",
        "highlight_cows": [12, 9, 5, 8, 10, 16],
        "title_en": "16:14 CDT · Peak Heat All-16 Snapshot: C12 Drinking & C09 Feeding",
        "title_es": "16:14 CDT · Pico Térmico (16 Vacas): C12 Bebiendo y C09 Comiendo",
        "caption_en": "All 16 cows detected at THI 79.7: C12 drinks, C09 feeds head-down, C05/C08 stand in stalls/alley, C10/C16 lie down.",
        "caption_es": "Las 16 vacas detectadas a THI 79.7: C12 bebe, C09 come, C05/C08 están de pie y C10/C16 echadas.",
    },
    {
        "card_id": "card_09_stall_standing_c08_1759",
        "fname_stem": "1690325996_17-59-56",
        "focus": "stall_standing",
        "highlight_cows": [8, 9, 5, 10, 12, 16],
        "title_en": "18:00 CDT · Stall-Standing Contrast: C09 Standing vs Herd Lying",
        "title_es": "18:00 CDT · Contraste en Cubículos: C09 de Pie vs Hato Echado",
        "caption_en": "All 16 cows localized: C09 stands inside the free stalls while C08, C05, C10, C12, and C16 rest lying down.",
        "caption_es": "Las 16 vacas localizadas: C09 permanece de pie en los cubículos mientras C08, C05, C10, C12 y C16 descansan echadas.",
    },
    {
        "card_id": "card_10_evening_c16_drink_1900",
        "fname_stem": "1690329611_19-00-11",
        "focus": "drinking",
        "highlight_cows": [16, 12, 5, 8, 9, 10],
        "title_en": "19:00 CDT · Evening Heat (THI 77.8): C16 Drinking & C12 Bunk Feeding",
        "title_es": "19:00 CDT · Calor Vespertino (THI 77.8): C16 Bebiendo y C12 Comiendo",
        "caption_en": "Un-collared C16 (highest Jul 25 water-trough time in herd) drinks while C12, C05, C08 feed head-down and C10 feeds head-up.",
        "caption_es": "C16 (sin collar, mayor tiempo en bebedero el 25 jul) bebe mientras C12, C05 y C08 comen cabeza abajo y C10 cabeza arriba.",
    },
]


def render_visual_proof_strip(
    raw_root: Path,
    app_data_dir: Path,
    df_frames: pd.DataFrame,
    thi_csv_path: Path,
) -> list[dict[str, Any]]:
    """Render 10 lightweight (<120 KB) 4-camera annotated proof cards + manifest JSON."""
    proof_dir = app_data_dir / "visual_proof"
    proof_dir.mkdir(parents=True, exist_ok=True)

    # Load hourly indoor THI on Jul 25 for accurate card metadata
    thi = pd.read_csv(thi_csv_path)
    thi["time"] = pd.to_datetime(thi["timestamp"], unit="s", utc=True).dt.tz_convert(mc.TZ).dt.floor("h")
    thi_by_hr = thi.groupby("time")["THI"].mean().to_dict()

    font_hdr = _find_font(17, bold=True)
    font_sub = _find_font(12, bold=False)
    font_cam = _find_font(14, bold=True)
    font_box = _find_font(11, bold=True)

    tile_w, tile_h = 720, 450
    hdr_h = 60
    canvas_w, canvas_h = tile_w * 2, tile_h * 2 + hdr_h

    manifest: list[dict[str, Any]] = []
    df_idx = df_frames.set_index(["timestamp", "cow_id"])

    for spec in PROOF_CARD_SPECS:
        stem = spec["fname_stem"]
        ts = int(stem.split("_")[0])
        ts_hr = pd.to_datetime(ts, unit="s", utc=True).tz_convert(mc.TZ).floor("h")
        thi_val = round(float(thi_by_hr.get(ts_hr, 75.0)), 1)

        canvas = Image.new("RGB", (canvas_w, canvas_h), (20, 27, 34))
        draw_top = ImageDraw.Draw(canvas)
        draw_top.rectangle([0, 0, canvas_w, hdr_h], fill=(22, 32, 42))
        draw_top.text((16, 8), spec["title_en"], fill=(248, 250, 252), font=font_hdr)
        draw_top.text(
            (16, 34),
            f"Indoor THI {thi_val:.1f}  |  Cyan = Collared (C01-C10)  |  Amber = Un-collared (C11-C16)  |  Thick Box = Featured Cows",
            fill=(148, 163, 184),
            font=font_sub,
        )

        cams_seen_by_cow: dict[int, list[str]] = {}
        detected_cows: set[int] = set()
        cam_positions = [(0, hdr_h), (tile_w, hdr_h), (0, hdr_h + tile_h), (tile_w, hdr_h + tile_h)]

        for cam_num, (ox, oy) in zip(range(1, 5), cam_positions):
            cam_name = f"cam_{cam_num}"
            img_path = raw_root / "visual_data" / "images" / "0725" / cam_name / f"{stem}.jpg"
            lbl_path = raw_root / "pred_labels" / "0725" / cam_name / f"{stem}.txt"
            if not img_path.exists():
                continue
            tile = Image.open(img_path).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            tdraw = ImageDraw.Draw(tile)

            if lbl_path.exists():
                for line in lbl_path.read_text().splitlines():
                    parts = line.strip().split()
                    if len(parts) < 6:
                        continue
                    cid = int(float(parts[0]))
                    cx, cy, bw, bh = map(float, parts[1:5])
                    beh = int(float(parts[5]))
                    if not (1 <= cid <= 16):
                        continue
                    detected_cows.add(cid)
                    cams_seen_by_cow.setdefault(cid, []).append(cam_name)

                    x0 = max(0, int((cx - bw / 2.0) * tile_w))
                    y0 = max(0, int((cy - bh / 2.0) * tile_h))
                    x1 = min(tile_w - 1, int((cx + bw / 2.0) * tile_w))
                    y1 = min(tile_h - 1, int((cy + bh / 2.0) * tile_h))

                    is_uncollared = cid >= 11
                    is_hl = cid in spec["highlight_cows"]
                    color = (245, 158, 11) if is_uncollared else (34, 211, 238)
                    width = 3 if is_hl else 1
                    tdraw.rectangle([x0, y0, x1, y1], outline=color, width=width)

                    if is_hl or (bw * bh > 0.012):
                        tag = f"C{cid:02d} {BEH_SHORT.get(beh, '')}"
                        tb = tdraw.textbbox((0, 0), tag, font=font_box)
                        tw, th = tb[2] - tb[0] + 6, tb[3] - tb[1] + 4
                        ly0 = max(0, y0 - th)
                        tdraw.rectangle([x0, ly0, min(tile_w - 1, x0 + tw), ly0 + th], fill=color)
                        tdraw.text((x0 + 3, ly0 + 1), tag, fill=(15, 23, 42), font=font_box)

            # Camera badge
            tdraw.rectangle([8, 8, 76, 30], fill=(15, 23, 42))
            tdraw.text((14, 11), f"CAM {cam_num}", fill=(241, 245, 249), font=font_cam)
            canvas.paste(tile, (ox, oy))

        # Divider lines between 4 panels
        draw_top.line([(tile_w, hdr_h), (tile_w, canvas_h)], fill=(30, 41, 59), width=3)
        draw_top.line([(0, hdr_h + tile_h), (canvas_w, hdr_h + tile_h)], fill=(30, 41, 59), width=3)

        out_fname = f"{spec['card_id']}.jpg"
        out_path = proof_dir / out_fname
        nbytes = _save_under_kb(canvas, out_path, max_bytes=115_000)

        featured_meta = []
        for cid in spec["highlight_cows"]:
            if (ts, cid) in df_idx.index:
                r = df_idx.loc[(ts, cid)]
                featured_meta.append({
                    "cow": f"C{cid:02d}",
                    "wearable": bool(cid <= 10),
                    "pred_behavior": BEH_SHORT.get(int(r["pred_cam_3d"]), "Unk"),
                    "gt_behavior": BEH_SHORT.get(int(r["gt_beh"]), "Unk"),
                    "zone": str(r["vis_zone"]),
                    "cams_visible": cams_seen_by_cow.get(cid, []),
                })

        manifest.append({
            "card_id": spec["card_id"],
            "filename": out_fname,
            "rel_path": f"visual_proof/{out_fname}",
            "size_kb": round(nbytes / 1024.0, 1),
            "timestamp": ts,
            "local_time_str": pd.to_datetime(ts, unit="s", utc=True).tz_convert(mc.TZ).strftime("%Y-%m-%d %H:%M:%S %Z"),
            "hour": int(ts_hr.hour),
            "indoor_thi": thi_val,
            "primary_behavior_focus": spec["focus"],
            "title_en": spec["title_en"],
            "title_es": spec["title_es"],
            "caption_en": spec["caption_en"],
            "caption_es": spec["caption_es"],
            "cows_detected_count": len(detected_cows),
            "uncollared_detected": [f"C{c:02d}" for c in sorted(detected_cows) if c >= 11],
            "featured_cows": featured_meta,
        })

    # Merge biomechanics / rumination or custom cards without overwriting each other
    snapshot_ids = {c["card_id"] for c in manifest}
    extra_by_id: dict[str, dict[str, Any]] = {}
    candidate_sources: list[dict[str, Any]] = []
    manifest_path = app_data_dir / "visual_proof_manifest.json"
    if manifest_path.exists():
        candidate_sources.extend(json.loads(manifest_path.read_text()).get("cards", []))
    for sum_path in (
        app_data_dir.parent / "processed" / "camera_lameness_rumination_summary.json",
        app_data_dir / "camera_lameness_rumination_summary.json",
    ):
        if sum_path.exists():
            candidate_sources.extend(json.loads(sum_path.read_text()).get("new_visual_proof_cards", []))
    for c in candidate_sources:
        cid = c.get("card_id", "")
        fname = c.get("filename", "")
        if cid and cid not in snapshot_ids and fname and (proof_dir / fname).exists():
            extra_by_id[cid] = c
    merged_manifest = manifest + list(extra_by_id.values())

    with open(manifest_path, "w") as fh:
        json.dump({"date": "2023-07-25", "cards": merged_manifest}, fh, indent=2)
    return merged_manifest
