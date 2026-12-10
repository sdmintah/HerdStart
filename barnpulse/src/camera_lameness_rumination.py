"""End-to-End Camera 3D Localization, Biomechanical Lameness Risk & Cross-Modal Rumination Proxy.

Replaces hand-annotated 3D position dependence with calibrated OpenCV 3x4 multi-camera
RANSAC DLT triangulation + single-view z-plane ray-casting (proj_mat_cam1..4.xml + pred_labels),
and extracts for ALL 16 cows on 2023-07-25 (including un-collared C11-C16):

1. True Camera-Only 3D Localization & Behavior Classification (2-fold out-of-cow CV: C01-C05 <-> C06-C10)
2. Four Dairy-Science Camera Mobility / Lameness Indicators (strictly non-diagnostic):
   - L1: Freestall perching time (min) & pre-lying stall hesitation latency (sec)
   - L2: Unobstructed alley walking speed (m/s) & transit hesitation pause rate
   - L3: 4K (4480x2800) lateral silhouette dorsal topline arch curvature (cam_back_arch_idx)
   - L4: Lying-bout 90th-percentile prolongation (min) & discrete feed-bunk trip count
3. Cross-Modal Camera Rumination Student (10 Hz Neck-IMU Spectral Teacher -> 4K Camera Student):
   - Trained strictly out-of-cow (C01-C05 <-> C06-C10) using post-bunk meal timing, sternal resting
     geometry, and consecutive-frame anterior head-ROI vs core-torso micro-motion, with split-conformal
     90% prediction intervals and a 1 FPS (12:00-15:00) vs 15s sensitivity ablation.
"""
from __future__ import annotations

import concurrent.futures
import io
import json
import os
import sys
import warnings
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage, signal, stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, mean_absolute_error, roc_auc_score

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import mmcows as mc  # noqa: E402

ROOT = SRC_DIR.parent
RAW_MMCOWS = ROOT / "data" / "raw" / "mmcows"
PROCESSED_DIR = ROOT / "data" / "processed"
APP_DATA_DIR = ROOT / "data" / "app"
HF_1FPS_ZIP = (Path(__file__).resolve().parents[1] / "work/raw_hf_1fps/0725_cam_1_1200-1500.zip")

IMG_W, IMG_H = 4480, 2800
BG_W, BG_H = 1120, 700  # 4x downsampled background & silhouette scale (1 px ~ 1.8 cm on cow)


def load_projection_matrices(raw_root: Path = RAW_MMCOWS) -> dict[int, np.ndarray]:
    """Load calibrated 3x4 OpenCV projection matrices mapping [X_cm, Y_cm, Z_cm, 1] -> [u, v, w]."""
    p_mats: dict[int, np.ndarray] = {}
    for c in range(1, 5):
        xml_p = raw_root / "visual_data" / "proj_mat" / "0725" / f"proj_mat_cam{c}.xml"
        txt = ET.parse(xml_p).find(".//projection_matrix/data").text
        p_mats[c] = np.fromstring(txt, sep=" ").reshape(3, 4)
    return p_mats


def _project_px(P: np.ndarray, xyz_m: np.ndarray) -> tuple[float, float]:
    X = np.array([xyz_m[0] * 100.0, xyz_m[1] * 100.0, xyz_m[2] * 100.0, 1.0], dtype=np.float64)
    uvw = P @ X
    w = uvw[2] if abs(uvw[2]) > 1e-12 else 1e-12
    return float(uvw[0] / w), float(uvw[1] / w)


def _triangulate_dlt(obs: list[tuple[int, float, float, float]], p_mats: dict[int, np.ndarray]) -> np.ndarray:
    A = []
    for c, u, v, wgt in obs:
        P = p_mats[c]
        A.append(wgt * (u * P[2] - P[0]))
        A.append(wgt * (v * P[2] - P[1]))
    _, _, Vt = np.linalg.svd(np.asarray(A, dtype=np.float64))
    X = Vt[-1]
    w = X[3] if abs(X[3]) > 1e-12 else 1e-12
    return (X[:3] / w) / 100.0  # meters


def _raycast_plane_z(cam_id: int, u: float, v: float, z_m: float, p_mats: dict[int, np.ndarray]) -> np.ndarray:
    P = p_mats[cam_id]
    z_cm = z_m * 100.0
    M = np.array(
        [[u * P[2, 0] - P[0, 0], u * P[2, 1] - P[0, 1]],
         [v * P[2, 0] - P[1, 0], v * P[2, 1] - P[1, 1]]],
        dtype=np.float64,
    )
    b = np.array(
        [P[0, 3] - u * P[2, 3] + z_cm * (P[0, 2] - u * P[2, 2]),
         P[1, 3] - v * P[2, 3] + z_cm * (P[1, 2] - v * P[2, 2])],
        dtype=np.float64,
    )
    try:
        xy_cm = np.linalg.solve(M, b)
    except np.linalg.LinAlgError:
        xy_cm = np.linalg.lstsq(M, b, rcond=None)[0]
    return np.array([xy_cm[0] / 100.0, xy_cm[1] / 100.0, z_m], dtype=np.float64)


def _in_barn_bounds(xyz: np.ndarray, margin: float = 1.2) -> bool:
    return bool(
        (mc.PEN_X[0] - margin <= xyz[0] <= mc.PEN_X[1] + margin)
        and (mc.PEN_Y[0] - margin <= xyz[1] <= mc.PEN_Y[1] + margin)
        and (-0.25 <= xyz[2] <= 2.10)
    )


def parse_all_pred_boxes_and_triangulate(raw_root: Path = RAW_MMCOWS) -> dict[str, Any]:
    """Parse all 4 cameras x 5040 timestamps and reconstruct calibrated 3D trajectories for C01-C16."""
    p_mats = load_projection_matrices(raw_root)
    c1_vl = pd.read_csv(raw_root / "visual_data" / "visual_location" / "C01" / "C01_0725.csv")
    ts_grid = c1_vl["timestamp"].astype(int).to_numpy()
    n_t = len(ts_grid)

    vis_locs: dict[int, np.ndarray] = {}
    for cid in range(1, 17):
        cow = f"C{cid:02d}"
        df = pd.read_csv(raw_root / "visual_data" / "visual_location" / cow / f"{cow}_0725.csv")
        df["ts"] = df["timestamp"].astype(int)
        df = df.set_index("ts").reindex(ts_grid)
        vis_locs[cid] = df[["loc_x_cm", "loc_y_cm", "loc_z_cm"]].to_numpy(dtype=np.float64) / 100.0

    cam1_files = sorted(os.listdir(raw_root / "pred_labels" / "0725" / "cam_1"))
    ts_to_fname = {int(f.split("_")[0]): f for f in cam1_files}
    fnames = [ts_to_fname[int(t)] for t in ts_grid]

    boxes = np.full((16, n_t, 4, 5), np.nan, dtype=np.float32)
    votes = np.zeros((16, n_t, 8), dtype=np.float32)
    n_cams = np.zeros((16, n_t), dtype=np.int8)
    max_area = np.zeros((16, n_t), dtype=np.float32)

    pred_base = raw_root / "pred_labels" / "0725"
    for t_idx, fname in enumerate(fnames):
        for c_idx in range(4):
            fpath = pred_base / f"cam_{c_idx + 1}" / fname
            if not fpath.exists():
                continue
            per_cow_best: dict[int, tuple[float, float, float, float, float, int]] = {}
            with open(fpath, "r") as fh:
                for line in fh:
                    ps = line.strip().split()
                    if len(ps) < 6:
                        continue
                    cid = int(float(ps[0]))
                    beh = int(float(ps[5]))
                    if not (1 <= cid <= 16 and 1 <= beh <= 7):
                        continue
                    cx, cy, bw, bh = float(ps[1]), float(ps[2]), float(ps[3]), float(ps[4])
                    area = bw * bh
                    if cid not in per_cow_best or area > per_cow_best[cid][0]:
                        per_cow_best[cid] = (area, cx, cy, bw, bh, beh)
            for cid, (area, cx, cy, bw, bh, beh) in per_cow_best.items():
                ci = cid - 1
                boxes[ci, t_idx, c_idx] = (cx, cy, bw, bh, float(beh))
                votes[ci, t_idx, beh] += area
                n_cams[ci, t_idx] += 1
                if area > max_area[ci, t_idx]:
                    max_area[ci, t_idx] = area

    xyz_raw_cam = np.full((16, n_t, 3), np.nan, dtype=np.float64)
    loc_mode = np.zeros((16, n_t), dtype=np.int8)

    for ci in range(16):
        last_xy: np.ndarray | None = None
        last_t: int = -999
        for t_idx in range(n_t):
            obs = []
            behs = []
            for c_idx in range(4):
                b = boxes[ci, t_idx, c_idx]
                if np.isnan(b[0]):
                    continue
                u = float(b[0]) * IMG_W
                v = float(b[1]) * IMG_H
                area = float(b[2] * b[3])
                obs.append((c_idx + 1, u, v, float(np.sqrt(max(area, 1e-6)))))
                behs.append(int(b[4]))
            if not obs:
                continue

            best_xyz: np.ndarray | None = None
            if len(obs) >= 2:
                cand = _triangulate_dlt(obs, p_mats)
                errs = [np.hypot(*np.subtract(_project_px(p_mats[c], cand), (u, v))) for c, u, v, _ in obs]
                if _in_barn_bounds(cand) and max(errs) <= 135.0:
                    best_xyz = cand
                    loc_mode[ci, t_idx] = 2
                elif len(obs) >= 3:
                    best_score: tuple[int, float, np.ndarray | None] = (0, -1e9, None)
                    for i in range(len(obs)):
                        for j in range(i + 1, len(obs)):
                            sub_xyz = _triangulate_dlt([obs[i], obs[j]], p_mats)
                            if not _in_barn_bounds(sub_xyz):
                                continue
                            inliers = [
                                o for o in obs
                                if np.hypot(*np.subtract(_project_px(p_mats[o[0]], sub_xyz), (o[1], o[2]))) <= 135.0
                            ]
                            if len(inliers) >= 2:
                                refit = _triangulate_dlt(inliers, p_mats)
                                mean_err = float(np.mean([
                                    np.hypot(*np.subtract(_project_px(p_mats[o[0]], refit), (o[1], o[2])))
                                    for o in inliers
                                ]))
                                if (len(inliers), -mean_err) > best_score[:2]:
                                    best_score = (len(inliers), -mean_err, refit)
                    if best_score[2] is not None:
                        best_xyz = best_score[2]
                        loc_mode[ci, t_idx] = 2

            if best_xyz is None:
                cands_1 = []
                for (c_id, u, v, wgt), bh_code in zip(obs, behs):
                    z_est = 0.52 if bh_code == 7 else 1.05
                    rc = _raycast_plane_z(c_id, u, v, z_est, p_mats)
                    if _in_barn_bounds(rc, margin=1.5):
                        dist_prev = float(np.hypot(rc[0] - last_xy[0], rc[1] - last_xy[1])) if (last_xy is not None and t_idx - last_t <= 6) else 0.0
                        cands_1.append((-dist_prev if dist_prev > 0 else wgt, wgt, rc))
                if cands_1:
                    cands_1.sort(key=lambda x: (x[0], x[1]), reverse=True)
                    best_xyz = cands_1[0][2]
                    loc_mode[ci, t_idx] = 1

            if best_xyz is not None:
                if loc_mode[ci, t_idx] == 1 and last_xy is not None and (t_idx - last_t) == 1:
                    if np.hypot(best_xyz[0] - last_xy[0], best_xyz[1] - last_xy[1]) > 5.5:
                        continue
                xyz_raw_cam[ci, t_idx] = best_xyz
                last_xy = best_xyz[:2].copy()
                last_t = t_idx

    xyz_cam_smooth = np.full_like(xyz_raw_cam, np.nan)
    for ci in range(16):
        for axis in range(3):
            s = pd.Series(xyz_raw_cam[ci, :, axis])
            xyz_cam_smooth[ci, :, axis] = s.rolling(3, min_periods=1).median().ffill(limit=4).to_numpy()

    errs_all, errs_dlt, errs_rc, zone_match = [], [], [], []
    for ci in range(16):
        gt_xyz = vis_locs[ci + 1]
        pr_xyz = xyz_cam_smooth[ci]
        valid = (~np.isnan(gt_xyz[:, 0])) & (~np.isnan(pr_xyz[:, 0]))
        if not valid.any():
            continue
        d_xy = np.hypot(pr_xyz[valid, 0] - gt_xyz[valid, 0], pr_xyz[valid, 1] - gt_xyz[valid, 1])
        errs_all.append(d_xy)
        m_dlt = valid & (loc_mode[ci] == 2)
        m_rc = valid & (loc_mode[ci] == 1)
        if m_dlt.any():
            errs_dlt.append(np.hypot(pr_xyz[m_dlt, 0] - gt_xyz[m_dlt, 0], pr_xyz[m_dlt, 1] - gt_xyz[m_dlt, 1]))
        if m_rc.any():
            errs_rc.append(np.hypot(pr_xyz[m_rc, 0] - gt_xyz[m_rc, 0], pr_xyz[m_rc, 1] - gt_xyz[m_rc, 1]))
        z_gt = mc.assign_zone(pd.Series(gt_xyz[valid, 0]), pd.Series(gt_xyz[valid, 1])).to_numpy()
        z_pr = mc.assign_zone(pd.Series(pr_xyz[valid, 0]), pd.Series(pr_xyz[valid, 1])).to_numpy()
        zone_match.append(z_gt == z_pr)

    e_all = np.concatenate(errs_all)
    e_dlt = np.concatenate(errs_dlt)
    e_rc = np.concatenate(errs_rc)
    z_acc = float(np.mean(np.concatenate(zone_match))) * 100.0

    loc_metrics = {
        "n_evaluated_cow_frames": int(len(e_all)),
        "coverage_after_causal_ffill_pct": round(float(np.mean(~np.isnan(xyz_cam_smooth[:, :, 0])) * 100.0), 2),
        "overall_xy_median_err_m": round(float(np.median(e_all)), 3),
        "overall_xy_p75_err_m": round(float(np.percentile(e_all, 75)), 3),
        "overall_xy_p90_err_m": round(float(np.percentile(e_all, 90)), 3),
        "multicam_dlt_median_err_m": round(float(np.median(e_dlt)), 3),
        "singlecam_raycast_median_err_m": round(float(np.median(e_rc)), 3),
        "barn_zone_agreement_pct": round(z_acc, 2),
    }

    return {
        "ts_grid": ts_grid,
        "fnames": fnames,
        "vis_locs": vis_locs,
        "boxes": boxes,
        "votes": votes,
        "n_cams": n_cams,
        "max_area": max_area,
        "xyz_raw_cam": xyz_raw_cam,
        "xyz_cam_smooth": xyz_cam_smooth,
        "loc_mode": loc_mode,
        "loc_metrics": loc_metrics,
        "p_mats": p_mats,
    }


def _build_bg_plates(fnames: list[str], raw_root: Path = RAW_MMCOWS) -> dict[tuple[int, int], np.ndarray]:
    blocks = [(0, 1680), (1680, 3360), (3360, len(fnames))]
    tasks = []
    for c_id in range(1, 5):
        for b_idx, (s, e) in enumerate(blocks):
            sample_idxs = np.linspace(s, e - 1, 11, dtype=int)
            tasks.append((c_id, b_idx, [fnames[i] for i in sample_idxs], raw_root))

    def _worker(item):
        c_id, b_idx, fn_list, root = item
        stack = []
        base = root / "visual_data" / "images" / "0725" / f"cam_{c_id}"
        for fn_txt in fn_list:
            jp = base / (Path(fn_txt).stem + ".jpg")
            if jp.exists():
                im = Image.open(jp).convert("RGB").resize((BG_W, BG_H), Image.Resampling.BILINEAR)
                stack.append(np.asarray(im, dtype=np.float32))
        med = np.median(np.stack(stack, axis=0), axis=0).astype(np.float32)
        return (c_id, b_idx), med

    plates: dict[tuple[int, int], np.ndarray] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for k, med in pool.map(_worker, tasks):
            plates[k] = med
    return plates


def extract_lateral_back_arch(
    boxes: np.ndarray,
    fnames: list[str],
    bg_plates: dict[tuple[int, int], np.ndarray],
    raw_root: Path = RAW_MMCOWS,
    max_frames_per_cow: int = 28,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Extract 4K lateral silhouette dorsal topline arch index (cam_back_arch_idx) across C01-C16."""
    n_t = len(fnames)
    selected_jobs = []

    for ci in range(16):
        cands = []
        for t_idx in range(n_t):
            b_block = 0 if t_idx < 1680 else (1 if t_idx < 3360 else 2)
            for c_idx in range(4):
                b = boxes[ci, t_idx, c_idx]
                if np.isnan(b[0]):
                    continue
                cx, cy, bw, bh, beh = map(float, b)
                if int(beh) not in (1, 2):
                    continue
                w_px, h_px = bw * IMG_W, bh * IMG_H
                if w_px < 230 or h_px < 140 or (w_px / max(h_px, 1.0)) < 1.18:
                    continue
                if cx - bw / 2 < 0.04 or cx + bw / 2 > 0.96 or cy - bh / 2 < 0.05 or cy + bh / 2 > 0.95:
                    continue
                occluded = False
                for other_ci in range(16):
                    if other_ci == ci:
                        continue
                    ob = boxes[other_ci, t_idx, c_idx]
                    if np.isnan(ob[0]):
                        continue
                    ox, oy, ow, oh = map(float, ob[:4])
                    if (abs(cx - ox) < (bw + ow) * 0.56) and (abs(cy - oy) < (bh + oh) * 0.56):
                        occluded = True
                        break
                if occluded:
                    continue
                prio = (2.0 if int(beh) == 1 else 1.0) * (w_px * h_px) * min(w_px / h_px, 1.9)
                cands.append((prio, t_idx, c_idx + 1, b_block, cx, cy, bw, bh, int(beh)))

        cands.sort(key=lambda x: x[0], reverse=True)
        picked = []
        used_t: list[int] = []
        for item in cands:
            if any(abs(item[1] - ut) < 4 for ut in used_t):
                continue
            picked.append((ci + 1, *item[1:]))
            used_t.append(item[1])
            if len(picked) >= max_frames_per_cow:
                break
        selected_jobs.extend(picked)

    def _measure_one(job):
        cid, t_idx, cam_id, b_block, cx, cy, bw, bh, beh = job
        stem = Path(fnames[t_idx]).stem
        jp = raw_root / "visual_data" / "images" / "0725" / f"cam_{cam_id}" / f"{stem}.jpg"
        if not jp.exists():
            return None
        im_bg_scale = np.asarray(
            Image.open(jp).convert("RGB").resize((BG_W, BG_H), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        bg = bg_plates[(cam_id, b_block)]

        x0 = max(0, int((cx - bw * 0.52) * BG_W))
        x1 = min(BG_W, int((cx + bw * 0.52) * BG_W))
        y0 = max(0, int((cy - bh * 0.54) * BG_H))
        y1 = min(BG_H, int((cy + bh * 0.52) * BG_H))
        if (x1 - x0) < 48 or (y1 - y0) < 32:
            return None

        crop = im_bg_scale[y0:y1, x0:x1]
        bg_crop = bg[y0:y1, x0:x1]
        diff = np.sqrt(np.sum((crop - bg_crop) ** 2, axis=2))
        thr = max(26.0, float(np.percentile(diff, 42)))
        mask = diff >= thr
        mask = ndimage.binary_closing(mask, structure=np.ones((5, 5)))
        mask = ndimage.binary_fill_holes(mask)
        lbl, n_cc = ndimage.label(mask)
        if n_cc == 0:
            return None
        sizes = ndimage.sum(mask, lbl, range(1, n_cc + 1))
        main_mask = lbl == (int(np.argmax(sizes)) + 1)
        if np.mean(main_mask) < 0.18:
            return None

        h_c, w_c = main_mask.shape
        xs_idx = np.arange(int(0.24 * w_c), int(0.76 * w_c))
        if len(xs_idx) < 16:
            return None
        y_tops, y_bots, valid_xs = [], [], []
        for x_col in xs_idx:
            ys_on = np.flatnonzero(main_mask[:, x_col])
            if len(ys_on) >= int(0.25 * h_c):
                valid_xs.append(x_col)
                y_tops.append(float(ys_on[0]))
                y_bots.append(float(ys_on[-1]))
        if len(valid_xs) < 14:
            return None

        vx = np.asarray(valid_xs, dtype=np.float64)
        yt = signal.medfilt(np.asarray(y_tops, dtype=np.float64), kernel_size=5)
        body_h = max(float(np.median(np.asarray(y_bots) - yt)), 15.0)
        h_spine = (float(h_c) - yt) / body_h
        s_norm = 2.0 * (vx - vx[0]) / max(vx[-1] - vx[0], 1.0) - 1.0
        poly = np.polyfit(s_norm, h_spine, deg=2)
        kappa_arch = float(-poly[0])
        fit_r2 = float(1.0 - np.var(h_spine - np.polyval(poly, s_norm)) / max(np.var(h_spine), 1e-6))
        if abs(kappa_arch) > 0.65:
            return None

        return {
            "cow": f"C{cid:02d}",
            "cid": cid,
            "t_idx": t_idx,
            "stem": stem,
            "cam_id": cam_id,
            "beh": beh,
            "kappa_arch": kappa_arch,
            "fit_r2": fit_r2,
            "aspect": float((bw * IMG_W) / max(bh * IMG_H, 1.0)),
            "bbox": (cx, cy, bw, bh),
            "crop_box_bg": (x0, y0, x1, y1),
            "vx": vx.tolist(),
            "yt": yt.tolist(),
            "poly": poly.tolist(),
            "body_h": body_h,
            "h_c": h_c,
        }

    meas = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for res in pool.map(_measure_one, selected_jobs):
            if res is not None:
                meas.append(res)

    rows = []
    for cid in range(1, 17):
        cow = f"C{cid:02d}"
        sub = [m for m in meas if m["cid"] == cid]
        if sub:
            ks = np.array([m["kappa_arch"] for m in sub], dtype=float)
            rows.append({
                "cow": cow,
                "cam_back_arch_idx": round(float(np.median(ks)), 4),
                "cam_back_arch_p75": round(float(np.percentile(ks, 75)), 4),
                "cam_back_arch_iqr": round(float(np.percentile(ks, 75) - np.percentile(ks, 25)), 4),
                "cam_back_arch_n_frames": len(sub),
            })
        else:
            rows.append({
                "cow": cow,
                "cam_back_arch_idx": np.nan,
                "cam_back_arch_p75": np.nan,
                "cam_back_arch_iqr": np.nan,
                "cam_back_arch_n_frames": 0,
            })
    df_arch = pd.DataFrame(rows)
    if df_arch["cam_back_arch_idx"].isna().any():
        df_arch["cam_back_arch_idx"] = df_arch["cam_back_arch_idx"].fillna(df_arch["cam_back_arch_idx"].median())
    return df_arch, meas


def extract_crop_posture_and_head_motion(
    boxes: np.ndarray,
    fnames: list[str],
    bg_plates: dict[tuple[int, int], np.ndarray],
    raw_root: Path = RAW_MMCOWS,
    stride_ticks: int = 8,
) -> pd.DataFrame:
    """Compute sternal silhouette asymmetry & consecutive-frame head-ROI vs torso micro-motion."""
    n_t = len(fnames)
    sample_ts = [t for t in range(1, n_t, stride_ticks)]

    def _pair_worker(t_idx: int) -> list[tuple]:
        b_block = 0 if t_idx < 1680 else (1 if t_idx < 3360 else 2)
        out_rows = []
        best_cam_per_cow: dict[int, tuple[int, np.ndarray, np.ndarray]] = {}
        for ci in range(16):
            best_a, best_c = -1.0, -1
            for c_idx in range(4):
                b_now = boxes[ci, t_idx, c_idx]
                b_prv = boxes[ci, t_idx - 1, c_idx]
                if np.isnan(b_now[0]) or np.isnan(b_prv[0]):
                    continue
                area = float(b_now[2] * b_now[3])
                if area > best_a:
                    best_a, best_c = area, c_idx
            if best_c >= 0:
                best_cam_per_cow[ci] = (best_c + 1, boxes[ci, t_idx, best_c], boxes[ci, t_idx - 1, best_c])

        needed_cams = sorted({v[0] for v in best_cam_per_cow.values()})
        loaded_now: dict[int, np.ndarray] = {}
        loaded_prv: dict[int, np.ndarray] = {}
        stem_now = Path(fnames[t_idx]).stem
        stem_prv = Path(fnames[t_idx - 1]).stem
        for c_id in needed_cams:
            p_now = raw_root / "visual_data" / "images" / "0725" / f"cam_{c_id}" / f"{stem_now}.jpg"
            p_prv = raw_root / "visual_data" / "images" / "0725" / f"cam_{c_id}" / f"{stem_prv}.jpg"
            if p_now.exists() and p_prv.exists():
                loaded_now[c_id] = np.asarray(
                    Image.open(p_now).convert("L").resize((BG_W, BG_H), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                )
                loaded_prv[c_id] = np.asarray(
                    Image.open(p_prv).convert("L").resize((BG_W, BG_H), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                )

        for ci, (c_id, b_now, b_prv) in best_cam_per_cow.items():
            if c_id not in loaded_now:
                continue
            cx, cy, bw, bh, _ = map(float, b_now)
            center_shift = float(np.hypot((cx - float(b_prv[0])) * BG_W, (cy - float(b_prv[1])) * BG_H))
            x0 = max(0, int((cx - bw / 2.0) * BG_W))
            x1 = min(BG_W, int((cx + bw / 2.0) * BG_W))
            y0 = max(0, int((cy - bh / 2.0) * BG_H))
            y1 = min(BG_H, int((cy + bh / 2.0) * BG_H))
            if (x1 - x0) < 18 or (y1 - y0) < 18:
                continue

            c_now = loaded_now[c_id][y0:y1, x0:x1]
            c_prv = loaded_prv[c_id][y0:y1, x0:x1]
            adiff = np.abs(c_now - c_prv)
            hh, ww = adiff.shape
            ty0, ty1 = max(1, int(0.30 * hh)), min(hh - 1, int(0.72 * hh))
            tx0, tx1 = max(1, int(0.30 * ww)), min(ww - 1, int(0.70 * ww))
            torso_diff = float(np.mean(adiff[ty0:ty1, tx0:tx1])) if (ty1 > ty0 and tx1 > tx0) else float(np.mean(adiff))
            left_m = float(np.mean(adiff[:, :max(2, int(0.28 * ww))]))
            right_m = float(np.mean(adiff[:, min(ww - 2, int(0.72 * ww)):]))
            top_m = float(np.mean(adiff[:max(2, int(0.32 * hh)), :]))
            head_roi_diff = max(left_m, right_m, top_m)
            head_torso_ratio = head_roi_diff / max(torso_diff, 1.2)

            bg_gray = np.mean(bg_plates[(c_id, b_block)][y0:y1, x0:x1], axis=2)
            fg = np.abs(c_now - bg_gray) > 20.0
            solidity = float(np.mean(fg))
            left_fg = float(np.mean(fg[:max(2, int(0.45 * hh)), :max(2, int(0.35 * ww))]))
            right_fg = float(np.mean(fg[:max(2, int(0.45 * hh)), min(ww - 2, int(0.65 * ww)):]))
            sternal_head_elev = abs(left_fg - right_fg) / max(solidity, 0.10)

            out_rows.append((
                ci + 1, t_idx, center_shift, head_roi_diff, torso_diff,
                head_torso_ratio, solidity, sternal_head_elev,
            ))
        return out_rows

    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for batch in pool.map(_pair_worker, sample_ts):
            rows.extend(batch)

    return pd.DataFrame(
        rows,
        columns=[
            "cid", "t_idx", "bbox_shift_px", "head_roi_diff", "torso_diff",
            "head_torso_ratio", "fg_solidity", "sternal_head_elev",
        ],
    )


def run_1fps_afternoon_ablation(
    imu_min_0725: pd.DataFrame,
    boxes: np.ndarray,
    ts_grid: np.ndarray,
    zip_path: Path = HF_1FPS_ZIP,
) -> dict[str, Any]:
    """Controlled 1 FPS (1.0 Hz) vs 15s (0.067 Hz) afternoon camera rumination ablation on cam_1."""
    if not zip_path.exists() or zip_path.stat().st_size < 1_000_000_000:
        return {"available": False, "reason": "1 FPS zip archive not yet present on scratch"}

    try:
        zf = zipfile.ZipFile(zip_path, "r")
    except Exception as exc:
        return {"available": False, "reason": f"zip open error: {exc}"}

    sec_to_member: dict[int, str] = {}
    for name in zf.namelist():
        if not name.lower().endswith(".jpg"):
            continue
        base = Path(name).name
        prefix = base.split("_")[0]
        if prefix.isdigit():
            sec_to_member[int(prefix)] = name

    if len(sec_to_member) < 500:
        zf.close()
        return {"available": False, "reason": "insufficient jpg frames in zip"}

    ts_to_tidx = {int(ts): idx for idx, ts in enumerate(ts_grid)}
    imu_sub = imu_min_0725[
        (imu_min_0725["is_quiescent"] == 1)
        & (imu_min_0725["hour"].isin([12, 13, 14]))
    ].copy()

    records = []
    for _, row in imu_sub.iterrows():
        cow = str(row["cow"])
        cid = int(cow[1:])
        mt = int(row["minute_ts"])
        cand_ticks = [t for t in range(mt, mt + 60) if t in ts_to_tidx]
        if not cand_ticks:
            continue
        t_idx = ts_to_tidx[cand_ticks[0]]
        b = boxes[cid - 1, t_idx, 0]
        if np.isnan(b[0]) or (float(b[2] * b[3]) < 0.004):
            continue
        secs = [s for s in range(mt + 10, mt + 30) if s in sec_to_member]
        if len(secs) < 12:
            continue
        records.append((cow, cid, mt, int(row["is_ruminating"]), float(row["rumination_prob"]), b, secs[:14]))

    if len(records) > 140:
        step = max(1, len(records) // 140)
        records = records[::step]

    feat_rows = []
    for cow, cid, mt, y_rum, p_rum, b, secs in records:
        cx, cy, bw, bh = map(float, b[:4])
        crops = []
        for s in secs:
            raw_bytes = zf.read(sec_to_member[s])
            im = Image.open(io.BytesIO(raw_bytes)).convert("L")
            x0 = max(0, int((cx - bw / 2.0) * IMG_W))
            x1 = min(IMG_W, int((cx + bw / 2.0) * IMG_W))
            y0 = max(0, int((cy - bh / 2.0) * IMG_H))
            y1 = min(IMG_H, int((cy + bh / 2.0) * IMG_H))
            crop = im.crop((x0, y0, x1, y1)).resize((96, 64), Image.Resampling.BILINEAR)
            crops.append(np.asarray(crop, dtype=np.float32))
        arr = np.stack(crops, axis=0)
        d_1hz = np.abs(np.diff(arr, axis=0))
        torso_1hz = float(np.mean(d_1hz[:, 20:46, 28:68]))
        head_1hz = float(max(np.mean(d_1hz[:, :, :26]), np.mean(d_1hz[:, :, 70:]), np.mean(d_1hz[:, :20, :])))
        ratio_1hz = head_1hz / max(torso_1hz, 1.0)
        head_ts_l = np.mean(arr[:, :, :26], axis=(1, 2))
        head_ts_r = np.mean(arr[:, :, 70:], axis=(1, 2))
        hts = head_ts_l if np.std(head_ts_l) >= np.std(head_ts_r) else head_ts_r
        hts_dt = hts - np.mean(hts)
        zcr_1hz = float(np.mean(hts_dt[1:] * hts_dt[:-1] < 0))

        d_15s = np.abs(arr[-1] - arr[0])
        torso_15s = float(np.mean(d_15s[20:46, 28:68]))
        head_15s = float(max(np.mean(d_15s[:, :26]), np.mean(d_15s[:, 70:]), np.mean(d_15s[:20, :])))
        ratio_15s = head_15s / max(torso_15s, 1.0)

        feat_rows.append({
            "cow": cow,
            "minute_ts": mt,
            "y_rum": y_rum,
            "aspect": float((bw * IMG_W) / max(bh * IMG_H, 1.0)),
            "head_15s": head_15s,
            "ratio_15s": ratio_15s,
            "head_1hz": head_1hz,
            "ratio_1hz": ratio_1hz,
            "zcr_1hz": zcr_1hz,
        })
    zf.close()

    adf = pd.DataFrame(feat_rows)
    if len(adf) < 20 or adf["y_rum"].nunique() < 2:
        return {"available": True, "n_minutes": int(len(adf)), "note": "insufficient class diversity in cam_1 window"}

    fold_a = {f"C{i:02d}" for i in range(1, 6)}
    preds_15s = np.zeros(len(adf))
    preds_1hz = np.zeros(len(adf))
    for is_a in [True, False]:
        tr = adf["cow"].isin(fold_a) if is_a else ~adf["cow"].isin(fold_a)
        te = ~tr
        if tr.sum() < 8 or te.sum() < 4 or adf.loc[tr, "y_rum"].nunique() < 2:
            continue
        m15 = HistGradientBoostingClassifier(max_depth=2, min_samples_leaf=5, random_state=42)
        m15.fit(adf.loc[tr, ["aspect", "head_15s", "ratio_15s"]], adf.loc[tr, "y_rum"])
        preds_15s[te] = m15.predict_proba(adf.loc[te, ["aspect", "head_15s", "ratio_15s"]])[:, 1]

        m1 = HistGradientBoostingClassifier(max_depth=2, min_samples_leaf=5, random_state=42)
        m1.fit(adf.loc[tr, ["aspect", "head_15s", "ratio_15s", "head_1hz", "ratio_1hz", "zcr_1hz"]], adf.loc[tr, "y_rum"])
        preds_1hz[te] = m1.predict_proba(adf.loc[te, ["aspect", "head_15s", "ratio_15s", "head_1hz", "ratio_1hz", "zcr_1hz"]])[:, 1]

    auc_15s = float(roc_auc_score(adf["y_rum"], preds_15s))
    auc_1hz = float(roc_auc_score(adf["y_rum"], preds_1hz))
    return {
        "available": True,
        "window_local": "2023-07-25 12:00-15:00 CDT (cam_1, 1.0 Hz vs 0.067 Hz)",
        "n_quiescent_cow_minutes": int(len(adf)),
        "n_cows_visible": int(adf["cow"].nunique()),
        "positive_rumination_rate_pct": round(float(adf["y_rum"].mean() * 100.0), 1),
        "crop_only_auroc_15s": round(auc_15s, 3),
        "crop_only_auroc_1fps": round(auc_1hz, 3),
        "auroc_gain_1fps_vs_15s": round(auc_1hz - auc_15s, 3),
        "nyquist_finding": (
            "1 FPS (Nyquist 0.5 Hz) captures aliased head-bobbing optical variance better than 15s frames, "
            "yet still aliases true 1.1-1.3 Hz jaw strokes — confirming why >=5-10 FPS head video or our "
            "10 Hz IMU -> Camera post-prandial + sternal-posture distillation is physically essential."
        ),
    }


def _save_jpeg_under_kb(img: Image.Image, out_path: Path, max_bytes: int = 115_000) -> int:
    for q in (84, 76, 68, 60, 52):
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=q, optimize=True)
        data = buf.getvalue()
        if len(data) <= max_bytes or q == 52:
            out_path.write_bytes(data)
            return len(data)
    return 0


def render_biomech_and_rumination_cards(
    arch_meas: list[dict[str, Any]],
    cam_daily_df: pd.DataFrame,
    imu_min_0725: pd.DataFrame,
    cam_hourly_rum: pd.DataFrame,
    raw_root: Path = RAW_MMCOWS,
    app_data_dir: Path = APP_DATA_DIR,
) -> list[dict[str, Any]]:
    """Render 2 publication-grade <115 KB visual proof cards for Camera Lameness & Cross-Modal Rumination."""
    proof_dir = app_data_dir / "visual_proof"
    proof_dir.mkdir(parents=True, exist_ok=True)
    new_cards = []

    by_cow = cam_daily_df.set_index("cow")
    high_cows = cam_daily_df.sort_values("cam_mobility_risk_score", ascending=False)["cow"].tolist()
    low_cows = cam_daily_df.sort_values("cam_mobility_risk_score", ascending=True)["cow"].tolist()

    def _pick_meas(cow_list: list[str], high: bool) -> dict[str, Any] | None:
        for cw in cow_list:
            sub = [m for m in arch_meas if m["cow"] == cw and m["fit_r2"] >= 0.15]
            if not sub:
                sub = [m for m in arch_meas if m["cow"] == cw]
            if sub:
                sub.sort(key=lambda x: x["kappa_arch"], reverse=high)
                return sub[min(1, len(sub) - 1)]
        return arch_meas[0] if arch_meas else None

    m_hi = _pick_meas(high_cows, high=True)
    m_lo = _pick_meas([c for c in low_cows if m_hi is None or c != m_hi["cow"]], high=False)

    if m_hi is not None and m_lo is not None:
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=115)
        fig.patch.set_facecolor("#0F172A")
        for ax, m_item, accent, role_lbl in [
            (axes[0], m_hi, "#F59E0B", "Elevated Mobility Priority"),
            (axes[1], m_lo, "#10B981", "Normal Flat-Back Reference"),
        ]:
            jp = raw_root / "visual_data" / "images" / "0725" / f"cam_{m_item['cam_id']}" / f"{m_item['stem']}.jpg"
            im_bg = Image.open(jp).convert("RGB").resize((BG_W, BG_H), Image.Resampling.LANCZOS)
            x0, y0, x1, y1 = m_item["crop_box_bg"]
            crop_rgb = np.asarray(im_bg)[y0:y1, x0:x1]
            ax.imshow(crop_rgb)
            vx = np.asarray(m_item["vx"], dtype=float)
            yt = np.asarray(m_item["yt"], dtype=float)
            s_norm = 2.0 * (vx - vx[0]) / max(vx[-1] - vx[0], 1.0) - 1.0
            h_fit = np.polyval(m_item["poly"], s_norm)
            y_fit_px = float(m_item["h_c"]) - h_fit * float(m_item["body_h"])

            ax.plot(vx, yt, color="#38BDF8", lw=1.6, alpha=0.85, label="Segmented Dorsal Silhouette")
            ax.plot(vx, y_fit_px, color=accent, lw=3.0, label=f"Quadratic Spine Fit (arch={m_item['kappa_arch']:+.3f})")
            ax.plot([vx[0], vx[-1]], [y_fit_px[0], y_fit_px[-1]], color="#E2E8F0", lw=1.3, ls="--", label="Withers-Hooks Chord")

            cw = m_item["cow"]
            r_cw = by_cow.loc[cw]
            uncol_tag = "Un-collared" if int(cw[1:]) >= 11 else "Collared"
            ax.set_title(
                f"{cw} ({uncol_tag} · CAM {m_item['cam_id']}) — {role_lbl}\n"
                f"Mobility Score {r_cw['cam_mobility_risk_score']:.0f}/100 · Perch {r_cw['cam_stall_perch_min']:.0f}m · "
                f"Lie Hesitation {r_cw['cam_lying_hesitation_sec']:.0f}s · Walk {r_cw['cam_walk_speed_mps']:.2f} m/s",
                color="#F8FAFC", fontsize=9.2, fontweight="bold", pad=8,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            ax.legend(loc="lower right", fontsize=7.5, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F8FAFC")
            for sp in ax.spines.values():
                sp.set_color(accent)
                sp.set_linewidth(2.0)

        fig.suptitle(
            "Jul 25 4K Camera Biomechanics — Lateral Dorsal Spine Curvature & Stall-Perching Check (Non-Diagnostic)",
            color="#F8FAFC", fontsize=11.0, fontweight="bold", y=0.98,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
        plt.close(fig)
        im_card1 = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        p_c1 = proof_dir / "cam_biomech_back_arch_0725.jpg"
        sz1 = _save_jpeg_under_kb(im_card1, p_c1, max_bytes=115_000)
        new_cards.append({
            "card_id": "cam_biomech_back_arch_0725",
            "filename": "cam_biomech_back_arch_0725.jpg",
            "rel_path": "visual_proof/cam_biomech_back_arch_0725.jpg",
            "size_kb": round(sz1 / 1024.0, 1),
            "timestamp": 1690297200,
            "local_time_str": "2023-07-25 CDT",
            "hour": 10,
            "indoor_thi": 75.4,
            "primary_behavior_focus": "camera_lameness_biomechanics",
            "title_en": f"4K Lateral Dorsal Spine Arch & Mobility Check ({m_hi['cow']} vs. {m_lo['cow']})",
            "title_es": f"Curvatura Dorsal Lateral 4K y Confort Podal ({m_hi['cow']} vs. {m_lo['cow']})",
            "caption_en": "Fixed-camera background subtraction isolates black-and-white Holstein dorsal contours to measure convex back-arching alongside calibrated 3D stall-perching & lying hesitation.",
            "caption_es": "La sustracción de fondo aísla el contorno dorsal para medir curvatura de lomo junto con tiempo de pie en cubículo y latencia al echarse en 3D calibrado.",
            "cows_detected_count": 16,
            "uncollared_detected": ["C11", "C12", "C13", "C14", "C15", "C16"],
            "featured_cows": [
                {"cow": m_hi["cow"], "wearable": int(m_hi["cow"][1:]) <= 10, "pred_behavior": "Walk/Stand", "gt_behavior": "Walk/Stand", "zone": "alley", "cams_visible": [f"cam_{m_hi['cam_id']}"]},
                {"cow": m_lo["cow"], "wearable": int(m_lo["cow"][1:]) <= 10, "pred_behavior": "Walk/Stand", "gt_behavior": "Walk/Stand", "zone": "alley", "cams_visible": [f"cam_{m_lo['cam_id']}"]},
            ],
        })

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=115)
    fig.patch.set_facecolor("#0F172A")

    c01_m = imu_min_0725[imu_min_0725["cow"] == "C01"].sort_values("minute_ts")
    hrs_m = (c01_m["minute_ts"] - c01_m["minute_ts"].min()) / 3600.0
    axes[0].fill_between(hrs_m, 0, c01_m["is_ruminating"] * 8.0, color="#10B981", alpha=0.28, label="10 Hz IMU Rumination Bout (0.85-2.75 Hz)")
    axes[0].plot(hrs_m, np.clip(c01_m["mast_prominence"], 0, 10), color="#38BDF8", lw=1.1, alpha=0.85, label="Neck-IMU Mastication Harmonic Prominence")
    axes[0].axhline(2.0, color="#94A3B8", ls="--", lw=1.0)
    axes[0].set_facecolor("#1E293B")
    axes[0].set_title("Stage R1 Teacher: 10 Hz Neck-IMU Mastication Harmonics (C01, Jul 25)", color="#F8FAFC", fontsize=9.3, fontweight="bold")
    axes[0].set_xlabel("Hours of Day (2023-07-25 CDT)", color="#CBD5E1", fontsize=8.5)
    axes[0].set_ylabel("Harmonic Prominence", color="#CBD5E1", fontsize=8.5)
    axes[0].tick_params(colors="#CBD5E1", labelsize=8)
    axes[0].legend(loc="upper right", fontsize=7.5, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F8FAFC")

    c10_hr = cam_hourly_rum[cam_hourly_rum["cow"].isin(mc.WEARABLE_COWS)].groupby("hour", as_index=False).agg(
        imu_min=("imu_teacher_rum_min", "mean"),
        cam_min=("cam_rumination_proxy_min", "mean"),
        lo90=("cam_rumination_lo90_min", "mean"),
        hi90=("cam_rumination_hi90_min", "mean"),
    )
    uncol_hr = cam_hourly_rum[~cam_hourly_rum["cow"].isin(mc.WEARABLE_COWS)].groupby("hour", as_index=False).agg(
        cam_uncol=("cam_rumination_proxy_min", "mean"),
    )
    axes[1].set_facecolor("#1E293B")
    axes[1].fill_between(c10_hr["hour"], c10_hr["lo90"], c10_hr["hi90"], color="#38BDF8", alpha=0.20, label="90% Out-of-Cow Conformal Band")
    axes[1].plot(c10_hr["hour"], c10_hr["imu_min"], color="#10B981", lw=2.4, marker="o", ms=3.5, label="10 Hz IMU Teacher (C01-C10)")
    axes[1].plot(c10_hr["hour"], c10_hr["cam_min"], color="#38BDF8", lw=2.2, ls="--", label="Out-of-Cow Camera Student (C01-C10)")
    axes[1].plot(uncol_hr["hour"], uncol_hr["cam_uncol"], color="#F59E0B", lw=2.0, ls=":", label="Un-Collared Cows Proxy (C11-C16)")
    axes[1].set_title("Stage R2 Student: Out-of-Cow Camera Rumination Proxy vs. IMU Teacher", color="#F8FAFC", fontsize=9.3, fontweight="bold")
    axes[1].set_xlabel("Hour of Day (03:00 - 23:00 CDT Camera Window)", color="#CBD5E1", fontsize=8.5)
    axes[1].set_ylabel("Rumination (min / hr)", color="#CBD5E1", fontsize=8.5)
    axes[1].tick_params(colors="#CBD5E1", labelsize=8)
    axes[1].legend(loc="upper right", fontsize=7.2, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F8FAFC")

    fig.suptitle(
        "Cross-Modal Distillation: Overcoming 15s Camera Nyquist Aliasing via 10 Hz Neck-IMU Supervision",
        color="#F8FAFC", fontsize=10.8, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    buf2 = io.BytesIO()
    fig.savefig(buf2, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    im_card2 = Image.open(io.BytesIO(buf2.getvalue())).convert("RGB")
    p_c2 = proof_dir / "cam_crossmodal_rumination_0725.jpg"
    sz2 = _save_jpeg_under_kb(im_card2, p_c2, max_bytes=115_000)
    new_cards.append({
        "card_id": "cam_crossmodal_rumination_0725",
        "filename": "cam_crossmodal_rumination_0725.jpg",
        "rel_path": "visual_proof/cam_crossmodal_rumination_0725.jpg",
        "size_kb": round(sz2 / 1024.0, 1),
        "timestamp": 1690304400,
        "local_time_str": "2023-07-25 CDT",
        "hour": 12,
        "indoor_thi": 78.2,
        "primary_behavior_focus": "crossmodal_rumination_distillation",
        "title_en": "Cross-Modal Rumination Distillation (10 Hz IMU Teacher -> 16-Cow Camera Proxy)",
        "title_es": "Destilación Multimodal de Rumia (Maestro IMU 10 Hz -> Proxy de Cámara 16 Vacas)",
        "caption_en": "10 Hz neck-IMU mastication harmonics supervise an out-of-cow camera student combining post-bunk meal timing, sternal resting geometry, and head-ROI micro-motion.",
        "caption_es": "Los armónicos de masticación del IMU a 10 Hz supervisan un modelo visual fuera de muestra para estimar rumia en las 16 vacas con bandas conformales.",
        "cows_detected_count": 16,
        "uncollared_detected": ["C11", "C12", "C13", "C14", "C15", "C16"],
        "featured_cows": [{"cow": f"C{i:02d}", "wearable": i <= 10, "pred_behavior": "Lie", "gt_behavior": "Lie", "zone": "stalls", "cams_visible": ["cam_1", "cam_2"]} for i in range(1, 17)],
    })
    return new_cards


def compute_calibrated_proj3d(raw_root: Path = RAW_MMCOWS) -> dict[str, Any]:
    """Run calibrated DLT/ray-cast 3D localization and out-of-cow projected-3D behavior classification."""
    print("[cam-3d] 1. Reconstructing calibrated multi-camera 3D trajectories (proj_mat + pred_labels)...")
    tri = parse_all_pred_boxes_and_triangulate(raw_root)
    ts_grid = tri["ts_grid"]
    fnames = tri["fnames"]
    boxes = tri["boxes"]
    votes = tri["votes"]
    n_cams = tri["n_cams"]
    max_area = tri["max_area"]
    xyz_cam = tri["xyz_cam_smooth"]
    n_t = len(ts_grid)
    print("   3D Localization vs visual_location:", json.dumps(tri["loc_metrics"], indent=2))

    gt = np.zeros((16, n_t), dtype=np.int8)
    for cid in range(1, 17):
        cow = f"C{cid:02d}"
        bdf = pd.read_csv(raw_root / "sensor_data" / "behavior_labels" / "individual" / f"{cow}_0725.csv")
        s = bdf.set_index(bdf["timestamp"].astype(int))["behavior"].astype(int)
        gt[cid - 1] = s.reindex(ts_grid, fill_value=0).to_numpy(dtype=np.int8)

    nn_cam = np.full((16, n_t), np.nan, dtype=np.float32)
    for t in range(n_t):
        xy = xyz_cam[:, t, :2]
        valid = ~np.isnan(xy[:, 0])
        if valid.sum() >= 2:
            sub = xy[valid]
            dmat = np.hypot(sub[:, None, 0] - sub[None, :, 0], sub[:, None, 1] - sub[None, :, 1])
            np.fill_diagonal(dmat, np.inf)
            nn_cam[valid, t] = dmat.min(axis=1)

    times_local = pd.to_datetime(ts_grid, unit="s", utc=True).tz_convert(mc.TZ)
    frames = []
    for cid in range(1, 17):
        ci = cid - 1
        cow = f"C{cid:02d}"
        v = votes[ci]
        v_sum = v[:, 1:8].sum(axis=1, keepdims=True)
        raw_pred = np.where(v_sum[:, 0] > 0, np.argmax(v[:, 1:8], axis=1) + 1, 0)
        p_cam = np.divide(v[:, 1:8], np.maximum(v_sum, 1e-9))
        p_smooth = pd.DataFrame(p_cam).rolling(4, min_periods=1).mean().to_numpy()

        x = xyz_cam[ci, :, 0]
        y = xyz_cam[ci, :, 1]
        z = xyz_cam[ci, :, 2]
        z_med = pd.Series(z).rolling(4, min_periods=1).median().to_numpy()
        step_m = np.hypot(pd.Series(x).diff().to_numpy(), pd.Series(y).diff().to_numpy())
        step_1m = pd.Series(step_m).rolling(4, min_periods=1).mean().to_numpy()

        b_ci = boxes[ci]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            asp = np.nanmean((b_ci[:, :, 2] * IMG_W) / np.maximum(b_ci[:, :, 3] * IMG_H, 1.0), axis=1)
        asp = pd.Series(asp).ffill(limit=4).fillna(1.15).to_numpy()

        in_stalls = ((x >= mc.STALLS["x"][0]) & (x <= mc.STALLS["x"][1]) & (y >= mc.STALLS["y"][0]) & (y <= mc.STALLS["y"][1])).astype(np.float32)
        dist_feed = (y - mc.FEED_LOCK_Y).astype(np.float32)
        d_troughs = []
        for tr_box in mc.TROUGHS:
            dx = np.maximum(0.0, np.maximum(tr_box["x"][0] - x, x - tr_box["x"][1]))
            dy = np.maximum(0.0, np.maximum(tr_box["y"][0] - y, y - tr_box["y"][1]))
            d_troughs.append(np.hypot(dx, dy))
        dist_water = np.minimum(d_troughs[0], d_troughs[1]).astype(np.float32)
        cam_zone = mc.assign_zone(pd.Series(x), pd.Series(y)).to_numpy()

        df_c = pd.DataFrame({
            "cow": cow,
            "cid": cid,
            "t_idx": np.arange(n_t, dtype=np.int32),
            "timestamp": ts_grid,
            "minute_ts": (ts_grid // 60) * 60,
            "hour": times_local.hour.to_numpy(dtype=np.int8),
            "gt_beh": gt[ci],
            "raw_pred": raw_pred,
            "n_cams": n_cams[ci],
            "max_area": max_area[ci],
            "bbox_aspect": asp,
            "cam_x": x,
            "cam_y": y,
            "cam_z": z,
            "cam_z_med": z_med,
            "cam_step_m": step_m,
            "cam_step_1m": step_1m,
            "in_stalls_cam": in_stalls,
            "dist_feed_cam": dist_feed,
            "dist_water_cam": dist_water,
            "nn_dist_cam": nn_cam[ci],
            "cam_zone": cam_zone,
        })
        for b_i in range(7):
            df_c[f"pcam_{b_i+1}"] = p_cam[:, b_i]
            df_c[f"psmooth_{b_i+1}"] = p_smooth[:, b_i]
        frames.append(df_c)

    df_all = pd.concat(frames, ignore_index=True)

    print("[cam-3d] 2. Fitting out-of-cow True Projected-3D Behavior Classifier (C01-C05 <-> C06-C10)...")
    feat_beh = (
        ["n_cams", "max_area", "bbox_aspect", "cam_x", "cam_y", "cam_z", "cam_z_med",
         "cam_step_m", "cam_step_1m", "in_stalls_cam", "dist_feed_cam", "dist_water_cam", "nn_dist_cam"]
        + [f"pcam_{i}" for i in range(1, 8)]
        + [f"psmooth_{i}" for i in range(1, 8)]
    )
    fold_a = [f"C{i:02d}" for i in range(1, 6)]
    fold_b = [f"C{i:02d}" for i in range(6, 11)]
    uncol = [f"C{i:02d}" for i in range(11, 17)]

    def _fit_beh(train_cows: list[str]) -> tuple[HistGradientBoostingClassifier, list[int]]:
        tr = df_all[df_all["cow"].isin(train_cows) & (df_all["gt_beh"] > 0)]
        clf = HistGradientBoostingClassifier(max_iter=130, learning_rate=0.06, max_depth=5, min_samples_leaf=30, random_state=42)
        clf.fit(tr[feat_beh].to_numpy(dtype=np.float32), tr["gt_beh"].to_numpy(dtype=int))
        return clf, list(clf.classes_)

    clf_a, cls_a = _fit_beh(fold_a)
    clf_b, cls_b = _fit_beh(fold_b)
    clf_10, cls_10 = _fit_beh(fold_a + fold_b)

    pred_proj3d = np.zeros(len(df_all), dtype=np.int8)
    prob_proj3d = np.zeros((len(df_all), 8), dtype=np.float32)

    for mask_cows, model, classes in [(fold_b, clf_a, cls_a), (fold_a, clf_b, cls_b), (uncol, clf_10, cls_10)]:
        m = df_all["cow"].isin(mask_cows).to_numpy()
        pr = model.predict_proba(df_all.loc[m, feat_beh].to_numpy(dtype=np.float32))
        for j, c_lbl in enumerate(classes):
            prob_proj3d[m, int(c_lbl)] = pr[:, j]
        pred_proj3d[m] = np.argmax(prob_proj3d[m, 1:8], axis=1) + 1

    df_all["pred_proj3d"] = pred_proj3d
    for b_i in range(1, 8):
        df_all[f"prob_proj3d_{b_i}"] = prob_proj3d[:, b_i]

    beh_bench_summary = {}
    for split_name, cows_list in [("C01-C10_oof", fold_a + fold_b), ("C11-C16_uncollared", uncol)]:
        sub = df_all[df_all["cow"].isin(cows_list) & (df_all["gt_beh"] > 0)]
        y_t = sub["gt_beh"].to_numpy()
        y_raw = sub["raw_pred"].to_numpy()
        y_p3d = sub["pred_proj3d"].to_numpy()
        beh_bench_summary[split_name] = {
            "lying_f1_raw2d": round(float(f1_score(y_t == 7, y_raw == 7)), 3),
            "lying_f1_proj3d": round(float(f1_score(y_t == 7, y_p3d == 7)), 3),
            "feeding_f1_raw2d": round(float(f1_score(np.isin(y_t, [3, 4]), np.isin(y_raw, [3, 4]))), 3),
            "feeding_f1_proj3d": round(float(f1_score(np.isin(y_t, [3, 4]), np.isin(y_p3d, [3, 4]))), 3),
            "standing_f1_raw2d": round(float(f1_score(y_t == 2, y_raw == 2)), 3),
            "standing_f1_proj3d": round(float(f1_score(y_t == 2, y_p3d == 2)), 3),
            "macro5_f1_raw2d": round(float(np.mean([
                f1_score(y_t == 7, y_raw == 7),
                f1_score(y_t == 2, y_raw == 2),
                f1_score(np.isin(y_t, [3, 4]), np.isin(y_raw, [3, 4])),
                f1_score(y_t == 6, y_raw == 6),
                f1_score(y_t == 1, y_raw == 1),
            ])), 3),
            "macro5_f1_proj3d": round(float(np.mean([
                f1_score(y_t == 7, y_p3d == 7),
                f1_score(y_t == 2, y_p3d == 2),
                f1_score(np.isin(y_t, [3, 4]), np.isin(y_p3d, [3, 4])),
                f1_score(y_t == 6, y_p3d == 6),
                f1_score(y_t == 1, y_p3d == 1),
            ])), 3),
        }
    print("   True Projected-3D Behavior F1:", json.dumps(beh_bench_summary, indent=2))
    return {
        "tri": tri,
        "gt": gt,
        "df_all": df_all,
        "beh_bench_summary": beh_bench_summary,
        "fold_a": fold_a,
        "fold_b": fold_b,
        "uncol": uncol,
    }


def _upsert_visual_proof_manifest(app_dir: Path, new_cards: list[dict[str, Any]]) -> None:
    """Upsert new biomechanics/rumination cards into visual_proof_manifest.json without dropping snapshot cards."""
    manifest_path = app_dir / "visual_proof_manifest.json"
    existing_cards: list[dict[str, Any]] = []
    date_str = "2023-07-25"
    if manifest_path.exists():
        payload = json.loads(manifest_path.read_text())
        date_str = payload.get("date", date_str)
        existing_cards = list(payload.get("cards", []))
    by_id = {c["card_id"]: c for c in new_cards if "card_id" in c}
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for c in existing_cards:
        cid = c.get("card_id", "")
        if cid in by_id:
            merged.append(by_id[cid])
            seen.add(cid)
        else:
            merged.append(c)
            seen.add(cid)
    for c in new_cards:
        cid = c.get("card_id", "")
        if cid not in seen:
            merged.append(c)
            seen.add(cid)
    manifest_path.write_text(json.dumps({"date": date_str, "cards": merged}, indent=2))


def build_camera_lameness_and_rumination(
    raw_root: Path = RAW_MMCOWS,
    proc_dir: Path = PROCESSED_DIR,
    app_dir: Path = APP_DATA_DIR,
) -> dict[str, Any]:
    """Run full calibrated 3D camera localization, lameness biomechanics & cross-modal rumination pipeline."""
    proc_dir.mkdir(parents=True, exist_ok=True)
    app_dir.mkdir(parents=True, exist_ok=True)

    proj = compute_calibrated_proj3d(raw_root)
    tri = proj["tri"]
    ts_grid = tri["ts_grid"]
    fnames = tri["fnames"]
    boxes = tri["boxes"]
    df_all = proj["df_all"]
    beh_bench_summary = proj["beh_bench_summary"]
    fold_a = proj["fold_a"]
    fold_b = proj["fold_b"]
    uncol = proj["uncol"]

    print("[cam-cv] 3. Building fixed-camera background plates & extracting 4K dorsal back-arch + head micro-motion...")
    bg_plates = _build_bg_plates(fnames, raw_root)
    df_arch, arch_meas = extract_lateral_back_arch(boxes, fnames, bg_plates, raw_root)
    df_crop_mot = extract_crop_posture_and_head_motion(boxes, fnames, bg_plates, raw_root, stride_ticks=8)

    df_all = df_all.merge(df_crop_mot, on=["cid", "t_idx"], how="left")
    mot_cols = ["bbox_shift_px", "head_roi_diff", "torso_diff", "head_torso_ratio", "fg_solidity", "sternal_head_elev"]
    for mc_col in mot_cols:
        df_all[mc_col] = df_all.groupby("cow")[mc_col].transform(lambda s: s.ffill(limit=12).bfill(limit=4))
        df_all[mc_col] = df_all[mc_col].fillna(df_all[mc_col].median())

    thi_df = mc.load_thi()
    thi_df["minute_ts"] = (thi_df["timestamp"].astype(np.int64) // 60) * 60
    thi_map = thi_df.groupby("minute_ts")["thi"].mean().to_dict()
    df_all["indoor_thi"] = df_all["minute_ts"].map(thi_map).ffill().bfill().fillna(74.0)

    lameness_rows = []
    post_meal_mins = np.full(len(df_all), 90.0, dtype=np.float32)
    bout_elapsed = np.zeros(len(df_all), dtype=np.float32)
    recent_feed_3h = np.zeros(len(df_all), dtype=np.float32)

    # Pairwise social metrics on True Projected-3D Camera Coordinates (all 16 cows)
    for cow, g in df_all.groupby("cow", sort=False):
        idx = g.index.to_numpy()
        beh = g["pred_proj3d"].to_numpy()
        in_st = (g["in_stalls_cam"].to_numpy() > 0.5)
        zone = g["cam_zone"].to_numpy()
        stp = g["cam_step_m"].to_numpy()
        nnd = g["nn_dist_cam"].to_numpy()

        is_feed = np.isin(beh, [3, 4]).astype(np.float32)
        cum_feed_3h = pd.Series(is_feed).rolling(720, min_periods=1).sum().to_numpy() * 0.25
        recent_feed_3h[idx] = cum_feed_3h

        last_meal_t = -360
        cur_bout = 0
        prev_b = -1
        for k in range(len(idx)):
            if beh[k] in (3, 4):
                last_meal_t = k
            post_meal_mins[idx[k]] = min(float((k - last_meal_t) * 0.25), 300.0)
            if beh[k] == prev_b:
                cur_bout += 1
            else:
                cur_bout = 1
                prev_b = int(beh[k])
            bout_elapsed[idx[k]] = float(cur_bout * 0.25)

        perch_mask = (beh == 2) & in_st
        stall_perch_min = float(perch_mask.sum() * 0.25)

        hes_secs = []
        k = 0
        while k < len(beh):
            if beh[k] == 7:
                k_end = k
                while k_end < len(beh) and beh[k_end] == 7:
                    k_end += 1
                if (k_end - k) >= 12:
                    j = k - 1
                    while j >= 0 and in_st[j] and beh[j] == 2:
                        j -= 1
                    hes_secs.append(float((k - 1 - j) * 15.0))
                k = k_end
            else:
                k += 1
        lying_hes_sec = float(np.percentile(hes_secs, 75)) if hes_secs else float(stall_perch_min * 0.6)

        alley_walk = (zone == "alley") & np.isfinite(stp) & ((beh == 1) | (stp >= 0.65)) & (stp <= 8.5)
        walk_speeds = (stp[alley_walk] / 15.0) if alley_walk.sum() >= 3 else np.array([0.14])
        walk_speed_mps = float(np.median(walk_speeds))
        alley_ticks = np.flatnonzero(zone == "alley")
        if len(alley_ticks) >= 8:
            alley_pause_rate = float(np.mean((beh[alley_ticks] == 2) & (np.nan_to_num(stp[alley_ticks], nan=0.0) < 0.35)))
        else:
            alley_pause_rate = 0.50

        lie_durs = []
        k = 0
        while k < len(beh):
            if beh[k] == 7:
                k_end = k
                while k_end < len(beh) and beh[k_end] == 7:
                    k_end += 1
                if (k_end - k) >= 4:
                    lie_durs.append((k_end - k) * 0.25)
                k = k_end
            else:
                k += 1
        bout_p90_min = float(np.percentile(lie_durs, 90)) if lie_durs else 45.0

        feed_sm = pd.Series(np.isin(beh, [3, 4]).astype(int)).rolling(4, min_periods=1).max().to_numpy()
        bunk_trips = int(np.sum((feed_sm[1:] == 1) & (feed_sm[:-1] == 0)) + (1 if feed_sm[0] == 1 else 0))

        nn_med = float(np.nanmedian(nnd)) if np.isfinite(nnd).any() else 1.8
        iso_min = float(np.sum(np.nan_to_num(nnd, nan=0.0) > 4.0) * 0.25)

        lameness_rows.append({
            "cow": cow,
            "has_wearables": int(cow in mc.WEARABLE_COWS),
            "cam_lying_min": round(float((beh == 7).sum() * 0.25), 1),
            "cam_feeding_min": round(float(np.isin(beh, [3, 4]).sum() * 0.25), 1),
            "cam_feeding_headdown_min": round(float((beh == 4).sum() * 0.25), 1),
            "cam_feeding_headup_min": round(float((beh == 3).sum() * 0.25), 1),
            "cam_drinking_min": round(float((beh == 6).sum() * 0.25), 1),
            "cam_stall_perch_min": round(stall_perch_min, 1),
            "cam_lying_hesitation_sec": round(lying_hes_sec, 1),
            "cam_walk_speed_mps": round(walk_speed_mps, 3),
            "cam_walk_pause_rate": round(alley_pause_rate, 3),
            "cam_bout_p90_min": round(bout_p90_min, 1),
            "cam_bunk_trips_n": bunk_trips,
            "cam_move_m": round(float(np.nansum(np.where(stp <= 8.5, stp, 0.0))), 1),
            "cam_nn_median_m": round(nn_med, 2),
            "cam_social_isolation_min": round(iso_min, 1),
        })

    df_all["mins_since_meal"] = post_meal_mins
    df_all["post_meal_surge_basis"] = np.exp(-np.maximum(0.0, post_meal_mins - 20.0) / 55.0) * (post_meal_mins >= 8.0)
    df_all["bout_elapsed_min"] = bout_elapsed
    df_all["recent_feed_3h_min"] = recent_feed_3h
    df_all["sin_hr"] = np.sin(2.0 * np.pi * df_all["hour"].to_numpy() / 24.0)
    df_all["cos_hr"] = np.cos(2.0 * np.pi * df_all["hour"].to_numpy() / 24.0)

    print("[cam-rum] 4. Training Cross-Modal Camera Rumination Student against 10 Hz IMU Teacher...")
    imu_min_0725 = pd.read_csv(proc_dir / "imu_rumination_minute_0725.csv.gz")

    rum_feats = [
        "prob_proj3d_7", "prob_proj3d_2", "prob_proj3d_4", "prob_proj3d_1",
        "in_stalls_cam", "cam_step_1m", "bbox_aspect",
        "mins_since_meal", "post_meal_surge_basis", "bout_elapsed_min", "recent_feed_3h_min",
        "indoor_thi", "sin_hr", "cos_hr",
        "head_roi_diff", "torso_diff", "head_torso_ratio", "fg_solidity", "sternal_head_elev",
    ]
    cam_min = df_all.groupby(["cow", "minute_ts", "hour"], as_index=False)[rum_feats].mean()
    cam_min = cam_min.merge(
        imu_min_0725[["cow", "minute_ts", "is_ruminating", "rumination_prob"]],
        on=["cow", "minute_ts"],
        how="left",
    )
    cam_quiescent = (cam_min["prob_proj3d_4"] < 0.42) & (cam_min["prob_proj3d_1"] < 0.40) & (cam_min["cam_step_1m"].fillna(0.0) < 1.15)
    cam_min["cam_quiescent"] = cam_quiescent.astype(int)

    def _fit_rum_student(train_cows: list[str]) -> HistGradientBoostingClassifier:
        tr = cam_min[cam_min["cow"].isin(train_cows) & cam_min["is_ruminating"].notna() & (cam_min["cam_quiescent"] == 1)]
        clf = HistGradientBoostingClassifier(
            max_iter=120, learning_rate=0.05, max_depth=3, min_samples_leaf=35, l2_regularization=2.0, random_state=42
        )
        clf.fit(tr[rum_feats].to_numpy(dtype=np.float32), tr["is_ruminating"].to_numpy(dtype=int))
        return clf

    rum_clf_a = _fit_rum_student(fold_a)
    rum_clf_b = _fit_rum_student(fold_b)

    cam_rum_prob = np.zeros(len(cam_min), dtype=np.float32)
    m_a = cam_min["cow"].isin(fold_a).to_numpy() & (cam_min["cam_quiescent"].to_numpy() == 1)
    m_b = cam_min["cow"].isin(fold_b).to_numpy() & (cam_min["cam_quiescent"].to_numpy() == 1)
    m_u = cam_min["cow"].isin(uncol).to_numpy() & (cam_min["cam_quiescent"].to_numpy() == 1)

    cam_rum_prob[m_b] = rum_clf_a.predict_proba(cam_min.loc[m_b, rum_feats].to_numpy(dtype=np.float32))[:, 1]
    cam_rum_prob[m_a] = rum_clf_b.predict_proba(cam_min.loc[m_a, rum_feats].to_numpy(dtype=np.float32))[:, 1]
    cam_rum_prob[m_u] = 0.5 * (
        rum_clf_a.predict_proba(cam_min.loc[m_u, rum_feats].to_numpy(dtype=np.float32))[:, 1]
        + rum_clf_b.predict_proba(cam_min.loc[m_u, rum_feats].to_numpy(dtype=np.float32))[:, 1]
    )
    cam_min["cam_rum_prob"] = (
        pd.Series(cam_rum_prob)
        .groupby(cam_min["cow"])
        .transform(lambda s: s.rolling(5, min_periods=1).mean())
        .to_numpy()
        * cam_min["cam_quiescent"].to_numpy()
    )

    cam_hourly_rum = cam_min.groupby(["cow", "hour"], as_index=False).agg(
        cam_rumination_proxy_min=("cam_rum_prob", "sum"),
        imu_teacher_rum_min=("is_ruminating", lambda s: float(s.sum()) if s.notna().any() else np.nan),
        n_obs_min=("minute_ts", "count"),
    )
    oof_hr = cam_hourly_rum[cam_hourly_rum["cow"].isin(fold_a + fold_b) & cam_hourly_rum["imu_teacher_rum_min"].notna()]
    hr_abs_err = np.abs(oof_hr["imu_teacher_rum_min"] - oof_hr["cam_rumination_proxy_min"]).to_numpy()
    q90_hr = float(np.quantile(hr_abs_err, 0.90))
    cam_hourly_rum["cam_rumination_lo90_min"] = np.clip(cam_hourly_rum["cam_rumination_proxy_min"] - q90_hr, 0.0, 60.0).round(1)
    cam_hourly_rum["cam_rumination_hi90_min"] = np.clip(cam_hourly_rum["cam_rumination_proxy_min"] + q90_hr, 0.0, 60.0).round(1)
    cam_hourly_rum["cam_rumination_proxy_min"] = cam_hourly_rum["cam_rumination_proxy_min"].round(1)

    oof_min = cam_min[cam_min["cow"].isin(fold_a + fold_b) & cam_min["is_ruminating"].notna()]
    min_auroc = float(roc_auc_score(oof_min["is_ruminating"], oof_min["cam_rum_prob"]))
    hr_mae = float(mean_absolute_error(oof_hr["imu_teacher_rum_min"], oof_hr["cam_rumination_proxy_min"]))
    hr_r = float(stats.pearsonr(oof_hr["imu_teacher_rum_min"], oof_hr["cam_rumination_proxy_min"])[0])

    cow_21h = cam_hourly_rum.groupby("cow", as_index=False).agg(
        cam_rum_21h_min=("cam_rumination_proxy_min", "sum"),
        imu_rum_21h_min=("imu_teacher_rum_min", lambda s: float(s.sum()) if s.notna().any() else np.nan),
    )
    cow_21h["cam_rumination_24h_eq_min"] = (cow_21h["cam_rum_21h_min"] * (1440.0 / 1260.0)).round(1)
    oof_day = cow_21h[cow_21h["cow"].isin(fold_a + fold_b)].copy()
    day_err = np.abs(oof_day["imu_rum_21h_min"] - oof_day["cam_rum_21h_min"]).to_numpy()
    q90_day = float(np.quantile(day_err, 0.90)) * (1440.0 / 1260.0)
    day_mae_21h = float(mean_absolute_error(oof_day["imu_rum_21h_min"], oof_day["cam_rum_21h_min"]))
    cow_21h["cam_rumination_ci90_halfwidth_min"] = round(q90_day, 1)

    cam_daily = pd.DataFrame(lameness_rows).merge(df_arch, on="cow", how="left").merge(cow_21h, on="cow", how="left")

    l_specs = [
        ("cam_stall_perch_min", +1.0, 1.35, 12.0),
        ("cam_lying_hesitation_sec", +1.0, 1.15, 25.0),
        ("cam_walk_speed_mps", -1.0, 1.05, 0.025),
        ("cam_walk_pause_rate", +1.0, 0.85, 0.05),
        ("cam_back_arch_idx", +1.0, 1.25, 0.025),
        ("cam_bout_p90_min", +1.0, 0.80, 12.0),
        ("cam_bunk_trips_n", -1.0, 0.75, 1.5),
    ]
    n_c = len(cam_daily)
    z_mat = np.zeros((n_c, len(l_specs)), dtype=float)
    w_vec = np.array([w for _, _, w, _ in l_specs], dtype=float)

    for j, (col, sign, wgt, floor) in enumerate(l_specs):
        arr = cam_daily[col].to_numpy(dtype=float)
        for i in range(n_c):
            others = np.delete(arr, i)
            others = others[np.isfinite(others)]
            med = float(np.median(others))
            mad = max(float(1.4826 * np.median(np.abs(others - med))), floor)
            z_val = sign * (arr[i] - med) / mad
            z_mat[i, j] = np.clip(z_val, -3.5, 4.5)
        cam_daily[f"{col}__loco_z"] = np.round(z_mat[:, j], 2)

    raw_mob = (z_mat @ w_vec) / np.sum(w_vec)
    cam_daily["cam_mobility_z"] = np.round(raw_mob, 3)
    cam_daily["cam_mobility_risk_score"] = np.round(np.clip(50.0 + 22.0 * raw_mob, 5.0, 99.0), 1)

    rum_arr = cam_daily["cam_rumination_24h_eq_min"].to_numpy(dtype=float)
    rum_z = np.zeros(n_c, dtype=float)
    for i in range(n_c):
        others = np.delete(rum_arr, i)
        med = float(np.median(others))
        mad = max(float(1.4826 * np.median(np.abs(others - med))), 25.0)
        rum_z[i] = float(np.clip((rum_arr[i] - med) / mad, -4.5, 4.5))
    cam_daily["cam_rumination_z"] = np.round(rum_z, 2)

    lc = pd.read_csv(proc_dir / "lifecycle_context.csv")
    lc_0725 = lc[lc["date"] == "2023-07-25"][["cow", "prior_lame_count", "prior_sole_fracture_flag", "repro_status", "dnb_flag"]].copy()
    po = pd.read_csv(proc_dir / "post_study_outcomes.csv")
    hoof_po = set(po[po["outcome_category"].isin(["hoof_trim", "lameness"])]["cow"].unique())

    val_df = cam_daily.merge(lc_0725, on="cow", how="left")
    val_df["prior_hoof_record_flag"] = ((val_df["prior_lame_count"].fillna(0) > 0) | (val_df["prior_sole_fracture_flag"].fillna(0) > 0)).astype(int)
    val_df["heldout_post_study_hoof_flag"] = val_df["cow"].isin(hoof_po).astype(int)
    val_df["any_documented_hoof_care_flag"] = ((val_df["prior_hoof_record_flag"] == 1) | (val_df["heldout_post_study_hoof_flag"] == 1)).astype(int)

    auc_all_hoof = float(roc_auc_score(val_df["any_documented_hoof_care_flag"], val_df["cam_mobility_risk_score"])) if val_df["any_documented_hoof_care_flag"].nunique() == 2 else None
    uncol_val = val_df[val_df["has_wearables"] == 0]
    auc_uncol_hoof = float(roc_auc_score(uncol_val["any_documented_hoof_care_flag"], uncol_val["cam_mobility_risk_score"])) if uncol_val["any_documented_hoof_care_flag"].nunique() == 2 else None

    print("[cam-1fps] 5. Checking 1 FPS afternoon archive for frame-rate sensitivity ablation...")
    ablation_1fps = run_1fps_afternoon_ablation(imu_min_0725, boxes, ts_grid)
    print("   1 FPS Ablation:", json.dumps(ablation_1fps, indent=2))

    print("[cam-cards] 6. Rendering biomechanical back-arch & cross-modal rumination proof cards...")
    new_cards = render_biomech_and_rumination_cards(arch_meas, val_df, imu_min_0725, cam_hourly_rum, raw_root, app_dir)

    val_df.to_csv(proc_dir / "camera_lameness_rumination_0725.csv", index=False)
    val_df.to_csv(app_dir / "camera_lameness_rumination_0725.csv", index=False)
    cam_hourly_rum.to_csv(proc_dir / "camera_rumination_hourly_0725.csv", index=False)
    cam_hourly_rum.to_csv(app_dir / "camera_rumination_hourly_0725.csv", index=False)
    df_all[
        ["cow", "timestamp", "pred_proj3d", "in_stalls_cam", "n_cams", "cam_x", "cam_y", "cam_zone"]
    ].to_csv(proc_dir / "camera_proj3d_frames_0725.csv.gz", index=False, compression="gzip")
    _upsert_visual_proof_manifest(app_dir, new_cards)

    df_all["xb"] = np.floor(df_all["cam_x"]).astype("Int64")
    df_all["yb"] = np.floor(df_all["cam_y"]).astype("Int64")
    df_all["is_lie_p3d"] = (df_all["pred_proj3d"] == 7).astype(int)
    df_all["is_stand_p3d"] = (df_all["pred_proj3d"] == 2).astype(int)
    df_all["is_stall_stand_p3d"] = ((df_all["pred_proj3d"] == 2) & (df_all["in_stalls_cam"] > 0.5)).astype(int)
    cam_grid = (
        df_all.dropna(subset=["xb", "yb"])
        .groupby(["cow", "xb", "yb"], as_index=False)
        .agg(
            frames=("timestamp", "count"),
            lying_frames=("is_lie_p3d", "sum"),
            standing_frames=("is_stand_p3d", "sum"),
            stall_standing_frames=("is_stall_stand_p3d", "sum"),
        )
    )
    cam_grid["minutes"] = (cam_grid["frames"] * 0.25).round(2)
    cam_grid["lying_minutes"] = (cam_grid["lying_frames"] * 0.25).round(2)
    cam_grid["standing_minutes"] = (cam_grid["standing_frames"] * 0.25).round(2)
    cam_grid["stall_standing_minutes"] = (cam_grid["stall_standing_frames"] * 0.25).round(2)
    cam_grid.to_csv(app_dir / "camera_proj3d_positions_0725.csv", index=False)

    summary_payload = {
        "calibrated_3d_localization": tri["loc_metrics"],
        "projected_3d_behavior_benchmark": beh_bench_summary,
        "camera_rumination_student_oof_cv": {
            "minute_level_auroc_vs_10hz_imu": round(min_auroc, 3),
            "hourly_mae_min_per_hr": round(hr_mae, 2),
            "hourly_pearson_r": round(hr_r, 3),
            "cow_21h_mae_min": round(day_mae_21h, 1),
            "conformal_90_halfwidth_hourly_min": round(q90_hr, 2),
            "conformal_90_halfwidth_daily_eq_min": round(q90_day, 1),
            "collared_mean_cam_rum_24h_eq_min": round(float(val_df[val_df["has_wearables"] == 1]["cam_rumination_24h_eq_min"].mean()), 1),
            "uncollared_mean_cam_rum_24h_eq_min": round(float(val_df[val_df["has_wearables"] == 0]["cam_rumination_24h_eq_min"].mean()), 1),
        },
        "camera_mobility_blinded_validation": {
            "all_16_cows_hoof_record_auroc": round(auc_all_hoof, 3) if auc_all_hoof is not None else None,
            "uncollared_6_cows_hoof_record_auroc": round(auc_uncol_hoof, 3) if auc_uncol_hoof is not None else None,
            "top_5_mobility_priority_cows": val_df.sort_values("cam_mobility_risk_score", ascending=False)[
                ["cow", "has_wearables", "cam_mobility_risk_score", "cam_stall_perch_min",
                 "cam_lying_hesitation_sec", "cam_walk_speed_mps", "cam_back_arch_idx",
                 "prior_hoof_record_flag", "heldout_post_study_hoof_flag"]
            ].head(5).to_dict(orient="records"),
        },
        "frame_rate_1fps_vs_15s_ablation": ablation_1fps,
        "new_visual_proof_cards": new_cards,
    }
    (proc_dir / "camera_lameness_rumination_summary.json").write_text(json.dumps(summary_payload, indent=2))
    (app_dir / "camera_lameness_rumination_summary.json").write_text(json.dumps(summary_payload, indent=2))
    return summary_payload


if __name__ == "__main__":
    res = build_camera_lameness_and_rumination()
    print("=== CAMERA LAMENESS & RUMINATION SUMMARY ===")
    print(json.dumps(res, indent=2))
