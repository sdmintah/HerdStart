#!/usr/bin/env python3
"""14-Day Multi-Camera Extractor & "Barn-Basket" Behavioral Routine Feature Builder.

Processes all 15 MMCows study dates (2023-07-21 to 2023-08-04) across all 16 cows (C01..C16)
using synchronized 4-camera sampling (every 240s = 15 sync 4-cam timestamps/hr = 60 imgs/hr),
YOLOv8 cow detection + EfficientNet-B0 7-class behavior + 16-class coat-ReID (lying & non-lying),
calibrated 4480x2800 3D multi-camera DLT triangulation & z-plane ray-casting, sequential 4-view
bipartite 3D cluster fusion, Hungarian cow-ID assignment with causal stationary-stall smoothing,
and cow-invariant "Barn-Basket" behavioral routine features.

STRICT FAIRNESS & ZERO-LEAKAGE:
- On 2023-07-25 (0725): uses heldout_fold(ts) from config_s2.json so every timestamp is evaluated
  ONLY by the detector + behavior + coat-ReID fold that NEVER trained on that time window.
- On all other 14 days (0721..0724, 0726..0804): uses the full 5-fold ensemble (fold=None).
- ZERO WEARABLES AT INFERENCE: UWB / IMU / CBT wearables are NEVER used during inference or ID
  assignment (only referenced post-hoc inside validate_0725 for ground-truth benchmarking).
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import multiprocessing as mp
import os
import shutil
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request
import warnings
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment

warnings.filterwarnings("ignore", category=UserWarning)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRATCH = (Path(__file__).resolve().parents[1] / "work")
PROC_DIR = SCRATCH / "processed"
APP_DATA_DIR = SCRATCH / "app_data"
MODELS_DIR = SCRATCH / "camera_models" / "trained_models" / "trained_models"
FRAMES_DIR = SCRATCH / "sampled_14d_frames"
SRC_DIR = Path(__file__).resolve().parent
DATA_ROOT = SRC_DIR.parent / "data" / "raw" / "mmcows"
PROJ_MAT_ROOT = SCRATCH / "camera_models" / "proj_mat" / "proj_mat"

# ---------------------------------------------------------------------------
# Calibrated Barn & Camera Constants (proj_mat_cam1..4.xml calibrated on 4480x2800)
# ---------------------------------------------------------------------------
CALIB_W, CALIB_H = 4480.0, 2800.0
PEN_X = (-8.79, 10.42)
PEN_Y = (-6.46, 5.33)
FEED_LOCK_Y = -6.46
# Visual 3D torso centers of feeding cows at headlocks lie in y in [-6.35, -5.35]
BUNK_TORSO_Y_MAX = -5.35
STALLS = {"x": (-4.0, 6.27), "y": (-2.375, 2.375)}
TROUGHS = [
    {"x": (9.82, 10.42), "y": (-0.9, 0.9)},
    {"x": (-9.09, -8.49), "y": (-0.9, 0.9)},
]
TROUGH_MARGIN_M = 0.75

TZ = "America/Chicago"
ALL_COWS = [f"C{i:02d}" for i in range(1, 17)]
WEARABLE_COWS = [f"C{i:02d}" for i in range(1, 11)]
UNCOLLARED_COWS = [f"C{i:02d}" for i in range(11, 17)]

SAMPLE_INTERVAL_S = 240  # 15 sync 4-camera timestamps/hr = 60 images/hr
SNAPS_PER_HOUR = 3600 // SAMPLE_INTERVAL_S  # 15
SNAPS_PER_DAY = 86400 // SAMPLE_INTERVAL_S  # 360
MIN_PER_SNAP = SAMPLE_INTERVAL_S / 60.0     # 4.0 min

HF_BASE = "https://huggingface.co/datasets/neis-lab/mmcows/resolve/main"
SSL_CTX = ssl.create_default_context()

# Folder lexicographic order used when training the 16-cow classifiers:
# '1','10','11','12','13','14','15','16','2','3','4','5','6','7','8','9'
ID_ORDER = [int(c) for c in sorted(str(i) for i in range(1, 17))]
TO_COW = np.argsort(ID_ORDER)  # maps model output column -> cow index 0..15 (C01..C16)

KIND_DIR = {
    "behaviour": "behavior_classifier",
    "standing": "non-lying_cow_classifier",
    "lying": "lying_cow_classifier",
}
NORM_KEY = {"behaviour": "behavior", "standing": "standing", "lying": "lying"}

STUDY_DATES = [
    f"2023-07-{d:02d}" for d in range(21, 32)
] + [
    f"2023-08-{d:02d}" for d in range(1, 5)
]
DATE_TO_MMDD = {d: d[5:7] + d[8:10] for d in STUDY_DATES}

BEH_WALKING = 1
BEH_STANDING = 2
BEH_FEEDING_UP = 3
BEH_FEEDING_DOWN = 4
BEH_LICKING = 5
BEH_DRINKING = 6
BEH_LYING = 7

_CONFIG_S2_CACHE: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Calibrated 3D Geometry Utilities
# ---------------------------------------------------------------------------

def load_proj_mats(date_mmdd: str) -> dict[int, np.ndarray]:
    """Load calibrated 3x4 OpenCV projection matrices mapping [X_cm, Y_cm, Z_cm, 1] -> [u, v, w]."""
    p_mats: dict[int, np.ndarray] = {}
    for c in range(1, 5):
        for xml_p in (
            PROJ_MAT_ROOT / date_mmdd / f"proj_mat_cam{c}.xml",
            DATA_ROOT / "visual_data" / "proj_mat" / date_mmdd / f"proj_mat_cam{c}.xml",
        ):
            if xml_p.exists():
                tree = ET.parse(xml_p)
                node = tree.find(".//projection_matrix/data") or tree.find(".//data")
                if node is not None and node.text:
                    p_mats[c] = np.fromstring(node.text, sep=" ").reshape(3, 4)
                    break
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


def _in_barn(xyz: np.ndarray, margin: float = 1.25) -> bool:
    return bool(
        (PEN_X[0] - margin <= xyz[0] <= PEN_X[1] + margin)
        and (PEN_Y[0] - margin <= xyz[1] <= PEN_Y[1] + margin)
        and (-0.25 <= xyz[2] <= 2.15)
    )


def assign_zone_scalar(x: float, y: float) -> str:
    """Assign 3D visual torso center (x, y) in meters to barn functional zone."""
    if y <= BUNK_TORSO_Y_MAX:
        return "bunk"
    for t in TROUGHS:
        if (t["x"][0] - TROUGH_MARGIN_M <= x <= t["x"][1] + TROUGH_MARGIN_M and
                t["y"][0] - TROUGH_MARGIN_M <= y <= t["y"][1] + TROUGH_MARGIN_M):
            return "trough"
    if STALLS["x"][0] - 0.15 <= x <= STALLS["x"][1] + 0.15 and STALLS["y"][0] - 0.20 <= y <= STALLS["y"][1] + 0.20:
        return "stalls"
    return "alley"


# ---------------------------------------------------------------------------
# Held-out fold & Batched CowVision (exact reference weights + preprocessing)
# ---------------------------------------------------------------------------

def heldout_fold(ts: int) -> str:
    """Return the model fold whose test partition covers this 2023-07-25 timestamp."""
    global _CONFIG_S2_CACHE
    if _CONFIG_S2_CACHE is None:
        _CONFIG_S2_CACHE = json.loads((MODELS_DIR / "config_s2.json").read_text())
    cfg = _CONFIG_S2_CACHE
    t = pd.Timestamp(ts, unit="s", tz="UTC").tz_convert(TZ).tz_localize(None)
    for grp in ("group_1", "group_2"):
        for part, (a, b) in cfg[grp].items():
            if pd.Timestamp(a) <= t < pd.Timestamp(b):
                return next(f for f, s in cfg["folds"].items() if s["test"] == [part])
    return "fold_1"


def _pad224(img: Image.Image) -> Image.Image:
    """Exact MMCows benchmark resize: aspect-preserving longest side 224 centered on black."""
    w, h = img.size
    r = 224.0 / max(w, h)
    nw, nh = max(1, int(w * r)), max(1, int(h * r))
    img_r = img.resize((nw, nh))
    out = Image.new("RGB", (224, 224))
    out.paste(img_r, ((224 - nw) // 2, (224 - nh) // 2))
    return out


class CowVision:
    """Batched 4-camera YOLOv8 + EfficientNet-B0 behavior & 16-cow coat-ReID."""
    FOLDS = ["fold_1", "fold_2", "fold_3", "fold_4", "fold_5"]

    def __init__(self, cpu_threads: int | None = None):
        import torch
        import torch.nn as nn
        from torchvision import models as tv_models
        from torchvision.transforms import functional as TF

        if cpu_threads is not None and not torch.cuda.is_available():
            torch.set_num_threads(cpu_threads)

        self._torch = torch
        self._nn = nn
        self._tv_models = tv_models
        self._TF = TF
        self.norm = json.loads((MODELS_DIR / "norm_params.json").read_text())
        self._det: dict[str, Any] = {}
        self._cls: dict[tuple[str, str], Any] = {}
        self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    def _detector(self, fold: str):
        if fold not in self._det:
            from ultralytics import YOLO
            self._det[fold] = YOLO(str(MODELS_DIR / "cow_detector" / f"yolov8_{fold}.pt"))
        return self._det[fold]

    def _classifier(self, kind: str, fold: str):
        key = (kind, fold)
        if key not in self._cls:
            torch = self._torch
            n = 7 if kind == "behaviour" else 16
            m = self._tv_models.efficientnet_b0(weights=None)
            m.classifier[1] = self._nn.Linear(m.classifier[1].in_features, n)
            sd = torch.load(
                MODELS_DIR / KIND_DIR[kind] / f"best_model_{fold}.pt",
                map_location="cpu",
                weights_only=False,
            )
            m.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()})
            m = m.eval().to(self.device)
            p = self.norm[NORM_KEY[kind]][fold]
            mean = torch.tensor(p["mean"], device=self.device).view(1, 3, 1, 1)
            std = torch.tensor(p["std_dev"], device=self.device).view(1, 3, 1, 1)
            self._cls[key] = (m, mean, std)
        return self._cls[key]

    def _probs(self, kind: str, x, folds: list[str]) -> np.ndarray:
        if len(x) == 0:
            n = 7 if kind == "behaviour" else 16
            return np.zeros((0, n), dtype=np.float32)
        torch = self._torch
        out = 0
        with torch.no_grad():
            for f in folds:
                m, mean, std = self._classifier(kind, f)
                out = out + torch.softmax(m((x - mean) / std), 1)
        return (out / len(folds)).cpu().numpy()

    def read_multicam(
        self,
        frames: dict[int, Image.Image],
        fold: str | None = None,
        conf: float = 0.25,
    ) -> dict[int, list[dict]]:
        """Run batched YOLOv8 + batched split EfficientNet across all available cameras at one timestamp."""
        if not frames:
            return {}
        torch = self._torch
        TF = self._TF

        cam_ids = sorted(frames.keys())
        imgs = [frames[c] for c in cam_ids]
        det = self._detector(fold or "fold_1")
        yolo_res = det.predict(imgs, imgsz=640, conf=conf, device=self.device, verbose=False)

        all_crops: list[Image.Image] = []
        meta: list[tuple[int, np.ndarray, float, int, int]] = []
        for cid, img, r in zip(cam_ids, imgs, yolo_res):
            W, H = img.size
            xyxy = r.boxes.xyxy.cpu().numpy()
            dconf = r.boxes.conf.cpu().numpy()
            for i in range(len(xyxy)):
                box_px = xyxy[i]
                x0, y0, x1, y1 = (
                    max(0, int(box_px[0])),
                    max(0, int(box_px[1])),
                    min(W, int(box_px[2])),
                    min(H, int(box_px[3])),
                )
                if x1 <= x0 or y1 <= y0:
                    continue
                all_crops.append(_pad224(img.crop((x0, y0, x1, y1))))
                meta.append((cid, box_px, float(dconf[i]), W, H))

        per_cam: dict[int, list[dict]] = {cid: [] for cid in cam_ids}
        if not all_crops:
            return per_cam

        folds = [fold] if fold else self.FOLDS
        x_all = torch.stack([TF.to_tensor(c) for c in all_crops]).to(self.device)
        beh_all = self._probs("behaviour", x_all, folds)
        lying_mask = beh_all.argmax(1) == 6  # class index 6 -> behavior 7 (lying)

        idp_raw = np.zeros((len(all_crops), 16), dtype=np.float32)
        if lying_mask.any():
            idp_raw[lying_mask] = self._probs("lying", x_all[lying_mask], folds)
        if (~lying_mask).any():
            idp_raw[~lying_mask] = self._probs("standing", x_all[~lying_mask], folds)
        id_all = idp_raw[:, TO_COW]

        for idx, (cid, box_px, dc, W, H) in enumerate(meta):
            b = beh_all[idx]
            p = id_all[idx]
            per_cam[cid].append({
                "box": [
                    float(box_px[0] / W),
                    float(box_px[1] / H),
                    float(box_px[2] / W),
                    float(box_px[3] / H),
                ],
                "det": dc,
                "behaviour": int(b.argmax()) + 1,
                "beh_conf": float(b.max()),
                "beh_p": b.astype(np.float64),
                "cow": int(p.argmax()) + 1,
                "id_conf": float(p.max()),
                "id_p": p.astype(np.float64),
            })
        return per_cam


# ---------------------------------------------------------------------------
# Multi-Camera Calibrated 3D Bipartite Cluster Fusion & Hungarian Cow Tracking
# ---------------------------------------------------------------------------

def _refit_cluster_3d(members: dict[int, dict], p_mats: dict[int, np.ndarray]) -> tuple[np.ndarray, str]:
    """Compute calibrated 3D position for a cluster of 1..4 camera observations."""
    m_list = list(members.values())
    if len(m_list) == 1:
        return m_list[0]["xyz_rc"], "raycast_single"

    obs = [(m["cam_id"], m["u"], m["v"], m["weight"]) for m in m_list]
    cand = _triangulate_dlt(obs, p_mats)
    errs = [np.hypot(*np.subtract(_project_px(p_mats[c], cand), (u, v))) for c, u, v, _ in obs]
    if _in_barn(cand, margin=1.35) and max(errs) <= 145.0:
        return cand, "dlt"

    # RANSAC 2-view subset search when >= 3 cameras have an outlier view
    if len(obs) >= 3:
        best_score: tuple[int, float] = (0, -1e9)
        best_xyz: np.ndarray | None = None
        for i in range(len(obs)):
            for j in range(i + 1, len(obs)):
                sub_xyz = _triangulate_dlt([obs[i], obs[j]], p_mats)
                if not _in_barn(sub_xyz, margin=1.35):
                    continue
                inliers = [
                    o for o in obs
                    if np.hypot(*np.subtract(_project_px(p_mats[o[0]], sub_xyz), (o[1], o[2]))) <= 145.0
                ]
                if len(inliers) >= 2:
                    refit = _triangulate_dlt(inliers, p_mats)
                    mean_err = float(np.mean([
                        np.hypot(*np.subtract(_project_px(p_mats[o[0]], refit), (o[1], o[2])))
                        for o in inliers
                    ]))
                    cand_score = (len(inliers), -mean_err)
                    if cand_score > best_score:
                        best_score = cand_score
                        best_xyz = refit
        if best_xyz is not None:
            return best_xyz, "dlt"

    # Fallback: weight-averaged raycast
    ws = np.array([m["weight"] for m in m_list], dtype=np.float64)
    xyzs = np.stack([m["xyz_rc"] for m in m_list], axis=0)
    return np.average(xyzs, axis=0, weights=ws), "raycast_multi"


def fuse_multiview_to_3d(
    per_cam_dets: dict[int, list[dict]],
    p_mats: dict[int, np.ndarray],
) -> list[dict]:
    """Fuse detections across cameras 1..4 via calibrated 4480x2800 1-to-1 cross-camera matching."""
    cam_prepped: dict[int, list[dict]] = {}
    for cam_id in sorted(per_cam_dets.keys()):
        if cam_id not in p_mats:
            continue
        items = []
        for d in per_cam_dets[cam_id]:
            box = d["box"]
            bw = max(float(box[2] - box[0]), 1e-4)
            bh = max(float(box[3] - box[1]), 1e-4)
            cx_norm = 0.5 * float(box[0] + box[2])
            cy_norm = 0.5 * float(box[1] + box[3])
            u = cx_norm * CALIB_W
            v = cy_norm * CALIB_H
            beh = int(d["behaviour"])
            # Empirical visual torso heights from MMCows 0725 3D visual_location:
            # lying z_med = 0.55m, standing/feeding z_med = 0.83m
            z_est = 0.55 if beh == BEH_LYING else 0.83
            try:
                xyz_rc = _raycast_plane_z(cam_id, u, v, z_est, p_mats)
            except Exception:
                continue
            if not _in_barn(xyz_rc, margin=1.55):
                continue
            area = bw * bh
            weight = float(np.sqrt(area) * max(float(d["det"]), 0.15))
            items.append({
                "cam_id": cam_id,
                "u": u,
                "v": v,
                "xyz_rc": xyz_rc,
                "weight": weight,
                "det": float(d["det"]),
                "id_p": np.asarray(d["id_p"], dtype=np.float64),
                "beh_p": np.asarray(d["beh_p"], dtype=np.float64),
                "w_px": bw * CALIB_W,
                "h_px": bh * CALIB_H,
            })
        if items:
            cam_prepped[cam_id] = items

    if not cam_prepped:
        return []

    ordered_cams = sorted(cam_prepped.keys(), key=lambda c: len(cam_prepped[c]), reverse=True)
    clusters: list[dict[str, Any]] = []

    for c_id in ordered_cams:
        dets_c = cam_prepped[c_id]
        if not clusters:
            for item in dets_c:
                clusters.append({
                    "members": {c_id: item},
                    "xyz": item["xyz_rc"],
                    "loc_mode": "raycast_single",
                    "id_p": item["id_p"].copy(),
                    "beh_p": item["beh_p"].copy(),
                })
            continue

        n_cl = len(clusters)
        n_dc = len(dets_c)
        MAX_ACCEPT_COST = 1.45
        cost = np.full((n_cl, n_dc + n_cl), 1e6, dtype=np.float64)
        for ci in range(n_cl):
            cost[ci, n_dc + ci] = MAX_ACCEPT_COST

        for ci, cl in enumerate(clusters):
            cl_obs = [(m["cam_id"], m["u"], m["v"], m["weight"]) for m in cl["members"].values()]
            for dj, item in enumerate(dets_c):
                d_rc = float(np.hypot(cl["xyz"][0] - item["xyz_rc"][0], cl["xyz"][1] - item["xyz_rc"][1]))
                if d_rc > 2.25:
                    continue
                cand_obs = cl_obs + [(c_id, item["u"], item["v"], item["weight"])]
                cand_xyz = _triangulate_dlt(cand_obs, p_mats)
                reproj_errs = [
                    np.hypot(*np.subtract(_project_px(p_mats[oc], cand_xyz), (ou, ov)))
                    for oc, ou, ov, _ in cand_obs
                ]
                max_reproj = float(max(reproj_errs))
                dlt_ok = _in_barn(cand_xyz, margin=1.35) and max_reproj <= 150.0
                rc_ok = d_rc <= 1.20 and max_reproj <= 220.0
                if not (dlt_ok or rc_ok):
                    continue

                id_sim = float(np.dot(cl["id_p"], item["id_p"]))
                beh_sim = float(np.dot(cl["beh_p"], item["beh_p"]))
                geom_dist = 0.55 * d_rc + 0.45 * (max_reproj / 120.0) if dlt_ok else d_rc + 0.35
                cost[ci, dj] = geom_dist - 0.65 * id_sim - 0.20 * beh_sim

        r_ind, c_ind = linear_sum_assignment(cost)
        matched_dc = set()
        for ci, dj in zip(r_ind, c_ind):
            if dj < n_dc and cost[ci, dj] < MAX_ACCEPT_COST:
                matched_dc.add(dj)
                cl = clusters[ci]
                cl["members"][c_id] = dets_c[dj]
                cl["xyz"], cl["loc_mode"] = _refit_cluster_3d(cl["members"], p_mats)
                ws = np.array([m["weight"] for m in cl["members"].values()], dtype=np.float64)
                ws = ws / ws.sum()
                cl["id_p"] = np.sum([w * m["id_p"] for w, m in zip(ws, cl["members"].values())], axis=0)
                cl["beh_p"] = np.sum([w * m["beh_p"] for w, m in zip(ws, cl["members"].values())], axis=0)

        for dj, item in enumerate(dets_c):
            if dj not in matched_dc:
                clusters.append({
                    "members": {c_id: item},
                    "xyz": item["xyz_rc"],
                    "loc_mode": "raycast_single",
                    "id_p": item["id_p"].copy(),
                    "beh_p": item["beh_p"].copy(),
                })

    fused: list[dict] = []
    for cl in clusters:
        m_list = list(cl["members"].values())
        ws = np.array([m["weight"] for m in m_list], dtype=np.float64)
        ws_norm = ws / ws.sum()

        p_lin = np.sum([w * m["id_p"] for w, m in zip(ws_norm, m_list)], axis=0)
        if len(m_list) >= 2:
            log_p = np.sum([w * np.log(np.clip(m["id_p"], 1e-3, 1.0)) for w, m in zip(ws_norm, m_list)], axis=0)
            log_p -= np.max(log_p)
            p_geo = np.exp(log_p)
            p_geo /= np.sum(p_geo)
            id_p_fused = 0.55 * p_lin + 0.45 * p_geo
        else:
            id_p_fused = p_lin

        beh_p_fused = np.sum([w * m["beh_p"] for w, m in zip(ws_norm, m_list)], axis=0)
        xyz = cl["xyz"]
        zone = assign_zone_scalar(float(xyz[0]), float(xyz[1]))

        if zone == "bunk" and xyz[1] <= -5.55 and beh_p_fused[6] > 0.25:
            beh_p_fused = beh_p_fused.copy()
            beh_p_fused[6] *= 0.15
            s_bp = beh_p_fused.sum()
            if s_bp > 0:
                beh_p_fused /= s_bp

        beh_vote = int(np.argmax(beh_p_fused)) + 1
        aspects = [m["w_px"] / max(m["h_px"], 1.0) for m in m_list]
        inv_aspects = [m["h_px"] / max(m["w_px"], 1.0) for m in m_list]

        fused.append({
            "xyz": xyz,
            "x": float(xyz[0]),
            "y": float(xyz[1]),
            "z": float(xyz[2]),
            "zone": zone,
            "id_p": id_p_fused,
            "beh_p": beh_p_fused,
            "beh_cls": beh_vote,
            "conf": float(np.mean([m["det"] for m in m_list])),
            "n_cams": len(m_list),
            "loc_mode": cl["loc_mode"],
            "aspect_mean": float(np.average(aspects, weights=ws_norm)),
            "inv_aspect_mean": float(np.average(inv_aspects, weights=ws_norm)),
            "total_weight": float(ws.sum()),
        })

    if len(fused) > 22:
        fused.sort(key=lambda d: (d["n_cams"] >= 2, d["total_weight"]), reverse=True)
        fused = fused[:22]
    return fused


def hungarian_assign_cows(
    fused_dets: list[dict],
    ts: float,
    n_cows: int = 16,
    prev_positions: np.ndarray | None = None,
    prev_times: np.ndarray | None = None,
    stationary_prior: np.ndarray | None = None,
    stationary_times: np.ndarray | None = None,
) -> list[dict | None]:
    """1-to-1 Hungarian assignment with causal stall prior AND dummy unmatched gating."""
    if not fused_dets:
        return [None] * n_cows

    n_det = len(fused_dets)
    UNASSIGNED_COST = -0.035
    cost = np.full((n_cows, n_det + n_cows), 1e6, dtype=np.float64)
    for ci in range(n_cows):
        cost[ci, n_det + ci] = UNASSIGNED_COST

    for di, det in enumerate(fused_dets):
        id_p = det["id_p"]
        view_boost = 1.15 if det["n_cams"] >= 2 else 1.0
        cost[:, di] = -view_boost * id_p

        for ci in range(n_cows):
            if (prev_positions is not None and prev_times is not None
                    and not np.isnan(prev_positions[ci, 0])
                    and (ts - prev_times[ci]) <= 480.0):
                dist = float(np.hypot(det["x"] - prev_positions[ci, 0], det["y"] - prev_positions[ci, 1]))
                if dist <= 3.5:
                    cost[ci, di] -= 0.18 * np.exp(-dist / 1.5)
                elif dist > 7.5 and id_p[ci] < 0.08 and (ts - prev_times[ci]) <= 240.0:
                    cost[ci, di] += 0.25

            if (stationary_prior is not None and stationary_times is not None
                    and det["beh_cls"] == BEH_LYING and det["zone"] == "stalls"
                    and not np.isnan(stationary_prior[ci, 0])
                    and (ts - stationary_times[ci]) <= 900.0):
                s_dist = float(np.hypot(det["x"] - stationary_prior[ci, 0], det["y"] - stationary_prior[ci, 1]))
                if s_dist < 0.80:
                    cost[ci, di] -= 0.40

    row_ind, col_ind = linear_sum_assignment(cost)
    assigned: list[dict | None] = [None] * n_cows
    for ci, di in zip(row_ind, col_ind):
        if di < n_det and cost[ci, di] < UNASSIGNED_COST:
            det = fused_dets[di]
            assigned[ci] = {
                **det,
                "cow_idx": ci,
                "cow": f"C{ci + 1:02d}",
                "cam_id_conf": float(det["id_p"][ci]),
            }
    return assigned


def apply_causal_smoothing(
    raw_assignments: list[list[dict | None]],
    timestamps: list[float],
    active_flags: list[bool],
    n_cows: int = 16,
) -> list[list[dict | None]]:
    """Causal <=15-min (900s) occlusion fill & stationary-stall coat-ID confidence smoothing."""
    smoothed = [row[:] for row in raw_assignments]
    n_ts = len(timestamps)
    SMOOTH_WINDOW_S = 900.0

    for ci in range(n_cows):
        for ti in range(1, n_ts):
            if not active_flags[ti]:
                continue
            curr = raw_assignments[ti][ci]
            if curr is None:
                for tj in range(ti - 1, -1, -1):
                    if timestamps[ti] - timestamps[tj] > SMOOTH_WINDOW_S:
                        break
                    prev_raw = raw_assignments[tj][ci]
                    if prev_raw is not None:
                        smoothed[ti][ci] = {**prev_raw, "loc_mode": "smoothed"}
                        break
            elif curr["beh_cls"] == BEH_LYING and curr["zone"] == "stalls":
                confs = [curr["cam_id_conf"]]
                for tj in range(ti - 1, -1, -1):
                    if timestamps[ti] - timestamps[tj] > SMOOTH_WINDOW_S:
                        break
                    prev_raw = raw_assignments[tj][ci]
                    if (prev_raw is not None and prev_raw["beh_cls"] == BEH_LYING
                            and prev_raw["zone"] == "stalls"):
                        if np.hypot(curr["x"] - prev_raw["x"], curr["y"] - prev_raw["y"]) < 0.80:
                            confs.append(prev_raw["cam_id_conf"])
                if len(confs) > 1:
                    w_arr = np.asarray(confs, dtype=np.float64)
                    smoothed[ti][ci] = {
                        **curr,
                        "cam_id_conf": float(np.sum(w_arr * w_arr) / max(np.sum(w_arr), 1e-6)),
                    }
    return smoothed


# ---------------------------------------------------------------------------
# HTTP Range Streaming & Frame Loading
# ---------------------------------------------------------------------------

class HttpRangeFile(io.RawIOBase):
    def __init__(self, url: str, block: int = 1 << 16):
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, context=SSL_CTX, timeout=30) as r:
            self.url = r.url
            self.size = int(r.headers["Content-Length"])
        self.pos = 0
        self.block = block
        self.cache: dict[int, bytes] = {}

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        if whence == 0: self.pos = off
        elif whence == 1: self.pos += off
        elif whence == 2: self.pos = self.size + off
        return self.pos

    def _get(self, start: int, end: int, tries: int = 6) -> bytes:
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end - 1}"})
        for i in range(tries):
            try:
                with urllib.request.urlopen(req, context=SSL_CTX, timeout=60) as r:
                    return r.read()
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                if i == tries - 1:
                    raise
                time.sleep(2 ** i)
        return b""

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if n == 0:
            return b""
        if n <= self.block:
            out = b""
            while len(out) < n:
                bi = (self.pos + len(out)) // self.block
                if bi not in self.cache:
                    if len(self.cache) > 512:
                        self.cache.clear()
                    s = bi * self.block
                    self.cache[bi] = self._get(s, min(s + self.block, self.size))
                off = (self.pos + len(out)) - bi * self.block
                out += self.cache[bi][off:off + n - len(out)]
        else:
            out = self._get(self.pos, self.pos + n)
        self.pos += len(out)
        return out

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def get_sample_timestamps(date_str: str) -> list[int]:
    start = int(pd.Timestamp(date_str, tz=TZ).timestamp())
    return list(range(start, start + 86400, SAMPLE_INTERVAL_S))


def load_frames_for_ts(date_mmdd: str, ts: int, avail_by_cam: dict[int, np.ndarray]) -> dict[int, Image.Image]:
    """Load synchronized 4-camera JPEGs at ts (or nearest cached frame within <=30s)."""
    frames: dict[int, Image.Image] = {}
    base = FRAMES_DIR / date_mmdd
    for cam_id in range(1, 5):
        p = base / f"{ts}_cam{cam_id}.jpg"
        if not p.exists():
            arr = avail_by_cam.get(cam_id)
            if arr is not None and len(arr) > 0:
                idx = int(np.searchsorted(arr, ts))
                best_t = None
                best_d = 999999
                for cand_i in (idx - 1, idx):
                    if 0 <= cand_i < len(arr):
                        d = abs(int(arr[cand_i]) - ts)
                        if d < best_d:
                            best_d = d
                            best_t = int(arr[cand_i])
                if best_t is not None and best_d <= 30:
                    p = base / f"{best_t}_cam{cam_id}.jpg"
        if p.exists():
            try:
                frames[cam_id] = Image.open(p).convert("RGB")
            except Exception:
                pass
    return frames


def prefetch_date_frames(date_mmdd: str, sample_ts: list[int], workers: int = 12) -> None:
    """Stream any missing 240s-grid frames from HuggingFace zip."""
    out_dir = FRAMES_DIR / date_mmdd
    out_dir.mkdir(parents=True, exist_ok=True)

    existing = {int(f.stem.split("_")[0]) for f in out_dir.glob("*_cam1.jpg") if f.stem.split("_")[0].isdigit()}
    min_expected = 100 if date_mmdd == "0804" else (165 if date_mmdd == "0721" else 340)
    exact_hits = sum(1 for t in sample_ts if t in existing)
    if exact_hits >= min_expected:
        log.info(f"  {date_mmdd}: {exact_hits}/{len(sample_ts)} grid timestamps already cached on scratch")
        return

    needed_ts = [t for t in sample_ts if t not in existing]
    log.info(f"  {date_mmdd}: prefetching {len(needed_ts)} missing timestamps from HuggingFace...")
    try:
        url = f"{HF_BASE}/uwb_synced_images/{date_mmdd}.zip"
        hrf = HttpRangeFile(url)
        zf = zipfile.ZipFile(io.BufferedReader(hrf, buffer_size=1 << 16))
        cam_ts_map: dict[int, dict[int, str]] = {c: {} for c in range(1, 5)}
        for name in zf.namelist():
            if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            parts = Path(name).stem.split("_")
            if not parts or not parts[0].isdigit():
                continue
            ts_val = int(parts[0])
            for c in range(1, 5):
                if f"cam_{c}" in name or f"cam{c}" in name:
                    cam_ts_map[c][ts_val] = name
                    break

        to_fetch: list[tuple[int, int, str]] = []
        for ts in needed_ts:
            for c in range(1, 5):
                if ts in cam_ts_map[c]:
                    to_fetch.append((ts, c, cam_ts_map[c][ts]))
                elif cam_ts_map[c]:
                    best = min(cam_ts_map[c].keys(), key=lambda x: abs(x - ts))
                    if abs(best - ts) <= 15:
                        to_fetch.append((ts, c, cam_ts_map[c][best]))

        local = threading.local()

        def fetch_one(item: tuple[int, int, str]):
            ts_i, cam_i, zname = item
            if not hasattr(local, "z"):
                local.hrf = HttpRangeFile(url)
                local.z = zipfile.ZipFile(io.BufferedReader(local.hrf, buffer_size=1 << 16))
            return ts_i, cam_i, local.z.read(zname)

        saved = 0
        with ThreadPoolExecutor(max_workers=min(workers, max(1, len(to_fetch)))) as ex:
            futs = [ex.submit(fetch_one, it) for it in to_fetch]
            for fut in as_completed(futs):
                try:
                    ts_i, cam_i, data = fut.result()
                    if data:
                        (out_dir / f"{ts_i}_cam{cam_i}.jpg").write_bytes(data)
                        saved += 1
                except Exception:
                    pass
        log.info(f"  {date_mmdd}: saved {saved}/{len(to_fetch)} frames")
    except Exception as e:
        log.warning(f"  {date_mmdd}: prefetch warning: {e}")


# ---------------------------------------------------------------------------
# Parallel Multi-Process Timestamp Vision Worker
# ---------------------------------------------------------------------------

def _vision_chunk_worker(args_tuple: tuple) -> dict[int, dict[int, list[dict]]]:
    worker_id, ts_chunk, date_mmdd, is_0725, cpu_threads, avail_by_cam = args_tuple
    os.environ["OMP_NUM_THREADS"] = str(cpu_threads)
    os.environ["MKL_NUM_THREADS"] = str(cpu_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(cpu_threads)
    vision = CowVision(cpu_threads=cpu_threads)
    out: dict[int, dict[int, list[dict]]] = {}
    t0 = time.time()
    for idx, ts in enumerate(ts_chunk):
        frames = load_frames_for_ts(date_mmdd, ts, avail_by_cam)
        if not frames:
            continue
        fold = heldout_fold(ts) if is_0725 else None
        out[ts] = vision.read_multicam(frames, fold=fold, conf=0.25)
        if (idx + 1) % 30 == 0:
            elapsed = time.time() - t0
            log.info(f"    [{date_mmdd} w{worker_id}] {idx + 1}/{len(ts_chunk)} active timestamps ({elapsed:.1f}s)")
    return out


def process_date(
    date_str: str,
    p_mats: dict[int, np.ndarray],
    is_0725: bool = False,
    n_workers: int = 4,
    threads_per_worker: int = 8,
) -> list[dict]:
    """Process one study date with parallel batched vision + sequential 3D tracking."""
    date_mmdd = DATE_TO_MMDD[date_str]
    sample_ts = get_sample_timestamps(date_str)
    prefetch_date_frames(date_mmdd, sample_ts, workers=12)

    base = FRAMES_DIR / date_mmdd
    avail_by_cam: dict[int, np.ndarray] = {}
    for c in range(1, 5):
        ts_vals = sorted(
            int(f.stem.split("_")[0])
            for f in base.glob(f"*_cam{c}.jpg")
            if f.stem.split("_")[0].isdigit()
        )
        avail_by_cam[c] = np.asarray(ts_vals, dtype=np.int64)

    active_ts: list[int] = []
    active_set: set[int] = set()
    for ts in sample_ts:
        has_any = False
        for c in range(1, 5):
            arr = avail_by_cam[c]
            if len(arr) > 0:
                idx = int(np.searchsorted(arr, ts))
                for cand_i in (idx - 1, idx):
                    if 0 <= cand_i < len(arr) and abs(int(arr[cand_i]) - ts) <= 30:
                        has_any = True
                        break
            if has_any:
                break
        if has_any:
            active_ts.append(ts)
            active_set.add(ts)

    log.info(f"  {date_str}: {len(active_ts)}/{len(sample_ts)} active camera timestamps (workers={n_workers})")

    dets_by_ts: dict[int, dict[int, list[dict]]] = {}
    if active_ts:
        import torch
        if torch.cuda.is_available() or n_workers <= 1:
            dets_by_ts = _vision_chunk_worker((0, active_ts, date_mmdd, is_0725, threads_per_worker, avail_by_cam))
        else:
            chunks = [active_ts[w::n_workers] for w in range(n_workers) if active_ts[w::n_workers]]
            ctx = mp.get_context("spawn")
            worker_args = [
                (w, ch, date_mmdd, is_0725, threads_per_worker, avail_by_cam)
                for w, ch in enumerate(chunks)
            ]
            with ctx.Pool(processes=len(chunks)) as pool:
                for part_dict in pool.map(_vision_chunk_worker, worker_args):
                    dets_by_ts.update(part_dict)

    raw_assignments: list[list[dict | None]] = []
    active_flags: list[bool] = []
    prev_positions = np.full((16, 2), np.nan, dtype=np.float64)
    prev_times = np.full(16, -np.inf, dtype=np.float64)
    stationary_stall_pos = np.full((16, 2), np.nan, dtype=np.float64)
    stationary_stall_times = np.full(16, -np.inf, dtype=np.float64)

    for ts in sample_ts:
        is_act = ts in active_set
        active_flags.append(is_act)
        per_cam = dets_by_ts.get(ts)
        if not is_act or not per_cam:
            raw_assignments.append([None] * 16)
            continue

        fused = fuse_multiview_to_3d(per_cam, p_mats)
        assigned = hungarian_assign_cows(
            fused,
            ts=float(ts),
            n_cows=16,
            prev_positions=prev_positions,
            prev_times=prev_times,
            stationary_prior=stationary_stall_pos,
            stationary_times=stationary_stall_times,
        )
        raw_assignments.append(assigned)

        for ci, a in enumerate(assigned):
            if a is not None:
                prev_positions[ci] = [a["x"], a["y"]]
                prev_times[ci] = float(ts)
                if a["beh_cls"] == BEH_LYING and a["zone"] == "stalls":
                    if (np.isnan(stationary_stall_pos[ci, 0])
                            or (ts - stationary_stall_times[ci]) > 900.0
                            or np.hypot(a["x"] - stationary_stall_pos[ci, 0], a["y"] - stationary_stall_pos[ci, 1]) > 0.80):
                        stationary_stall_pos[ci] = [a["x"], a["y"]]
                    else:
                        stationary_stall_pos[ci] = 0.7 * stationary_stall_pos[ci] + 0.3 * np.array([a["x"], a["y"]])
                    stationary_stall_times[ci] = float(ts)

    smoothed = apply_causal_smoothing(raw_assignments, [float(t) for t in sample_ts], active_flags, n_cows=16)

    records: list[dict] = []
    for ts, is_act, assigned_row in zip(sample_ts, active_flags, smoothed):
        dt_local = pd.Timestamp(ts, unit="s", tz="UTC").tz_convert(TZ)
        hr = int(dt_local.hour)
        for ci, a in enumerate(assigned_row):
            cow = f"C{ci + 1:02d}"
            if a is not None:
                beh_p = a["beh_p"]
                records.append({
                    "date": date_str,
                    "ts": float(ts),
                    "dt_local": str(dt_local),
                    "hour": hr,
                    "cam_active": bool(is_act),
                    "cow": cow,
                    "x": round(float(a["x"]), 4),
                    "y": round(float(a["y"]), 4),
                    "z": round(float(a.get("z", np.nan)), 4),
                    "zone": str(a["zone"]),
                    "beh_cls": int(a["beh_cls"]),
                    "beh_p_lying": round(float(beh_p[6]), 5),
                    "beh_p_standing": round(float(beh_p[1]), 5),
                    "beh_p_feeding": round(float(beh_p[2] + beh_p[3]), 5),
                    "beh_p_head_down": round(float(beh_p[3]), 5),
                    "beh_p_walking": round(float(beh_p[0]), 5),
                    "beh_p_licking": round(float(beh_p[4]), 5),
                    "beh_p_drinking": round(float(beh_p[5]), 5),
                    "conf": round(float(a["conf"]), 4),
                    "cam_id_conf": round(float(a["cam_id_conf"]), 5),
                    "n_cams": int(a["n_cams"]),
                    "loc_mode": str(a["loc_mode"]),
                    "aspect_mean": round(float(a["aspect_mean"]), 4),
                    "inv_aspect_mean": round(float(a.get("inv_aspect_mean", 1.0 / max(a["aspect_mean"], 0.1))), 4),
                })
            else:
                records.append({
                    "date": date_str,
                    "ts": float(ts),
                    "dt_local": str(dt_local),
                    "hour": hr,
                    "cam_active": bool(is_act),
                    "cow": cow,
                    "x": np.nan,
                    "y": np.nan,
                    "z": np.nan,
                    "zone": "missing" if is_act else "inactive",
                    "beh_cls": 0,
                    "beh_p_lying": 0.0,
                    "beh_p_standing": 0.0,
                    "beh_p_feeding": 0.0,
                    "beh_p_head_down": 0.0,
                    "beh_p_walking": 0.0,
                    "beh_p_licking": 0.0,
                    "beh_p_drinking": 0.0,
                    "conf": 0.0,
                    "cam_id_conf": 0.0,
                    "n_cams": 0,
                    "loc_mode": "missing" if is_act else "inactive",
                    "aspect_mean": np.nan,
                    "inv_aspect_mean": np.nan,
                })

    n_det = sum(1 for r in records if r["beh_cls"] > 0)
    n_act_rows = sum(1 for r in records if r["cam_active"])
    n_mv = sum(1 for r in records if r["beh_cls"] > 0 and r["n_cams"] >= 2)
    log.info(
        f"  {date_str}: {n_det}/{max(n_act_rows, 1)} active cow-snaps assigned "
        f"({100.0 * n_det / max(n_act_rows, 1):.1f}%), multiview={100.0 * n_mv / max(n_det, 1):.1f}%"
    )
    return records


# ---------------------------------------------------------------------------
# Hourly & Daily Aggregation + Cow-Invariant "Barn-Basket" Routine Features
# ---------------------------------------------------------------------------

def _count_bouts(seq_bool: np.ndarray) -> int:
    if len(seq_bool) == 0 or not np.any(seq_bool):
        return 0
    padded = np.concatenate([[0], seq_bool.astype(np.int8), [0]])
    return int(np.sum(np.diff(padded) == 1))


def _compute_step_kinematics(det_df: pd.DataFrame) -> tuple[float, float]:
    """Compute jitter-filtered 3D XY path (m) and transit walking speed (m/s) on raw sightings."""
    raw_det = det_df[det_df["loc_mode"] != "smoothed"].sort_values("ts")
    if len(raw_det) < 2:
        return 0.0, 0.0
    ts = raw_det["ts"].to_numpy(dtype=np.float64)
    xs = raw_det["x"].to_numpy(dtype=np.float64)
    ys = raw_det["y"].to_numpy(dtype=np.float64)
    behs = raw_det["beh_cls"].to_numpy(dtype=np.int32)

    dt = np.diff(ts)
    dist = np.hypot(np.diff(xs), np.diff(ys))
    valid_step = (dt > 0) & (dt <= 900.0) & (dist > 0.30) & (dist <= 18.0)
    move_m = float(np.sum(dist[valid_step]))

    walk_mask = valid_step & (dt <= 480.0) & ((dist >= 1.2) | (behs[1:] == BEH_WALKING) | (behs[:-1] == BEH_WALKING))
    if np.any(walk_mask):
        walk_speed = float(np.median(dist[walk_mask] / dt[walk_mask]))
    else:
        walk_speed = float(np.mean(dist[valid_step] / dt[valid_step])) if np.any(valid_step) else 0.0
    return move_m, walk_speed


def build_hourly_daily(frames_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate frame records into complete (cow, date, hour) and (cow, date) Barn-Basket tables."""
    if frames_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    df = frames_df.sort_values(["cow", "date", "ts"]).copy()
    if "cam_active" not in df.columns:
        df["cam_active"] = df["loc_mode"] != "inactive"
    if "inv_aspect_mean" not in df.columns:
        df["inv_aspect_mean"] = 1.0 / df["aspect_mean"].clip(lower=0.1)

    df["detected"] = df["beh_cls"] > 0
    df["is_lying"] = df["beh_cls"] == BEH_LYING
    df["is_standing"] = df["beh_cls"] == BEH_STANDING
    df["is_on_feet"] = df["beh_cls"].isin([BEH_STANDING, BEH_WALKING])
    df["is_feeding"] = df["beh_cls"].isin([BEH_FEEDING_UP, BEH_FEEDING_DOWN])
    df["is_head_down"] = df["beh_cls"] == BEH_FEEDING_DOWN
    df["is_drinking"] = df["beh_cls"] == BEH_DRINKING
    df["is_walking"] = df["beh_cls"] == BEH_WALKING
    df["is_licking"] = df["beh_cls"] == BEH_LICKING
    df["is_stall"] = df["zone"] == "stalls"
    df["is_bunk"] = df["zone"] == "bunk"
    df["is_trough"] = df["zone"] == "trough"
    df["is_alley"] = df["zone"] == "alley"
    df["stall_perch"] = df["is_on_feet"] & df["is_stall"]

    hourly_records: list[dict[str, Any]] = []
    for (cow, date, hour), grp in df.groupby(["cow", "date", "hour"], sort=True):
        n_active = int(grp["cam_active"].sum())
        det_grp = grp[grp["detected"]]
        n_det = len(det_grp)
        active_min = float(n_active * MIN_PER_SNAP)
        obs_cov = float(n_det / n_active) if n_active > 0 else 0.0

        if n_det >= 2 and n_active > 0:
            cov_scale = active_min / float(n_det)
        else:
            cov_scale = MIN_PER_SNAP

        def h_mins(col: str) -> float:
            return round(float(det_grp[col].sum() * cov_scale), 3) if n_det > 0 else 0.0

        move_m, walk_spd = _compute_step_kinematics(det_grp)
        lie_sub = det_grp[det_grp["is_lying"]]
        std_sub = det_grp[det_grp["is_on_feet"]]

        hourly_records.append({
            "cow": cow,
            "date": str(date),
            "hour": int(hour),
            "cam_active_min": round(active_min, 2),
            "cam_valid_snaps": int(n_det),
            "cam_obs_cov": round(obs_cov, 4),
            "cam_id_conf_mean": round(float(det_grp["cam_id_conf"].mean()), 4) if n_det > 0 else 0.0,
            "cam_multiview_frac": round(float((det_grp["n_cams"] >= 2).mean()), 4) if n_det > 0 else 0.0,
            "cam_lying_min": h_mins("is_lying"),
            "cam_standing_min": h_mins("is_standing"),
            "cam_stall_perch_min": h_mins("stall_perch"),
            "cam_feeding_min": h_mins("is_feeding"),
            "cam_head_down_min": h_mins("is_head_down"),
            "cam_drinking_min": h_mins("is_drinking"),
            "cam_walking_min": h_mins("is_walking"),
            "cam_licking_min": h_mins("is_licking"),
            "cam_alley_min": h_mins("is_alley"),
            "cam_bunk_min": h_mins("is_bunk"),
            "cam_stalls_min": h_mins("is_stall"),
            "cam_trough_min": h_mins("is_trough"),
            "cam_move_m": round(move_m, 3),
            "cam_walk_speed_mps": round(walk_spd, 4),
            "cam_bbox_aspect_lying": round(float(lie_sub["aspect_mean"].mean()), 4) if len(lie_sub) > 0 else np.nan,
            "cam_bbox_aspect_standing": round(float(std_sub["aspect_mean"].mean()), 4) if len(std_sub) > 0 else np.nan,
            "cam_dorsal_arch_proxy": round(float(std_sub["inv_aspect_mean"].median()), 4) if len(std_sub) > 0 else np.nan,
        })

    hourly_df = pd.DataFrame(hourly_records).sort_values(["cow", "date", "hour"]).reset_index(drop=True)

    herd_peak_hours: dict[str, set[int]] = {}
    for d_str, d_hr in hourly_df.groupby("date"):
        by_h = d_hr.groupby("hour")["cam_feeding_min"].sum()
        top_h = set(by_h[by_h > 0].nlargest(3).index.astype(int).tolist())
        herd_peak_hours[str(d_str)] = top_h

    cow_day_stall_xy: dict[tuple[str, str], np.ndarray] = {}
    for (cow, date), grp in df[df["detected"] & df["zone"].isin(["stalls", "bunk"])].groupby(["cow", "date"]):
        cow_day_stall_xy[(cow, str(date))] = grp[["x", "y"]].to_numpy(dtype=np.float64)

    hourly_sum_cols = [
        "cam_active_min", "cam_lying_min", "cam_standing_min", "cam_stall_perch_min",
        "cam_feeding_min", "cam_head_down_min", "cam_drinking_min", "cam_walking_min",
        "cam_licking_min", "cam_alley_min", "cam_bunk_min", "cam_stalls_min", "cam_trough_min",
    ]
    hr_daily_sums = hourly_df.groupby(["cow", "date"], as_index=False)[hourly_sum_cols].sum()
    hr_sums_map = {
        (r["cow"], str(r["date"])): r for _, r in hr_daily_sums.iterrows()
    }

    daily_records: list[dict[str, Any]] = []
    for (cow, date), day_grp in df.groupby(["cow", "date"], sort=True):
        date_s = str(date)
        day_grp = day_grp.sort_values("ts")
        n_active = int(day_grp["cam_active"].sum())
        det_day = day_grp[day_grp["detected"]]
        n_det = len(det_day)
        obs_cov = float(n_det / n_active) if n_active > 0 else 0.0
        sums_r = hr_sums_map[(cow, date_s)]
        active_min = float(sums_r["cam_active_min"])

        zones_seq = det_day["zone"].tolist()
        transitions_n = sum(1 for i in range(1, len(zones_seq)) if zones_seq[i] != zones_seq[i - 1])
        z_map = {"bunk": 0, "trough": 1, "stalls": 2, "alley": 3}
        z4 = [z_map.get(z, 3) for z in zones_seq]
        trans_mat = np.zeros((4, 4), dtype=np.float64)
        for i in range(1, len(z4)):
            trans_mat[z4[i - 1], z4[i]] += 1.0
        row_totals = trans_mat.sum(axis=1)
        total_tr = float(row_totals.sum())
        if total_tr > 0:
            markov_ent = 0.0
            for s_idx in range(4):
                if row_totals[s_idx] > 0:
                    p_row = trans_mat[s_idx] / row_totals[s_idx]
                    p_nz = p_row[p_row > 0]
                    h_row = -float(np.sum(p_nz * np.log2(p_nz)))
                    markov_ent += (row_totals[s_idx] / total_tr) * h_row
        else:
            markov_ent = 0.0

        act_grp = day_grp[day_grp["cam_active"]]
        lying_bouts = _count_bouts(act_grp["is_lying"].to_numpy())
        feeding_bouts = _count_bouts(act_grp["is_feeding"].to_numpy())
        walking_bouts = _count_bouts(act_grp["is_walking"].to_numpy())
        active_hrs = max(active_min / 60.0, 1.0)
        bout_frag = float((lying_bouts + feeding_bouts + walking_bouts) / active_hrs)

        meal_ts = det_day[det_day["is_feeding"] | (det_day["zone"] == "bunk")]["ts"].to_numpy(dtype=np.float64)
        lie_stall_ts = det_day[det_day["is_lying"] & det_day["is_stall"]]["ts"].to_numpy(dtype=np.float64)
        post_meal_snaps = 0
        if len(meal_ts) > 0 and len(lie_stall_ts) > 0:
            for t_ls in lie_stall_ts:
                idx_m = int(np.searchsorted(meal_ts, t_ls, side="right")) - 1
                if idx_m >= 0 and 0.0 <= (t_ls - meal_ts[idx_m]) <= 5400.0:
                    post_meal_snaps += 1
        cov_mult = (active_min / float(n_det)) if (n_det >= 2 and n_active > 0) else MIN_PER_SNAP
        post_meal_sternal_min = float(post_meal_snaps * cov_mult)

        today_xy = cow_day_stall_xy.get((cow, date_s))
        prior_xys = [
            arr for (c_k, d_k), arr in cow_day_stall_xy.items()
            if c_k == cow and d_k < date_s and len(arr) > 0
        ]
        if today_xy is not None and len(today_xy) >= 3 and prior_xys:
            prior_all = np.vstack(prior_xys)
            today_med = np.median(today_xy, axis=0)
            prior_med = np.median(prior_all, axis=0)
            slot_shift_m = round(float(np.hypot(today_med[0] - prior_med[0], today_med[1] - prior_med[1])), 4)
        else:
            slot_shift_m = np.nan

        cow_hr = hourly_df[(hourly_df["cow"] == cow) & (hourly_df["date"] == date_s)]
        tot_feed = float(cow_hr["cam_feeding_min"].sum())
        peak_set = herd_peak_hours.get(date_s, set())
        if tot_feed > 0 and peak_set:
            peak_feed = float(cow_hr[cow_hr["hour"].isin(peak_set)]["cam_feeding_min"].sum())
            peak_avoid = round(float(1.0 - peak_feed / tot_feed), 4)
        else:
            peak_avoid = np.nan

        move_m, walk_spd = _compute_step_kinematics(det_day)
        lie_sub = det_day[det_day["is_lying"]]
        std_sub = det_day[det_day["is_on_feet"]]

        daily_records.append({
            "cow": cow,
            "date": date_s,
            "cam_active_min": round(active_min, 2),
            "cam_valid_snaps": int(n_det),
            "cam_obs_cov": round(obs_cov, 4),
            "cam_id_conf_mean": round(float(det_day["cam_id_conf"].mean()), 4) if n_det > 0 else 0.0,
            "cam_multiview_frac": round(float((det_day["n_cams"] >= 2).mean()), 4) if n_det > 0 else 0.0,
            "cam_lying_min": round(float(sums_r["cam_lying_min"]), 2),
            "cam_standing_min": round(float(sums_r["cam_standing_min"]), 2),
            "cam_stall_perch_min": round(float(sums_r["cam_stall_perch_min"]), 2),
            "cam_feeding_min": round(float(sums_r["cam_feeding_min"]), 2),
            "cam_head_down_min": round(float(sums_r["cam_head_down_min"]), 2),
            "cam_drinking_min": round(float(sums_r["cam_drinking_min"]), 2),
            "cam_walking_min": round(float(sums_r["cam_walking_min"]), 2),
            "cam_licking_min": round(float(sums_r["cam_licking_min"]), 2),
            "cam_alley_min": round(float(sums_r["cam_alley_min"]), 2),
            "cam_bunk_min": round(float(sums_r["cam_bunk_min"]), 2),
            "cam_stalls_min": round(float(sums_r["cam_stalls_min"]), 2),
            "cam_trough_min": round(float(sums_r["cam_trough_min"]), 2),
            "cam_move_m": round(move_m, 2),
            "cam_walk_speed_mps": round(walk_spd, 4),
            "cam_bbox_aspect_lying": round(float(lie_sub["aspect_mean"].mean()), 4) if len(lie_sub) > 0 else np.nan,
            "cam_bbox_aspect_standing": round(float(std_sub["aspect_mean"].mean()), 4) if len(std_sub) > 0 else np.nan,
            "cam_dorsal_arch_proxy": round(float(std_sub["inv_aspect_mean"].median()), 4) if len(std_sub) > 0 else np.nan,
            "cam_zone_transitions_n": int(transitions_n),
            "cam_markov_entropy": round(float(markov_ent), 4),
            "cam_lying_bout_count": int(lying_bouts),
            "cam_feeding_bout_count": int(feeding_bouts),
            "cam_bout_fragmentation_idx": round(bout_frag, 4),
            "cam_post_meal_sternal_min": round(post_meal_sternal_min, 2),
            "cam_slot_shift_m": slot_shift_m,
            "cam_peak_bunk_avoidance": peak_avoid,
        })

    daily_df = pd.DataFrame(daily_records).sort_values(["cow", "date"]).reset_index(drop=True)

    rate_cols = {"cam_lying_min", "cam_feeding_min", "cam_stall_perch_min", "cam_move_m"}
    for col_base in ["cam_lying_min", "cam_feeding_min", "cam_stall_perch_min", "cam_move_m", "cam_markov_entropy"]:
        delta_col = f"{col_base}_delta_3d"
        daily_df[delta_col] = np.nan
        for cow in daily_df["cow"].unique():
            cow_df = daily_df[daily_df["cow"] == cow].sort_values("date")
            for _, row in cow_df.iterrows():
                d_curr = str(row["date"])
                d_min = (pd.Timestamp(d_curr) - pd.Timedelta(days=3)).strftime("%Y-%m-%d")
                prior = cow_df[(cow_df["date"] < d_curr) & (cow_df["date"] >= d_min)]
                if len(prior) < 1 or pd.isna(row[col_base]):
                    continue
                if col_base in rate_cols:
                    curr_frac = max(float(row["cam_active_min"]) / 1440.0, 0.25)
                    prior_fracs = (prior["cam_active_min"].astype(float) / 1440.0).clip(lower=0.25)
                    curr_24h = float(row[col_base]) / curr_frac
                    prior_24h = float((prior[col_base].astype(float) / prior_fracs).mean())
                    delta_val = round(curr_24h - prior_24h, 3)
                else:
                    delta_val = round(float(row[col_base]) - float(prior[col_base].mean()), 4)
                daily_df.loc[(daily_df["cow"] == cow) & (daily_df["date"] == d_curr), delta_col] = delta_val

    return hourly_df, daily_df


# ---------------------------------------------------------------------------
# Held-Out 0725 Validation (Behavior Ground Truth + UWB Barn Zones)
# ---------------------------------------------------------------------------

def validate_0725(daily_df: pd.DataFrame, hourly_df: pd.DataFrame, frames_df: pd.DataFrame | None = None) -> dict:
    """Validate zero-leakage 0725 camera outputs against 1Hz behavior_labels (C01-C16) & UWB zones (C01-C10)."""
    gt_base = DATA_ROOT / "behavior_labels" / "individual"
    if not gt_base.exists():
        return {"error": "behavior_labels not found"}

    daily_0725 = daily_df[daily_df["date"] == "2023-07-25"].set_index("cow")
    if daily_0725.empty:
        return {"error": "no 0725 daily records"}

    frames_0725 = (
        frames_df[frames_df["date"] == "2023-07-25"].copy()
        if frames_df is not None and not frames_df.empty
        else pd.DataFrame()
    )

    per_cow: dict[str, dict[str, float]] = {}
    for cow in ALL_COWS:
        gt_f = gt_base / f"{cow}_0725.csv"
        if not gt_f.exists():
            continue
        gt = pd.read_csv(gt_f)
        labeled = gt[gt["behavior"] > 0]
        labeled_min = float(len(labeled)) / 60.0
        if labeled_min <= 0 or cow not in daily_0725.index:
            continue

        gt_lie_lab = float((labeled["behavior"] == BEH_LYING).sum()) / 60.0
        gt_feed_lab = float(labeled["behavior"].isin([BEH_FEEDING_UP, BEH_FEEDING_DOWN]).sum()) / 60.0
        gt_stand_lab = float((labeled["behavior"] == BEH_STANDING).sum()) / 60.0

        gt_lie_24h = 1440.0 * (gt_lie_lab / labeled_min)
        gt_feed_24h = 1440.0 * (gt_feed_lab / labeled_min)

        cam_lie_24h = float(daily_0725.loc[cow, "cam_lying_min"])
        cam_feed_24h = float(daily_0725.loc[cow, "cam_feeding_min"])

        if not frames_0725.empty:
            gt_map = gt.set_index("timestamp")["behavior"]
            cf = frames_0725[frames_0725["cow"] == cow].copy()
            cf["gt_b"] = cf["ts"].astype(int).map(gt_map).fillna(0).astype(int)
            cf_lab = cf[(cf["gt_b"] > 0) & (cf["beh_cls"] > 0)]
            if len(cf_lab) > 0:
                cam_lie_lab = labeled_min * float((cf_lab["beh_cls"] == BEH_LYING).mean())
                cam_feed_lab = labeled_min * float(cf_lab["beh_cls"].isin([BEH_FEEDING_UP, BEH_FEEDING_DOWN]).mean())
                frame_acc_3way = float((
                    ((cf_lab["gt_b"] == 7) & (cf_lab["beh_cls"] == 7))
                    | (cf_lab["gt_b"].isin([3, 4]) & cf_lab["beh_cls"].isin([3, 4]))
                    | (cf_lab["gt_b"].isin([1, 2, 5, 6]) & cf_lab["beh_cls"].isin([1, 2, 5, 6]))
                ).mean())
            else:
                cam_lie_lab = cam_lie_24h * (labeled_min / 1440.0)
                cam_feed_lab = cam_feed_24h * (labeled_min / 1440.0)
                frame_acc_3way = np.nan
        else:
            cam_lie_lab = cam_lie_24h * (labeled_min / 1440.0)
            cam_feed_lab = cam_feed_24h * (labeled_min / 1440.0)
            frame_acc_3way = np.nan

        per_cow[cow] = {
            "gt_labeled_min": round(labeled_min, 1),
            "gt_lying_labeled_min": round(gt_lie_lab, 1),
            "cam_lying_labeled_min": round(cam_lie_lab, 1),
            "gt_feeding_labeled_min": round(gt_feed_lab, 1),
            "cam_feeding_labeled_min": round(cam_feed_lab, 1),
            "gt_standing_labeled_min": round(gt_stand_lab, 1),
            "gt_lying_24h_equiv_min": round(gt_lie_24h, 1),
            "cam_lying_24h_min": round(cam_lie_24h, 1),
            "gt_feeding_24h_equiv_min": round(gt_feed_24h, 1),
            "cam_feeding_24h_min": round(cam_feed_24h, 1),
            "frame_3way_posture_acc": round(frame_acc_3way, 4) if not np.isnan(frame_acc_3way) else np.nan,
        }

    group_metrics: dict[str, Any] = {}
    for gname, cows in [("C01-C10", WEARABLE_COWS), ("C11-C16", UNCOLLARED_COWS), ("ALL_C01-C16", ALL_COWS)]:
        cs = [c for c in cows if c in per_cow]
        if len(cs) < 2:
            continue
        gt_l = np.array([per_cow[c]["gt_lying_labeled_min"] for c in cs])
        pr_l = np.array([per_cow[c]["cam_lying_labeled_min"] for c in cs])
        gt_f = np.array([per_cow[c]["gt_feeding_labeled_min"] for c in cs])
        pr_f = np.array([per_cow[c]["cam_feeding_labeled_min"] for c in cs])
        accs = [per_cow[c]["frame_3way_posture_acc"] for c in cs if not np.isnan(per_cow[c]["frame_3way_posture_acc"])]

        group_metrics[gname] = {
            "n_cows": len(cs),
            "lying_pearson_r": round(float(np.corrcoef(gt_l, pr_l)[0, 1]), 4),
            "lying_MAE_min": round(float(np.mean(np.abs(gt_l - pr_l))), 2),
            "feeding_pearson_r": round(float(np.corrcoef(gt_f, pr_f)[0, 1]), 4),
            "feeding_MAE_min": round(float(np.mean(np.abs(gt_f - pr_f))), 2),
            "gt_lying_mean_min": round(float(np.mean(gt_l)), 1),
            "cam_lying_mean_min": round(float(np.mean(pr_l)), 1),
            "gt_feeding_mean_min": round(float(np.mean(gt_f)), 1),
            "cam_feeding_mean_min": round(float(np.mean(pr_f)), 1),
            "mean_frame_3way_acc": round(float(np.mean(accs)), 4) if accs else np.nan,
        }

    uwb_val: dict[str, Any] = {}
    bz_path = PROC_DIR / "barn_zone_summary.csv"
    if bz_path.exists():
        bz = pd.read_csv(bz_path)
        bz_0725 = bz[(bz["date"] == "2023-07-25") & (bz["regime"] == "all")].set_index("cow")
        cs_u = [c for c in WEARABLE_COWS if c in bz_0725.index and c in daily_0725.index]
        if len(cs_u) >= 3:
            uwb_bunk = np.array([float(bz_0725.loc[c, "feed_min"]) for c in cs_u])
            cam_bunk = np.array([float(daily_0725.loc[c, "cam_bunk_min"]) for c in cs_u])
            uwb_stalls = np.array([float(bz_0725.loc[c, "stalls_min"]) for c in cs_u])
            cam_stalls = np.array([float(daily_0725.loc[c, "cam_stalls_min"]) for c in cs_u])
            uwb_val = {
                "n_cows": len(cs_u),
                "bunk_zone_pearson_r": round(float(np.corrcoef(uwb_bunk, cam_bunk)[0, 1]), 4),
                "bunk_zone_MAE_min": round(float(np.mean(np.abs(uwb_bunk - cam_bunk))), 2),
                "stalls_zone_pearson_r": round(float(np.corrcoef(uwb_stalls, cam_stalls)[0, 1]), 4),
                "stalls_zone_MAE_min": round(float(np.mean(np.abs(uwb_stalls - cam_stalls))), 2),
            }

    return {
        "time_budget_validation_0725": group_metrics,
        "uwb_zone_validation_0725_C01_C10": uwb_val,
        "per_cow_0725": per_cow,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--n-shards", type=int, default=1)
    parser.add_argument("--date", type=str, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads-per-worker", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=PROC_DIR)
    parser.add_argument("--frames-sample-out", type=Path, default=PROC_DIR / "camera_14d_frames_sample.parquet")
    parser.add_argument("--save-frames-only", type=Path, default=None)
    parser.add_argument("--merge-shards", type=Path, default=None)
    parser.add_argument("--no-gpu", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    if args.merge_shards is not None:
        log.info(f"Merging shards from {args.merge_shards}")
        shard_files = sorted(args.merge_shards.glob("frames_*.parquet"))
        if not shard_files:
            shard_files = sorted(args.merge_shards.glob("frames_*.csv.gz"))
        if not shard_files:
            log.error("No shard files found!")
            sys.exit(1)

        dfs = []
        for sf in shard_files:
            df_s = pd.read_parquet(sf) if sf.suffix == ".parquet" else pd.read_csv(sf)
            dfs.append(df_s)
            log.info(f"  Loaded {sf.name}: {len(df_s)} rows")

        frames_df = pd.concat(dfs, ignore_index=True).sort_values(["date", "ts", "cow"]).reset_index(drop=True)
        hourly_df, daily_df = build_hourly_daily(frames_df)

        hourly_path = args.out_dir / "camera_14d_hourly.csv"
        daily_path = args.out_dir / "camera_14d_daily.csv"
        summary_path = args.out_dir / "camera_14d_extraction_summary.json"

        hourly_df.to_csv(hourly_path, index=False)
        daily_df.to_csv(daily_path, index=False)
        frames_df.to_parquet(args.frames_sample_out, index=False)

        validation = validate_0725(daily_df, hourly_df, frames_df)
        summary = {
            "run_date": pd.Timestamp.now().isoformat(),
            "mode": "merged_15_dates",
            "sampling_interval_sec": SAMPLE_INTERVAL_S,
            "calibrated_resolution": [int(CALIB_W), int(CALIB_H)],
            "zero_leakage_0725": "heldout_fold(ts) via config_s2.json (5-fold temporal holdout)",
            "zero_wearables_at_inference": True,
            "total_frame_records": int(len(frames_df)),
            "hourly_rows": int(len(hourly_df)),
            "daily_rows": int(len(daily_df)),
            "output_columns_hourly": list(hourly_df.columns),
            "output_columns_daily": list(daily_df.columns),
            "coverage_summary": {
                "cow_days": int(len(daily_df)),
                "n_cows": int(daily_df["cow"].nunique()),
                "n_dates": int(daily_df["date"].nunique()),
                "cows_covered": sorted(daily_df["cow"].unique().tolist()),
                "dates_covered": sorted(daily_df["date"].unique().tolist()),
                "mean_active_obs_cov": round(float(daily_df["cam_obs_cov"].mean()), 4),
                "mean_id_conf": round(float(daily_df["cam_id_conf_mean"].mean()), 4),
                "mean_multiview_dlt_frac": round(float(daily_df["cam_multiview_frac"].mean()), 4),
            },
            "validation_0725": validation,
        }
        summary_path.write_text(json.dumps(summary, indent=2, default=str))
        if APP_DATA_DIR.exists():
            shutil.copy2(summary_path, APP_DATA_DIR / "camera_14d_extraction_summary.json")

        log.info(f"Saved hourly ({len(hourly_df)} rows), daily ({len(daily_df)} rows), frames ({len(frames_df)} rows)")
        log.info(f"0725 Validation:\n{json.dumps(validation.get('time_budget_validation_0725', {}), indent=2)}")
        log.info(f"0725 UWB Zone Validation:\n{json.dumps(validation.get('uwb_zone_validation_0725_C01_C10', {}), indent=2)}")
        return

    if args.no_gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    all_dates = [args.date] if args.date else STUDY_DATES[args.shard::args.n_shards]
    log.info(f"Processing dates: {all_dates}")

    all_records: list[dict] = []
    for date_str in all_dates:
        date_mmdd = DATE_TO_MMDD[date_str]
        p_mats = load_proj_mats(date_mmdd)
        if not p_mats:
            raise RuntimeError(f"Missing projection matrices for {date_mmdd}")
        records = process_date(
            date_str,
            p_mats=p_mats,
            is_0725=(date_mmdd == "0725"),
            n_workers=args.workers,
            threads_per_worker=args.threads_per_worker,
        )
        all_records.extend(records)

    frames_df = pd.DataFrame(all_records)
    if args.save_frames_only is not None:
        args.save_frames_only.parent.mkdir(parents=True, exist_ok=True)
        frames_df.to_parquet(args.save_frames_only, index=False)
        log.info(f"Saved shard: {args.save_frames_only} ({len(frames_df)} rows)")
        return

    hourly_df, daily_df = build_hourly_daily(frames_df)
    hourly_df.to_csv(args.out_dir / "camera_14d_hourly.csv", index=False)
    daily_df.to_csv(args.out_dir / "camera_14d_daily.csv", index=False)
    frames_df.to_parquet(args.frames_sample_out, index=False)
    validation = validate_0725(daily_df, hourly_df, frames_df)
    (args.out_dir / "camera_14d_extraction_summary.json").write_text(json.dumps(validation, indent=2, default=str))


if __name__ == "__main__":
    main()
