"""BKK-Pulse V3.4 Research-Backed Post-Processor (`postprocess_v3_proben_sahi.py`).

Upgrades V3 outputs using peer-reviewed techniques across all Teacher + Student boxes:
  1. Cal-DETR Post-Hoc Logit Temperature & Prior Calibration (arXiv:2311.03570)
  2. SAHI Non-Maximum Merging via Intersection-over-Smaller-Area `IOS` (arXiv:2202.06934)
  3. Normalized Gaussian Wasserstein Distance `NWD` for tiny 352x288 vehicles (arXiv:2110.13389)
  4. Bayesian Log-Odds Probabilistic Ensembling `ProbEn` (arXiv:2104.02904) + ByteTrack-style
     Detector-Anchored Night Gate (arXiv:2110.06864) — never synthesizes unanchored edges/ghosts.
  5. Same-Class Heavy Gate + Per-Camera Perspective Depth Law + Week-Wide (>=35% daytime) Static Trap
     + 4-Gate ZNCC Curbside Parked Vehicle Separation.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import closing
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sqlite3
import time
from typing import Any
from zipfile import ZipFile

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]
import numpy as np
import pandas as pd

try:
    import polars as pl

    HAS_POLARS = True
except Exception:
    pl = None
    HAS_POLARS = False

try:
    from numba import njit

    HAS_NUMBA = True
except Exception:
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        return (lambda fn: fn) if (args and callable(args[0])) else (lambda fn: fn)

from physics_night_light_and_morphology import expected_car_size, fit_camera_perspective_law
from postprocess_v3_contract import (
    CANONICAL_CLASSES,
    CONTRACT_COLS,
    box_in_roi,
    build_auto_osd_mask,
    build_roi_mask,
    compute_twilight_smooth_fg,
    load_rois,
)


L0 = math.log(0.15 / 0.85)

FAM_COCO = 0
FAM_VISDRONE = 1
FAM_UVH26 = 2
FAM_BDD100K = 3
FAM_RTDETR = 4
FAM_STUDENT = 5
FAM_V4_RFDETR = 6
FAM_V4_YOLO = 7

FAMILY_WEIGHTS: dict[int, dict[str, float]] = {
    FAM_COCO: {"car": 1.15, "motorcycle": 1.05, "bus": 1.25, "truck": 1.25},
    FAM_VISDRONE: {"car": 1.05, "motorcycle": 1.28, "bus": 0.78, "truck": 0.70},
    FAM_UVH26: {"car": 1.20, "motorcycle": 1.26, "bus": 1.10, "truck": 0.92},
    FAM_BDD100K: {"car": 1.05, "motorcycle": 0.96, "bus": 0.98, "truck": 0.85},
    FAM_RTDETR: {"car": 0.72, "motorcycle": 0.65, "bus": 0.78, "truck": 0.68},
    FAM_STUDENT: {"car": 0.95, "motorcycle": 0.95, "bus": 0.92, "truck": 0.85},
    FAM_V4_RFDETR: {"car": 1.00, "motorcycle": 1.00, "bus": 1.00, "truck": 1.00},
    FAM_V4_YOLO: {"car": 1.00, "motorcycle": 1.00, "bus": 1.00, "truck": 1.00},
}

CLS_TO_ID = {c: i for i, c in enumerate(CANONICAL_CLASSES)}
ID_TO_CLS = {i: c for i, c in enumerate(CANONICAL_CLASSES)}


def align_rider_bike_boxes(
    moto_boxes: list[dict[str, Any]],
    rider_boxes: list[dict[str, Any]],
    four_w_boxes: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Align COCO-schema rider auxiliaries with motorcycle detections before clustering.

    Riders are never emitted as standalone vehicles; only riders strictly above a motorcycle
    with x_IoS >= 0.45 and 4W overlap IoS < 0.65 are unioned into the motorcycle box.
    """
    four_w = four_w_boxes or []
    aligned_motos: list[dict[str, Any]] = []
    valid_riders: list[tuple[dict[str, Any], tuple[float, float, float, float]]] = []
    for r in rider_boxes:
        rx = tuple(float(v) for v in r["xyxy"])
        if rx[2] <= rx[0] or rx[3] <= rx[1]:
            continue
        max_4w_ios = max((_ios_tuple(rx, tuple(float(v) for v in fw["xyxy"])) for fw in four_w), default=0.0)
        if max_4w_ios < 0.65:
            valid_riders.append((r, rx))

    for m in moto_boxes:
        mx = tuple(float(v) for v in m["xyxy"])
        mw = max(1.0, mx[2] - mx[0])
        mh = max(1.0, mx[3] - mx[1])
        best_r = None
        best_rx = None
        best_xios = 0.0
        for r, rx in valid_riders:
            rw = max(1.0, rx[2] - rx[0])
            x_inter = max(0.0, min(mx[2], rx[2]) - max(mx[0], rx[0]))
            x_ios = x_inter / max(1.0, min(mw, rw))
            if (
                x_ios >= 0.45
                and rx[1] < mx[1]
                and (mx[1] - 0.25 * mh) <= rx[3] <= (mx[3] + 0.15 * mh)
                and x_ios > best_xios
            ):
                best_xios = x_ios
                best_r = r
                best_rx = rx
        out_m = dict(m)
        if best_rx is not None and best_r is not None:
            out_m["xyxy"] = (
                min(mx[0], best_rx[0]),
                min(mx[1], best_rx[1]),
                max(mx[2], best_rx[2]),
                max(mx[3], best_rx[3]),
            )
            out_m["aligned_rider"] = True
            out_m["source_boxes"] = [mx, best_rx]
        else:
            out_m["aligned_rider"] = False
            out_m["source_boxes"] = [mx]
        aligned_motos.append(out_m)
    return aligned_motos


def box_in_roi_v4(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    roi_mask: np.ndarray,
    e_area: float = 0.0,
    n_m: int = 1,
    p_fused: float = 0.0,
    include_outside_roi: bool = False,
) -> bool:
    """V4 ROI gate with border-truncation relaxation and optional training-crop passthrough."""
    if include_outside_roi:
        return True
    if box_in_roi(x1, y1, x2, y2, roi_mask):
        return True
    fh, fw = roi_mask.shape[:2]
    touches_border = (x1 <= 0.01 * fw) or (x2 >= 0.99 * fw) or (y2 >= 0.99 * fh)
    if not touches_border or n_m < 2 or p_fused < 0.55:
        return False
    b_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if e_area > 0.0 and b_area > 1.50 * e_area:
        return False
    ix1, iy1 = max(0, min(fw - 1, int(round(x1)))), max(0, min(fh - 1, int(round(y1))))
    ix2, iy2 = max(ix1 + 1, min(fw, int(round(x2)))), max(iy1 + 1, min(fh, int(round(y2))))
    roi_frac = float(roi_mask[iy1:iy2, ix1:ix2].mean())
    return roi_frac >= 0.18


def prune_v4_footpoint_nms(
    dets: list[tuple[int, tuple[float, float, float, float], float]],
) -> tuple[list[tuple[int, tuple[float, float, float, float], float]], int]:
    """Apply V4 same-class Foot-Point NMS (2W vertical/foot containment, 4W nested sub-box)."""
    if len(dets) <= 1:
        return dets, 0
    ordered = sorted(dets, key=lambda d: float(d[2]), reverse=True)
    kept: list[tuple[int, tuple[float, float, float, float], float]] = []
    removed = 0
    for cls_b, bx, p_b in ordered:
        bw = max(1.0, bx[2] - bx[0])
        bh = max(1.0, bx[3] - bx[1])
        cxb = 0.5 * (bx[0] + bx[2])
        db = math.hypot(bw, bh)
        ab = bw * bh
        drop = False
        for cls_a, ax, _ in kept:
            if cls_a != cls_b:
                continue
            ov = _ios_tuple(ax, bx)
            aw = max(1.0, ax[2] - ax[0])
            ah = max(1.0, ax[3] - ax[1])
            aa = aw * ah
            if cls_b == 1:
                cxa = 0.5 * (ax[0] + ax[2])
                da = math.hypot(aw, ah)
                xios = max(0.0, min(ax[2], bx[2]) - max(ax[0], bx[0])) / max(1.0, min(aw, bw))
                foot_norm = math.hypot(cxa - cxb, ax[3] - bx[3]) / max(1e-6, min(da, db))
                aligned = abs(ax[3] - bx[3]) <= 0.25 * max(ah, bh)
                dup = (ov >= 0.68 and xios >= 0.65 and aligned) or (ov >= 0.78 and foot_norm <= 0.38) or (ov >= 0.85)
            else:
                dup = (ov >= 0.75 and min(aa, ab) < 0.55 * max(aa, ab)) or (ov >= 0.84)
            if dup:
                drop = True
                break
        if drop:
            removed += 1
        else:
            kept.append((cls_b, bx, p_b))
    return kept, removed


def _atomic_to_parquet(df: pd.DataFrame, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, dst)


def _atomic_to_csv(df: pd.DataFrame, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp"
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, dst)


def _atomic_write_text(text: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, dst)


def classify_model_family(model_name: str, profile: str = "v35_5teacher") -> int:
    s = str(model_name).lower()
    if any(k in s for k in ("bkk_rfdetr", "bkk-rfdetr", "v4_rfdetr", "v4-rfdetr")):
        return FAM_V4_RFDETR
    if any(k in s for k in ("bkk_uvh", "bkk-uvh", "v4_uvh", "v4_yolo", "v4-yolo")):
        return FAM_V4_YOLO
    if profile == "v4_adapted":
        if any(k in s for k in ("rtdetr", "rt-detr", "dfine", "rfdetr")):
            return FAM_V4_RFDETR
        if "visdrone" in s:
            return FAM_VISDRONE
        return FAM_V4_YOLO
    if "student" in s:
        return FAM_STUDENT
    if any(k in s for k in ("rtdetr", "rt-detr", "dfine", "rfdetr")):
        return FAM_RTDETR
    if "uvh" in s:
        return FAM_UVH26
    if "bdd" in s:
        return FAM_BDD100K
    if "visdrone" in s:
        return FAM_VISDRONE
    return FAM_COCO


@njit(cache=True, fastmath=True)
def _logit(p: float) -> float:
    p_c = min(max(float(p), 1e-4), 1.0 - 1e-4)
    return math.log(p_c / (1.0 - p_c))


@njit(cache=True, fastmath=True)
def _sigmoid(z: float) -> float:
    if z > 20.0:
        z = 20.0
    elif z < -20.0:
        z = -20.0
    return 1.0 / (1.0 + math.exp(-z))


@njit(cache=True, fastmath=True)
def _iou_tuple(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = a[0] if a[0] > b[0] else b[0]
    iy1 = a[1] if a[1] > b[1] else b[1]
    ix2 = a[2] if a[2] < b[2] else b[2]
    iy2 = a[3] if a[3] < b[3] else b[3]
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1])
    ub = (b[2] - b[0]) * (b[3] - b[1])
    den = ua + ub - inter
    return inter / den if den > 0.0 else 0.0


@njit(cache=True, fastmath=True)
def _ios_tuple(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = a[0] if a[0] > b[0] else b[0]
    iy1 = a[1] if a[1] > b[1] else b[1]
    ix2 = a[2] if a[2] < b[2] else b[2]
    iy2 = a[3] if a[3] < b[3] else b[3]
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1])
    ub = (b[2] - b[0]) * (b[3] - b[1])
    m = ua if ua < ub else ub
    return inter / m if m > 0.0 else 0.0


@njit(cache=True, fastmath=True)
def _nwd_tuple(a: tuple[float, float, float, float], b: tuple[float, float, float, float], c_px: float) -> float:
    cxa = 0.5 * (a[0] + a[2])
    cya = 0.5 * (a[1] + a[3])
    cxb = 0.5 * (b[0] + b[2])
    cyb = 0.5 * (b[1] + b[3])
    wa = a[2] - a[0]
    ha = a[3] - a[1]
    wb = b[2] - b[0]
    hb = b[3] - b[1]
    if wa < 1.0:
        wa = 1.0
    if ha < 1.0:
        ha = 1.0
    if wb < 1.0:
        wb = 1.0
    if hb < 1.0:
        hb = 1.0
    w2_sq = (cxa - cxb) ** 2 + (cya - cyb) ** 2 + 0.25 * ((wa - wb) ** 2 + (ha - hb) ** 2)
    return math.exp(-math.sqrt(w2_sq) / c_px)


def calibrate_boxes_vectorized(
    df: pd.DataFrame, profile: str = "v35_5teacher"
) -> tuple[pd.DataFrame, dict[str, int], dict[int, int]]:
    """Apply Cal-DETR per-family, per-class logit shift and temperature scaling via vectorized NumPy."""
    if df.empty:
        out = df.copy()
        for col, dt in (("cal_p", np.float64), ("model_id", np.int16), ("fam_id", np.int8), ("cls_id", np.int8), ("is_full", np.int8)):
            out[col] = np.empty(0, dtype=dt)
        return out, {}, {}

    conf = np.clip(df["conf"].to_numpy(dtype=np.float64), 1e-4, 1.0 - 1e-4)
    z = np.log(conf / (1.0 - conf))

    m_names = sorted(df["model"].astype(str).unique().tolist())
    model_id_map = {m: idx for idx, m in enumerate(m_names)}
    model_fam_map = {idx: classify_model_family(m, profile=profile) for m, idx in model_id_map.items()}
    fam_by_name = {m: classify_model_family(m, profile=profile) for m in m_names}

    m_idx = df["model"].astype(str).map(model_id_map).to_numpy(dtype=np.int16)
    f_arr = df["model"].astype(str).map(fam_by_name).to_numpy(dtype=np.int8)
    c_arr = df["canon_cls"].to_numpy()

    shift = np.zeros(len(df), dtype=np.float64)
    temp = np.full(len(df), 1.0 if profile == "v4_adapted" else 1.05, dtype=np.float64)

    if profile != "v4_adapted":
        is_vis = f_arr == FAM_VISDRONE
        is_uvh = f_arr == FAM_UVH26
        is_bdd = f_arr == FAM_BDD100K
        is_rtdetr = f_arr == FAM_RTDETR
        is_student = f_arr == FAM_STUDENT

        is_heavy = (c_arr == "truck") | (c_arr == "bus")
        is_moto = c_arr == "motorcycle"

        # Cal-DETR logit calibration across all 6 detector families (zero-shot V3.5/V3.6)
        shift[is_rtdetr] = np.where(is_heavy[is_rtdetr], 0.72, np.where(is_moto[is_rtdetr], 0.58, 0.52))
        shift[is_student] = np.where(is_heavy[is_student], 0.45, 0.35)
        temp[is_student] = 1.35
        shift[is_vis] = np.where(c_arr[is_vis] == "truck", 0.30, np.where(c_arr[is_vis] == "bus", 0.25, np.where(is_moto[is_vis], -0.05, 0.05)))
        shift[is_uvh] = np.where(c_arr[is_uvh] == "truck", 0.15, np.where(c_arr[is_uvh] == "bus", 0.10, -0.04))
        shift[is_bdd] = np.where(c_arr[is_bdd] == "truck", 0.20, np.where(c_arr[is_bdd] == "bus", 0.10, 0.05))

    cal_z = np.clip((z - shift) / temp, -20.0, 20.0)
    cal_p = 1.0 / (1.0 + np.exp(-cal_z))

    keep = cal_p >= 0.16
    out = df.loc[keep].copy()
    out["cal_p"] = cal_p[keep]
    out["model_id"] = m_idx[keep]
    out["fam_id"] = f_arr[keep]
    out["cls_id"] = out["canon_cls"].map(CLS_TO_ID).astype(np.int8)
    out["is_full"] = out["tile"].astype(str).isin(["full", "night_lags"]).astype(np.int8)
    out["is_3w"] = out["raw_cls"].astype(str).str.lower().isin(["tricycle", "awning-tricycle", "three-wheeler", "auto-rickshaw"]).astype(np.int8)
    return out, model_id_map, model_fam_map


@njit(cache=True, fastmath=True)
def _patch_appearance_jit(p1_u8: np.ndarray, p2_u8: np.ndarray) -> tuple[float, float, float, float]:
    h, w, _ = p1_u8.shape
    n = h * w
    g1 = np.empty(n, dtype=np.float32)
    g2 = np.empty(n, dtype=np.float32)
    diff = np.empty(n, dtype=np.float32)
    drg = np.empty(n, dtype=np.float32)
    dbg = np.empty(n, dtype=np.float32)
    s1 = 0.0
    s2 = 0.0
    k = 0
    for y in range(h):
        for x in range(w):
            b1 = float(p1_u8[y, x, 0])
            gr1 = float(p1_u8[y, x, 1])
            r1 = float(p1_u8[y, x, 2])
            b2 = float(p2_u8[y, x, 0])
            gr2 = float(p2_u8[y, x, 1])
            r2 = float(p2_u8[y, x, 2])
            l1 = 0.114 * b1 + 0.587 * gr1 + 0.299 * r1
            l2 = 0.114 * b2 + 0.587 * gr2 + 0.299 * r2
            g1[k] = l1
            g2[k] = l2
            diff[k] = l1 - l2
            drg[k] = (r1 - gr1) - (r2 - gr2)
            dbg[k] = (b1 - gr1) - (b2 - gr2)
            s1 += l1
            s2 += l2
            k += 1
    m1 = s1 / float(n)
    m2 = s2 / float(n)
    num = 0.0
    d1 = 0.0
    d2 = 0.0
    for i in range(n):
        z1 = g1[i] - m1
        z2 = g2[i] - m2
        num += z1 * z2
        d1 += z1 * z1
        d2 += z2 * z2
    zncc = num / (math.sqrt(d1 * d2) + 1e-6)

    # Lighting-invariant Sobel-like gradient magnitude NCC (handles cloud shadows & JPEG drift)
    e_num = 0.0
    e_d1 = 0.0
    e_d2 = 0.0
    if h >= 3 and w >= 3:
        for y in range(1, h - 1):
            row = y * w
            for x in range(1, w - 1):
                idx = row + x
                gx1 = g1[idx + 1] - g1[idx - 1]
                gy1 = g1[idx + w] - g1[idx - w]
                gx2 = g2[idx + 1] - g2[idx - 1]
                gy2 = g2[idx + w] - g2[idx - w]
                em1 = math.sqrt(gx1 * gx1 + gy1 * gy1)
                em2 = math.sqrt(gx2 * gx2 + gy2 * gy2)
                e_num += em1 * em2
                e_d1 += em1 * em1
                e_d2 += em2 * em2
    edge_ncc = e_num / (math.sqrt(e_d1 * e_d2) + 1e-6)

    med_g = float(np.median(diff))
    med_c1 = float(np.median(drg))
    med_c2 = float(np.median(dbg))
    for i in range(n):
        diff[i] = abs(diff[i] - med_g)
        drg[i] = abs(drg[i] - med_c1)
        dbg[i] = abs(dbg[i] - med_c2)
    mad_gray = float(np.median(diff))
    mad_c = 0.5 * (float(np.median(drg)) + float(np.median(dbg)))
    return zncc, mad_gray, mad_c, edge_ncc


def _patch_appearance_metrics(
    img1: np.ndarray,
    img2: np.ndarray,
    box: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Compute ZNCC, aligned grayscale MAD, YOLA chromaticity MAD, and gradient Edge-NCC."""
    h, w = img1.shape[:2]
    if img2.shape[:2] != (h, w):
        img2 = cv2.resize(img2, (w, h), interpolation=cv2.INTER_LINEAR)
    x1 = max(0, int(round(box[0])))
    y1 = max(0, int(round(box[1])))
    x2 = min(w, int(round(box[2])))
    y2 = min(h, int(round(box[3])))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return 0.0, 99.0, 99.0, 0.0
    return _patch_appearance_jit(img1[y1:y2, x1:x2], img2[y1:y2, x1:x2])


def _prune_strict_containment(
    dets: list[tuple[int, tuple[float, float, float, float], float]],
) -> tuple[list[tuple[int, tuple[float, float, float, float], float]], int]:
    """Unified Lean V3.5+ Stage 3A pruning: Same-Object (IoU>=0.45) or Strict Interior Containment.

    Handles both:
      1. 4W vs 2W cross-group interior FPs (preserves foreground & side-by-side lane-splitting motorcycles)
      2. Heavy-vehicle sub-parts (e.g., car box drawn on a truck cab)
    """
    if len(dets) <= 1:
        return dets, 0

    keep = [True] * len(dets)
    areas = [max(1.0, (b[2] - b[0]) * (b[3] - b[1])) for _, b, _ in dets]
    removed = 0

    # 1) Heavy-vehicle sub-part pruning: suppress smaller car boxes strictly inside bus/truck
    for i, (ci, bi, pi) in enumerate(dets):
        if ci not in (2, 3):
            continue
        for j, (cj, bj, pj) in enumerate(dets):
            if i == j or not keep[j] or cj != 0:
                continue
            if areas[j] >= 0.65 * areas[i]:
                continue
            iou_v = _iou_tuple(bj, bi)
            ios_v = _ios_tuple(bj, bi)
            if (iou_v >= 0.45 and pi >= pj * 0.75) or (ios_v >= 0.70 and bj[3] <= bi[3] + 3.0):
                keep[j] = False
                removed += 1

    # 2) Cross-group 4W vs 2W pruning: Same-Object (drop lower-score box) or Strict Interior Containment
    for i, (ci, bi, pi) in enumerate(dets):
        if not keep[i] or ci not in (0, 2, 3):
            continue
        for j, (cj, bj, pj) in enumerate(dets):
            if i == j or not keep[j] or cj != 1:
                continue
            iou_v = _iou_tuple(bj, bi)
            if iou_v >= 0.45:
                if pi >= pj:
                    keep[j] = False
                    removed += 1
                    continue
                else:
                    keep[i] = False
                    removed += 1
                    break
            if areas[j] < 0.70 * areas[i]:
                ios_v = _ios_tuple(bj, bi)
                if (
                    ios_v >= 0.80
                    and bj[3] <= bi[3] + 2.0
                    and bj[0] >= bi[0] - 2.0
                    and bj[2] <= bi[2] + 2.0
                ):
                    keep[j] = False
                    removed += 1

    # 3) Post-reclassification 2W vs 2W dedup (catches car->motorcycle overlaps with existing 2W boxes)
    moto_idxs = [idx for idx, (c, _, _) in enumerate(dets) if keep[idx] and c == 1]
    moto_idxs.sort(key=lambda idx: dets[idx][2], reverse=True)
    for pos_a, ia in enumerate(moto_idxs):
        if not keep[ia]:
            continue
        ba = dets[ia][1]
        wa = max(1.0, ba[2] - ba[0])
        cxa = 0.5 * (ba[0] + ba[2])
        for ib in moto_idxs[pos_a + 1 :]:
            if not keep[ib]:
                continue
            bb = dets[ib][1]
            if _iou_tuple(ba, bb) >= 0.45:
                keep[ib] = False
                removed += 1
                continue
            wb = max(1.0, bb[2] - bb[0])
            cxb = 0.5 * (bb[0] + bb[2])
            if _ios_tuple(ba, bb) >= 0.80 and abs(cxa - cxb) <= 0.40 * min(wa, wb):
                keep[ib] = False
                removed += 1

    return [d for d, k in zip(dets, keep) if k], removed


def _index_images_by_cam(images_dir_str: str) -> dict[int, dict[str, str]]:
    by_cam: dict[int, dict[str, str]] = {}
    if not (images_dir_str and os.path.isdir(images_dir_str)):
        return by_cam
    for root, _, files in os.walk(images_dir_str):
        for fn in files:
            if fn.lower().endswith((".jpg", ".jpeg", ".png")) and "_" in fn:
                try:
                    cid = int(fn.split("_", 1)[0])
                except ValueError:
                    continue
                by_cam.setdefault(cid, {})[fn] = os.path.join(root, fn)
    return by_cam


def _load_frame_from_dir_or_zip(
    cid: int,
    ts_int: int,
    images_dir_str: str,
    zf_obj: ZipFile | None,
    cam_fname_map: dict[str, str] | None = None,
) -> np.ndarray | None:
    ts_p = pd.Timestamp(int(ts_int), unit="us")
    fn = f"{cid}_{ts_p.strftime('%Y%m%d_%H%M%S')}.jpg"
    if cam_fname_map and fn in cam_fname_map:
        return cv2.imread(cam_fname_map[fn], cv2.IMREAD_COLOR)
    if images_dir_str:
        p1 = os.path.join(images_dir_str, str(cid), fn)
        if os.path.isfile(p1):
            return cv2.imread(p1, cv2.IMREAD_COLOR)
        p2 = os.path.join(images_dir_str, fn)
        if os.path.isfile(p2):
            return cv2.imread(p2, cv2.IMREAD_COLOR)
    if zf_obj is not None:
        for z_key in (f"cctv_images/{cid}/{fn}", f"Dataset_Clean_V1/cctv_images/{cid}/{fn}", f"{cid}/{fn}"):
            try:
                raw_bytes = zf_obj.read(z_key)
                arr = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                if arr is not None:
                    return arr
            except KeyError:
                continue
    return None


def fuse_and_filter_camera(
    cid: int,
    ts_list: list[int],
    hours_arr: list[int],
    roi_info: dict[str, Any],
    car_fit_df: pd.DataFrame,
    model_fam_map: dict[int, int],
    arr_ts_int: np.ndarray,
    arr_fw: np.ndarray,
    arr_fh: np.ndarray,
    arr_mid: np.ndarray,
    arr_cid: np.ndarray,
    arr_full: np.ndarray,
    arr_rawc: np.ndarray,
    arr_calp: np.ndarray,
    arr_xyxy: np.ndarray,
    images_dir_str: str = "",
    images_zip_str: str = "",
    bg_day_str: str = "",
    collect_stats: bool = True,
    cam_fname_map: dict[str, str] | None = None,
    bg_night_str: str = "",
    arr_is3w: np.ndarray | None = None,
    out_frame_consensus: list[float] | None = None,
    profile: str = "v35_5teacher",
    include_outside_roi: bool = False,
) -> tuple[
    list[list[tuple[int, tuple[float, float, float, float], float]]],
    list[list[str]],
    dict[str, int],
    np.ndarray,
    float,
    int,
    int,
]:
    """Run Cal-DETR + SAHI-IOS + NWD + ProbEn + Perspective + Week Static Trap + 4-Gate Parked Separation."""
    def_w, def_h = roi_info.get("img_size", [352, 288])
    fw_0 = int(arr_fw[0]) if len(arr_fw) else int(def_w)
    fh_0 = int(arr_fh[0]) if len(arr_fh) else int(def_h)
    rmask = build_roi_mask(roi_info, fw_0, fh_0)
    road_area = float(max(int(rmask.sum()), int(round(0.15 * fw_0 * fh_0))))

    x_left = np.zeros(fh_0, dtype=np.float64)
    x_right = np.full(fh_0, float(fw_0 - 1), dtype=np.float64)
    for yy in range(fh_0):
        xs = np.flatnonzero(rmask[yy])
        if len(xs):
            x_left[yy] = float(xs[0])
            x_right[yy] = float(xs[-1])

    def _is_curbside(bx: tuple[float, float, float, float]) -> bool:
        yb = max(0, min(fh_0 - 1, int(round(0.85 * bx[3] + 0.15 * bx[1]))))
        cx = 0.5 * (bx[0] + bx[2])
        span = x_right[yb] - x_left[yb]
        margin = min(cx - x_left[yb], x_right[yb] - cx)
        return margin <= max(18.0, 0.24 * span)

    law = fit_camera_perspective_law(car_fit_df, img_w=fw_0, img_h=fh_0)

    frame_slices: dict[int, tuple[int, int]] = {}
    if len(arr_ts_int):
        changes = np.flatnonzero(arr_ts_int[1:] != arr_ts_int[:-1]) + 1
        starts = np.concatenate(([0], changes))
        ends = np.concatenate((changes, [len(arr_ts_int)]))
        for s_i, e_i in zip(starts, ends):
            frame_slices[int(arr_ts_int[s_i])] = (int(s_i), int(e_i))

    n_models = max(max(model_fam_map.keys(), default=-1) + 1, 1)
    w_lut = np.ones((n_models, 4), dtype=np.float64)
    for mid, fid in model_fam_map.items():
        fw_dict = FAMILY_WEIGHTS.get(fid, FAMILY_WEIGHTS[FAM_COCO])
        for cn, cid_cls in CLS_TO_ID.items():
            w_lut[mid, cid_cls] = fw_dict[cn]

    per_frame_boxes: list[list[tuple[int, tuple[float, float, float, float], float]]] = []
    cam_stats = {"truck_to_car": 0, "car_to_moto": 0, "static_removed": 0, "curbside_parked": 0}

    for ts_int, hr in zip(ts_list, hours_arr):
        sl = frame_slices.get(int(ts_int))
        if sl is None:
            per_frame_boxes.append([])
            if out_frame_consensus is not None:
                out_frame_consensus.append(1.0)
            continue
        s_idx, e_idx = sl
        fw = int(arr_fw[s_idx])
        fh = int(arr_fh[s_idx])
        rmask_f = build_roi_mask(roi_info, fw, fh) if (fw, fh) != (fw_0, fh_0) else rmask

        idxs = np.arange(s_idx, e_idx)
        order = np.lexsort((-arr_calp[idxs], -arr_full[idxs]))
        idxs = idxs[order]

        kept_2w: list[list[tuple[tuple[float, float, float, float], int, float, float, int, int]]] = [[] for _ in range(n_models)]
        kept_4w: list[list[tuple[tuple[float, float, float, float], int, float, float, int, int]]] = [[] for _ in range(n_models)]

        # Stage 2A: Intra-Model Cross-View Dedup (1 expert = max 1 vote per vehicle for ProbEn independence)
        for k in idxs:
            mid = int(arr_mid[k])
            clid = int(arr_cid[k])
            cp = float(arr_calp[k])
            rc = float(arr_rawc[k])
            isf = int(arr_full[k])
            i3w = int(arr_is3w[k]) if arr_is3w is not None else 0
            bx = (float(arr_xyxy[k, 0]), float(arr_xyxy[k, 1]), float(arr_xyxy[k, 2]), float(arr_xyxy[k, 3]))
            if bx[2] <= bx[0] or bx[3] <= bx[1]:
                continue
            b_area_raw = (bx[2] - bx[0]) * (bx[3] - bx[1])
            if clid == 1:
                if not any(
                    _iou_tuple(bx, pb) >= 0.45
                    or _ios_tuple(bx, pb) >= 0.75
                    or (b_area_raw < 400.0 and _nwd_tuple(bx, pb, 8.0) >= 0.72)
                    for pb, *_ in kept_2w[mid]
                ):
                    kept_2w[mid].append((bx, clid, cp, rc, isf, i3w))
            else:
                if not any(
                    _iou_tuple(bx, pb) >= 0.45
                    or _ios_tuple(bx, pb) >= 0.75
                    or (b_area_raw < 400.0 and _nwd_tuple(bx, pb, 8.0) >= 0.72)
                    for pb, *_ in kept_4w[mid]
                ):
                    kept_4w[mid].append((bx, clid, cp, rc, isf, i3w))

        fused_dets: list[tuple[int, tuple[float, float, float, float], float]] = []
        n_kept_multi = 0
        n_kept_total = 0
        is_eve = hr >= 18

        for is_2w, bucket in ((True, kept_2w), (False, kept_4w)):
            all_dets = []
            for mid in range(n_models):
                for bx, clid, cp, rc, isf, i3w in bucket[mid]:
                    all_dets.append((cp * w_lut[mid, clid], mid, bx, clid, cp, rc, isf, i3w))
            if not all_dets:
                continue
            all_dets.sort(key=lambda x: x[0], reverse=True)

            clusters: list[dict[str, Any]] = []
            for _, mid, bx, clid, cp, rc, isf, i3w in all_dets:
                area = (bx[2] - bx[0]) * (bx[3] - bx[1])
                is_tiny = is_2w or (area < 400.0)
                c_nwd = 8.0
                thr = 0.44 if is_tiny else 0.45

                best_i = -1
                best_sim = 0.0
                for idx_c, cl in enumerate(clusters):
                    if mid in cl["models"]:
                        continue
                    ab = cl["avg"]
                    iou_v = _iou_tuple(bx, ab)
                    if is_tiny:
                        sim = max(iou_v, 0.82 * _nwd_tuple(bx, ab, c_nwd))
                    else:
                        ios_v = _ios_tuple(bx, ab)
                        sim = max(iou_v, 0.78 * ios_v if ios_v >= 0.78 else 0.0)
                    if sim >= thr and sim > best_sim:
                        best_sim = sim
                        best_i = idx_c

                if best_i >= 0:
                    cl = clusters[best_i]
                    cl["models"][mid] = (bx, clid, cp, rc, isf, i3w)
                    w_sum = 0.0
                    sx0 = sy0 = sx1 = sy1 = 0.0
                    for v_bx, _, v_cp, _, _, _ in cl["models"].values():
                        w_sum += v_cp
                        sx0 += v_bx[0] * v_cp
                        sy0 += v_bx[1] * v_cp
                        sx1 += v_bx[2] * v_cp
                        sy1 += v_bx[3] * v_cp
                    cl["avg"] = (sx0 / w_sum, sy0 / w_sum, sx1 / w_sum, sy1 / w_sum)
                else:
                    clusters.append({"models": {mid: (bx, clid, cp, rc, isf, i3w)}, "avg": bx})

            clusters.sort(key=lambda c: len(c["models"]) + max(v[2] for v in c["models"].values()), reverse=True)
            dedup: list[dict[str, Any]] = []
            for cl in clusters:
                ab = cl["avg"]
                ab_area = (ab[2] - ab[0]) * (ab[3] - ab[1])
                ab_w = max(1.0, ab[2] - ab[0])
                ab_cx = 0.5 * (ab[0] + ab[2])
                dup = False
                for p in dedup:
                    pb = p["avg"]
                    if _iou_tuple(ab, pb) >= 0.46:
                        dup = True
                        break
                    ios_v = _ios_tuple(ab, pb)
                    if is_2w:
                        pb_w = max(1.0, pb[2] - pb[0])
                        pb_cx = 0.5 * (pb[0] + pb[2])
                        if ios_v >= 0.80 and abs(ab_cx - pb_cx) <= 0.40 * min(ab_w, pb_w):
                            dup = True
                            break
                    else:
                        if ios_v >= 0.78 or (ab_area < 400.0 and _nwd_tuple(ab, pb, 7.0) >= 0.74):
                            dup = True
                            break
                if not dup:
                    dedup.append(cl)

            for cl in dedup:
                ab = cl["avg"]
                if profile != "v4_adapted" and not box_in_roi(ab[0], ab[1], ab[2], ab[3], rmask_f):
                    continue
                mods = cl["models"]
                n_m = len(mods)
                ell = L0
                cls_scores = [0.0, 0.0, 0.0, 0.0]
                fams_in_cl: set[int] = set()
                has_3w = False
                for mid, (bx, clid, cp, rc, isf, i3w) in mods.items():
                    fams_in_cl.add(model_fam_map.get(mid, FAM_COCO))
                    if i3w:
                        has_3w = True
                    w_mc = w_lut[mid, clid]
                    ell += w_mc * (_logit(cp) - L0)
                    cls_scores[clid] += w_mc * cp
                p_fused = _sigmoid(ell)

                area_scale = (fw * fh) / (352.0 * 288.0)
                len_scale = math.sqrt(max(0.1, area_scale))
                min_h_2w = 8.0 * len_scale
                min_h_4w = 7.0 * len_scale

                if n_m >= 2:
                    if profile == "v4_adapted":
                        has_anchor = bool(fams_in_cl & {FAM_COCO, FAM_VISDRONE, FAM_UVH26, FAM_V4_RFDETR, FAM_V4_YOLO})
                        thr_p = (0.27 if is_eve else 0.38) if has_anchor else (0.35 if is_eve else 0.45)
                    else:
                        has_anchor = bool(fams_in_cl & {FAM_COCO, FAM_VISDRONE, FAM_UVH26})
                        # Calibrated to L0 = logit(0.15) with keep>=0.16 (strictly positive corroboration)
                        thr_p = (0.27 if is_eve else 0.42) if has_anchor else (0.37 if is_eve else 0.50)
                    if p_fused < thr_p:
                        continue
                else:
                    solo_mid, (bx, clid, cp, rc, isf, i3w) = next(iter(mods.items()))
                    solo_fam = model_fam_map.get(solo_mid, FAM_COCO)
                    if solo_fam in (FAM_V4_RFDETR, FAM_V4_YOLO):
                        if is_2w:
                            if (ab[3] - ab[1]) < min_h_2w or rc < (0.45 if is_eve else 0.50):
                                continue
                        elif (ab[3] - ab[1]) < min_h_4w or rc < (0.48 if is_eve else 0.52):
                            continue
                    elif solo_fam in (FAM_RTDETR, FAM_STUDENT):
                        if profile == "v4_adapted" and solo_fam == FAM_RTDETR:
                            if is_2w and ((ab[3] - ab[1]) < min_h_2w or rc < (0.45 if is_eve else 0.50)):
                                continue
                            if (not is_2w) and ((ab[3] - ab[1]) < min_h_4w or rc < (0.48 if is_eve else 0.52)):
                                continue
                        else:
                            continue
                    elif solo_fam == FAM_BDD100K:
                        if not (is_eve and isf == 1 and rc >= 0.65 and not is_2w):
                            continue
                    elif solo_fam == FAM_VISDRONE:
                        if is_2w:
                            if (ab[3] - ab[1]) < min_h_2w or rc < (0.48 if is_eve else 0.56):
                                continue
                        else:
                            # Keep solo VisDrone cars strict at night (>=0.56) so wet-road reflections never inflate evening curve
                            if clid != 0 or (ab[3] - ab[1]) < min_h_4w or rc < (0.56 if is_eve else 0.52):
                                continue
                    elif solo_fam == FAM_UVH26:
                        if is_2w:
                            if (ab[3] - ab[1]) < min_h_2w or rc < (0.48 if is_eve else 0.56):
                                continue
                        elif not (isf == 1 and clid == 0 and rc >= (0.56 if is_eve else 0.58)):
                            continue
                    else:  # FAM_COCO
                        if isf != 1 or rc < (0.58 if is_2w else 0.68):
                            continue

                if is_2w:
                    best_clid = 1
                else:
                    best_clid = 0
                    if cls_scores[2] > cls_scores[best_clid]:
                        best_clid = 2
                    if cls_scores[3] > cls_scores[best_clid]:
                        best_clid = 3

                bw = max(1.0, ab[2] - ab[0])
                bh = max(1.0, ab[3] - ab[1])
                b_area = bw * bh
                ew, eh, e_area = expected_car_size(law, ab[3])

                if profile == "v4_adapted" and not box_in_roi_v4(
                    ab[0], ab[1], ab[2], ab[3], rmask_f, e_area=e_area, n_m=n_m, p_fused=p_fused, include_outside_roi=include_outside_roi
                ):
                    continue

                if best_clid == 0:
                    if (not has_3w) and ab[3] >= 0.35 * fh and bw < 0.52 * ew and b_area < 0.42 * e_area and (bh / bw) >= 1.40:
                        max_c = max(v[3] for v in mods.values())
                        if max_c < 0.65:
                            best_clid = 1
                            cam_stats["car_to_moto"] += 1
                elif best_clid in (2, 3):
                    # Stage 3B: Per-camera self-calibrated sanity floor (scale-invariant)
                    has_heavy_anchor = any(
                        (
                            (model_fam_map.get(mid, FAM_COCO) == FAM_COCO and v[1] == best_clid and v[3] >= 0.38)
                            or (model_fam_map.get(mid, FAM_COCO) == FAM_UVH26 and v[4] == 1 and v[1] == best_clid and v[3] >= 0.45)
                            or (model_fam_map.get(mid, FAM_COCO) == FAM_BDD100K and v[1] == best_clid and v[3] >= 0.40)
                            or (model_fam_map.get(mid, FAM_COCO) in (FAM_V4_RFDETR, FAM_V4_YOLO) and v[1] == best_clid and v[3] >= 0.42)
                            or (profile == "v4_adapted" and model_fam_map.get(mid, FAM_COCO) == FAM_RTDETR and v[1] == best_clid and v[3] >= 0.42)
                        )
                        for mid, v in mods.items()
                    )
                    same_cnt = sum(1 for v in mods.values() if v[1] == best_clid)
                    multi_same = (same_cnt >= 2) and (b_area >= 1.35 * e_area)
                    min_heavy_area = max(80.0 * area_scale, 1.15 * e_area)
                    if not (has_heavy_anchor or multi_same) or b_area < min_heavy_area:
                        best_clid = 0
                        cam_stats["truck_to_car"] += 1

                fused_dets.append((best_clid, ab, round(p_fused, 3)))
                n_kept_total += 1
                if n_m >= 2:
                    n_kept_multi += 1

        # Stage 3A: Unified Strict Containment Pruning + V4 Same-Class Foot-Point NMS
        fused_dets, n_pruned = _prune_strict_containment(fused_dets)
        if profile == "v4_adapted":
            fused_dets, n_fp_pruned = prune_v4_footpoint_nms(fused_dets)
            n_pruned += n_fp_pruned
        if n_pruned:
            cam_stats["containment_pruned"] = cam_stats.get("containment_pruned", 0) + n_pruned
        per_frame_boxes.append(fused_dets)
        if out_frame_consensus is not None:
            out_frame_consensus.append(round(float(n_kept_multi / n_kept_total), 4) if n_kept_total > 0 else 1.0)

    # Zero-cost per-camera OSD mask from BG plate (supports independent bg_day & bg_night paths)
    bg_day_bgr = cv2.imread(bg_day_str, cv2.IMREAD_COLOR) if (bg_day_str and os.path.isfile(bg_day_str)) else None
    bg_night_path = bg_night_str or (bg_day_str.replace("_bg.jpg", "_bg_night.jpg") if bg_day_str else "")
    bg_night_bgr = cv2.imread(bg_night_path, cv2.IMREAD_COLOR) if (bg_night_path and os.path.isfile(bg_night_path)) else None
    osd_mask = build_auto_osd_mask(bg_day_bgr, bg_night_bgr, fw_0, fh_0)
    has_osd = bool(osd_mask.any())

    # Stage 4: Two-Timescale Static Filter (Day Macro >= 25%, Night Macro >= 30% + Micro with P85 Jam Guard)
    def _build_macro_traps(frame_idxs: list[int], min_frac: float, min_abs: int) -> list[tuple[float, float, float, float]]:
        if len(frame_idxs) < max(8, min_abs):
            return []
        min_hits = max(min_abs, int(round(min_frac * len(frame_idxs))))
        clusters_t: list[dict[str, Any]] = []
        for fi_t in frame_idxs:
            for _, bx_t, _ in per_frame_boxes[fi_t]:
                matched = False
                for cl in clusters_t:
                    if _iou_tuple(bx_t, cl["proto"]) >= 0.68:
                        cl["frames"].add(fi_t)
                        matched = True
                        break
                if not matched:
                    clusters_t.append({"proto": bx_t, "frames": {fi_t}})
        return [cl["proto"] for cl in clusters_t if len(cl["frames"]) >= min_hits]

    day_idxs = [i for i, hr in enumerate(hours_arr) if 6 <= hr <= 17]
    night_idxs = [i for i, hr in enumerate(hours_arr) if hr >= 18]
    traps = _build_macro_traps(day_idxs, min_frac=0.25, min_abs=6)
    night_traps = _build_macro_traps(night_idxs, min_frac=0.30, min_abs=4)

    n_frames = len(ts_list)
    frame_counts = np.array([len(b) for b in per_frame_boxes], dtype=np.float32) if n_frames else np.zeros(1, dtype=np.float32)
    p85_jam_thr = max(10.0, float(np.percentile(frame_counts, 85)))
    det_labels: list[list[str]] = []
    cand_pairs: list[tuple[int, int, tuple[float, float, float, float], bool, list[int], list[int]]] = []
    needed_frame_idxs: set[int] = set()

    for fi in range(n_frames):
        dets_f = per_frame_boxes[fi]
        is_jam = len(dets_f) > p85_jam_thr
        is_night_f = hours_arr[fi] >= 18
        active_traps = (traps + night_traps) if is_night_f else traps
        lbls = ["active"] * len(dets_f)
        for di, (clid, bx, _) in enumerate(dets_f):
            bh_box = bx[3] - bx[1]
            if has_osd and bh_box <= 28.0:
                ox1, oy1 = max(0, int(round(bx[0]))), max(0, int(round(bx[1])))
                ox2, oy2 = min(fw_0, int(round(bx[2]))), min(fh_0, int(round(bx[3])))
                if ox2 > ox1 and oy2 > oy1 and float(osd_mask[oy1:oy2, ox1:ox2].mean()) >= 0.22:
                    lbls[di] = "static_trap"
                    continue
            if active_traps and any(_iou_tuple(bx, tb) >= 0.65 for tb in active_traps):
                lbls[di] = "static_trap"
                continue
            if clid == 1:
                continue
            is_curb = _is_curbside(bx)
            # P85 Jam Guard protects active road lanes only; curbside parked cars are still evaluated during jams
            if is_jam and (not is_curb):
                continue
            # Bus-stop guard: buses (clid==2) require 3-frame persistence (>=30 min) even at curbside
            eff_curb = is_curb and (clid != 2)
            prev_matches: list[int] = []
            next_matches: list[int] = []
            if fi > 0 and (ts_list[fi] - ts_list[fi - 1]) <= 1_500_000_000:
                for pi, (p_cl, p_bx, _) in enumerate(per_frame_boxes[fi - 1]):
                    if p_cl != 1 and _iou_tuple(bx, p_bx) >= 0.74:
                        prev_matches.append(pi)
            if fi + 1 < n_frames and (ts_list[fi + 1] - ts_list[fi]) <= 1_500_000_000:
                for ni, (n_cl, n_bx, _) in enumerate(per_frame_boxes[fi + 1]):
                    if n_cl != 1 and _iou_tuple(bx, n_bx) >= 0.74:
                        next_matches.append(ni)

            if eff_curb:
                if prev_matches or next_matches:
                    cand_pairs.append((fi, di, bx, True, prev_matches, next_matches))
                    needed_frame_idxs.add(fi)
                    if prev_matches:
                        needed_frame_idxs.add(fi - 1)
                    if next_matches:
                        needed_frame_idxs.add(fi + 1)
            else:
                if prev_matches and next_matches:
                    cand_pairs.append((fi, di, bx, False, prev_matches, next_matches))
                    needed_frame_idxs.update((fi - 1, fi, fi + 1))
        det_labels.append(lbls)

    has_dir = bool(images_dir_str and os.path.isdir(images_dir_str))
    has_zip = bool(images_zip_str and os.path.isfile(images_zip_str))
    if cand_pairs and (has_dir or has_zip):
        img_cache: dict[int, np.ndarray] = {}
        zf_obj = ZipFile(images_zip_str, "r") if (has_zip and not has_dir) else None
        try:
            for idx_n in sorted(needed_frame_idxs):
                arr = _load_frame_from_dir_or_zip(cid, ts_list[idx_n], images_dir_str, zf_obj, cam_fname_map)
                if arr is not None:
                    img_cache[idx_n] = arr
        finally:
            if zf_obj is not None:
                zf_obj.close()

        # Frozen-camera guard cache: skip adjacent frame comparisons when full-frame MAD < 2.5
        pair_mad_cache: dict[tuple[int, int], float] = {}

        def _adj_frame_moving(idx_a: int, idx_b: int) -> bool:
            key = (idx_a, idx_b) if idx_a < idx_b else (idx_b, idx_a)
            mad_v = pair_mad_cache.get(key)
            if mad_v is None:
                ia = img_cache[idx_a]
                ib = img_cache[idx_b]
                if ia.shape[:2] != ib.shape[:2]:
                    ib = cv2.resize(ib, (ia.shape[1], ia.shape[0]), interpolation=cv2.INTER_LINEAR)
                mad_v = float(cv2.absdiff(ia, ib).mean())
                pair_mad_cache[key] = mad_v
            return mad_v >= 2.5

        for fi, di, bx, is_curb, prev_m, next_m in cand_pairs:
            img_cur = img_cache.get(fi)
            if img_cur is None:
                continue
            if 6 <= hours_arr[fi] <= 17 and bg_day_bgr is not None:
                z_bg, m_bg, _, e_bg = _patch_appearance_metrics(img_cur, bg_day_bgr, bx)
                if (m_bg < 9.0 and z_bg >= 0.90) or (m_bg < 10.0 and e_bg >= 0.80):
                    det_labels[fi][di] = "static_trap"
                    continue

            same_prev = False
            if prev_m and (fi - 1) in img_cache and _adj_frame_moving(fi - 1, fi):
                img_prev = img_cache[fi - 1]
                for pi in prev_m:
                    avg_b = (
                        0.5 * (bx[0] + per_frame_boxes[fi - 1][pi][1][0]),
                        0.5 * (bx[1] + per_frame_boxes[fi - 1][pi][1][1]),
                        0.5 * (bx[2] + per_frame_boxes[fi - 1][pi][1][2]),
                        0.5 * (bx[3] + per_frame_boxes[fi - 1][pi][1][3]),
                    )
                    zncc, mg, mc, encc = _patch_appearance_metrics(img_prev, img_cur, avg_b)
                    if (zncc >= 0.76 and mg <= 8.5 and mc <= 6.0) or (encc >= 0.70 and mg <= 10.0):
                        same_prev = True
                        break

            same_next = False
            if next_m and (fi + 1) in img_cache and _adj_frame_moving(fi, fi + 1):
                img_next = img_cache[fi + 1]
                for ni in next_m:
                    avg_b = (
                        0.5 * (bx[0] + per_frame_boxes[fi + 1][ni][1][0]),
                        0.5 * (bx[1] + per_frame_boxes[fi + 1][ni][1][1]),
                        0.5 * (bx[2] + per_frame_boxes[fi + 1][ni][1][2]),
                        0.5 * (bx[3] + per_frame_boxes[fi + 1][ni][1][3]),
                    )
                    zncc, mg, mc, encc = _patch_appearance_metrics(img_next, img_cur, avg_b)
                    if (zncc >= 0.76 and mg <= 8.5 and mc <= 6.0) or (encc >= 0.70 and mg <= 10.0):
                        same_next = True
                        break

            if (is_curb and (same_prev or same_next)) or ((not is_curb) and same_prev and same_next):
                det_labels[fi][di] = "curbside_parked"

        img_cache.clear()

    return per_frame_boxes, det_labels, cam_stats, rmask, road_area, fw_0, fh_0


def _warmup_numba() -> None:
    """Compile Numba JIT kernels once in parent process before spawning workers."""
    if not HAS_NUMBA:
        return
    _ = _logit(0.5)
    _ = _sigmoid(0.0)
    b = (0.0, 0.0, 10.0, 10.0)
    _ = _iou_tuple(b, b)
    _ = _ios_tuple(b, b)
    _ = _nwd_tuple(b, b, 12.0)
    dummy = np.zeros((10, 10, 3), dtype=np.uint8)
    _ = _patch_appearance_jit(dummy, dummy)


def _process_one_camera(
    task: tuple[Any, ...],
) -> tuple[
    int,
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[tuple[str, str, int, int]],
    list[tuple[int, int, int, int, int, float, float, float, float, float]],
    dict[str, int],
]:
    """Run Cal-DETR + SAHI-IOS + NWD + ProbEn + Perspective + 4-Gate Parked Separation on one camera."""
    if cv2 is not None:
        cv2.setNumThreads(0)
    (
        cid,
        ts_list,
        hours_arr,
        roi_info,
        fg_map,
        car_fit_df,
        model_fam_map,
        images_dir_str,
        images_zip_str,
        bg_day_str,
        bg_night_str,
        cam_fname_map,
        collect_sqlite,
        collect_active,
        arr_ts_int,
        arr_fw,
        arr_fh,
        arr_mid,
        arr_cid,
        arr_full,
        arr_is3w,
        arr_rawc,
        arr_calp,
        arr_xyxy,
        profile,
        include_outside_roi,
    ) = task

    frame_consensus: list[float] = []
    per_frame_boxes, det_labels, cam_stats, rmask, road_area, fw_0, fh_0 = fuse_and_filter_camera(
        cid=cid,
        ts_list=ts_list,
        hours_arr=hours_arr,
        roi_info=roi_info,
        car_fit_df=car_fit_df,
        model_fam_map=model_fam_map,
        arr_ts_int=arr_ts_int,
        arr_fw=arr_fw,
        arr_fh=arr_fh,
        arr_mid=arr_mid,
        arr_cid=arr_cid,
        arr_full=arr_full,
        arr_rawc=arr_rawc,
        arr_calp=arr_calp,
        arr_xyxy=arr_xyxy,
        images_dir_str=images_dir_str,
        images_zip_str=images_zip_str,
        bg_day_str=bg_day_str,
        cam_fname_map=cam_fname_map,
        bg_night_str=bg_night_str,
        arr_is3w=arr_is3w,
        out_frame_consensus=frame_consensus,
        profile=profile,
        include_outside_roi=include_outside_roi,
    )

    out_rows: list[dict[str, Any]] = []
    parked_rows: list[dict[str, Any]] = []
    box_rows: list[tuple[str, str, int, int]] = []
    active_rows: list[tuple[int, int, int, int, int, float, float, float, float, float]] = []

    for fi, (ts_int, dets) in enumerate(zip(ts_list, per_frame_boxes)):
        counts = [0, 0, 0, 0]
        sup_static = 0
        trap_cnt = 0
        parked_cnt = 0
        canvas = np.zeros((fh_0, fw_0), dtype=np.uint8)
        ui_boxes: list[list[Any]] = []
        lbls = det_labels[fi]

        for (clid, bx, pf), status in zip(dets, lbls):
            if status == "static_trap":
                sup_static += 1
                trap_cnt += 1
                cam_stats["static_removed"] += 1
                continue
            if status == "curbside_parked":
                sup_static += 1
                parked_cnt += 1
                cam_stats["curbside_parked"] += 1
                if collect_sqlite:
                    ui_boxes.append([
                        "parked",
                        pf,
                        round(max(0.0, min(1.0, bx[0] / fw_0)), 4),
                        round(max(0.0, min(1.0, bx[1] / fh_0)), 4),
                        round(max(0.0, min(1.0, bx[2] / fw_0)), 4),
                        round(max(0.0, min(1.0, bx[3] / fh_0)), 4),
                    ])
                continue

            counts[clid] += 1
            if collect_active:
                active_rows.append((cid, int(ts_int), fw_0, fh_0, int(clid), round(bx[0], 2), round(bx[1], 2), round(bx[2], 2), round(bx[3], 2), float(pf)))
            if collect_sqlite:
                ui_boxes.append([
                    ID_TO_CLS[clid],
                    pf,
                    round(max(0.0, min(1.0, bx[0] / fw_0)), 4),
                    round(max(0.0, min(1.0, bx[1] / fh_0)), 4),
                    round(max(0.0, min(1.0, bx[2] / fw_0)), 4),
                    round(max(0.0, min(1.0, bx[3] / fh_0)), 4),
                ])
            x1 = max(0, min(fw_0 - 1, int(round(bx[0]))))
            y1 = max(0, min(fh_0 - 1, int(round(bx[1]))))
            x2 = max(x1 + 1, min(fw_0, int(round(bx[2]))))
            y2 = max(y1 + 1, min(fh_0, int(round(bx[3]))))
            canvas[y1:y2, x1:x2] = 255

        canvas[~rmask] = 0
        bbox_area = float((canvas > 0).sum())
        occ = round(min(1.0, bbox_area / max(road_area, 1.0)), 4)
        tot = counts[0] + counts[1] + counts[2] + counts[3]
        pcu = round(1.0 * counts[0] + 0.33 * counts[1] + 2.5 * counts[2] + 2.5 * counts[3], 2)
        ts_pd = pd.Timestamp(int(ts_int), unit="us")
        out_rows.append(
            {
                "cam_id": np.int64(cid),
                "timestamp": ts_pd,
                "car_count": np.int64(counts[0]),
                "motorcycle_count": np.int64(counts[1]),
                "bus_count": np.int64(counts[2]),
                "truck_count": np.int64(counts[3]),
                "total_vehicle_count": np.int64(tot),
                "pcu_score": float(pcu),
                "bbox_total_area": float(bbox_area),
                "road_roi_area": float(road_area),
                "road_occupancy_ratio": float(occ),
                "foreground_ratio": float(fg_map.get(int(ts_int), 0.0)),
                "filtered_static_boxes": np.int64(sup_static),
            }
        )
        parked_rows.append(
            {
                "cam_id": np.int64(cid),
                "timestamp": ts_pd,
                "curbside_parked_count": np.int64(parked_cnt),
                "static_trap_count": np.int64(trap_cnt),
                "frame_consensus_score": float(frame_consensus[fi]) if fi < len(frame_consensus) else 1.0,
            }
        )
        if collect_sqlite:
            frame_key = f"{cid}/{cid}_{ts_pd.strftime('%Y%m%d_%H%M%S')}.jpg"
            box_rows.append((frame_key, json.dumps(ui_boxes, separators=(",", ":")), int(tot), int(parked_cnt)))

    return cid, out_rows, parked_rows, box_rows, active_rows, cam_stats


def _bootstrap_ci(arr: np.ndarray, n_boot: int = 500) -> list[float]:
    if len(arr) == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(42)
    means = np.array([rng.choice(arr, size=len(arr), replace=True).mean() for _ in range(n_boot)])
    return [round(float(np.percentile(means, 2.5)), 3), round(float(np.percentile(means, 97.5)), 3)]


def _compute_fg_fallback(
    man: pd.DataFrame,
    rois: dict[int, dict[str, Any]],
    images_dir_str: str,
    images_zip_str: str,
    bg_dir: Path | None,
    workers: int,
    fname_map_by_cam: dict[int, dict[str, str]] | None = None,
) -> dict[int, dict[int, float]]:
    fg_by_cam: dict[int, dict[int, float]] = {}
    if not bg_dir or not bg_dir.is_dir():
        return fg_by_cam
    bg_cache: dict[int, tuple[np.ndarray | None, np.ndarray | None]] = {}
    for cid_raw in man["cam_id"].unique():
        cid_i = int(cid_raw)
        b_d = bg_dir / f"{cid_i}_bg.jpg"
        b_n = bg_dir / f"{cid_i}_bg_night.jpg"
        gd = cv2.imread(str(b_d), cv2.IMREAD_GRAYSCALE) if b_d.is_file() else None
        gn = cv2.imread(str(b_n), cv2.IMREAD_GRAYSCALE) if b_n.is_file() else None
        if gd is not None or gn is not None:
            bg_cache[cid_i] = (gd, gn)
    if not bg_cache:
        return fg_by_cam

    bright_col = "brightness_mean" if "brightness_mean" in man.columns else None
    glare_col = "glare_ratio" if "glare_ratio" in man.columns else None

    def _fg_cam(item: tuple[int, pd.DataFrame]) -> tuple[int, dict[int, float]]:
        cid_i, grp = item
        if cid_i not in bg_cache:
            return cid_i, {}
        b_day, b_ngt = bg_cache[cid_i]
        zf_obj = (
            ZipFile(images_zip_str, "r")
            if (images_zip_str and os.path.isfile(images_zip_str) and not (images_dir_str and os.path.isdir(images_dir_str)))
            else None
        )
        local_roi_cache: dict[tuple[int, int], np.ndarray] = {}
        local_osd_cache: dict[tuple[int, int], np.ndarray] = {}
        res_map: dict[int, float] = {}
        c_fmap = fname_map_by_cam.get(cid_i) if fname_map_by_cam else None
        try:
            for r in grp.itertuples(index=False):
                ts_int = int(r.ts_int)
                arr = _load_frame_from_dir_or_zip(cid_i, ts_int, images_dir_str, zf_obj, c_fmap)
                if arr is None:
                    res_map[ts_int] = 0.0
                    continue
                g_img = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
                fh, fw = g_img.shape[:2]
                rk = (fw, fh)
                if rk not in local_roi_cache:
                    local_roi_cache[rk] = build_roi_mask(rois.get(cid_i), fw, fh)
                    local_osd_cache[rk] = build_auto_osd_mask(b_day, b_ngt, fw, fh)
                bm = getattr(r, bright_col) if bright_col else None
                gr = getattr(r, glare_col) if glare_col else None
                res_map[ts_int] = compute_twilight_smooth_fg(
                    g_img,
                    b_day,
                    b_ngt,
                    local_roi_cache[rk],
                    brightness_mean=(None if bm is None or pd.isna(bm) else float(bm)),
                    glare_ratio=(None if gr is None or pd.isna(gr) else float(gr)),
                    osd_mask=local_osd_cache[rk],
                )
        finally:
            if zf_obj is not None:
                zf_obj.close()
        return cid_i, res_map

    cam_groups = list(man.groupby("cam_id", sort=True))
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(cam_groups)))) as pool:
        for cid_i, r_map in pool.map(_fg_cam, cam_groups):
            fg_by_cam[cid_i] = r_map
    return fg_by_cam


def run_all(args: argparse.Namespace) -> None:
    if cv2 is not None:
        cv2.setNumThreads(0)
    t0 = time.perf_counter()
    profile = getattr(args, "profile", "v35_5teacher")
    include_outside_roi = bool(getattr(args, "include_outside_roi", False))
    rois = load_rois(args.rois)
    man = pd.read_parquet(args.manifest)
    if "is_valid" in man.columns:
        man = man[man["is_valid"].astype(bool)].copy()
    man["timestamp"] = pd.to_datetime(man["timestamp"]).astype("datetime64[us]")
    if "hour" not in man.columns:
        man["hour"] = man["timestamp"].dt.hour
    keep_cols = ["cam_id", "timestamp", "hour"] + [c for c in ("brightness_mean", "glare_ratio") if c in man.columns]
    man = man[keep_cols].drop_duplicates(["cam_id", "timestamp"]).sort_values(["cam_id", "timestamp"]).reset_index(drop=True)

    wanted_c: set[int] | None = None
    if getattr(args, "cam_ids", "").strip():
        wanted_c = {int(x.strip()) for x in args.cam_ids.split(",") if x.strip()}
        man = man[man["cam_id"].isin(wanted_c)].reset_index(drop=True)
    if man.empty:
        raise ValueError(f"Manifest has 0 rows after filtering (cam_ids={args.cam_ids!r}).")
    man["ts_int"] = man["timestamp"].astype("int64")

    images_dir_str = str(args.images_dir) if args.images_dir and args.images_dir.exists() else ""
    images_zip_str = str(args.images_zip) if args.images_zip and args.images_zip.exists() else ""
    fname_map_by_cam = _index_images_by_cam(images_dir_str)
    if images_dir_str:
        n_idx = sum(len(v) for v in fname_map_by_cam.values())
        print(f"[IMG INDEX] Indexed {n_idx:,} image files across {len(fname_map_by_cam)} cameras.", flush=True)
        if n_idx == 0:
            print(f"[WARN] images-dir={images_dir_str} contains 0 indexed images; ZNCC parked & FG may degrade!", flush=True)

    n_cams = int(man["cam_id"].nunique())
    safe_workers = max(1, min(int(args.workers), os.cpu_count() or 4, n_cams))

    if args.fg_source and args.fg_source.exists():
        fg_df = pd.read_parquet(args.fg_source)[["cam_id", "timestamp", "foreground_ratio"]].copy()
        fg_df["timestamp"] = pd.to_datetime(fg_df["timestamp"]).astype("datetime64[us]")
        if wanted_c is not None:
            fg_df = fg_df[fg_df["cam_id"].isin(wanted_c)]
        fg_df["ts_int"] = fg_df["timestamp"].astype("int64")
        fg_by_cam: dict[int, dict[int, float]] = {}
        for cid, grp in fg_df.groupby("cam_id", sort=False):
            fg_by_cam[int(cid)] = dict(zip(grp["ts_int"].tolist(), grp["foreground_ratio"].astype(float).tolist()))
    else:
        print("[FG] Computing twilight-normalized foreground_ratio from images + bg_dir...", flush=True)
        fg_by_cam = _compute_fg_fallback(man, rois, images_dir_str, images_zip_str, args.bg_dir, safe_workers, fname_map_by_cam)

    cols_sel = ["cam_id", "timestamp", "img_w", "img_h", "model", "tile", "raw_cls", "canon_cls", "conf", "x1", "y1", "x2", "y2"]
    if HAS_POLARS:
        lf_parts = [pl.scan_parquet(str(args.teacher_raw)).select(cols_sel)]
        if args.student_raw and args.student_raw.exists():
            print(f"[LOAD-POLARS] Scanning {args.teacher_raw.name} + {args.student_raw.name}...", flush=True)
            lf_parts.append(pl.scan_parquet(str(args.student_raw)).select(cols_sel))
        else:
            print(f"[LOAD-POLARS] Scanning {args.teacher_raw.name} (teacher-only mode)...", flush=True)
        lf = pl.concat(lf_parts, how="vertical_relaxed")
        if wanted_c is not None:
            lf = lf.filter(pl.col("cam_id").is_in(list(wanted_c)))
        pl_comb = (
            lf.with_columns(
                pl.col("timestamp").cast(pl.Datetime("us")),
                pl.when(pl.col("raw_cls").cast(pl.String).str.to_lowercase().is_in(["pickup", "lcv"]))
                .then(pl.lit("car"))
                .otherwise(pl.col("canon_cls").cast(pl.String))
                .alias("canon_cls"),
            )
            .collect()
        )
        n_before = len(pl_comb)
        comb = pl_comb.to_pandas()
        del pl_comb
        comb["timestamp"] = pd.to_datetime(comb["timestamp"]).astype("datetime64[us]")
    else:
        parts = [pd.read_parquet(args.teacher_raw)]
        if args.student_raw and args.student_raw.exists():
            print(f"[LOAD] Loading {args.teacher_raw.name} + {args.student_raw.name}...", flush=True)
            parts.append(pd.read_parquet(args.student_raw))
        else:
            print(f"[LOAD] Loading {args.teacher_raw.name} (teacher-only mode)...", flush=True)
        comb = pd.concat(parts, ignore_index=True)
        del parts
        if wanted_c is not None:
            comb = comb[comb["cam_id"].isin(wanted_c)].reset_index(drop=True)
        comb["timestamp"] = pd.to_datetime(comb["timestamp"]).astype("datetime64[us]")
        comb["canon_cls"] = np.where(
            comb["raw_cls"].astype(str).str.lower().isin(["pickup", "lcv"]),
            "car",
            comb["canon_cls"],
        )
        n_before = len(comb)

    comb, model_id_map, model_fam_map = calibrate_boxes_vectorized(comb, profile=profile)
    comb["ts_int"] = comb["timestamp"].astype("int64")
    comb = comb.sort_values(["cam_id", "ts_int"], kind="mergesort")
    print(
        f"[CALIBRATE] Filtered {n_before:,} -> {len(comb):,} boxes "
        f"(models={list(model_id_map.keys())}, numba={HAS_NUMBA}, polars={HAS_POLARS}) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    cam_slices: dict[int, tuple[int, int]] = {}
    c_arr = comb["cam_id"].to_numpy(dtype=np.int64)
    if len(c_arr):
        ch = np.flatnonzero(c_arr[1:] != c_arr[:-1]) + 1
        st = np.concatenate(([0], ch))
        en = np.concatenate((ch, [len(c_arr)]))
        for s_i, e_i in zip(st, en):
            cam_slices[int(c_arr[s_i])] = (int(s_i), int(e_i))

    g_ts_int = comb["ts_int"].to_numpy(dtype=np.int64)
    g_fw = comb["img_w"].to_numpy(dtype=np.int32)
    g_fh = comb["img_h"].to_numpy(dtype=np.int32)
    g_mid = comb["model_id"].to_numpy(dtype=np.int16)
    g_fam = comb["fam_id"].to_numpy(dtype=np.int8)
    g_cid = comb["cls_id"].to_numpy(dtype=np.int8)
    g_full = comb["is_full"].to_numpy(dtype=np.int8)
    g_is3w = comb["is_3w"].to_numpy(dtype=np.int8)
    g_rawc = comb["conf"].to_numpy(dtype=np.float32)
    g_calp = comb["cal_p"].to_numpy(dtype=np.float32)
    g_xyxy = comb[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float32)
    g_not_large_raw = ~comb["raw_cls"].astype(str).str.lower().isin(["pickup", "lcv", "van"]).to_numpy(dtype=bool)

    collect_sqlite = not args.skip_sqlite
    collect_active = args.save_active_boxes is not None

    tasks = []
    for cid, m_grp in man.groupby("cam_id", sort=True):
        cid_i = int(cid)
        sl = cam_slices.get(cid_i)
        if sl is None:
            s_i, e_i = 0, 0
            car_fit_df = pd.DataFrame()
        else:
            s_i, e_i = sl
            sub_mask = (
                (g_cid[s_i:e_i] == 0)
                & g_not_large_raw[s_i:e_i]
                & (np.isin(g_fam[s_i:e_i], [FAM_COCO, FAM_UVH26]))
                & (g_rawc[s_i:e_i] >= 0.35)
            )
            if not sub_mask.any():
                sub_mask = (g_cid[s_i:e_i] == 0) & g_not_large_raw[s_i:e_i] & (g_rawc[s_i:e_i] >= 0.35)
            if not sub_mask.any():
                sub_mask = (g_cid[s_i:e_i] == 0) & (g_rawc[s_i:e_i] >= 0.35)
            car_fit_df = pd.DataFrame(
                {
                    "conf": g_rawc[s_i:e_i][sub_mask],
                    "x1": g_xyxy[s_i:e_i, 0][sub_mask],
                    "y1": g_xyxy[s_i:e_i, 1][sub_mask],
                    "x2": g_xyxy[s_i:e_i, 2][sub_mask],
                    "y2": g_xyxy[s_i:e_i, 3][sub_mask],
                }
            )
        bg_path = args.bg_dir / f"{cid_i}_bg.jpg" if args.bg_dir else None
        bg_str = str(bg_path) if (bg_path and bg_path.exists()) else ""
        bg_n_path = args.bg_dir / f"{cid_i}_bg_night.jpg" if args.bg_dir else None
        bg_n_str = str(bg_n_path) if (bg_n_path and bg_n_path.exists()) else ""
        tasks.append(
            (
                cid_i,
                m_grp["ts_int"].tolist(),
                m_grp["hour"].astype(int).tolist(),
                rois.get(cid_i, {}),
                fg_by_cam.get(cid_i, {}),
                car_fit_df,
                model_fam_map,
                images_dir_str,
                images_zip_str,
                bg_str,
                bg_n_str,
                fname_map_by_cam.get(cid_i, {}),
                collect_sqlite,
                collect_active,
                g_ts_int[s_i:e_i],
                g_fw[s_i:e_i],
                g_fh[s_i:e_i],
                g_mid[s_i:e_i],
                g_cid[s_i:e_i],
                g_full[s_i:e_i],
                g_is3w[s_i:e_i],
                g_rawc[s_i:e_i],
                g_calp[s_i:e_i],
                g_xyxy[s_i:e_i],
                profile,
                include_outside_roi,
            )
        )

    del comb
    _warmup_numba()
    t_proc = time.perf_counter()
    all_rows: list[dict[str, Any]] = []
    all_parked: list[dict[str, Any]] = []
    all_box_rows: list[tuple[str, str, int, int]] = []
    all_active_rows: list[tuple[int, int, int, int, int, float, float, float, float, float]] = []
    agg_stats = {"truck_to_car": 0, "car_to_moto": 0, "containment_pruned": 0, "static_removed": 0, "curbside_parked": 0}

    if safe_workers <= 1 or len(tasks) <= 1:
        for task in tasks:
            _, c_rows, c_parked, c_boxes, c_act, c_stats = _process_one_camera(task)
            all_rows.extend(c_rows)
            all_parked.extend(c_parked)
            all_box_rows.extend(c_boxes)
            all_active_rows.extend(c_act)
            for k_s, v_s in c_stats.items():
                agg_stats[k_s] += v_s
    else:
        with ProcessPoolExecutor(max_workers=safe_workers, mp_context=mp.get_context("spawn")) as pool:
            for _, c_rows, c_parked, c_boxes, c_act, c_stats in pool.map(_process_one_camera, tasks):
                all_rows.extend(c_rows)
                all_parked.extend(c_parked)
                all_box_rows.extend(c_boxes)
                all_active_rows.extend(c_act)
                for k_s, v_s in c_stats.items():
                    agg_stats[k_s] += v_s

    print(
        f"[FUSE+PARKED] Processed {len(tasks)} cameras ({len(all_rows)} rows, workers={safe_workers}) "
        f"in {time.perf_counter()-t_proc:.1f}s | stats={agg_stats}",
        flush=True,
    )

    if collect_active and args.save_active_boxes is not None:
        act_cols = ["cam_id", "ts_int", "img_w", "img_h", "cls_id", "x1", "y1", "x2", "y2", "p_fused"]
        act_df = pd.DataFrame(all_active_rows, columns=act_cols)
        if not act_df.empty:
            act_df["cam_id"] = act_df["cam_id"].astype(np.int64)
            act_df["ts_int"] = act_df["ts_int"].astype(np.int64)
            act_df["img_w"] = act_df["img_w"].astype(np.int32)
            act_df["img_h"] = act_df["img_h"].astype(np.int32)
            act_df["cls_id"] = act_df["cls_id"].astype(np.int8)
            for c_f in ("x1", "y1", "x2", "y2", "p_fused"):
                act_df[c_f] = act_df[c_f].astype(np.float32)
        _atomic_to_parquet(act_df, args.save_active_boxes)
        print(f"[ACTIVE CACHE] Saved {len(act_df):,} ProbEn active boxes -> {args.save_active_boxes}", flush=True)
        del act_df, all_active_rows

    v3_df = pd.DataFrame(all_rows)[CONTRACT_COLS].sort_values(["cam_id", "timestamp"]).reset_index(drop=True)
    v3_df["timestamp"] = pd.to_datetime(v3_df["timestamp"]).astype("datetime64[us]")
    for col in ("cam_id", "car_count", "motorcycle_count", "bus_count", "truck_count", "total_vehicle_count", "filtered_static_boxes"):
        v3_df[col] = v3_df[col].astype("int64")
    for col in ("pcu_score", "bbox_total_area", "road_roi_area", "road_occupancy_ratio", "foreground_ratio"):
        v3_df[col] = v3_df[col].astype("float64")

    assert len(v3_df) == len(man), f"Expected {len(man)} rows, got {len(v3_df)}"
    assert int(v3_df.isna().sum().sum()) == 0, "Contract failure: null values in v3_df"
    assert float(v3_df["road_occupancy_ratio"].max()) <= 1.0, "Contract failure: occupancy > 1.0"

    out_root = args.out_root
    track_b_fin = out_root / "track_b_distill_student" / "final_v3_outputs"
    track_a_dir = out_root / "track_a_verify_60k"
    track_b_fin.mkdir(parents=True, exist_ok=True)
    track_a_dir.mkdir(parents=True, exist_ok=True)

    # Atomic save curbside parked summary parquet
    parked_df = pd.DataFrame(all_parked).sort_values(["cam_id", "timestamp"]).reset_index(drop=True)
    parked_df["timestamp"] = pd.to_datetime(parked_df["timestamp"]).astype("datetime64[us]")
    parked_df["cam_id"] = parked_df["cam_id"].astype("int64")
    parked_df["curbside_parked_count"] = parked_df["curbside_parked_count"].astype("int64")
    parked_df["static_trap_count"] = parked_df["static_trap_count"].astype("int64")
    for p in (out_root / "curbside_parked_events.parquet", track_b_fin / "curbside_parked_events.parquet"):
        _atomic_to_parquet(parked_df, p)

    # Save Review UI SQLite index unless --skip-sqlite
    if collect_sqlite:
        sqlite_path = args.review_boxes_db
        sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        sqlite_tmp = sqlite_path.with_suffix(".sqlite.tmp")
        if sqlite_tmp.exists():
            sqlite_tmp.unlink()
        with closing(sqlite3.connect(sqlite_tmp)) as conn:
            conn.execute("CREATE TABLE frames (key TEXT PRIMARY KEY, boxes TEXT, active_total INTEGER, parked_count INTEGER)")
            conn.executemany("INSERT INTO frames (key, boxes, active_total, parked_count) VALUES (?, ?, ?, ?)", all_box_rows)
            conn.commit()
        os.replace(sqlite_tmp, sqlite_path)
        print(f"[SQLITE] Saved {len(all_box_rows)} frame box records -> {sqlite_path}", flush=True)

    # Atomic save vehicle_counts_v3.parquet & sample to both top-level and track_b final_v3_outputs
    sample_df = v3_df[v3_df["cam_id"].isin([26, 136, 137, 150, 546])].reset_index(drop=True)
    for p in (out_root / "vehicle_counts_v3.parquet", track_b_fin / "vehicle_counts_v3.parquet"):
        _atomic_to_parquet(v3_df, p)
    for p in (out_root / "vehicle_counts_sample_v3.parquet", track_b_fin / "vehicle_counts_sample_v3.parquet"):
        _atomic_to_parquet(sample_df, p)

    # Friend comparison CSV
    friend_df = pd.read_parquet(args.friend_parquet)
    friend_df["timestamp"] = pd.to_datetime(friend_df["timestamp"]).astype("datetime64[us]")
    if wanted_c is not None:
        friend_df = friend_df[friend_df["cam_id"].isin(wanted_c)].reset_index(drop=True)
    cmp_df = friend_df.merge(v3_df, on=["cam_id", "timestamp"], suffixes=("_old", "_v3"))
    cmp_df["delta_total"] = cmp_df["total_vehicle_count_v3"] - cmp_df["total_vehicle_count_old"]
    cmp_df["delta_truck"] = cmp_df["truck_count_old"] - cmp_df["truck_count_v3"]
    _atomic_to_csv(cmp_df, track_b_fin / "student_vs_friend_full_diff.csv")

    # Build zero-null full_60029_verification_diff.parquet (using real frame_consensus_score when Cleanlab skipped)
    prev_diff_path = track_a_dir / "full_60029_verification_diff.parquet"
    if prev_diff_path.exists():
        prev_diff = pd.read_parquet(prev_diff_path)[["cam_id", "timestamp", "cleanlab_quality_score"]].copy()
        prev_diff["timestamp"] = pd.to_datetime(prev_diff["timestamp"]).astype("datetime64[us]")
        if wanted_c is not None:
            prev_diff = prev_diff[prev_diff["cam_id"].isin(wanted_c)]
    else:
        prev_diff = parked_df[["cam_id", "timestamp", "frame_consensus_score"]].rename(
            columns={"frame_consensus_score": "cleanlab_quality_score"}
        )

    f = (
        friend_df.merge(
            v3_df[["cam_id", "timestamp", "car_count", "motorcycle_count", "bus_count", "truck_count", "total_vehicle_count", "pcu_score"]].rename(
                columns={
                    "car_count": "ver_car",
                    "motorcycle_count": "ver_motorcycle",
                    "bus_count": "ver_bus",
                    "truck_count": "ver_truck",
                    "total_vehicle_count": "ver_total",
                    "pcu_score": "ver_pcu",
                }
            ),
            on=["cam_id", "timestamp"],
            how="left",
        )
        .merge(parked_df[["cam_id", "timestamp", "curbside_parked_count", "static_trap_count"]], on=["cam_id", "timestamp"], how="left")
        .merge(prev_diff, on=["cam_id", "timestamp"], how="left")
    )

    for vc in ("ver_car", "ver_motorcycle", "ver_bus", "ver_truck", "ver_total", "ver_pcu"):
        f[vc] = f[vc].fillna(0.0).astype("float64")
    f["curbside_parked_count"] = f["curbside_parked_count"].fillna(0).astype("int64")
    f["static_trap_count"] = f["static_trap_count"].fillna(0).astype("int64")
    f["cleanlab_quality_score"] = f["cleanlab_quality_score"].fillna(1.0).round(4)

    f["diff_car"] = f["ver_car"] - f["car_count"]
    f["diff_moto"] = f["ver_motorcycle"] - f["motorcycle_count"]
    f["diff_bus"] = f["ver_bus"] - f["bus_count"]
    f["diff_truck"] = f["truck_count"] - f["ver_truck"]
    f["diff_total"] = f["ver_total"] - f["total_vehicle_count"]
    f["abs_diff_total"] = f["diff_total"].abs()

    # Genuine Cleanlab disagreement flag (only when Cleanlab flagged AND Friend vs V3.4 actually diverges)
    f["cleanlab_issue_flag"] = (f["cleanlab_quality_score"] < 0.42) & ((f["abs_diff_total"] >= 3) | (f["diff_truck"].abs() >= 2))
    f["missing_vehicle_flag"] = (
        ((f["total_vehicle_count"] == 0) & (f["ver_total"] >= 1))
        | ((f["diff_total"] >= 2) & ((f["diff_total"] / f["ver_total"].clip(lower=1.0)) >= 0.20))
        | (f["diff_moto"] >= 2)
    )
    f["overcount_flag"] = ((-f["diff_total"]) >= 6) & (((-f["diff_total"]) / f["total_vehicle_count"].clip(lower=1.0)) >= 0.40)
    f["truck_swap_flag"] = (f["diff_truck"] >= 2) & (f["truck_count"] >= 2 * f["ver_truck"].clip(lower=1.0))
    f["any_verified_issue"] = f["missing_vehicle_flag"] | f["overcount_flag"] | f["truck_swap_flag"] | f["cleanlab_issue_flag"]
    f["dispute_score"] = (
        f["abs_diff_total"]
        + 2.5 * f["diff_truck"].clip(lower=0.0)
        + 8.0 * f["missing_vehicle_flag"].astype(float)
        + 6.0 * f["overcount_flag"].astype(float)
        + 5.0 * (1.0 - f["cleanlab_quality_score"]) * f["cleanlab_issue_flag"].astype(float)
    ).round(2)

    assert int(f["ver_total"].isna().sum()) == 0, "ver_total still has NaNs!"
    _atomic_to_parquet(f, prev_diff_path)

    all_issues = f[f["any_verified_issue"]].sort_values(["dispute_score", "abs_diff_total"], ascending=False).reset_index(drop=True)
    for p in (track_a_dir / "full_60029_all_issues_list.csv", out_root / "full_60029_all_issues_list.csv"):
        _atomic_to_csv(all_issues, p)

    # Export 50/50 Stratified + Disputed VLM Evaluation Sample interleaved 1:1 row-by-row
    # (guarantees exact 50/50 balance for ANY --max-frames, including Canary head(8) and Full head(500))
    half_top = max(1, args.top_vlm // 2)
    half_strat = max(1, args.top_vlm - half_top)
    disp_pool = f[f["dispute_score"] > 0].sort_values(["dispute_score", "cleanlab_quality_score"], ascending=[False, True]).head(half_top).copy()
    disp_pool["vlm_stratum"] = "DISPUTED_TOP"
    picked_keys = set(zip(disp_pool["cam_id"].astype(int), disp_pool["timestamp"]))
    rem_mask = [(int(c), t) not in picked_keys for c, t in zip(f["cam_id"], f["timestamp"])]
    rem = f.loc[rem_mask].copy()
    rem["hour_bin"] = pd.cut(pd.to_datetime(rem["timestamp"]).dt.hour, bins=[-1, 11, 17, 18, 24], labels=["am", "pm", "twi", "night"])
    strat_parts = []
    per_bin = max(1, half_strat // 4)
    for _, grp in rem.groupby("hour_bin", observed=True):
        take_n = min(len(grp), per_bin)
        if take_n > 0:
            strat_parts.append(grp.sample(n=take_n, random_state=42))
    strat_pool = pd.concat(strat_parts) if strat_parts else rem.head(half_strat).copy()
    if len(strat_pool) < half_strat and len(rem) > len(strat_pool):
        rem_left = rem.drop(strat_pool.index, errors="ignore")
        if not rem_left.empty:
            extra = rem_left.sample(n=min(half_strat - len(strat_pool), len(rem_left)), random_state=42)
            strat_pool = pd.concat([strat_pool, extra])
    strat_pool = strat_pool.head(half_strat).reset_index(drop=True).copy()
    strat_pool["vlm_stratum"] = "STRATIFIED_100CAM"
    if "hour_bin" in strat_pool.columns:
        strat_pool = strat_pool.drop(columns=["hour_bin"])

    d_reset = disp_pool.reset_index(drop=True)
    s_reset = strat_pool.reset_index(drop=True)
    n_pair = min(len(d_reset), len(s_reset))
    inter_parts = []
    if n_pair > 0:
        d_sub = d_reset.iloc[:n_pair].copy()
        s_sub = s_reset.iloc[:n_pair].copy()
        d_sub["_ord"] = np.arange(0, 2 * n_pair, 2)
        s_sub["_ord"] = np.arange(1, 2 * n_pair, 2)
        inter_parts.append(pd.concat([d_sub, s_sub], ignore_index=True).sort_values("_ord").drop(columns=["_ord"]))
    if len(d_reset) > n_pair:
        inter_parts.append(d_reset.iloc[n_pair:])
    if len(s_reset) > n_pair:
        inter_parts.append(s_reset.iloc[n_pair:])
    vlm_df_out = pd.concat(inter_parts, ignore_index=True) if inter_parts else pd.DataFrame(columns=list(f.columns) + ["vlm_stratum"])
    _atomic_to_csv(vlm_df_out, track_a_dir / "top_disputed_for_vlm.csv")

    cam_sum = (
        f.groupby("cam_id", as_index=False)
        .agg(
            frames=("timestamp", "count"),
            friend_mean_tot=("total_vehicle_count", "mean"),
            ver_mean_tot=("ver_total", "mean"),
            mean_abs_diff=("abs_diff_total", "mean"),
            missing_pct=("missing_vehicle_flag", lambda s: round(100.0 * s.mean(), 2)),
            overcount_pct=("overcount_flag", lambda s: round(100.0 * s.mean(), 2)),
            truck_swap_pct=("truck_swap_flag", lambda s: round(100.0 * s.mean(), 2)),
            curbside_parked_sum=("curbside_parked_count", "sum"),
            cleanlab_mean_q=("cleanlab_quality_score", "mean"),
            friend_truck_sum=("truck_count", "sum"),
            ver_truck_sum=("ver_truck", "sum"),
        )
        .sort_values("mean_abs_diff", ascending=False)
    )
    _atomic_to_csv(cam_sum, track_a_dir / "camera_verification_summary_100.csv")

    # Summary JSON (NaN-safe for Canary subsets)
    s_old_18 = friend_df[friend_df["timestamp"].dt.hour == 18]["foreground_ratio"]
    s_v3_18 = v3_df[v3_df["timestamp"].dt.hour == 18]["foreground_ratio"]
    old_18 = float(s_old_18.mean()) if not s_old_18.empty else 0.0
    v3_18 = float(s_v3_18.mean()) if not s_v3_18.empty else 0.0
    summary = {
        "pipeline_version": "V3.5_LeanUniversal_5Expert_ProbEn_Containment_TwoTimescale",
        "rows": int(len(v3_df)),
        "nulls": int(v3_df.isna().sum().sum()),
        "max_occupancy_ratio": round(float(v3_df["road_occupancy_ratio"].max()), 4),
        "hour_18_fg_old": round(old_18, 4),
        "hour_18_fg_v3": round(v3_18, 4),
        "curbside_parked_total": int(parked_df["curbside_parked_count"].sum()),
        "curbside_parked_frames": int((parked_df["curbside_parked_count"] > 0).sum()),
        "static_trap_total": int(parked_df["static_trap_count"].sum()),
        "friend_missing_vehicle_frames": int(f["missing_vehicle_flag"].sum()),
        "totals": {
            col: {"old": int(friend_df[col].sum()), "v3": int(v3_df[col].sum())}
            for col in ("car_count", "motorcycle_count", "bus_count", "truck_count", "total_vehicle_count")
        },
        "verified_issues_count": int(len(all_issues)),
    }
    _atomic_write_text(json.dumps(summary, indent=2), out_root / "v3_summary_report.json")

    # VLM Ground-Truth Evaluation Report (NaN-safe)
    vlm_pq = out_root / "track_a_vlm_judge" / "vlm_audit_results.parquet"
    if vlm_pq.exists():
        vlm = pd.read_parquet(vlm_pq)
        vlm["timestamp"] = pd.to_datetime(vlm["timestamp"]).astype("datetime64[us]")
        m = vlm.merge(v3_df, on=["cam_id", "timestamp"], how="left").dropna(subset=["total_vehicle_count", "vlm_total"])
        if not m.empty:
            f_err = np.abs(m["friend_total"] - m["vlm_total"]).to_numpy(dtype=float)
            a_valid = m["ver_total"].notna()
            a_err = np.abs(m.loc[a_valid, "ver_total"] - m.loc[a_valid, "vlm_total"]).to_numpy(dtype=float)
            b_err = np.abs(m["total_vehicle_count"] - m["vlm_total"]).to_numpy(dtype=float)
            vlm_rep = {
                "n_vlm_verified": int(len(m)),
                "friend_vs_vlm_mae": round(float(f_err.mean()), 3),
                "friend_vs_vlm_mae_ci95": _bootstrap_ci(f_err),
                "friend_within_3_pct": round(float((f_err <= 3).mean() * 100.0), 2),
                "track_a_raw_wbf_vs_vlm_mae": round(float(a_err.mean()), 3) if len(a_err) else None,
                "track_a_raw_wbf_vs_vlm_mae_ci95": _bootstrap_ci(a_err) if len(a_err) else None,
                "v34_proben_sahi_vs_vlm_mae": round(float(b_err.mean()), 3),
                "v34_proben_sahi_vs_vlm_mae_ci95": _bootstrap_ci(b_err),
                "v34_proben_sahi_within_3_pct": round(float((b_err <= 3).mean() * 100.0), 2),
                "friend_truck_sum": int(m["friend_truck"].sum()),
                "v34_truck_sum": int(m["truck_count"].sum()),
                "vlm_truck_sum": int(m["vlm_truck"].sum()),
            }
            _atomic_write_text(json.dumps(vlm_rep, indent=2), out_root / "track_a_vlm_judge" / "vlm_ground_truth_accuracy_report.json")
            print(f"[VLM] {json.dumps(vlm_rep)}", flush=True)

    print(
        f"[DONE ALL] Total elapsed: {time.perf_counter()-t0:.1f}s | issues={len(all_issues)} "
        f"| missing_by_friend={int(f['missing_vehicle_flag'].sum())} | curbside_parked={int(parked_df['curbside_parked_count'].sum())} "
        f"| summary={json.dumps(summary['totals'])}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    base = Path(__file__).resolve().parents[1]
    out_def = base / "colab_v3_outputs"
    rebuild_root = base.parents[1] / "BKK-Pulse-rebuild"
    review_db = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "BKKPulseReview" / "v32-boxes.sqlite"
    p = argparse.ArgumentParser(description="BKK-Pulse V3.4 ProbEn+SAHI+NWD+CalDETR+CurbParked Post-Processor")
    p.add_argument("--teacher-raw", type=Path, default=out_def / "track_a_verify_60k" / "raw_verifier_boxes_60029.parquet")
    p.add_argument("--student-raw", type=Path, default=None, help="Optional student_raw_boxes_60029.parquet.")
    p.add_argument("--rois", type=Path, default=Path(__file__).resolve().parent / "camera_rois_fixed.json")
    p.add_argument("--friend-parquet", type=Path, default=base / "BKK_Pulse_Colab_Outputs" / "vehicle_counts.parquet")
    p.add_argument("--manifest", type=Path, default=rebuild_root / "Dataset_Clean_V1" / "image_quality_manifest.parquet")
    p.add_argument("--fg-source", type=Path, default=None, help="Optional precomputed parquet for foreground_ratio; computed from bg_dir if omitted.")
    p.add_argument("--images-dir", type=Path, default=None, help="Unpacked CCTV images directory (preferred on Colab).")
    p.add_argument("--images-zip", type=Path, default=base.parent / "BKK-Pulse_Drive" / "Dataset_Clean_V2_Final" / "cctv_images.zip")
    p.add_argument("--bg-dir", type=Path, default=rebuild_root / "data" / "median_backgrounds")
    p.add_argument("--review-boxes-db", type=Path, default=review_db)
    p.add_argument("--skip-sqlite", action="store_true")
    p.add_argument("--save-active-boxes", type=Path, default=None, help="Optional path to cache ProbEn active boxes for fast Track B distillation.")
    p.add_argument("--cam-ids", type=str, default="", help="Optional comma-separated camera IDs for Canary testing.")
    p.add_argument("--top-vlm", type=int, default=2500)
    p.add_argument("--out-root", type=Path, default=out_def)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--profile", choices=["v35_5teacher", "v4_adapted"], default="v35_5teacher")
    p.add_argument("--include-outside-roi", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_all(parse_args())