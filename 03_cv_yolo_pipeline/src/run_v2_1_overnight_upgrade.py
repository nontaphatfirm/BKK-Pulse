"""Non-destructive V2.1 Overnight Upgrade Runner & Full 100-Camera Visual Audit Package.

Runs end-to-end without overwriting any canonical `data/` files or `runs/annotated_frames/`:
  - Phase 0: Builds `data/v2_1_candidate/camera_rois_v2_1.json` (cam 1815 keeps ground-road polygon 0 only).
  - Phase A: Computes unified non-glare + dynamic-taillight structural `foreground_ratio` on all 60,029 frames.
  - Phase B: Runs 6-expert GPU `RobustTrafficDetector` with per-camera checkpoints on `13,208` target frames
             (`cam 1815` all 593 frames + all `hour >= 18` night frames across 100 cameras).
  - Phase C: Merges full 60,029-row `vehicle_counts_v2_1.parquet` and computes strictly monotonic
             structural-floor `analytics_traffic_metrics_v2_1.parquet`.
  - Phase D: Renders all 13,208 individual annotated JPGs to `runs/annotated_frames_v2_1/`, plus an
             interactive side-by-side `review_gallery.html`, 5 summary PNG grids, and `AUDIT_REPORT.md`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from robust_detector import (  # noqa: E402
    CANONICAL_ID_TO_NAME,
    DetectionResult,
    RobustTrafficDetector,
    _filter_osd_text_rows,
    _high_contrast_text_strokes,
    compute_highpass_map,
    compute_robust_foreground_ratio,
    draw_detections,
)

CLEAN_DIR = PROJECT_ROOT / "Dataset_Clean_V1"
BG_DIR = PROJECT_ROOT / "data" / "median_backgrounds"
CANON_ROIS_PATH = PROJECT_ROOT / "data" / "camera_rois.json"
CANON_VC_PATH = PROJECT_ROOT / "data" / "vehicle_counts.parquet"
CANON_AN_PATH = PROJECT_ROOT / "data" / "analytics_traffic_metrics.parquet"
MANIFEST_PATH = CLEAN_DIR / "image_quality_manifest.parquet"
OLD_ANN_DIR = PROJECT_ROOT / "runs" / "annotated_frames"

CAND_DIR = PROJECT_ROOT / "data" / "v2_1_candidate"
CAND_ROIS_PATH = CAND_DIR / "camera_rois_v2_1.json"
STEP_A_PATH = CAND_DIR / "step_a_all60k_fg.parquet"
CKPT_DIR = CAND_DIR / "checkpoints"
BOX_CACHE_DIR = CAND_DIR / "boxes_cache"
VC_OUT_PATH = CAND_DIR / "vehicle_counts_v2_1.parquet"
AN_OUT_PATH = CAND_DIR / "analytics_traffic_metrics_v2_1.parquet"

ANN_V2_1_DIR = PROJECT_ROOT / "runs" / "annotated_frames_v2_1"
REVIEW_DIR = PROJECT_ROOT / "runs" / "v2_1_review"

VC_COLUMNS = [
    "cam_id",
    "timestamp",
    "car_count",
    "motorcycle_count",
    "bus_count",
    "truck_count",
    "total_vehicle_count",
    "pcu_score",
    "bbox_total_area",
    "road_roi_area",
    "road_occupancy_ratio",
    "foreground_ratio",
    "filtered_static_boxes",
]

AN_COLUMNS = [
    "cam_id",
    "timestamp",
    "pcu_score",
    "composite_density",
    "congestion_index",
    "congestion_index_smooth",
    "low_visibility_flag",
    "visual_rain_flag",
    "wet_road_flag",
    "rain_severity_score",
]


def _fast_osd_mask(img_bgr: np.ndarray, static_osd: np.ndarray, band: np.ndarray) -> np.ndarray:
    b, g, r = cv2.split(img_bgr)
    green_stroke = (g.astype(np.int16) - np.maximum(r, b).astype(np.int16) > 30) & (g > 110)
    stroke = _high_contrast_text_strokes(img_bgr, hi=175, lo=40, diff_thresh=24)
    raw = ((stroke | green_stroke | static_osd) & band).astype(np.uint8)
    return _filter_osd_text_rows(raw, static_osd=static_osd, green_stroke=green_stroke, has_bg=True)


def run_phase_0() -> Path:
    """Create non-destructive candidate `camera_rois_v2_1.json` fixing cam 1815 ROI."""
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    BOX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ANN_V2_1_DIR.mkdir(parents=True, exist_ok=True)
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)

    payload = json.loads(CANON_ROIS_PATH.read_text(encoding="utf-8"))
    r1815 = payload["cameras"]["1815"]
    if len(r1815["polygons_px"]) > 1:
        poly0_px = r1815["polygons_px"][0]
        poly0_norm = r1815["polygons_norm"][0]
        w, h = int(r1815["img_size"][0]), int(r1815["img_size"][1])
        m = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(m, [np.array(poly0_px, dtype=np.int32)], 1)
        area_px = int(m.sum())
        r1815["polygons_px"] = [poly0_px]
        r1815["polygons_norm"] = [poly0_norm]
        r1815["num_polygons"] = 1
        r1815["vertex_counts"] = [len(poly0_px)]
        r1815["road_area_px"] = area_px
        r1815["road_area_ratio"] = round(area_px / float(w * h), 4)
    CAND_ROIS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Phase 0] Saved candidate ROI config -> {CAND_ROIS_PATH}", flush=True)
    return CAND_ROIS_PATH


def run_phase_a(resume: bool = True) -> pd.DataFrame:
    """Compute unified non-glare + dynamic-taillight `foreground_ratio` on all 60,029 frames."""
    if resume and STEP_A_PATH.is_file():
        existing = pd.read_parquet(STEP_A_PATH)
        if len(existing) == 60029 and "foreground_ratio_v2_1" in existing.columns:
            print(f"[Phase A] Resuming from cached {STEP_A_PATH} ({len(existing):,} rows)", flush=True)
            return existing

    t0 = time.perf_counter()
    vc = pd.read_parquet(CANON_VC_PATH)[["cam_id", "timestamp", "foreground_ratio"]]
    man = pd.read_parquet(MANIFEST_PATH)[
        ["cam_id", "timestamp", "hour", "brightness_mean", "glare_ratio", "clean_rel_path", "clean_filename"]
    ]
    rois = json.loads(CAND_ROIS_PATH.read_text(encoding="utf-8"))["cameras"]

    df = vc.merge(man, on=["cam_id", "timestamp"], how="left").sort_values(["cam_id", "timestamp"]).reset_index(drop=True)
    df["t_s"] = pd.to_datetime(df["timestamp"]).astype("datetime64[s]").astype("int64")

    def process_cam(cid_grp: tuple[int, pd.DataFrame]) -> pd.DataFrame:
        cid, grp = cid_grp
        grp = grp.reset_index(drop=True)
        r = rois.get(str(cid))
        bg_d = cv2.imread(str(BG_DIR / f"{cid}_bg.jpg"))
        bg_n = cv2.imread(str(BG_DIR / f"{cid}_bg_night.jpg"))

        paths = grp["clean_rel_path"].tolist()
        bgrs: list[np.ndarray] = []
        for rel in paths:
            im = cv2.imread(str(CLEAN_DIR / rel))
            if im is None:
                raise FileNotFoundError(f"Missing image: {CLEAN_DIR / rel}")
            bgrs.append(im)

        h, w = bgrs[0].shape[:2]
        if bg_d is not None and bg_d.shape[:2] != (h, w):
            bg_d = cv2.resize(bg_d, (w, h), interpolation=cv2.INTER_AREA)
        if bg_n is not None and bg_n.shape[:2] != (h, w):
            bg_n = cv2.resize(bg_n, (w, h), interpolation=cv2.INTER_AREA)

        if r is not None and r.get("polygons_norm"):
            roi_mask = np.zeros((h, w), dtype=np.uint8)
            for poly in r["polygons_norm"]:
                pts = [[max(0, min(w - 1, int(round(px * w)))), max(0, min(h - 1, int(round(py * h))))] for px, py in poly]
                if len(pts) >= 3:
                    cv2.fillPoly(roi_mask, [np.array(pts, dtype=np.int32)], 255)
            roi_area = float((roi_mask > 0).sum())
        else:
            roi_mask = None
            roi_area = float(h * w)

        static_osd = np.zeros((h, w), dtype=bool)
        for bg in (bg_d, bg_n):
            if bg is not None:
                static_osd |= _high_contrast_text_strokes(bg, hi=170, lo=40, diff_thresh=22)
        band = np.zeros((h, w), dtype=bool)
        band[: int(0.12 * h), :] = True
        band[int(0.84 * h) :, :] = True

        gd = cv2.cvtColor(bg_d, cv2.COLOR_BGR2GRAY).astype(np.float32) if bg_d is not None else None
        hp_d = compute_highpass_map(gd) if gd is not None else None
        hp_n = compute_highpass_map(bg_n) if bg_n is not None else None

        grays = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in bgrs]
        hps = [compute_highpass_map(g) for g in grays]

        ts_arr = grp["t_s"].to_numpy()
        hours = grp["hour"].to_numpy()
        glare_arr = grp["glare_ratio"].to_numpy()
        bright_arr = grp["brightness_mean"].to_numpy()

        new_fgs: list[float] = []
        n = len(grp)
        for i in range(n):
            t_cur = int(ts_arr[i])
            p_idx = i - 1 if i > 0 and 60 < (t_cur - int(ts_arr[i - 1])) <= 1800 else None
            n_idx = i + 1 if i + 1 < n and 60 < (int(ts_arr[i + 1]) - t_cur) <= 1800 else None
            is_ng = bool(hours[i] >= 18 or bright_arr[i] < 90.0 or (glare_arr[i] > 0.045 and bright_arr[i] < 115.0))
            osd = _fast_osd_mask(bgrs[i], static_osd, band)
            fg_val = compute_robust_foreground_ratio(
                gray_img=grays[i],
                bg_day=bg_d,
                bg_night=bg_n,
                roi_mask=roi_mask,
                valid_mask=(osd == 0),
                road_roi_area=roi_area,
                is_night_or_glare=is_ng,
                prev_img=bgrs[p_idx] if p_idx is not None else None,
                next_img=bgrs[n_idx] if n_idx is not None else None,
                hp_img=hps[i],
                gray_day=gd,
                hp_day=hp_d,
                hp_night=hp_n,
                hp_prev=hps[p_idx] if p_idx is not None else None,
                hp_next=hps[n_idx] if n_idx is not None else None,
                img_bgr=bgrs[i],
            )
            new_fgs.append(fg_val)

        out = grp[["cam_id", "timestamp"]].copy()
        out["foreground_ratio_v2_1"] = new_fgs
        return out

    groups = [(int(c), g) for c, g in df.groupby("cam_id", sort=True)]
    with ThreadPoolExecutor(max_workers=8) as ex:
        parts = list(ex.map(process_cam, groups))

    res = pd.concat(parts, ignore_index=True).sort_values(["cam_id", "timestamp"]).reset_index(drop=True)
    res.to_parquet(STEP_A_PATH, index=False)
    print(f"[Phase A] Computed unified non-glare FG on {len(res):,} frames in {time.perf_counter() - t0:.1f}s -> {STEP_A_PATH}", flush=True)
    return res


def run_phase_b(
    resume: bool = True,
    yolo_batch: int = 16,
    chunk_size: int = 64,
    cam_filter: set[int] | None = None,
) -> None:
    """Run 6-expert GPU inference on `cam 1815` (all frames) + all `hour >= 18` night frames."""
    vc_keys = pd.read_parquet(CANON_VC_PATH)[["cam_id", "timestamp"]]
    man = pd.read_parquet(MANIFEST_PATH)[
        ["cam_id", "timestamp", "hour", "clean_rel_path", "clean_filename"]
    ].merge(vc_keys, on=["cam_id", "timestamp"], how="inner").sort_values(["cam_id", "timestamp"]).reset_index(drop=True)
    target = man[(man["cam_id"] == 1815) | (man["hour"] >= 18)].copy()
    if cam_filter:
        target = target[target["cam_id"].isin(cam_filter)].copy()

    cam_ids_ordered = sorted(target["cam_id"].unique().tolist(), key=lambda c: (0 if c == 1815 else 1, c))
    total_cams = len(cam_ids_ordered)
    total_target_frames = len(target)

    # Quick check whether anything still needs GPU inference before loading 6 models.
    pending_cams: list[int] = []
    for cid in cam_ids_ordered:
        n_exp = int((target["cam_id"] == cid).sum())
        ckpt_p = CKPT_DIR / f"cam_{cid}.parquet"
        box_p = BOX_CACHE_DIR / f"cam_{cid}.npz"
        if resume and ckpt_p.is_file() and box_p.is_file():
            try:
                if len(pd.read_parquet(ckpt_p)) == n_exp:
                    continue
            except Exception:
                pass
        pending_cams.append(cid)

    if not pending_cams:
        print(f"[Phase B] All {total_cams} camera checkpoints complete ({total_target_frames:,} frames)!", flush=True)
        return

    print(
        f"[Phase B] Starting GPU 6-expert run: {len(pending_cams)}/{total_cams} cameras remaining "
        f"(total target={total_target_frames:,} frames)...",
        flush=True,
    )
    t_start = time.perf_counter()
    det = RobustTrafficDetector(roi_path=CAND_ROIS_PATH)

    done_frames = total_target_frames - int(target[target["cam_id"].isin(pending_cams)].shape[0])
    run_frames_done = 0
    t_gpu_start = time.perf_counter()

    for idx, cid in enumerate(cam_ids_ordered, start=1):
        sub = target[target["cam_id"] == cid].sort_values("timestamp").reset_index(drop=True)
        n_cam = len(sub)
        ckpt_p = CKPT_DIR / f"cam_{cid}.parquet"
        box_p = BOX_CACHE_DIR / f"cam_{cid}.npz"

        if cid not in pending_cams:
            continue

        t_cam = time.perf_counter()
        results: list[DetectionResult] = []
        paths = [CLEAN_DIR / p for p in sub["clean_rel_path"].tolist()]
        cids_arg = [int(cid)] * n_cam
        hours_arg = [int(h) for h in sub["hour"].tolist()]

        for s in range(0, n_cam, chunk_size):
            e = min(n_cam, s + chunk_size)
            chunk_res = det.predict_batch(
                paths[s:e],
                conf=0.25,
                cam_ids=cids_arg[s:e],
                hours=hours_arg[s:e],
                use_temporal_gate=True,
                yolo_batch=yolo_batch,
                num_workers=4,
                return_images=False,
            )
            results.extend(chunk_res)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        rows: list[dict[str, Any]] = []
        all_boxes: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []
        all_cids: list[np.ndarray] = []
        offsets = [0]
        sup_static_arr = np.zeros((n_cam,), dtype=np.int32)
        sup_roi_arr = np.zeros((n_cam,), dtype=np.int32)
        roi_polys: list[list[list[int]]] = []

        for i, (row_m, res) in enumerate(zip(sub.itertuples(index=False), results)):
            c_cnt = int(res.counts.get("car", 0))
            m_cnt = int(res.counts.get("motorcycle", 0))
            b_cnt = int(res.counts.get("bus", 0))
            t_cnt = int(res.counts.get("truck", 0))
            tot_cnt = c_cnt + m_cnt + b_cnt + t_cnt
            pcu = 1.0 * c_cnt + 0.33 * m_cnt + 2.5 * b_cnt + 1.5 * t_cnt
            rows.append(
                {
                    "cam_id": int(cid),
                    "timestamp": pd.Timestamp(row_m.timestamp),
                    "car_count": c_cnt,
                    "motorcycle_count": m_cnt,
                    "bus_count": b_cnt,
                    "truck_count": t_cnt,
                    "total_vehicle_count": tot_cnt,
                    "pcu_score": float(round(pcu, 4)),
                    "bbox_total_area": float(res.bbox_total_area),
                    "road_roi_area": float(res.road_roi_area),
                    "road_occupancy_ratio": float(res.road_occupancy_ratio),
                    "foreground_ratio": float(res.foreground_ratio),
                    "filtered_static_boxes": int(res.suppressed_static_count),
                }
            )
            n_b = int(len(res.scores))
            if n_b > 0:
                all_boxes.append(res.boxes_xyxy.astype(np.float32))
                all_scores.append(res.scores.astype(np.float32))
                all_cids.append(res.class_ids.astype(np.int16))
            offsets.append(offsets[-1] + n_b)
            sup_static_arr[i] = int(res.suppressed_static_count)
            sup_roi_arr[i] = int(res.suppressed_roi_count)
            if not roi_polys and res.roi_polygons_px:
                roi_polys = res.roi_polygons_px

        ckpt_df = pd.DataFrame(rows)
        ckpt_df["timestamp"] = pd.to_datetime(ckpt_df["timestamp"]).astype("datetime64[us]")
        tmp_ckpt = ckpt_p.with_suffix(".parquet.tmp")
        ckpt_df.to_parquet(tmp_ckpt, index=False)
        tmp_ckpt.replace(ckpt_p)

        cat_boxes = np.concatenate(all_boxes, axis=0) if all_boxes else np.zeros((0, 4), dtype=np.float32)
        cat_scores = np.concatenate(all_scores, axis=0) if all_scores else np.zeros((0,), dtype=np.float32)
        cat_cids = np.concatenate(all_cids, axis=0) if all_cids else np.zeros((0,), dtype=np.int16)

        tmp_box = BOX_CACHE_DIR / f"cam_{cid}.tmp.npz"
        np.savez_compressed(
            tmp_box,
            filenames=np.array(sub["clean_filename"].tolist(), dtype=str),
            boxes_xyxy=cat_boxes,
            scores=cat_scores,
            class_ids=cat_cids,
            offsets=np.array(offsets, dtype=np.int32),
            sup_static=sup_static_arr,
            sup_roi=sup_roi_arr,
            roi_polys_json=np.array(json.dumps(roi_polys), dtype=str),
        )
        tmp_box.replace(box_p)

        done_frames += n_cam
        run_frames_done += n_cam
        dt_cam = time.perf_counter() - t_cam
        elapsed_gpu = time.perf_counter() - t_gpu_start
        fps = run_frames_done / max(elapsed_gpu, 1e-6)
        rem_frames = max(0, total_target_frames - done_frames)
        eta_hr = (rem_frames / max(fps, 1e-3)) / 3600.0
        print(
            f"[Phase B] cam {cid:4d} ({idx:3d}/{total_cams}) | n={n_cam:3d} | {dt_cam:5.1f}s ({n_cam/max(dt_cam,1e-3):.2f} fps) | "
            f"done={done_frames:,}/{total_target_frames:,} | elapsed={(time.perf_counter()-t_start)/3600:.2f}h | ETA={eta_hr:.2f}h",
            flush=True,
        )

    del det
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _floored_qnorm(df: pd.DataFrame, vals: pd.Series, floor: float, q: float = 0.99) -> np.ndarray:
    s = df.assign(_v=vals.to_numpy(dtype=float)).groupby("cam_id")["_v"].transform(
        lambda x: max(float(x.quantile(q)), floor)
    )
    return np.clip(vals.to_numpy(dtype=float) / s.to_numpy(dtype=float), 0.0, 1.0)


def run_phase_c(step_a_df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge 60,029-row candidate `vehicle_counts_v2_1.parquet` + compute `analytics_traffic_metrics_v2_1.parquet`."""
    t0 = time.perf_counter()
    if step_a_df is None:
        step_a_df = pd.read_parquet(STEP_A_PATH)

    canon_vc = pd.read_parquet(CANON_VC_PATH).sort_values(["cam_id", "timestamp"]).reset_index(drop=True)
    canon_an = pd.read_parquet(CANON_AN_PATH).sort_values(["cam_id", "timestamp"]).reset_index(drop=True)

    # 1. Start from canonical VC with Phase A unified foreground_ratio across all 60,029 rows
    vc_v21 = canon_vc.merge(step_a_df[["cam_id", "timestamp", "foreground_ratio_v2_1"]], on=["cam_id", "timestamp"], how="left")
    vc_v21["foreground_ratio"] = vc_v21["foreground_ratio_v2_1"].astype(float)
    vc_v21 = vc_v21.drop(columns=["foreground_ratio_v2_1"])

    # 2. Overwrite the 13,208 GPU-reprocessed rows from Phase B checkpoints
    ckpt_files = sorted(CKPT_DIR.glob("cam_*.parquet"))
    if not ckpt_files:
        raise RuntimeError(f"No Phase B checkpoints found in {CKPT_DIR}")
    ckpt_df = pd.concat([pd.read_parquet(p) for p in ckpt_files], ignore_index=True)
    ckpt_df["cam_id"] = ckpt_df["cam_id"].astype("int64")
    ckpt_df["timestamp"] = pd.to_datetime(ckpt_df["timestamp"]).astype("datetime64[us]")
    ckpt_df = ckpt_df.drop_duplicates(subset=["cam_id", "timestamp"], keep="last")

    vc_idx = vc_v21.set_index(["cam_id", "timestamp"])
    ck_idx = ckpt_df.set_index(["cam_id", "timestamp"])
    common_idx = vc_idx.index.intersection(ck_idx.index)
    update_cols = [c for c in VC_COLUMNS if c not in ("cam_id", "timestamp")]
    vc_idx.loc[common_idx, update_cols] = ck_idx.loc[common_idx, update_cols]
    vc_v21 = vc_idx.reset_index()[VC_COLUMNS].sort_values(["cam_id", "timestamp"]).reset_index(drop=True)

    # Enforce canonical dtypes
    for ic in ("cam_id", "car_count", "motorcycle_count", "bus_count", "truck_count", "total_vehicle_count", "filtered_static_boxes"):
        vc_v21[ic] = vc_v21[ic].astype("int64")
    for fc in ("pcu_score", "bbox_total_area", "road_roi_area", "road_occupancy_ratio", "foreground_ratio"):
        vc_v21[fc] = vc_v21[fc].astype("float64")
    vc_v21["timestamp"] = pd.to_datetime(vc_v21["timestamp"]).astype("datetime64[us]")
    vc_v21.to_parquet(VC_OUT_PATH, index=False)

    # 3. Compute Monotonic Structural-Floor V2.1 Analytics
    df = vc_v21.copy()
    pcu = (
        1.0 * df["car_count"].astype(float)
        + 0.33 * df["motorcycle_count"].astype(float)
        + 2.5 * df["bus_count"].astype(float)
        + 1.5 * df["truck_count"].astype(float)
    )
    rho_bbox = np.clip(df["road_occupancy_ratio"].astype(float), 0.0, 1.0)
    rho_fg = np.clip(df["foreground_ratio"].astype(float), 0.0, 1.0)

    bbox_norm = _floored_qnorm(df, rho_bbox, floor=0.38, q=0.99)
    pcu_norm = _floored_qnorm(df, pcu, floor=20.0, q=0.99)
    fg_norm = _floored_qnorm(df, rho_fg, floor=0.32, q=0.99)

    yolo_sig = np.maximum(pcu_norm, bbox_norm)
    comp_base = 0.35 * pcu_norm + 0.35 * bbox_norm + 0.30 * fg_norm
    comp = np.maximum(comp_base, 0.90 * fg_norm + 0.10 * yolo_sig)

    df["pcu_score"] = pcu.astype("float64")
    df["composite_density"] = comp.astype("float64")
    p99_comp = df.groupby("cam_id")["composite_density"].transform(lambda s: max(float(s.quantile(0.99)), 0.88))
    df["congestion_index"] = np.clip((df["composite_density"] / p99_comp) * 100.0, 0.0, 100.0).astype("float64")

    df["_date"] = df["timestamp"].dt.date
    df["congestion_index_smooth"] = (
        df.set_index("timestamp")
        .groupby(["cam_id", "_date"], sort=False)["congestion_index"]
        .rolling("30min", min_periods=1)
        .mean()
        .to_numpy(dtype="float64")
    )

    rain_cols = ["cam_id", "timestamp", "low_visibility_flag", "visual_rain_flag", "wet_road_flag", "rain_severity_score"]
    an_v21 = df[
        ["cam_id", "timestamp", "pcu_score", "composite_density", "congestion_index", "congestion_index_smooth"]
    ].merge(canon_an[rain_cols], on=["cam_id", "timestamp"], how="left")
    an_v21 = an_v21[AN_COLUMNS].sort_values(["cam_id", "timestamp"]).reset_index(drop=True)
    an_v21.to_parquet(AN_OUT_PATH, index=False)

    print(
        f"[Phase C] Merged {len(vc_v21):,} rows (updated {len(ckpt_df):,} GPU rows) in {time.perf_counter()-t0:.1f}s -> "
        f"{VC_OUT_PATH.name} & {AN_OUT_PATH.name}",
        flush=True,
    )
    return vc_v21, an_v21


def _ci_bar_color(ci_val: float) -> tuple[int, int, int]:
    """BGR banner color by congestion severity (green <25, amber 25-50, orange 50-75, red >=75)."""
    if ci_val < 25.0:
        return (35, 115, 35)
    if ci_val < 50.0:
        return (25, 120, 145)
    if ci_val < 75.0:
        return (25, 95, 185)
    return (35, 35, 165)


def _stamp_metrics_bar(ann_img: np.ndarray, text: str, bg_color: tuple[int, int, int]) -> np.ndarray:
    h, w = ann_img.shape[:2]
    bar_h = 24
    out = np.zeros((h + bar_h, w, 3), dtype=np.uint8)
    out[:bar_h, :] = bg_color
    out[bar_h:, :] = ann_img
    cv2.putText(out, text, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _render_cam_jpgs(args: tuple[int, pd.DataFrame]) -> int:
    cid, cam_df = args
    box_p = BOX_CACHE_DIR / f"cam_{cid}.npz"
    if not box_p.is_file():
        return 0
    z = np.load(box_p, allow_pickle=False)
    fnames = [str(x) for x in z["filenames"]]
    boxes_all = z["boxes_xyxy"]
    scores_all = z["scores"]
    cids_all = z["class_ids"]
    offsets = z["offsets"]
    sup_static = z["sup_static"]
    sup_roi = z["sup_roi"]
    roi_polys = json.loads(str(z["roi_polys_json"]))

    row_by_fn = {r.clean_filename: r for r in cam_df.itertuples(index=False)}
    out_cam_dir = ANN_V2_1_DIR / str(cid)
    out_cam_dir.mkdir(parents=True, exist_ok=True)

    rendered = 0
    for idx, fn in enumerate(fnames):
        row = row_by_fn.get(fn)
        if row is None:
            continue
        raw_bgr = cv2.imread(str(CLEAN_DIR / row.clean_rel_path))
        if raw_bgr is None:
            continue
        s0, s1 = int(offsets[idx]), int(offsets[idx + 1])
        b_slice = boxes_all[s0:s1]
        sc_slice = scores_all[s0:s1]
        cl_slice = cids_all[s0:s1]
        cnt_dict: dict[str, int] = {}
        for c_id in cl_slice:
            cname = CANONICAL_ID_TO_NAME[int(c_id)]
            cnt_dict[cname] = cnt_dict.get(cname, 0) + 1

        det_res = DetectionResult(
            boxes_xyxy=b_slice,
            scores=sc_slice,
            class_ids=cl_slice,
            class_names=dict(CANONICAL_ID_TO_NAME),
            support_counts=np.ones((len(sc_slice),), dtype=np.int64),
            suppressed_static_count=int(sup_static[idx]),
            optical_profile={},
            counts=cnt_dict,
            suppressed_roi_count=int(sup_roi[idx]),
            road_roi_area=float(row.road_roi_area),
            bbox_total_area=float(row.bbox_total_area),
            road_occupancy_ratio=float(row.road_occupancy_ratio),
            foreground_ratio=float(row.foreground_ratio),
            roi_polygons_px=roi_polys,
        )
        ts_str = str(row.timestamp)[:16]
        ann = draw_detections(raw_bgr, det_res, title=f"cam_{cid} {ts_str}", scale=1.5, show_roi=True)
        bar_txt = (
            f"V2.1 Occ:{row.road_occupancy_ratio:.3f} FG:{row.foreground_ratio:.3f} CI:{row.new_ci:.1f} "
            f"|| OLD Tot:{int(row.old_tot)} FG:{row.old_fg:.3f} CI:{row.old_ci:.1f}"
        )
        stamped = _stamp_metrics_bar(ann, bar_txt, _ci_bar_color(float(row.new_ci)))
        out_p = out_cam_dir / fn
        cv2.imwrite(str(out_p), stamped, [cv2.IMWRITE_JPEG_QUALITY, 88])
        rendered += 1
    return rendered


def _make_comparison_grid(pairs: list[tuple[np.ndarray, np.ndarray]], out_path: Path, title: str) -> None:
    if not pairs:
        return
    pw, ph = 528, 474
    header_h = 48
    gap_x, gap_y = 14, 16
    canvas_w = pw * 2 + gap_x * 3
    canvas_h = header_h + len(pairs) * (ph + gap_y) + gap_y
    canvas = np.full((canvas_h, canvas_w, 3), 24, dtype=np.uint8)
    cv2.putText(canvas, title, (18, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    for idx, (left_img, right_img) in enumerate(pairs):
        y0 = header_h + idx * (ph + gap_y)
        canvas[y0 : y0 + ph, gap_x : gap_x + pw] = cv2.resize(left_img, (pw, ph), interpolation=cv2.INTER_AREA)
        canvas[y0 : y0 + ph, gap_x * 2 + pw : gap_x * 2 + pw * 2] = cv2.resize(right_img, (pw, ph), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_path), canvas)


def _stamp_old_tile(row: Any, tag: str = "") -> np.ndarray:
    old_p = OLD_ANN_DIR / str(row.cam_id) / row.clean_filename
    im = cv2.imread(str(old_p))
    if im is None:
        im = cv2.imread(str(CLEAN_DIR / row.clean_rel_path))
    txt = f"OLD | Tot:{int(row.old_tot)} Occ:{row.old_occ:.3f} FG:{row.old_fg:.3f} -> CI:{row.old_ci:.1f}"
    if tag:
        txt = f"{txt} [{tag}]"
    return _stamp_metrics_bar(im, txt, (35, 35, 130))


def _load_new_tile(row: Any) -> np.ndarray:
    new_p = ANN_V2_1_DIR / str(row.cam_id) / row.clean_filename
    im = cv2.imread(str(new_p))
    if im is None:
        im = cv2.imread(str(CLEAN_DIR / row.clean_rel_path))
    return im


def _build_review_html(target_df: pd.DataFrame, out_path: Path) -> None:
    """Create a fast self-contained side-by-side OLD vs V2.1 HTML browser."""
    records = []
    for r in target_df.itertuples(index=False):
        records.append(
            {
                "c": int(r.cam_id),
                "ts": str(r.timestamp)[:16],
                "hr": int(r.hour),
                "fn": str(r.clean_filename),
                "ot": int(r.old_tot),
                "nt": int(r.total_vehicle_count),
                "nc": int(r.car_count),
                "nm": int(r.motorcycle_count),
                "oo": round(float(r.old_occ), 3),
                "no": round(float(r.road_occupancy_ratio), 3),
                "of": round(float(r.old_fg), 3),
                "nf": round(float(r.foreground_ratio), 3),
                "oc": round(float(r.old_ci), 1),
                "nc2": round(float(r.new_ci), 1),
                "gl": round(float(r.glare_ratio), 3),
            }
        )
    cams = sorted(target_df["cam_id"].unique().tolist())
    data_json = json.dumps(records, separators=(",", ":"))
    cams_json = json.dumps(cams)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>BKK-Pulse V2.1 Review Gallery ({len(records):,} Re-Run Frames)</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background:#111418; color:#e6edf3; margin:0; padding:16px; }}
  h1 {{ font-size:20px; margin:0 0 8px 0; }}
  .sub {{ color:#9ba3ae; font-size:13px; margin-bottom:14px; }}
  .bar {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; background:#181c22; padding:12px; border-radius:8px; margin-bottom:14px; position:sticky; top:8px; z-index:5; border:1px solid #2b313a; }}
  select, button, input {{ background:#222831; color:#e6edf3; border:1px solid #39414d; border-radius:6px; padding:6px 10px; font-size:13px; cursor:pointer; }}
  button.active {{ background:#1f6feb; border-color:#388bfd; font-weight:600; }}
  .grid {{ display:grid; grid-template-columns:1fr; gap:14px; }}
  .card {{ background:#181c22; border:1px solid #2b313a; border-radius:8px; padding:10px; }}
  .meta {{ display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; font-size:13px; margin-bottom:8px; }}
  .badge {{ padding:2px 8px; border-radius:12px; font-weight:600; font-size:12px; }}
  .b-ok {{ background:#1b4721; color:#7ee787; }}
  .b-drop {{ background:#4a2511; color:#ffa657; }}
  .b-up {{ background:#13395e; color:#79c0ff; }}
  .imgs {{ display:grid; grid-template-columns:1fr 1fr; gap:10px; }}
  .imgs figure {{ margin:0; }}
  .imgs figcaption {{ font-size:12px; color:#9ba3ae; margin-bottom:4px; }}
  .imgs img {{ width:100%; border-radius:4px; cursor:zoom-in; border:1px solid #2b313a; }}
  .pager {{ display:flex; gap:10px; align-items:center; justify-content:center; margin:16px 0; }}
  #modal {{ display:none; position:fixed; inset:0; background:rgba(0,0,0,0.88); z-index:20; align-items:center; justify-content:center; padding:24px; }}
  #modal img {{ max-width:95vw; max-height:92vh; border-radius:6px; }}
</style>
</head>
<body>
<h1>BKK-Pulse V2.1 Non-Destructive Review Gallery</h1>
<div class="sub">Total re-processed frames: <b>{len(records):,}</b> (cam 1815 full day+night + all 100-cam night hours &ge; 18). Left = OLD Pipeline, Right = NEW V2.1.</div>
<div class="bar">
  <label>Camera:
    <select id="camSel"></select>
  </label>
  <label>Preset:
    <select id="presetSel">
      <option value="all">All Re-Run Frames</option>
      <option value="1815">Cam 1815 Only (Day+Night)</option>
      <option value="drops">Biggest Fake-CI Drops (OLD - NEW &ge; 25)</option>
      <option value="rescues">Biggest Jam/Night Rescues (NEW - OLD &ge; 20)</option>
      <option value="twilight">18:00 Twilight Spike Fixes (hr=18 &amp; OLD FG&gt;0.65)</option>
      <option value="glare">High Night Glare (hr&ge;18 &amp; glare&gt;0.06)</option>
      <option value="low_old">Near-Empty Night (OLD tot&le;1)</option>
      <option value="dense">Dense Night (NEW tot&ge;20)</option>
    </select>
  </label>
  <label>Sort:
    <select id="sortSel">
      <option value="ts">Timestamp</option>
      <option value="absdiff">|NEW CI - OLD CI| desc</option>
      <option value="drop">OLD CI - NEW CI desc</option>
      <option value="up">NEW CI - OLD CI desc</option>
      <option value="new_desc">NEW CI desc</option>
    </select>
  </label>
  <span id="countLbl" style="margin-left:auto;color:#9ba3ae;font-size:13px;"></span>
</div>
<div class="pager">
  <button id="prevBtn">&laquo; Prev</button>
  <span id="pageLbl"></span>
  <button id="nextBtn">Next &raquo;</button>
</div>
<div class="grid" id="grid"></div>
<div class="pager">
  <button id="prevBtn2">&laquo; Prev</button>
  <span id="pageLbl2"></span>
  <button id="nextBtn2">Next &raquo;</button>
</div>
<div id="modal" onclick="this.style.display='none'"><img id="modalImg" src="" /></div>
<script>
const DATA = {data_json};
const CAMS = {cams_json};
const PAGE_SIZE = 24;
let filtered = [];
let page = 0;

const camSel = document.getElementById('camSel');
camSel.innerHTML = '<option value="ALL">All 100 Cameras</option>' + CAMS.map(c => `<option value="${{c}}">Cam ${{c}}</option>`).join('');
const presetSel = document.getElementById('presetSel');
const sortSel = document.getElementById('sortSel');

function applyFilter() {{
  const camV = camSel.value;
  const preV = presetSel.value;
  const sortV = sortSel.value;
  filtered = DATA.filter(r => {{
    if (camV !== 'ALL' && String(r.c) !== camV) return false;
    if (preV === '1815') return r.c === 1815;
    if (preV === 'drops') return (r.oc - r.nc2) >= 25;
    if (preV === 'rescues') return (r.nc2 - r.oc) >= 20;
    if (preV === 'twilight') return r.hr === 18 && r.of > 0.65;
    if (preV === 'glare') return r.hr >= 18 && r.gl > 0.06;
    if (preV === 'low_old') return r.hr >= 18 && r.ot <= 1;
    if (preV === 'dense') return r.nt >= 20;
    return true;
  }});
  filtered.sort((a, b) => {{
    if (sortV === 'absdiff') return Math.abs(b.nc2 - b.oc) - Math.abs(a.nc2 - a.oc);
    if (sortV === 'drop') return (b.oc - b.nc2) - (a.oc - a.nc2);
    if (sortV === 'up') return (b.nc2 - b.oc) - (a.nc2 - a.oc);
    if (sortV === 'new_desc') return b.nc2 - a.nc2;
    return a.c - b.c || a.ts.localeCompare(b.ts);
  }});
  page = 0;
  render();
}}

function openModal(src) {{
  document.getElementById('modalImg').src = src;
  document.getElementById('modal').style.display = 'flex';
}}

function render() {{
  const totalPages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  page = Math.max(0, Math.min(page, totalPages - 1));
  const slice = filtered.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE);
  document.getElementById('countLbl').textContent = `Showing ${{filtered.length.toLocaleString()}} frames`;
  const pgText = `Page ${{page + 1}} / ${{totalPages}}`;
  document.getElementById('pageLbl').textContent = pgText;
  document.getElementById('pageLbl2').textContent = pgText;

  const grid = document.getElementById('grid');
  grid.innerHTML = slice.map(r => {{
    const delta = (r.nc2 - r.oc).toFixed(1);
    const bCls = Math.abs(r.nc2 - r.oc) < 12 ? 'b-ok' : (r.nc2 > r.oc ? 'b-up' : 'b-drop');
    const oldSrc = `../annotated_frames/${{r.c}}/${{r.fn}}`;
    const newSrc = `../annotated_frames_v2_1/${{r.c}}/${{r.fn}}`;
    return `<div class="card">
      <div class="meta">
        <div><b>Cam ${{r.c}}</b> &middot; ${{r.ts}} &middot; Glare=${{r.gl}}</div>
        <div>
          OLD: Tot=<b>${{r.ot}}</b> Occ=${{r.oo}} FG=${{r.of}} CI=<b>${{r.oc}}</b> &nbsp;&rarr;&nbsp;
          NEW V2.1: Tot=<b>${{r.nt}}</b> (${{r.nc}}C/${{r.nm}}M) Occ=${{r.no}} FG=${{r.nf}} CI=<b>${{r.nc2}}</b>
          <span class="badge ${{bCls}}">&Delta;CI ${{delta >= 0 ? '+' + delta : delta}}</span>
        </div>
      </div>
      <div class="imgs">
        <figure><figcaption>OLD Pipeline</figcaption><img loading="lazy" src="${{oldSrc}}" onclick="openModal(this.src)" /></figure>
        <figure><figcaption>NEW V2.1 Candidate</figcaption><img loading="lazy" src="${{newSrc}}" onclick="openModal(this.src)" /></figure>
      </div>
    </div>`;
  }}).join('');
  window.scrollTo({{top:0, behavior:'instant'}});
}}

camSel.onchange = applyFilter;
presetSel.onchange = applyFilter;
sortSel.onchange = applyFilter;
document.getElementById('prevBtn').onclick = () => {{ page--; render(); }};
document.getElementById('nextBtn').onclick = () => {{ page++; render(); }};
document.getElementById('prevBtn2').onclick = () => {{ page--; render(); }};
document.getElementById('nextBtn2').onclick = () => {{ page++; render(); }};
presetSel.value = '1815';
applyFilter();
</script>
</body>
</html>"""
    out_path.write_text(html, encoding="utf-8")


def run_phase_d(vc_v21: pd.DataFrame | None = None, an_v21: pd.DataFrame | None = None) -> None:
    """Render all 13,208 individual annotated JPGs, HTML gallery, 5 PNG audit grids & AUDIT_REPORT.md."""
    t0 = time.perf_counter()
    if vc_v21 is None:
        vc_v21 = pd.read_parquet(VC_OUT_PATH)
    if an_v21 is None:
        an_v21 = pd.read_parquet(AN_OUT_PATH)

    canon_vc = pd.read_parquet(CANON_VC_PATH).rename(
        columns={
            "total_vehicle_count": "old_tot",
            "car_count": "old_car",
            "motorcycle_count": "old_moto",
            "road_occupancy_ratio": "old_occ",
            "foreground_ratio": "old_fg",
        }
    )
    canon_an = pd.read_parquet(CANON_AN_PATH)[["cam_id", "timestamp", "congestion_index"]].rename(
        columns={"congestion_index": "old_ci"}
    )
    man = pd.read_parquet(MANIFEST_PATH)[
        ["cam_id", "timestamp", "hour", "brightness_mean", "glare_ratio", "clean_rel_path", "clean_filename"]
    ]

    full = (
        vc_v21.merge(an_v21[["cam_id", "timestamp", "congestion_index"]].rename(columns={"congestion_index": "new_ci"}), on=["cam_id", "timestamp"])
        .merge(canon_vc[["cam_id", "timestamp", "old_tot", "old_car", "old_moto", "old_occ", "old_fg"]], on=["cam_id", "timestamp"])
        .merge(canon_an, on=["cam_id", "timestamp"])
        .merge(man, on=["cam_id", "timestamp"])
        .sort_values(["cam_id", "timestamp"])
        .reset_index(drop=True)
    )

    target_df = full[(full["cam_id"] == 1815) | (full["hour"] >= 18)].copy().reset_index(drop=True)
    print(f"[Phase D] Rendering {len(target_df):,} individual V2.1 annotated JPGs -> {ANN_V2_1_DIR}...", flush=True)

    cam_groups = [(int(c), g.copy()) for c, g in target_df.groupby("cam_id", sort=True)]
    with ThreadPoolExecutor(max_workers=8) as ex:
        counts = list(ex.map(_render_cam_jpgs, cam_groups))
    print(f"[Phase D] Rendered {sum(counts):,} JPGs in {time.perf_counter() - t0:.1f}s", flush=True)

    # Interactive HTML browser
    gallery_path = REVIEW_DIR / "review_gallery.html"
    _build_review_html(target_df, gallery_path)

    # Grid 1: Cam 1815 full dataset before vs after
    r1815_specs = [
        ("2026-08-30 06:50", "EMPTY WET CTRL"),
        ("2026-08-25 07:35", "MOTO SWARM"),
        ("2026-08-25 08:05", "HUGE MOTO JAM"),
        ("2026-08-25 09:15", "MOTO+CAR QUEUE"),
        ("2026-08-25 13:30", "DAY MOD"),
        ("2026-08-28 13:30", "DAY MOD CTRL"),
        ("2026-08-25 17:15", "HUGE RUSH JAM"),
        ("2026-08-25 20:35", "NIGHT MOTO JAM"),
    ]
    g1_pairs = []
    d1815 = target_df[target_df["cam_id"] == 1815]
    for tsp, lbl in r1815_specs:
        m = d1815[d1815["timestamp"].astype(str).str.startswith(tsp)]
        if m.empty:
            continue
        row = m.iloc[0]
        g1_pairs.append((_stamp_old_tile(row, lbl), _load_new_tile(row)))
    _make_comparison_grid(g1_pairs, REVIEW_DIR / "01_cam1815_full_before_after.png", "V2.1 AUDIT 1: CAM 1815 FULL DATASET (LEFT=OLD, RIGHT=V2.1)")

    # Grid 2: Top 6 worst 18:00 twilight FG spike cameras (across all 100 cams)
    h18_spikes = (
        target_df[(target_df["hour"] == 18) & (target_df["old_fg"] > 0.70)]
        .assign(diff_ci=lambda d: d["old_ci"] - d["new_ci"])
        .sort_values("diff_ci", ascending=False)
        .drop_duplicates("cam_id")
        .head(6)
    )
    g2_pairs = [(_stamp_old_tile(r, f"18:00 SPIKE dCI={r.new_ci-r.old_ci:+.1f}"), _load_new_tile(r)) for r in h18_spikes.itertuples(index=False)]
    _make_comparison_grid(g2_pairs, REVIEW_DIR / "02_top_twilight_1800_fixes.png", "V2.1 AUDIT 2: TOP 6 WORST 18:00 TWILIGHT FG SPIKES FIXED (LEFT=OLD, RIGHT=V2.1)")

    # Grid 3: Top 6 near-empty wet/glare night false positives fixed (outside bench duplicate cams if varied)
    wet_glare = (
        target_df[(target_df["hour"] >= 19) & (target_df["old_tot"] <= 1) & (target_df["old_ci"] >= 35)]
        .assign(diff_ci=lambda d: d["old_ci"] - d["new_ci"])
        .sort_values("diff_ci", ascending=False)
        .drop_duplicates("cam_id")
        .head(6)
    )
    g3_pairs = [(_stamp_old_tile(r, f"EMPTY WET/GLARE dCI={r.new_ci-r.old_ci:+.1f}"), _load_new_tile(r)) for r in wet_glare.itertuples(index=False)]
    _make_comparison_grid(g3_pairs, REVIEW_DIR / "03_top_wet_glare_empty_fixes.png", "V2.1 AUDIT 3: TOP EMPTY WET/GLARE NIGHT INFLATIONS FIXED (LEFT=OLD, RIGHT=V2.1)")

    # Grid 4: Key Night Jam & Glare Rescues
    jam_specs = [
        (18,   "2026-08-28 20:50", "18 HEAVY+GLARE"),
        (206,  "2026-08-25 19:31", "206 NIGHT HEAVY"),
        (239,  "2026-08-28 20:51", "239 ~12 CARS OPEN"),
        (178,  "2026-08-29 18:16", "178 DUSK HEAVY"),
        (277,  "2026-08-25 19:10", "277 DENSE 61"),
        (1815, "2026-08-25 20:35", "1815 NIGHT JAM"),
    ]
    g4_pairs = []
    for cid, tsp, lbl in jam_specs:
        m = target_df[(target_df["cam_id"] == cid) & (target_df["timestamp"].astype(str).str.startswith(tsp))]
        if not m.empty:
            row = m.iloc[0]
            g4_pairs.append((_stamp_old_tile(row, lbl), _load_new_tile(row)))
    _make_comparison_grid(g4_pairs, REVIEW_DIR / "04_night_jam_and_glare_rescues.png", "V2.1 AUDIT 4: NIGHT JAM & GLARE BENCHMARK FRAMES (LEFT=OLD, RIGHT=V2.1)")

    # Grid 5: 8 stratified random night frames from OTHER cameras outside [18,137,158,178,206,239,277,1815]
    others = target_df[(target_df["hour"] >= 18) & (~target_df["cam_id"].isin([18, 137, 158, 178, 206, 239, 277, 1815]))].copy()
    rng = np.random.default_rng(42)
    q_samples = []
    for q_low, q_hi, q_lbl in [(0, 25, "FREE"), (25, 50, "MOD"), (50, 75, "HEAVY"), (75, 101, "SEVERE")]:
        pool = others[(others["new_ci"] >= q_low) & (others["new_ci"] < q_hi)].drop_duplicates("cam_id")
        if len(pool) > 0:
            take = min(2, len(pool))
            chosen = pool.iloc[rng.choice(len(pool), size=take, replace=False)]
            for r in chosen.itertuples(index=False):
                q_samples.append((r, f"RAND {q_lbl}"))
    g5_pairs = [(_stamp_old_tile(r, lbl), _load_new_tile(r)) for r, lbl in q_samples[:8]]
    _make_comparison_grid(g5_pairs, REVIEW_DIR / "05_random_100cam_night_spotcheck.png", "V2.1 AUDIT 5: STRATIFIED RANDOM SPOT-CHECK ACROSS OTHER 92 CAMERAS")

    # Full 100-camera quantitative audit report
    day = full[full["hour"] < 18]
    nit = full[full["hour"] >= 18]
    full_s = full.assign(date=pd.to_datetime(full["timestamp"]).dt.date).sort_values(["cam_id", "timestamp"])
    full_s["old_ci_p"] = full_s.groupby(["cam_id", "date"])["old_ci"].shift(1)
    full_s["new_ci_p"] = full_s.groupby(["cam_id", "date"])["new_ci"].shift(1)
    nit_s = full_s[full_s["hour"] >= 18]

    h17_o = full[full["hour"] == 17].groupby("cam_id")["old_fg"].mean()
    h18_o = full[full["hour"] == 18].groupby("cam_id")["old_fg"].mean()
    h17_n = full[full["hour"] == 17].groupby("cam_id")["foreground_ratio"].mean()
    h18_n = full[full["hour"] == 18].groupby("cam_id")["foreground_ratio"].mean()
    d18_o = (h18_o - h17_o).dropna()
    d18_n = (h18_n - h17_n).dropna()

    infl_old = nit[(nit["old_tot"] <= 1) & (nit["old_ci"] >= 40)]
    infl_new = nit[(nit["total_vehicle_count"] <= 1) & (nit["new_ci"] >= 40)]

    hourly_tbl = (
        full.groupby("hour")[["old_tot", "total_vehicle_count", "old_fg", "foreground_ratio", "old_ci", "new_ci"]]
        .mean()
        .round(3)
    )
    c1815_rows = d1815[
        d1815["timestamp"].astype(str).str.slice(0, 16).isin(
            [
                "2026-08-30 06:50",
                "2026-08-25 07:35",
                "2026-08-25 08:05",
                "2026-08-25 09:15",
                "2026-08-28 13:30",
                "2026-08-25 17:15",
                "2026-08-25 20:35",
            ]
        )
    ][
        [
            "timestamp",
            "old_tot",
            "total_vehicle_count",
            "car_count",
            "motorcycle_count",
            "old_occ",
            "road_occupancy_ratio",
            "old_fg",
            "foreground_ratio",
            "old_ci",
            "new_ci",
        ]
    ]

    report_md = f"""# BKK-Pulse V2.1 Full 100-Camera Overnight Upgrade Audit Report

> Generated non-destructively in `data/v2_1_candidate/` and `runs/annotated_frames_v2_1/`.
> Canonical `data/vehicle_counts.parquet`, `data/analytics_traffic_metrics.parquet`, `data/camera_rois.json`, and `runs/annotated_frames/` are untouched.

## 1. Run Coverage
- **Total rows in `vehicle_counts_v2_1.parquet`:** {len(full):,} ({full['cam_id'].nunique()} cameras)
- **Full 60k unified non-glare + dynamic-taillight `foreground_ratio` updated:** {len(full):,} frames
- **Full 6-expert GPU YOLO re-processed frames:** {len(target_df):,} frames (`cam 1815` all 593 + `hour >= 18` night across 100 cams)
- **Individual annotated JPGs rendered:** {sum(counts):,} files -> `runs/annotated_frames_v2_1/<cam_id>/<filename>`
- **Interactive HTML side-by-side viewer:** `runs/v2_1_review/review_gallery.html`

## 2. Quantitative Comparison (All 100 Cameras, 60,029 Frames)

| Metric | OLD Pipeline | V2.1 Candidate | Delta |
|---|---:|---:|---:|
| Daytime `corr(FG, road_occupancy)` (`hour < 18`, n={len(day):,}) | {day['old_fg'].corr(day['old_occ']):.4f} | **{day['foreground_ratio'].corr(day['road_occupancy_ratio']):.4f}** | {day['foreground_ratio'].corr(day['road_occupancy_ratio']) - day['old_fg'].corr(day['old_occ']):+.4f} |
| Nighttime `corr(FG, road_occupancy)` (`hour >= 18`, n={len(nit):,}) | {nit['old_fg'].corr(nit['old_occ']):.4f} | **{nit['foreground_ratio'].corr(nit['road_occupancy_ratio']):.4f}** | {nit['foreground_ratio'].corr(nit['road_occupancy_ratio']) - nit['old_fg'].corr(nit['old_occ']):+.4f} |
| Nighttime `corr(CI, road_occupancy)` (`hour >= 18`) | {nit['old_ci'].corr(nit['old_occ']):.4f} | **{nit['new_ci'].corr(nit['road_occupancy_ratio']):.4f}** | {nit['new_ci'].corr(nit['road_occupancy_ratio']) - nit['old_ci'].corr(nit['old_occ']):+.4f} |
| Nighttime 10-min Lag-1 CI Smoothness | {nit_s['old_ci'].corr(nit_s['old_ci_p']):.4f} | **{nit_s['new_ci'].corr(nit_s['new_ci_p']):.4f}** | {nit_s['new_ci'].corr(nit_s['new_ci_p']) - nit_s['old_ci'].corr(nit_s['old_ci_p']):+.4f} |
| Nighttime total detected vehicles (`hour >= 18`) | {int(nit['old_tot'].sum()):,} | **{int(nit['total_vehicle_count'].sum()):,}** | {int(nit['total_vehicle_count'].sum() - nit['old_tot'].sum()):+,} |
| Nighttime motorcycles (`hour >= 18`) | {int(nit['old_moto'].sum()):,} | **{int(nit['motorcycle_count'].sum()):,}** | {int(nit['motorcycle_count'].sum() - nit['old_moto'].sum()):+,} |
| 17:00->18:00 Mean FG Jump (Cams with > +0.10) | {d18_o.mean():+.3f} ({int((d18_o > 0.10).sum())}/100 cams) | **{d18_n.mean():+.3f} ({int((d18_n > 0.10).sum())}/100 cams)** | - |
| Empty/1-Veh Night Inflated (`tot<=1 & CI>=40`) | {len(infl_old):,} frames | **{len(infl_new):,} frames** | {len(infl_new) - len(infl_old):+,} |

## 3. Hourly Profile (All 100 Cameras)

```text
{hourly_tbl.to_string()}
```

## 4. Cam 1815 Benchmark Frames (Full 100-Cam Normalization)

```text
{c1815_rows.to_string(index=False)}
```

## 5. Swapping V2.1 into Canonical Project Files (When Approved)
All canonical files remain untouched until you review and approve. To promote V2.1 as canonical later:
1. Copy `data/v2_1_candidate/camera_rois_v2_1.json` -> `data/camera_rois.json`
2. Copy `data/v2_1_candidate/vehicle_counts_v2_1.parquet` -> `data/vehicle_counts.parquet`
3. Copy `data/v2_1_candidate/analytics_traffic_metrics_v2_1.parquet` -> `data/analytics_traffic_metrics.parquet`
4. Update Task 04 `compute_congestion_index.py` formula and re-run Task 05 ML training pipeline.
"""
    (REVIEW_DIR / "AUDIT_REPORT.md").write_text(report_md, encoding="utf-8")
    print(f"[Phase D] Saved gallery -> {gallery_path} and 5 grids + AUDIT_REPORT.md -> {REVIEW_DIR}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run non-destructive V2.1 overnight upgrade & visual audit.")
    parser.add_argument("--no-resume", action="store_true", help="Re-run from scratch ignoring checkpoints.")
    parser.add_argument("--skip-gpu", action="store_true", help="Skip Phase B (only run 0/A/C/D).")
    parser.add_argument("--yolo-batch", type=int, default=16, help="YOLO GPU crop batch size (default 16).")
    parser.add_argument("--chunk-size", type=int, default=64, help="Frames per GPU chunk (default 64).")
    parser.add_argument("--cams", type=str, default="", help="Optional comma-separated cam IDs for Phase B smoke test.")
    args = parser.parse_args()

    resume = not args.no_resume
    cam_filter = {int(x.strip()) for x in args.cams.split(",") if x.strip()} if args.cams else None

    run_phase_0()
    step_a_df = run_phase_a(resume=resume)
    if not args.skip_gpu:
        run_phase_b(resume=resume, yolo_batch=args.yolo_batch, chunk_size=args.chunk_size, cam_filter=cam_filter)
    vc_v21, an_v21 = run_phase_c(step_a_df=step_a_df)
    run_phase_d(vc_v21=vc_v21, an_v21=an_v21)
    print("[ALL DONE] V2.1 non-destructive candidate pipeline & review gallery complete!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
