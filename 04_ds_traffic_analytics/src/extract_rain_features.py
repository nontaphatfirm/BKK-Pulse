"""
Optional / Standalone CV Utility: Parallel Road-ROI Optical Feature Extraction.

Not invoked by `run_traffic_analytics.py` (production Module 2.3 consumes 100%
human-verified time-range labels from `rain_label_tool/range_labels.json` plus
`image_quality_manifest.parquet`). Retained as a reusable CPU-parallel OpenCV
feature extractor for CV rain/wet-road benchmarking experiments in `workspace/rain/`.

Reads all valid CCTV frames in `Dataset_Clean_V1/cctv_images/` in parallel across CPU cores,
masks each frame strictly to its reviewed Road ROI (`data/camera_rois.json`), compares
against day/night median background plates (`data/median_backgrounds/`), and computes
per-camera day/night baseline-normalized optical cues.

Exports:
  -> `04_ds_traffic_analytics/workspace/rain/road_optical_features.parquet`
     (or custom `--output` path)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time
from typing import Sequence

import cv2
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLEAN_DIR = PROJECT_ROOT / "Dataset_Clean_V1"
MANIFEST_PATH = CLEAN_DIR / "image_quality_manifest.parquet"
EXT_PATH = PROJECT_ROOT / "data" / "external_weather_poi.parquet"
ROIS_PATH = PROJECT_ROOT / "data" / "camera_rois.json"
BG_DIR = PROJECT_ROOT / "data" / "median_backgrounds"
DEFAULT_OUT_PATH = (
    PROJECT_ROOT / "04_ds_traffic_analytics" / "workspace" / "rain" / "road_optical_features.parquet"
)
SAMPLE_CAM_IDS: tuple[int, ...] = (26, 136, 137, 150, 546)

RAW_OPTICAL_COLS: tuple[str, ...] = (
    "road_brightness_mean",
    "road_contrast_std",
    "road_laplacian_var",
    "road_hsv_sat_mean",
    "road_glare_ratio",
    "road_dark_ratio",
    "road_vert_grad_ratio",
    "road_bg_brightness_delta",
    "road_bg_abs_diff",
    "road_bg_highpass_diff",
    "upper_brightness_mean",
    "upper_hsv_sat_mean",
)


def _build_roi_mask(polygons_norm: list[list[list[float]]], width: int, height: int) -> np.ndarray:
    """Rasterize normalized Road ROI polygons into a boolean mask (H, W)."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for poly in polygons_norm:
        pts = np.array(
            [[int(round(x * width)), int(round(y * height))] for x, y in poly],
            dtype=np.int32,
        )
        if len(pts) >= 3:
            cv2.fillPoly(mask, [pts], 1)
    # Fallback to lower 60% if polygon empty
    if mask.sum() == 0:
        mask[int(height * 0.40) :, :] = 1
    return mask.astype(bool)


def _load_bg_gray_and_lap(
    bg_path: Path, target_wh: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray] | None:
    if not bg_path.exists():
        return None
    img = cv2.imread(str(bg_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    w, h = target_wh
    if img.shape[1] != w or img.shape[0] != h:
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    lap = cv2.Laplacian(img, cv2.CV_32F)
    return img.astype(np.float32), lap


def _process_single_camera(
    args: tuple[int, list[tuple[str, int, str]], list[list[list[float]]], str, str]
) -> list[dict[str, object]]:
    """Worker: extract 12 Road-ROI optical features for all valid frames of one camera."""
    cam_id, frame_records, polygons_norm, clean_dir_str, bg_dir_str = args
    clean_dir = Path(clean_dir_str)
    bg_dir = Path(bg_dir_str)

    results: list[dict[str, object]] = []
    mask_cache: dict[tuple[int, int], tuple[np.ndarray, int]] = {}
    bg_cache: dict[tuple[bool, int, int], tuple[np.ndarray, np.ndarray] | None] = {}

    for ts_iso, hour, rel_path in frame_records:
        img_path = clean_dir / rel_path
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue

        h, w = bgr.shape[:2]
        wh = (w, h)
        if wh not in mask_cache:
            roi_mask = _build_roi_mask(polygons_norm, w, h)
            upper_h = max(1, int(round(h * 0.35)))
            mask_cache[wh] = (roi_mask, upper_h)
        roi_mask, upper_h = mask_cache[wh]

        is_night = hour >= 18
        bg_key = (is_night, w, h)
        if bg_key not in bg_cache:
            bg_file = bg_dir / f"{cam_id}_bg{'_night' if is_night else ''}.jpg"
            bg_cache[bg_key] = _load_bg_gray_and_lap(bg_file, wh)
        bg_pair = bg_cache[bg_key]

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray_f = gray.astype(np.float32)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]

        road_gray = gray_f[roi_mask]
        road_sat = sat[roi_mask]

        road_brightness_mean = float(road_gray.mean())
        road_contrast_std = float(road_gray.std())
        road_hsv_sat_mean = float(road_sat.mean())
        road_glare_ratio = float((road_gray > 230.0).mean())
        road_dark_ratio = float((road_gray < 65.0).mean())

        lap = cv2.Laplacian(gray, cv2.CV_32F)
        road_lap = lap[roi_mask]
        road_laplacian_var = float(road_lap.var())

        # Vertical vs horizontal gradient ratio inside road ROI (vertical wet headlight reflections / rain streaks)
        gx = np.abs(cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3))
        road_vert_grad_ratio = float(gx[roi_mask].mean() / (gy[roi_mask].mean() + 1e-3))

        if bg_pair is not None:
            bg_gray_f, bg_lap = bg_pair
            bg_road_gray = bg_gray_f[roi_mask]
            road_bg_brightness_delta = float(road_brightness_mean - float(bg_road_gray.mean()))
            road_bg_abs_diff = float(np.abs(road_gray - bg_road_gray).mean())
            road_bg_highpass_diff = float(np.abs(road_lap - bg_lap[roi_mask]).mean())
        else:
            road_bg_brightness_delta = 0.0
            road_bg_abs_diff = 0.0
            road_bg_highpass_diff = 0.0

        upper_brightness_mean = float(gray_f[:upper_h, :].mean())
        upper_hsv_sat_mean = float(sat[:upper_h, :].mean())

        results.append(
            {
                "cam_id": cam_id,
                "timestamp": ts_iso,
                "road_brightness_mean": road_brightness_mean,
                "road_contrast_std": road_contrast_std,
                "road_laplacian_var": road_laplacian_var,
                "road_hsv_sat_mean": road_hsv_sat_mean,
                "road_glare_ratio": road_glare_ratio,
                "road_dark_ratio": road_dark_ratio,
                "road_vert_grad_ratio": road_vert_grad_ratio,
                "road_bg_brightness_delta": road_bg_brightness_delta,
                "road_bg_abs_diff": road_bg_abs_diff,
                "road_bg_highpass_diff": road_bg_highpass_diff,
                "upper_brightness_mean": upper_brightness_mean,
                "upper_hsv_sat_mean": upper_hsv_sat_mean,
            }
        )

    return results


def add_camera_period_normalizations(
    feat_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    ext_df: pd.DataFrame,
) -> pd.DataFrame:
    """Normalize each optical cue against each camera's own dry median & IQR (day vs night)."""
    df = feat_df.merge(
        manifest_df[["cam_id", "timestamp", "hour", "brightness_mean", "contrast_std", "glare_ratio"]],
        on=["cam_id", "timestamp"],
        how="left",
    )
    df["hour_ts"] = df["timestamp"].dt.floor("h")
    df = df.merge(
        ext_df[["cam_id", "timestamp", "rain_mm", "humidity_pct", "temp_c", "wind_speed_kmh"]],
        left_on=["cam_id", "hour_ts"],
        right_on=["cam_id", "timestamp"],
        how="left",
        suffixes=("", "_ext"),
    ).drop(columns=["timestamp_ext", "hour_ts"])

    df["is_night"] = (df["hour"] >= 18).astype(bool)

    # Dry reference subset per (cam_id, is_night): rain_mm == 0 (fallback to all frames if < 15 dry)
    dry_mask = df["rain_mm"].fillna(0.0) <= 0.0
    norm_cols = (
        "road_brightness_mean",
        "road_contrast_std",
        "road_laplacian_var",
        "road_hsv_sat_mean",
        "road_glare_ratio",
        "road_dark_ratio",
        "road_vert_grad_ratio",
        "road_bg_abs_diff",
        "road_bg_highpass_diff",
        "upper_brightness_mean",
        "upper_hsv_sat_mean",
    )

    grp_keys = ["cam_id", "is_night"]
    dry_counts = df[dry_mask].groupby(grp_keys)["cam_id"].size()

    for col in norm_cols:
        dry_med = df[dry_mask].groupby(grp_keys)[col].median()
        dry_iqr = df[dry_mask].groupby(grp_keys)[col].quantile(0.75) - df[dry_mask].groupby(grp_keys)[col].quantile(0.25)

        all_med = df.groupby(grp_keys)[col].median()
        all_iqr = df.groupby(grp_keys)[col].quantile(0.75) - df.groupby(grp_keys)[col].quantile(0.25)

        # Use dry stats where >= 15 dry frames exist, else fallback to all-frame stats
        use_dry = dry_counts.reindex(all_med.index).fillna(0) >= 15
        med_series = dry_med.reindex(all_med.index).where(use_dry, all_med)
        iqr_series = dry_iqr.reindex(all_iqr.index).where(use_dry, all_iqr)

        key_idx = pd.MultiIndex.from_frame(df[grp_keys])
        med_vals = med_series.reindex(key_idx).to_numpy(dtype=float)
        iqr_vals = iqr_series.reindex(key_idx).to_numpy(dtype=float)
        # Floor IQR at 1e-3 (or global std * 0.1) so near-constant ratios don't explode
        global_floor = max(float(df[col].std()) * 0.1, 1e-3)
        safe_scale = np.where(np.isfinite(iqr_vals) & (iqr_vals > global_floor), iqr_vals, global_floor)

        z_vals = (df[col].to_numpy(dtype=float) - med_vals) / safe_scale
        df[f"{col}_z"] = np.clip(z_vals, -10.0, 10.0).astype(np.float32)

    df["cam_id"] = df["cam_id"].astype("int64")
    df["timestamp"] = pd.to_datetime(df["timestamp"]).astype("datetime64[us]")
    return df.sort_values(["cam_id", "timestamp"]).reset_index(drop=True)


def run(
    sample: bool = False,
    output_path: Path | None = None,
    workers: int | None = None,
) -> Path:
    """Extract Road-ROI optical features across all valid frames and save Parquet cache."""
    t0 = time.perf_counter()
    out_path = output_path or DEFAULT_OUT_PATH

    manifest_df = pd.read_parquet(MANIFEST_PATH)
    valid_df = manifest_df[manifest_df["is_valid"]].copy()
    if sample:
        valid_df = valid_df[valid_df["cam_id"].isin(SAMPLE_CAM_IDS)].copy()

    ext_df = pd.read_parquet(EXT_PATH)
    rois_json = json.loads(ROIS_PATH.read_text(encoding="utf-8"))
    cams_rois = rois_json.get("cameras", {})

    tasks = []
    for cam_id, grp in valid_df.groupby("cam_id", sort=True):
        cam_int = int(cam_id)
        polys = cams_rois.get(str(cam_int), {}).get("polygons_norm", [])
        records = [
            (pd.Timestamp(r.timestamp).isoformat(), int(r.hour), str(r.clean_rel_path))
            for r in grp[["timestamp", "hour", "clean_rel_path"]].itertuples(index=False)
        ]
        tasks.append((cam_int, records, polys, str(CLEAN_DIR), str(BG_DIR)))

    n_workers = workers or min(os.cpu_count() or 4, 12)
    print(f"[Rain Features] Extracting 12 Road-ROI optical cues for {len(valid_df):,} frames ({len(tasks)} cams) using {n_workers} CPUs...")

    all_rows: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for cam_rows in pool.map(_process_single_camera, tasks):
            all_rows.extend(cam_rows)

    feat_df = pd.DataFrame(all_rows)
    feat_df["cam_id"] = feat_df["cam_id"].astype("int64")
    feat_df["timestamp"] = pd.to_datetime(feat_df["timestamp"]).astype("datetime64[us]")

    enriched_df = add_camera_period_normalizations(feat_df, manifest_df, ext_df)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    enriched_df.to_parquet(out_path, index=False)

    elapsed = time.perf_counter() - t0
    print(
        f"[Rain Features] Saved {len(enriched_df):,} rows x {len(enriched_df.columns)} cols "
        f"-> {out_path.relative_to(PROJECT_ROOT)} ({elapsed:.1f}s)"
    )
    return out_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract Road-ROI optical features for rain/wet-road detection.")
    parser.add_argument("--sample", action="store_true", help="Run on 5 pilot cameras only.")
    parser.add_argument("--output", type=Path, default=None, help="Optional custom output Parquet path.")
    parser.add_argument("--workers", type=int, default=None, help="CPU worker count.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run(sample=args.sample, output_path=args.output, workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
