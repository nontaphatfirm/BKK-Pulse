"""
Module 2.1: Standardized PCU, Smooth Visibility-Adaptive Density & Per-Camera P98 Congestion Index.

Computes frame-level:
  - pcu_score (truck weight = 1.5 calibrated for urban pickups/LCVs)
  - low_visibility_flag (optical cues only: brightness, contrast, glare)
  - composite_density (per-camera P95 scaled PCU/BBox/FG with smooth visibility weights)
  - congestion_index (0-100, per-camera P98 normalized)
  - congestion_index_smooth (causal 30-min trailing mean within (cam_id, date))

Exports to `data/analytics_traffic_metrics.parquet` (or `_sample.parquet` in `--sample` mode).
Note: Module 2.3 (`analyze_rain_recovery.py`) subsequently attaches `visual_rain_flag`,
`wet_road_flag`, and `rain_severity_score` to the same Parquet table.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


# =============================================================================
# Tunable Constants (edit PCU weights here if Task 03 class calibration changes)
# =============================================================================
PCU_WEIGHT_CAR: float = 1.0
PCU_WEIGHT_MOTORCYCLE: float = 0.33
PCU_WEIGHT_BUS: float = 2.5
PCU_WEIGHT_TRUCK: float = 1.5

# Optical low-visibility / glare thresholds (optical cues only — no hard hour step)
LOW_VIS_BRIGHTNESS_THRESHOLD: float = 60.0
LOW_VIS_GLARE_THRESHOLD: float = 0.05
LOW_VIS_CONTRAST_THRESHOLD: float = 30.0

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "Dataset_Clean_V1" / "image_quality_manifest.parquet"
FULL_VEH_PATH = PROJECT_ROOT / "data" / "vehicle_counts.parquet"
SAMPLE_VEH_PATH = PROJECT_ROOT / "data" / "vehicle_counts_sample.parquet"
FULL_OUT_PATH = PROJECT_ROOT / "data" / "analytics_traffic_metrics.parquet"
SAMPLE_OUT_PATH = PROJECT_ROOT / "data" / "analytics_traffic_metrics_sample.parquet"


def _cam_quantile_norm(df: pd.DataFrame, values: pd.Series, q: float = 0.95) -> np.ndarray:
    """Scale a non-negative signal per camera by its q-th quantile into [0, 1]."""
    tmp = pd.DataFrame({"cam_id": df["cam_id"].to_numpy(), "val": values.to_numpy(dtype=float)})
    scale = tmp.groupby("cam_id")["val"].transform(lambda s: max(float(s.quantile(q)), 1e-6)).to_numpy(dtype=float)
    return np.clip(tmp["val"].to_numpy(dtype=float) / scale, 0.0, 1.0)


def compute_metrics(veh_df: pd.DataFrame, manifest_df: pd.DataFrame) -> pd.DataFrame:
    """Compute PCU, low-visibility flag, smooth composite density, and congestion indices."""
    manifest_cols = ["cam_id", "timestamp", "brightness_mean", "contrast_std", "glare_ratio"]
    df = veh_df.merge(manifest_df[manifest_cols], on=["cam_id", "timestamp"], how="left")
    df = df.sort_values(["cam_id", "timestamp"]).reset_index(drop=True)

    # 1. Standardized Passenger Car Unit (PCU)
    df["pcu_score"] = (
        PCU_WEIGHT_CAR * df["car_count"].astype(float)
        + PCU_WEIGHT_MOTORCYCLE * df["motorcycle_count"].astype(float)
        + PCU_WEIGHT_BUS * df["bus_count"].astype(float)
        + PCU_WEIGHT_TRUCK * df["truck_count"].astype(float)
    )

    # 2. Optical Low-Visibility & Glare Detection (strictly optical — removes 18:00 hard jump)
    bright = df["brightness_mean"].astype(float)
    contrast = df["contrast_std"].astype(float)
    glare = df["glare_ratio"].astype(float)
    df["low_visibility_flag"] = (
        (bright < LOW_VIS_BRIGHTNESS_THRESHOLD)
        | (glare > LOW_VIS_GLARE_THRESHOLD)
        | (contrast < LOW_VIS_CONTRAST_THRESHOLD)
    ).astype(bool)

    # 3. Per-Camera P95 Signal Normalization + Continuous Visibility Blending
    rho_bbox = np.clip(df["road_occupancy_ratio"].astype(float), 0.0, 1.0)
    rho_fg = np.clip(df["foreground_ratio"].astype(float), 0.0, 1.0)
    bbox_norm = _cam_quantile_norm(df, rho_bbox, q=0.95)
    fg_norm = _cam_quantile_norm(df, rho_fg, q=0.95)
    pcu_norm = _cam_quantile_norm(df, df["pcu_score"], q=0.95)

    dark_ramp = np.clip((85.0 - bright) / 45.0, 0.0, 1.0)
    contrast_ramp = np.clip((40.0 - contrast) / 20.0, 0.0, 1.0)
    glare_ramp = np.clip((glare - 0.03) / 0.07, 0.0, 1.0)
    alpha_low_vis = np.maximum(np.maximum(dark_ramp, contrast_ramp), glare_ramp)

    # Smoothly interpolate weights between clear (alpha=0) and low-visibility (alpha=1)
    w_pcu = 0.35 - 0.10 * alpha_low_vis
    w_bbox = 0.35 - 0.15 * alpha_low_vis
    w_fg = 0.30 + 0.25 * alpha_low_vis
    df["composite_density"] = w_pcu * pcu_norm + w_bbox * bbox_norm + w_fg * fg_norm

    # 4. Per-Camera P98 Normalization (0-100) + Causal 30-Min Trailing Mean within (cam_id, date)
    p98 = df.groupby("cam_id")["composite_density"].transform(lambda s: s.quantile(0.98))
    safe_p98 = p98.replace(0.0, np.nan)
    df["congestion_index"] = np.clip((df["composite_density"] / safe_p98) * 100.0, 0.0, 100.0).fillna(0.0)

    df["timestamp"] = pd.to_datetime(df["timestamp"]).astype("datetime64[us]")
    df["_date"] = df["timestamp"].dt.date
    df["congestion_index_smooth"] = (
        df.set_index("timestamp")
        .groupby(["cam_id", "_date"], sort=False)["congestion_index"]
        .rolling("30min", min_periods=1)
        .mean()
        .to_numpy(dtype=float)
    )

    # Enforce DATA_CONTRACT.md dtypes & ordering
    out = df[
        [
            "cam_id",
            "timestamp",
            "pcu_score",
            "composite_density",
            "congestion_index",
            "congestion_index_smooth",
            "low_visibility_flag",
        ]
    ].copy()
    out["cam_id"] = out["cam_id"].astype("int64")
    out["timestamp"] = pd.to_datetime(out["timestamp"]).astype("datetime64[us]")
    out = out.sort_values(["cam_id", "timestamp"]).reset_index(drop=True)
    return out


def run(sample: bool = False, output_path: Path | None = None) -> Path:
    """Load inputs, compute congestion metrics, and save Parquet output."""
    veh_path = SAMPLE_VEH_PATH if sample else FULL_VEH_PATH
    out_path = output_path or (SAMPLE_OUT_PATH if sample else FULL_OUT_PATH)

    veh_df = pd.read_parquet(veh_path)
    manifest_df = pd.read_parquet(MANIFEST_PATH)

    out_df = compute_metrics(veh_df, manifest_df)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path, index=False)

    print(
        f"[Module 2.1] Saved {len(out_df):,} rows ({out_df['cam_id'].nunique()} cameras) -> {out_path.relative_to(PROJECT_ROOT)}"
    )
    print(
        f"             congestion_index: mean={out_df['congestion_index'].mean():.2f}, "
        f"median={out_df['congestion_index'].median():.2f}, "
        f"low_visibility={out_df['low_visibility_flag'].mean() * 100:.1f}%"
    )
    return out_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Module 2.1: Compute P95 Congestion Index.")
    parser.add_argument("--sample", action="store_true", help="Run on 5-camera pilot dataset.")
    parser.add_argument("--output", type=Path, default=None, help="Optional custom output Parquet path.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run(sample=args.sample, output_path=args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
