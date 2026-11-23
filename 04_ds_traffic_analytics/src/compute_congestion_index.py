"""
Module 2.1: Standardized PCU, Adaptive Low-Light/Glare Density & Per-Camera P95 Congestion Index.

Computes frame-level:
  - pcu_score
  - low_visibility_flag
  - composite_density
  - congestion_index (0-100, per-camera P95 normalized)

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
PCU_WEIGHT_TRUCK: float = 2.5

# Optical low-visibility / glare thresholds (GOAL.md Module 2.1)
LOW_VIS_HOUR_THRESHOLD: int = 18
LOW_VIS_BRIGHTNESS_THRESHOLD: float = 60.0
LOW_VIS_GLARE_THRESHOLD: float = 0.05
LOW_VIS_CONTRAST_THRESHOLD: float = 30.0

# Visibility-adaptive spatial density blending weights
DAY_BBOX_WEIGHT: float = 0.7
DAY_FG_WEIGHT: float = 0.3
LOW_VIS_BBOX_WEIGHT: float = 0.4
LOW_VIS_FG_WEIGHT: float = 0.6

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "Dataset_Clean_V1" / "image_quality_manifest.parquet"
FULL_VEH_PATH = PROJECT_ROOT / "data" / "vehicle_counts.parquet"
SAMPLE_VEH_PATH = PROJECT_ROOT / "data" / "vehicle_counts_sample.parquet"
FULL_OUT_PATH = PROJECT_ROOT / "data" / "analytics_traffic_metrics.parquet"
SAMPLE_OUT_PATH = PROJECT_ROOT / "data" / "analytics_traffic_metrics_sample.parquet"


def compute_metrics(veh_df: pd.DataFrame, manifest_df: pd.DataFrame) -> pd.DataFrame:
    """Compute PCU, low-visibility flag, composite density, and P95 congestion index."""
    manifest_cols = ["cam_id", "timestamp", "hour", "brightness_mean", "contrast_std", "glare_ratio"]
    df = veh_df.merge(manifest_df[manifest_cols], on=["cam_id", "timestamp"], how="left")

    # 1. Standardized Passenger Car Unit (PCU)
    df["pcu_score"] = (
        PCU_WEIGHT_CAR * df["car_count"].astype(float)
        + PCU_WEIGHT_MOTORCYCLE * df["motorcycle_count"].astype(float)
        + PCU_WEIGHT_BUS * df["bus_count"].astype(float)
        + PCU_WEIGHT_TRUCK * df["truck_count"].astype(float)
    )

    # 2. Optical Low-Visibility & Glare Detection
    df["low_visibility_flag"] = (
        (df["hour"] >= LOW_VIS_HOUR_THRESHOLD)
        | (df["brightness_mean"] < LOW_VIS_BRIGHTNESS_THRESHOLD)
        | (df["glare_ratio"] > LOW_VIS_GLARE_THRESHOLD)
        | (df["contrast_std"] < LOW_VIS_CONTRAST_THRESHOLD)
    ).astype(bool)

    # 3. Adaptive Composite Spatial Density (clip rho_bbox to [0, 1] per DATA_CONTRACT.md)
    rho_bbox = np.clip(df["road_occupancy_ratio"].astype(float), 0.0, 1.0)
    rho_fg = np.clip(df["foreground_ratio"].astype(float), 0.0, 1.0)

    df["composite_density"] = np.where(
        df["low_visibility_flag"],
        LOW_VIS_BBOX_WEIGHT * rho_bbox + LOW_VIS_FG_WEIGHT * rho_fg,
        DAY_BBOX_WEIGHT * rho_bbox + DAY_FG_WEIGHT * rho_fg,
    )

    # 4. Per-Camera P95 Normalization (0-100)
    p95 = df.groupby("cam_id")["composite_density"].transform(lambda s: s.quantile(0.95))
    safe_p95 = p95.replace(0.0, np.nan)
    df["congestion_index"] = np.clip((df["composite_density"] / safe_p95) * 100.0, 0.0, 100.0).fillna(0.0)

    # Enforce DATA_CONTRACT.md dtypes & ordering
    out = df[
        [
            "cam_id",
            "timestamp",
            "pcu_score",
            "composite_density",
            "congestion_index",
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
