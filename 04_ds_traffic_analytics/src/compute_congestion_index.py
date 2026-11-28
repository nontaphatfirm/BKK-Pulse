"""
Module 2.1: Standardized PCU, Capacity-Floored P99 & Monotonic Structural-Floor Congestion Index (V2.1).

Computes frame-level:
  - pcu_score (truck weight = 1.5 calibrated for urban pickups/LCVs)
  - low_visibility_flag (optical cues only: brightness, contrast, glare)
  - composite_density (capacity-floored P99 PCU/BBox/FG with monotonic structural-floor max)
  - congestion_index (0-100, capacity-floored P99 normalized)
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
# Tunable Constants (edit PCU weights / V2.1 floors here)
# =============================================================================
PCU_WEIGHT_CAR: float = 1.0
PCU_WEIGHT_MOTORCYCLE: float = 0.33
PCU_WEIGHT_BUS: float = 2.5
PCU_WEIGHT_TRUCK: float = 1.5

# Optical low-visibility / glare thresholds (optical cues only — no hard hour step)
LOW_VIS_BRIGHTNESS_THRESHOLD: float = 60.0
LOW_VIS_GLARE_THRESHOLD: float = 0.05
LOW_VIS_CONTRAST_THRESHOLD: float = 30.0

# Fit quantile normalization strictly on Train Days 1-5 to prevent Task 05 test leakage
FIT_END_DATE: str = "2026-08-29"

# V2.1 physical capacity P99 floors (prevent empty/light cameras from stretching to CI=100)
OCC_P99_FLOOR: float = 0.38
PCU_P99_FLOOR: float = 20.0
FG_P99_FLOOR: float = 0.32
COMP_P99_FLOOR: float = 0.88

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "Dataset_Clean_V1" / "image_quality_manifest.parquet"
FULL_VEH_PATH = PROJECT_ROOT / "data" / "vehicle_counts.parquet"
SAMPLE_VEH_PATH = PROJECT_ROOT / "data" / "vehicle_counts_sample.parquet"
FULL_OUT_PATH = PROJECT_ROOT / "data" / "analytics_traffic_metrics.parquet"
SAMPLE_OUT_PATH = PROJECT_ROOT / "data" / "analytics_traffic_metrics_sample.parquet"


def _cam_floored_quantile_norm(
    df: pd.DataFrame,
    values: pd.Series,
    floor: float,
    q: float = 0.99,
    fit_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Scale a non-negative signal per camera by max(q-th quantile fit on fit_mask, floor)."""
    tmp = pd.DataFrame({"cam_id": df["cam_id"].to_numpy(), "val": values.to_numpy(dtype=float)})
    if fit_mask is not None and bool(np.any(fit_mask)):
        fit_q = tmp.loc[fit_mask].groupby("cam_id")["val"].quantile(q)
        all_q = tmp.groupby("cam_id")["val"].quantile(q)
        scale_map = fit_q.reindex(all_q.index).fillna(all_q).clip(lower=floor)
    else:
        scale_map = tmp.groupby("cam_id")["val"].quantile(q).clip(lower=floor)
    scale = tmp["cam_id"].map(scale_map).to_numpy(dtype=float)
    return np.clip(tmp["val"].to_numpy(dtype=float) / np.maximum(scale, 1e-6), 0.0, 1.0)


def compute_metrics(veh_df: pd.DataFrame, manifest_df: pd.DataFrame) -> pd.DataFrame:
    """Compute PCU, low-visibility flag, adaptive density, and leak-free congestion indices."""
    manifest_cols = ["cam_id", "timestamp", "brightness_mean", "contrast_std", "glare_ratio"]
    df = veh_df.merge(manifest_df[manifest_cols], on=["cam_id", "timestamp"], how="left")
    df["timestamp"] = pd.to_datetime(df["timestamp"]).astype("datetime64[us]")
    df = df.sort_values(["cam_id", "timestamp"]).reset_index(drop=True)
    fit_mask = (df["timestamp"].dt.strftime("%Y-%m-%d") <= FIT_END_DATE).to_numpy()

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

    # 3. Capacity-Floored Per-Camera P99 Normalization (fit on Train Days 1-5) + Causal Nonlinear FG Rescue
    # Perspective-debias bbox_norm via pcu_norm, keep empty roads strictly 0, and rescue YOLO dropouts via causal prev-frame evidence + FG.
    df["timestamp"] = pd.to_datetime(df["timestamp"]).astype("datetime64[us]")
    df["_date"] = df["timestamp"].dt.date

    rho_bbox = np.clip(df["road_occupancy_ratio"].astype(float), 0.0, 1.0)
    rho_fg = np.clip(df["foreground_ratio"].astype(float), 0.0, 1.0)
    veh = np.clip(df["total_vehicle_count"].astype(float).to_numpy(), 0.0, None)
    bbox_norm = _cam_floored_quantile_norm(df, rho_bbox, floor=OCC_P99_FLOOR, q=0.99, fit_mask=fit_mask)
    pcu_norm = _cam_floored_quantile_norm(df, df["pcu_score"], floor=PCU_P99_FLOOR, q=0.99, fit_mask=fit_mask)
    fg_norm = _cam_floored_quantile_norm(df, rho_fg, floor=FG_P99_FLOOR, q=0.99, fit_mask=fit_mask)

    prev_ts = df.groupby(["cam_id", "_date"])["timestamp"].shift(1)
    prev_veh = df.groupby(["cam_id", "_date"])["total_vehicle_count"].shift(1)
    gap_min = (df["timestamp"] - prev_ts).dt.total_seconds() / 60.0
    prev_veh_valid = np.where((gap_min <= 20.0) & prev_veh.notna(), prev_veh.fillna(0.0), 0.0)

    bbox_eff = np.minimum(bbox_norm, pcu_norm + 0.22)
    s_yolo = 0.65 * pcu_norm + 0.35 * bbox_eff

    veh_ev = np.maximum(veh, 0.70 * prev_veh_valid)
    gate_empty = np.clip(veh / 3.0, 0.0, 1.0)
    gate_ev = np.where(veh >= 1.0, np.clip((veh_ev - 2.5) / 4.5, 0.0, 1.0), 0.0)
    gate_fg_clear = np.clip((fg_norm - 0.50) / 0.25, 0.0, 1.0)
    gate_fg_lv = np.clip((fg_norm - 0.25) / 0.25, 0.0, 1.0)

    is_lv = df["low_visibility_flag"].to_numpy(dtype=bool)
    comp_clear = np.maximum(
        0.94 * s_yolo + 0.06 * fg_norm * gate_empty,
        0.78 * fg_norm * gate_ev * gate_fg_clear,
    )
    comp_low_vis = np.maximum(
        0.84 * s_yolo + 0.16 * fg_norm * gate_empty,
        0.85 * fg_norm * gate_ev * gate_fg_lv,
    )
    df["composite_density"] = np.where(is_lv, comp_low_vis, comp_clear)

    # 4. Capacity-Floored Per-Camera P99 Normalization (0-100, fit on Train Days 1-5) + Causal 30-Min Trailing Mean
    if bool(np.any(fit_mask)):
        fit_comp_q = df.loc[fit_mask].groupby("cam_id")["composite_density"].quantile(0.99)
        all_comp_q = df.groupby("cam_id")["composite_density"].quantile(0.99)
        p99_map = fit_comp_q.reindex(all_comp_q.index).fillna(all_comp_q).clip(lower=COMP_P99_FLOOR)
    else:
        p99_map = df.groupby("cam_id")["composite_density"].quantile(0.99).clip(lower=COMP_P99_FLOOR)
    p99 = df["cam_id"].map(p99_map).to_numpy(dtype=float)
    df["congestion_index"] = np.clip((df["composite_density"] / p99) * 100.0, 0.0, 100.0).fillna(0.0)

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
