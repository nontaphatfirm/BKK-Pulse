"""Shared constants, contract resolvers, and leak-free utilities for Task 05."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TASK_DIR = PROJECT_ROOT / "05_ds_ml_forecasting"
WORKSPACE_DIR = TASK_DIR / "workspace"
SAMPLE_WORKSPACE_DIR = WORKSPACE_DIR / "sample"

STAGE04_STAGED_ANALYTICS = (
    WORKSPACE_DIR / "stage04_inputs" / "analytics_traffic_metrics.parquet"
)
CANONICAL_ANALYTICS_PATH = PROJECT_ROOT / "data" / "analytics_traffic_metrics.parquet"
META_PATH = PROJECT_ROOT / "Dataset_Clean_V1" / "cctv_info_cleaned.parquet"
MANIFEST_PATH = PROJECT_ROOT / "Dataset_Clean_V1" / "image_quality_manifest.parquet"
FULL_VEH_PATH = PROJECT_ROOT / "data" / "vehicle_counts.parquet"
SAMPLE_VEH_PATH = PROJECT_ROOT / "data" / "vehicle_counts_sample.parquet"
EXT_PATH = PROJECT_ROOT / "data" / "external_weather_poi.parquet"
TRAFFY_CAM_PATH = PROJECT_ROOT / "data" / "traffy_camera_counts.parquet"

TRAIN_END_DATE = "2026-08-29"
TEST_START_DATE = "2026-08-30"
CBD_LAT = 13.7462
CBD_LON = 100.5347

# Regional reanalysis variables that overfit 5-day calendar dates without spatial variance
SPURIOUS_REGIONAL_FEATURES: tuple[str, ...] = (
    "wind_speed_kmh",
    "temp_c",
    "humidity_pct",
    "pm25",
    "no2",
    "co",
)

# Option A: Exclude retrospective human-verified rain/wet labels from real-time ML features
HUMAN_LABELED_WEATHER_FEATURES: tuple[str, ...] = (
    "visual_rain_flag",
    "wet_road_flag",
    "rain_severity_score",
    "rain_severity_lag_10m",
    "rain_severity_lag_30m",
    "rain_severity_roll_mean_60m",
    "wet_road_rate_60m",
    "visual_rain_rate_60m",
    "nbr_idw_rain_5km_t0",
    "city_rain_rate_t0",
    "city_wet_rate_t0",
    "city_rain_severity_t0",
    "rain_x_flood_prior",
)

# Real-time rainfall features constrained to be monotonically non-decreasing in LightGBM
MONOTONE_POSITIVE_RAIN_FEATURES: tuple[str, ...] = (
    "rain_mm",
    "rain_mm_lag1h",
    "rain_mm_lag2h",
    "rain_mm_roll3h_sum",
    "rain_mm_roll6h_sum",
    "api_rain_x_flood_prior",
)

# Features preserved during CV pruning so Streamlit What-If & weekend regime remain active
WHAT_IF_REQUIRED_FEATURES: tuple[str, ...] = (
    "congestion_t0",
    "congestion_state_t0",
    "rain_mm",
    "rain_mm_roll3h_sum",
    "rain_mm_roll6h_sum",
    "api_rain_x_flood_prior",
    "contrast_std",
    "brightness_mean",
    "glare_ratio",
    "hour",
    "is_weekend",
    "day_of_week",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "cam_id_cat",
    "corridor",
    "district",
    "direction",
    "pair_type",
)

# Core feature list matching 05_ds_ml_forecasting/GOAL.md Section 3.1
SPEC_BASELINE_FEATURES: tuple[str, ...] = (
    "congestion_t0",
    "congestion_lag_10m",
    "congestion_lag_20m",
    "congestion_lag_30m",
    "congestion_velocity_10m",
    "congestion_roll_mean_60m",
    "congestion_roll_std_60m",
    "pcu_t0",
    "motorcycle_share_t0",
    "foreground_ratio_t0",
    "hour",
    "minute",
    "day_of_week",
    "is_weekend",
    "sin_time",
    "cos_time",
    "cam_id_cat",
    "corridor",
    "district",
    "direction",
    "nearby_transit_count",
    "nearby_school_count",
    "nearby_mall_count",
    "poi_total_count",
    "traffy_complaint_count",
    "traffy_flood_count",
    "rain_mm",
    "temp_c",
    "humidity_pct",
    "pm25",
    "brightness_mean",
    "contrast_std",
    "glare_ratio",
    "visual_rain_flag",
    "wet_road_flag",
    "rain_severity_score",
)

AR_KINEMATICS_FEATURES: tuple[str, ...] = (
    "congestion_lag_40m",
    "congestion_lag_50m",
    "congestion_lag_60m",
    "congestion_lag_24h",
    "congestion_lag_23h30m",
    "congestion_delta_24h_next30m",
    "congestion_vs_yesterday_t0",
    "pcu_lag_10m",
    "pcu_lag_30m",
    "foreground_lag_10m",
    "brightness_lag_10m",
    "rain_severity_lag_10m",
    "rain_severity_lag_30m",
    "congestion_roll_mean_30m",
    "congestion_roll_median_60m",
    "congestion_roll_min_60m",
    "congestion_roll_max_60m",
    "congestion_roll_q25_60m",
    "congestion_roll_q75_60m",
    "congestion_roll_mean_90m",
    "congestion_roll_mean_120m",
    "congestion_ewm_30m",
    "congestion_ewm_60m",
    "congestion_day_expanding_mean",
    "pcu_roll_mean_60m",
    "foreground_roll_mean_60m",
    "occupancy_roll_mean_60m",
    "rain_severity_roll_mean_60m",
    "wet_road_rate_60m",
    "visual_rain_rate_60m",
    "congestion_velocity_20m",
    "congestion_velocity_30m",
    "congestion_accel_10m",
    "congestion_vs_roll60m",
    "congestion_vs_roll30m",
    "congestion_roll30_minus_roll120",
    "congestion_state_t0",
    "congestion_state_lag_30m",
    "congestion_state_velocity_30m",
    "congestion_state_lag_24h",
    "congestion_window_lag_24h",
    "congestion_window_delta_24h",
    "brightness_delta_10m",
    "heavy_vehicle_share_t0",
    "road_occupancy_ratio_t0",
    "composite_density_t0",
    "low_visibility_flag",
    "minute_of_day",
    "sin_time_2",
    "cos_time_2",
    "target_minute_of_day",
    "target_hour",
    "target_sin_time",
    "target_cos_time",
    "target_sin_time_2",
    "target_cos_time_2",
    "is_morning_rush_target",
    "is_evening_rush_target",
    "is_dusk_transition",
    "is_night_target",
    "rain_mm_lag1h",
    "rain_mm_lag2h",
    "rain_mm_roll3h_sum",
    "rain_mm_roll6h_sum",
)

SPATIAL_GRAPH_FEATURES: tuple[str, ...] = (
    "lat",
    "lon",
    "dist_cbd_km",
    "pair_type",
    "nearby_hospital_count",
    "traffy_traffic_count",
    "traffy_flood_6m",
    "traffy_traffic_6m",
    "traffy_complaint_6m",
    "nbr_idw_congestion_2km_t0",
    "nbr_idw_congestion_5km_t0",
    "nbr_idw_congestion_5km_roll60m",
    "nbr_knn5_congestion_t0",
    "nbr_knn5_congestion_roll60m",
    "nbr_knn5_velocity_30m",
    "nbr_idw_rain_5km_t0",
    "corridor_congestion_t0",
    "corridor_congestion_roll60m",
    "district_congestion_t0",
    "district_congestion_roll60m",
    "pair_opp_congestion_t0",
    "pair_opp_congestion_roll60m",
    "city_congestion_t0",
    "city_congestion_roll30m",
    "city_congestion_roll60m",
    "city_ewm_60m",
    "city_velocity_30m",
    "city_rain_rate_t0",
    "city_wet_rate_t0",
    "city_rain_severity_t0",
    "cam_minus_nbr5km_roll60m",
    "cam_minus_city_roll60m",
    "rain_x_flood_prior",
    "api_rain_x_flood_prior",
    "wind_speed_kmh",
    "no2",
    "co",
)

HISTORICAL_ANOMALY_FEATURES: tuple[str, ...] = (
    "hist_cam_mean",
    "hist_cam_std",
    "hist_cam_q75",
    "hist_cam_bin_t0",
    "hist_cam_bin_t30",
    "hist_cam_expected_delta_30m",
    "hist_cam_wknd_bin_t30",
    "hist_city_bin_t0",
    "hist_city_bin_t30",
    "hist_city_expected_delta_30m",
    "city_anomaly_t0",
    "city_anomaly_roll60m",
    "city_anomaly_ewm60m",
    "cam_anomaly_t0",
    "cam_anomaly_roll60m",
    "cam_ewm60_anomaly",
    "cam_day_so_far_anomaly",
    "nbr_anomaly_roll60m",
    "projected_state_t30",
    "projected_state_t30_ewm",
)

FULL_FEATURES: tuple[str, ...] = (
    SPEC_BASELINE_FEATURES
    + AR_KINEMATICS_FEATURES
    + SPATIAL_GRAPH_FEATURES
    + HISTORICAL_ANOMALY_FEATURES
)

FEATURE_GROUP_MAP: dict[str, str] = {
    **{
        f: "Autoregressive Dynamics"
        for f in (
            "congestion_t0",
            "congestion_lag_10m",
            "congestion_lag_20m",
            "congestion_lag_30m",
            "congestion_lag_40m",
            "congestion_lag_50m",
            "congestion_lag_60m",
            "congestion_lag_24h",
            "congestion_lag_23h30m",
            "congestion_delta_24h_next30m",
            "congestion_vs_yesterday_t0",
            "pcu_t0",
            "pcu_lag_10m",
            "pcu_lag_30m",
            "foreground_ratio_t0",
            "foreground_lag_10m",
            "road_occupancy_ratio_t0",
            "composite_density_t0",
            "motorcycle_share_t0",
            "heavy_vehicle_share_t0",
            "congestion_roll_mean_30m",
            "congestion_roll_mean_60m",
            "congestion_roll_std_60m",
            "congestion_roll_median_60m",
            "congestion_roll_min_60m",
            "congestion_roll_max_60m",
            "congestion_roll_q25_60m",
            "congestion_roll_q75_60m",
            "congestion_roll_mean_90m",
            "congestion_roll_mean_120m",
            "congestion_ewm_30m",
            "congestion_ewm_60m",
            "congestion_day_expanding_mean",
            "pcu_roll_mean_60m",
            "foreground_roll_mean_60m",
            "occupancy_roll_mean_60m",
            "congestion_velocity_10m",
            "congestion_velocity_20m",
            "congestion_velocity_30m",
            "congestion_accel_10m",
            "congestion_vs_roll60m",
            "congestion_vs_roll30m",
            "congestion_roll30_minus_roll120",
            "congestion_state_t0",
            "congestion_state_lag_30m",
            "congestion_state_velocity_30m",
            "congestion_state_lag_24h",
            "congestion_window_lag_24h",
            "congestion_window_delta_24h",
        )
    },
    **{
        f: "Cyclical & Target Time"
        for f in (
            "hour",
            "minute",
            "day_of_week",
            "is_weekend",
            "minute_of_day",
            "sin_time",
            "cos_time",
            "sin_time_2",
            "cos_time_2",
            "target_minute_of_day",
            "target_hour",
            "target_sin_time",
            "target_cos_time",
            "target_sin_time_2",
            "target_cos_time_2",
            "is_morning_rush_target",
            "is_evening_rush_target",
            "is_dusk_transition",
            "is_night_target",
        )
    },
    **{
        f: "Spatial Graph & Network Pulse"
        for f in (
            "cam_id_cat",
            "corridor",
            "district",
            "direction",
            "pair_type",
            "lat",
            "lon",
            "dist_cbd_km",
            "nbr_idw_congestion_2km_t0",
            "nbr_idw_congestion_5km_t0",
            "nbr_idw_congestion_5km_roll60m",
            "nbr_knn5_congestion_t0",
            "nbr_knn5_congestion_roll60m",
            "nbr_knn5_velocity_30m",
            "corridor_congestion_t0",
            "corridor_congestion_roll60m",
            "district_congestion_t0",
            "district_congestion_roll60m",
            "pair_opp_congestion_t0",
            "pair_opp_congestion_roll60m",
            "city_congestion_t0",
            "city_congestion_roll30m",
            "city_congestion_roll60m",
            "city_ewm_60m",
            "city_velocity_30m",
            "cam_minus_nbr5km_roll60m",
            "cam_minus_city_roll60m",
        )
    },
    **{
        f: "Historical Profile & Regime Anomaly"
        for f in HISTORICAL_ANOMALY_FEATURES
    },
    **{
        f: "Weather, Optical & CV Rain"
        for f in (
            "rain_mm",
            "rain_mm_lag1h",
            "rain_mm_lag2h",
            "rain_mm_roll3h_sum",
            "rain_mm_roll6h_sum",
            "temp_c",
            "humidity_pct",
            "wind_speed_kmh",
            "pm25",
            "no2",
            "co",
            "brightness_mean",
            "brightness_lag_10m",
            "brightness_delta_10m",
            "contrast_std",
            "glare_ratio",
            "low_visibility_flag",
            "visual_rain_flag",
            "wet_road_flag",
            "rain_severity_score",
            "rain_severity_lag_10m",
            "rain_severity_lag_30m",
            "rain_severity_roll_mean_60m",
            "wet_road_rate_60m",
            "visual_rain_rate_60m",
            "nbr_idw_rain_5km_t0",
            "city_rain_rate_t0",
            "city_wet_rate_t0",
            "city_rain_severity_t0",
            "rain_x_flood_prior",
            "api_rain_x_flood_prior",
        )
    },
    **{
        f: "Land-Use POIs & Traffy Flood Priors"
        for f in (
            "nearby_transit_count",
            "nearby_school_count",
            "nearby_mall_count",
            "nearby_hospital_count",
            "poi_total_count",
            "traffy_complaint_count",
            "traffy_flood_count",
            "traffy_traffic_count",
            "traffy_flood_6m",
            "traffy_traffic_6m",
            "traffy_complaint_6m",
        )
    },
}


def resolve_analytics_metrics(
    analytics_path: str | Path | None = None,
    sample: bool = False,
) -> tuple[pd.DataFrame, str]:
    """Load Task 04 analytics_traffic_metrics from canonical, staged, or standalone fallback."""
    candidates: list[tuple[Path, str]] = []
    if analytics_path is not None:
        candidates.append((Path(analytics_path), f"cli:{analytics_path}"))
    candidates.append((CANONICAL_ANALYTICS_PATH, "canonical:data/analytics_traffic_metrics.parquet"))
    candidates.append((STAGE04_STAGED_ANALYTICS, "staged:workspace/stage04_inputs/analytics_traffic_metrics.parquet"))

    df: pd.DataFrame | None = None
    source_desc = ""
    for path, label in candidates:
        if path.exists():
            df = pd.read_parquet(path)
            source_desc = label
            break

    if df is None:
        print(
            "[WARN] data/analytics_traffic_metrics.parquet not found; running standalone "
            "Task 04 Module 2.1 congestion_index fallback with zeroed CV rain flags."
        )
        veh_path = SAMPLE_VEH_PATH if sample else FULL_VEH_PATH
        veh = pd.read_parquet(veh_path)
        man = pd.read_parquet(
            MANIFEST_PATH,
            columns=["cam_id", "timestamp", "brightness_mean", "contrast_std", "glare_ratio"],
        )
        m = veh.merge(man, on=["cam_id", "timestamp"], how="left")
        m["pcu_score"] = (
            0.33 * m["motorcycle_count"]
            + 1.00 * m["car_count"]
            + 2.00 * m["bus_count"]
            + 2.50 * m["truck_count"]
        )
        m["low_visibility_flag"] = (m["brightness_mean"] < 55.0) | (m["contrast_std"] < 30.0)
        occ = m["road_occupancy_ratio"].clip(0.0, 1.0)
        fg = m["foreground_ratio"].clip(0.0, 1.0)
        m["composite_density"] = np.where(
            m["low_visibility_flag"],
            0.35 * occ + 0.65 * fg,
            0.70 * occ + 0.30 * fg,
        )
        p95 = m.groupby("cam_id")["composite_density"].transform(
            lambda s: max(float(np.nanpercentile(s, 95)), 1e-6)
        )
        m["congestion_index"] = (m["composite_density"] / p95 * 100.0).clip(0.0, 100.0)
        m["visual_rain_flag"] = False
        m["wet_road_flag"] = False
        m["rain_severity_score"] = 0.0
        df = m[
            [
                "cam_id",
                "timestamp",
                "pcu_score",
                "composite_density",
                "congestion_index",
                "low_visibility_flag",
                "visual_rain_flag",
                "wet_road_flag",
                "rain_severity_score",
            ]
        ].copy()
        source_desc = "fallback:standalone_module_2_1"

    df["cam_id"] = df["cam_id"].astype("int64")
    df["timestamp"] = pd.to_datetime(df["timestamp"]).astype("datetime64[us]")
    if sample:
        sample_cams = pd.read_parquet(SAMPLE_VEH_PATH, columns=["cam_id"])["cam_id"].unique()
        df = df[df["cam_id"].isin(sample_cams)].copy()
    return df.sort_values(["cam_id", "timestamp"]).reset_index(drop=True), source_desc


def classify_traffic_alert(values: np.ndarray | pd.Series) -> pd.Series:
    """Map predicted congestion scores (0-100) to actionable Task 05 alert tiers."""
    arr = np.asarray(values, dtype=float)
    labels = np.where(
        arr >= 75.0,
        "Gridlock Warning (>=75)",
        np.where(arr >= 40.0, "Moderate (40-74)", "Free Flow (<40)"),
    )
    return pd.Series(labels, dtype="string")


def _fit_smoothed_profiles(ref_df: pd.DataFrame) -> dict[str, Any]:
    """Fit Empirical-Bayes smoothed (cam_id, bin10) and city profiles on ref_df only."""
    prof_col = "congestion_state_t0" if "congestion_state_t0" in ref_df.columns else "congestion_index"
    global_mean = float(ref_df[prof_col].mean())
    cam_stats = (
        ref_df.groupby("cam_id")[prof_col]
        .agg(
            hist_cam_mean="mean",
            hist_cam_std="std",
            hist_cam_q75=lambda s: float(np.nanpercentile(s, 75)),
        )
        .reset_index()
    )
    cam_stats["hist_cam_std"] = cam_stats["hist_cam_std"].fillna(float(ref_df[prof_col].std()))

    # City-wide profile per 10-min bin with [0.25, 0.50, 0.25] neighbor-bin smoothing
    city_raw = ref_df.groupby("bin10")[prof_col].mean()
    all_bins = sorted(ref_df["bin10"].unique())
    city_smooth: dict[int, float] = {}
    for b in all_bins:
        vals, wts = [], []
        for offset, w in [(-10, 0.25), (0, 0.50), (10, 0.25)]:
            if (b + offset) in city_raw.index:
                vals.append(float(city_raw.loc[b + offset]))
                wts.append(w)
        city_smooth[int(b)] = float(np.average(vals, weights=wts)) if vals else global_mean

    # Camera x 10-min bin profile with 30-min kernel smoothing + EB shrinkage toward cam_mean
    cb_raw = (
        ref_df.groupby(["cam_id", "bin10"])[prof_col]
        .agg(["sum", "count"])
    )
    cam_mean_map = cam_stats.set_index("cam_id")["hist_cam_mean"].to_dict()
    shrink_m = 3.0
    cb_records: list[tuple[int, int, float]] = []
    for cid, cmean in cam_mean_map.items():
        for b in all_bins:
            w_sum = 0.0
            w_cnt = 0.0
            for offset, w in [(-10, 0.25), (0, 0.50), (10, 0.25)]:
                key = (cid, b + offset)
                if key in cb_raw.index:
                    row = cb_raw.loc[key]
                    w_sum += w * float(row["sum"])
                    w_cnt += w * float(row["count"])
            val = (w_sum + shrink_m * cmean) / (w_cnt + shrink_m) if w_cnt > 0 else cmean
            cb_records.append((int(cid), int(b), float(val)))
    cb_df = pd.DataFrame(cb_records, columns=["cam_id", "bin10", "hist_cam_bin"])

    # Weekend-specific camera bin shrunk toward hist_cam_bin (useful when Saturday exists in train)
    wknd_raw = (
        ref_df[ref_df["is_weekend"] == 1]
        .groupby(["cam_id", "bin10"])[prof_col]
        .agg(["sum", "count"])
    )
    cb_map = cb_df.set_index(["cam_id", "bin10"])["hist_cam_bin"].to_dict()
    wknd_records: list[tuple[int, int, float]] = []
    for (cid, b), base_val in cb_map.items():
        w_sum = 0.0
        w_cnt = 0.0
        for offset, w in [(-10, 0.25), (0, 0.50), (10, 0.25)]:
            key = (cid, b + offset)
            if key in wknd_raw.index:
                row = wknd_raw.loc[key]
                w_sum += w * float(row["sum"])
                w_cnt += w * float(row["count"])
        val = (w_sum + 2.0 * base_val) / (w_cnt + 2.0) if w_cnt > 0 else base_val
        wknd_records.append((cid, b, float(val)))
    wknd_df = pd.DataFrame(wknd_records, columns=["cam_id", "bin10", "hist_cam_wknd_bin"])

    return {
        "global_mean": global_mean,
        "cam_stats": cam_stats,
        "city_map": city_smooth,
        "cb_df": cb_df,
        "wknd_df": wknd_df,
    }


def _apply_profiles(target_df: pd.DataFrame, prof: dict[str, Any]) -> pd.DataFrame:
    """Apply fitted out-of-day profiles and derive real-time anomaly features."""
    out = target_df.copy()
    gmean = prof["global_mean"]

    cam_stats = prof["cam_stats"]
    out = out.merge(cam_stats, on="cam_id", how="left")
    out["hist_cam_mean"] = out["hist_cam_mean"].fillna(gmean)
    out["hist_cam_std"] = out["hist_cam_std"].fillna(25.0)
    out["hist_cam_q75"] = out["hist_cam_q75"].fillna(out["hist_cam_mean"] + 20.0)

    cb_map = prof["cb_df"].set_index(["cam_id", "bin10"])["hist_cam_bin"]
    wknd_map = prof["wknd_df"].set_index(["cam_id", "bin10"])["hist_cam_wknd_bin"]
    city_map = prof["city_map"]

    idx_t0 = pd.MultiIndex.from_arrays([out["cam_id"].values, out["bin10"].values])
    idx_t30 = pd.MultiIndex.from_arrays([out["cam_id"].values, out["target_bin10"].values])

    out["hist_cam_bin_t0"] = pd.Series(idx_t0.map(cb_map), index=out.index).fillna(out["hist_cam_mean"]).astype(float)
    out["hist_cam_bin_t30"] = pd.Series(idx_t30.map(cb_map), index=out.index).fillna(out["hist_cam_mean"]).astype(float)
    out["hist_cam_expected_delta_30m"] = out["hist_cam_bin_t30"] - out["hist_cam_bin_t0"]

    wknd_t30 = pd.Series(idx_t30.map(wknd_map), index=out.index).fillna(out["hist_cam_bin_t30"]).astype(float)
    out["hist_cam_wknd_bin_t30"] = np.where(
        out["is_weekend"] == 1,
        wknd_t30,
        out["hist_cam_bin_t30"],
    )

    out["hist_city_bin_t0"] = out["bin10"].map(city_map).fillna(gmean).astype(float)
    out["hist_city_bin_t30"] = out["target_bin10"].map(city_map).fillna(gmean).astype(float)
    out["hist_city_expected_delta_30m"] = out["hist_city_bin_t30"] - out["hist_city_bin_t0"]

    out["city_anomaly_t0"] = out["city_congestion_t0"] - out["hist_city_bin_t0"]
    out["city_anomaly_roll60m"] = out["city_congestion_roll60m"] - out["hist_city_bin_t0"]
    out["city_anomaly_ewm60m"] = out["city_ewm_60m"] - out["hist_city_bin_t0"]
    out["cam_anomaly_t0"] = out["congestion_t0"] - out["hist_cam_bin_t0"]
    out["cam_anomaly_roll60m"] = out["congestion_roll_mean_60m"] - out["hist_cam_bin_t0"]
    out["cam_ewm60_anomaly"] = out["congestion_ewm_60m"] - out["hist_cam_bin_t0"]
    out["cam_day_so_far_anomaly"] = out["congestion_day_expanding_mean"] - out["hist_cam_mean"]
    out["nbr_anomaly_roll60m"] = out["nbr_idw_congestion_5km_roll60m"] - out["hist_city_bin_t0"]
    out["projected_state_t30"] = np.clip(
        out["hist_cam_bin_t30"]
        + 0.50 * out["cam_anomaly_roll60m"].fillna(0.0)
        + 0.50 * out["city_anomaly_roll60m"].fillna(0.0),
        0.0,
        100.0,
    )
    out["projected_state_t30_ewm"] = np.clip(
        out["hist_cam_bin_t30"]
        + 0.60 * out["cam_ewm60_anomaly"].fillna(0.0)
        + 0.40 * out["city_anomaly_ewm60m"].fillna(0.0),
        0.0,
        100.0,
    )
    return out


def add_leakfree_historical_profiles(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    lodo_for_train: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute historical diurnal baselines with strict out-of-day anti-leakage.

    - For ``eval_df``, profiles are fitted strictly on all rows of ``train_df``.
    - For ``train_df`` when ``lodo_for_train=True``, each day ``d`` receives profiles
      fitted only on the remaining days ``date != d`` inside ``train_df``.
    """
    profile_cols = list(HISTORICAL_ANOMALY_FEATURES)
    clean_train = train_df.drop(columns=[c for c in profile_cols if c in train_df.columns])
    clean_eval = eval_df.drop(columns=[c for c in profile_cols if c in eval_df.columns])

    # Apply full train_df profiles onto eval_df
    full_prof = _fit_smoothed_profiles(clean_train)
    eval_out = _apply_profiles(clean_eval, full_prof)

    unique_days = sorted(clean_train["date"].unique())
    if not lodo_for_train or len(unique_days) < 2:
        train_out = _apply_profiles(clean_train, full_prof)
        return train_out, eval_out

    day_parts: list[pd.DataFrame] = []
    for d in unique_days:
        ref = clean_train[clean_train["date"] != d]
        cur = clean_train[clean_train["date"] == d]
        prof_d = _fit_smoothed_profiles(ref)
        day_parts.append(_apply_profiles(cur, prof_d))
    train_out = pd.concat(day_parts, axis=0).sort_index()
    return train_out, eval_out


def align_categoricals(
    df: pd.DataFrame,
    categories_map: dict[str, list[str]],
    cat_cols: Sequence[str] = CATEGORICAL_FEATURES,
) -> pd.DataFrame:
    """Enforce consistent string pandas Categorical levels across train/val/test/SHAP."""
    out = df.copy()
    for col in cat_cols:
        if col not in out.columns:
            continue
        levels = categories_map[col]
        vals = out[col].astype("string").fillna("None").astype(str)
        out[col] = pd.Categorical(vals, categories=levels)
    return out


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_naive: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute standard regression accuracy metrics on unmasked numeric arrays."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    medae = float(np.median(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    bias = float(np.mean(err))
    res: dict[str, Any] = {
        "n_samples": int(len(yt)),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "medae": round(medae, 4),
        "bias": round(bias, 4),
    }
    if y_naive is not None:
        yn = np.asarray(y_naive, dtype=float)
        naive_mae = float(np.mean(np.abs(yn - yt)))
        naive_rmse = float(np.sqrt(np.mean((yn - yt) ** 2)))
        res["mae_improvement_vs_naive_pct"] = round(
            (naive_mae - mae) / max(naive_mae, 1e-9) * 100.0, 2
        )
        res["rmse_improvement_vs_naive_pct"] = round(
            (naive_rmse - rmse) / max(naive_rmse, 1e-9) * 100.0, 2
        )
    return res


def compute_alert_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    gridlock_threshold: float = 75.0,
) -> dict[str, float]:
    """Evaluate 3-tier early-warning classification & >=75 Gridlock detection."""
    from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    true_tier = classify_traffic_alert(yt)
    pred_tier = np.where(
        yp >= gridlock_threshold,
        "Gridlock Warning (>=75)",
        np.where(yp >= 40.0, "Moderate (40-74)", "Free Flow (<40)"),
    )
    true_bin = (yt >= 75.0).astype(int)
    pred_bin = (yp >= gridlock_threshold).astype(int)
    score_prob = np.clip(yp / 100.0, 0.0, 1.0)

    out: dict[str, float] = {
        "threshold_used": float(gridlock_threshold),
        "alert_3tier_accuracy": round(float(accuracy_score(true_tier, pred_tier)), 4),
        "alert_3tier_macro_f1": round(float(f1_score(true_tier, pred_tier, average="macro", zero_division=0)), 4),
        "gridlock_75_precision": round(float(precision_score(true_bin, pred_bin, zero_division=0)), 4),
        "gridlock_75_recall": round(float(recall_score(true_bin, pred_bin, zero_division=0)), 4),
        "gridlock_75_f1": round(float(f1_score(true_bin, pred_bin, zero_division=0)), 4),
    }
    if len(np.unique(true_bin)) > 1:
        out["gridlock_75_roc_auc"] = round(float(roc_auc_score(true_bin, score_prob)), 4)
        out["gridlock_75_pr_auc"] = round(float(average_precision_score(true_bin, score_prob)), 4)
    return out
