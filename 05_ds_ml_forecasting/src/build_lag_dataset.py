"""Task 05 Step 1: Gap-Safe Spatio-Temporal Lag & Graph Feature Engineering.

Constructs a strictly causal (t <= t0) feature matrix paired with a wall-clock
t + 30 min target (y_target_t_plus_30m) across all 100 Bangkok CCTV cameras:
- Zero cross-day lags across the 21:00-06:00 overnight shutdown
- Zero cross-outage lags across the Aug 27 06:00-08:50 outage or error gaps
- Wall-clock merge_asof lookups rescuing frames around scattered exclusions
- Same-time-yesterday causal lags (-24h, -23h30m), time-based trailing windows,
  red-light noise disentanglement, causal spatial IDW/KNN5/corridor/pair/city
  pulse features, and Task 01/02 weather + 6-month Traffy structural priors
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from feature_utils import (
    CBD_LAT,
    CBD_LON,
    EXT_PATH,
    FULL_VEH_PATH,
    MANIFEST_PATH,
    META_PATH,
    PROJECT_ROOT,
    SAMPLE_VEH_PATH,
    SAMPLE_WORKSPACE_DIR,
    TRAFFY_CAM_PATH,
    TRAIN_END_DATE,
    WORKSPACE_DIR,
    resolve_analytics_metrics,
)


def _wallclock_lookup_within_day(
    base_df: pd.DataFrame,
    value_col: str,
    offset_minutes: float,
    min_delta_min: float,
    max_delta_min: float,
    tolerance_minutes: float = 6.0,
) -> tuple[pd.Series, pd.Series]:
    """Perform exact wall-clock lookup within (cam_id, date) using pd.merge_asof."""
    left = base_df[["cam_id", "date", "timestamp"]].copy()
    left["_orig_idx"] = base_df.index.values
    left["_query_ts"] = left["timestamp"] + pd.Timedelta(minutes=offset_minutes)

    right = base_df[["cam_id", "date", "timestamp", value_col]].rename(
        columns={"timestamp": "_match_ts", value_col: "_match_val"}
    )
    merged = pd.merge_asof(
        left.sort_values("_query_ts"),
        right.sort_values("_match_ts"),
        left_on="_query_ts",
        right_on="_match_ts",
        by=["cam_id", "date"],
        direction="nearest",
        tolerance=pd.Timedelta(minutes=tolerance_minutes),
    )
    merged = merged.set_index("_orig_idx").reindex(base_df.index)
    sign = 1.0 if offset_minutes >= 0.0 else -1.0
    delta_min = sign * (merged["_match_ts"] - merged["timestamp"]).dt.total_seconds() / 60.0
    valid = merged["_match_val"].notna() & (delta_min >= min_delta_min) & (delta_min <= max_delta_min)
    vals = pd.Series(np.where(valid, merged["_match_val"], np.nan), index=base_df.index, dtype="float64")
    matched_ts = merged["_match_ts"].where(valid)
    return vals, matched_ts


def _wallclock_lookup_yesterday(
    base_df: pd.DataFrame,
    value_col: str,
    offset_minutes_from_yesterday: float = 0.0,
    tolerance_minutes: float = 8.0,
) -> pd.Series:
    """Strictly causal same-camera lookup at timestamp - 24h + offset (never future!)."""
    if offset_minutes_from_yesterday > 30.0:
        raise ValueError("Causal safeguard violated: yesterday offset > +30m!")
    shift_min = -1440.0 + offset_minutes_from_yesterday
    left = base_df[["cam_id", "timestamp"]].copy()
    left["_orig_idx"] = base_df.index.values
    left["_query_ts"] = left["timestamp"] + pd.Timedelta(minutes=shift_min)

    right = base_df[["cam_id", "timestamp", value_col]].rename(
        columns={"timestamp": "_match_ts", value_col: "_match_val"}
    )
    merged = pd.merge_asof(
        left.sort_values("_query_ts"),
        right.sort_values("_match_ts"),
        left_on="_query_ts",
        right_on="_match_ts",
        by="cam_id",
        direction="nearest",
        tolerance=pd.Timedelta(minutes=tolerance_minutes),
    )
    merged = merged.set_index("_orig_idx").reindex(base_df.index)
    elapsed_hours = (merged["timestamp"] - merged["_match_ts"]).dt.total_seconds() / 3600.0
    # Guarantee strictly in the past (> 22 hours earlier)
    valid = merged["_match_val"].notna() & (elapsed_hours >= 22.0)
    return pd.Series(np.where(valid, merged["_match_val"], np.nan), index=base_df.index, dtype="float64")


def _compute_time_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly within-(cam_id, date) wall-clock trailing rolling & EWM stats."""
    out = df.sort_values(["cam_id", "timestamp"]).copy()
    out["visual_rain_num"] = out["visual_rain_flag"].astype("float64")
    out["wet_road_num"] = out["wet_road_flag"].astype("float64")

    # Assign contiguous segment ids inside (cam_id, date) breaking whenever gap > 25 min
    gap_min = out.groupby(["cam_id", "date"])["timestamp"].diff().dt.total_seconds().div(60.0).fillna(10.0)
    out["_seg_id"] = (gap_min > 25.0).groupby([out["cam_id"], out["date"]]).cumsum()

    indexed = out.set_index("timestamp")
    grp_day = indexed.groupby(["cam_id", "date"], sort=False)

    out["congestion_roll_mean_30m"] = grp_day["congestion_index"].rolling("30min", min_periods=1).mean().values
    roll60 = grp_day["congestion_index"].rolling("60min", min_periods=1)
    out["congestion_roll_mean_60m"] = roll60.mean().values
    out["congestion_roll_std_60m"] = grp_day["congestion_index"].rolling("60min", min_periods=2).std().fillna(0.0).values
    out["congestion_roll_median_60m"] = roll60.median().values
    out["congestion_roll_min_60m"] = roll60.min().values
    out["congestion_roll_max_60m"] = roll60.max().values
    out["congestion_roll_q25_60m"] = roll60.quantile(0.25).values
    out["congestion_roll_q75_60m"] = roll60.quantile(0.75).values
    out["congestion_roll_mean_90m"] = grp_day["congestion_index"].rolling("90min", min_periods=1).mean().values
    out["congestion_roll_mean_120m"] = grp_day["congestion_index"].rolling("120min", min_periods=1).mean().values

    out["pcu_roll_mean_60m"] = grp_day["pcu_score"].rolling("60min", min_periods=1).mean().values
    out["foreground_roll_mean_60m"] = grp_day["foreground_ratio"].rolling("60min", min_periods=1).mean().values
    out["occupancy_roll_mean_60m"] = grp_day["road_occupancy_ratio"].rolling("60min", min_periods=1).mean().values
    out["rain_severity_roll_mean_60m"] = grp_day["rain_severity_score"].rolling("60min", min_periods=1).mean().values
    out["wet_road_rate_60m"] = grp_day["wet_road_num"].rolling("60min", min_periods=1).mean().values
    out["visual_rain_rate_60m"] = grp_day["visual_rain_num"].rolling("60min", min_periods=1).mean().values

    # Expanding day mean strictly up to t0 (inclusive) within same date
    out["congestion_day_expanding_mean"] = (
        out.groupby(["cam_id", "date"], sort=False)["congestion_index"]
        .expanding(min_periods=1)
        .mean()
        .reset_index(level=[0, 1], drop=True)
        .values
    )

    # EWM inside gap-free contiguous segments within same (cam_id, date)
    seg_grp = out.groupby(["cam_id", "date", "_seg_id"], sort=False)["congestion_index"]
    out["congestion_ewm_30m"] = seg_grp.transform(lambda s: s.ewm(span=3, min_periods=1).mean())
    out["congestion_ewm_60m"] = seg_grp.transform(lambda s: s.ewm(span=6, min_periods=1).mean())

    return out.drop(columns=["visual_rain_num", "wet_road_num", "_seg_id"]).reset_index(drop=True)


def _haversine_matrix_km(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Compute pairwise Haversine distance matrix (N x N) in kilometers."""
    lat_r = np.radians(lats)
    lon_r = np.radians(lons)
    dlat = lat_r[:, None] - lat_r[None, :]
    dlon = lon_r[:, None] - lon_r[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_r[:, None]) * np.cos(lat_r[None, :]) * np.sin(dlon / 2.0) ** 2
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _compute_spatial_graph_features(df: pd.DataFrame, meta_df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal (<= t0) leave-self-out spatial neighbor, corridor, pair & city pulse features."""
    out = df.copy()
    cams = np.sort(out["cam_id"].unique())
    cam_to_idx = {int(c): i for i, c in enumerate(cams)}
    n_cams = len(cams)

    meta_sub = meta_df.set_index("cam_id").loc[cams].reset_index()
    dist_km = _haversine_matrix_km(meta_sub["lat"].values, meta_sub["lon"].values)

    # Distance to Bangkok CBD (Siam)
    d_cbd = _haversine_matrix_km(
        meta_sub["lat"].values,
        meta_sub["lon"].values,
    )
    lat_r = np.radians(meta_sub["lat"].values)
    lon_r = np.radians(meta_sub["lon"].values)
    c_lat, c_lon = np.radians(CBD_LAT), np.radians(CBD_LON)
    a_cbd = np.sin((lat_r - c_lat) / 2.0) ** 2 + np.cos(lat_r) * np.cos(c_lat) * np.sin((lon_r - c_lon) / 2.0) ** 2
    cbd_map = dict(zip(cams, 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a_cbd, 0.0, 1.0)))))
    out["dist_cbd_km"] = out["cam_id"].map(cbd_map).astype("float64")
    del d_cbd

    # Weight matrices with zeroed diagonal (leave-self-out guarantee!)
    np.fill_diagonal(dist_km, np.inf)
    W_2km = np.where(dist_km <= 2.0, 1.0 / (dist_km + 0.25), 0.0)
    W_5km = np.where(dist_km <= 5.0, 1.0 / (dist_km + 0.25), 0.0)

    k_nbrs = min(5, max(0, n_cams - 1))
    W_knn5 = np.zeros((n_cams, n_cams), dtype="float64")
    if k_nbrs > 0:
        for i in range(n_cams):
            nn_idx = np.argsort(dist_km[i])[:k_nbrs]
            W_knn5[i, nn_idx] = 1.0 / (dist_km[i, nn_idx] + 0.25)

    # Precompute aligned (time_slot x cam_idx) matrices on exact 10-min bins
    out["bin10"] = out["timestamp"].dt.hour * 60 + (out["timestamp"].dt.minute // 10) * 10
    out["_slot_key"] = out["date"].astype(str) + "_" + out["bin10"].astype(str).str.zfill(4)
    slot_vals = out["_slot_key"].unique()
    slot_to_row = {s: i for i, s in enumerate(slot_vals)}
    n_slots = len(slot_vals)

    r_idx = out["_slot_key"].map(slot_to_row).values
    c_idx = out["cam_id"].map(cam_to_idx).values

    def _to_grid(col: str, fill_nan: bool = True) -> tuple[np.ndarray, np.ndarray]:
        mat = np.full((n_slots, n_cams), np.nan, dtype="float64")
        vals = out[col].astype("float64").values
        # In the rare case two frames share same 10m bin for a camera, latest overwrite is still <= t0 bin
        mat[r_idx, c_idx] = vals
        valid_mask = (~np.isnan(mat)).astype("float64")
        clean = np.nan_to_num(mat, nan=0.0) if fill_nan else mat
        return clean, valid_mask

    ci_mat, ci_mask = _to_grid("congestion_index")
    ci_roll30_mat, _ = _to_grid("congestion_roll_mean_30m")
    ci_roll60_mat, _ = _to_grid("congestion_roll_mean_60m")
    vel30_raw = out["congestion_velocity_30m"].astype("float64").values
    out["_tmp_vel30"] = vel30_raw
    vel30_mat, vel30_mask = _to_grid("_tmp_vel30")
    rain_mat, rain_mask = _to_grid("rain_severity_score")
    out["_tmp_vrain"] = out["visual_rain_flag"].astype("float64")
    out["_tmp_wroad"] = out["wet_road_flag"].astype("float64")
    vrain_mat, vrain_mask = _to_grid("_tmp_vrain")
    wroad_mat, wroad_mask = _to_grid("_tmp_wroad")

    def _weighted_nbr(val_mat: np.ndarray, mask_mat: np.ndarray, W: np.ndarray) -> np.ndarray:
        num = val_mat @ W.T
        den = mask_mat @ W.T
        res = np.where(den > 1e-9, num / np.maximum(den, 1e-9), np.nan)
        return res[r_idx, c_idx]

    out["nbr_idw_congestion_2km_t0"] = _weighted_nbr(ci_mat, ci_mask, W_2km)
    out["nbr_idw_congestion_5km_t0"] = _weighted_nbr(ci_mat, ci_mask, W_5km)
    out["nbr_idw_congestion_5km_roll60m"] = _weighted_nbr(ci_roll60_mat, ci_mask, W_5km)
    out["nbr_knn5_congestion_t0"] = _weighted_nbr(ci_mat, ci_mask, W_knn5)
    out["nbr_knn5_congestion_roll60m"] = _weighted_nbr(ci_roll60_mat, ci_mask, W_knn5)
    out["nbr_knn5_velocity_30m"] = _weighted_nbr(vel30_mat, vel30_mask, W_knn5)
    out["nbr_idw_rain_5km_t0"] = _weighted_nbr(rain_mat, rain_mask, W_5km)

    # Leave-self-out city-wide network pulse at each 10-min slot
    city_sum_ci = ci_mat.sum(axis=1)[r_idx] - np.nan_to_num(out["congestion_index"].values, nan=0.0)
    city_cnt_ci = ci_mask.sum(axis=1)[r_idx] - out["congestion_index"].notna().astype("float64").values
    out["city_congestion_t0"] = np.where(city_cnt_ci > 0, city_sum_ci / np.maximum(city_cnt_ci, 1.0), np.nan)

    city_sum_r30 = ci_roll30_mat.sum(axis=1)[r_idx] - np.nan_to_num(out["congestion_roll_mean_30m"].values, nan=0.0)
    out["city_congestion_roll30m"] = np.where(city_cnt_ci > 0, city_sum_r30 / np.maximum(city_cnt_ci, 1.0), np.nan)

    city_sum_r60 = ci_roll60_mat.sum(axis=1)[r_idx] - np.nan_to_num(out["congestion_roll_mean_60m"].values, nan=0.0)
    out["city_congestion_roll60m"] = np.where(city_cnt_ci > 0, city_sum_r60 / np.maximum(city_cnt_ci, 1.0), np.nan)

    # Causal city-wide trailing EWM(60m) along sorted 10-min bins within each date
    out["_date_str_tmp"] = out["date"].astype(str)
    slot_city = (
        out.groupby(["_date_str_tmp", "bin10"], as_index=False)["city_congestion_t0"]
        .mean()
        .sort_values(["_date_str_tmp", "bin10"])
    )
    slot_city["city_ewm_60m"] = slot_city.groupby("_date_str_tmp")["city_congestion_t0"].transform(
        lambda s: s.ewm(span=6, min_periods=1).mean()
    )
    out["city_ewm_60m"] = (
        out[["_date_str_tmp", "bin10"]]
        .merge(slot_city[["_date_str_tmp", "bin10", "city_ewm_60m"]], on=["_date_str_tmp", "bin10"], how="left")[
            "city_ewm_60m"
        ]
        .to_numpy(dtype="float64")
    )
    out = out.drop(columns=["_date_str_tmp"])

    city_sum_v30 = vel30_mat.sum(axis=1)[r_idx] - np.nan_to_num(out["_tmp_vel30"].values, nan=0.0)
    city_cnt_v30 = vel30_mask.sum(axis=1)[r_idx] - out["_tmp_vel30"].notna().astype("float64").values
    out["city_velocity_30m"] = np.where(city_cnt_v30 > 0, city_sum_v30 / np.maximum(city_cnt_v30, 1.0), np.nan)

    city_sum_vr = vrain_mat.sum(axis=1)[r_idx] - out["_tmp_vrain"].values
    city_cnt_vr = vrain_mask.sum(axis=1)[r_idx] - 1.0
    out["city_rain_rate_t0"] = np.where(city_cnt_vr > 0, city_sum_vr / np.maximum(city_cnt_vr, 1.0), np.nan)

    city_sum_wr = wroad_mat.sum(axis=1)[r_idx] - out["_tmp_wroad"].values
    out["city_wet_rate_t0"] = np.where(city_cnt_vr > 0, city_sum_wr / np.maximum(city_cnt_vr, 1.0), np.nan)

    city_sum_rs = rain_mat.sum(axis=1)[r_idx] - np.nan_to_num(out["rain_severity_score"].values, nan=0.0)
    out["city_rain_severity_t0"] = np.where(city_cnt_vr > 0, city_sum_rs / np.maximum(city_cnt_vr, 1.0), np.nan)

    # Leave-self-out group means (corridor, district, pair_id) at each 10-min slot
    def _leave_self_out_group(group_col: str, val_col: str, exclude_none: bool = True) -> pd.Series:
        grp_sum = out.groupby(["_slot_key", group_col])[val_col].transform("sum") - out[val_col]
        grp_cnt = out.groupby(["_slot_key", group_col])[val_col].transform("count") - out[val_col].notna().astype(int)
        res = np.where(grp_cnt > 0, grp_sum / np.maximum(grp_cnt, 1), np.nan)
        if exclude_none:
            res = np.where(out[group_col].astype(str) == "None", np.nan, res)
        return pd.Series(res, index=out.index, dtype="float64")

    out["corridor_congestion_t0"] = _leave_self_out_group("corridor", "congestion_index", exclude_none=True)
    out["corridor_congestion_roll60m"] = _leave_self_out_group("corridor", "congestion_roll_mean_60m", exclude_none=True)
    out["district_congestion_t0"] = _leave_self_out_group("district", "congestion_index", exclude_none=False)
    out["district_congestion_roll60m"] = _leave_self_out_group("district", "congestion_roll_mean_60m", exclude_none=False)
    out["pair_opp_congestion_t0"] = _leave_self_out_group("pair_id", "congestion_index", exclude_none=True)
    out["pair_opp_congestion_roll60m"] = _leave_self_out_group("pair_id", "congestion_roll_mean_60m", exclude_none=True)

    # Relative spatial contrast features
    out["cam_minus_nbr5km_roll60m"] = out["congestion_roll_mean_60m"] - out["nbr_idw_congestion_5km_roll60m"]
    out["cam_minus_city_roll60m"] = out["congestion_roll_mean_60m"] - out["city_congestion_roll60m"]

    return out.drop(columns=["_slot_key", "_tmp_vel30", "_tmp_vrain", "_tmp_wroad"])


def _run_antileakage_audit(df: pd.DataFrame) -> None:
    """Assert strict time-series causality and Data Contract invariants."""
    assert df.duplicated(subset=["cam_id", "timestamp"]).sum() == 0, "Duplicate (cam_id, timestamp) PK found!"
    assert df["cam_id"].dtype == np.int64, f"cam_id must be int64, got {df['cam_id'].dtype}"
    assert str(df["timestamp"].dtype) == "datetime64[us]", f"timestamp must be datetime64[us], got {df['timestamp'].dtype}"
    assert (df["target_delta_min"] >= 25.0).all() and (df["target_delta_min"] <= 36.0).all(), "Target lead delta outside [25, 36] min!"
    assert (df["target_timestamp"].dt.date == df["date"]).all(), "Cross-day target leakage detected!"
    assert df["y_target_t_plus_30m"].notna().all(), "Null target found!"
    assert df["y_target_raw_t30"].notna().all(), "Null raw t+30m diagnostic target found!"
    assert (df["_ts_t10"] > df["timestamp"]).all() and (df["_ts_t10"].dt.date == df["date"]).all(), "t+10m leakage!"
    assert (df["_ts_t20"] > df["_ts_t10"]).all() and (df["_ts_t20"].dt.date == df["date"]).all(), "t+20m leakage!"
    # Check Aug 27 morning outage has zero invalid lag bleed-through
    aug27_morning = df[(df["date_str"] == "2026-08-27") & (df["timestamp"].dt.hour == 8) & (df["timestamp"].dt.minute <= 55)]
    if not aug27_morning.empty:
        assert aug27_morning["congestion_lag_10m"].isna().all(), "Aug 27 post-outage frame leaked lag_10m!"
        assert aug27_morning["congestion_lag_30m"].isna().all(), "Aug 27 post-outage frame leaked lag_30m!"


def build_dataset(sample: bool = False, analytics_path: str | Path | None = None) -> Path:
    """Build complete gap-safe spatio-temporal ML feature table and verify invariants."""
    am_df, source_desc = resolve_analytics_metrics(analytics_path=analytics_path, sample=sample)
    print(f"[Build Lag Dataset] Loaded analytics metrics ({len(am_df):,} rows) from {source_desc}")

    veh_path = SAMPLE_VEH_PATH if sample else FULL_VEH_PATH
    veh_cols = [
        "cam_id",
        "timestamp",
        "car_count",
        "motorcycle_count",
        "bus_count",
        "truck_count",
        "total_vehicle_count",
        "road_occupancy_ratio",
        "foreground_ratio",
        "filtered_static_boxes",
    ]
    veh_df = pd.read_parquet(veh_path, columns=veh_cols)
    veh_df["timestamp"] = pd.to_datetime(veh_df["timestamp"]).astype("datetime64[us]")

    man_cols = [
        "cam_id",
        "timestamp",
        "brightness_mean",
        "contrast_std",
        "glare_ratio",
        "mad_from_prev",
    ]
    man_df = pd.read_parquet(MANIFEST_PATH, columns=man_cols)
    man_df["timestamp"] = pd.to_datetime(man_df["timestamp"]).astype("datetime64[us]")

    meta_cols = [
        "cam_id",
        "location_en",
        "lat",
        "lon",
        "district",
        "corridor",
        "pair_id",
        "pair_type",
        "direction",
    ]
    meta_df = pd.read_parquet(META_PATH, columns=meta_cols)
    for col in ("district", "corridor", "pair_id", "pair_type", "direction", "location_en"):
        meta_df[col] = meta_df[col].astype("string").fillna("None")

    ext_df = pd.read_parquet(EXT_PATH)
    ext_df["timestamp"] = pd.to_datetime(ext_df["timestamp"]).astype("datetime64[us]")
    ext_df = ext_df.sort_values(["cam_id", "timestamp"]).reset_index(drop=True)
    # Causal API hourly rain lags within each camera (continuous hourly series)
    grp_ext = ext_df.groupby("cam_id", sort=False)
    ext_df["rain_mm_lag1h"] = grp_ext["rain_mm"].shift(1)
    ext_df["rain_mm_lag2h"] = grp_ext["rain_mm"].shift(2)
    ext_df["rain_mm_roll3h_sum"] = grp_ext["rain_mm"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    ext_df["rain_mm_roll6h_sum"] = grp_ext["rain_mm"].transform(lambda s: s.rolling(6, min_periods=1).sum())
    ext_df = ext_df.rename(columns={"timestamp": "hour_ts"})

    traffy_df = pd.read_parquet(
        TRAFFY_CAM_PATH,
        columns=["cam_id", "traffy_flood_count", "traffy_traffic_count", "traffy_complaint_count"],
    ).rename(
        columns={
            "traffy_flood_count": "traffy_flood_6m",
            "traffy_traffic_count": "traffy_traffic_6m",
            "traffy_complaint_count": "traffy_complaint_6m",
        }
    )

    # Merge canonical tables
    df = (
        am_df.merge(veh_df, on=["cam_id", "timestamp"], how="inner")
        .merge(man_df, on=["cam_id", "timestamp"], how="left")
        .merge(meta_df, on="cam_id", how="left")
        .merge(traffy_df, on="cam_id", how="left")
    )
    df["hour_ts"] = df["timestamp"].dt.floor("h")
    df = df.merge(ext_df, on=["cam_id", "hour_ts"], how="left").drop(columns=["hour_ts"])

    df = df.sort_values(["cam_id", "timestamp"]).reset_index(drop=True)
    df["date"] = df["timestamp"].dt.date
    df["date_str"] = df["date"].astype(str)

    # Current-frame traffic & optical descriptors
    df["congestion_t0"] = df["congestion_index"].astype("float64")
    df["pcu_t0"] = df["pcu_score"].astype("float64")
    denom_veh = np.maximum(df["total_vehicle_count"].astype("float64"), 1.0)
    df["motorcycle_share_t0"] = np.where(df["total_vehicle_count"] > 0, df["motorcycle_count"] / denom_veh, 0.0)
    df["heavy_vehicle_share_t0"] = np.where(
        df["total_vehicle_count"] > 0, (df["bus_count"] + df["truck_count"]) / denom_veh, 0.0
    )
    df["foreground_ratio_t0"] = df["foreground_ratio"].astype("float64")
    df["road_occupancy_ratio_t0"] = df["road_occupancy_ratio"].astype("float64")
    df["composite_density_t0"] = df["composite_density"].astype("float64")
    df["low_visibility_flag"] = df["low_visibility_flag"].astype("int8")
    df["visual_rain_flag"] = df["visual_rain_flag"].astype("int8")
    df["wet_road_flag"] = df["wet_road_flag"].astype("int8")

    # 1. Gap-safe wall-clock Forward 30-Min Window Congestion State: mean(t+10m, t+20m, t+30m)
    y_t10, ts_t10 = _wallclock_lookup_within_day(df, "congestion_index", +10.0, 7.0, 14.0, tolerance_minutes=6.0)
    y_t20, ts_t20 = _wallclock_lookup_within_day(df, "congestion_index", +20.0, 16.0, 25.0, tolerance_minutes=6.0)
    y_t30, ts_t30 = _wallclock_lookup_within_day(df, "congestion_index", +30.0, 25.0, 36.0, tolerance_minutes=6.0)
    df["_ts_t10"] = pd.to_datetime(ts_t10).astype("datetime64[us]")
    df["_ts_t20"] = pd.to_datetime(ts_t20).astype("datetime64[us]")
    df["y_target_raw_t30"] = y_t30
    df["y_target_t_plus_30m"] = np.where(
        y_t10.notna() & y_t20.notna() & y_t30.notna(),
        (y_t10 + y_t20 + y_t30) / 3.0,
        np.nan,
    )
    df["target_timestamp"] = pd.to_datetime(ts_t30).astype("datetime64[us]")
    df["target_delta_min"] = (df["target_timestamp"] - df["timestamp"]).dt.total_seconds() / 60.0
    df["y_target_state_30m"] = df["y_target_t_plus_30m"]

    # 2. Gap-safe wall-clock autoregressive lags within (cam_id, date)
    for lag_m, min_d, max_d in [
        (10, 7.0, 14.0),
        (20, 16.0, 25.0),
        (30, 25.0, 36.0),
        (40, 35.0, 46.0),
        (50, 45.0, 56.0),
        (60, 55.0, 66.0),
    ]:
        df[f"congestion_lag_{lag_m}m"], _ = _wallclock_lookup_within_day(
            df, "congestion_index", -float(lag_m), min_d, max_d, tolerance_minutes=5.0
        )

    for col, prefix in [
        ("pcu_score", "pcu"),
        ("foreground_ratio", "foreground"),
        ("brightness_mean", "brightness"),
        ("rain_severity_score", "rain_severity"),
    ]:
        df[f"{prefix}_lag_10m"], _ = _wallclock_lookup_within_day(df, col, -10.0, 7.0, 14.0, tolerance_minutes=5.0)
        if col in ("pcu_score", "rain_severity_score"):
            df[f"{prefix}_lag_30m"], _ = _wallclock_lookup_within_day(df, col, -30.0, 25.0, 36.0, tolerance_minutes=5.0)

    # 3. Causal same-time-yesterday lags (-24h and -23h30m)
    df["congestion_lag_24h"] = _wallclock_lookup_yesterday(df, "congestion_index", 0.0, tolerance_minutes=8.0)
    df["congestion_lag_23h30m"] = _wallclock_lookup_yesterday(df, "congestion_index", +30.0, tolerance_minutes=8.0)
    df["congestion_delta_24h_next30m"] = df["congestion_lag_23h30m"] - df["congestion_lag_24h"]
    df["congestion_vs_yesterday_t0"] = df["congestion_t0"] - df["congestion_lag_24h"]

    # 4. Time-based trailing rolling & EWM features inside (cam_id, date)
    df = _compute_time_rolling_features(df)

    # Window-aligned 30-min trailing state & causal yesterday 30m-window counterparts (strictly <= t0)
    df["congestion_state_t0"] = df["congestion_roll_mean_30m"].astype("float64")
    df["congestion_state_lag_30m"], _ = _wallclock_lookup_within_day(
        df, "congestion_state_t0", -30.0, 25.0, 36.0, tolerance_minutes=5.0
    )
    df["congestion_state_velocity_30m"] = df["congestion_state_t0"] - df["congestion_state_lag_30m"]
    df["congestion_state_lag_24h"] = _wallclock_lookup_yesterday(df, "congestion_state_t0", 0.0, tolerance_minutes=8.0)
    df["congestion_window_lag_24h"] = _wallclock_lookup_yesterday(df, "congestion_state_t0", +30.0, tolerance_minutes=8.0)
    df["congestion_window_delta_24h"] = df["congestion_window_lag_24h"] - df["congestion_state_lag_24h"]

    # 5. Kinematics & red-light noise disentanglement
    df["congestion_velocity_10m"] = df["congestion_t0"] - df["congestion_lag_10m"]
    df["congestion_velocity_20m"] = (df["congestion_t0"] - df["congestion_lag_20m"]) / 2.0
    df["congestion_velocity_30m"] = (df["congestion_t0"] - df["congestion_lag_30m"]) / 3.0
    lag_vel = df["congestion_lag_10m"] - df["congestion_lag_20m"]
    df["congestion_accel_10m"] = df["congestion_velocity_10m"] - lag_vel
    df["congestion_vs_roll60m"] = df["congestion_t0"] - df["congestion_roll_mean_60m"]
    df["congestion_vs_roll30m"] = df["congestion_t0"] - df["congestion_roll_mean_30m"]
    df["congestion_roll30_minus_roll120"] = df["congestion_roll_mean_30m"] - df["congestion_roll_mean_120m"]
    df["brightness_delta_10m"] = df["brightness_mean"] - df["brightness_lag_10m"]

    # 6. Cyclical & target-time temporal features
    df["hour"] = df["timestamp"].dt.hour.astype("int64")
    df["minute"] = df["timestamp"].dt.minute.astype("int64")
    df["day_of_week"] = df["timestamp"].dt.dayofweek.astype("int64")
    df["is_weekend"] = (df["day_of_week"] >= 5).astype("int8")
    df["minute_of_day"] = df["hour"] * 60 + df["minute"]
    angle = 2.0 * np.pi * df["minute_of_day"] / 1440.0
    df["sin_time"] = np.sin(angle)
    df["cos_time"] = np.cos(angle)
    df["sin_time_2"] = np.sin(2.0 * angle)
    df["cos_time_2"] = np.cos(2.0 * angle)

    df["target_minute_of_day"] = df["minute_of_day"] + 30
    df["target_hour"] = (df["target_minute_of_day"] // 60).astype("int64")
    t_angle = 2.0 * np.pi * df["target_minute_of_day"] / 1440.0
    df["target_sin_time"] = np.sin(t_angle)
    df["target_cos_time"] = np.cos(t_angle)
    df["target_sin_time_2"] = np.sin(2.0 * t_angle)
    df["target_cos_time_2"] = np.cos(2.0 * t_angle)

    t_mod = df["target_minute_of_day"]
    df["is_morning_rush_target"] = ((t_mod >= 420) & (t_mod <= 570)).astype("int8")
    df["is_evening_rush_target"] = ((t_mod >= 990) & (t_mod <= 1170)).astype("int8")
    df["is_dusk_transition"] = ((t_mod >= 1070) & (t_mod <= 1160)).astype("int8")
    df["is_night_target"] = (t_mod >= 1110).astype("int8")

    # 7. Causal spatial graph & leave-self-out network pulse features
    df = _compute_spatial_graph_features(df, meta_df)
    df["target_bin10"] = df["bin10"] + 30
    df["cam_id_cat"] = df["cam_id"].astype(str)

    # Rain x structural flood interactions (api_rain_x_flood_prior is log-compressed for smooth What-If)
    flood_log = np.log1p(df["traffy_flood_6m"].fillna(0.0).astype("float64"))
    df["rain_x_flood_prior"] = df["rain_severity_score"].fillna(0.0) * flood_log
    df["api_rain_x_flood_prior"] = np.log1p(df["rain_mm"].fillna(0.0).clip(lower=0.0)) * flood_log

    # Keep only rows with a verified complete 3-frame forward 30m window target
    valid_df = df[df["y_target_t_plus_30m"].notna()].sort_values(["cam_id", "timestamp"]).reset_index(drop=True)
    _run_antileakage_audit(valid_df)
    valid_df = valid_df.drop(columns=["_ts_t10", "_ts_t20"])

    out_dir = SAMPLE_WORKSPACE_DIR if sample else WORKSPACE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = "ml_lag_dataset_sample.parquet" if sample else "ml_lag_dataset.parquet"
    out_path = out_dir / out_name
    valid_df.to_parquet(out_path, index=False)

    print(
        f"[Build Lag Dataset] Saved {len(valid_df):,} gap-safe rows x {len(valid_df.columns)} cols "
        f"({valid_df['cam_id'].nunique()} cams) -> {out_path.relative_to(PROJECT_ROOT)}"
    )
    print(
        f"[Build Lag Dataset] Split counts -> Train (<= {TRAIN_END_DATE}): "
        f"{(valid_df['date_str'] <= TRAIN_END_DATE).sum():,} | "
        f"Test (> {TRAIN_END_DATE}): {(valid_df['date_str'] > TRAIN_END_DATE).sum():,}"
    )
    return out_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 05: Gap-Safe Spatio-Temporal Lag Feature Engineering.")
    parser.add_argument("--sample", action="store_true", help="Build 5-camera pilot dataset into workspace/sample/.")
    parser.add_argument("--analytics-path", type=str, default=None, help="Optional path to analytics_traffic_metrics.parquet.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    build_dataset(sample=args.sample, analytics_path=args.analytics_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
