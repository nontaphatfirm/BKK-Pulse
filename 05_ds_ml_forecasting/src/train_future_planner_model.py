"""Train strictly exogenous Future Trip Planner + P80 Peak Risk models across 7 days."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
CLEAN_DIR = PROJECT_ROOT / "Dataset_Clean_V1"
MODELS_DIR = PROJECT_ROOT / "models"
TRAIN_END_DATE = "2026-08-29"
TEST_START_DATE = "2026-08-30"

CATEGORICAL_FEATURES = ["cam_id_cat", "corridor_cat", "district_cat", "direction_cat"]
NUMERIC_FEATURES = [
    "lat",
    "lon",
    "dist_cbd_km",
    "poi_total_count",
    "nearby_transit_count",
    "nearby_school_count",
    "nearby_mall_count",
    "traffy_flood_count",
    "traffy_traffic_count",
    "day_type",
    "is_weekend",
    "hour",
    "minute_of_day",
    "sin_time",
    "cos_time",
    "sin_time_2",
    "cos_time_2",
    "sin_time_3",
    "cos_time_3",
    "is_morning_rush",
    "is_evening_rush",
    "rain_mm",
    "rain_roll3h",
    "rain_log",
    "rain_x_flood",
]
MONOTONE_POSITIVE = {"rain_mm", "rain_roll3h", "rain_log", "rain_x_flood"}
ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
MONOTONE_CONSTRAINTS = [1 if f in MONOTONE_POSITIVE else 0 for f in ALL_FEATURES]

CANDIDATE_CONFIGS: dict[str, dict[str, Any]] = {
    "huber_mc60_L31": {
        "objective": "huber",
        "alpha": 8.0,
        "metric": "mae",
        "learning_rate": 0.04,
        "num_leaves": 31,
        "min_child_samples": 60,
        "cat_smooth": 10.0,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
    },
    "huber_mc20_L63": {
        "objective": "huber",
        "alpha": 12.0,
        "metric": "mae",
        "learning_rate": 0.04,
        "num_leaves": 63,
        "min_child_samples": 20,
        "cat_smooth": 5.0,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 3.0,
    },
    "l2_mc20_L63": {
        "objective": "regression",
        "metric": "mae",
        "learning_rate": 0.04,
        "num_leaves": 63,
        "min_child_samples": 20,
        "cat_smooth": 5.0,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 3.0,
    },
}

P80_PARAMS: dict[str, Any] = {
    "objective": "quantile",
    "alpha": 0.80,
    "metric": "quantile",
    "learning_rate": 0.04,
    "num_leaves": 47,
    "min_child_samples": 25,
    "cat_smooth": 5.0,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.5,
    "reg_lambda": 3.0,
}


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    err = y_p - y_t
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {"mae": round(mae, 4), "rmse": round(rmse, 4), "r2": round(r2, 4)}


def _pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float = 0.80) -> float:
    diff = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


def build_training_dataset() -> tuple[pd.DataFrame, dict[str, list[str]], list[dict[str, Any]], float]:
    """Assemble strictly exogenous 7-day feature table with zero t0 CCTV lags."""
    analytics = pd.read_parquet(
        DATA_DIR / "analytics_traffic_metrics.parquet",
        columns=["cam_id", "timestamp", "congestion_index", "congestion_index_smooth"],
    )
    ext = pd.read_parquet(
        DATA_DIR / "external_weather_poi.parquet",
        columns=[
            "cam_id",
            "timestamp",
            "rain_mm",
            "poi_total_count",
            "nearby_transit_count",
            "nearby_school_count",
            "nearby_mall_count",
        ],
    )
    traffy = pd.read_parquet(
        DATA_DIR / "traffy_camera_counts.parquet",
        columns=["cam_id", "traffy_flood_count", "traffy_traffic_count"],
    )
    meta = pd.read_parquet(
        CLEAN_DIR / "cctv_info_cleaned.parquet",
        columns=["cam_id", "lat", "lon", "district", "corridor", "direction"],
    )
    corridor_order = pd.read_parquet(
        DATA_DIR / "corridor_camera_order.parquet",
        columns=["cam_id", "dist_cbd_km"],
    )

    ext["cam_id"] = ext["cam_id"].astype(int)
    ext["timestamp"] = pd.to_datetime(ext["timestamp"])
    ext = ext.sort_values(["cam_id", "timestamp"]).reset_index(drop=True)
    ext["rain_roll3h"] = ext.groupby("cam_id")["rain_mm"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    train_max_rain_mm = float(ext["rain_mm"].max())

    df = analytics.copy()
    df["cam_id"] = df["cam_id"].astype(int)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour_ts"] = df["timestamp"].dt.floor("h")

    df = (
        df.merge(
            ext,
            left_on=["cam_id", "hour_ts"],
            right_on=["cam_id", "timestamp"],
            how="left",
            suffixes=("", "_ext"),
        )
        .drop(columns=["timestamp_ext", "hour_ts"])
        .merge(traffy, on="cam_id", how="left")
        .merge(meta, on="cam_id", how="left")
        .merge(corridor_order, on="cam_id", how="left")
    )

    dow = df["timestamp"].dt.dayofweek
    df["day_type"] = np.where(dow == 5, 1, np.where(dow == 6, 2, 0)).astype("float32")
    df["is_weekend"] = (df["day_type"] >= 1).astype("float32")
    df["hour"] = df["timestamp"].dt.hour.astype("float32")
    df["minute_of_day"] = (df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute).astype("float32")

    ang = 2.0 * math.pi * (df["minute_of_day"] / 1440.0)
    df["sin_time"] = np.sin(ang).astype("float32")
    df["cos_time"] = np.cos(ang).astype("float32")
    df["sin_time_2"] = np.sin(2.0 * ang).astype("float32")
    df["cos_time_2"] = np.cos(2.0 * ang).astype("float32")
    df["sin_time_3"] = np.sin(3.0 * ang).astype("float32")
    df["cos_time_3"] = np.cos(3.0 * ang).astype("float32")
    df["is_morning_rush"] = ((df["day_type"] == 0) & (df["hour"] >= 7) & (df["hour"] <= 9)).astype("float32")
    df["is_evening_rush"] = ((df["day_type"] == 0) & (df["hour"] >= 16) & (df["hour"] <= 19)).astype("float32")

    df["rain_mm"] = df["rain_mm"].fillna(0.0).astype("float32")
    df["rain_roll3h"] = df["rain_roll3h"].fillna(df["rain_mm"]).astype("float32")
    df["rain_log"] = np.log1p(df["rain_mm"]).astype("float32")
    df["traffy_flood_count"] = df["traffy_flood_count"].fillna(0.0).astype("float32")
    df["rain_x_flood"] = (df["rain_log"] * np.log1p(df["traffy_flood_count"])).astype("float32")

    df["cam_id_cat"] = df["cam_id"].astype(str)
    df["corridor_cat"] = df["corridor"].fillna("None").astype(str)
    df["district_cat"] = df["district"].fillna("None").astype(str)
    df["direction_cat"] = df["direction"].fillna("None").astype(str)

    categories_map: dict[str, list[str]] = {}
    for c in CATEGORICAL_FEATURES:
        cats = sorted(df[c].astype(str).unique().tolist())
        if "None" not in cats:
            cats.append("None")
        categories_map[c] = cats
        df[c] = pd.Categorical(df[c].astype(str), categories=cats)

    for c in NUMERIC_FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).astype("float32")

    df["date_str"] = df["timestamp"].dt.strftime("%Y-%m-%d")

    static_cols = [
        "cam_id",
        "cam_id_cat",
        "corridor_cat",
        "district_cat",
        "direction_cat",
        "lat",
        "lon",
        "dist_cbd_km",
        "poi_total_count",
        "nearby_transit_count",
        "nearby_school_count",
        "nearby_mall_count",
        "traffy_flood_count",
        "traffy_traffic_count",
    ]
    static_df = df[static_cols].drop_duplicates("cam_id").sort_values("cam_id")
    per_cam_static = []
    for row in static_df.to_dict(orient="records"):
        clean_row: dict[str, Any] = {}
        for k, v in row.items():
            if k == "cam_id":
                clean_row[k] = int(v)
            elif k in CATEGORICAL_FEATURES:
                clean_row[k] = str(v)
            else:
                clean_row[k] = float(v)
        per_cam_static.append(clean_row)

    return df, categories_map, per_cam_static, train_max_rain_mm


def _run_lodo_folds(
    df: pd.DataFrame,
    dates: list[str],
    cfg_params: dict[str, Any],
    return_dry_oof: bool = False,
    target_override: np.ndarray | None = None,
    zero_rain_features: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[int], list[dict[str, Any]]]:
    is_quantile = cfg_params.get("objective") == "quantile"
    params = {
        **cfg_params,
        **({} if is_quantile else {"monotone_constraints": MONOTONE_CONSTRAINTS, "monotone_constraints_method": "advanced"}),
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }
    X_all = df[ALL_FEATURES].copy()
    if zero_rain_features:
        for rcol in ("rain_mm", "rain_roll3h", "rain_log", "rain_x_flood"):
            X_all[rcol] = np.float32(0.0)
    y_target = target_override if target_override is not None else df["congestion_index_smooth"].to_numpy(dtype=float)

    oof = np.zeros(len(df), dtype=float)
    oof_dry = np.zeros(len(df), dtype=float)
    best_iters: list[int] = []
    fold_stats: list[dict[str, Any]] = []

    for hold_date in dates:
        val_mask = (df["date_str"] == hold_date).to_numpy()
        tr_mask = ~val_mask
        dtrain = lgb.Dataset(
            X_all.loc[tr_mask],
            label=y_target[tr_mask],
            categorical_feature=CATEGORICAL_FEATURES,
            free_raw_data=False,
        )
        dval = lgb.Dataset(
            X_all.loc[val_mask],
            label=y_target[val_mask],
            categorical_feature=CATEGORICAL_FEATURES,
            reference=dtrain,
            free_raw_data=False,
        )
        model = lgb.train(
            params,
            dtrain,
            num_boost_round=900,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        b_iter = int(model.best_iteration or 250)
        best_iters.append(b_iter)
        X_val = X_all.loc[val_mask]
        raw_val = model.predict(X_val, num_iteration=b_iter)
        pred_val = raw_val if is_quantile else np.clip(raw_val, 0.0, 100.0)
        oof[val_mask] = pred_val
        if return_dry_oof:
            X_val_dry = X_val.copy()
            for rcol in ("rain_mm", "rain_roll3h", "rain_log", "rain_x_flood"):
                X_val_dry[rcol] = np.float32(0.0)
            raw_dry = model.predict(X_val_dry, num_iteration=b_iter)
            oof_dry[val_mask] = raw_dry if is_quantile else np.clip(raw_dry, 0.0, 100.0)
        fold_stats.append(
            {
                "date": hold_date,
                "dow": pd.Timestamp(hold_date).day_name(),
                "n_rows": int(val_mask.sum()),
                "best_iter": b_iter,
                "metrics": _regression_metrics(y_target[val_mask], pred_val),
            }
        )
    return oof, oof_dry, best_iters, fold_stats


def run_lodo_cv_and_train(sample: bool = False) -> dict[str, Any]:
    df, categories_map, per_cam_static, train_max_rain_mm = build_training_dataset()
    if sample:
        sample_cams = {26, 136, 137, 150, 546}
        df = df[df["cam_id"].isin(sample_cams)].reset_index(drop=True)
    dates = sorted(df["date_str"].unique().tolist())

    X_all = df[ALL_FEATURES]
    y_smooth = df["congestion_index_smooth"].to_numpy(dtype=float)
    y_raw = df["congestion_index"].to_numpy(dtype=float)

    # 1. Strict out-of-day baseline: (cam_id, hour, is_weekend) -> (cam_id, hour)
    oof_base = np.zeros(len(df), dtype=float)
    base_fold_metrics: dict[str, dict[str, float]] = {}
    for hold_date in dates:
        val_mask = (df["date_str"] == hold_date).to_numpy()
        tr_df = df.loc[~val_mask]
        va_df = df.loc[val_mask]
        grp_wk = tr_df.groupby(["cam_id", "hour", "is_weekend"])["congestion_index_smooth"].mean()
        grp_hr = tr_df.groupby(["cam_id", "hour"])["congestion_index_smooth"].mean()
        glob_mean = float(tr_df["congestion_index_smooth"].mean())
        idx_wk = pd.MultiIndex.from_arrays([va_df["cam_id"], va_df["hour"], va_df["is_weekend"]])
        idx_hr = pd.MultiIndex.from_arrays([va_df["cam_id"], va_df["hour"]])
        base_pred = grp_wk.reindex(idx_wk).to_numpy(dtype=float, copy=True)
        miss = np.isnan(base_pred)
        if np.any(miss):
            hr_fb = grp_hr.reindex(idx_hr).to_numpy(dtype=float, copy=True)
            base_pred[miss] = hr_fb[miss]
        base_pred = np.where(np.isnan(base_pred), glob_mean, base_pred)
        oof_base[val_mask] = base_pred
        base_fold_metrics[hold_date] = _regression_metrics(y_smooth[val_mask], base_pred)

    # 2. Benchmark 3 Expected-CI candidate configs via 7-Day LODO CV + weekday 17h peak calibration
    wk17_mask = ((df["day_type"] == 0) & (df["hour"] == 17)).to_numpy()
    actual_wk17 = pd.Series(y_smooth[wk17_mask], index=df.loc[wk17_mask, "cam_id"]).groupby(level=0).mean()
    actual_ge75 = int((actual_wk17 >= 75.0).sum())
    actual_ge65 = int((actual_wk17 >= 65.0).sum())

    cand_results: dict[str, dict[str, Any]] = {}
    best_name = ""
    best_r2 = -1e9
    best_oof_mean = np.zeros(len(df), dtype=float)
    best_oof_dry = np.zeros(len(df), dtype=float)
    best_iters_sel: list[int] = []
    best_fold_stats: list[dict[str, Any]] = []

    for name, cfg in CANDIDATE_CONFIGS.items():
        oof_c, oof_dry_c, iters_c, folds_c = _run_lodo_folds(df, dates, cfg, return_dry_oof=True)
        met_sm = _regression_metrics(y_smooth, oof_c)
        met_rw = _regression_metrics(y_raw, oof_c)
        pred_wk17 = pd.Series(oof_c[wk17_mask], index=df.loc[wk17_mask, "cam_id"]).groupby(level=0).mean()
        peak_cal = {
            "actual_cams_ge75": actual_ge75,
            "oof_cams_ge75": int((pred_wk17 >= 75.0).sum()),
            "actual_cams_ge65": actual_ge65,
            "oof_cams_ge65": int((pred_wk17 >= 65.0).sum()),
            "wk17_cam_mean_corr": round(float(actual_wk17.corr(pred_wk17)), 4),
            "wk17_cam_mean_mae": round(float((actual_wk17 - pred_wk17).abs().mean()), 3),
        }
        cand_results[name] = {
            "median_best_iter": int(np.median(iters_c)),
            "vs_smooth": met_sm,
            "vs_raw": met_rw,
            "peak_calibration_wk17": peak_cal,
        }
        if met_sm["r2"] > best_r2:
            best_r2 = met_sm["r2"]
            best_name = name
            best_oof_mean = oof_c
            best_oof_dry = oof_dry_c
            best_iters_sel = iters_c
            best_fold_stats = folds_c

    # 3. Train P80 Peak Risk as non-rain-varying 80th-percentile residual spread over monotonic mean
    # Guarantees P80 is strictly monotonically non-decreasing with rainfall across all 100 cameras
    oof_resid_target = y_smooth - best_oof_mean
    oof_p80_spread, _, p80_iters, _ = _run_lodo_folds(
        df, dates, P80_PARAMS, return_dry_oof=False, target_override=oof_resid_target, zero_rain_features=True
    )
    oof_p80_spread = np.maximum(oof_p80_spread, 0.0)
    oof_p80 = np.clip(best_oof_mean + oof_p80_spread, 0.0, 100.0)
    oof_p80_dry = np.clip(best_oof_dry + oof_p80_spread, 0.0, 100.0)
    p80_coverage = float(np.mean(y_smooth <= oof_p80))
    p80_pinball = _pinball_loss(y_smooth, oof_p80, q=0.80)

    # 3b. Chronological Holdout Evaluation (Train Aug 25-29 -> Test Aug 30-31)
    tr_chron_mask = (df["date_str"] <= TRAIN_END_DATE).to_numpy()
    te_chron_mask = (df["date_str"] >= TEST_START_DATE).to_numpy()
    chron_holdout_metrics: dict[str, Any] = {}
    if bool(np.any(tr_chron_mask)) and bool(np.any(te_chron_mask)):
        chron_rounds = int(np.clip(round(float(np.median(best_iters_sel))), 120, 900))
        chron_ds = lgb.Dataset(
            X_all.loc[tr_chron_mask],
            label=y_smooth[tr_chron_mask],
            categorical_feature=CATEGORICAL_FEATURES,
            free_raw_data=False,
        )
        chron_params = {
            **CANDIDATE_CONFIGS[best_name],
            "monotone_constraints": MONOTONE_CONSTRAINTS,
            "monotone_constraints_method": "advanced",
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }
        chron_model = lgb.train(chron_params, chron_ds, num_boost_round=chron_rounds)
        chron_pred = np.clip(chron_model.predict(X_all.loc[te_chron_mask]), 0.0, 100.0)
        chron_holdout_metrics = {
            "train_rows": int(tr_chron_mask.sum()),
            "test_rows": int(te_chron_mask.sum()),
            "vs_smooth": _regression_metrics(y_smooth[te_chron_mask], chron_pred),
            "vs_raw": _regression_metrics(y_raw[te_chron_mask], chron_pred),
        }

    # 4. Fit final production boosters across all 7 days (60,029 rows)
    final_rounds_mean = int(np.clip(round(float(np.median(best_iters_sel))), 120, 900))
    final_rounds_p80 = int(np.clip(round(float(np.median(p80_iters))), 120, 900))

    full_ds = lgb.Dataset(
        X_all,
        label=y_smooth,
        categorical_feature=CATEGORICAL_FEATURES,
        free_raw_data=False,
    )
    win_params = {
        **CANDIDATE_CONFIGS[best_name],
        "monotone_constraints": MONOTONE_CONSTRAINTS,
        "monotone_constraints_method": "advanced",
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }
    X_all_dry = X_all.copy()
    for rcol in ("rain_mm", "rain_roll3h", "rain_log", "rain_x_flood"):
        X_all_dry[rcol] = np.float32(0.0)
    p80_ds = lgb.Dataset(
        X_all_dry,
        label=oof_resid_target,
        categorical_feature=CATEGORICAL_FEATURES,
        free_raw_data=False,
    )
    p80_full_params = {
        **P80_PARAMS,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }
    final_mean_model = lgb.train(win_params, full_ds, num_boost_round=final_rounds_mean)
    final_p80_model = lgb.train(p80_full_params, p80_ds, num_boost_round=final_rounds_p80)

    if sample:
        return {"lodo_cv": {"selected_config": best_name, "lgbm_vs_smooth": _regression_metrics(y_smooth, best_oof_mean)}}

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    final_mean_model.save_model(str(MODELS_DIR / "lgbm_future_planner.txt"))
    final_p80_model.save_model(str(MODELS_DIR / "lgbm_future_planner_p80.txt"))

    # 5. Export strict Out-of-Day predictions (including strict OOF dry baseline) for archive dates
    oof_df = pd.DataFrame(
        {
            "cam_id": df["cam_id"].astype(int),
            "timestamp": pd.to_datetime(df["timestamp"]).astype("datetime64[us]"),
            "date_str": df["date_str"].astype(str),
            "congestion_index": np.round(y_raw, 2),
            "congestion_index_smooth": np.round(y_smooth, 2),
            "rain_mm": np.round(df["rain_mm"].to_numpy(dtype=float), 2),
            "rain_roll3h": np.round(df["rain_roll3h"].to_numpy(dtype=float), 2),
            "oof_pred_ci": np.round(best_oof_mean, 2),
            "oof_pred_p80": np.round(oof_p80, 2),
            "oof_pred_dry_ci": np.round(best_oof_dry, 2),
            "oof_pred_dry_p80": np.round(oof_p80_dry, 2),
        }
    )
    oof_df.to_parquet(DATA_DIR / "ml_future_planner_oof.parquet", index=False)

    for f in best_fold_stats:
        f["baseline_smooth"] = base_fold_metrics[f["date"]]
        f["lgbm_smooth"] = f.pop("metrics")

    numeric_medians = {c: round(float(df[c].median()), 6) for c in NUMERIC_FEATURES}
    lodo_summary = {
        "n_rows": int(len(df)),
        "n_folds": len(dates),
        "selected_config": best_name,
        "median_best_iter": int(np.median(best_iters_sel)),
        "final_num_boost_round": final_rounds_mean,
        "p80_final_num_boost_round": final_rounds_p80,
        "lgbm_vs_smooth": _regression_metrics(y_smooth, best_oof_mean),
        "baseline_vs_smooth": _regression_metrics(y_smooth, oof_base),
        "lgbm_vs_raw": _regression_metrics(y_raw, best_oof_mean),
        "baseline_vs_raw": _regression_metrics(y_raw, oof_base),
        "p80_empirical_coverage": round(p80_coverage, 4),
        "p80_pinball_loss": round(p80_pinball, 4),
        "peak_calibration_wk17": cand_results[best_name]["peak_calibration_wk17"],
        "candidate_comparison": cand_results,
        "folds": best_fold_stats,
    }

    schema_payload = {
        "model_name": "lgbm_future_planner",
        "selected_config": best_name,
        "target": "congestion_index_smooth",
        "p80_mode": "residual_spread_on_dry",
        "trained_rows": int(len(df)),
        "n_cameras": 100,
        "trained_dates": dates,
        "train_max_rain_mm": round(train_max_rain_mm, 3),
        "feature_columns": ALL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "monotone_positive_features": sorted(MONOTONE_POSITIVE),
        "categories": categories_map,
        "numeric_medians": numeric_medians,
        "per_camera_static_context": per_cam_static,
        "lodo_cv_metrics": {
            "lgbm_vs_smooth": lodo_summary["lgbm_vs_smooth"],
            "baseline_vs_smooth": lodo_summary["baseline_vs_smooth"],
            "lgbm_vs_raw": lodo_summary["lgbm_vs_raw"],
            "baseline_vs_raw": lodo_summary["baseline_vs_raw"],
            "p80_empirical_coverage": lodo_summary["p80_empirical_coverage"],
            "p80_pinball_loss": lodo_summary["p80_pinball_loss"],
            "peak_calibration_wk17": lodo_summary["peak_calibration_wk17"],
        },
    }
    (MODELS_DIR / "lgbm_future_planner_schema.json").write_text(
        json.dumps(schema_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    metrics_payload = {
        "task": "05_ds_ml_future_planner",
        "description": "Exogenous-only 100-camera Expected CI + P80 Peak Risk planner (Zero t0 CCTV lags; Monotonic rain constraints; 7-Day LODO CV + Chronological Holdout)",
        "trained_dates": dates,
        "n_features": len(ALL_FEATURES),
        "train_max_rain_mm": round(train_max_rain_mm, 3),
        "chronological_holdout_aug30_31": chron_holdout_metrics,
        "lodo_cv": lodo_summary,
    }
    (DATA_DIR / "ml_future_planner_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metrics_payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Future Trip Planner + P80 Risk LightGBM models.")
    parser.add_argument("--sample", action="store_true", help="Run fast 5-camera pilot check without overwriting production models.")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    res = run_lodo_cv_and_train(sample=args.sample)
    if args.sample:
        print(f"[Sample] Future Planner LODO: {res['lodo_cv']}")
        raise SystemExit(0)
    cv = res["lodo_cv"]
    print(f"Selected config: {cv['selected_config']} (mean rounds={cv['final_num_boost_round']}, p80 rounds={cv['p80_final_num_boost_round']})")
    for cname, cr in cv["candidate_comparison"].items():
        pc = cr["peak_calibration_wk17"]
        print(
            f"  Cand {cname:16s} | LODO R2={cr['vs_smooth']['r2']:.4f} MAE={cr['vs_smooth']['mae']:.3f} RMSE={cr['vs_smooth']['rmse']:.3f} "
            f"| wk17>=75: {pc['oof_cams_ge75']}/{pc['actual_cams_ge75']} | wk17>=65: {pc['oof_cams_ge65']}/{pc['actual_cams_ge65']} | wk17_corr={pc['wk17_cam_mean_corr']:.4f}"
        )
    print(f"Baseline vs Smooth: {cv['baseline_vs_smooth']}")
    print(f"Winner vs Smooth  : {cv['lgbm_vs_smooth']}")
    print(f"P80 Peak Risk CV  : coverage={cv['p80_empirical_coverage']:.4f} (target ~0.80), pinball={cv['p80_pinball_loss']:.4f}")
    for f in cv["folds"]:
        print(f"  Fold {f['date']} ({f['dow']:9s}): iter={f['best_iter']:3d} | LGBM R2={f['lgbm_smooth']['r2']:+.4f} MAE={f['lgbm_smooth']['mae']:.2f} vs Base R2={f['baseline_smooth']['r2']:+.4f}")
