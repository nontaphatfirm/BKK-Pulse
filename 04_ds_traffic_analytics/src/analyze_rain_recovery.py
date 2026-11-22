"""
Module 2.3: CCTV Image-Processing Rain & Wet-Road Detection and Recovery Analysis.

Pipeline (Option 5 Hybrid):
  1. Loads cached Road-ROI optical features (`road_optical_features.parquet`, generating
     it automatically via `extract_rain_features.py` if missing) and adds gap-safe
     temporal context features (trailing rainfall & 10-min optical deltas).
  2. Trains & cross-validates lightweight classifiers (LogisticRegression, RandomForest,
     LightGBM via GroupKFold by cam_id) against human-labeled `golden_labels.json` when
     present — or uses a calibrated unsupervised optical+weather baseline if labels are
     not yet provided.
  3. Applies spatial consensus (<= 2.0 km neighbors, fixing sheltered under-bridge
     cameras and isolated lens smudges) + gap-safe wet-road temporal persistence.
  4. Merges `visual_rain_flag`, `wet_road_flag`, and `rain_severity_score` (0-100) into
     `data/analytics_traffic_metrics.parquet`.
  5. Quantifies dry baseline (`mu_dry`), rain/wet-road congestion surge
     (`delta_congestion_rain`), recovery duration (`tau_recovery_min`), joins 6-month
     Traffy flood counts, and exports `data/rain_resilience_ranking.parquet`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import extract_rain_features  # noqa: E402


# =============================================================================
# Tunable Constants
# =============================================================================
SPATIAL_NEIGHBOR_RADIUS_KM: float = 2.0
SPATIAL_SELF_WEIGHT: float = 0.75
SPATIAL_NEIGHBOR_WEIGHT: float = 0.25

# Gap-safe wet-road persistence decay after active rain (same cam_id & date)
WET_PERSIST_10M_DECAY: float = 0.75
WET_PERSIST_20M_DECAY: float = 0.50

# Recovery threshold: return within +10% of same-hour dry baseline
RECOVERY_TOLERANCE_MULT: float = 1.10
MAX_STEP_GAP_MIN: float = 25.0

PROJECT_ROOT = SCRIPT_DIR.parents[1]
META_PATH = PROJECT_ROOT / "Dataset_Clean_V1" / "cctv_info_cleaned.parquet"
MANIFEST_PATH = PROJECT_ROOT / "Dataset_Clean_V1" / "image_quality_manifest.parquet"
TRAFFY_COUNTS_PATH = PROJECT_ROOT / "data" / "traffy_camera_counts.parquet"
FULL_METRICS_PATH = PROJECT_ROOT / "data" / "analytics_traffic_metrics.parquet"
SAMPLE_METRICS_PATH = PROJECT_ROOT / "data" / "analytics_traffic_metrics_sample.parquet"
FULL_RANKING_OUT_PATH = PROJECT_ROOT / "data" / "rain_resilience_ranking.parquet"
SAMPLE_RANKING_OUT_PATH = PROJECT_ROOT / "data" / "rain_resilience_ranking_sample.parquet"

RAIN_WORKSPACE_DIR = PROJECT_ROOT / "04_ds_traffic_analytics" / "workspace" / "rain"
OPTICAL_CACHE_PATH = RAIN_WORKSPACE_DIR / "road_optical_features.parquet"
SAMPLE_OPTICAL_CACHE_PATH = RAIN_WORKSPACE_DIR / "road_optical_features_sample.parquet"

# Searches workspace/rain/ first, then data/ if user commits golden labels
GOLDEN_LABEL_CANDIDATES: tuple[Path, ...] = (
    RAIN_WORKSPACE_DIR / "golden_labels.json",
    PROJECT_ROOT / "data" / "rain_golden_labels.json",
)
CNN_PROBS_CANDIDATES: tuple[Path, ...] = (
    RAIN_WORKSPACE_DIR / "cnn_rain_probs.parquet",
    PROJECT_ROOT / "data" / "cnn_rain_probs.parquet",
)
BENCHMARK_OUT_PATH = RAIN_WORKSPACE_DIR / "model_benchmark.json"

# Strictly pure-pixel + causal same-day trailing optical features
# (NO hour, NO is_night, NO coarse Open-Meteo rain_mm/humidity -> zero time-of-day shortcutting!)
TEMPORAL_SOURCE_COLS: tuple[str, ...] = (
    "road_brightness_mean_z",
    "road_contrast_std_z",
    "road_laplacian_var_z",
    "road_hsv_sat_mean_z",
    "road_glare_ratio_z",
    "road_dark_ratio_z",
    "road_bg_abs_diff_z",
    "upper_brightness_mean_z",
    "upper_hsv_sat_mean_z",
)

MODEL_FEATURE_COLS: tuple[str, ...] = (
    "road_brightness_mean_z",
    "road_contrast_std_z",
    "road_laplacian_var_z",
    "road_hsv_sat_mean_z",
    "road_glare_ratio_z",
    "road_dark_ratio_z",
    "road_vert_grad_ratio_z",
    "road_bg_brightness_delta",
    "road_bg_abs_diff_z",
    "road_bg_highpass_diff_z",
    "upper_brightness_mean_z",
    "upper_hsv_sat_mean_z",
    "delta_brightness_10m",
    "delta_contrast_10m",
    "delta_glare_10m",
    *(f"{c}_roll30_mean" for c in TEMPORAL_SOURCE_COLS),
    *(f"{c}_delta30" for c in TEMPORAL_SOURCE_COLS),
    *(f"{c}_vs_earlier_today" for c in TEMPORAL_SOURCE_COLS),
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _build_neighbor_map(meta_df: pd.DataFrame, radius_km: float = SPATIAL_NEIGHBOR_RADIUS_KM) -> dict[int, list[int]]:
    """Map each cam_id to list of other cam_ids within radius_km (Haversine)."""
    cids = meta_df["cam_id"].astype(int).to_numpy()
    lats = np.deg2rad(meta_df["lat"].to_numpy(dtype=float))
    lons = np.deg2rad(meta_df["lon"].to_numpy(dtype=float))

    dlat = lats[:, None] - lats[None, :]
    dlon = lons[:, None] - lons[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lats[:, None]) * np.cos(lats[None, :]) * np.sin(dlon / 2.0) ** 2
    dist_km = 2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

    neighbors: dict[int, list[int]] = {}
    for i, cid in enumerate(cids):
        nbrs = [int(cids[j]) for j in range(len(cids)) if i != j and dist_km[i, j] <= radius_km]
        neighbors[int(cid)] = nbrs
    return neighbors


def enrich_temporal_context(feat_df: pd.DataFrame, manifest_df: pd.DataFrame) -> pd.DataFrame:
    """Add gap-safe within-day temporal context features (trailing rain & 10-min optical deltas)."""
    df = feat_df.merge(
        manifest_df[["cam_id", "timestamp", "date"]],
        on=["cam_id", "timestamp"],
        how="left",
    )
    df = df.sort_values(["cam_id", "timestamp"]).reset_index(drop=True)
    df["rain_mm"] = df["rain_mm"].fillna(0.0).astype(float)
    df["humidity_pct"] = df["humidity_pct"].fillna(df["humidity_pct"].median()).astype(float)

    grp = df.groupby(["cam_id", "date"], sort=False)
    dt_prev = grp["timestamp"].diff().dt.total_seconds() / 60.0
    valid_step = (dt_prev >= 5.0) & (dt_prev <= MAX_STEP_GAP_MIN)

    df["prev_1h_max_rain"] = grp["rain_mm"].transform(lambda s: s.shift(1).rolling(6, min_periods=1).max()).fillna(0.0)
    df["prev_1h_mean_rain"] = grp["rain_mm"].transform(lambda s: s.shift(1).rolling(6, min_periods=1).mean()).fillna(0.0)

    df["delta_brightness_10m"] = np.where(valid_step, grp["road_brightness_mean_z"].diff(), 0.0)
    df["delta_contrast_10m"] = np.where(valid_step, grp["road_contrast_std_z"].diff(), 0.0)
    df["delta_glare_10m"] = np.where(valid_step, grp["road_glare_ratio_z"].diff(), 0.0)

    # Strictly causal same-day trailing optical context (mimics comparing current frame vs earlier today)
    for col in TEMPORAL_SOURCE_COLS:
        df[f"{col}_roll30_mean"] = grp[col].transform(lambda s: s.rolling(3, min_periods=1).mean())
        df[f"{col}_delta30"] = df[col] - grp[col].shift(3).fillna(df[col])
        df[f"{col}_vs_earlier_today"] = df[col] - grp[col].transform(
            lambda s: s.shift(2).expanding(min_periods=1).median()
        ).fillna(0.0)
    return df


def compute_unsupervised_probs(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Calibrated rule-based optical + weather prior baseline (used as fallback & benchmark)."""
    is_night = df["is_night"].to_numpy(dtype=bool)
    rain_mm = df["rain_mm"].to_numpy(dtype=float)
    prev_rain = df["prev_1h_max_rain"].to_numpy(dtype=float)
    hum = df["humidity_pct"].to_numpy(dtype=float)

    contrast_z = df["road_contrast_std_z"].to_numpy(dtype=float)
    lap_z = df["road_laplacian_var_z"].to_numpy(dtype=float)
    sat_z = df["road_hsv_sat_mean_z"].to_numpy(dtype=float)
    bright_z = df["road_brightness_mean_z"].to_numpy(dtype=float)
    glare_z = df["road_glare_ratio_z"].to_numpy(dtype=float)
    dark_z = df["road_dark_ratio_z"].to_numpy(dtype=float)
    upper_sat_z = df["upper_hsv_sat_mean_z"].to_numpy(dtype=float)

    # Active rain logit: drops in contrast/sharpness/saturation + overcast sky + weather prior
    day_rain_opt = -0.55 * contrast_z - 0.50 * lap_z - 0.45 * sat_z - 0.30 * upper_sat_z - 0.25 * bright_z
    night_rain_opt = -0.55 * contrast_z - 0.45 * lap_z + 0.45 * glare_z
    rain_opt = np.where(is_night, night_rain_opt, day_rain_opt)

    rain_weather = 0.85 * np.log1p(rain_mm * 2.0) + 0.03 * (hum - 75.0)
    p_rain = _sigmoid(rain_opt + rain_weather - 2.35)

    # Wet road logit: daytime darkening + road specular glare + recent/active rain
    day_wet_opt = -0.55 * bright_z + 0.45 * dark_z + 0.40 * glare_z - 0.35 * sat_z
    night_wet_opt = 0.70 * glare_z - 0.30 * lap_z + 0.25 * df["road_vert_grad_ratio_z"].to_numpy(dtype=float)
    wet_opt = np.where(is_night, night_wet_opt, day_wet_opt)

    wet_weather = 0.75 * np.log1p(np.maximum(rain_mm, prev_rain) * 2.0) + 0.025 * (hum - 75.0)
    p_wet = _sigmoid(wet_opt + wet_weather - 1.95)
    p_wet = np.maximum(p_wet, 0.85 * p_rain)
    return p_rain.astype(float), p_wet.astype(float)


def _find_best_threshold(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    """Grid-search probability threshold maximizing F1 on out-of-fold predictions."""
    best_thr, best_f1 = 0.50, -1.0
    for thr in np.linspace(0.20, 0.80, 61):
        preds = (probs >= thr).astype(int)
        f1 = float(f1_score(y_true, preds, zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr, best_f1


def _make_candidate_models() -> dict[str, object]:
    return {
        "LogisticRegression": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42),
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=5,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=11,
            min_child_samples=12,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
        ),
    }


def _train_and_select_target(
    train_df: pd.DataFrame,
    full_X: np.ndarray,
    target_col: str,
    rule_probs_train: np.ndarray,
) -> tuple[np.ndarray, float, dict[str, object]]:
    """GroupKFold by DATE (unseen days!) to prevent time/weather leakage, refit best on full golden set."""
    X_tr = train_df[list(MODEL_FEATURE_COLS)].fillna(0.0).to_numpy(dtype=float)
    y_tr = train_df[target_col].astype(int).to_numpy()
    groups = train_df["date"].astype(str).to_numpy()

    n_pos = int(y_tr.sum())
    n_neg = int(len(y_tr) - n_pos)
    if n_pos < 5 or n_neg < 5:
        raise ValueError(f"Insufficient class balance for {target_col}: pos={n_pos}, neg={n_neg}")

    n_splits = min(5, len(np.unique(groups)))
    gkf = GroupKFold(n_splits=n_splits)

    # Evaluate unsupervised rule baseline on the same golden labels
    rule_thr, rule_f1 = _find_best_threshold(y_tr, rule_probs_train)
    rule_pred = (rule_probs_train >= rule_thr).astype(int)
    report: dict[str, object] = {
        "n_samples": int(len(y_tr)),
        "n_positive": n_pos,
        "positive_rate": round(n_pos / len(y_tr), 4),
        "models": {
            "RuleBaseline": {
                "oof_roc_auc": round(float(roc_auc_score(y_tr, rule_probs_train)), 4),
                "oof_f1": round(rule_f1, 4),
                "oof_precision": round(float(precision_score(y_tr, rule_pred, zero_division=0)), 4),
                "oof_recall": round(float(recall_score(y_tr, rule_pred, zero_division=0)), 4),
                "best_threshold": round(rule_thr, 3),
            }
        },
    }

    best_name = ""
    best_score = -1.0
    best_thr = 0.50

    for name, _ in _make_candidate_models().items():
        oof_probs = np.zeros(len(y_tr), dtype=float)
        for tr_idx, va_idx in gkf.split(X_tr, y_tr, groups):
            if len(np.unique(y_tr[tr_idx])) < 2:
                oof_probs[va_idx] = y_tr[tr_idx].mean()
                continue
            model = _make_candidate_models()[name]
            model.fit(X_tr[tr_idx], y_tr[tr_idx])
            oof_probs[va_idx] = model.predict_proba(X_tr[va_idx])[:, 1]

        auc = float(roc_auc_score(y_tr, oof_probs))
        thr, f1 = _find_best_threshold(y_tr, oof_probs)
        preds = (oof_probs >= thr).astype(int)
        prec = float(precision_score(y_tr, preds, zero_division=0))
        rec = float(recall_score(y_tr, preds, zero_division=0))

        report["models"][name] = {
            "oof_roc_auc": round(auc, 4),
            "oof_f1": round(f1, 4),
            "oof_precision": round(prec, 4),
            "oof_recall": round(rec, 4),
            "best_threshold": round(thr, 3),
        }

        # Rank by combined F1 + ROC-AUC so we get both strong calibration & thresholding
        combo = 0.6 * f1 + 0.4 * auc
        if combo > best_score:
            best_score = combo
            best_name = name
            best_thr = thr

    # Refit winning model on all labeled frames
    winner = _make_candidate_models()[best_name]
    winner.fit(X_tr, y_tr)
    full_probs = winner.predict_proba(full_X)[:, 1].astype(float)
    report["selected_model"] = best_name
    report["selected_threshold"] = round(best_thr, 3)
    return full_probs, best_thr, report


def apply_spatiotemporal_smoothing(
    df: pd.DataFrame,
    p_rain_raw: np.ndarray,
    p_wet_raw: np.ndarray,
    meta_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply <=2km spatial neighbor consensus for rain + gap-safe wet-road persistence."""
    work = df[["cam_id", "date", "timestamp"]].copy()
    work["timestamp_10m"] = work["timestamp"].dt.floor("10min")
    work["p_rain_raw"] = p_rain_raw
    work["p_wet_raw"] = p_wet_raw

    # 1. Spatial consensus (median of neighbors within SPATIAL_NEIGHBOR_RADIUS_KM at same 10-min slot)
    neighbor_map = _build_neighbor_map(meta_df, radius_km=SPATIAL_NEIGHBOR_RADIUS_KM)
    piv = work.pivot_table(index="timestamp_10m", columns="cam_id", values="p_rain_raw", aggfunc="mean")

    nbr_medians: dict[int, pd.Series] = {}
    for cid in piv.columns:
        nbrs = [n for n in neighbor_map.get(int(cid), []) if n in piv.columns]
        if nbrs:
            nbr_medians[int(cid)] = piv[nbrs].median(axis=1)
        else:
            nbr_medians[int(cid)] = piv[cid]
    nbr_df = pd.DataFrame(nbr_medians, index=piv.index)
    nbr_long = nbr_df.stack().rename("nbr_p_rain").reset_index()
    nbr_long.columns = ["timestamp_10m", "cam_id", "nbr_p_rain"]

    work = work.merge(nbr_long, on=["timestamp_10m", "cam_id"], how="left")
    nbr_vals = work["nbr_p_rain"].fillna(work["p_rain_raw"]).to_numpy(dtype=float)
    p_rain_smooth = SPATIAL_SELF_WEIGHT * p_rain_raw + SPATIAL_NEIGHBOR_WEIGHT * nbr_vals

    # 2. Gap-safe temporal persistence for wet pavement (same cam_id & date)
    work["p_rain_smooth"] = p_rain_smooth
    work = work.sort_values(["cam_id", "timestamp"]).reset_index(drop=True)
    grp = work.groupby(["cam_id", "date"], sort=False)

    dt1 = (work["timestamp"] - grp["timestamp"].shift(1)).dt.total_seconds() / 60.0
    dt2 = (work["timestamp"] - grp["timestamp"].shift(2)).dt.total_seconds() / 60.0
    lag1_rain = np.where((dt1 >= 5.0) & (dt1 <= 16.0), grp["p_rain_smooth"].shift(1).fillna(0.0), 0.0)
    lag2_rain = np.where((dt2 >= 15.0) & (dt2 <= 28.0), grp["p_rain_smooth"].shift(2).fillna(0.0), 0.0)

    p_wet_smooth = np.maximum.reduce(
        [
            work["p_wet_raw"].to_numpy(dtype=float),
            0.90 * work["p_rain_smooth"].to_numpy(dtype=float),
            WET_PERSIST_10M_DECAY * lag1_rain,
            WET_PERSIST_20M_DECAY * lag2_rain,
        ]
    )

    # Restore exact row alignment with df (already sorted by cam_id, timestamp)
    return np.clip(p_rain_smooth, 0.0, 1.0), np.clip(p_wet_smooth, 0.0, 1.0)


def compute_rain_resilience_ranking(
    metrics_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    traffy_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute mu_dry, delta_congestion_rain, tau_recovery_min & Top Rain-Vulnerable ranking."""
    df = metrics_df.merge(
        manifest_df[["cam_id", "timestamp", "date", "hour"]],
        on=["cam_id", "timestamp"],
        how="left",
    )
    df = df.sort_values(["cam_id", "timestamp"]).reset_index(drop=True)

    df["is_dry"] = (~df["visual_rain_flag"]) & (~df["wet_road_flag"])
    df["is_rain_or_wet"] = df["visual_rain_flag"] | df["wet_road_flag"]

    # Same-hour dry baseline per camera (fallback to camera overall dry mean, then camera overall mean)
    cam_hour_dry = df[df["is_dry"]].groupby(["cam_id", "hour"])["congestion_index"].mean()
    cam_dry_mean = df[df["is_dry"]].groupby("cam_id")["congestion_index"].mean()
    cam_all_mean = df.groupby("cam_id")["congestion_index"].mean()

    key_idx = pd.MultiIndex.from_frame(df[["cam_id", "hour"]])
    df["mu_dry_hour"] = cam_hour_dry.reindex(key_idx).to_numpy(dtype=float)
    df["mu_dry_hour"] = df["mu_dry_hour"].fillna(df["cam_id"].map(cam_dry_mean)).fillna(df["cam_id"].map(cam_all_mean))
    df["congestion_delta"] = df["congestion_index"] - df["mu_dry_hour"]

    rows: list[dict[str, object]] = []
    for cam_id, grp in df.groupby("cam_id", sort=True):
        cam_int = int(cam_id)
        dry_sub = grp[grp["is_dry"]]
        rw_sub = grp[grp["is_rain_or_wet"]]
        rain_sub = grp[grp["visual_rain_flag"]]
        wet_tail_sub = grp[(~grp["visual_rain_flag"]) & grp["wet_road_flag"]]

        mu_dry = float(dry_sub["congestion_index"].mean()) if len(dry_sub) > 0 else float(grp["congestion_index"].mean())
        delta_rw = float(rw_sub["congestion_delta"].mean()) if len(rw_sub) > 0 else 0.0
        delta_rain = float(rain_sub["congestion_delta"].mean()) if len(rain_sub) > 0 else 0.0
        delta_wet_tail = float(wet_tail_sub["congestion_delta"].mean()) if len(wet_tail_sub) > 0 else 0.0
        peak_delta = float(rw_sub["congestion_delta"].quantile(0.95)) if len(rw_sub) > 0 else 0.0

        # Recovery duration (tau_recovery_min): after each visual_rain event ends within same day
        recovery_durations: list[float] = []
        event_count = 0
        for _, day_grp in grp.groupby("date", sort=False):
            d = day_grp.sort_values("timestamp").reset_index(drop=True)
            rain_arr = d["visual_rain_flag"].to_numpy(dtype=bool)
            cong_arr = d["congestion_index"].to_numpy(dtype=float)
            dry_arr = d["mu_dry_hour"].to_numpy(dtype=float)
            ts_arr = d["timestamp"].to_numpy()

            n = len(d)
            i = 0
            while i < n:
                if not rain_arr[i]:
                    i += 1
                    continue
                # Found rain spell [start .. end]
                start = i
                while i + 1 < n and rain_arr[i + 1]:
                    gap_m = float((ts_arr[i + 1] - ts_arr[i]) / np.timedelta64(1, "m"))
                    if gap_m > MAX_STEP_GAP_MIN:
                        break
                    i += 1
                end = i
                event_count += 1

                # Check if congestion was elevated above dry baseline (+10%) during/at end of storm
                spell_peak_ratio = float(np.max(cong_arr[start : end + 1] / np.maximum(dry_arr[start : end + 1], 1.0)))
                if spell_peak_ratio > RECOVERY_TOLERANCE_MULT and end + 1 < n:
                    # Walk forward within same day until congestion <= 1.10 * mu_dry_hour
                    recovered_min: float | None = None
                    j = end + 1
                    while j < n:
                        step_gap = float((ts_arr[j] - ts_arr[j - 1]) / np.timedelta64(1, "m"))
                        if step_gap > MAX_STEP_GAP_MIN or rain_arr[j]:
                            break
                        elapsed = float((ts_arr[j] - ts_arr[end]) / np.timedelta64(1, "m"))
                        if cong_arr[j] <= dry_arr[j] * RECOVERY_TOLERANCE_MULT:
                            recovered_min = elapsed
                            break
                        j += 1
                    if recovered_min is not None:
                        recovery_durations.append(recovered_min)
                    elif j > end + 1:
                        # Still congested when day/window ended -> record observed elevated tail
                        tail_elapsed = float((ts_arr[j - 1] - ts_arr[end]) / np.timedelta64(1, "m"))
                        if tail_elapsed > 0:
                            recovery_durations.append(tail_elapsed)
                i = end + 1

        tau_recovery_min = float(np.median(recovery_durations)) if recovery_durations else 0.0

        rows.append(
            {
                "cam_id": cam_int,
                "mu_dry": round(mu_dry, 2),
                "delta_congestion_rain": round(delta_rw, 2),
                "delta_congestion_active_rain": round(delta_rain, 2),
                "delta_congestion_wet_tail": round(delta_wet_tail, 2),
                "peak_delta_congestion_rain": round(peak_delta, 2),
                "tau_recovery_min": round(tau_recovery_min, 1),
                "rain_frame_count": int(len(rain_sub)),
                "wet_only_frame_count": int(len(wet_tail_sub)),
                "dry_frame_count": int(len(dry_sub)),
                "rain_event_count": int(event_count),
                "recovered_event_count": int(len(recovery_durations)),
            }
        )

    rank_df = pd.DataFrame(rows)
    rank_df = rank_df.merge(
        traffy_df[["cam_id", "traffy_flood_count"]], on="cam_id", how="left"
    ).merge(
        meta_df[["cam_id", "location_en", "district", "corridor", "lat", "lon"]],
        on="cam_id",
        how="left",
    )
    rank_df["traffy_flood_count"] = rank_df["traffy_flood_count"].fillna(0).astype("int64")

    # Composite vulnerability score (0-100): 45% surge + 35% recovery duration + 20% 6-mo flood history
    def _minmax(s: pd.Series) -> pd.Series:
        lo, hi = float(s.min()), float(s.max())
        return (s - lo) / (hi - lo) if hi > lo else pd.Series(0.0, index=s.index)

    vuln = (
        0.45 * _minmax(rank_df["delta_congestion_rain"].clip(lower=0.0))
        + 0.35 * _minmax(rank_df["tau_recovery_min"])
        + 0.20 * _minmax(np.log1p(rank_df["traffy_flood_count"].astype(float)))
    ) * 100.0
    rank_df["vulnerability_score"] = vuln.round(2)

    rank_df = rank_df.sort_values(
        ["vulnerability_score", "delta_congestion_rain", "tau_recovery_min"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    rank_df["resilience_rank"] = np.arange(1, len(rank_df) + 1, dtype=np.int64)

    ordered_cols = [
        "cam_id",
        "resilience_rank",
        "vulnerability_score",
        "mu_dry",
        "delta_congestion_rain",
        "delta_congestion_active_rain",
        "delta_congestion_wet_tail",
        "peak_delta_congestion_rain",
        "tau_recovery_min",
        "traffy_flood_count",
        "rain_frame_count",
        "wet_only_frame_count",
        "dry_frame_count",
        "rain_event_count",
        "recovered_event_count",
        "location_en",
        "district",
        "corridor",
        "lat",
        "lon",
    ]
    rank_df = rank_df[ordered_cols]
    rank_df["cam_id"] = rank_df["cam_id"].astype("int64")
    rank_df["resilience_rank"] = rank_df["resilience_rank"].astype("int64")
    for col in ("location_en", "district", "corridor"):
        rank_df[col] = rank_df[col].astype("string")
    return rank_df


def _load_golden_labels() -> tuple[pd.DataFrame | None, Path | None]:
    for cand in GOLDEN_LABEL_CANDIDATES:
        if cand.exists():
            raw = json.loads(cand.read_text(encoding="utf-8"))
            if not raw:
                continue
            gdf = pd.DataFrame(raw)
            gdf = gdf[gdf["label"] != "skip"].copy()
            if len(gdf) == 0:
                continue
            gdf["cam_id"] = gdf["cam_id"].astype("int64")
            gdf["timestamp"] = pd.to_datetime(gdf["timestamp"]).astype("datetime64[us]")
            gdf["visual_rain"] = gdf["visual_rain"].astype(bool)
            gdf["wet_road"] = gdf["wet_road"].astype(bool)
            return gdf, cand
    return None, None


def _load_cnn_probs() -> tuple[pd.DataFrame | None, Path | None]:
    for cand in CNN_PROBS_CANDIDATES:
        if cand.exists():
            cdf = pd.read_parquet(cand)
            cdf["cam_id"] = cdf["cam_id"].astype("int64")
            cdf["timestamp"] = pd.to_datetime(cdf["timestamp"]).astype("datetime64[us]")
            return cdf, cand
    return None, None


def run(sample: bool = False) -> Path:
    """Run Module 2.3 rain/wet-road detection, update traffic metrics, and export resilience ranking."""
    meta_df = pd.read_parquet(META_PATH)
    manifest_df = pd.read_parquet(MANIFEST_PATH)
    traffy_df = pd.read_parquet(TRAFFY_COUNTS_PATH)

    metrics_path = SAMPLE_METRICS_PATH if sample else FULL_METRICS_PATH
    ranking_out_path = SAMPLE_RANKING_OUT_PATH if sample else FULL_RANKING_OUT_PATH
    opt_cache = SAMPLE_OPTICAL_CACHE_PATH if sample else OPTICAL_CACHE_PATH

    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Missing {metrics_path}. Run Module 2.1 (compute_congestion_index.py) first."
        )

    # 1. Load or extract Road-ROI optical features
    if not opt_cache.exists():
        extract_rain_features.run(sample=sample, output_path=opt_cache)
    feat_df = pd.read_parquet(opt_cache)
    feat_df = enrich_temporal_context(feat_df, manifest_df)

    # 2. Compute unsupervised baseline probabilities (always available as benchmark/fallback)
    p_rain_rule, p_wet_rule = compute_unsupervised_probs(feat_df)

    # 3. Prefer cached Deep Learning CNN probabilities if present, else train pure-pixel tabular probe
    cnn_df, cnn_path = _load_cnn_probs()
    golden_df, golden_path = _load_golden_labels()
    mode_used = "unsupervised_baseline"
    thr_rain, thr_wet = 0.50, 0.50
    benchmark_summary: dict[str, object] = {}

    if cnn_df is not None and not sample:
        joined = feat_df[["cam_id", "timestamp"]].merge(cnn_df, on=["cam_id", "timestamp"], how="left")
        p_rain_raw = joined["cnn_p_rain"].fillna(0.0).to_numpy(dtype=float)
        p_wet_raw = joined["cnn_p_wet"].fillna(0.0).to_numpy(dtype=float)
        # Load calibrated unseen-day thresholds from cnn_benchmark.json if present
        cnn_bench_path = RAIN_WORKSPACE_DIR / "cnn_benchmark.json"
        if cnn_bench_path.exists():
            cb = json.loads(cnn_bench_path.read_text(encoding="utf-8"))
            arch = cb.get("arch", "cnn")
            fused_key = f"{arch}_Fused_with_OpenCV"
            thr_wet = float(cb["targets"]["wet_road"].get(fused_key, {}).get("unseen_days", {}).get("best_threshold", 0.50))
            thr_rain = float(cb["targets"]["visual_rain"].get(fused_key, {}).get("unseen_days", {}).get("best_threshold", 0.55))
        mode_used = f"deep_learning_cnn ({cnn_path.name})"
    elif golden_df is not None and not sample:
        merged_gold = golden_df.merge(
            feat_df.assign(_rule_rain=p_rain_rule, _rule_wet=p_wet_rule),
            on=["cam_id", "timestamp"],
            how="inner",
        )
        if len(merged_gold) >= 30:
            full_X = feat_df[list(MODEL_FEATURE_COLS)].fillna(0.0).to_numpy(dtype=float)
            p_rain_raw, thr_rain, rep_rain = _train_and_select_target(
                merged_gold, full_X, "visual_rain", merged_gold["_rule_rain"].to_numpy(dtype=float)
            )
            p_wet_raw, thr_wet, rep_wet = _train_and_select_target(
                merged_gold, full_X, "wet_road", merged_gold["_rule_wet"].to_numpy(dtype=float)
            )
            mode_used = f"pure_pixel_supervised ({rep_rain['selected_model']} / {rep_wet['selected_model']})"
            benchmark_summary = {
                "labels_path": str(golden_path.relative_to(PROJECT_ROOT)),
                "cv_strategy": "GroupKFold(date) — unseen days, zero hour/Open-Meteo leakage",
                "usable_labels": int(len(merged_gold)),
                "visual_rain": rep_rain,
                "wet_road": rep_wet,
            }
            RAIN_WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
            BENCHMARK_OUT_PATH.write_text(json.dumps(benchmark_summary, indent=2), encoding="utf-8")
        else:
            p_rain_raw, p_wet_raw = p_rain_rule, p_wet_rule
    else:
        p_rain_raw, p_wet_raw = p_rain_rule, p_wet_rule

    # 4. Spatio-temporal smoothing (<=2km neighbor consensus + wet-road decay)
    p_rain_smooth, p_wet_smooth = apply_spatiotemporal_smoothing(feat_df, p_rain_raw, p_wet_raw, meta_df)

    visual_rain_flag = (p_rain_smooth >= thr_rain).astype(bool)
    wet_road_flag = ((p_wet_smooth >= thr_wet) | visual_rain_flag).astype(bool)
    rain_severity_score = np.clip(100.0 * (0.65 * p_rain_smooth + 0.35 * p_wet_smooth), 0.0, 100.0)

    weather_out = pd.DataFrame(
        {
            "cam_id": feat_df["cam_id"].astype("int64"),
            "timestamp": pd.to_datetime(feat_df["timestamp"]).astype("datetime64[us]"),
            "visual_rain_flag": visual_rain_flag,
            "wet_road_flag": wet_road_flag,
            "rain_severity_score": np.round(rain_severity_score, 2).astype("float64"),
        }
    )

    # 5. Merge into data/analytics_traffic_metrics.parquet (idempotent overwrite of weather cols)
    metrics_df = pd.read_parquet(metrics_path)
    drop_existing = [c for c in ("visual_rain_flag", "wet_road_flag", "rain_severity_score") if c in metrics_df.columns]
    if drop_existing:
        metrics_df = metrics_df.drop(columns=drop_existing)

    updated_metrics = metrics_df.merge(weather_out, on=["cam_id", "timestamp"], how="left")
    updated_metrics["visual_rain_flag"] = updated_metrics["visual_rain_flag"].fillna(False).astype(bool)
    updated_metrics["wet_road_flag"] = updated_metrics["wet_road_flag"].fillna(False).astype(bool)
    updated_metrics["rain_severity_score"] = updated_metrics["rain_severity_score"].fillna(0.0).astype("float64")
    updated_metrics.to_parquet(metrics_path, index=False)

    # 6. Compute rain resilience ranking -> data/rain_resilience_ranking.parquet
    ranking_df = compute_rain_resilience_ranking(updated_metrics, manifest_df, meta_df, traffy_df)
    ranking_out_path.parent.mkdir(parents=True, exist_ok=True)
    ranking_df.to_parquet(ranking_out_path, index=False)

    print(f"[Module 2.3] Mode: {mode_used}")
    if benchmark_summary:
        vr = benchmark_summary["visual_rain"]
        wr = benchmark_summary["wet_road"]
        vr_m = vr["models"][vr["selected_model"]]
        wr_m = wr["models"][wr["selected_model"]]
        print(
            f"             CV visual_rain ({vr['selected_model']}): F1={vr_m['oof_f1']:.3f}, "
            f"AUC={vr_m['oof_roc_auc']:.3f}, P={vr_m['oof_precision']:.3f}, R={vr_m['oof_recall']:.3f} (thr={vr['selected_threshold']})"
        )
        print(
            f"             CV wet_road    ({wr['selected_model']}): F1={wr_m['oof_f1']:.3f}, "
            f"AUC={wr_m['oof_roc_auc']:.3f}, P={wr_m['oof_precision']:.3f}, R={wr_m['oof_recall']:.3f} (thr={wr['selected_threshold']})"
        )
    print(
        f"[Module 2.3] Updated {metrics_path.relative_to(PROJECT_ROOT)} ({len(updated_metrics):,} rows): "
        f"visual_rain={updated_metrics['visual_rain_flag'].mean()*100:.1f}%, "
        f"wet_road={updated_metrics['wet_road_flag'].mean()*100:.1f}%, "
        f"mean_severity={updated_metrics['rain_severity_score'].mean():.1f}"
    )
    print(
        f"[Module 2.3] Saved {len(ranking_df)} cameras -> {ranking_out_path.relative_to(PROJECT_ROOT)}"
    )
    print("             Top 5 Rain-Vulnerable Intersections:")
    for r in ranking_df.head(5).itertuples():
        print(
            f"               #{int(r.resilience_rank):2d} [cam {int(r.cam_id):4d}] "
            f"delta={r.delta_congestion_rain:+5.1f}, tau={r.tau_recovery_min:4.0f}m, "
            f"traffy_flood={int(r.traffy_flood_count):3d} | {str(r.location_en)[:40]}"
        )
    return ranking_out_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Module 2.3: Rain Detection & Recovery Analysis.")
    parser.add_argument("--sample", action="store_true", help="Run on 5-camera pilot dataset.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run(sample=args.sample)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
