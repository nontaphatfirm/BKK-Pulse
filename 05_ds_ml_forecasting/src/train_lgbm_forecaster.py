"""Task 05 Step 2: Temporal CV, Ablations, Optuna HPO & Multi-Model Evaluation.

Trains, tunes, and evaluates 30-minute ahead traffic congestion forecasters under
strict chronological partitioning:
- Train / CV Days (Days 1-5): 2026-08-25 .. 2026-08-29
- Held-Out Test Set (Days 6-7): 2026-08-30 (Sunday) & 2026-08-31 (Monday)

Exports canonical downstream deliverables:
- models/lgbm_congestion_forecaster.txt (for Task 06 Tab 3 What-If Simulator)
- models/lgbm_feature_schema.json
- data/ml_forecast_predictions.parquet
- data/ml_model_metrics.json
- 05_ds_ml_forecasting/workspace/ml_test_features.parquet (for SHAP script)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

from catboost import CatBoostRegressor
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import xgboost as xgb

from feature_utils import (
    AR_KINEMATICS_FEATURES,
    CATEGORICAL_FEATURES,
    FULL_FEATURES,
    HISTORICAL_ANOMALY_FEATURES,
    HUMAN_LABELED_WEATHER_FEATURES,
    MONOTONE_POSITIVE_RAIN_FEATURES,
    PROJECT_ROOT,
    SAMPLE_WORKSPACE_DIR,
    SPATIAL_GRAPH_FEATURES,
    SPEC_BASELINE_FEATURES,
    SPURIOUS_REGIONAL_FEATURES,
    TEST_START_DATE,
    TRAIN_END_DATE,
    WHAT_IF_REQUIRED_FEATURES,
    WORKSPACE_DIR,
    add_leakfree_historical_profiles,
    align_categoricals,
    classify_traffic_alert,
    compute_alert_metrics,
    compute_regression_metrics,
)

LAG_24H_COLS: tuple[str, ...] = (
    "congestion_lag_24h",
    "congestion_lag_23h30m",
    "congestion_delta_24h_next30m",
    "congestion_vs_yesterday_t0",
    "congestion_state_lag_24h",
    "congestion_window_lag_24h",
    "congestion_window_delta_24h",
)


def _monotone_constraints_for(feature_cols: Sequence[str]) -> list[int]:
    return [1 if c in MONOTONE_POSITIVE_RAIN_FEATURES else 0 for c in feature_cols]


def _calibrate_gridlock_threshold(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Find OOF threshold maximizing Gridlock (>=75) F_1.5 early-warning score subject to prec >= 0.30."""
    yt_bin = (np.asarray(y_true, dtype=float) >= 75.0).astype(int)
    yp = np.asarray(y_pred, dtype=float)
    beta2 = 1.5 ** 2
    best = {"threshold": 75.0, "f1": 0.0, "f1_5": 0.0, "precision": 0.0, "recall": 0.0}
    for min_prec in (0.30, 0.0):
        for thr in np.arange(52.0, 75.5, 0.5):
            pb = (yp >= thr).astype(int)
            tp = int(((pb == 1) & (yt_bin == 1)).sum())
            fp = int(((pb == 1) & (yt_bin == 0)).sum())
            fn = int(((pb == 0) & (yt_bin == 1)).sum())
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            f_beta = ((1.0 + beta2) * prec * rec / (beta2 * prec + rec)) if (prec + rec) > 0 else 0.0
            if prec >= min_prec and f_beta > best["f1_5"]:
                best = {
                    "threshold": round(float(thr), 1),
                    "f1": round(f1, 4),
                    "f1_5": round(f_beta, 4),
                    "precision": round(prec, 4),
                    "recall": round(rec, 4),
                }
        if best["f1_5"] > 0.0:
            break
    return best

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _prepare_X(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    categories_map: dict[str, list[str]],
) -> pd.DataFrame:
    """Select features and align categorical levels deterministically."""
    X = df[list(feature_cols)].copy()
    present_cats = [c for c in CATEGORICAL_FEATURES if c in X.columns]
    X = align_categoricals(X, categories_map, present_cats)
    for c in X.columns:
        if c not in present_cats:
            X[c] = X[c].astype("float32")
    return X


def _build_lodo_folds(
    train_raw: pd.DataFrame,
) -> list[tuple[str, pd.DataFrame, pd.DataFrame]]:
    """Build 5 Leave-One-Day-Out CV folds with strictly out-of-day profiles & masked d+1 24h lags."""
    days = sorted(train_raw["date_str"].unique())
    folds: list[tuple[str, pd.DataFrame, pd.DataFrame]] = []
    for val_day in days:
        tr_sub = train_raw[train_raw["date_str"] != val_day].copy()
        next_day = (pd.Timestamp(val_day) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        mask_next = tr_sub["date_str"] == next_day
        if bool(mask_next.any()):
            for lag_c in LAG_24H_COLS:
                if lag_c in tr_sub.columns:
                    tr_sub.loc[mask_next, lag_c] = np.nan
        va_sub = train_raw[train_raw["date_str"] == val_day].copy()
        tr_prof, va_prof = add_leakfree_historical_profiles(tr_sub, va_sub, lodo_for_train=True)
        folds.append((val_day, tr_prof, va_prof))
    return folds


def _build_expanding_folds(
    train_raw: pd.DataFrame,
) -> list[tuple[str, pd.DataFrame, pd.DataFrame]]:
    """Build causal expanding-origin temporal folds inside Days 1-5."""
    days = sorted(train_raw["date_str"].unique())
    folds: list[tuple[str, pd.DataFrame, pd.DataFrame]] = []
    if len(days) < 3:
        return folds
    for k in range(2, len(days)):
        val_day = days[k]
        tr_days = set(days[:k])
        tr_sub = train_raw[train_raw["date_str"].isin(tr_days)].copy()
        va_sub = train_raw[train_raw["date_str"] == val_day].copy()
        tr_prof, va_prof = add_leakfree_historical_profiles(tr_sub, va_sub, lodo_for_train=True)
        folds.append((val_day, tr_prof, va_prof))
    return folds


def _eval_lgbm_cv(
    folds: Sequence[tuple[str, pd.DataFrame, pd.DataFrame]],
    feature_cols: Sequence[str],
    categories_map: dict[str, list[str]],
    params: dict[str, Any],
    denoise_alpha: float = 1.0,
    residual_col: str | None = None,
    max_rounds: int = 2000,
    stopping_rounds: int = 50,
) -> dict[str, Any]:
    """Evaluate LightGBM across cached CV folds against raw untouched y_target_t_plus_30m."""
    oof_preds: list[np.ndarray] = []
    oof_trues: list[np.ndarray] = []
    best_iters: list[int] = []
    fold_rmses: list[float] = []

    for _, tr_df, va_df in folds:
        X_tr = _prepare_X(tr_df, feature_cols, categories_map)
        X_va = _prepare_X(va_df, feature_cols, categories_map)

        y_tr_raw = tr_df["y_target_t_plus_30m"].values.astype(float)
        y_va_raw = va_df["y_target_t_plus_30m"].values.astype(float)

        if residual_col is not None:
            base_tr = tr_df[residual_col].fillna(0.0).values.astype(float)
            base_va = va_df[residual_col].fillna(0.0).values.astype(float)
            y_tr = y_tr_raw - base_tr
            y_va_obj = y_va_raw - base_va
        else:
            if denoise_alpha < 1.0:
                y_state = np.where(
                    tr_df["y_target_state_30m"].notna(),
                    tr_df["y_target_state_30m"].values.astype(float),
                    y_tr_raw,
                )
                y_tr = denoise_alpha * y_tr_raw + (1.0 - denoise_alpha) * y_state
            else:
                y_tr = y_tr_raw
            y_va_obj = y_va_raw

        model = lgb.LGBMRegressor(
            n_estimators=max_rounds,
            n_jobs=-1,
            random_state=42,
            verbose=-1,
            monotone_constraints=_monotone_constraints_for(feature_cols),
            monotone_constraints_method="advanced",
            **params,
        )
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va_obj)],
            eval_metric="rmse",
            callbacks=[lgb.early_stopping(stopping_rounds, verbose=False)],
        )
        raw_pred = model.predict(X_va)
        if residual_col is not None:
            raw_pred = raw_pred + base_va
        pred = np.clip(raw_pred, 0.0, 100.0)
        oof_preds.append(pred)
        oof_trues.append(y_va_raw)
        best_iters.append(int(model.best_iteration_ or max_rounds))
        fold_rmses.append(float(np.sqrt(np.mean((pred - y_va_raw) ** 2))))

    all_p = np.concatenate(oof_preds)
    all_t = np.concatenate(oof_trues)
    metrics = compute_regression_metrics(all_t, all_p)
    metrics["mean_best_iter"] = int(round(float(np.mean(best_iters))))
    metrics["fold_rmses"] = [round(x, 4) for x in fold_rmses]
    metrics["oof_preds"] = all_p
    metrics["oof_trues"] = all_t
    return metrics


def _select_cv_pruned_features(
    lodo_folds: Sequence[tuple[str, pd.DataFrame, pd.DataFrame]],
    candidate_cols: Sequence[str],
    categories_map: dict[str, list[str]],
    base_cv_params: dict[str, Any],
    sample: bool = False,
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Select Top-K CV-gain feature subset on LODO CV only (always retaining What-If inputs)."""
    gain_sum = np.zeros(len(candidate_cols), dtype=float)
    for _, tr_df, va_df in lodo_folds:
        X_tr = _prepare_X(tr_df, candidate_cols, categories_map)
        X_va = _prepare_X(va_df, candidate_cols, categories_map)
        y_tr = tr_df["y_target_t_plus_30m"].values.astype(float)
        y_va = va_df["y_target_t_plus_30m"].values.astype(float)
        m = lgb.LGBMRegressor(
            n_estimators=1500,
            n_jobs=-1,
            random_state=42,
            verbose=-1,
            monotone_constraints=_monotone_constraints_for(candidate_cols),
            monotone_constraints_method="advanced",
            **base_cv_params,
        )
        m.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            eval_metric="rmse",
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        gain_sum += m.booster_.feature_importance(importance_type="gain") / len(lodo_folds)

    ranked_cols = list(pd.Series(gain_sum, index=candidate_cols).sort_values(ascending=False).index)
    keep_whatif = [c for c in WHAT_IF_REQUIRED_FEATURES if c in candidate_cols]

    k_grid = [45, 85, len(candidate_cols)] if sample else [45, 65, 85, len(candidate_cols)]
    seen_subsets: set[tuple[str, ...]] = set()
    pruning_report: dict[str, dict[str, Any]] = {}
    best_rmse = float("inf")
    best_cols = list(candidate_cols)

    for k in k_grid:
        subset = list(dict.fromkeys(ranked_cols[:k] + keep_whatif))
        key = tuple(sorted(subset))
        if key in seen_subsets:
            continue
        seen_subsets.add(key)
        res = _eval_lgbm_cv(lodo_folds, subset, categories_map, base_cv_params)
        lbl = f"top_{k}_retained_{len(subset)}"
        pruning_report[lbl] = {kk: vv for kk, vv in res.items() if kk not in ("oof_preds", "oof_trues")}
        print(f"  [CV Prune] {lbl:26s} -> CV MAE={res['mae']:.4f}, RMSE={res['rmse']:.4f}, R2={res['r2']:+.4f}")
        if res["rmse"] < best_rmse:
            best_rmse = res["rmse"]
            best_cols = subset

    return best_cols, pruning_report


def _train_ridge_baseline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: Sequence[str],
) -> np.ndarray:
    """Fit regularized Ridge regression baseline with median imputation + one-hot categoricals."""
    num_cols = [c for c in feature_cols if c not in CATEGORICAL_FEATURES]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in feature_cols]
    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    pipe = Pipeline([("pre", pre), ("ridge", Ridge(alpha=50.0))])
    X_tr = train_df[list(feature_cols)].copy()
    X_te = test_df[list(feature_cols)].copy()
    for c in cat_cols:
        X_tr[c] = X_tr[c].astype(str)
        X_te[c] = X_te[c].astype(str)
    pipe.fit(X_tr, train_df["y_target_t_plus_30m"].values)
    return np.clip(pipe.predict(X_te), 0.0, 100.0)


def _catboost_prepare(X: pd.DataFrame, cat_cols: Sequence[str]) -> tuple[pd.DataFrame, list[int]]:
    Xc = X.copy()
    cat_idx: list[int] = []
    for i, col in enumerate(Xc.columns):
        if col in cat_cols:
            Xc[col] = Xc[col].astype(str)
            cat_idx.append(i)
    return Xc, cat_idx


def _compute_regime_slices(pred_df: pd.DataFrame, pred_col: str, naive_col: str = "y_pred_naive") -> dict[str, dict[str, Any]]:
    """Compute metrics across all required BKK-Pulse evaluation regimes."""
    slices: dict[str, pd.Series] = {
        "overall": pd.Series(True, index=pred_df.index),
        "2026-08-30_sunday": pred_df["date"] == "2026-08-30",
        "2026-08-31_monday": pred_df["date"] == "2026-08-31",
        "rush_hour_ramp_up": pred_df["is_rush_hour_ramp"].astype(bool),
        "active_rain_or_wet_road": pred_df["visual_rain_flag"].astype(bool) | pred_df["wet_road_flag"].astype(bool),
        "active_visual_rain": pred_df["visual_rain_flag"].astype(bool),
        "api_rain_gt_0": pred_df["rain_mm"].fillna(0.0) > 0.0,
        "high_congestion_actual": pred_df["y_true"] >= 60.0,
    }
    out: dict[str, dict[str, Any]] = {}
    for sname, mask in slices.items():
        sub = pred_df[mask]
        if len(sub) < 5:
            continue
        out[sname] = compute_regression_metrics(
            sub["y_true"].values,
            sub[pred_col].values,
            sub[naive_col].values,
        )
    return out


def train_and_evaluate(
    sample: bool = False,
    n_trials_lgbm: int = 20,
    n_trials_xgb: int = 10,
    n_trials_cat: int = 5,
    n_trials_res: int = 10,
    reuse_best_params: bool = False,
) -> None:
    """Execute full ML experimentation, HPO, final fit, and artifact exports."""
    t_start = time.perf_counter()
    in_path = (
        SAMPLE_WORKSPACE_DIR / "ml_lag_dataset_sample.parquet"
        if sample
        else WORKSPACE_DIR / "ml_lag_dataset.parquet"
    )
    if not in_path.exists():
        raise FileNotFoundError(f"Missing {in_path}. Run build_lag_dataset.py first.")

    full_df = pd.read_parquet(in_path)
    print(f"[Train ML] Loaded {len(full_df):,} rows from {in_path.relative_to(PROJECT_ROOT)}")

    train_raw = full_df[full_df["date_str"] <= TRAIN_END_DATE].copy().reset_index(drop=True)
    test_raw = full_df[full_df["date_str"] >= TEST_START_DATE].copy().reset_index(drop=True)
    assert len(train_raw) > 0 and len(test_raw) > 0, "Train or Test split is empty!"

    # Fixed categorical vocabularies built strictly from Train split
    categories_map: dict[str, list[str]] = {}
    for col in CATEGORICAL_FEATURES:
        cats = sorted(train_raw[col].astype("string").fillna("None").astype(str).unique().tolist())
        if "None" not in cats:
            cats.append("None")
        categories_map[col] = cats

    # Build strict CV folds and final Train/Test with leak-free out-of-day profiles
    lodo_folds = _build_lodo_folds(train_raw)
    exp_folds = _build_expanding_folds(train_raw)
    train_df, test_df = add_leakfree_historical_profiles(train_raw, test_raw, lodo_for_train=True)
    train_full_prof, _ = add_leakfree_historical_profiles(train_raw, train_raw, lodo_for_train=False)

    excluded_cols = set(SPURIOUS_REGIONAL_FEATURES) | set(HUMAN_LABELED_WEATHER_FEATURES)
    all_full_cols = [c for c in FULL_FEATURES if c in train_df.columns and c not in HUMAN_LABELED_WEATHER_FEATURES]
    candidate_cols = [c for c in FULL_FEATURES if c in train_df.columns and c not in excluded_cols]
    spec_cols = [c for c in SPEC_BASELINE_FEATURES if c in train_df.columns and c not in excluded_cols]
    stage_b_cols = [c for c in (SPEC_BASELINE_FEATURES + AR_KINEMATICS_FEATURES) if c in train_df.columns and c not in excluded_cols]
    stage_c_cols = [c for c in (SPEC_BASELINE_FEATURES + AR_KINEMATICS_FEATURES + SPATIAL_GRAPH_FEATURES) if c in train_df.columns and c not in excluded_cols]

    # ------------------------------------------------------------------
    # 1. Structured Feature Ablation, Spurious Removal & CV Pruning
    # ------------------------------------------------------------------
    base_cv_params = {
        "objective": "regression",
        "learning_rate": 0.04,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 60,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.7,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
    }

    if sample:
        n_trials_lgbm = 2
        n_trials_xgb = 2
        n_trials_cat = 2
        n_trials_res = 2

    best_alpha = 1.0
    metrics_in_path = PROJECT_ROOT / "data" / "ml_model_metrics.json"
    schema_in_path = PROJECT_ROOT / "models" / "lgbm_feature_schema.json"
    saved_metrics_payload: dict[str, Any] = {}
    saved_schema_payload: dict[str, Any] = {}
    if reuse_best_params and not sample and metrics_in_path.is_file() and schema_in_path.is_file():
        saved_metrics_payload = json.loads(metrics_in_path.read_text(encoding="utf-8"))
        saved_schema_payload = json.loads(schema_in_path.read_text(encoding="utf-8"))

    can_reuse_stage1 = (
        bool(saved_metrics_payload)
        and bool(saved_schema_payload)
        and int(saved_metrics_payload.get("dataset_summary", {}).get("total_valid_rows", -1)) == int(len(full_df))
        and all(c in candidate_cols for c in saved_schema_payload.get("feature_columns", []))
        and bool(saved_schema_payload.get("feature_columns"))
    )

    if can_reuse_stage1:
        ablation_results = dict(saved_metrics_payload.get("ablation_lodo_cv", {}))
        cv_pruning_results = dict(saved_metrics_payload.get("cv_pruning_experiments", {}))
        target_experiments = dict(saved_metrics_payload.get("target_formulation_experiments_lodo_cv", {}))
        feature_cols = list(saved_schema_payload["feature_columns"])
        hp_dir = saved_metrics_payload.get("best_hyperparameters", {}).get("lightgbm_direct", {})
        best_obj_params = {"objective": str(hp_dir.get("objective", "regression"))}
        if "alpha" in hp_dir and best_obj_params["objective"] == "huber":
            best_obj_params["alpha"] = float(hp_dir["alpha"])
        print(
            f"[Train ML] Reused CV-selected {len(feature_cols)} features and objective={best_obj_params} (--reuse-best-params)."
        )
    else:
        ablation_results = {}
        for label, cols in [
            ("ablation_a_spec_baseline", spec_cols),
            ("ablation_b_ar_kinematics", stage_b_cols),
            ("ablation_c_spatial_graph", stage_c_cols),
            ("ablation_d_full_with_regional", all_full_cols),
            ("ablation_e_no_spurious_regime", candidate_cols),
        ]:
            m = _eval_lgbm_cv(lodo_folds, cols, categories_map, base_cv_params)
            ablation_results[label] = {k: v for k, v in m.items() if k not in ("oof_preds", "oof_trues")}
            print(f"  [Ablation] {label:30s} -> CV MAE={m['mae']:.4f}, RMSE={m['rmse']:.4f}, R2={m['r2']:.4f}")

        # Strictly out-of-test CV gain feature selection (keeps What-If sliders active)
        feature_cols, cv_pruning_results = _select_cv_pruned_features(
            lodo_folds, candidate_cols, categories_map, base_cv_params, sample=sample
        )
        print(f"[Train ML] CV-selected {len(feature_cols)} high-SNR features from {len(candidate_cols)} candidates.")

        # Test target formulations on CV-selected Feature Set
        target_experiments = {}
        m_l2 = _eval_lgbm_cv(lodo_folds, feature_cols, categories_map, base_cv_params, denoise_alpha=1.0)
        target_experiments["direct_l2"] = {k: v for k, v in m_l2.items() if k not in ("oof_preds", "oof_trues")}
        print(f"  [Target]   {'direct_l2':30s} -> CV MAE={m_l2['mae']:.4f}, RMSE={m_l2['rmse']:.4f}, R2={m_l2['r2']:.4f}")

        best_obj_params = {"objective": "regression"}
        best_direct_rmse = m_l2["rmse"]

        if not sample:
            huber_params = {**base_cv_params, "objective": "huber", "alpha": 10.0}
            m_hub = _eval_lgbm_cv(lodo_folds, feature_cols, categories_map, huber_params, denoise_alpha=1.0)
            target_experiments["direct_huber_10"] = {k: v for k, v in m_hub.items() if k not in ("oof_preds", "oof_trues")}
            print(f"  [Target]   {'direct_huber_10':30s} -> CV MAE={m_hub['mae']:.4f}, RMSE={m_hub['rmse']:.4f}, R2={m_hub['r2']:.4f}")
            if m_hub["rmse"] < best_direct_rmse:
                best_direct_rmse = m_hub["rmse"]
                best_obj_params = {"objective": "huber", "alpha": 10.0}

            res_anchor = "projected_state_t30_ewm" if "projected_state_t30_ewm" in train_df.columns else "projected_state_t30"
            m_res = _eval_lgbm_cv(
                lodo_folds, feature_cols, categories_map, base_cv_params, residual_col=res_anchor
            )
            target_experiments["residual_vs_projected_ewm"] = {k: v for k, v in m_res.items() if k not in ("oof_preds", "oof_trues")}
            print(f"  [Target]   {'residual_vs_projected_ewm':30s} -> CV MAE={m_res['mae']:.4f}, RMSE={m_res['rmse']:.4f}, R2={m_res['r2']:.4f}")

        print(f"[Train ML] Selected direct objective={best_obj_params} (CV RMSE={best_direct_rmse:.4f})")

    # ------------------------------------------------------------------
    # 2. Optuna Hyperparameter Tuning on 5-Fold LODO CV (Zero Test Leak)
    # Pre-build aligned X matrices once per fold so Optuna trials incur zero DataFrame overhead
    res_anchor_col = "projected_state_t30_ewm" if "projected_state_t30_ewm" in train_df.columns else "projected_state_t30"
    cached_lgb_folds = [
        (
            day,
            _prepare_X(tr_df, feature_cols, categories_map),
            _prepare_X(va_df, feature_cols, categories_map),
            tr_df["y_target_t_plus_30m"].values.astype(float),
            tr_df[res_anchor_col].fillna(0.0).values.astype(float),
            va_df["y_target_t_plus_30m"].values.astype(float),
            va_df[res_anchor_col].fillna(0.0).values.astype(float),
        )
        for day, tr_df, va_df in lodo_folds
    ]

    def _eval_cached_lgbm(params: dict[str, Any], max_rounds: int = 1800, stopping_rounds: int = 50, residual: bool = False) -> dict[str, Any]:
        oof_p, oof_t, iters = [], [], []
        for _, X_tr, X_va, y_tr_raw, b_tr, y_va, b_va in cached_lgb_folds:
            y_tr = (y_tr_raw - b_tr) if residual else y_tr_raw
            y_va_obj = (y_va - b_va) if residual else y_va
            m = lgb.LGBMRegressor(
                n_estimators=max_rounds,
                n_jobs=-1,
                random_state=42,
                verbose=-1,
                monotone_constraints=_monotone_constraints_for(feature_cols),
                monotone_constraints_method="advanced",
                **params,
            )
            m.fit(
                X_tr,
                y_tr,
                eval_set=[(X_va, y_va_obj)],
                eval_metric="rmse",
                callbacks=[lgb.early_stopping(stopping_rounds, verbose=False)],
            )
            pred = m.predict(X_va) + (b_va if residual else 0.0)
            oof_p.append(np.clip(pred, 0.0, 100.0))
            oof_t.append(y_va)
            iters.append(int(m.best_iteration_ or max_rounds))
        all_p, all_t = np.concatenate(oof_p), np.concatenate(oof_t)
        res = compute_regression_metrics(all_t, all_p)
        res["mean_best_iter"] = int(round(float(np.mean(iters))))
        res["oof_preds"] = all_p
        res["oof_trues"] = all_t
        return res

    saved_hp: dict[str, Any] = {}
    metrics_in_path = PROJECT_ROOT / "data" / "ml_model_metrics.json"
    if reuse_best_params and not sample and metrics_in_path.is_file():
        saved_hp = json.loads(metrics_in_path.read_text(encoding="utf-8")).get("best_hyperparameters", {})
    use_reused_hp = all(k in saved_hp for k in ("lightgbm_direct", "lightgbm_residual", "xgboost", "catboost"))

    # ------------------------------------------------------------------
    if use_reused_hp:
        print("\n[HPO] Reusing saved LightGBM hyperparameters (--reuse-best-params)...")
        best_lgb_params = {
            **{k: v for k, v in saved_hp["lightgbm_direct"].items() if k not in ("n_estimators_final", "objective", "alpha")},
            **best_obj_params,
            "subsample_freq": 1,
        }
        lgb_cv_final = _eval_cached_lgbm(best_lgb_params)
        best_lgb_iter = int(lgb_cv_final["mean_best_iter"])
        print(
            f"[HPO] Reused LightGBM CV RMSE={lgb_cv_final['rmse']:.4f} | "
            f"MAE={lgb_cv_final['mae']:.4f} | R2={lgb_cv_final['r2']:.4f} | iter={best_lgb_iter}"
        )
    else:
        print(f"\n[HPO] Running LightGBM Optuna ({n_trials_lgbm} trials)...")
        def _lgb_objective(trial: optuna.Trial) -> float:
            params = {
                **best_obj_params,
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.075, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 79),
                "max_depth": trial.suggest_int("max_depth", 4, 9),
                "min_child_samples": trial.suggest_int("min_child_samples", 30, 180),
                "subsample": trial.suggest_float("subsample", 0.65, 0.95),
                "subsample_freq": 1,
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.45, 0.90),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 25.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-1, 50.0, log=True),
                "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.4),
                "cat_smooth": trial.suggest_float("cat_smooth", 10.0, 90.0),
                "cat_l2": trial.suggest_float("cat_l2", 5.0, 40.0),
            }
            m = _eval_cached_lgbm(
                params,
                max_rounds=400 if sample else 1800,
                stopping_rounds=40 if sample else 50,
            )
            trial.set_user_attr("best_iter", m["mean_best_iter"])
            trial.set_user_attr("cv_mae", m["mae"])
            trial.set_user_attr("cv_r2", m["r2"])
            return m["rmse"]

        study_lgb = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
        study_lgb.optimize(_lgb_objective, n_trials=n_trials_lgbm)
        best_lgb_params = {
            **study_lgb.best_params,
            **best_obj_params,
            "subsample_freq": 1,
        }
        best_lgb_iter = int(study_lgb.best_trial.user_attrs["best_iter"])
        print(
            f"[HPO] Best LightGBM CV RMSE={study_lgb.best_value:.4f} | "
            f"MAE={study_lgb.best_trial.user_attrs['cv_mae']:.4f} | "
            f"R2={study_lgb.best_trial.user_attrs['cv_r2']:.4f} | iter={best_lgb_iter}"
        )
        lgb_cv_final = _eval_cached_lgbm(best_lgb_params)

    lgb_exp_cv = (
        _eval_lgbm_cv(exp_folds, feature_cols, categories_map, best_lgb_params, denoise_alpha=best_alpha)
        if exp_folds
        else {}
    )
    if lgb_exp_cv:
        print(f"[CV]  LightGBM 3-Fold Expanding Temporal CV -> MAE={lgb_exp_cv['mae']:.4f}, RMSE={lgb_exp_cv['rmse']:.4f}, R2={lgb_exp_cv['r2']:.4f}")

    # Tune Residual LightGBM (predicting y - projected_state_t30_ewm) on 5-Fold LODO CV
    if use_reused_hp:
        print("\n[HPO] Reusing saved Residual LightGBM hyperparameters...")
        best_res_params = {
            **{k: v for k, v in saved_hp["lightgbm_residual"].items() if k != "n_estimators_final"},
            "objective": "regression",
            "subsample_freq": 1,
        }
        lgb_res_cv_final = _eval_cached_lgbm(best_res_params, residual=True)
        best_res_iter = int(lgb_res_cv_final["mean_best_iter"])
    else:
        print(f"\n[HPO] Running Residual LightGBM Optuna ({n_trials_res} trials)...")
        def _res_objective(trial: optuna.Trial) -> float:
            params = {
                "objective": "regression",
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.06, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 63),
                "max_depth": trial.suggest_int("max_depth", 4, 8),
                "min_child_samples": trial.suggest_int("min_child_samples", 40, 180),
                "subsample": trial.suggest_float("subsample", 0.65, 0.95),
                "subsample_freq": 1,
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.45, 0.90),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-1, 25.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 50.0, log=True),
                "cat_smooth": trial.suggest_float("cat_smooth", 10.0, 90.0),
            }
            m = _eval_cached_lgbm(params, max_rounds=400 if sample else 1500, stopping_rounds=40, residual=True)
            trial.set_user_attr("best_iter", m["mean_best_iter"])
            return m["rmse"]

        study_res = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
        study_res.optimize(_res_objective, n_trials=n_trials_res)
        best_res_params = {**study_res.best_params, "objective": "regression", "subsample_freq": 1}
        lgb_res_cv_final = _eval_cached_lgbm(best_res_params, residual=True)
        best_res_iter = int(study_res.best_trial.user_attrs["best_iter"])
    print(
        f"[HPO] Best Residual LGBM CV RMSE={lgb_res_cv_final['rmse']:.4f} | "
        f"MAE={lgb_res_cv_final['mae']:.4f} | R2={lgb_res_cv_final['r2']:.4f} | iter={best_res_iter}"
    )

    # Tune XGBoost on exact same 5-Fold LODO CV
    def _eval_xgb_cv(params: dict[str, Any]) -> dict[str, Any]:
        oof_p, oof_t, iters = [], [], []
        for _, X_tr, X_va, y_tr_raw, _, y_va, _ in cached_lgb_folds:
            m = xgb.XGBRegressor(
                n_estimators=400 if sample else 1800,
                tree_method="hist",
                enable_categorical=True,
                early_stopping_rounds=40,
                eval_metric="rmse",
                n_jobs=-1,
                random_state=42,
                **params,
            )
            m.fit(X_tr, y_tr_raw, eval_set=[(X_va, y_va)], verbose=False)
            pred = np.clip(m.predict(X_va), 0.0, 100.0)
            oof_p.append(pred)
            oof_t.append(y_va)
            iters.append(int(m.best_iteration + 1 if m.best_iteration is not None else 400))
        all_p, all_t = np.concatenate(oof_p), np.concatenate(oof_t)
        res = compute_regression_metrics(all_t, all_p)
        res["mean_best_iter"] = int(round(float(np.mean(iters))))
        res["oof_preds"] = all_p
        return res

    if use_reused_hp:
        print("\n[HPO] Reusing saved XGBoost hyperparameters...")
        best_xgb_params = {**{k: v for k, v in saved_hp["xgboost"].items() if k != "n_estimators_final"}, "max_cat_to_onehot": 8}
        xgb_cv_final = _eval_xgb_cv(best_xgb_params)
        best_xgb_iter = int(xgb_cv_final["mean_best_iter"])
    else:
        print(f"\n[HPO] Running XGBoost Optuna ({n_trials_xgb} trials)...")
        def _xgb_objective(trial: optuna.Trial) -> float:
            p = {
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.075, log=True),
                "max_depth": trial.suggest_int("max_depth", 4, 8),
                "min_child_weight": trial.suggest_float("min_child_weight", 20.0, 180.0, log=True),
                "subsample": trial.suggest_float("subsample", 0.65, 0.95),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.45, 0.90),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 25.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 50.0, log=True),
                "max_cat_to_onehot": 8,
            }
            res = _eval_xgb_cv(p)
            trial.set_user_attr("best_iter", res["mean_best_iter"])
            return res["rmse"]

        study_xgb = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
        study_xgb.optimize(_xgb_objective, n_trials=n_trials_xgb)
        best_xgb_params = {**study_xgb.best_params, "max_cat_to_onehot": 8}
        best_xgb_iter = int(study_xgb.best_trial.user_attrs["best_iter"])
        xgb_cv_final = _eval_xgb_cv(best_xgb_params)
    print(f"[HPO] Best XGBoost  CV RMSE={xgb_cv_final['rmse']:.4f} | MAE={xgb_cv_final['mae']:.4f} | R2={xgb_cv_final['r2']:.4f} | iter={best_xgb_iter}")

    # Tune CatBoost on exact same 5-Fold LODO CV (pre-cache string categorical matrices)
    cached_cat_folds = []
    cat_idx: list[int] = []
    for day, X_tr, X_va, y_tr_raw, _, y_va, _ in cached_lgb_folds:
        X_tr_c, cat_idx = _catboost_prepare(X_tr, CATEGORICAL_FEATURES)
        X_va_c, _ = _catboost_prepare(X_va, CATEGORICAL_FEATURES)
        cached_cat_folds.append((day, X_tr_c, X_va_c, y_tr_raw, y_va))

    cb_train_dir = str(WORKSPACE_DIR / "catboost_info")
    def _eval_cat_cv(params: dict[str, Any]) -> dict[str, Any]:
        oof_p, oof_t, iters = [], [], []
        for _, X_tr_c, X_va_c, y_tr_raw, y_va in cached_cat_folds:
            m = CatBoostRegressor(
                iterations=350 if sample else 900,
                loss_function="RMSE",
                eval_metric="RMSE",
                rsm=0.6,
                random_seed=42,
                thread_count=-1,
                verbose=False,
                cat_features=cat_idx,
                train_dir=cb_train_dir,
                **params,
            )
            m.fit(X_tr_c, y_tr_raw, eval_set=(X_va_c, y_va), early_stopping_rounds=40, verbose=False)
            pred = np.clip(m.predict(X_va_c), 0.0, 100.0)
            oof_p.append(pred)
            oof_t.append(y_va)
            iters.append(int(m.get_best_iteration() or 350))
        all_p, all_t = np.concatenate(oof_p), np.concatenate(oof_t)
        res = compute_regression_metrics(all_t, all_p)
        res["mean_best_iter"] = int(round(float(np.mean(iters))))
        res["oof_preds"] = all_p
        return res

    if use_reused_hp:
        print("\n[HPO] Reusing saved CatBoost hyperparameters...")
        best_cat_params = {k: v for k, v in saved_hp["catboost"].items() if k != "iterations_final"}
        cat_cv_final = _eval_cat_cv(best_cat_params)
        best_cat_iter = int(cat_cv_final["mean_best_iter"])
    else:
        print(f"\n[HPO] Running CatBoost Optuna ({n_trials_cat} trials)...")
        def _cat_objective(trial: optuna.Trial) -> float:
            p = {
                "depth": trial.suggest_int("depth", 5, 7),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.08, log=True),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 2.0, 30.0, log=True),
                "random_strength": trial.suggest_float("random_strength", 0.5, 5.0),
                "subsample": trial.suggest_float("subsample", 0.65, 0.95),
            }
            res = _eval_cat_cv(p)
            trial.set_user_attr("best_iter", res["mean_best_iter"])
            return res["rmse"]

        study_cat = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
        study_cat.optimize(_cat_objective, n_trials=n_trials_cat)
        best_cat_params = study_cat.best_params
        best_cat_iter = int(study_cat.best_trial.user_attrs["best_iter"])
        cat_cv_final = _eval_cat_cv(best_cat_params)
    print(f"[HPO] Best CatBoost CV RMSE={cat_cv_final['rmse']:.4f} | MAE={cat_cv_final['mae']:.4f} | R2={cat_cv_final['r2']:.4f} | iter={best_cat_iter}")

    # Optimize 4-model convex ensemble weights STRICTLY on OOF CV predictions
    oof_mat = np.column_stack(
        [lgb_cv_final["oof_preds"], lgb_res_cv_final["oof_preds"], cat_cv_final["oof_preds"], xgb_cv_final["oof_preds"]]
    )
    oof_target = lgb_cv_final["oof_trues"]
    opt_res = minimize(
        lambda w: float(np.mean((oof_mat @ w - oof_target) ** 2)),
        x0=np.array([0.25, 0.25, 0.25, 0.25]),
        bounds=[(0.0, 1.0)] * 4,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        method="SLSQP",
    )
    ens_weights = np.clip(opt_res.x, 0.0, 1.0)
    ens_weights = ens_weights / np.sum(ens_weights)
    oof_ens = np.clip(oof_mat @ ens_weights, 0.0, 100.0)
    ens_cv_metrics = compute_regression_metrics(oof_target, oof_ens)
    cal_alert_lgb = _calibrate_gridlock_threshold(oof_target, lgb_cv_final["oof_preds"])
    cal_alert_ens = _calibrate_gridlock_threshold(oof_target, oof_ens)
    gridlock_thr_lgb = cal_alert_lgb["threshold"]
    gridlock_thr_ens = cal_alert_ens["threshold"]
    print(
        f"[HPO] OOF Ensemble weights (LGBM_Dir={ens_weights[0]:.3f}, LGBM_Res={ens_weights[1]:.3f}, "
        f"Cat={ens_weights[2]:.3f}, XGB={ens_weights[3]:.3f}) "
        f"-> CV RMSE={ens_cv_metrics['rmse']:.4f} | MAE={ens_cv_metrics['mae']:.4f} | R2={ens_cv_metrics['r2']:.4f}"
    )
    print(
        f"[Alert Cal] OOF Calibrated Gridlock Thresholds -> LGBM>={gridlock_thr_lgb:.1f} (F1={cal_alert_lgb['f1']:.3f}) "
        f"| Ensemble>={gridlock_thr_ens:.1f} (F1={cal_alert_ens['f1']:.3f})"
    )

    # ------------------------------------------------------------------
    # 3. Final Refit on Full Train (Aug 25-29) & Evaluate on Held-Out Test
    # ------------------------------------------------------------------
    X_train_full = _prepare_X(train_df, feature_cols, categories_map)
    X_test_full = _prepare_X(test_df, feature_cols, categories_map)
    y_train_raw = train_df["y_target_t_plus_30m"].values.astype(float)
    y_train_state = np.where(
        train_df["y_target_state_30m"].notna(),
        train_df["y_target_state_30m"].values.astype(float),
        y_train_raw,
    )
    y_train_fit = best_alpha * y_train_raw + (1.0 - best_alpha) * y_train_state
    y_test_raw = test_df["y_target_t_plus_30m"].values.astype(float)
    y_naive = test_df["congestion_state_t0"].values.astype(float)
    y_naive_raw = test_df["congestion_t0"].values.astype(float)
    y_ha = test_df["hist_cam_bin_t30"].values.astype(float)

    # Ridge baseline on Full Feature Set
    y_pred_ridge = _train_ridge_baseline(train_df, test_df, feature_cols)

    # Default Spec LightGBM baseline (baseline features & default hyperparameters)
    X_tr_spec = _prepare_X(train_df, spec_cols, categories_map)
    X_te_spec = _prepare_X(test_df, spec_cols, categories_map)
    spec_cv_m = _eval_lgbm_cv(lodo_folds, spec_cols, categories_map, base_cv_params)
    lgb_def_model = lgb.LGBMRegressor(
        n_estimators=max(50, int(round(spec_cv_m["mean_best_iter"] * 1.10))),
        n_jobs=-1,
        random_state=42,
        verbose=-1,
        monotone_constraints=_monotone_constraints_for(spec_cols),
        monotone_constraints_method="advanced",
        **base_cv_params,
    )
    lgb_def_model.fit(X_tr_spec, y_train_raw)
    y_pred_lgb_default = np.clip(lgb_def_model.predict(X_te_spec), 0.0, 100.0)

    # Tuned LightGBM Final Refit (Direct 0-100 predictor serialized for Tab 3 What-If)
    final_lgb_iters = max(60, int(round(best_lgb_iter * 1.10)))
    lgb_final_model = lgb.LGBMRegressor(
        n_estimators=final_lgb_iters,
        n_jobs=-1,
        random_state=42,
        verbose=-1,
        monotone_constraints=_monotone_constraints_for(feature_cols),
        monotone_constraints_method="advanced",
        **best_lgb_params,
    )
    lgb_final_model.fit(X_train_full, y_train_fit)
    y_pred_lgbm = np.clip(lgb_final_model.predict(X_test_full), 0.0, 100.0)

    # Tuned Residual LightGBM Final Refit
    final_res_iters = max(60, int(round(best_res_iter * 1.10)))
    lgb_res_model = lgb.LGBMRegressor(
        n_estimators=final_res_iters,
        n_jobs=-1,
        random_state=42,
        verbose=-1,
        monotone_constraints=_monotone_constraints_for(feature_cols),
        monotone_constraints_method="advanced",
        **best_res_params,
    )
    y_train_resid = y_train_raw - train_df[res_anchor_col].fillna(0.0).values.astype(float)
    lgb_res_model.fit(X_train_full, y_train_resid)
    y_pred_lgbm_resid = np.clip(
        lgb_res_model.predict(X_test_full) + test_df[res_anchor_col].fillna(0.0).values.astype(float),
        0.0,
        100.0,
    )

    # Tuned XGBoost Final Refit
    final_xgb_iters = max(60, int(round(best_xgb_iter * 1.10)))
    xgb_final_model = xgb.XGBRegressor(
        n_estimators=final_xgb_iters,
        tree_method="hist",
        enable_categorical=True,
        n_jobs=-1,
        random_state=42,
        **best_xgb_params,
    )
    xgb_final_model.fit(X_train_full, y_train_fit, verbose=False)
    y_pred_xgb = np.clip(xgb_final_model.predict(X_test_full), 0.0, 100.0)

    # Tuned CatBoost Final Refit
    final_cat_iters = max(60, int(round(best_cat_iter * 1.10)))
    X_tr_cat, cat_idx = _catboost_prepare(X_train_full, CATEGORICAL_FEATURES)
    X_te_cat, _ = _catboost_prepare(X_test_full, CATEGORICAL_FEATURES)
    cat_final_model = CatBoostRegressor(
        iterations=final_cat_iters,
        loss_function="RMSE",
        rsm=0.6,
        random_seed=42,
        thread_count=-1,
        verbose=False,
        cat_features=cat_idx,
        train_dir=cb_train_dir,
        **best_cat_params,
    )
    cat_final_model.fit(X_tr_cat, y_train_fit, verbose=False)
    y_pred_cat = np.clip(cat_final_model.predict(X_te_cat), 0.0, 100.0)

    # CV-Weighted 4-Model Ensemble
    y_pred_ens = np.clip(
        ens_weights[0] * y_pred_lgbm
        + ens_weights[1] * y_pred_lgbm_resid
        + ens_weights[2] * y_pred_cat
        + ens_weights[3] * y_pred_xgb,
        0.0,
        100.0,
    )

    # ------------------------------------------------------------------
    # 4. Build Predictions DataFrame & Comprehensive Evaluation Scorecard
    # ------------------------------------------------------------------
    is_rush_ramp = (
        test_df["is_morning_rush_target"].astype(bool)
        | test_df["is_evening_rush_target"].astype(bool)
    )
    pred_df = pd.DataFrame(
        {
            "cam_id": test_df["cam_id"].astype("int64"),
            "timestamp": pd.to_datetime(test_df["timestamp"]).astype("datetime64[us]"),
            "target_timestamp": pd.to_datetime(test_df["target_timestamp"]).astype("datetime64[us]"),
            "congestion_t0": test_df["congestion_t0"].astype("float64"),
            "congestion_state_t0": test_df["congestion_state_t0"].astype("float64"),
            "y_true": y_test_raw.astype("float64"),
            "y_true_raw_t30": test_df["y_target_raw_t30"].astype("float64"),
            "y_pred_lgbm": y_pred_lgbm.astype("float64"),
            "y_pred_lgbm_residual": y_pred_lgbm_resid.astype("float64"),
            "y_pred_catboost": y_pred_cat.astype("float64"),
            "y_pred_xgboost": y_pred_xgb.astype("float64"),
            "y_pred_ensemble": y_pred_ens.astype("float64"),
            "y_pred_naive": y_naive.astype("float64"),
            "y_pred_naive_raw": y_naive_raw.astype("float64"),
            "y_pred_ha": y_ha.astype("float64"),
            "delta_30m_pred": (y_pred_lgbm - y_naive).astype("float64"),
            "delta_30m_actual": (y_test_raw - y_naive).astype("float64"),
            "abs_error_lgbm": np.abs(y_pred_lgbm - y_test_raw).astype("float64"),
            "abs_error_naive": np.abs(y_naive - y_test_raw).astype("float64"),
            "traffic_alert_level": np.where(
                y_pred_ens >= gridlock_thr_ens,
                "Gridlock Warning (>=75)",
                np.where(y_pred_ens >= 40.0, "Moderate (40-74)", "Free Flow (<40)"),
            ),
            "date": test_df["date_str"].astype("string"),
            "hour": test_df["hour"].astype("int64"),
            "is_weekend": test_df["is_weekend"].astype(bool),
            "visual_rain_flag": test_df["visual_rain_flag"].astype(bool),
            "wet_road_flag": test_df["wet_road_flag"].astype(bool),
            "rain_severity_score": test_df["rain_severity_score"].fillna(0.0).astype("float64"),
            "rain_mm": test_df["rain_mm"].fillna(0.0).astype("float64"),
            "is_rush_hour_ramp": is_rush_ramp.astype(bool),
            "location_en": test_df["location_en"].astype("string"),
            "corridor": test_df["corridor"].astype("string"),
            "district": test_df["district"].astype("string"),
        }
    ).sort_values(["cam_id", "timestamp"]).reset_index(drop=True)

    # Scorecard Leaderboard across models
    test_leaderboard = {
        "naive_raw_snapshot": compute_regression_metrics(y_test_raw, y_naive_raw, y_naive),
        "naive_persistence": compute_regression_metrics(y_test_raw, y_naive, y_naive),
        "historical_average": compute_regression_metrics(y_test_raw, y_ha, y_naive),
        "ridge_spatiotemporal": compute_regression_metrics(y_test_raw, y_pred_ridge, y_naive),
        "lgbm_spec_default": compute_regression_metrics(y_test_raw, y_pred_lgb_default, y_naive),
        "lgbm_tuned": compute_regression_metrics(y_test_raw, y_pred_lgbm, y_naive),
        "lgbm_residual": compute_regression_metrics(y_test_raw, y_pred_lgbm_resid, y_naive),
        "catboost_tuned": compute_regression_metrics(y_test_raw, y_pred_cat, y_naive),
        "xgboost_tuned": compute_regression_metrics(y_test_raw, y_pred_xgb, y_naive),
        "ensemble_weighted": compute_regression_metrics(y_test_raw, y_pred_ens, y_naive),
    }

    print("\n" + "=" * 78)
    print("HELD-OUT TEST LEADERBOARD: 30-MIN WINDOW STATE (Aug 30-31)")
    print("=" * 78)
    for mname, mvals in test_leaderboard.items():
        print(
            f"  {mname:22s} | MAE={mvals['mae']:6.3f} | RMSE={mvals['rmse']:6.3f} | "
            f"R2={mvals['r2']:+.4f} | bias={mvals['bias']:+.3f} | imp={mvals['mae_improvement_vs_naive_pct']:+.1f}%"
        )

    # Secondary raw single-snapshot evaluation (transparency vs raw frame t+30m)
    raw_diag = {
        "naive_raw_vs_raw_t30": compute_regression_metrics(
            pred_df["y_true_raw_t30"].values,
            pred_df["y_pred_naive_raw"].values,
            pred_df["y_pred_naive_raw"].values,
        ),
        "naive_30m_vs_raw_t30": compute_regression_metrics(
            pred_df["y_true_raw_t30"].values,
            pred_df["y_pred_naive"].values,
            pred_df["y_pred_naive_raw"].values,
        ),
        "lgbm_vs_raw_t30": compute_regression_metrics(
            pred_df["y_true_raw_t30"].values,
            pred_df["y_pred_lgbm"].values,
            pred_df["y_pred_naive_raw"].values,
        ),
        "ensemble_vs_raw_t30": compute_regression_metrics(
            pred_df["y_true_raw_t30"].values,
            pred_df["y_pred_ensemble"].values,
            pred_df["y_pred_naive_raw"].values,
        ),
    }
    print(
        f"\n[Diagnostic: Raw Snapshot t+30m] LGBM MAE={raw_diag['lgbm_vs_raw_t30']['mae']:.3f}, "
        f"RMSE={raw_diag['lgbm_vs_raw_t30']['rmse']:.3f}, R2={raw_diag['lgbm_vs_raw_t30']['r2']:+.4f}"
    )

    # ------------------------------------------------------------------
    # 5. Serialize Booster, Schema, Test Features, Predictions & Metrics JSON
    # ------------------------------------------------------------------
    if sample:
        SAMPLE_WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
        model_path = SAMPLE_WORKSPACE_DIR / "lgbm_congestion_forecaster.txt"
        schema_path = SAMPLE_WORKSPACE_DIR / "lgbm_feature_schema.json"
        pred_path = SAMPLE_WORKSPACE_DIR / "ml_forecast_predictions.parquet"
        metrics_path = SAMPLE_WORKSPACE_DIR / "ml_model_metrics.json"
        test_feat_path = SAMPLE_WORKSPACE_DIR / "ml_test_features.parquet"
    else:
        model_path = PROJECT_ROOT / "models" / "lgbm_congestion_forecaster.txt"
        schema_path = PROJECT_ROOT / "models" / "lgbm_feature_schema.json"
        pred_path = PROJECT_ROOT / "data" / "ml_forecast_predictions.parquet"
        metrics_path = PROJECT_ROOT / "data" / "ml_model_metrics.json"
        test_feat_path = WORKSPACE_DIR / "ml_test_features.parquet"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        pred_path.parent.mkdir(parents=True, exist_ok=True)

    lgb_final_model.booster_.save_model(str(model_path))

    # Store numeric medians + per-camera historical defaults for live Tab 3 What-If
    numeric_medians = {
        c: round(float(X_train_full[c].median()), 4)
        for c in feature_cols
        if c not in CATEGORICAL_FEATURES
    }
    cam_profiles = (
        train_full_prof.groupby("cam_id", as_index=False)
        .agg(
            cam_id_cat=("cam_id_cat", "first"),
            corridor=("corridor", "first"),
            district=("district", "first"),
            direction=("direction", "first"),
            pair_type=("pair_type", "first"),
            lat=("lat", "first"),
            lon=("lon", "first"),
            dist_cbd_km=("dist_cbd_km", "first"),
            hist_cam_mean=("hist_cam_mean", "first"),
            hist_cam_std=("hist_cam_std", "first"),
            hist_cam_q75=("hist_cam_q75", "first"),
            nearby_transit_count=("nearby_transit_count", "first"),
            nearby_school_count=("nearby_school_count", "first"),
            nearby_mall_count=("nearby_mall_count", "first"),
            nearby_hospital_count=("nearby_hospital_count", "first"),
            poi_total_count=("poi_total_count", "first"),
            traffy_flood_6m=("traffy_flood_6m", "first"),
            traffy_traffic_6m=("traffy_traffic_6m", "first"),
            traffy_complaint_6m=("traffy_complaint_6m", "first"),
        )
    )
    schema_payload = {
        "model_file": str(model_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "target_name": "y_target_t_plus_30m",
        "target_definition": "forward_30m_window_mean(t+10m, t+20m, t+30m)",
        "prediction_bounds": [0.0, 100.0],
        "denoise_alpha_used": best_alpha,
        "gridlock_alert_threshold_lgbm": gridlock_thr_lgb,
        "gridlock_alert_threshold_ensemble": gridlock_thr_ens,
        "feature_columns": feature_cols,
        "categorical_features": [c for c in CATEGORICAL_FEATURES if c in feature_cols],
        "categories": {c: categories_map[c] for c in CATEGORICAL_FEATURES if c in feature_cols},
        "numeric_medians": numeric_medians,
        "what_if_adjustable_features": [
            "congestion_t0",
            "rain_mm",
            "contrast_std",
            "brightness_mean",
            "hour",
            "is_weekend",
        ],
        "per_camera_static_context": cam_profiles.to_dict(orient="records"),
    }
    schema_path.write_text(json.dumps(schema_payload, indent=2), encoding="utf-8")

    # Save aligned test features for compute_shap_explanations.py
    test_feat_export = X_test_full.copy()
    test_feat_export["cam_id"] = test_df["cam_id"].astype("int64")
    test_feat_export["timestamp"] = pd.to_datetime(test_df["timestamp"]).astype("datetime64[us]")
    test_feat_export.to_parquet(test_feat_path, index=False)

    # Save predictions parquet
    assert pred_df.duplicated(subset=["cam_id", "timestamp"]).sum() == 0, "Duplicate PK in predictions!"
    pred_df.to_parquet(pred_path, index=False)

    # Build metrics scorecard JSON
    metrics_payload = {
        "task": "05_ds_ml_forecasting",
        "sample_mode": sample,
        "dataset_summary": {
            "target_definition": "forward_30m_window_mean(t+10m, t+20m, t+30m)",
            "total_valid_rows": int(len(full_df)),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "n_cameras": int(full_df["cam_id"].nunique()),
            "n_features": int(len(feature_cols)),
            "train_date_range": f"{train_df['date_str'].min()}..{train_df['date_str'].max()}",
            "test_date_range": f"{test_df['date_str'].min()}..{test_df['date_str'].max()}",
            "objective_selected": best_obj_params["objective"],
        },
        "test_leaderboard": test_leaderboard,
        "regime_slices": {
            "lgbm_tuned": _compute_regime_slices(pred_df, "y_pred_lgbm"),
            "ensemble_weighted": _compute_regime_slices(pred_df, "y_pred_ensemble"),
            "naive_persistence": _compute_regime_slices(pred_df, "y_pred_naive"),
        },
        "early_warning_classification": {
            "lgbm_tuned": compute_alert_metrics(y_test_raw, y_pred_lgbm),
            "ensemble_weighted": compute_alert_metrics(y_test_raw, y_pred_ens),
            "lgbm_calibrated": compute_alert_metrics(y_test_raw, y_pred_lgbm, gridlock_threshold=gridlock_thr_lgb),
            "ensemble_calibrated": compute_alert_metrics(y_test_raw, y_pred_ens, gridlock_threshold=gridlock_thr_ens),
            "naive_persistence": compute_alert_metrics(y_test_raw, y_naive),
            "calibrated_thresholds": {
                "lgbm": gridlock_thr_lgb,
                "ensemble": gridlock_thr_ens,
            },
        },
        "raw_single_frame_evaluation": raw_diag,
        "cross_validation": {
            "lodo_5fold": {
                "lgbm_tuned": {k: v for k, v in lgb_cv_final.items() if k not in ("oof_preds", "oof_trues")},
                "lgbm_residual": {k: v for k, v in lgb_res_cv_final.items() if k not in ("oof_preds", "oof_trues")},
                "catboost_tuned": {k: v for k, v in cat_cv_final.items() if k not in ("oof_preds", "oof_trues")},
                "xgboost_tuned": {k: v for k, v in xgb_cv_final.items() if k not in ("oof_preds", "oof_trues")},
                "ensemble_weighted": ens_cv_metrics,
                "ensemble_weights": {
                    "lgbm_direct": round(float(ens_weights[0]), 4),
                    "lgbm_residual": round(float(ens_weights[1]), 4),
                    "catboost": round(float(ens_weights[2]), 4),
                    "xgboost": round(float(ens_weights[3]), 4),
                },
            },
            "expanding_origin_3fold_lgbm": (
                {k: v for k, v in lgb_exp_cv.items() if k not in ("oof_preds", "oof_trues")}
                if lgb_exp_cv
                else {}
            ),
        },
        "ablation_study_lodo_cv": ablation_results,
        "cv_pruning_experiments": cv_pruning_results,
        "target_formulation_experiments_lodo_cv": target_experiments,
        "best_hyperparameters": {
            "lightgbm_direct": {**best_lgb_params, "n_estimators_final": final_lgb_iters},
            "lightgbm_residual": {**best_res_params, "n_estimators_final": final_res_iters},
            "xgboost": {**best_xgb_params, "n_estimators_final": final_xgb_iters},
            "catboost": {**best_cat_params, "iterations_final": final_cat_iters},
        },
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print(f"\n[Train ML] Saved model   -> {model_path.relative_to(PROJECT_ROOT)} ({model_path.stat().st_size/1024:.1f} KB)")
    print(f"[Train ML] Saved schema  -> {schema_path.relative_to(PROJECT_ROOT)}")
    print(f"[Train ML] Saved preds   -> {pred_path.relative_to(PROJECT_ROOT)} ({len(pred_df):,} rows)")
    print(f"[Train ML] Saved metrics -> {metrics_path.relative_to(PROJECT_ROOT)} in {metrics_payload['elapsed_seconds']}s")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 05: Train & Evaluate Short-Term Traffic Forecasters.")
    parser.add_argument("--sample", action="store_true", help="Run smoke training on 5-camera pilot dataset.")
    parser.add_argument("--n-trials", type=int, default=20, help="Number of Optuna trials for LightGBM.")
    parser.add_argument(
        "--reuse-best-params",
        action="store_true",
        help="Reuse best Optuna hyperparameters from data/ml_model_metrics.json while re-running full CV, ensemble, calibration, and final fit.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    train_and_evaluate(
        sample=args.sample,
        n_trials_lgbm=args.n_trials,
        reuse_best_params=args.reuse_best_params,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
