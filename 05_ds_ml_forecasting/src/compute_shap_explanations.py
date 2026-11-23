"""Task 05 Step 3: Exact TreeSHAP Feature Attribution & Explainability Export.

Computes exact TreeSHAP contributions on the chronological Test Set (Aug 30-31)
using either shap.TreeExplainer (if installed) or LightGBM's native exact C++
TreeSHAP (pred_contrib=True), verifies SHAP efficiency additivity, and exports:
- data/ml_shap_importance.parquet (for Streamlit Dashboard Tab 3)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd

from feature_utils import (
    CATEGORICAL_FEATURES,
    FEATURE_GROUP_MAP,
    PROJECT_ROOT,
    SAMPLE_WORKSPACE_DIR,
    WORKSPACE_DIR,
    align_categoricals,
)


def compute_shap(sample: bool = False) -> Path:
    """Compute exact TreeSHAP explanations for the trained LightGBM Booster."""
    if sample:
        model_path = SAMPLE_WORKSPACE_DIR / "lgbm_congestion_forecaster.txt"
        schema_path = SAMPLE_WORKSPACE_DIR / "lgbm_feature_schema.json"
        features_path = SAMPLE_WORKSPACE_DIR / "ml_test_features.parquet"
        out_path = SAMPLE_WORKSPACE_DIR / "ml_shap_importance.parquet"
    else:
        model_path = PROJECT_ROOT / "models" / "lgbm_congestion_forecaster.txt"
        schema_path = PROJECT_ROOT / "models" / "lgbm_feature_schema.json"
        features_path = WORKSPACE_DIR / "ml_test_features.parquet"
        out_path = PROJECT_ROOT / "data" / "ml_shap_importance.parquet"

    if not model_path.exists() or not schema_path.exists() or not features_path.exists():
        raise FileNotFoundError(
            "Missing trained model, feature schema, or test features. Run train_lgbm_forecaster.py first."
        )

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    feature_cols: list[str] = schema["feature_columns"]
    cat_cols: list[str] = schema["categorical_features"]
    categories_map: dict[str, list[str]] = schema["categories"]

    test_df = pd.read_parquet(features_path)
    X_test = align_categoricals(test_df[feature_cols], categories_map, cat_cols)

    booster = lgb.Booster(model_file=str(model_path))
    y_pred_raw = booster.predict(X_test)

    try:
        import shap  # type: ignore

        explainer = shap.TreeExplainer(booster)
        shap_vals = np.asarray(explainer.shap_values(X_test), dtype="float64")
        expected_val = float(np.atleast_1d(explainer.expected_value)[0])
        engine_used = f"shap.TreeExplainer ({shap.__version__})"
    except ImportError:
        contrib = np.asarray(booster.predict(X_test, pred_contrib=True), dtype="float64")
        shap_vals = contrib[:, :-1]
        base_vals = contrib[:, -1]
        expected_val = float(np.mean(base_vals))
        engine_used = f"lightgbm.Booster(pred_contrib=True) (LightGBM {lgb.__version__})"

    # Verify SHAP efficiency axiom: sum(phi_i) + expected_value == raw prediction
    max_diff = float(np.max(np.abs(shap_vals.sum(axis=1) + expected_val - y_pred_raw)))
    assert max_diff < 1e-2, f"SHAP additivity check failed: max_diff={max_diff:.6f}"
    print(f"[Compute SHAP] Engine: {engine_used} | n_test={len(X_test):,} | max_additivity_err={max_diff:.2e}")

    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    mean_signed = np.mean(shap_vals, axis=0)
    shap_std = np.std(shap_vals, axis=0)
    total_abs = float(np.sum(mean_abs))

    rows: list[dict[str, object]] = []
    for idx, feat in enumerate(feature_cols):
        if feat in cat_cols:
            corr_val = 0.0
        else:
            fvals = pd.to_numeric(X_test[feat], errors="coerce").values.astype("float64")
            mask = np.isfinite(fvals)
            if mask.sum() > 2 and np.std(fvals[mask]) > 1e-12 and shap_std[idx] > 1e-12:
                corr_val = float(np.corrcoef(fvals[mask], shap_vals[mask, idx])[0, 1])
            else:
                corr_val = 0.0
        rows.append(
            {
                "feature": feat,
                "feature_group": FEATURE_GROUP_MAP.get(feat, "Other"),
                "mean_abs_shap": float(mean_abs[idx]),
                "mean_signed_shap": float(mean_signed[idx]),
                "shap_std": float(shap_std[idx]),
                "pct_importance": float(mean_abs[idx] / max(total_abs, 1e-12) * 100.0),
                "corr_feature_shap": float(corr_val),
            }
        )

    shap_df = (
        pd.DataFrame(rows)
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    shap_df["rank"] = np.arange(1, len(shap_df) + 1, dtype="int64")
    shap_df["feature"] = shap_df["feature"].astype("string")
    shap_df["feature_group"] = shap_df["feature_group"].astype("string")
    shap_df = shap_df[
        [
            "rank",
            "feature",
            "feature_group",
            "mean_abs_shap",
            "pct_importance",
            "mean_signed_shap",
            "shap_std",
            "corr_feature_shap",
        ]
    ]

    assert shap_df.duplicated(subset=["feature"]).sum() == 0, "Duplicate feature PK in SHAP output!"
    assert shap_df.isna().sum().sum() == 0, "Nulls found in SHAP summary output!"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    shap_df.to_parquet(out_path, index=False)

    print(f"[Compute SHAP] Saved {len(shap_df)} features -> {out_path.relative_to(PROJECT_ROOT)}")
    print("[Compute SHAP] Top 15 Drivers of 30-Min Congestion Forecast:")
    print(
        shap_df.head(15)[["rank", "feature", "feature_group", "mean_abs_shap", "pct_importance", "corr_feature_shap"]]
        .to_string(index=False)
    )
    print("\n[Compute SHAP] Importance by Feature Group:")
    grp_summary = (
        shap_df.groupby("feature_group", as_index=False)["pct_importance"]
        .sum()
        .sort_values("pct_importance", ascending=False)
    )
    print(grp_summary.to_string(index=False))
    return out_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 05: Compute exact TreeSHAP explanations.")
    parser.add_argument("--sample", action="store_true", help="Run SHAP on 5-camera pilot outputs in workspace/sample/.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    compute_shap(sample=args.sample)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
