# Task 05 Source Directory (`05_ds_ml_forecasting/src/`)

See full technical specification in [`../GOAL.md`](../GOAL.md).

## Module Architecture

```text
05_ds_ml_forecasting/src/
├── feature_utils.py              # Shared paths, analytics resolver, leak-free LODO profile builder & metrics
├── build_lag_dataset.py          # Gap-safe wall-clock lags, Forward 30m-window target & spatial graph
├── train_lgbm_forecaster.py      # 5-Fold LODO CV, CV pruning (57 features), Optuna HPO (4-model ensemble) & exports
├── train_future_planner_model.py # 7-Day LODO CV exogenous Future Planner (29 features) + P80 risk quantile model
└── compute_shap_explanations.py  # Exact TreeSHAP attributions (shap.TreeExplainer / LightGBM pred_contrib)
```

## Quick Run Commands

```bash
# Full 100-camera production run (reads canonical data/analytics_traffic_metrics.parquet from Task 04)
python 05_ds_ml_forecasting/src/build_lag_dataset.py
python 05_ds_ml_forecasting/src/train_lgbm_forecaster.py
python 05_ds_ml_forecasting/src/train_future_planner_model.py
python 05_ds_ml_forecasting/src/compute_shap_explanations.py

# Or via central orchestrator (full or 5-camera pilot smoke test into workspace/sample/)
python run_pipeline.py --stage 05
python run_pipeline.py --stage 05 --sample
```

## Generated Outputs

- [`../../data/ml_forecast_predictions.parquet`](../../data/ml_forecast_predictions.parquet) (`16,425` test rows x `31` cols, PK `(cam_id, timestamp)`)
- [`../../data/ml_model_metrics.json`](../../data/ml_model_metrics.json) (leaderboard on 30m-window state + raw snapshot diagnostic, CV, ablations & HPO params)
- [`../../data/ml_shap_importance.parquet`](../../data/ml_shap_importance.parquet) (`57` CV-pruned ranked features, PK `feature`)
- [`../../data/ml_future_planner_oof.parquet`](../../data/ml_future_planner_oof.parquet) (`60,029` rows × `11` cols, 7-day LODO OOF + dry baseline)
- [`../../data/ml_future_planner_metrics.json`](../../data/ml_future_planner_metrics.json) (LODO CV `R²=0.6292`, P80 coverage `79.79%`)
- `models/lgbm_congestion_forecaster.txt` & `models/lgbm_feature_schema.json` (serialized LightGBM Booster + schema for Tab 3 What-If Simulator)
- `models/lgbm_future_planner.txt`, `models/lgbm_future_planner_p80.txt` & `models/lgbm_future_planner_schema.json` (Future Trip Planner Expected + P80 models for Tab 1)
