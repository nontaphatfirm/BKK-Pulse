# Task 05: Short-Term Spatio-Temporal Traffic Forecasting (`GOAL.md`)

> **Assigned Owners:** Sira Tongsima ([@theme222](https://github.com/theme222)) & Nontapat Auetrongjit ([@nontaphatfirm](https://github.com/nontaphatfirm)) *(Optional Flex Support: Pranithi Tungmunkij [@Pranithi-New](https://github.com/Pranithi-New))*  
> **Role:** Data Science -- Supervised Machine Learning & Model Explainability  
> **Source Directory:** [`src/`](src/README.md)  
> **Input Tables:**  
> - [`Dataset_Clean_V1/cctv_info_cleaned.parquet`](../Dataset_Clean_V1/cctv_info_cleaned.parquet) *(`Ready` — `V2.1`)*  
> - [`Dataset_Clean_V1/image_quality_manifest.parquet`](../Dataset_Clean_V1/image_quality_manifest.parquet) *(`Ready` — `61,319` rows)*  
> - `data/vehicle_counts.parquet` *(`Ready` — Full Table 3 from Task 03, `60,029` rows; `data/vehicle_counts_sample.parquet` `2,929` rows also available)*  
> - `data/external_weather_poi.parquet` *(`Ready` — Full Table 4 from Tasks 01 & 02, `16,800` rows)*  
> - `data/traffy_camera_counts.parquet` *(`Ready` — optional 6-month structural Traffy indicator)*  
> - `data/analytics_traffic_metrics.parquet` *(`Ready on main (PR #14 merged)` — target `congestion_index` (`PCU_WEIGHT_TRUCK=1.5`, smooth visibility weights) & CV visual weather cues; also supports standalone fallback)*  
> **Primary Output Artifacts:**  
> 1. `data/ml_forecast_predictions.parquet` *(test-set predictions comparing `y_true`, `y_pred_lgbm`, `y_pred_naive`, `delta_30m_pred`, and `traffic_alert_level`)*  
> 2. `data/ml_model_metrics.json` *(MAE, RMSE, and R2 evaluation metrics overall and during rush-hour/rain transitions)*  
> 3. `data/ml_shap_importance.parquet` *(mean absolute SHAP values across features for dashboard visualization)*  
> 4. `models/lgbm_congestion_forecaster.txt` *(serialized LightGBM Booster enabling live **What-If Scenario Simulation** in Streamlit)*

---

## 1. Objective & Problem Formulation

Observing current congestion is reactive; urban traffic management requires **proactive short-term forecasting**. This module trains a **LightGBM Gradient Boosted Decision Tree Regressor** to predict each camera's **Normalized Congestion Index 30 minutes into the future (`t + 30 min`, i.e., 3 frames ahead)** by fusing autoregressive traffic lags, temporal cycles, spatial land-use POIs, and real-time meteorological + CCTV image-derived weather indicators.

---

## 2. Strict Anti-Leakage & Discontinuity Rules

> [!CAUTION]
> **Mandatory Engineering Safeguard for Time-Series Lags:**  
> Because the CCTV dataset records frames at **10-minute intervals** with two major structural discontinuities, naive `.shift(k)` operations across `groupby("cam_id")` will introduce severe temporal corruption:
> 1. **Overnight Recording Gap (`21:00-06:00` daily):** No frames exist overnight. Shifting across midnight causes the `06:00` morning frame to use the previous night's `20:50` frame as its `10-minute lag`.
> 2. **Central Acquisition Outage (`2026-08-27 06:00-08:50`) & Filtered Error Frames:** All 100 cameras dropped offline until `08:51` on August 27, and `1,290` defective/excluded frames (`1,109` automated + `181` `manual_excluded` in `V2.1`) were removed by Task 00.

### Required Gap-Safe Lag Construction Protocol:
1. Sort strictly by `["cam_id", "timestamp"]` and extract `date = df["timestamp"].dt.date`.
2. Perform all `.shift()` and rolling window operations inside **`df.groupby(["cam_id", "date"])`** so no feature ever crosses midnight.
3. Explicitly validate elapsed wall-clock minutes (`delta_min = (timestamp - timestamp.shift(k)).dt.total_seconds() / 60.0`) before accepting any lag or lead value:
   - **`lag_1` (`t - 10m`):** Valid only if `7.0 <= delta_min <= 14.0 min` (else `NaN`).
   - **`lag_2` (`t - 20m`):** Valid only if `16.0 <= delta_min <= 25.0 min` (else `NaN`).
   - **`lag_3` (`t - 30m`):** Valid only if `25.0 <= delta_min <= 36.0 min` (else `NaN`).
   - **Target `y_target_t_plus_30m` (`t + 30m`, `shift(-3)`):** Valid only if `25.0 <= (t_plus3 - t_0) <= 36.0 min` (drop rows where target is `NaN`).

> [!TIP]
> **Preventing Gap Amplification Around Scattered Manual Exclusions (e.g., `cam_id=500`):**  
> Removing isolated corrupted frames punches 10-minute holes that cause rigid index-based `.shift(-3)` / `.shift(k)` calls to shift past `+/- 36 min` and drop 3–4 surrounding valid timestamps (`528 -> 304` rows on `cam_id=500`). Prefer wall-clock timestamp lookups (`pd.merge_asof` at exact target offsets `timestamp + 10/20/30 min` within tolerance) or 10-minute grid re-indexing inside `(cam_id, date)` so only truly missing timestamps become `NaN`.

---

## 3. Feature Engineering & Model Architecture

### 3.1 Feature Groups (`X`)
1. **Autoregressive Traffic Dynamics:**
   - `congestion_t0`, `congestion_lag_10m`, `congestion_lag_20m`, `congestion_lag_30m`
   - `congestion_velocity_10m` (`congestion_t0 - congestion_lag_10m`)
   - `congestion_roll_mean_60m`, `congestion_roll_std_60m` (6-frame trailing window)
   - `pcu_t0`, `motorcycle_share_t0`, `foreground_ratio_t0`
2. **Cyclical & Calendar Temporal Features:**
   - `hour`, `minute`, `day_of_week`, `is_weekend`
   - Cyclical time encoding: `sin(2 * pi * minute_of_day / 1440)` and `cos(2 * pi * minute_of_day / 1440)`
3. **Spatial & Land-Use Context (from `cctv_info_cleaned` + Tasks 01 & 02):**
   - Categorical features: `cam_id`, `corridor`, `district`, `direction`
   - Spatial POI counts: `nearby_transit_count`, `nearby_school_count`, `nearby_mall_count`, `poi_total_count`
   - Incident hotspot counts (leakage-free trailing 7-day as-of totals in Table 4): `traffy_complaint_count`, `traffy_flood_count` *(note: `traffy_flood_count` is sparse in target week with `mean=0.1767, max=3`; join `data/traffy_camera_counts.parquet` if adding a static 6-month structural flood prior)*
4. **Meteorological & Camera Image-Derived Weather Indicators:**
   - API context: `rain_mm`, `temp_c`, `humidity_pct`, `pm25`
   - Optical stats: `brightness_mean`, `contrast_std`, `glare_ratio`
   - CCTV CV weather signals (from Task 04): `visual_rain_flag`, `wet_road_flag`, `rain_severity_score`

---

### 3.2 Chronological Train / Validation / Test Split
Never use random row shuffling (`shuffle=True`) on time-series data. Partition chronologically:
- **Training Set (Days 1-5):** `2026-08-25` through `2026-08-29`
- **Validation / Test Set (Days 6-7):** `2026-08-30` (captures weekend + heavy afternoon storm) and `2026-08-31` (full Monday commuter rush hours)

---

### 3.3 Benchmarking, Actionable Alert Tiers, What-If Model Export & SHAP Explainability
1. **Baseline Comparison (Naive Persistence Model):**
   - Define the Naive Persistence baseline as `y_naive(t + 30m) = congestion_state_t0` (trailing 30-minute mean at `t0`, alongside `naive_raw_snapshot = congestion_t0` and `historical_average` diagnostics).
   - Evaluate both **LightGBM/Ensemble** and **Naive Persistence** using **MAE**, **RMSE**, and **R2** across (a) the full test set, (b) rush-hour ramp-up transitions, and (c) active rainfall / wet-road periods.
2. **Actionable Early-Warning Alert Tiers (`traffic_alert_level`):**
   - In `data/ml_forecast_predictions.parquet`, include `congestion_t0`, `congestion_state_t0`, `delta_30m_pred` (`y_pred_lgbm - congestion_state_t0`), and categorical `traffic_alert_level` based on `y_pred_ensemble` against the OOF-calibrated threshold (`>= 62.5`):
     - `"Free Flow (<40)"`: `y_pred_ensemble < 40`
     - `"Moderate (40-62.4)"`: `40 <= y_pred_ensemble < 62.5`
     - `"Gridlock Warning (>=62.5 cal.)"`: `y_pred_ensemble >= 62.5` (calibrated for `y_true >= 75` early warnings).
3. **Interactive What-If Model Serialization (`models/lgbm_congestion_forecaster.txt`):**
   - Save the trained LightGBM Direct Booster (`model.booster_.save_model("models/lgbm_congestion_forecaster.txt")`) so the Streamlit dashboard (Task 06, Tab 3) can execute live interactive **What-If simulations** under **Option A** (allowing users to adjust API `rain_mm`, live camera `contrast_std`, current congestion, and time-of-day sliders to see real-time 30-minute congestion shifts).
4. **Model Explainability via SHAP (`shap.TreeExplainer`):**
   - Compute exact TreeSHAP values across the `57` CV-pruned real-time features on the held-out test set to quantify how historical profiles/anomalies, spatial graph pulse, lag dynamics, time-of-day, and real-time API rainfall (`rain_mm`) / optical telemetry drive 30-minute congestion forecasts.
   - Export feature-level mean `|SHAP|` importance to `data/ml_shap_importance.parquet`.

---

## 4. Definition of Done Checklist

- [x] Complete assigned camera verifications in [`CAMERA_AUDIT_CHECKLIST.md`](../00_data_cleaning_and_qa/CAMERA_AUDIT_CHECKLIST.md) (Batch 3: **Nontapat Auetrongjit**, Batch 4: **Sira Tongsima**, Batch 5: **Pranithi Tungmunkij**).
- [x] Implement gap-safe lag feature engineering (`wall-clock merge_asof`, causal **Forward 30-Min Window Congestion State** `mean(t+10m, t+20m, t+30m)` target, within-day time rolling windows, `-24h`/`-23h30m` same-time-yesterday & 30m-window lags with `d+1` masking inside LODO CV, leave-self-out spatial graph features, and causal real-time regime adaptation `city_ewm_60m`, `cam_ewm60_anomaly`, `city_anomaly_ewm60m`, `cam_day_so_far_anomaly`, `projected_state_t30_ewm`) under **Option A** (all `13` retrospective human-labeled weather features and `6` coarse regional variables removed: `157 -> 138` real-time candidates), and verify zero cross-day or cross-outage leakage on `55,274` complete 3-frame window rows (`--sample` 5-camera pilot verified).
- [x] Run 5-Fold LODO CV gain pruning (`138 -> 57` retained features preserving `12` What-If controls) and train & tune **LightGBM Direct (`huber`, `alpha=10.0`)**, **LightGBM Residual** (vs `projected_state_t30_ewm`), **CatBoost**, and **XGBoost** (monotonic `+1` rain constraints on LightGBM `rain_mm*` and `api_rain_x_flood_prior`) via 5-Fold LODO CV (`2026-08-25..29`) with leak-free out-of-day historical profiles and SLSQP OOF CV ensemble weights, calibrate OOF Gridlock thresholds (`>=62.5` Ensemble / `>=63.0` LGBM), benchmark against Naive Persistence on held-out Test (`2026-08-30..31`: `ensemble_weighted` `R²=0.6709`, `MAE=8.59`, `RMSE=11.28`), and save `models/lgbm_congestion_forecaster.txt`, `models/lgbm_feature_schema.json`, plus exogenous **Future Planner** (`models/lgbm_future_planner.txt`, `_p80.txt`, `_schema.json`).
- [x] Export `data/ml_forecast_predictions.parquet`, `data/ml_model_metrics.json`, `data/ml_future_planner_oof.parquet`, `data/ml_future_planner_metrics.json`, and `data/ml_shap_importance.parquet` (exact TreeSHAP across the `57` CV-pruned real-time features).

---

## 5. Verified Production Benchmark Summary (`V2.2`, Held-Out Test `2026-08-30..31`, `n=16,425`)

- **Option A Real-Time Feature Discipline & Target:** All `13` retrospective human-labeled rain/wet-road columns from Module `04` and `6` coarse regional variables are removed from forecasting inputs (`157 -> 138` candidates, pruned via 5-Fold LODO CV to **`57` features**), while the Future Planner uses **`29` strictly exogenous features**, with `+1` monotonic rain constraints in LightGBM guaranteeing storm sweeps never lower predicted congestion. Target is causal **Forward 30-Min Window Congestion State** `mean(CI(t+10m), CI(t+20m), CI(t+30m))` computed with train-only (`<= 2026-08-29`) P99 normalization and uniform `truck=1.5` PCU.

| Model | MAE | RMSE | R² | Bias | MAE Gain vs Naive 30m |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Naive Raw Snapshot (`CI(t0)`)** | `13.744` | `18.054` | `+0.1575` | `-0.053` | `-29.42%` |
| **Naive Persistence (`trailing 30m state(t0)`)** | `10.620` | `14.159` | `+0.4818` | `-0.127` | `0.00%` |
| **Historical Average (`cam x bin10`)** | `12.055` | `15.363` | `+0.3899` | `+5.282` | `-13.51%` |
| **Ridge Spatio-Temporal (`L2`)** | `8.910` | `11.647` | `+0.6494` | `+0.601` | `+16.10%` |
| **LightGBM Spec Default (`30` features)** | `8.807` | `11.410` | `+0.6635` | `+2.122` | `+17.07%` |
| **LightGBM Tuned Direct (`57` features, `huber alpha=10`, What-If Booster)** | **`8.562`** | `11.301` | `+0.6699` | `+0.425` | **`+19.37%`** |
| **LightGBM Residual (`57` features, vs `projected_state_t30_ewm`)** | `8.640` | `11.339` | `+0.6677` | `+0.621` | `+18.65%` |
| **XGBoost Tuned (`57` features)** | `8.707` | `11.373` | `+0.6657` | `+0.887` | `+18.02%` |
| **CatBoost Tuned (`57` features)** | `8.782` | `11.453` | `+0.6609` | `+1.074` | `+17.31%` |
| **CV-Weighted GBDT Ensemble (`0.3035 LGBM-Dir + 0.6112 LGBM-Res + 0.0853 CatBoost`)** | `8.585` | **`11.284`** | **`+0.6709`** | `+0.601` | `+19.16%` *(RMSE **`+20.31%`**)* |

- **Raw Single-Frame Diagnostic (`CI(t+30m)`):** Evaluating against raw single-frame `y_true_raw_t30` yields **`MAE = 13.051`**, **`RMSE = 16.918`**, **`R² = +0.4680`** for `lgbm_tuned` (`+23.13%` MAE / `+24.80%` RMSE vs raw Naive `16.980 / 22.497`), and **`MAE = 13.070`**, **`RMSE = 16.904`**, **`R² = +0.4689`** for `ensemble_weighted`.
- **Calibrated Proactive `>=75` Gridlock Warning:** Using OOF-calibrated decision threshold (`>= 62.5` Ensemble / `>= 63.0` LGBM Direct), `ensemble_calibrated` achieves **`Gridlock F1 = 0.3812`**, **`Recall = 0.5507`**, **`Precision = 0.2915`**, **`ROC-AUC = 0.9145`**, **`PR-AUC = 0.3250`**, **`3-Tier Accuracy = 78.79%`** (`Macro-F1 = 0.6389`) — outperforming Naive Persistence (`F1 = 0.3558`, `Recall = 0.3480`, `ROC-AUC = 0.8990`, `PR-AUC = 0.2946`, `3-Tier Accuracy = 77.03%`).
- **Regime Performance (`ensemble_weighted`):** Rush-hour ramp-up `R² = +0.6779` (`MAE = 9.251`, `+16.69%` MAE gain vs Naive 30m), Active rain/wet road `R² = +0.6598` (`MAE = 9.500`, `+16.93%` MAE), Active visual rain `R² = +0.6585` (`MAE = 9.918`, `+15.78%` MAE), Open-Meteo `rain_mm > 0` `R² = +0.6589` (`MAE = 9.000`, `+18.82%` MAE), Sunday `MAE = 7.893, R² = +0.6598`, Monday `MAE = 9.274, R² = +0.6513`.
- **Exogenous Future Trip Planner + P80 Peak Risk (`29` features, monotonic rain constraints):** 7-Day LODO CV `l2_mc20_L63` achieves **`R² = +0.6292`**, **`MAE = 9.205`**, **`RMSE = 12.307`** vs `(cam_id, hour, is_weekend)` out-of-day baseline (`R² = +0.5769`, `MAE = 9.777`), weekday 17:00 camera-mean correlation `r = 0.9858` (`MAE = 2.311`), chronological Aug 30–31 holdout `R² = +0.5912` (`MAE = 9.571`), and `residual_spread_on_dry` P80 Peak Risk empirical coverage **`79.79%`** (target `80%`, pinball loss `3.5594`).
