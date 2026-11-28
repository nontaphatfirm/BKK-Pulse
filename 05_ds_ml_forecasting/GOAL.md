# Task 05: Short-Term Spatio-Temporal Traffic Forecasting (`GOAL.md`)

> **Assigned Owners:** สอง ([@theme222](https://github.com/theme222)) & เฟิร์ม ([@nontaphatfirm](https://github.com/nontaphatfirm)) *(Optional Flex Support: นิว [@Pranithi-New](https://github.com/Pranithi-New))*  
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
   - Define the Naive Persistence baseline as `y_naive(t + 30m) = y(t0)`.
   - Evaluate both **LightGBM** and **Naive Persistence** using **MAE**, **RMSE**, and **R2** across (a) the full test set, (b) rush-hour ramp-up transitions, and (c) active rainfall / wet-road periods.
2. **Actionable Early-Warning Alert Tiers (`traffic_alert_level`):**
   - In `data/ml_forecast_predictions.parquet`, include `congestion_t0`, `delta_30m_pred` (`y_pred_lgbm - congestion_t0`), and categorical `traffic_alert_level` based on `y_pred_lgbm`:
     - `"Free Flow (<40)"`: `y_pred_lgbm < 40`
     - `"Moderate (40-74)"`: `40 <= y_pred_lgbm < 75`
     - `"Gridlock Warning (>=75)"`: `y_pred_lgbm >= 75` (triggers proactive 30-minute early warnings in Tab 1).
3. **Interactive What-If Model Serialization (`models/lgbm_congestion_forecaster.txt`):**
   - Save the trained LightGBM Booster (`model.booster_.save_model("models/lgbm_congestion_forecaster.txt")`) so the Streamlit dashboard (Task 06, Tab 3) can execute live interactive **What-If simulations** (allowing users to adjust `rain_mm`, `contrast_std` / visual rain severity, and time-of-day sliders to see real-time 30-minute congestion shifts).
4. **Model Explainability via SHAP (`shap.TreeExplainer`):**
   - Compute SHAP values on the test set to quantify how lag features, time-of-day, API rainfall (`rain_mm`), camera-level visual rain/wet-road severity, and surrounding POIs drive 30-minute congestion forecasts.
   - Export feature-level mean `|SHAP|` importance to `data/ml_shap_importance.parquet`.

---

## 4. Definition of Done Checklist

- [x] Complete assigned camera verifications in [`CAMERA_AUDIT_CHECKLIST.md`](../00_data_cleaning_and_qa/CAMERA_AUDIT_CHECKLIST.md) (Batch 3: **เฟิร์ม**, Batch 4: **สอง**, Batch 5: **นิว**).
- [x] Implement gap-safe lag feature engineering (`wall-clock merge_asof`, causal **Forward 30-Min Window Congestion State** `mean(t+10m, t+20m, t+30m)` target, within-day time rolling windows, `-24h`/`-23h30m` same-time-yesterday & 30m-window lags with `d+1` masking inside LODO CV, leave-self-out spatial graph features, and causal real-time regime adaptation `city_ewm_60m`, `cam_ewm60_anomaly`, `city_anomaly_ewm60m`, `cam_day_so_far_anomaly`, `projected_state_t30_ewm`) under **Option A** (all `13` retrospective human-labeled weather features removed; strictly real-time Open-Meteo `rain_mm` + live optical telemetry `brightness_mean`/`contrast_std`/`glare_ratio`), and verify zero cross-day or cross-outage leakage on `55,274` complete 3-frame window rows (`--sample` 5-camera pilot verified).
- [x] Train & tune **LightGBM Direct**, **LightGBM Residual** (vs `projected_state_t30_ewm`), **CatBoost**, and **XGBoost** (`138` real-time deployable features, monotonic `+1` rain constraints on `rain_mm*` and `api_rain_x_flood_prior`) via 5-Fold Leave-One-Day-Out CV (`2026-08-25..29`) with leak-free out-of-day historical profiles and SLSQP OOF CV ensemble weights, calibrate OOF Gridlock thresholds (`>=62.5` Ensemble / `>=63.0` LGBM), benchmark against Naive Persistence on held-out Test (`2026-08-30..31`: `ensemble_weighted` `R²=0.6709`, `MAE=8.59`, `RMSE=11.28`), and save `models/lgbm_congestion_forecaster.txt`, `models/lgbm_feature_schema.json`, plus exogenous **Future Planner** (`models/lgbm_future_planner.txt`, `_p80.txt`, `_schema.json`).
- [x] Export `data/ml_forecast_predictions.parquet`, `data/ml_model_metrics.json`, `data/ml_future_planner_oof.parquet`, `data/ml_future_planner_metrics.json`, and `data/ml_shap_importance.parquet` (exact TreeSHAP across the `138` real-time features, `max_additivity_err=3.41e-13`).

---

## 5. Verified Production Benchmark Summary (`V2.1`, Held-Out Test `2026-08-30..31`, `n=16,425`)

- **Option A Real-Time Feature Discipline & Target:** All `13` retrospective human-labeled rain/wet-road columns from Module `04` are removed from forecasting inputs so both `t+30m` nowcasting (`138` features) and the Future Planner (`29` exogenous features) are strictly deployable in real time, with `+1` monotonic rain constraints guaranteeing storm sweeps never lower predicted congestion. Target is causal **Forward 30-Min Window Congestion State** `mean(CI(t+10m), CI(t+20m), CI(t+30m))` computed with train-only (`<= 2026-08-29`) P99 normalization and uniform `truck=1.5` PCU.

| Model | MAE | RMSE | R² | Bias | MAE Gain vs Naive 30m |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Naive Raw Snapshot (`CI(t0)`)** | `13.966` | `18.363` | `+0.0612` | `-0.056` | `-30.27%` |
| **Naive Persistence (`trailing 30m state(t0)`)** | `10.721` | `14.221` | `+0.4369` | `-0.139` | `0.00%` |
| **Historical Average (`cam x bin10`)** | `11.880` | `15.088` | `+0.3662` | `+5.178` | `-10.82%` |
| **Ridge Spatio-Temporal (`L2`)** | `8.906` | `11.604` | `+0.6251` | `+0.557` | `+16.92%` |
| **LightGBM Spec Default (`33` features)** | `8.852` | `11.387` | `+0.6390` | `+2.046` | `+17.43%` |
| **LightGBM Tuned Direct (`138` features, L2 `regression`, What-If Booster)** | **`8.642`** | **`11.253`** | **`+0.6474`** | `+0.695` | **`+19.39%`** |
| **LightGBM Residual (`138` features, vs `projected_state_t30_ewm`)** | `8.663` | `11.288` | `+0.6452` | `+0.626` | `+19.19%` |
| **CatBoost Tuned (`138` features)** | `8.768` | `11.376` | `+0.6397` | `+0.932` | `+18.21%` |
| **XGBoost Tuned (`138` features)** | `8.675` | `11.295` | `+0.6448` | `+0.639` | `+19.08%` |
| **CV-Weighted GBDT Ensemble (`0.1598 LGBM-Dir + 0.6100 LGBM-Res + 0.2302 CatBoost`)** | **`8.642`** | **`11.251`** | **`+0.6476`** | `+0.707` | **`+19.39%`** *(RMSE `+20.89%`)* |

- **Raw Single-Frame Diagnostic (`CI(t+30m)`):** Evaluating against raw single-frame `y_true_raw_t30` yields **`MAE = 13.232`**, **`RMSE = 17.033`**, **`R² = +0.4378`** for `lgbm_tuned` (`+23.05%` MAE / `+25.35%` RMSE vs raw Naive `17.196 / 22.817`), and **`MAE = 13.243`**, **`RMSE = 17.051`**, **`R² = +0.4366`** for `ensemble_weighted`.
- **Calibrated Proactive `>=75` Gridlock Warning:** Using OOF-calibrated decision threshold (`>= 65.5` Ensemble / `>= 65.0` LGBM Direct), `ensemble_calibrated` achieves **`Gridlock F1 = 0.3280`**, **`Recall = 0.3359`**, **`Precision = 0.3205`**, **`ROC-AUC = 0.9136`**, **`PR-AUC = 0.2698`**, **`3-Tier Accuracy = 80.65%`** (`Macro-F1 = 0.6322`) — outperforming Naive Persistence (`F1 = 0.2940`, `Recall = 0.2955`, `ROC-AUC = 0.8874`, `PR-AUC = 0.2186`, `3-Tier Accuracy = 76.91%`).
- **Regime Performance (`ensemble_weighted`):** Rush-hour ramp-up `R² = +0.6549` (`MAE = 9.218`, `+17.53%` MAE gain vs Naive 30m), Active rain/wet road `R² = +0.6399` (`MAE = 9.209`, `+18.40%` MAE), Active visual rain `R² = +0.6390` (`MAE = 9.603`, `+18.10%` MAE), Open-Meteo `rain_mm > 0` `R² = +0.6360` (`+19.46%` MAE), Sunday `MAE = 7.983, R² = +0.6231`, Monday `MAE = 9.297, R² = +0.6328`.
- **Exogenous Future Trip Planner + P80 Peak Risk (`29` features, monotonic rain constraints):** 7-Day LODO CV `l2_mc20_L63` achieves **`R² = +0.6050`**, **`MAE = 9.301`**, **`RMSE = 12.377`** vs `(cam_id, hour, is_weekend)` out-of-day baseline (`R² = +0.5474`, `MAE = 9.879`), weekday 17:00 camera-mean correlation `r = 0.9824` (`MAE = 2.551`), chronological Aug 30–31 holdout `R² = +0.5703` (`MAE = 9.535`), and `residual_spread_on_dry` P80 Peak Risk empirical coverage **`79.75%`** (target `80%`, pinball loss `3.6058`).
