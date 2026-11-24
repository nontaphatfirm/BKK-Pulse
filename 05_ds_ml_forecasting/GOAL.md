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
- [x] Implement gap-safe lag feature engineering (`wall-clock merge_asof`, causal **Forward 30-Min Window Congestion State** `mean(t+10m, t+20m, t+30m)` target, within-day time rolling windows, `-24h`/`-23h30m` same-time-yesterday & 30m-window lags, leave-self-out spatial graph features, and causal real-time regime adaptation `city_ewm_60m`, `cam_ewm60_anomaly`, `city_anomaly_ewm60m`, `cam_day_so_far_anomaly`, `projected_state_t30_ewm`) while removing 6 spurious 5-day regional weather proxies, and verify zero cross-day or cross-outage leakage on `55,274` complete 3-frame window rows (plus `--sample` 5-camera pilot check).
- [x] Select `74` high-SNR features via 5-Fold LODO CV gain pruning (`151 -> 74`), train & tune **LightGBM Direct** (Huber `alpha=10.0`), **LightGBM Residual** (vs `projected_state_t30_ewm`), **CatBoost**, and **XGBoost** via 5-Fold Leave-One-Day-Out CV (`2026-08-25..29`) with leak-free out-of-day historical profiles and SLSQP OOF CV ensemble weights (`0.176 LGBM-Dir + 0.567 LGBM-Res + 0.257 CatBoost`), benchmark against Naive Persistence on held-out Test (`2026-08-30..31`), and save `models/lgbm_congestion_forecaster.txt` & `models/lgbm_feature_schema.json`.
- [x] Export `data/ml_forecast_predictions.parquet`, `data/ml_model_metrics.json`, and `data/ml_shap_importance.parquet` (exact TreeSHAP across the `74` features).

---

## 5. Verified Production Benchmark Summary (`V2.1`, Held-Out Test `2026-08-30..31`, `n=16,425`)

- **Target Definition:** Strictly causal **Forward 30-Min Window Congestion State** `mean(CI(t+10m), CI(t+20m), CI(t+30m))` across all 3 valid future frames (eliminating single-snapshot traffic-signal phase jitter while preserving zero overlap with features `<= t0`), trained on canonical PR #14 Task 04 outputs (`analytics_traffic_metrics.parquet`, `PCU_WEIGHT_TRUCK=1.5`, smooth visibility weights, zero artificial `18:00` twilight spike).
- **Note on Variance Shift vs Pre-PR #14 Data:** Fixing Task 04's artificial `18:00` twilight spike and `+15.23` binary visibility step-jump reduced held-out `Var(y_test)` by **`-33%`** (`586 -> 392.65`), so raw `R²` shifted mechanically (`0.6685 -> 0.5776`) even as real prediction error dropped markedly (`RMSE 13.935 -> 12.878`, `MAE 10.879 -> 10.082`) and `R²` gain over Naive Persistence *increased* (`+0.1981 -> +0.2332`).

| Model | MAE | RMSE | R² | Bias | MAE Gain vs Naive 30m |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Naive Raw Snapshot (`CI(t0)`)** | `15.991` | `20.699` | `-0.0913` | `-0.140` | `-29.9%` |
| **Naive Persistence (`trailing 30m state(t0)`)** | `12.315` | `16.044` | `+0.3444` | `-0.240` | `0.0%` |
| **Historical Average (`cam x bin10`)** | `13.584` | `16.954` | `+0.2679` | `+5.818` | `-10.3%` |
| **Ridge Spatio-Temporal (`L2`)** | `10.366` | `13.186` | `+0.5571` | `+1.133` | `+15.8%` |
| **LightGBM Spec Default (`36` features)** | `10.833` | `13.630` | `+0.5268` | `+3.631` | `+12.0%` |
| **LightGBM Tuned Direct (`74` features, Huber `alpha=10`, What-If Booster)** | **`10.102`** | **`12.898`** | **`+0.5763`** | `+0.821` | **`+18.0%`** |
| **LightGBM Residual (`74` features, vs `projected_state_t30_ewm`)** | `10.123` | `12.974` | `+0.5713` | `+0.574` | `+17.8%` |
| **CatBoost Tuned (`74` features)** | `10.212` | `12.944` | `+0.5733` | `+1.290` | `+17.1%` |
| **XGBoost Tuned (`74` features)** | `10.258` | `13.021` | `+0.5682` | `+1.301` | `+16.7%` |
| **CV-Weighted GBDT Ensemble (`0.176 LGBM-Dir + 0.567 LGBM-Res + 0.257 CatBoost`)** | **`10.082`** | **`12.878`** | **`+0.5776`** | `+0.801` | **`+18.1%`** *(RMSE `+19.7%`)* |

- **Raw Single-Frame Diagnostic (`CI(t+30m)`):** Evaluating against raw single-frame `y_true_raw_t30` improves to **`MAE = 15.380`**, **`RMSE = 19.350`**, **`R² = +0.3655`** for `ensemble_weighted` (`+21.92%` MAE / `+24.51%` RMSE vs raw Naive `19.697 / 25.632`), and **`MAE = 15.384`**, **`RMSE = 19.363`**, **`R² = +0.3646`** for `lgbm_tuned`.
- **Proactive `>=75` Gridlock Warning:** `ensemble_weighted` achieves **`ROC-AUC = 0.8856`**, **`Precision = 0.6531`**, **`3-Tier Accuracy = 72.81%`** (`lgbm_tuned`: `ROC-AUC = 0.8831`, `Precision = 0.6557`, `3-Tier Accuracy = 72.85%` vs Naive `Precision = 0.4356`, `ROC-AUC = 0.8506`, `3-Tier Accuracy = 67.91%`).
- **Regime Performance (`ensemble_weighted`):** Rush-hour ramp-up `R² = +0.5967` (`MAE = 10.35`, `+17.4%` MAE gain vs Naive 30m), Active rain/wet road `R² = +0.5464` (`+19.2%` MAE), Active visual rain `R² = +0.5009` (`+20.5%` RMSE gain vs Naive `R² = +0.2108`), Sunday `MAE = 9.71, R² = +0.5770, bias = +1.12`, Monday `MAE = 10.45, R² = +0.5467, bias = +0.49`.
