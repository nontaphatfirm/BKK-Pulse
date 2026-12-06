# Task 06: Interactive BI Dashboard & Urban Intelligence Command Center (`GOAL.md`)

> **Assigned Owner:** Chawin Sinman ([@moaqilo](https://github.com/moaqilo)) *(Flex Support: Pranithi Tungmunkij [@Pranithi-New](https://github.com/Pranithi-New))*  
> **Role:** Business Intelligence Dashboard (Streamlit) & Data Storytelling  
> **Source Directory:** [`src/`](src/README.md)  
> **Ready Inputs on `main` (`V2.1` / `V2.2`):**  
> - [`Dataset_Clean_V1/cctv_info_cleaned.parquet`](../Dataset_Clean_V1/cctv_info_cleaned.parquet), [`image_quality_manifest.parquet`](../Dataset_Clean_V1/image_quality_manifest.parquet), [`cleaning_summary.json`](../Dataset_Clean_V1/cleaning_summary.json)  
> - `data/vehicle_counts.parquet` (`60,029` rows) & `data/vehicle_counts_sample.parquet` (`2,929` rows)  
> - `data/external_weather_poi.parquet` (`16,800` rows), `data/traffy_camera_counts.parquet` (`100` rows), & `data/traffy_complaints_dashboard_week.parquet` (`3,251` target-week incidents)  
> - `data/camera_rois.json` (`100` ROIs), `data/median_backgrounds/` (`200` day/night plates), & `data/corridor_road_geometry.json`  
> - `data/analytics_traffic_metrics.parquet`, `data/corridor_camera_order.parquet`, `data/corridor_spacetime_heatmap.parquet`, `data/macro_directional_flow.parquet`, `data/footbridge_tidal_flow.parquet`, `data/rain_resilience_ranking.parquet`, `data/camera_clusters_pca.parquet`  
> - `data/ml_forecast_predictions.parquet`, `data/ml_model_metrics.json`, `data/ml_shap_importance.parquet`, `data/ml_future_planner_oof.parquet`, `data/ml_future_planner_metrics.json`  
> - `models/lgbm_congestion_forecaster.txt`, `models/lgbm_feature_schema.json`, `models/lgbm_future_planner.txt`, `models/lgbm_future_planner_p80.txt`, `models/lgbm_future_planner_schema.json`  
> - `data/traffy_complaints_near_cctv.parquet` *(`70,886` rows; gitignored/Drive archive, reproducible via `fetch_traffy_geojson.py --combine-cache`; falls back automatically to `traffy_complaints_dashboard_week.parquet`)*

---

## 1. Objective

This module delivers the **4-Group / 9-Page Bilingual (`EN / ไทย`) Streamlit Interactive BI Dashboard (`BKK-Pulse Command Center`)** configured with custom dark theming ([`.streamlit/config.toml`](../.streamlit/config.toml)).

> [!TIP]
> **Option A Data Guardrails & Resilient Loading:**  
> `data_loader.py` reads the full `V2.1`/`V2.2` production tables (`60,029` frames across `100` cameras) with automatic fallback to `*_sample.parquet` and graceful handling when gitignored raw/annotated CCTV image directories are absent (e.g., on Streamlit Community Cloud).  
> Live 30-minute forecasts stay strictly gated to held-out dates (`2026-08-30`–`31`), and What-If simulations rely exclusively on real-time API precipitation (`rain_mm`) and optical telemetry (`brightness_mean`, `contrast_std`, `glare_ratio`) rather than offline human-verified rain labels.

---

## 2. Four-Group / Nine-Page Architecture

### Group 1 — Traffic (`tab1_live_pulse_map.py`)
1. **Live map (`live`):**
   - Top KPI ribbon & **Proactive 30-Minute Gridlock Early Warning Feed** (cameras predicted to cross `>= 75` next-30m average congestion on held-out dates).
   - Interactive geospatial map (`Lat/Lon` colored by congestion tier: Free Flow `<40`, Moderate `40–64`, Heavy `65–74`, Gridlock `75+`), with optional overlays for **500m OSM POIs**, **Traffy Fondue flood/traffic hotspots**, **corridor geometry**, and camera optical/weather flags.
   - **Camera Drill-Down Drawer:** Displays bilingual metadata (`location_en`, `location_th`, `district`, `corridor`, `direction`), CCTV snapshot vs. clean **Median Background plate** (with V2.1 banner crop via `load_display_frame_image`), and time-series actuals vs. **Next-30m Average Ensemble forecast**.
2. **Trip planner (`trip`):**
   - Powered by the monotonic-rain **Future Planner** (`lgbm_future_planner.txt` + `lgbm_future_planner_p80.txt`) and 7-Day LODO OOF archive (`ml_future_planner_oof.parquet`), allowing origin-to-destination route risk inspection and departure time comparison under dry vs. rainy conditions.

---

### Group 2 — Main roads (`tab2_corridor_and_tidal.py`)
3. **Rush hours (`corridors`):**
   - Interactive corridor selector rendering **Corridor Space-Time Heatmaps** (`X`: Time `06:00-21:00`, `Y`: Ordered Cameras along Corridor, `Color`: `congestion_index`) and road-snapped corridor maps to visualize shockwave propagation.
4. **In & out of town (`tidal`):**
   - Macro directional flow curve comparing **`23 Inbound`** vs. **`18 Outbound`** cameras across the week *(`V2.1` counts after excluding `59 "None"` cameras — filtered dynamically via `direction.isin(["Inbound", "Outbound"])`)*.
   - Micro spotlight on the **6 Bidirectional Footbridge Pairs (`footbridge_bidirectional`)** (`136/137`, `178/179`, `126/127`, `224/225`, `176/177`, `1132/1078`), displaying **Tidal Imbalance Index**, congestion-gated **Reversible Lane** time windows (`abs(tidal_imbalance) > 0.40` & `max_cong >= 40`), and a downloadable **BMA Reversible Lane Schedule (`.csv`)**.
5. **Road types (`road-types`):**
   - Interactive 2D/3D PCA scatter plot and cluster profile **Radar Chart** comparing the `4` K-Means (`k=4`) behavioral road archetypes against surrounding 500m OSM POI densities.

---

### Group 3 — Rain & AI (`tab3_weather_and_ml.py`)
6. **Rain what-if (`what-if`):**
   - **Interactive LightGBM What-If Scenario Simulator (`models/lgbm_congestion_forecaster.txt`):** Allows planners to select any camera and adjust **Rainfall Intensity (`rain_mm`)**, **Optical Visibility / Glare (`contrast_std`, `glare_ratio`, `brightness_mean`)**, and **Time of Day** to simulate the **next-30-minute average congestion forecast (`mean(t+10m..t+30m)`)** relative to dry baseline conditions.
7. **Rain & air risk (`risk`):**
   - Event timelines comparing dry baseline (`mu_dry`) vs. active storm/wet-road windows (`visual_rain_flag`, `wet_road_flag`, `rain_severity_score` from human-verified `699/699` camera-days), ranked **Top 10 Rain-Vulnerable Intersections** with Kaplan-Meier recovery duration (`tau_recovery_min`) and nearby Traffy flood counts, plus hourly heavy-vehicle (`bus + truck`) vs. regional `NO2`/`PM2.5` air quality comparison.
8. **Model accuracy (`accuracy`):**
   - Evaluation scorecard comparing **LightGBM / 4-Model Ensemble vs. Naive Persistence Baseline** (`MAE`, `RMSE`, `R2` overall, rush-hour, and rain slices), Future Planner LODO CV + P80 coverage metrics, and interactive **TreeSHAP Feature Importance** charts across the `57` CV-pruned features.

---

### Group 4 — Network (`tab4_network_health.py`)
9. **Camera health (`cameras`):**
   - **Network Quality Gate KPIs (`61,319` Total Inspected Frames — `V2.1` Final Lock):**
     - Valid Operational Frames (`valid`): **`60,029` (`97.90%`)** *(`0` remaining `quality_warning` frames across all 100 cameras)*
     - Frozen Stream Buffers (`frozen`): **`553` (`0.90%`)**
     - Blank White Sensor Drops (`white_error`): **`504` (`0.82%`)**
     - Peer QA Manual Exclusions (`manual_excluded`): **`181` (`0.30%`)**
     - RTSP Pipeline Crashes (`no_signal_error` Rainbow): **`33` (`0.05%`)**
     - Codec / YUV Corruptions (`corrupt_color` -- 11 Gray P-Frame, 8 Green Screen): **`19` (`0.03%`)**
   - **System-Wide Outage Timeline:** Hourly heatmap highlighting the **August 27, 2026 (`06:00-08:50`) central acquisition blackout** across all 100 cameras.
   - **Priority Maintenance Dispatch Table & Exportable Ticket List:** Ranks faulty cameras (`150`, `206`, `938`, `939`, `500`, `395`, `432`, `1804`), breaks down **IP Subnet (`ip_subnet`) failure rates**, and provides a one-click **"Download BMA Maintenance Dispatch Ticket (`.csv`)"** export.

---

## 3. Definition of Done Checklist

- [x] Complete Batch 6 camera verification (16 cameras) in [`CAMERA_AUDIT_CHECKLIST.md`](../00_data_cleaning_and_qa/CAMERA_AUDIT_CHECKLIST.md).
- [x] Build the Streamlit multi-tab application shell, **Network Health Audit**, and **Live Map + Camera Inspector** against `V2.1` `Dataset_Clean_V1/`, `data/vehicle_counts.parquet`, and `data/external_weather_poi.parquet`.
- [x] Implement `data_loader.py` with cached Parquet loaders (`@st.cache_data`), automatic fallback to `*_sample.parquet`, and missing-image cloud safety.
- [x] Integrate all Task `04`–`05` analytical & ML artifacts (`analytics_traffic_metrics`, `footbridge_tidal_flow`, `rain_resilience_ranking`, `camera_clusters_pca`, `ml_forecast_predictions`, `ml_shap_importance`, `ml_future_planner_oof`, and LightGBM models) across all 4 groups / 9 pages with full `EN / ไทย` localization.
