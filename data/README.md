# Shared Canonical Data Directory (`data/`)

This directory stores the intermediate and production `.parquet` and `.json` artifacts exchanged across modules `01` through `06`. All files placed here conform to the schemas defined in [`DATA_CONTRACT.md`](../DATA_CONTRACT.md).

---

## Artifact Catalog & Ownership

### 1. Phase 0 Baseline Artifacts (Located in [`Dataset_Clean_V1/`](../Dataset_Clean_V1/README.md))
- [`Dataset_Clean_V1/cctv_info_cleaned.parquet`](../Dataset_Clean_V1/cctv_info_cleaned.parquet) -- Canonical Table 1: Cleaned & enriched metadata for all 100 cameras (`100 x 26`).
- [`Dataset_Clean_V1/image_quality_manifest.parquet`](../Dataset_Clean_V1/image_quality_manifest.parquet) -- Canonical Table 2: Quality gate status and optical metrics for all 61,319 frames (`61,319 x 36`).

### 2. Phase 1 & Production Module Artifacts (Stored in `data/` & `models/`)

| File Path | Producer Module | Status | Description |
| :--- | :---: | :---: | :--- |
| `data/weather_air_poi.parquet` | `01_scraping_apis` | `Ready` | Hourly Open-Meteo weather, air quality (`PM2.5`, `NO2`, `CO`), and 500m OSM POI counts (`16,800 x 14`, `V2.1`) |
| `data/traffy_complaints_near_cctv.parquet` | `02_scraping_traffy_playwright` | `Ready (Gitignored)` | Incident-level BMA Traffy Fondue reports matched within 1 km (`70,886` rows on `V2.1`, reproducible offline via `--combine-cache`) |
| `data/traffy_complaints_dashboard_week.parquet` | `02_scraping_traffy_playwright` | `Ready` | Committed extract for the Live map: Traffy reports filed 25–31 Aug 2026 within 1.5 km of a camera (`3,251` rows; same API and `category_map.json` buckets as the full export). Used automatically when the gitignored full file is absent |
| `data/traffy_camera_counts.parquet` | `02_scraping_traffy_playwright` | `Ready` | Per-camera 6-month lifetime and 7-day Traffy complaint totals (`100 x 7`, structural flood baseline for Tasks `04`/`05`/`06`) |
| `data/traffy_provenance.json` | `02_scraping_traffy_playwright` | `Ready` | Crawl completeness (`190` pages, `complete: true`) and SHA-256 provenance manifest validated by `run_pipeline.py --check-contract` |
| `data/external_weather_poi.parquet` | `01` & `02` | `Ready` | **Canonical Table 4:** Merged hourly weather, air quality, OSM POIs, and trailing 7-day as-of Traffy counts (`16,800 x 17`, `V2.1`) |
| `data/vehicle_counts_sample.parquet` | `03_cv_yolo_pipeline` | `Ready` | **Priority 1 Pilot Table:** 5-camera subset (`2,929` rows) for rapid DS/BI prototyping & fallback |
| `data/vehicle_counts.parquet` | `03_cv_yolo_pipeline` | `Ready` | **Canonical Table 3:** Full `60,029`-frame vehicle counts, PCU (`truck=1.5`), and ROI-bounded occupancy ratios (`V2.1`) |
| `data/camera_rois.json` | `03_cv_yolo_pipeline` | `Ready` | Manually reviewed active Road ROI polygons across all `100` cameras (`camera_rois.auto_v3_backup.json` holds pre-edit auto snapshot) |
| `data/median_backgrounds/<cam_id>_bg*.jpg` | `03_cv_yolo_pipeline` | `Ready` | `200` day (`_bg.jpg`) and night (`_bg_night.jpg`) clean-road median background plates across all 100 cameras |
| `data/analytics_traffic_metrics.parquet` | `04_ds_traffic_analytics` | `Ready` | **Table 5:** Frame-level adaptive composite density, `low_visibility_flag`, human-verified CV weather states (`visual_rain_flag`, `wet_road_flag`, `rain_severity_score` from `699/699` camera-days), and train-fit `P99` `congestion_index` & `congestion_index_smooth` (`0-100`, `60,029 x 10`) |
| `data/corridor_camera_order.parquet` | `04_ds_traffic_analytics` | `Ready` | Ordered camera sequence along each arterial corridor for shockwave visualization |
| `data/corridor_spacetime_heatmap.parquet` | `04_ds_traffic_analytics` | `Ready` | Corridor space-time congestion matrix (`X`: Time, `Y`: Ordered Cameras, `Color`: Congestion Index) |
| `data/macro_directional_flow.parquet` | `04_ds_traffic_analytics` | `Ready` | Macro directional comparison (`23` Inbound vs. `18` Outbound cameras across the week) |
| `data/footbridge_tidal_flow.parquet` | `04_ds_traffic_analytics` | `Ready` | **Table 6:** 6-footbridge-pair Tidal Imbalance metrics & congestion-gated Reversible Lane recommendations (`3,600 x 19`) |
| `data/rain_resilience_ranking.parquet` | `04_ds_traffic_analytics` | `Ready` | **Table 7:** Weekend-controlled dry baselines, censoring-aware Kaplan-Meier recovery durations (`tau_recovery_min`), and BH-FDR significance (`100 x 25`) |
| `data/camera_clusters_pca.parquet` | `04_ds_traffic_analytics` | `Ready` | **Table 8:** `StandardScaler` K-Means (`k=4`) camera behavioral archetypes, 3D PCA coordinates, and 500m POI profiles (`100 x 25`) |
| `data/ml_forecast_predictions.parquet` | `05_ds_ml_forecasting` | `Ready` | **Table 9:** Held-out test-set (`Aug 30–31`) 30-min ahead predictions (`y_true`, `y_pred_lgbm`, `y_pred_ensemble`, `y_pred_naive`, `delta_30m_pred`, `traffic_alert_level`, `16,425 x 31`) |
| `data/ml_model_metrics.json` | `05_ds_ml_forecasting` | `Ready` | Evaluation scorecard (`MAE`, `RMSE`, `R2`), regime slices, ablation study, and pruning benchmarks |
| `data/ml_shap_importance.parquet` | `05_ds_ml_forecasting` | `Ready` | **Table 10:** Exact TreeSHAP global feature importance across the `57` CV-pruned features (`57 x 8`) |
| `data/ml_future_planner_oof.parquet` | `05_ds_ml_forecasting` | `Ready` | **Table 11:** 7-Day LODO out-of-fold Future Planner predictions (`oof_pred_ci`, `oof_pred_p80`, `oof_pred_dry_ci`, `oof_pred_dry_p80`, `60,029 x 11`) |
| `data/ml_future_planner_metrics.json` | `05_ds_ml_forecasting` | `Ready` | Future Planner (`29` exogenous features) LODO CV & holdout evaluation metrics (`R2`, `MAE`, `P80` coverage) |
| `data/corridor_road_geometry.json` | `06_bi_dashboard` | `Ready` | Road-snapped polyline coordinates for rendering arterial corridors on the dashboard map |
| `models/lgbm_congestion_forecaster.txt` & `lgbm_feature_schema.json` | `05_ds_ml_forecasting` | `Ready` | Serialized Option A real-time `t+30m` LightGBM model & `57`-feature schema powering Tab 3 interactive What-If simulations |
| `models/lgbm_future_planner*.txt` & `lgbm_future_planner_schema.json` | `05_ds_ml_forecasting` | `Ready` | Serialized monotonic-rain Future Planner Expected CI & P80 Peak Risk LightGBM models + `29`-feature schema powering the Trip Planner |

> [!NOTE]
> Compact 5-camera pilot subsets (`*_sample.parquet` for `analytics_traffic_metrics`, `corridor_spacetime_heatmap`, `footbridge_tidal_flow`, `macro_directional_flow`, `rain_resilience_ranking`, `camera_clusters_pca`, and `vehicle_counts`) are also stored in `data/` as lightweight fallback/testing fixtures.
