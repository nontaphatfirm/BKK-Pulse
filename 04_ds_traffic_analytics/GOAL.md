# Task 04: Spatio-Temporal Traffic Analytics, Weather Resilience & Road Clustering (`GOAL.md`)

> **Assigned Owner:** Sira Tongsima ([@theme222](https://github.com/theme222)) *(Optional Flex Support: Pranithi Tungmunkij [@Pranithi-New](https://github.com/Pranithi-New))*  
> **Role:** Data Science -- Traffic Engineering Analytics & Unsupervised Learning  
> **Source Directory:** [`src/`](src/README.md)  
> **Input Tables & Images:**  
> - [`Dataset_Clean_V1/cctv_info_cleaned.parquet`](../Dataset_Clean_V1/cctv_info_cleaned.parquet) *(`Ready` — `100` cams, `V2.1`)*  
> - [`Dataset_Clean_V1/image_quality_manifest.parquet`](../Dataset_Clean_V1/image_quality_manifest.parquet) *(`Ready` — `61,319` rows, `60,029` valid)*  
> - `Dataset_Clean_V1/cctv_images/` *(optional direct input if CV rain/wet-road extraction runs in Task 04)*  
> - `data/vehicle_counts.parquet` *(`Ready` — Full Table 3 from Task 03, `60,029` rows; `data/vehicle_counts_sample.parquet` `2,929` rows also available)*  
> - `data/external_weather_poi.parquet` *(`Ready` — Full Table 4 from Tasks 01 & 02, `16,800` rows)*  
> - `data/traffy_camera_counts.parquet` *(`Ready` — 6-month per-camera Traffy structural flood baseline)*  
> - `data/camera_rois.json` & `data/median_backgrounds/` *(`Ready` — `100` reviewed ROIs & `200` day/night background plates)*  
> **Primary Output Artifacts (Consumed by Tasks 05 & 06):**  
> 1. `data/analytics_traffic_metrics.parquet` *(frame-level normalized `congestion_index` 0-100, `low_visibility_flag`, `visual_rain_flag`, `wet_road_flag`, and `rain_severity_score`)*  
> 2. `data/footbridge_tidal_flow.parquet` *(micro 6-footbridge-pair tidal imbalance metrics, plus `data/macro_directional_flow.parquet` for 41 directional cameras)*  
> 3. `data/rain_resilience_ranking.parquet` *(pre/during/post-rain congestion deltas & recovery durations in minutes)*  
> 4. `data/camera_clusters_pca.parquet` *(K-Means `k=4` behavioral archetypes, 3D PCA coordinates & cluster profiles)*

---

## 1. Objective & Analytical Scope

This module translates raw Computer Vision detections, cleaned CCTV imagery, and urban context variables into **four Data Science & Traffic Engineering deliverables**:

1. **Per-Camera Train-Fit P99 Normalized Congestion Index (0-100, V2.2):** Eliminates camera mounting height and focal-length bias -- while adapting to low-visibility glare/rain and perspective distortion -- so all 100 intersections can be compared on a unified, leak-free congestion scale.
2. **Corridor Space-Time Heatmaps & Tidal Flow Analysis:** Visualizes congestion waves along Bangkok's major arterial corridors (`corridor_spacetime_heatmap.parquet`) and evaluates directional asymmetry (`Inbound` vs. `Outbound`) to recommend **Reversible Lane (Contraflow)** operations.
3. **Human-Verified CCTV Rain & Wet-Road Ground Truth (`699/699` Camera-Days) & Recovery Analysis:** Expands human-audited rain/wet-road intervals (`range_labels.json`) alongside coarse meteorological grids (`Open-Meteo`) so downstream analyses can separate active storms from post-rain wet/flooded road slowdowns, track localized rain events, and rank censoring-aware Kaplan-Meier recovery times *(retained strictly in Module `04` per Option A)*.
4. **Unsupervised Urban Traffic Archetype Clustering (K-Means + 3D PCA):** Groups the 100 cameras into **4 distinct behavioral archetypes** and correlates cluster membership with surrounding 500m land-use POIs.

---

## 2. Technical Specifications & Formulations

### Module 2.1: Standardized PCU, Adaptive Low-Light/Glare Density & Per-Camera Train-Fit P99 Congestion Index (`V2.2`)

1. **Passenger Car Unit (`pcu_score`):**

   ```text
   PCU[i, t] = 1.0 * Car[i, t] + 0.33 * Motorcycle[i, t] + 2.5 * Bus[i, t] + 1.5 * Truck[i, t]
   ```

   *(Matches uniform `PCU_WEIGHT_TRUCK = 1.5` in `data/vehicle_counts.parquet`.)*

2. **Optical Low-Visibility & Glare Detection (`low_visibility_flag`):**  
   Strictly optical (no `hour >= 18` step jump) — triggered by low brightness (`brightness_mean < 60.0`), nighttime headlight bloom (`glare_ratio > 0.05`), or rain haze (`contrast_std < 30.0`):

   ```python
   low_visibility_flag = (
       (df["brightness_mean"] < 60.0)
       | (df["glare_ratio"] > 0.05)
       | (df["contrast_std"] < 30.0)
   )
   ```

3. **Perspective Debiasing, Vehicle-Gated FG Rescue & Adaptive Composite Density (`composite_density`):**  
   Normalize `rho_bbox`, `pcu_score`, and `rho_fg` per camera using **train-only (`<= 2026-08-29`) capacity-floored `P99`** (`OCC >= 0.38`, `PCU >= 20.0`, `FG >= 0.32`), clamp near-camera bbox perspective (`bbox_eff = min(bbox_norm, pcu_norm + 0.22)` -> `s_yolo = 0.65*pcu_norm + 0.35*bbox_eff`), and apply causal vehicle-gated nonlinear `fg_norm` rescue (`0.94/0.06` clear vs. `0.84/0.16` low-vis, forcing `veh == 0` strictly to `0.00`).

4. **Per-Camera Train-Fit P99 Normalization (`congestion_index` in 0-100 & `congestion_index_smooth`):**  
   Normalize each camera's `composite_density` against its own train-fit (`<= 2026-08-29`) `P99` floored at `0.88`, plus a causal 30-minute rolling mean `congestion_index_smooth`:

   ```text
   congestion_index[i, t] = clip((composite_density[i, t] / max(P99_train(composite_density[i]), 0.88)) * 100.0, 0.0, 100.0)
   ```

Export `pcu_score`, `composite_density`, `congestion_index`, `low_visibility_flag`, `visual_rain_flag`, `wet_road_flag`, and `rain_severity_score` to `data/analytics_traffic_metrics.parquet`.

---

### Module 2.2: Corridor Shockwaves & Bidirectional Tidal Flow Analysis

1. **Corridor Space-Time Heatmaps:**
   - Order cameras geographically along major corridors defined in `cctv_info_cleaned.parquet` (e.g., `Ratchadaphisek` ordered South-to-North: Rama 9 `1815` -> Thiam Ruam Mit `112` -> Huai Khwang `215` -> Sutthisan `118/119` -> Lat Phrao `123/125` -> Criminal Court `224/225`).
   - Construct space-time matrices (`X`: 10-min intervals `06:00-21:00`; `Y`: ordered corridor cameras; `Value`: `congestion_index`) to reveal backward-propagating traffic shockwaves.
2. **Macro Directional Flow (41 Directional Cameras in `V2.1`):**
   - Compare aggregate hourly profiles of all **23 `Inbound`** vs. **18 `Outbound`** directional cameras across weekdays vs. weekends *(excluding the `59` multi-directional/`"None"` cameras; always filter `direction.isin(["Inbound", "Outbound"])` dynamically rather than hardcoding counts)*.
3. **Micro Spotlight on the 6 True Bidirectional Footbridge Pairs (`footbridge_bidirectional`):**
   - Analyze the 6 opposite-facing footbridge camera pairs:
     1. `FB_01_LatPhrao_BigC` (`137` Inbound vs. `136` Outbound -- Big C Extra Lat Phrao)
     2. `FB_02_Phyathai2` (`178` Inbound vs. `179` Outbound -- Phyathai 2 Hospital, Phahon Yothin)
     3. `FB_03_Ratchada30` (`126` Inbound vs. `127` Outbound -- Soi Ratchadaphisek 30)
     4. `FB_04_CriminalCourt` (`224` Inbound vs. `225` Outbound -- Criminal Court, Ratchadaphisek)
     5. `FB_05_ChatuchakPark` (`176` Inbound vs. `177` Outbound -- Chatuchak Park, Phahon Yothin)
     6. `FB_06_WatSuwan` (`1132` Inbound vs. `1078` Outbound -- Wat Suwan, Charoen Nakhon)
   - Compute the **Tidal Imbalance Index** (range `-1.0` to `+1.0`):

     ```text
     tidal_imbalance[p, t] = (congestion_inbound[t] - congestion_outbound[t])
                             / (congestion_inbound[t] + congestion_outbound[t] + epsilon)
     ```

   - Identify candidate time windows where `abs(tidal_imbalance) > 0.40` (severe congestion in one direction while the opposing direction remains under-utilized) to formulate **Reversible Lane policy recommendations**.

---

### Module 2.3: CCTV Image-Processing Rain & Wet-Road Detection and Recovery Analysis

#### Why Image Processing Is Needed Alongside Weather APIs
- **Coarse Weather Grid Limitation:** Open-Meteo reanalysis operates on a ~9-11 km (`0.1 deg`) spatial grid (`55` rounded `0.01 deg` query cells yielding `10` distinct weather series across our 100 cameras), missing hyper-local tropical storms. For example, at Camera `529` on August 30 at `16:05`, heavy rain haze drops `contrast_std` to `~25.0` while city-center grid cells report only `1.5 mm`.
- **Daytime Contrast-Only Limitation:** Simple rules based only on global `contrast_std` during daytime (`07:00-18:00`) miss two critical conditions observed in the dataset:
  1. **Post-rain wet/flooded pavement:** Immediately after rain eases (e.g., Camera `529` at `16:25`), `contrast_std` rebounds to normal (`~48.7`) even though asphalt remains soaked with strong specular vehicle reflections.
  2. **Global sky glare & evening rain (`18:00-21:00`):** Bright overcast upper skies trigger high full-frame `glare_ratio` on dry afternoons (e.g., Camera `529` at `14:45`), while rain/wet roads after `18:00` require road-zone optical cues.

#### Goal & Required Outcomes (What Must Be Produced for Downstream Analysis)
Regardless of the specific algorithm chosen, the CCTV image-processing rain pipeline must inspect camera frames (combined optionally with `image_quality_manifest.parquet` and `rain_mm`) to produce **three camera-level analytical signals** at 10-minute frame resolution:

1. **`visual_rain_flag` (`bool`):** Optical evidence of active rainfall, rain haze, or storm-reduced visibility at camera `i` and timestamp `t` (extending beyond coarse API grid resolution and ideally covering both daytime and evening `18:00-21:00` frames).
2. **`wet_road_flag` (`bool`):** Detection of wet asphalt, standing water, or post-rain specular reflection on the road surface, enabling downstream separation of active storm chaos vs. lingering wet-road slowdown after rain stops.
3. **`rain_severity_score` (`float64`, `0-100`):** Continuous camera-level weather severity score (`0` = dry/clear, `100` = severe tropical downpour / wet-road hazard) usable for severity-weighted statistical analysis, LightGBM forecasting (Task 05), and BI visualization (Task 06).

**Target Analyses Enabled by These Outputs:**
- **Spatio-Temporal Rain Propagation & API Cross-Check:** Map which of the 100 camera locations experienced human-verified visual rain/wet roads (`699/699` camera-days in `rain_label_tool/range_labels.json`; `extract_rain_features.py` is retained separately for CV benchmarking) at each 10-minute step, compare against coarse Open-Meteo `rain_mm` grids, and cross-reference with 6-month structural flood hotspots from `data/traffy_camera_counts.parquet` *(since Table 4's trailing 7-day `traffy_flood_count` is sparse: `mean=0.4874`, `max=4`)*.
- **Pre / During / Post-Rain Congestion & Recovery Quantification (`data/rain_resilience_ranking.parquet`):**
  1. **Weekend-Controlled Dry Baseline (`mu_dry`):** Hierarchical `(cam_id, hour, is_weekend)` mean of `congestion_index_smooth` on dry frames.
  2. **Rain & Wet-Road Surge (`delta_congestion_rain`):** Mean and P95 `congestion_index_smooth` increase during active rain (`visual_rain_flag`) and wet-road windows (`wet_road_flag`) relative to `mu_dry`, with 30-min block `ttest_1samp` + BH-FDR `q`-values.
  3. **Kaplan-Meier Recovery Duration (`tau_recovery_min` in minutes):** Censoring-aware survival median elapsed time after rainfall stops until `congestion_index_smooth` returns within `1.10x` of `mu_dry` for 2 consecutive frames.
  4. **Leaderboard Export:** Rank and export the **Top 10 Rain-Vulnerable Intersections** (joining 6-month `traffy_flood_count` from `data/traffy_camera_counts.parquet`) to `data/rain_resilience_ranking.parquet`.

#### Illustrative Example Approaches *(Optional Reference -- Implementer May Use Alternative Methods)*
**Sira Tongsima** (`04`, optionally supported by **Pranithi Tungmunkij**) is free to choose any image-processing or ML method that satisfies the goal above. Examples include:
- **Example A -- Multi-Cue OpenCV Feature Pipeline (Fast, CPU-only on `Dataset_Clean_V1/cctv_images/`):**
  - *Road vs. Sky ROI Masking:* Reuse Task 03's reviewed Road ROI polygons (`data/camera_rois.json`) or measure reflection cues in the lower ~`50-65%` road zone so bright upper-sky clouds do not create false positives.
  - *Same-Hour Camera Baseline:* Normalize cues against each camera's own dry median at a matching time window (daytime vs. dusk/night).
  - *Complementary Visual Features:* Combine **contrast & edge sharpness drops** (`contrast_std`, `cv2.Laplacian` variance for rain mist/blur), **color desaturation** (HSV `S` drop during overcast rain), and **road specular highlight anomalies** (lower-ROI glare / reflection uniformity for wet roads across both day and `18:00-21:00` night scenes).
- **Example B -- Background-Residual / Rain-Streak Texture Filtering:**
  - Compare current frames against Task 03's cached day & night Median Background plates (`data/median_backgrounds/<cam_id>_bg.jpg` and `_bg_night.jpg`) using high-pass, morphological Top-Hat, or Sobel/gradient filters to detect falling rain streaks or puddle ripples.
- **Example C -- Lightweight Optical Classifier or Spatial Consensus:**
  - Train a compact supervised classifier (e.g., Logistic Regression / Random Forest / lightweight CNN) using visually verified clear vs. rainy frames to output calibrated `0-100` probabilities, optionally smoothed across nearby cameras within `1-2 km` to filter isolated lens smudges.

---

### Module 2.4: Unsupervised Camera Behavioral Clustering (K-Means + PCA)

1. **Camera-Level Feature Matrix (`100 x 6`):**
   - `morning_rush_score`: Mean weekday congestion (`07:00-09:30`)
   - `midday_score`: Mean weekday congestion (`11:00-15:00`)
   - `evening_rush_score`: Mean weekday congestion (`16:30-19:30`)
   - `weekend_weekday_ratio`: Ratio of mean weekend congestion to mean weekday congestion
   - `motorcycle_share`: Mean fraction of motorcycles (`motorcycle_count / total_vehicle_count`)
   - `heavy_vehicle_share`: Mean fraction of buses and trucks (`(bus_count + truck_count) / total_vehicle_count`)
2. **Clustering & Dimensionality Reduction:**
   - Standardize features via `StandardScaler`.
   - Fit **K-Means (`n_clusters=4`, `random_state=42`, `n_init=30`)** with Hungarian centroid matching, evaluate **Silhouette Score**, and project onto **3D Principal Components (`pca_1`, `pca_2`, `pca_3`)**.
   - Assign interpretable urban archetype labels (e.g., *Commuter Arterial*, *Commercial/Retail Gridlock*, *High-Motorcycle Connector*, *Heavy-Transit Corridor*) and cross-tabulate against 500m OSM POI counts (`nearby_school_count`, `nearby_mall_count`, `nearby_transit_count`).

---

## 3. Definition of Done Checklist

- [x] Complete Batch 4 camera verification (17 cameras) and resolve `CHG-B4-02` (`cam_id=500`, `cam_id=1188`) in [`CAMERA_AUDIT_CHECKLIST.md`](../00_data_cleaning_and_qa/CAMERA_AUDIT_CHECKLIST.md).
- [x] Implement Module 2.1 (`pcu_score`, adaptive `composite_density`, train-fit `P99` `congestion_index` `V2.2`, optical-only `low_visibility_flag`) and Module 2.3 human-verified CCTV rain & wet-road ground truth (`visual_rain_flag`, `wet_road_flag`, `rain_severity_score`), exporting `data/analytics_traffic_metrics.parquet`.
- [x] Implement Module 2.2 (Corridor Space-Time matrices + macro/6-footbridge tidal flow analysis) and export `data/footbridge_tidal_flow.parquet`.
- [x] Quantify rain/wet-road congestion surge (`delta_congestion_rain`) and recovery time (`tau_recovery_min`), exporting `data/rain_resilience_ranking.parquet`.
- [x] Fit K-Means (`k=4`) + PCA behavioral archetypes and export `data/camera_clusters_pca.parquet`.
