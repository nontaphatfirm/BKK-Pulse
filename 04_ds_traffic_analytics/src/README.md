# Task 04 Source Directory (`04_ds_traffic_analytics/src/`)

See full technical specification in [`../GOAL.md`](../GOAL.md) and canonical schema definitions in [`../../DATA_CONTRACT.md`](../../DATA_CONTRACT.md).

## Quick Start (CLI)

Run from the repository root (`BKK-Pulse/`):

```bash
# Full 100-camera production run (executes Modules 2.1 -> 2.3 -> 2.2 -> 2.4 in ~1.7s)
python run_pipeline.py --stage 04

# Fast 5-camera pilot smoke test (writes *_sample.parquet outputs)
python run_pipeline.py --stage 04 --sample

# Run specific sub-modules directly (note: 2.3 attaches weather columns to Module 2.1's table)
python 04_ds_traffic_analytics/src/run_traffic_analytics.py --only 2.1 2.3

# Verify all canonical DATA_CONTRACT.md input tables
python run_pipeline.py --check-contract --strict
```

> [!NOTE]
> **Execution Order (`2.1 -> 2.3 -> 2.2 -> 2.4`):** Module `2.1` writes the base 6 columns of `data/analytics_traffic_metrics.parquet`, and Module `2.3` immediately enriches that same table with `visual_rain_flag`, `wet_road_flag`, and `rain_severity_score`. Running `compute_congestion_index.py` standalone overwrites `data/analytics_traffic_metrics.parquet` without the 3 weather columns until `analyze_rain_recovery.py` runs.

---

## Module Architecture & Scripts

```text
04_ds_traffic_analytics/
├── GOAL.md                                # Stage 04 technical spec & completed DoD checklist
├── rain_label_tool/                       # Browser-based camera-day range labeler & verified ground truth
│   ├── README.md                          # Usage & local asset notes
│   ├── build_range_label_tool.py          # Regenerates range_label_tool.html from V2.1 metadata & Open-Meteo
│   ├── range_label_tool.html              # Standalone video-scrubber labeling UI
│   └── range_labels.json                  # 100% human-verified range ground truth (699/699 camera-days)
└── src/
    ├── README.md                          # This guide & verified production summary
    ├── run_traffic_analytics.py           # Production Stage 04 orchestrator (wired to run_pipeline.py --stage 04)
    ├── compute_congestion_index.py        # Module 2.1: PCU, optical low-vis, debiasing & train-fit P99 index (V2.2)
    ├── analyze_rain_recovery.py           # Module 2.3: Human-verified rain/wet flags, 0-100 severity & resilience rank
    ├── analyze_corridor_and_tidal.py      # Module 2.2: 7 linear corridors, space-time heatmaps & tidal flow
    ├── cluster_road_archetypes.py         # Module 2.4: K-Means (k=4), 3D PCA & 500m OSM POI profiling
    └── extract_rain_features.py           # Optional standalone Road-ROI OpenCV extractor (benchmarking utility only)
```

### Production Pipeline Scripts
- [`run_traffic_analytics.py`](run_traffic_analytics.py): Unified CLI entrypoint invoked by `run_pipeline.py --stage 04`. Supports `--sample` (5 pilot cameras: `26, 136, 137, 150, 546`) and `--only <2.1|2.2|2.3|2.4>`.
- [`compute_congestion_index.py`](compute_congestion_index.py) *(Module 2.1)*: Computes standardized `pcu_score` (`1.0*car + 0.33*moto + 2.5*bus + 1.5*truck` calibrated for urban LCVs/pickups), optical-only `low_visibility_flag`, leak-free train-only (`<= 2026-08-29`) capacity-floored `P99` normalized `bbox`/`fg`/`pcu` components with perspective debiasing (`bbox_eff = min(bbox_norm, pcu_norm + 0.22)`, `s_yolo = 0.65*pcu_norm + 0.35*bbox_eff`) and causal within-`(cam_id, date)` previous-frame vehicle-gated nonlinear `fg_norm` dropout rescue (`V2.2`, empty `veh == 0` strictly `0.00`), per-camera `P99`-normalized `congestion_index` (`0–100`), and causal 30-minute rolling mean `congestion_index_smooth`.
- [`analyze_rain_recovery.py`](analyze_rain_recovery.py) *(Module 2.3)*: Expands 100% human-verified `[start_ts, end_ts]` intervals from [`../rain_label_tool/range_labels.json`](../rain_label_tool/range_labels.json) onto all valid frames (`dry < wet < rain` precedence), computes a continuous `0–100` `rain_severity_score` (dry optical baselines fit on `date <= 2026-08-29`), updates `data/analytics_traffic_metrics.parquet`, and computes weekend-controlled (`(cam_id, hour, is_weekend)`) rain/wet deltas (`delta_congestion_rain`, `delta_pcu_rain`), Kaplan-Meier censoring-aware recovery durations (`tau_recovery_min`, `censored_event_count`), 30-min block one-sample t-test p-values (`scipy.stats.ttest_1samp`) & BH-FDR q-values (`delta_ci_p_value`, `delta_ci_q_value`), plus vulnerability rankings joined with within-1km 6-month Traffy flood counts (`data/traffy_camera_counts.parquet`).
- [`analyze_corridor_and_tidal.py`](analyze_corridor_and_tidal.py) *(Module 2.2)*: Curates **7 verified linear road corridors** (`58` included + `42` excluded = `100` cameras), orders cameras geographically **Inner (`1`) -> Outer (`N`)** using site-grouped multi-start Nearest-Neighbor + 2-opt open path anchored at Siam/Pathum Wan CBD (`13.7466, 100.5347`), builds 10-minute (`06:00–21:00`) space-time matrices, aggregates macro directional flow (`23` `Inbound` vs. `18` `Outbound` per `CHG-B4-14`), and computes 10-minute **Tidal Imbalance** (`tidal_imbalance`, `pcu_imbalance`) & congestion-gated reversible-lane recommendations (`is_congested_reversible_candidate`, firing only when `max_cong >= 40`) across all **6 bidirectional footbridge pairs** (`FB_01`–`FB_06`).
- [`cluster_road_archetypes.py`](cluster_road_archetypes.py) *(Module 2.4)*: Builds the `100 x 6` volume-weighted camera behavioral feature matrix, standardizes with `StandardScaler`, fits `KMeans(n_clusters=4, random_state=42, n_init=30)`, applies Hungarian linear-sum assignment to lock canonical cluster IDs `0..3` to physical archetypes, projects onto 3D `PCA` (`pca_1`, `pca_2`, `pca_3`), and joins 500m OSM POI counts.

### Optional / Auxiliary Utilities
- [`extract_rain_features.py`](extract_rain_features.py): Standalone CPU-parallel OpenCV extractor that computes 12 Road-ROI optical cues (masked to `data/camera_rois.json` against `data/median_backgrounds/`) into gitignored `04_ds_traffic_analytics/workspace/rain/road_optical_features.parquet`. **Not invoked by `run_traffic_analytics.py`** — retained for CV rain-detection benchmarking experiments.

---

## Inputs & Upstream Dependencies

| Input File | Producer | Used By | Role |
| :--- | :---: | :---: | :--- |
| `Dataset_Clean_V1/cctv_info_cleaned.parquet` | Task 00 | `2.2, 2.3, 2.4` | Camera coordinates, `corridor`, `direction`, `pair_id`, `pair_type`, bilingual names (`100` rows, `V2.1`) |
| `Dataset_Clean_V1/image_quality_manifest.parquet` | Task 00 | `2.1, 2.2, 2.3, 2.4` | Frame timestamps, `date`/`hour`/`minute`/`is_weekend`, `brightness_mean`, `contrast_std`, `glare_ratio` (`60,029` valid) |
| `data/vehicle_counts.parquet` *(or `_sample`)* | Task 03 | `2.1, 2.4` | Disaggregated class counts, `road_occupancy_ratio`, `foreground_ratio` (`60,029` rows) |
| `data/external_weather_poi.parquet` | Tasks 01 & 02 | `2.3, 2.4` | Hourly Open-Meteo `rain_mm` and static 500m OSM POI counts (`16,800` rows) |
| `data/traffy_camera_counts.parquet` | Task 02 | `2.3` | 6-month structural per-camera `traffy_flood_count` baseline (`100` rows) |
| `04_ds_traffic_analytics/rain_label_tool/range_labels.json` | Human QA | `2.3` | 100% verified time-range weather ground truth (`699 / 699` camera-days, `1,362` labeled wet/rain ranges) |

---

## Output Artifacts & Schemas

All outputs strictly preserve `cam_id` as `int64` and timestamps as timezone-naive `datetime64[us]` (Asia/Bangkok local time) per `DATA_CONTRACT.md`.

### 1. Canonical Deliverables (Defined in `DATA_CONTRACT.md` for Tasks 05 & 06)

| Output File | Module | Shape | Primary Key | Key Columns & Notes |
| :--- | :---: | :---: | :--- | :--- |
| `data/analytics_traffic_metrics.parquet` | `2.1` + `2.3` | `60,029 × 10` | `(cam_id, timestamp)` | `pcu_score`, `composite_density`, `congestion_index` (`0–100`), `congestion_index_smooth` (causal 30-min rolling mean), `low_visibility_flag`, `visual_rain_flag`, `wet_road_flag`, `rain_severity_score` (`0–100`). `0` nulls; exact 1-to-1 match with `vehicle_counts.parquet`. |
| `data/footbridge_tidal_flow.parquet` | `2.2` | `3,600 × 19` | `(pair_id, timestamp)` | `congestion_inbound`, `congestion_outbound`, `tidal_imbalance` (`[-1, 1]`), `pcu_imbalance`, `pcu_inbound`, `pcu_outbound`, `cam_id_inbound`, `cam_id_outbound`, `corridor`, `location_en`, `date`, `hour`, `time_bin`, `is_weekend`, `is_reversible_candidate` (`\|imb\| > 0.40`), `is_congested_reversible_candidate` (`\|imb\| > 0.40 & max >= 40`), `recommended_direction` (gated on congested slots). `0` nulls across all 6 pairs. |
| `data/rain_resilience_ranking.parquet` | `2.3` | `100 × 25` | `cam_id` | `resilience_rank` (`1` = most vulnerable .. `100`), `vulnerability_score` (`0–100`), `mu_dry` (weekend-controlled `(cam_id, hour, is_weekend)` dry baseline), `mu_dry_all_day`, `delta_congestion_rain`, `delta_pcu_rain`, `delta_congestion_active_rain`, `delta_congestion_wet_tail`, `peak_delta_congestion_rain` (P95), `tau_recovery_min` (KM median), `censored_event_count`, `delta_ci_p_value`, `delta_ci_q_value` (BH-FDR), `traffy_flood_count` (6-mo within-1km), frame/event counts, and camera metadata. `0` nulls. |
| `data/camera_clusters_pca.parquet` | `2.4` | `100 × 25` | `cam_id` | `cluster_id` (`0–3`), `archetype_label`, `cluster_description`, `pca_1`, `pca_2`, `pca_3`, `silhouette_score`, 6 behavioral features (`morning_rush_score`, `midday_score`, `evening_rush_score`, `weekend_weekday_ratio`, `motorcycle_share`, `heavy_vehicle_share`), 5 OSM POI counts, and camera metadata. `0` nulls. |

### 2. Helper Corridor & Macro-Flow Tables (For Task 06 Tab 2)

| Output File | Module | Shape | Primary Key | Key Columns & Notes |
| :--- | :---: | :---: | :--- | :--- |
| `data/corridor_camera_order.parquet` | `2.2` | `100 × 14` | `cam_id` | All `100` cameras (`58` `is_corridor_included=True` ordered `1..N` along 7 linear roads + `42` `False` grayed-out outliers with `corridor_order=0`, `site_group=0`, `cum_dist_km=NaN`). |
| `data/corridor_spacetime_heatmap.parquet` | `2.2` | `35,016 × 12` | `(corridor, cam_id, timestamp_10m)` | 10-min (`06:00–21:00`, `91` bins) `congestion_index`, `pcu_score`, and `low_visibility_flag` for the `58` included cameras across the 7 linear corridors. `0` nulls. |
| `data/macro_directional_flow.parquet` | `2.2` | `64 × 9` | `(is_weekend, hour, direction)` | Hourly (`6..21`) `Inbound` (`23` cams) vs. `Outbound` (`18` cams) `mean_congestion`, `median_congestion`, `mean_pcu`, `camera_count`, `frame_count`, and `macro_tidal_imbalance`. `0` nulls. *(Note: `hour=21` captures only `21:00–21:01` end-of-day frames.)* |

> [!TIP]
> **Corridor Naming Convention (For Task 06):** `corridor_camera_order.parquet` and `corridor_spacetime_heatmap.parquet` use the **7 curated linear road spines** (`Ratchadaphisek`, `Rama 5 Road`, `Phahon Yothin`, `Samsen Road`, `Chakkraphatdiphong Road`, `Naradhiwas Ratchanakharin Road`, `Phetchaburi Road`) required for monotonic 1D shockwave heatmaps. All other tables (`cctv_info_cleaned.parquet`, `footbridge_tidal_flow.parquet`, `rain_resilience_ranking.parquet`, `camera_clusters_pca.parquet`) preserve the canonical `V2.1` regional `corridor` names.

---

## Methodology & Verified Production Results

### Module 2.1: Adaptive Congestion Index V2.2 (`compute_congestion_index.py`)
- **PCU Weights:** `car = 1.0`, `motorcycle = 0.33`, `bus = 2.5`, `truck = 1.5` (calibrated for urban pickups/LCVs).
- **Optical Low-Visibility Flag (`14.6%` frames):** Triggered purely by optical quality (`brightness_mean < 60.0`, `glare_ratio > 0.05`, or `contrast_std < 30.0`), removing the artificial `hour >= 18` binary step jump.
- **Leak-Free Train-Fit P99, Perspective Debiasing & Causal Nonlinear FG Rescue (`V2.2`):** Fits per-camera capacity-floored `P99` denominators strictly on `date <= 2026-08-29`, caps near-camera bbox inflation (`bbox_eff = min(bbox_norm, pcu_norm + 0.22)` -> `s_yolo = 0.65*pcu_norm + 0.35*bbox_eff`), tracks strictly causal within-`(cam_id, date)` previous-frame vehicle evidence (`gap <= 20 min`, zero lookahead), keeps empty roads (`veh == 0`) strictly `0.00` (wet-night streetlamp immune), rescues hard-camera YOLO dropouts (`comp_clear` / `comp_low_vis` nonlinear `fg_norm` floor when `veh >= 1` and `veh_ev` is backed by foreground density), and adds causal 30-min rolling mean `congestion_index_smooth`.
- **Distribution:** `congestion_index` mean = **`37.20`**, median = **`33.40`**, `>= 75` rate = **`8.39%`** (`0` nulls; `veh == 0` max CI = `0.0000`).

### Module 2.3: Human-Verified Rain Ground Truth & Recovery (`analyze_rain_recovery.py`)
- **Why 100% Human-Verified Time-Range Ground Truth:** Exploratory CV/ML benchmarks (unsupervised rules, tabular OpenCV Random Forest, and Dual-Frame ResNet18 probes) struggled to separate active rainfall from lingering wet asphalt without leaking time-of-day priors, because true visual cues (umbrellas, raincoats, rising/receding standing water) are subtle at `352 × 288`. Using [`../rain_label_tool/range_label_tool.html`](../rain_label_tool/range_label_tool.html), all **`699 / 699` camera-days (`60,029 / 60,029` valid frames)** were audited into **`1,362` disjoint time ranges** (`0` overlaps, `0` missing days):
  - **Dry (`~wet & ~rain`):** `49,821` frames (`82.99%`) -> `rain_severity_score = 0.00`
  - **Wet Road Only (`wet & ~rain`):** `3,716` frames (`6.19%`) -> `rain_severity_score` in `[26.07, 47.17]` (mean `38.90`)
  - **Active Rain (`rain`):** `6,492` frames (`10.81%`) -> `rain_severity_score` in `[60.87, 90.59]` (mean `76.38`)
- **Continuous `rain_severity_score` (`0–100`):** Stratifies dry (`0`), wet-only (`25–55`), and active rain (`60–100`), modulated by local spatial storm extent (`<= 2.5 km`, `min_neighbors = 3`), train-fit per-`(cam_id, is_night)` optical anomaly (`date <= 2026-08-29`), and Open-Meteo hourly `rain_mm`. (Used strictly in Module `04` analytics per Option A; excluded from Module `05`/`06` forecasting models.)
- **Weekend-Controlled Surge & Kaplan-Meier Recovery (`rain_resilience_ranking.parquet`):**
  - Controls baseline `mu_dry` and `mu_dry_pcu` hierarchically on `(cam_id, hour, is_weekend)` before comparing rainy vs. dry states, tracks censoring-aware `tau_recovery_min` (Kaplan-Meier median capped at `90.0` min in `vulnerability_score`), and reports `30`-minute block one-sample t-tests with Benjamini-Hochberg FDR (`delta_ci_p_value`, `delta_ci_q_value`: `38 / 100` cameras significant at `q < 0.05`, `tau_recovery_min` corr with 6-mo `traffy_flood_count` = **`+0.4079`**).
  - **Top 5 Rain-Vulnerable Intersections:**
    1. **Cam `939`** (`Mahadthai Intersection`): `vuln=80.74`, `delta=+12.82` (`+1.07` PCU), `tau=105.0m`, `traffy_flood=408`
    2. **Cam `599`** (`Surasak Intersection`): `vuln=74.81`, `delta=+22.41` (`-0.38` PCU), `tau=50.0m`, `traffy_flood=43`
    3. **Cam `1815`** (`Rama 9 Intersection`): `vuln=70.33`, `delta=+10.12` (`-1.26` PCU), `tau=107.5m`, `traffy_flood=128`
    4. **Cam `135`** (`Toyota Sure, Ratchadaphisek`): `vuln=69.23`, `delta=+19.60` (`+1.54` PCU), `tau=45.0m`, `traffy_flood=69`
    5. **Cam `250`** (`Footbridge near Soi Phetchaburi 38`): `vuln=68.90`, `delta=+15.00` (`+2.90` PCU), `tau=65.0m`, `traffy_flood=90`

### Module 2.2: Corridors & Bidirectional Tidal Flow (`analyze_corridor_and_tidal.py`)
- **7 Curated Linear Corridors (`58` active cams; `42` off-corridor/non-linear cameras excluded):**
  - `Ratchadaphisek` (`18` cams), `Rama 5 Road` (`10` cams), `Phahon Yothin` (`9` cams incl. `277` Victory Monument), `Samsen Road` (`7` cams), `Chakkraphatdiphong Road` (`5` cams), `Naradhiwas Ratchanakharin Road` (`5` cams), `Phetchaburi Road` (`4` cams).
  - Excluded zones/outliers (`42` cams): `Thon Buri` (`14`), `Old Town - Dusit - Rama 5` non-linear outliers (`10`), `Phetchaburi` disconnected (`6`), `Naradhiwas` off-corridor (`5`), `Phahon Yothin` off-corridor (`4`), `East Bangkok` (`3`).
- **6 Bidirectional Footbridge Pairs (`3,600` paired 10-min frames; `590` congested reversible-lane candidate slots where `|imb| > 0.40 & max >= 40`):**
  - `FB_01_LatPhrao_BigC` (`137`/`136`): `604` frames, `mean_imb=+0.115`, `|imb|>0.40`: `43.2%` (`congested>=40`: `18.4%`, `111` slots)
  - `FB_02_Phyathai2` (`178`/`179`): `602` frames, `mean_imb=+0.075`, `|imb|>0.40`: `48.8%` (`congested>=40`: `7.6%`, `46` slots)
  - `FB_03_Ratchada30` (`126`/`127`): `603` frames, `mean_imb=+0.007`, `|imb|>0.40`: `35.7%` (`congested>=40`: `10.0%`, `60` slots)
  - `FB_04_CriminalCourt` (`224`/`225`): `598` frames, `mean_imb=-0.108`, `|imb|>0.40`: `30.1%` (`congested>=40`: `20.4%`, `122` slots)
  - `FB_05_ChatuchakPark` (`176`/`177`): `604` frames, `mean_imb=-0.252`, `|imb|>0.40`: `40.4%` (`congested>=40`: **`21.2%`**, `128` slots)
  - `FB_06_WatSuwan` (`1132`/`1078`): `589` frames, `mean_imb=-0.134`, `|imb|>0.40`: `34.1%` (`congested>=40`: `20.9%`, `123` slots)

### Module 2.4: K-Means + PCA Behavioral Archetypes (`cluster_road_archetypes.py`)
- **Model:** Volume-weighted `100 x 6` behavioral matrix -> `StandardScaler` -> `KMeans(n_clusters=4, random_state=42, n_init=30)` + Hungarian centroid alignment (`_assign_canonical_clusters`) + 3D `PCA`.
- **Diagnostics:** Overall **Silhouette Score = `0.2445`**; **PCA 2D/3D Variance Explained = `59.3%` / `77.9%`** (`PC1=37.8%`, `PC2=21.5%`, `PC3=18.6%`).
- **4 Canonical Urban Archetypes:**

| `cluster_id` | `n` | `archetype_label` | Morn / Mid / Eve | Wknd/Wkdy | Moto % | Heavy % | Avg POIs (500m) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `0` | `20` | **Central Motorcycle Intersections** | `33.5 / 29.4 / 31.1` | `0.827` | **`38.3%`** | `6.4%` | **`24.1`** |
| `1` | `39` | **All-Day Heavy Traffic** | **`57.7 / 53.4 / 57.7`** | `0.808` | `23.6%` | `7.4%` | `16.6` |
| `2` | `30` | **Weekday Evening Outbound** | `34.0 / 28.1 / 42.5` | **`0.658`** | `18.5%` | `5.7%` | `14.0` |
| `3` | `11` | **Outer Freight & Weekend Roads** | `34.1 / 34.0 / 33.9` | **`0.971`** | `11.6%` | **`13.0%`** | `15.5` |

---

## Verification Status
- `python run_pipeline.py --stage 04` (full) and `--sample` both exit `0` cleanly with `[PASS]` on all `DATA_CONTRACT.md` input checks.
- All 7 output Parquet files pass strict schema, dtype (`int64` `cam_id`, timezone-naive `datetime64[us]` `timestamp`), primary-key uniqueness, bounded-range, and Task 05 full-join (`60,029 × 44`, `0` nulls) validation.
