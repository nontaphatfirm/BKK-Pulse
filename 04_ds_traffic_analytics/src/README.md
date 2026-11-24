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
    ├── compute_congestion_index.py        # Module 2.1: PCU, low-visibility flag, adaptive density & P95 index
    ├── analyze_rain_recovery.py           # Module 2.3: Human-verified rain/wet flags, 0-100 severity & resilience rank
    ├── analyze_corridor_and_tidal.py      # Module 2.2: 7 linear corridors, space-time heatmaps & tidal flow
    ├── cluster_road_archetypes.py         # Module 2.4: K-Means (k=4), 2D PCA & 500m OSM POI profiling
    └── extract_rain_features.py           # Optional standalone Road-ROI OpenCV extractor (benchmarking utility only)
```

### Production Pipeline Scripts
- [`run_traffic_analytics.py`](run_traffic_analytics.py): Unified CLI entrypoint invoked by `run_pipeline.py --stage 04`. Supports `--sample` (5 pilot cameras: `26, 136, 137, 150, 546`) and `--only <2.1|2.2|2.3|2.4>`.
- [`compute_congestion_index.py`](compute_congestion_index.py) *(Module 2.1)*: Computes standardized `pcu_score` (`1.0*car + 0.33*moto + 2.5*bus + 1.5*truck` calibrated for urban LCVs/pickups), optical-only `low_visibility_flag`, per-camera `P95`-normalized `bbox`/`fg`/`pcu` components blended smoothly via continuous visibility degradation `alpha_low_vis`, per-camera `P98`-normalized `congestion_index` (`0–100`), and causal 30-minute rolling mean `congestion_index_smooth`.
- [`analyze_rain_recovery.py`](analyze_rain_recovery.py) *(Module 2.3)*: Expands 100% human-verified `[start_ts, end_ts]` intervals from [`../rain_label_tool/range_labels.json`](../rain_label_tool/range_labels.json) onto all valid frames (`dry < wet < rain` precedence), computes a continuous `0–100` `rain_severity_score`, updates `data/analytics_traffic_metrics.parquet`, and computes stabilized rain/wet congestion deltas and recovery durations (`tau_recovery_min`, using `congestion_index_smooth` with `>= 2` consecutive recovered frames) plus vulnerability rankings joined with 6-month Traffy flood counts (`data/traffy_camera_counts.parquet`).
- [`analyze_corridor_and_tidal.py`](analyze_corridor_and_tidal.py) *(Module 2.2)*: Curates **7 verified linear road corridors** (`58` included + `42` excluded = `100` cameras), orders cameras geographically **Inner (`1`) -> Outer (`N`)** using site-grouped multi-start Nearest-Neighbor + 2-opt open path anchored at Siam/Pathum Wan CBD (`13.7466, 100.5347`), builds 10-minute (`06:00–21:00`) space-time matrices, aggregates macro directional flow (`23` `Inbound` vs. `18` `Outbound` per `CHG-B4-14`), and computes 10-minute **Tidal Imbalance** & reversible-lane candidate windows across all **6 bidirectional footbridge pairs** (`FB_01`–`FB_06`).
- [`cluster_road_archetypes.py`](cluster_road_archetypes.py) *(Module 2.4)*: Builds the `100 x 6` camera behavioral feature matrix, standardizes with `StandardScaler`, fits `KMeans(n_clusters=4, random_state=42, n_init=20)`, projects onto 2D `PCA`, joins 500m OSM POI counts, and assigns locked urban archetype labels and descriptions.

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
| `data/footbridge_tidal_flow.parquet` | `2.2` | `3,600 × 18` | `(pair_id, timestamp)` | `congestion_inbound`, `congestion_outbound`, `tidal_imbalance` (`[-1, 1]`), `pcu_inbound`, `pcu_outbound`, `cam_id_inbound`, `cam_id_outbound`, `corridor`, `location_en`, `date`, `hour`, `time_bin`, `is_weekend`, `is_reversible_candidate` (`\|imb\| > 0.40`), `is_congested_reversible_candidate` (`\|imb\| > 0.40 & max >= 40`), `recommended_direction`. `0` nulls across all 6 `footbridge_bidirectional` pairs. |
| `data/rain_resilience_ranking.parquet` | `2.3` | `100 × 21` | `cam_id` | `resilience_rank` (`1` = most vulnerable .. `100`), `vulnerability_score` (`0–100`), `mu_dry` (same-hour dry baseline during rain/wet hours), `mu_dry_all_day` (06:00–21:00 dry mean), `delta_congestion_rain`, `delta_congestion_active_rain`, `delta_congestion_wet_tail`, `peak_delta_congestion_rain` (P95), `tau_recovery_min`, `traffy_flood_count` (6-mo), frame/event counts, and camera metadata. `0` nulls. |
| `data/camera_clusters_pca.parquet` | `2.4` | `100 × 24` | `cam_id` | `cluster_id` (`0–3`), `archetype_label`, `cluster_description`, `pca_1`, `pca_2`, `silhouette_score`, 6 behavioral features (`morning_rush_score`, `midday_score`, `evening_rush_score`, `weekend_weekday_ratio`, `motorcycle_share`, `heavy_vehicle_share`), 5 OSM POI counts, and camera metadata. `0` nulls. |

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

### Module 2.1: Adaptive Congestion Index (`compute_congestion_index.py`)
- **PCU Weights:** `car = 1.0`, `motorcycle = 0.33`, `bus = 2.5`, `truck = 1.5` (calibrated for urban pickups/LCVs).
- **Optical Low-Visibility Flag (`14.6%` of frames):** Triggered purely by optical quality (`brightness_mean < 60.0`, `glare_ratio > 0.05`, or `contrast_std < 30.0`), removing the artificial `hour >= 18` binary step jump.
- **Scale-Normalized Smooth Blending & P98 + Causal Smoothing:** Scales `road_occupancy_ratio` (`[0, 1]`), `foreground_ratio` (`[0, 1]`), and `pcu_score` independently per camera (`P95`) into `[0, 1]`, interpolates smoothly across `alpha_low_vis in [0, 1]` from `(0.35*pcu + 0.35*bbox + 0.30*fg)` to `(0.25*pcu + 0.20*bbox + 0.55*fg)`, normalizes per camera by `P98` (`2.13%` capped at `100.0`, eliminating the `18:00` twilight spike), and adds `congestion_index_smooth` (causal 30-min rolling mean within `(cam_id, date)`, `r(10m) = 0.9087`).
- **Distribution:** `congestion_index` mean = **`49.63`**, median = **`48.39`**, `congestion_index_smooth` mean = **`49.61`** (`0` nulls).

### Module 2.3: Human-Verified Rain Ground Truth & Recovery (`analyze_rain_recovery.py`)
- **Why 100% Human-Verified Time-Range Ground Truth:** Exploratory CV/ML benchmarks (unsupervised rules, tabular OpenCV Random Forest, and Dual-Frame ResNet18 probes) struggled to separate active rainfall from lingering wet asphalt without leaking time-of-day priors, because true visual cues (umbrellas, raincoats, rising/receding standing water) are subtle at `352 × 288`. Using [`../rain_label_tool/range_label_tool.html`](../rain_label_tool/range_label_tool.html), all **`699 / 699` camera-days (`60,029 / 60,029` valid frames)** were audited into **`1,362` disjoint time ranges** (`0` overlaps, `0` missing days):
  - **Dry (`~wet & ~rain`):** `49,821` frames (`82.99%`) -> `rain_severity_score = 0.00`
  - **Wet Road Only (`wet & ~rain`):** `3,716` frames (`6.19%`) -> `rain_severity_score` in `[25.85, 47.24]` (mean `38.92`)
  - **Active Rain (`rain`):** `6,492` frames (`10.81%`) -> `rain_severity_score` in `[60.90, 90.60]` (mean `76.43`)
- **Continuous `rain_severity_score` (`0–100`):** Stratifies dry (`0`), wet-only (`25–55`), and active rain (`60–100`), modulated by local spatial storm extent (`<= 2.5 km`, `min_neighbors = 3`), per-`(cam_id, is_night)` optical anomaly, and Open-Meteo hourly `rain_mm`.
- **Congestion Surge & Recovery (`rain_resilience_ranking.parquet`):**
  - Uses `congestion_index_smooth` for `mu_dry` and recovery tracking, requiring **`>= 2` consecutive frames (`20m`)** within `+10%` of `mu_dry_hour` (`tau_recovery_min` correlation with 6-mo `traffy_flood_count` = `+0.1875`).
  - `vulnerability_score` (`0–100`) blends `45%` min-max `clip(delta_congestion_rain, 0)` + `35%` min-max `tau_recovery_min` + `20%` min-max `log1p(traffy_flood_count)`.
  - **Top 5 Rain-Vulnerable Intersections:**
    1. **Cam `176`** (Chatuchak Park, Phahon Yothin): `vuln=75.6`, `delta=+19.2`, `tau=75m`, `traffy_flood=16`
    2. **Cam `36`** (Ratchada-Ratchaphruek): `vuln=72.2`, `delta=+15.7`, `tau=75m`, `traffy_flood=33`
    3. **Cam `169`** (Wat Sao Hin / Wong Sawang): `vuln=65.9`, `delta=+27.6`, `tau=20m`, `traffy_flood=31`
    4. **Cam `572`** (Borommaratchachonnani Elevated Hwy): `vuln=50.6`, `delta=+10.4`, `tau=45m`, `traffy_flood=45`
    5. **Cam `179`** (Phyathai 2 Hospital): `vuln=40.5`, `delta=+7.2`, `tau=40m`, `traffy_flood=19`

### Module 2.2: Corridors & Bidirectional Tidal Flow (`analyze_corridor_and_tidal.py`)
- **7 Curated Linear Corridors (`58` active cams; `42` off-corridor/non-linear cameras excluded):**
  - `Ratchadaphisek` (`18` cams, `8.08 km`), `Rama 5 Road` (`10` cams, `3.80 km`), `Phahon Yothin` (`9` cams incl. `277` Victory Monument, `6.61 km`), `Samsen Road` (`7` cams, `2.50 km`), `Chakkraphatdiphong Road` (`5` cams, `1.70 km`), `Naradhiwas Ratchanakharin Road` (`5` cams, `3.22 km`), `Phetchaburi Road` (`4` cams, `2.71 km`).
  - Excluded zones/outliers (`42` cams): `Thon Buri` (`14`), `Old Town - Dusit - Rama 5` non-linear outliers (`10`), `Phetchaburi` disconnected (`6`), `Naradhiwas` off-corridor (`5`), `Phahon Yothin` off-corridor (`4`), `East Bangkok` (`3`).
- **6 Bidirectional Footbridge Pairs (`3,600` paired 10-min frames; `98.7%–99.3%` pairing rate):**
  - `FB_01_LatPhrao_BigC` (`137`/`136`): `604` frames, `mean_imb=+0.196`, `|imb|>0.40`: `33.4%` (`congested>=40`: `24.5%`)
  - `FB_02_Phyathai2` (`178`/`179`): `602` frames, `mean_imb=+0.006`, `|imb|>0.40`: `35.7%` (`congested>=40`: `22.1%`)
  - `FB_03_Ratchada30` (`126`/`127`): `603` frames, `mean_imb=-0.025`, `|imb|>0.40`: `31.0%` (`congested>=40`: `20.9%`)
  - `FB_04_CriminalCourt` (`224`/`225`): `598` frames, `mean_imb=-0.186`, `|imb|>0.40`: `28.9%` (`congested>=40`: `25.1%`)
  - `FB_05_ChatuchakPark` (`176`/`177`): `604` frames, `mean_imb=-0.246`, `|imb|>0.40`: `33.1%` (`congested>=40`: **`30.8%`**)
  - `FB_06_WatSuwan` (`1132`/`1078`): `589` frames, `mean_imb=-0.114`, `|imb|>0.40`: `25.5%` (`congested>=40`: `18.7%`)

### Module 2.4: K-Means + PCA Behavioral Archetypes (`cluster_road_archetypes.py`)
- **Model:** `StandardScaler` -> `KMeans(n_clusters=4, random_state=42, n_init=20)` + 2D `PCA` on the `100 x 6` feature matrix (`morning_rush_score` `07:00–09:30`, `midday_score` `11:00–15:00`, `evening_rush_score` `16:30–19:30`, `weekend_weekday_ratio`, `motorcycle_share`, `heavy_vehicle_share`).
- **Diagnostics:** Overall **Silhouette Score = `0.2141`**; **PCA 2D Variance Explained = `54.8%`** (`PC1 = 32.6%`, `PC2 = 22.2%`).
- **4 Locked Urban Archetypes:**

| `cluster_id` | `n` | `archetype_label` | Morn / Mid / Eve | Wknd/Wkdy | Moto % | Heavy % | Avg POIs (500m) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `0` | `26` | **Central Motorcycle Intersections** | `55.6 / 44.2 / 52.1` | `0.89` | **`34.9%`** | `7.3%` | **`22.6`** |
| `1` | `39` | **All-Day Heavy Traffic** | **`66.8 / 59.9 / 68.9`** | `0.84` | `19.9%` | `7.4%` | `16.6` |
| `2` | `20` | **Weekday Evening Outbound** | `40.8 / 36.1 / 57.9` | **`0.76`** | `20.0%` | `6.9%` | `11.7` |
| `3` | `15` | **Outer Freight & Weekend Roads** | `46.5 / 47.0 / 50.9` | **`0.99`** | `15.1%` | **`13.5%`** | `18.3` |

---

## Verification Status
- `python run_pipeline.py --stage 04` (full) and `--sample` both exit `0` cleanly with `[PASS]` on all `DATA_CONTRACT.md` input checks.
- All 7 output Parquet files pass strict schema, dtype (`int64` `cam_id`, timezone-naive `datetime64[us]` `timestamp`), primary-key uniqueness, bounded-range, and Task 05 full-join (`60,029 × 44`, `0` nulls) validation.
