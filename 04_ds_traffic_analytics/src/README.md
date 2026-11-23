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
- [`compute_congestion_index.py`](compute_congestion_index.py) *(Module 2.1)*: Computes standardized `pcu_score` (`1.0*car + 0.33*moto + 2.5*bus + 2.5*truck` via top-level tunable constants), `low_visibility_flag`, visibility-adaptive `composite_density` (clipping `road_occupancy_ratio` and `foreground_ratio` to `[0, 1]`), and per-camera `P95`-normalized `congestion_index` (`0–100`).
- [`analyze_rain_recovery.py`](analyze_rain_recovery.py) *(Module 2.3)*: Expands 100% human-verified `[start_ts, end_ts]` intervals from [`../rain_label_tool/range_labels.json`](../rain_label_tool/range_labels.json) onto all valid frames (`dry < wet < rain` precedence), computes a continuous `0–100` `rain_severity_score`, updates `data/analytics_traffic_metrics.parquet`, and computes per-camera rain/wet congestion deltas, post-rain recovery durations (`tau_recovery_min`), and vulnerability rankings joined with 6-month Traffy flood counts (`data/traffy_camera_counts.parquet`).
- [`analyze_corridor_and_tidal.py`](analyze_corridor_and_tidal.py) *(Module 2.2)*: Curates **7 verified linear road corridors** (`58` included + `42` excluded = `100` cameras), orders cameras geographically **Inner (`1`) -> Outer (`N`)** using site-grouped multi-start Nearest-Neighbor + 2-opt open path anchored at Siam/Pathum Wan CBD (`13.7466, 100.5347`), builds 10-minute (`06:00–21:00`) space-time matrices, aggregates macro directional flow (`24` `Inbound` vs. `18` `Outbound`), and computes 10-minute **Tidal Imbalance** & reversible-lane candidate windows across all **6 bidirectional footbridge pairs** (`FB_01`–`FB_06`).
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
| `data/analytics_traffic_metrics.parquet` | `2.1` + `2.3` | `60,029 × 9` | `(cam_id, timestamp)` | `pcu_score`, `composite_density`, `congestion_index` (`0–100`), `low_visibility_flag`, `visual_rain_flag`, `wet_road_flag`, `rain_severity_score` (`0–100`). `0` nulls; exact 1-to-1 match with `vehicle_counts.parquet`. |
| `data/footbridge_tidal_flow.parquet` | `2.2` | `3,600 × 18` | `(pair_id, timestamp)` | `congestion_inbound`, `congestion_outbound`, `tidal_imbalance` (`[-1, 1]`), `pcu_inbound`, `pcu_outbound`, `cam_id_inbound`, `cam_id_outbound`, `corridor`, `location_en`, `date`, `hour`, `time_bin`, `is_weekend`, `is_reversible_candidate` (`\|imb\| > 0.40`), `is_congested_reversible_candidate` (`\|imb\| > 0.40 & max >= 40`), `recommended_direction`. `0` nulls across all 6 `footbridge_bidirectional` pairs. |
| `data/rain_resilience_ranking.parquet` | `2.3` | `100 × 21` | `cam_id` | `resilience_rank` (`1` = most vulnerable .. `100`), `vulnerability_score` (`0–100`), `mu_dry` (same-hour dry baseline during rain/wet hours), `mu_dry_all_day` (06:00–21:00 dry mean), `delta_congestion_rain`, `delta_congestion_active_rain`, `delta_congestion_wet_tail`, `peak_delta_congestion_rain` (P95), `tau_recovery_min`, `traffy_flood_count` (6-mo), frame/event counts, and camera metadata. `0` nulls. |
| `data/camera_clusters_pca.parquet` | `2.4` | `100 × 24` | `cam_id` | `cluster_id` (`0–3`), `archetype_label`, `cluster_description`, `pca_1`, `pca_2`, `silhouette_score`, 6 behavioral features (`morning_rush_score`, `midday_score`, `evening_rush_score`, `weekend_weekday_ratio`, `motorcycle_share`, `heavy_vehicle_share`), 5 OSM POI counts, and camera metadata. `0` nulls. |

### 2. Helper Corridor & Macro-Flow Tables (For Task 06 Tab 2)

| Output File | Module | Shape | Primary Key | Key Columns & Notes |
| :--- | :---: | :---: | :--- | :--- |
| `data/corridor_camera_order.parquet` | `2.2` | `100 × 14` | `cam_id` | All `100` cameras (`58` `is_corridor_included=True` ordered `1..N` along 7 linear roads + `42` `False` grayed-out outliers with `corridor_order=0`, `site_group=0`, `cum_dist_km=NaN`). |
| `data/corridor_spacetime_heatmap.parquet` | `2.2` | `35,016 × 12` | `(corridor, cam_id, timestamp_10m)` | 10-min (`06:00–21:00`, `91` bins) `congestion_index`, `pcu_score`, and `low_visibility_flag` for the `58` included cameras across the 7 linear corridors. `0` nulls. |
| `data/macro_directional_flow.parquet` | `2.2` | `64 × 9` | `(is_weekend, hour, direction)` | Hourly (`6..21`) `Inbound` (`24` cams) vs. `Outbound` (`18` cams) `mean_congestion`, `median_congestion`, `mean_pcu`, `camera_count`, `frame_count`, and `macro_tidal_imbalance`. `0` nulls. *(Note: `hour=21` captures only `21:00–21:01` end-of-day frames.)* |

> [!TIP]
> **Corridor Naming Convention (For Task 06):** `corridor_camera_order.parquet` and `corridor_spacetime_heatmap.parquet` use the **7 curated linear road spines** (`Ratchadaphisek`, `Rama 5 Road`, `Phahon Yothin`, `Samsen Road`, `Chakkraphatdiphong Road`, `Naradhiwas Ratchanakharin Road`, `Phetchaburi Road`) required for monotonic 1D shockwave heatmaps. All other tables (`cctv_info_cleaned.parquet`, `footbridge_tidal_flow.parquet`, `rain_resilience_ranking.parquet`, `camera_clusters_pca.parquet`) preserve the canonical `V2.1` regional `corridor` names.

---

## Methodology & Verified Production Results

### Module 2.1: Adaptive Congestion Index (`compute_congestion_index.py`)
- **PCU Weights:** `car = 1.0`, `motorcycle = 0.33`, `bus = 2.5`, `truck = 2.5` (exact match to `vehicle_counts.parquet`, max abs diff `0.0`).
- **Low-Visibility Flag (`33.93%` of frames):** Triggered when `hour >= 18` (`21.20%`), `brightness_mean < 60.0` (`0.18%`), `glare_ratio > 0.05` (`9.46%`), or `contrast_std < 30.0` (`4.98%`).
- **Composite Density & P95 Normalization:** Clips `road_occupancy_ratio` (`10` raw frames `> 1.0`) and `foreground_ratio` to `[0, 1]`, blends `0.7*bbox + 0.3*fg` (clear day) vs. `0.4*bbox + 0.6*fg` (low visibility), and normalizes per camera against its 7-day `P95` (`min P95 = 0.2570` at cam `170`, `max = 0.8222` at cam `1103`, `0` zeros).
- **Distribution:** `congestion_index` mean = **`47.55`**, median = **`44.95`**, range `[0.01, 100.00]` (`5.10%` capped at `100.0`).

### Module 2.3: Human-Verified Rain Ground Truth & Recovery (`analyze_rain_recovery.py`)
- **Why 100% Human-Verified Time-Range Ground Truth:** Exploratory CV/ML benchmarks (unsupervised rules, tabular OpenCV Random Forest, and Dual-Frame ResNet18 probes) struggled to separate active rainfall from lingering wet asphalt without leaking time-of-day priors, because true visual cues (umbrellas, raincoats, rising/receding standing water) are subtle at `352 × 288`. Using [`../rain_label_tool/range_label_tool.html`](../rain_label_tool/range_label_tool.html), all **`699 / 699` camera-days (`60,029 / 60,029` valid frames)** were audited into **`1,362` disjoint time ranges** (`0` overlaps, `0` missing days):
  - **Dry (`~wet & ~rain`):** `49,821` frames (`82.99%`) -> `rain_severity_score = 0.00`
  - **Wet Road Only (`wet & ~rain`):** `3,716` frames (`6.19%`) -> `rain_severity_score` in `[25.85, 47.24]` (mean `38.92`)
  - **Active Rain (`rain`):** `6,492` frames (`10.81%`) -> `rain_severity_score` in `[60.90, 90.60]` (mean `76.43`)
- **Continuous `rain_severity_score` (`0–100`):** Stratifies dry (`0`), wet-only (`25–55`), and active rain (`60–100`), modulated by:
  1. Local spatial storm extent (`<= 2.5 km` neighborhood fraction, floored to `min_neighbors = 3` nearest cameras so outer stations `169`, `572`, `1804` do not suffer self-only `1/1` inflation),
  2. Per-`(cam_id, is_night)` optical haze/glare anomaly (`contrast_std` drop, `brightness_mean` drop, `glare_ratio` spike from `image_quality_manifest.parquet`),
  3. Open-Meteo hourly `rain_mm`.
- **Congestion Surge & Recovery (`rain_resilience_ranking.parquet`):**
  - `mu_dry` is the camera's same-hour dry baseline averaged across its rain/wet hours, preserving the exact identity `mu_dry + delta_congestion_rain == mean(congestion_index on rain|wet)` (max rounding diff `0.0084`); overall 06:00–21:00 dry mean is also stored in `mu_dry_all_day`.
  - `tau_recovery_min` is the median post-rain elapsed minutes until `congestion_index <= 1.10 * mu_dry_hour` across active-rain spells (`0.0 min` if already within `+10%` when rain stops; spells interrupted by a new storm or `> 25 min` data gap before recovery are excluded; end-of-day right-censored spells are included when `>= 20 min`).
  - `vulnerability_score` (`0–100`) blends `45%` min-max `clip(delta_congestion_rain, 0)` + `35%` min-max `tau_recovery_min` + `20%` min-max `log1p(traffy_flood_count)`.
  - **Top 5 Rain-Vulnerable Intersections:**
    1. **Cam `169`** (Wat Sao Hin / Wong Sawang): `vuln=75.6`, `delta=+40.9`, `tau=30m`, `traffy_flood=31`
    2. **Cam `176`** (Chatuchak Park, Phahon Yothin): `vuln=75.0`, `delta=+27.8`, `tau=55m`, `traffy_flood=16`
    3. **Cam `529`** (Phutthamonthon Sai 2 - Borommaratchachonnani): `vuln=64.9`, `delta=+40.4`, `tau=20m`, `traffy_flood=9`
    4. **Cam `36`** (Ratchada-Ratchaphruek): `vuln=62.1`, `delta=+25.5`, `tau=35m`, `traffy_flood=33`
    5. **Cam `939`** (Mahadthai Intersection): `vuln=61.9`, `delta=+9.1`, `tau=50m`, `traffy_flood=408`

### Module 2.2: Corridors & Bidirectional Tidal Flow (`analyze_corridor_and_tidal.py`)
- **7 Curated Linear Corridors (`58` active cams; `42` off-corridor/non-linear cameras excluded):**
  - `Ratchadaphisek` (`18` cams, `8.08 km`), `Rama 5 Road` (`10` cams, `3.80 km`), `Phahon Yothin` (`9` cams incl. `277` Victory Monument, `6.61 km`), `Samsen Road` (`7` cams, `2.50 km`), `Chakkraphatdiphong Road` (`5` cams, `1.70 km`), `Naradhiwas Ratchanakharin Road` (`5` cams, `3.22 km`), `Phetchaburi Road` (`4` cams, `2.71 km`).
  - Excluded zones/outliers (`42` cams): `Thon Buri` (`14`), `Old Town - Dusit - Rama 5` non-linear outliers (`10`), `Phetchaburi` disconnected (`6`), `Naradhiwas` off-corridor (`5`), `Phahon Yothin` off-corridor (`4`), `East Bangkok` (`3`).
- **6 Bidirectional Footbridge Pairs (`3,600` paired 10-min frames; `98.7%–99.3%` pairing rate):**
  - `FB_01_LatPhrao_BigC` (`137`/`136`): `604` frames, `mean_imb=+0.354`, `|imb|>0.40`: `52.0%` (`congested>=40`: `43.5%` — strongest Reversible Lane candidate)
  - `FB_02_Phyathai2` (`178`/`179`): `602` frames, `mean_imb=+0.020`, `|imb|>0.40`: `39.4%` (`congested>=40`: `18.9%`)
  - `FB_03_Ratchada30` (`126`/`127`): `603` frames, `mean_imb=-0.176`, `|imb|>0.40`: `43.6%` (`congested>=40`: `23.5%`)
  - `FB_04_CriminalCourt` (`224`/`225`): `598` frames, `mean_imb=-0.084`, `|imb|>0.40`: `32.4%` (`congested>=40`: `22.6%`)
  - `FB_05_ChatuchakPark` (`176`/`177`): `604` frames, `mean_imb=-0.205`, `|imb|>0.40`: `34.3%` (`congested>=40`: `21.0%`)
  - `FB_06_WatSuwan` (`1132`/`1078`): `589` frames, `mean_imb=-0.129`, `|imb|>0.40`: `30.9%` (`congested>=40`: `21.6%`)

### Module 2.4: K-Means + PCA Behavioral Archetypes (`cluster_road_archetypes.py`)
- **Model:** `StandardScaler` -> `KMeans(n_clusters=4, random_state=42, n_init=20)` + 2D `PCA` on the `100 x 6` feature matrix (`morning_rush_score` `07:00–09:30`, `midday_score` `11:00–15:00`, `evening_rush_score` `16:30–19:30`, `weekend_weekday_ratio`, `motorcycle_share`, `heavy_vehicle_share`).
- **Diagnostics:** Overall **Silhouette Score = `0.2245`**; **PCA 2D Variance Explained = `58.3%`** (`PC1 = 37.1%`, `PC2 = 21.3%`).
- **4 Locked Urban Archetypes:**

| `cluster_id` | `n` | `archetype_label` | Morn / Mid / Eve | Wknd/Wkdy | Moto % | Heavy % | Avg POIs (500m) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `0` | `14` | **Outer Freight & Weekend Roads** | `39.8 / 35.0 / 48.4` | `1.03` | `14.5%` | **`13.7%`** | `16.9` |
| `1` | `32` | **All-Day Heavy Traffic** | **`67.8 / 61.4 / 71.0`** | `0.89` | `20.4%` | `6.8%` | `16.1` |
| `2` | `29` | **Weekday Evening Outbound** | `40.7 / 33.6 / 60.4` | **`0.80`** | `19.8%` | `7.3%` | `13.4` |
| `3` | `25` | **Central Motorcycle Intersections** | `46.5 / 36.4 / 52.4` | `0.92` | **`35.3%`** | `7.8%` | **`24.1`** |

---

## Verification Status
- `python run_pipeline.py --stage 04` (full) and `--sample` both exit `0` cleanly with `[PASS]` on all `DATA_CONTRACT.md` input checks.
- All 7 output Parquet files pass strict schema, dtype (`int64` `cam_id`, timezone-naive `datetime64[us]` `timestamp`), primary-key uniqueness, bounded-range, and Task 05 full-join (`60,029 × 44`, `0` nulls) validation.
