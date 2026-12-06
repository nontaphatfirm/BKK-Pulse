# BKK-Pulse: Bangkok Urban Mobility, Weather Vulnerability & CCTV Network Analytics

![Course](https://img.shields.io/badge/Course-2110403_DSDE-blue.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)
![Data Engineering](https://img.shields.io/badge/Data_Engineering-Parquet_%7C_PyArrow-orange.svg)
![Computer Vision](https://img.shields.io/badge/Computer_Vision-YOLOv11_%7C_YOLO26-008080.svg)
![Dashboard](https://img.shields.io/badge/BI_Dashboard-Streamlit-FF4B4B.svg)

> **End-to-End Urban Mobility Intelligence & Infrastructure Reliability Platform for the Bangkok Metropolitan Administration (BMA) CCTV Network**  
> **Course:** 2110403 Data Science and Data Engineering (DSDE-CEDT) -- Faculty of Engineering, Chulalongkorn University

---

## 1. Executive Summary

**BKK-Pulse** is a modular Data Engineering, Computer Vision, and Data Science platform that transforms **61,319 time-series CCTV snapshots** across **100 cameras in Bangkok** (captured at ~10-minute intervals between **August 25-31, 2026**, `06:00-21:00`) into actionable urban traffic intelligence and automated infrastructure maintenance audits.

Rather than treating vehicle detection as a naive bounding-box counting exercise, **BKK-Pulse** addresses real-world physical, optical, and sensor anomalies through four engineering pillars:

1. **Automated Image Quality Gate & Network Health Auditing ([`00_data_cleaning_and_qa/`](00_data_cleaning_and_qa/GOAL.md)):** A 5-stage deterministic image quality filter that isolates blank sensor drops (`white_error`), RTSP pipeline crashes (`no_signal_error`), YUV/P-frame codec corruptions (`corrupt_color`), and frozen camera buffers (`frozen`), combined with Peer QA visual sweeps (`manual_excluded`) and spatial metadata / bilingual location reconciliation (`61,319` raw -> `60,029` valid images in `V2.1`).
2. **Multi-Source Urban Context Acquisition ([`01_scraping_apis/`](01_scraping_apis/GOAL.md) & [`02_scraping_traffy_playwright/`](02_scraping_traffy_playwright/GOAL.md)):** Programmatic ingestion of hourly meteorological records (Open-Meteo Archive), city-wide urban air quality context (`PM2.5`, `NO2`, `CO`), surrounding 500m land-use Points of Interest (OpenStreetMap Overpass API), and citizen-reported monsoon flood/traffic hotspots (BMA Traffy Fondue via Playwright browser automation + GeoJSON API).
3. **Computer Vision & Spatio-Temporal Feature Engineering ([`03_cv_yolo_pipeline/`](03_cv_yolo_pipeline/GOAL.md)):** High-throughput batched multi-expert vehicle detection across `60,029` valid frames (6-weight day/night ensemble: `UVH-26`, `VisDrone-11x/26l`, `BDD100K-26m`, `YOLO26x`, `YOLO11x`, unified into `4` canonical classes with `3W -> car`), augmented by day/night Median Background subtraction (`foreground_ratio`), static/OSD/glare suppression (`filtered_static_boxes`), and 100-camera reviewed Road ROI masking (`data/camera_rois.json`, `>= 15%` frame floor) producing `data/vehicle_counts.parquet`.
4. **Traffic Engineering Analytics, Human-Verified Rain Ground Truth, ML Forecasting & BI Command Center ([`04_ds_traffic_analytics/`](04_ds_traffic_analytics/GOAL.md), [`05_ds_ml_forecasting/`](05_ds_ml_forecasting/GOAL.md), [`06_bi_dashboard/`](06_bi_dashboard/GOAL.md)):** Standardized Passenger Car Unit (`PCU`), low-light/glare-adaptive composite density, **100% human-verified CCTV rain & wet-road ground truth** (`visual_rain_flag`, `wet_road_flag`, `rain_severity_score` kept strictly in Module `04` analytics per Option A), train-fit `P99` Congestion Index modeling, corridor space-time congestion analysis, congestion-gated reversible-lane tidal flow analysis, weekend-controlled & censoring-aware rainfall recovery quantification, `StandardScaler` K-Means behavioral clustering, leak-free 30-minute ahead LightGBM/Ensemble forecasting (`57` CV-pruned real-time features from `138` candidates) + Future Trip Planner with interactive **What-If simulation** and SHAP explainability, and a 4-tab Streamlit decision-support command center.

---

## 2. System Architecture Overview

```mermaid
flowchart LR
    RAW["Raw BMA CCTV<br/>61,319 Images | 100 Cameras"] --> T00["00: Data Cleaning & QA<br/>60,029 Valid Frames + Metadata"]
    T00 --> T03["03: CV & YOLO Pipeline<br/>Vehicle Counts + Median BG + ROI"]
    API["Open-Meteo & OSM APIs"] --> T01["01: API Scraping"]
    WEB["BMA Traffy Fondue"] --> T02["02: Playwright Scraping"]
    T01 --> EXT["External Context<br/>Weather | POIs | Hotspots"]
    T02 --> EXT
    T00 --> T04["04: Traffic & Rain Analytics<br/>P99 | Tidal | Human Rain GT | K-Means"]
    T03 --> T04
    T03 --> T05["05: ML Forecasting<br/>LightGBM t+30m + Future Planner + SHAP"]
    T04 --> T05
    EXT --> T04
    EXT --> T05
    T00 --> T06["06: Streamlit 4-Tab<br/>Command Center"]
    T04 --> T06
    T05 --> T06
```

---

## 3. Team Roster & Module Directory (Parallel Task Architecture)

### Team Ownership & Roles

| Member | GitHub | Primary Modules & Responsibilities | Phase 0 Audit Batch |
| :--- | :--- | :--- | :--- |
| **Siravid Thongsook** | [@siravidthongsook](https://github.com/siravidthongsook) | `01_scraping_apis`, `02_scraping_traffy_playwright` *(Weather, POIs, Air Quality & Traffy Fondue)* | [Batch 1 -- Ratchadaphisek (17)](00_data_cleaning_and_qa/CAMERA_AUDIT_CHECKLIST.md) |
| **Alangkorn Thongkhong** | [@kkooAAA](https://github.com/kkooAAA) | `01_scraping_apis`, `02_scraping_traffy_playwright` *(Weather, POIs, Air Quality & Traffy Fondue)* | [Batch 2 -- Phahon/Lat Phrao/East (16)](00_data_cleaning_and_qa/CAMERA_AUDIT_CHECKLIST.md) |
| **Nontapat Auetrongjit** | [@nontaphatfirm](https://github.com/nontaphatfirm) | `03_cv_yolo_pipeline`, `05_ds_ml_forecasting` *(YOLO + Median BG + ROI, LightGBM Forecasting)* | [Batch 3 -- Sathon/Pathum Wan (17)](00_data_cleaning_and_qa/CAMERA_AUDIT_CHECKLIST.md) |
| **Sira Tongsima** | [@theme222](https://github.com/theme222) | `04_ds_traffic_analytics`, `05_ds_ml_forecasting` *(PCU/P99 V2.2, Tidal, Human Rain GT, K-Means, LightGBM)* | [Batch 4 -- Phetchaburi/Thon Buri (17)](00_data_cleaning_and_qa/CAMERA_AUDIT_CHECKLIST.md) |
| **Chawin Sinman** | [@moaqilo](https://github.com/moaqilo) | `06_bi_dashboard` *(4-Tab Streamlit BI Command Center & Storytelling)* | [Batch 6 -- Historic Old Town (16)](00_data_cleaning_and_qa/CAMERA_AUDIT_CHECKLIST.md) |
| **Pranithi Tungmunkij** | [@Pranithi-New](https://github.com/Pranithi-New) | Cross-Module Support *(เติมเต็มส่วนอื่นๆ และสามารถ join เข้าช่วยได้ทุกโมดูล)* | [Batch 5 -- Dusit/Rama 5/Samsen (17)](00_data_cleaning_and_qa/CAMERA_AUDIT_CHECKLIST.md) |

### Task Directories (`00_` through `06_`)

This repository is organized into **seven self-contained task directories (`00_` through `06_`)**, orchestrated centrally by [`run_pipeline.py`](run_pipeline.py). Each module has its own `GOAL.md` specification and `src/` directory so all **6 team members** can develop and test in parallel:

| Module | Owner(s) | Core Scope & Deliverables | Specification | Code / Entrypoint | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`00_data_cleaning_and_qa/`** | All 6 *(Phase 0)* | 5-Stage Image Quality Gate + Peer QA (`61,319` -> `60,029` valid) & 100-cam metadata | [`GOAL.md`](00_data_cleaning_and_qa/GOAL.md) / [`Checklist`](00_data_cleaning_and_qa/CAMERA_AUDIT_CHECKLIST.md) | [`clean_dataset_v1.py`](00_data_cleaning_and_qa/src/clean_dataset_v1.py) | `V2.1 Locked (100/100 QA)` |
| **`01_scraping_apis/`** | **Siravid Thongsook**, **Alangkorn Thongkhong** *(+ Pranithi Tungmunkij support)* | **3 Simple APIs:** Open-Meteo Weather, OSM Overpass POIs (500m), Open-Meteo Air Quality | [`GOAL.md`](01_scraping_apis/GOAL.md) | [`fetch_weather_air_poi.py`](01_scraping_apis/src/fetch_weather_air_poi.py) | `Complete (16,800 rows)` |
| **`02_scraping_traffy_playwright/`** | **Siravid Thongsook**, **Alangkorn Thongkhong** *(+ Pranithi Tungmunkij support)* | **Interactive Playwright:** BMA Traffy Fondue flood/traffic monsoon hotspots & spatial matching | [`GOAL.md`](02_scraping_traffy_playwright/GOAL.md) | [`fetch_traffy_geojson.py`](02_scraping_traffy_playwright/src/fetch_traffy_geojson.py) | `Complete (70,886 matched)` |
| **`03_cv_yolo_pipeline/`** | **Nontapat Auetrongjit** *(+ Pranithi Tungmunkij support)* | Batched multi-expert YOLO (`day/night`), Median BG, Static/ROI Filter (`60,029` frames) | [`GOAL.md`](03_cv_yolo_pipeline/GOAL.md) | [`run_batch_cv_pipeline.py`](03_cv_yolo_pipeline/src/run_batch_cv_pipeline.py) | `Complete (60,029 rows)` |
| **`04_ds_traffic_analytics/`** | **Sira Tongsima** *(+ Pranithi Tungmunkij support)* | PCU (`truck=1.5`), Perspective-Debiased `P99` Congestion Index (`V2.2`), Corridor Space-Time, Congested Tidal Flow, Human Rain GT & KM Recovery, `StandardScaler` K-Means | [`GOAL.md`](04_ds_traffic_analytics/GOAL.md) | [`run_traffic_analytics.py`](04_ds_traffic_analytics/src/run_traffic_analytics.py) | `Complete (60,029 rows, CI V2.2)` |
| **`05_ds_ml_forecasting/`** | **Sira Tongsima**, **Nontapat Auetrongjit** *(+ Pranithi Tungmunkij support)* | Option A Real-Time `t + 30m` LightGBM/Ensemble (`57` CV-pruned features), Future Planner (`29` features) + P80 Risk & TreeSHAP | [`GOAL.md`](05_ds_ml_forecasting/GOAL.md) | [`train_lgbm_forecaster.py`](05_ds_ml_forecasting/src/train_lgbm_forecaster.py) | `Complete (R²=0.6709 / MAE=8.59)` |
| **`06_bi_dashboard/`** | **Chawin Sinman** *(+ Pranithi Tungmunkij support)* | 4-Group / 9-Page Bilingual Streamlit Command Center (Traffic Map & Trip Planner, Corridors/Tidal/Archetypes, Weather What-If & ML, CCTV Health) | [`GOAL.md`](06_bi_dashboard/GOAL.md) | [`app.py`](06_bi_dashboard/src/app.py) | `Complete (4-Group / 9-Page Bilingual App)` |

---

## 4. Core Governance & Reference Documents

- [`GOAL.md`](GOAL.md) -- Master Project Charter, course grading rubric alignment (15% weight), end-to-end data flow, and execution schedule.
- [`DATA_CONTRACT.md`](DATA_CONTRACT.md) -- Strict Parquet schemas, data types, primary keys, and integration snippet shared across all modules.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) -- Git branching workflow, repository hygiene, and coding conventions.
- [`data/README.md`](data/README.md) -- Intermediate and production Parquet artifact catalog.
- [`Dataset_Clean_V1/README.md`](Dataset_Clean_V1/README.md) -- Automated Phase 0 quality gate audit summary.
- [`Info/EDA.md`](Info/EDA.md) -- Exploratory Data Analysis findings on metadata anomalies, camera failures, and optical challenges.
- [`docs/README.md`](docs/README.md) -- Standalone interactive HTML handbooks & presentation storyboard ([`BKK_Pulse_Project_Presentation.html`](docs/BKK_Pulse_Project_Presentation.html), [`BKK_Pulse_Team_Guide.html`](docs/BKK_Pulse_Team_Guide.html)).
- [`tests/test_pipeline_integrity.py`](tests/test_pipeline_integrity.py) -- End-to-end automated integrity & regression test suite (`pytest`) across Modules `00`–`06`.

---

## 5. Repository Structure

```text
Data_Science_Project/
├── README.md                              # Project overview & module navigation index
├── GOAL.md                                # Master project charter, rubric alignment & roadmap
├── DATA_CONTRACT.md                       # Shared Parquet table schemas & integration rules
├── CONTRIBUTING.md                        # Team Git workflow, branching & coding conventions
├── run_pipeline.py                        # End-to-end pipeline orchestrator & DATA_CONTRACT validator
├── requirements.txt                       # Full Python dependencies across all 6 tracks
├── packages.txt                           # Debian runtime dependency (`libgomp1`) for Streamlit Cloud
├── .gitattributes                         # Line-ending rules (LF for serialized LightGBM `.txt` models)
├── .gitignore                             # Git exclusion rules for large raw datasets & YOLO weights
├── .streamlit/                            # Custom dark theme & bilingual typography (`config.toml`)
│
├── 00_data_cleaning_and_qa/               # [Phase 0 - All Members] Image Quality Gate & Metadata QA
│   ├── GOAL.md                            # 5-stage cleaning pipeline & review protocol
│   ├── CAMERA_AUDIT_CHECKLIST.md          # 100-camera verification matrix split across 6 members
│   └── src/
│       ├── README.md                      # Usage guide for data cleaning scripts
│       └── clean_dataset_v1.py            # Production script generating Dataset_Clean_V1/
│
├── 01_scraping_apis/                      # [Task 01 - Siravid Thongsook, Alangkorn Thongkhong] Weather, OSM POI & Air Quality APIs
│   ├── GOAL.md                            # Task 01 technical spec & completed DoD checklist
│   └── src/
│       ├── README.md                      # Module architecture & CLI run commands
│       ├── fetch_weather_air_poi.py       # Batched Open-Meteo weather/AQ + POI table builder
│       └── fetch_pois_overpass.py         # Single-bbox Overpass QL query + 150m cross-type dedupe
├── 02_scraping_traffy_playwright/         # [Task 02 - Siravid Thongsook, Alangkorn Thongkhong] Interactive Traffy Fondue Scraping
│   ├── GOAL.md                            # Task 02 course specification & completed DoD checklist
│   ├── README.md                          # Production schema, completeness gate & V2.1 snapshot
│   ├── artifacts/                         # Playwright step screenshots, XHR logs & tag audit CSVs
│   └── src/
│       ├── README.md                      # Script roles & rebuild guide
│       ├── fetch_traffy_geojson.py        # PostgREST crawl, cache segment gate & nearest-cam match
│       ├── merge_external_dataset.py      # Trailing 7-day as-of counts -> Table 4 parquet
│       ├── scrape_traffy_playwright.py    # Interactive Playwright XHR & screenshot capture
│       ├── audit_categories.py            # Cache type-label audit CSV generator
│       └── category_map.json              # Explicit 98-tag flood / traffic / other map
├── 03_cv_yolo_pipeline/                   # [Task 03 - Nontapat Auetrongjit] Computer Vision & Feature Pipeline
│   ├── GOAL.md                            # Task 03 technical spec, pipeline rules & completed DoD checklist
│   ├── PIPELINE_ARCHITECTURE.md           # Full 8-stage CV architecture, formulas, ROI/BG prep & results
│   ├── Colab_A100_Batch_Detection.ipynb   # Resumable Google Colab A100/L4/T4 execution notebook
│   └── src/
│       ├── README.md                      # Production usage & completeness verification summary
│       ├── robust_detector.py             # 6-weight day/night ensemble + optical/ROI/BG gates + predict_batch
│       ├── run_batch_cv_pipeline.py       # Production Stage 03 CLI runner & DATA_CONTRACT Parquet exporter
│       ├── run_v2_1_overnight_upgrade.py  # V2.1 60k high-pass FG + night/Cam1815 detection upgrade runner
│       ├── generate_initial_rois.py       # Automated SAM 2.1 + traffic-cue Road ROI generator
│       ├── edit_camera_rois.py            # Interactive GUI ROI editor (`data/camera_rois.json`)
│       ├── evaluate_edge_cases.py         # 100-camera stratified edge-case benchmark (203 frames)
│       ├── prepare_gt_audit.py            # 40-frame stratified manual GT audit template & scorer
│       └── predict_yolo26x.py             # Single-image CLI/GUI detector (ensemble/SAHI/NMS)
├── 04_ds_traffic_analytics/               # [Task 04 - Sira Tongsima] Spatio-Temporal Analytics, CV Rain & Clustering
│   ├── GOAL.md                            # Task 04 analytics spec & completed DoD checklist
│   ├── rain_label_tool/                   # 699/699 camera-day human rain & wet-road labeling tool + GT JSON
│   └── src/                               # PCU/P99 CI, corridor/tidal flow, KM recovery & K-Means scripts
├── 05_ds_ml_forecasting/                  # [Task 05 - Sira Tongsima, Nontapat Auetrongjit] Short-Term Traffic Forecasting (ML)
│   ├── GOAL.md                            # Task 05 ML spec, Option A rules & completed DoD checklist
│   └── src/                               # Lag builder, LightGBM/Ensemble, Future Planner & TreeSHAP
├── 06_bi_dashboard/                       # [Task 06 - Chawin Sinman] Interactive Streamlit BI Dashboard
│   ├── GOAL.md                            # Task 06 dashboard spec & completed DoD checklist
│   └── src/                               # 4-group / 9-page bilingual Streamlit app + cloud `requirements.txt`
│   # Note: Pranithi Tungmunkij (@Pranithi-New) supports & joins across modules as needed
│
├── data/                                  # Canonical Parquet tables, ROIs, corridor geometry & 200 median BGs
├── docs/                                  # Standalone HTML project handbook & presentation storyboard
├── Info/                                  # Course specification PDF, EDA report & design notes
├── tests/                                 # Automated pipeline & schema integrity test suite (`pytest`)
├── models/                                # Tracked LightGBM production models & schemas (5 files); `.pt` weights gitignored
├── Dataset/                               # (Gitignored) Raw BMA CCTV dataset (61,319 images)
└── Dataset_Clean_V1/                      # Cleaned dataset & manifest tables generated by Task 00 (Google Drive QA Ready)
    ├── README.md                          # V2.1 cleaning summary, Batch 1-6 QA checklist & workflow rules
    ├── CLEANING_CHANGELOG.md              # Mandatory version history & change ledger for final report
    ├── cleaning_summary.json              # Machine-readable quality gate metrics
    ├── cctv_info_cleaned.parquet          # Cleaned & enriched metadata for 100 cameras
    ├── image_quality_manifest.parquet     # Frame-level quality & optical stats for 61,319 frames
    └── cctv_images/                       # (Gitignored) 60,029 valid ASCII-renamed images
```

---

## 6. Quickstart & Environment Setup

```bash
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell
# source .venv/bin/activate     # macOS / Linux

# 2. Install project dependencies
pip install -r requirements.txt

# 3. Install Chromium browser binary (required for Task 02 Playwright scraper)
playwright install chromium

# 4. Validate existing Parquet tables & Traffy provenance against DATA_CONTRACT.md
python run_pipeline.py --check-contract --strict

# 5. Run end-to-end pipeline (pilot 5-camera sample mode or full 100-camera mode)
python run_pipeline.py --sample
python run_pipeline.py --all

# 6. Run single-image interactive / CLI YOLO vehicle detector (Task 03)
python 03_cv_yolo_pipeline/src/predict_yolo26x.py --list-models

# 7. Launch the 4-Group / 9-Page Streamlit BI Dashboard (Task 06)
streamlit run 06_bi_dashboard/src/app.py

# 8. Run integrity tests across Modules 00-06
python -m pytest -v tests/test_pipeline_integrity.py
```

> **Streamlit Community Cloud:** Deploy directly from branch `main` with main file path `06_bi_dashboard/src/app.py` (uses [`06_bi_dashboard/src/requirements.txt`](06_bi_dashboard/src/requirements.txt), [`packages.txt`](packages.txt), and [`.streamlit/config.toml`](.streamlit/config.toml)).
