# Master Project Charter & Execution Roadmap (`GOAL.md`)

> **Project Title:** BKK-Pulse -- Spatio-Temporal Traffic Dynamics, Weather Vulnerability & CCTV Network Health Analytics  
> **Course:** 2110403 Data Science and Data Engineering (DSDE-CEDT)  
> **Team Size:** 6 Members *(Parallel Modular Workflow)*

---

## 1. Project Objectives

1. **Infrastructure Data Quality & Reliability Auditing:** Automatically detect, classify, and filter hardware/network failure modes across 100 BMA CCTV streams (`61,319` raw images) while diagnosing systemic network outages and camera maintenance priorities.
2. **Urban Context Enrichment via Web Scraping:** Augment visual traffic observations with meteorological records, city-wide air quality context (`PM2.5`, `NO2`, `CO`), surrounding 500m land-use Points of Interest (POIs), and citizen-reported monsoon complaints from Traffy Fondue.
3. **Physics-Informed Computer Vision & Traffic Engineering:** Overcome low-resolution (`352 x 288` px; `348 x 261` px on Cam `395`), low-light headlight glare, wet-road reflections, and static roadside false positives (e.g., motorcycle advertisement billboards) to derive standardized **Passenger Car Units (PCU)**, **Adaptive Composite Spatial Density**, and **Per-Camera Train-Fit P99 Normalized Congestion Scores (0-100, V2.2)**.
4. **Advanced Analytics, Human-Verified Rain GT & Predictive Modeling:** Audit active rainfall and wet-road conditions across all `699/699` camera-days (`range_labels.json`), build corridor space-time congestion matrices, analyze directional tidal imbalances for reversible-lane policy design, rank rainfall impact and recovery durations, cluster road archetypes (`StandardScaler` K-Means + 3D PCA), and predict 30-minute ahead congestion (LightGBM + Ensemble + SHAP + interactive What-If simulator).
5. **Interactive Decision-Support Dashboard:** Deliver an intuitive 4-tab Streamlit command center enabling city planners and network engineers to inspect traffic dynamics, simulate weather impacts, receive 30-minute gridlock alerts, and export actionable maintenance/policy schedules.

---

## 2. Course Grading Rubric Alignment (2110403 DSDE -- 15% Total Weight)

| Course Requirement | BKK-Pulse Implementation | Responsible Modules |
| :--- | :--- | :--- |
| **Required Task: Web Scraping** *(>= 3 Simple APIs OR >= 1 Interactive Website)* | **3 Simple APIs:** Open-Meteo Weather, OpenStreetMap Overpass POIs, Open-Meteo Air Quality; **Interactive Scraping:** Automated Playwright scraper + GeoJSON backfill for BMA Traffy Fondue monsoon hotspots | [`01_scraping_apis`](01_scraping_apis/GOAL.md), [`02_scraping_traffy_playwright`](02_scraping_traffy_playwright/GOAL.md) |
| **Component 1: Data Engineering (DE)** *(Cleansing, Preparation, Workflow Management)* | 5-Stage Automated Image Quality Gate; bilingual metadata repair (`district`, `corridor`, `direction`); batched day/night multi-expert YOLO ensemble, dual-regime Median Backgrounds, static/OSD/glare suppression, 100-camera reviewed Road ROIs (`15%` floor), Parquet/PyArrow contract & CLI orchestrator | [`run_pipeline.py`](run_pipeline.py), [`00_data_cleaning_and_qa`](00_data_cleaning_and_qa/GOAL.md), [`03_cv_yolo_pipeline`](03_cv_yolo_pipeline/GOAL.md) |
| **Component 2: Data Science (DS)** *(Analytics, Unsupervised & Supervised ML)* | PCU (`truck=1.5`) & train-fit Day/Night `P99` Congestion Index; 100% human-verified CCTV rain/wet-road ground truth (`visual_rain_flag`, `wet_road_flag`, `rain_severity_score`); Corridor Space-Time Heatmaps, Congested Tidal Flow & KM Rain Recovery; `StandardScaler` K-Means (`k=4`) + 3D PCA clustering; Option A real-time LightGBM/Ensemble `t + 30m` forecasting + Future Planner + TreeSHAP | [`04_ds_traffic_analytics`](04_ds_traffic_analytics/GOAL.md), [`05_ds_ml_forecasting`](05_ds_ml_forecasting/GOAL.md) |
| **Component 3: BI Dashboard** *(Interactive Visualization & Decision Support)* | **4-Tab Streamlit Command Center:** Map + 30-Min Early Warning & Camera Inspector (Tab 1); Corridor Shockwaves, Tidal Flow & K-Means Archetypes (Tab 2); CV Weather Vulnerability, Interactive What-If Simulator & SHAP (Tab 3); BMA CCTV Network Health Audit (Tab 4) | [`06_bi_dashboard`](06_bi_dashboard/GOAL.md) |
| **Component 4: Actionable Insights** *(Policy & Engineering Recommendations)* | Exportable **Reversible Lane** time windows (`.csv`); **Top 10 rain-vulnerable bottlenecks** combining CV rain/wet-road detection & Traffy flood hotspots; proactive 30-minute gridlock warnings; priority maintenance dispatch tickets (`.csv`) for faulty CCTV cameras and IP subnets | All Modules (`00`-`06`) |
| **Part 2: Submission Package (5%)** *(Due Sun 6 Dec 2026)* | 15-minute YouTube presentation video (data sources, architecture diagram, live dashboard & What-If demo); source code & PDF slides in shared Google Drive (`viewer` access on MyCourseVille); Discord `#project-showroom` post | All 6 Team Members |

---

## 3. End-to-End Architecture & Data Flow

```mermaid
flowchart TD
    subgraph RawSources["Raw Data & External Sources"]
        RAW_IMG["Dataset/cctv_images<br/>61,319 Raw Images | 100 Cameras"]
        RAW_META["Dataset/cctv_info.csv<br/>Raw Camera Metadata"]
        EXT_API["Open-Meteo Weather & Air Quality APIs<br/>+ OpenStreetMap Overpass API"]
        EXT_WEB["BMA Traffy Fondue Web Platform<br/>Playwright Interactive + GeoJSON"]
    end

    subgraph Task00["00_data_cleaning_and_qa (V2.1 Final Lock)"]
        CLEAN_SCRIPT["src/clean_dataset_v1.py<br/>5-Stage Image Quality Gate + Metadata Repair"]
        CLEAN_IMG["Dataset_Clean_V1/cctv_images/<br/>60,029 Valid ASCII-Renamed Images"]
        TBL_META["1. cctv_info_cleaned.parquet<br/>100 Cameras + Corridor + Direction"]
        TBL_MAN["2. image_quality_manifest.parquet<br/>61,319 Rows + Quality Status + Optical Stats"]
    end

    subgraph ParallelTracks["Phase 1: Parallel Execution Across 6 Team Members (+ Pranithi Tungmunkij Flex Support)"]
        T01["01_scraping_apis (Siravid Thongsook, Alangkorn Thongkhong)<br/>Weather + 500m OSM POIs + PM2.5/NO2"]
        T02["02_scraping_traffy_playwright (Siravid Thongsook, Alangkorn Thongkhong)<br/>Playwright + PostgREST Traffy Hotspots"]
        T03["03_cv_yolo_pipeline (Nontapat Auetrongjit)<br/>Multi-Expert Batch YOLO + Day/Night BG + Static Filter + Reviewed ROIs"]

        TBL_EXT["4. data/external_weather_poi.parquet<br/>Hourly Weather, Air Quality, POIs & Traffy Hotspots"]
        TBL_SAMPLE["3a. data/vehicle_counts_sample.parquet<br/>5-Camera Pilot Dataset for Immediate DS/BI Dev"]
        TBL_VEH["3b. data/vehicle_counts.parquet<br/>Full 60,029-Frame Vehicle Counts & Occupancy"]

        T04["04_ds_traffic_analytics (Sira Tongsima)<br/>PCU, P99 CI V2.2, Space-Time, Tidal, Human Rain GT & K-Means"]
        T05["05_ds_ml_forecasting (Sira Tongsima, Nontapat Auetrongjit)<br/>LightGBM (t+30m) Forecaster + What-If Model + SHAP"]
        T06["06_bi_dashboard (Chawin Sinman)<br/>Streamlit 4-Tab Command Center"]
    end

    RAW_IMG --> CLEAN_SCRIPT
    RAW_META --> CLEAN_SCRIPT
    CLEAN_SCRIPT --> CLEAN_IMG
    CLEAN_SCRIPT --> TBL_META
    CLEAN_SCRIPT --> TBL_MAN

    EXT_API --> T01
    EXT_WEB --> T02
    T01 --> TBL_EXT
    T02 --> TBL_EXT

    CLEAN_IMG --> T03
    TBL_MAN --> T03
    T03 -->|"Day-1 Fast Track"| TBL_SAMPLE
    T03 -->|"Full GPU Batch"| TBL_VEH

    CLEAN_IMG -.->|"CV rain & wet-road pass"| T04
    TBL_META --> T04
    TBL_MAN --> T04
    TBL_EXT --> T04
    TBL_SAMPLE -.->|"Initial code dev"| T04
    TBL_VEH --> T04

    TBL_META --> T05
    TBL_EXT --> T05
    TBL_SAMPLE -.->|"Initial code dev"| T05
    TBL_VEH --> T05
    T04 --> T05

    TBL_META --> T06
    TBL_MAN --> T06
    TBL_EXT --> T06
    T04 --> T06
    T05 --> T06
```

---

## 4. Phased Execution Strategy (Zero-Bottleneck Workflow)

To prevent downstream Data Science (`04`, `05`) and BI Dashboard (`06`) members from waiting on full Computer Vision inference across all 60,029 images, the project executes in three structured phases:

### Phase 0: Baseline Cleaning Verification & 5-Camera Pilot Generation *(Completed)*
1. **Baseline Cleaning V1 (Completed):** [`00_data_cleaning_and_qa/src/clean_dataset_v1.py`](00_data_cleaning_and_qa/src/clean_dataset_v1.py) processed all 61,319 images into [`Dataset_Clean_V1/`](Dataset_Clean_V1/README.md).
2. **Distributed Image & Metadata QA (`V2.1` Final Lock — Completed):** All 6 members (**Siravid Thongsook**, **Alangkorn Thongkhong**, **Nontapat Auetrongjit**, **Sira Tongsima**, **Pranithi Tungmunkij**, **Chawin Sinman**) audited their assigned batches (`100/100` `[x]`), resolved `CHG-B4-02` (`181` `manual_excluded` frames -> `60,029` valid frames, `0` warnings), and refined camera metadata entries in `PR #12` / `V2.1` (`23 Inbound / 18 Outbound / 59 "None"`, `4` Old Town coords `411–414`).
3. **5-Camera Pilot Dataset (`data/vehicle_counts_sample.parquet` — Completed):** `2,929` rows across the 5 pilot cameras (`26`, `136`, `137`, `150`, `546`) exported and verified against [`DATA_CONTRACT.md`](DATA_CONTRACT.md).

### Phase 1: Parallel Track Development *(All Tasks 00–06 Completed)*
- **Siravid Thongsook (`@siravidthongsook`) & Alangkorn Thongkhong (`@kkooAAA`) (`01_scraping_apis` & `02_scraping_traffy_playwright` — Completed):** Built and merged `data/weather_air_poi.parquet` (`16,800 x 14`), `data/traffy_camera_counts.parquet` (`100 x 7`, all-within-1km), `data/external_weather_poi.parquet` (`16,800 x 17`, trailing 7-day as-of within-1km Traffy counts), and `data/traffy_provenance.json` (`190` pages, `complete: true`), plus gitignored `data/traffy_complaints_near_cctv.parquet` (`70,886` within-1km matches across `100` cameras).
- **Nontapat Auetrongjit (`@nontaphatfirm`) (`03_cv_yolo_pipeline` — Completed):** Executed batched multi-expert day/night YOLO ensemble inference across all `60,029` valid `V2.1` frames, producing uniform-PCU (`truck=1.5`), ROI-bounded (`max=1.0`) `data/vehicle_counts.parquet` (`60,029 x 13`), `data/vehicle_counts_sample.parquet`, `data/camera_rois.json` (`100/100` reviewed), `200` day/night plates in `data/median_backgrounds/`, and `workspace/gt_audit_template.csv` (`40` stratified frames for manual GT precision/recall check).
- **Sira Tongsima (`@theme222`) & Nontapat Auetrongjit (`@nontaphatfirm`) (`04_ds_traffic_analytics` & `05_ds_ml_forecasting` — Completed):** Delivered Task 04 analytics (train-fit P99 Congestion Index, human-verified rain ground truth + weekend-controlled KM recovery + BH-FDR, congested-gated tidal flow, `StandardScaler` + Hungarian K-Means clusters) and Task 05 Option A real-time LightGBM/Ensemble `t+30m` forecasting (`R²=0.6709, MAE=8.59, RMSE=11.28`), monotonic Future Planner (`LODO R²=0.6292, MAE=9.21, P80 coverage=0.7979`), and exact TreeSHAP (`57` CV-pruned features from `138` candidates).
- **Chawin Sinman (`@moaqilo`) (`06_bi_dashboard` — Completed):** Delivered the 4-Group / 9-Page Bilingual (`EN / ไทย`) Streamlit Command Center (`Live map`, `Trip planner`, `Rush hours`, `In & out of town`, `Road types`, `Rain what-if`, `Rain & air risk`, `Model accuracy`, `Camera health`) wired to Option A LightGBM models, Future Planner OOF Radar, road-snapped corridor geometry, custom dark theme (`.streamlit/config.toml`), and Streamlit Community Cloud deployment config.
- **Pranithi Tungmunkij (`@Pranithi-New`) (Cross-Module Support):** Flexibly joined priority modules (`04`–`06`) for implementation, integration, and QA.

### Phase 2: System Integration & Final Presentation (By Sun 6 Dec 2026)
- Run `python run_pipeline.py --check-contract --strict` to verify all Parquet schemas against [`DATA_CONTRACT.md`](DATA_CONTRACT.md).
- Perform end-to-end QA on the 4-tab Streamlit dashboard (including CSV exports & What-If Simulator).
- Record the **15-minute YouTube presentation video**, prepare PDF slides, upload to Google Drive (`viewer` access), submit via MyCourseVille, and post in Discord `#project-showroom`.

---

## 5. Team Kickoff Checklist

- [x] **1. Project Walkthrough:** Review [`README.md`](README.md), [`Info/EDA.md`](Info/EDA.md), and [`Info/2110403_2026s1_Project_CEDT.pdf`](Info/2110403_2026s1_Project_CEDT.pdf).
- [x] **2. Phase 0 Cleaning Review:** Inspect [`Dataset_Clean_V1/README.md`](Dataset_Clean_V1/README.md) and complete the 6 batches in [`00_data_cleaning_and_qa/CAMERA_AUDIT_CHECKLIST.md`](00_data_cleaning_and_qa/CAMERA_AUDIT_CHECKLIST.md).
- [x] **3. Role Assignment (`01`-`06`):** Each member opens their respective `0X_<module_name>/GOAL.md` specification and creates their feature branch per [`CONTRIBUTING.md`](CONTRIBUTING.md).
- [x] **4. Data Contract Sign-Off:** Review [`DATA_CONTRACT.md`](DATA_CONTRACT.md) primary keys (`cam_id`, `timestamp`), column names, and edge cases.
- [ ] **5. Milestones:**
  - [x] **Milestone 1 (Sun 15 Nov 2026):** MCV group registration + Phase 0 Camera Audit Checklist + `data/vehicle_counts_sample.parquet`.
  - [x] **Milestone 2 (Wed 18 – Fri 20 Nov 2026):** Deliver full `data/external_weather_poi.parquet` (Tasks 01 & 02) and `data/vehicle_counts.parquet` (Task 03) on `V2.1`.
  - [x] **Milestone 3 (Implementation — Tasks 04–06):** Deliver analytical & CV weather tables (Task 04), LightGBM + Future Planner + SHAP (Task 05), and integrated 4-Group / 9-Page bilingual Streamlit dashboard (Task 06).
  - [ ] **Milestone 4 (Final Submission Package — By Sun 6 Dec 2026):** Record 15-min YouTube presentation (Unlisted/Public), export presentation slides (PDF) + source code ZIP to Google Drive (`viewer` access for anyone), submit on MyCourseVille, and share in Discord `#project-showroom`.
