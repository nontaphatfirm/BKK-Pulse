# Task 06 Source Directory & Dashboard Guide (`06_bi_dashboard/src/`)

See full technical specification in [`../GOAL.md`](../GOAL.md) and data schemas in [`../../DATA_CONTRACT.md`](../../DATA_CONTRACT.md).

---

## 1. Quickstart (Local Launch)

```bash
# 1. Sync main branch
git checkout main
git pull origin main

# 2. Install dependencies & run Streamlit locally (from repo root)
pip install -r requirements.txt
streamlit run 06_bi_dashboard/src/app.py
```

---

## 2. Streamlit Community Cloud Deployment

This repository is pre-configured for one-click deployment on **Streamlit Community Cloud**:

- **Repository:** `nontaphatfirm/BKK-Pulse`
- **Branch:** `main`
- **Main file path:** `06_bi_dashboard/src/app.py`
- **Dependency resolution:**
  - [`06_bi_dashboard/src/requirements.txt`](requirements.txt) provides lightweight dashboard-only runtime dependencies (`streamlit`, `pandas`, `numpy`, `pyarrow`, `plotly`, `lightgbm`, `scikit-learn`, `Pillow`), avoiding heavy GPU/scraping packages (`torch`, `ultralytics`, `playwright`) in root [`requirements.txt`](../../requirements.txt).
  - [`packages.txt`](../../packages.txt) installs `libgomp1` required by LightGBM on Debian containers.
  - [`.streamlit/config.toml`](../../.streamlit/config.toml) applies the custom dark theme and typography (`Figtree` + `K2D`, `EB Garamond` + `Noto Serif Thai`).

---

## 3. Architecture & File Ownership Map

```text
06_bi_dashboard/src/
├── app.py                          # Entrypoint: 4-group / 9-page navigation, EN/TH switch & custom CSS/JS
├── requirements.txt                # Minimal Streamlit Community Cloud runtime dependencies
├── i18n.py                         # Bilingual EN/TH translator (`tr(en, th)`) + localized labels
├── ui_helpers.py                   # Cards, telemetry headers, image cropper (`load_display_frame_image`), plots
├── build_corridor_geometry.py      # Generates road-snapped `data/corridor_road_geometry.json`
├── tabs/
│   ├── tab1_live_pulse_map.py      # Live map (7-day + Next-30m AI forecast) & Future Trip Planner
│   ├── tab2_corridor_and_tidal.py  # Rush hours (corridors), In & out of town (tidal/CSV), Road types (K-Means)
│   ├── tab3_weather_and_ml.py      # Rain what-if simulator, Rain & air risk leaderboard, Model accuracy & TreeSHAP
│   └── tab4_network_health.py      # Camera health quality gate, Aug 27 blackout timeline & maintenance CSV export
├── data_loader.py                  # Cached Parquet loaders + sample fallback + LGBM feature builders
├── routing_engine.py               # Spatial radius / nearest-camera & corridor routing helpers
└── weather_service.py              # Weather/optical summary & monotonic What-If perturbation helpers
```

---

## 4. Data & Visual Assets Availability

- **Included directly in Git (ready on `main` & Streamlit Cloud):**
  - All Parquet outputs in `data/` and `Dataset_Clean_V1/` (including `data/traffy_complaints_dashboard_week.parquet` and `data/corridor_road_geometry.json`)
  - All serialized LightGBM models & schemas in `models/`
  - All 200 Median Background plates (`data/median_backgrounds/*.jpg`)
- **Gitignored (local/Google Drive optional):**
  - Raw/cleaned frames (`Dataset_Clean_V1/cctv_images/`) and annotated YOLO frames (`runs/annotated_frames/`, `runs/annotated_frames_v2_1/`).
  - The dashboard handles missing image folders gracefully with clean fallback states. To preview live CCTV snapshots inside the Live Map / Rain & Air Risk camera inspector, copy `Dataset_Clean_V1/cctv_images/` (or `runs/annotated_frames_v2_1/`) locally into those paths.

---

## 5. Core Guardrails & Verification Checklist

1. **No Data Leakage on 7-Day AI Forecast:**
   - The 30-minute live LightGBM Ensemble (`data/ml_forecast_predictions.parquet`) is strictly gated to **Held-Out Test dates (`2026-08-30` and `2026-08-31`)**. Train days (`2026-08-25..29`) show observed ground truth + anti-leakage notice (and LODO OOF Future Radar where applicable).
2. **Accurate Forecast Semantics ("Next-30m Average"):**
   - Both the AI forecaster and What-If simulator predict the **next-30-minute average Congestion Index** (`mean(t+10m, t+20m, t+30m)`), keeping both EN and TH labels explicit (`Next-30m Avg` / `ค่าเฉลี่ย 30 นาทีหน้า`), along with the V2.1 banner crop (`load_display_frame_image` in `ui_helpers.py`).
3. **Bilingual Switch & `AppTest` Verification:**
   Run from the repository root after edits:
   ```bash
   python -m py_compile 06_bi_dashboard/src/app.py 06_bi_dashboard/src/ui_helpers.py 06_bi_dashboard/src/i18n.py 06_bi_dashboard/src/data_loader.py 06_bi_dashboard/src/routing_engine.py 06_bi_dashboard/src/weather_service.py 06_bi_dashboard/src/build_corridor_geometry.py 06_bi_dashboard/src/tabs/*.py
   python -m pytest -v tests/test_pipeline_integrity.py
   python -c "from streamlit.testing.v1 import AppTest; at = AppTest.from_file('06_bi_dashboard/src/app.py', default_timeout=60).run(); assert not at.exception; at.segmented_control(key='app_lang').set_value('th').run(); assert not at.exception; print('Dashboard AppTest OK')"
   ```
