# Task 06 Source Directory & UX/UI Handoff Guide (`06_bi_dashboard/src/`)

See full technical specification in [`../GOAL.md`](../GOAL.md) and data schemas in [`../../DATA_CONTRACT.md`](../../DATA_CONTRACT.md).

---

## 1. Quickstart for Teammates (Git + Local Launch)

1. **Pull latest changes & create your own UI branch** *(never commit or push directly to `main`)*:
   ```bash
   git fetch origin
   git checkout feat/05-ds-ml-forecasting   # or main after PR is merged
   git pull
   git checkout -b feat/06-bi-dashboard-ui
   ```
2. **Install dependencies & run Streamlit locally** (from repo root):
   ```bash
   pip install -r requirements.txt
   streamlit run 06_bi_dashboard/src/app.py
   ```

---

## 2. Architecture & File Ownership Map

```text
06_bi_dashboard/src/
├── app.py                          # [UI SAFE] Entrypoint: top navigation (9 pages in 4 groups), EN/TH switch
├── i18n.py                         # [UI SAFE] Bilingual EN/TH translator (`tr(en, th)`) + labels
├── ui_helpers.py                   # [UI SAFE] Cards, telemetry headers, image cropper (`load_display_frame_image`), plots
├── tabs/
│   ├── tab1_live_pulse_map.py      # [UI SAFE] 7-day map, 30-min AI next-30m avg forecast, Future Planner & inspector
│   ├── tab2_corridor_and_tidal.py  # [UI SAFE] Corridor shockwaves, reversible-lane footbridges, K-Means archetypes
│   ├── tab3_weather_and_ml.py      # [UI SAFE] Rain What-If simulator, Rain Resilience leaderboard, Backtest & TreeSHAP
│   └── tab4_network_health.py      # [UI SAFE] CCTV network quality gate, blackout timeline & maintenance CSV export
├── data_loader.py                  # [DATA/ML LOGIC — PRESERVE] Cached Parquet loaders + sample fallback + LGBM feature builders
├── routing_engine.py               # [DATA/ML LOGIC — PRESERVE] Spatial radius / nearest-camera helpers
└── weather_service.py              # [DATA/ML LOGIC — PRESERVE] Weather/optical summary & what-if perturbation helpers
```

> [!TIP]
> **Where to focus UX/UI work:** Feel free to redesign layout, CSS/theming, spacing, typography, Plotly styling, card hierarchy, and copy inside **`app.py`**, **`ui_helpers.py`**, **`i18n.py`**, and **`tabs/tab1..tab4`**. Avoid altering ML feature/loader signatures in **`data_loader.py`**, **`routing_engine.py`**, or **`weather_service.py`** unless coordinated with the DS/ML owners.

---

## 3. Data & Visual Assets Availability

- **Included directly in Git (ready after `git pull`):**
  - All Parquet outputs in `data/` and `Dataset_Clean_V1/`
  - All serialized LightGBM models & schemas in `models/`
  - All 200 Median Background plates (`data/median_backgrounds/*.jpg`)
- **Gitignored (local/Google Drive optional):**
  - Raw/cleaned frames (`Dataset_Clean_V1/cctv_images/`) and annotated YOLO frames (`runs/annotated_frames/`, `runs/annotated_frames_v2_1/`).
  - The dashboard handles missing image folders gracefully with clean fallback states. To preview live CCTV snapshots inside Tab 1 / Tab 3, copy `Dataset_Clean_V1/cctv_images/` (or `runs/annotated_frames_v2_1/`) from the team Google Drive into those paths locally.

---

## 4. Core Guardrails to Preserve During UI Redesign

1. **No Data Leakage on 7-Day AI Forecast (Tab 1):**
   - Keep the 30-minute live LightGBM Ensemble (`data/ml_forecast_predictions.parquet`) gated to **Held-Out Test dates (`2026-08-30` and `2026-08-31`)**. Train days (`2026-08-25..29`) intentionally show observed ground truth + anti-leakage info (or LODO OOF Future Radar where applicable).
2. **Accurate Forecast Semantics ("Next-30m Average"):**
   - The AI forecaster & What-If simulator predict the **next-30-minute average Congestion Index** (`mean(t+10m, t+20m, t+30m)`), **not** a single isolated snapshot at exact `+30m`. Keep both EN and TH labels clear on this (`Next-30m Avg` / `ค่าเฉลี่ย 30 นาทีหน้า (t+10..t+30)`), along with the V2.1 banner crop (`load_display_frame_image` in `ui_helpers.py`) so stale banner text never contradicts live `V2.2` metrics.
3. **Bilingual Default & Streamlit State Rule:**
   - Default language is **English** (`index=0`) with the top-right `🇬🇧 EN / 🇹🇭 ไทย` switcher (`key="app_lang"`).
   - Always pass user-facing strings through `tr(en, th)`.
   - When using localized labels in Streamlit `selectbox`/`radio`, **pre-compute a plain label mapping dict at render time** instead of reading `st.session_state` inside a lazy `format_func` lambda (prevents stale labels and `AppTest` issues).

---

## 5. Pre-Push Checklist for UX/UI PRs

Run from the repository root before pushing your `feat/06-bi-dashboard-ui` branch:

```bash
python -m py_compile 06_bi_dashboard/src/app.py 06_bi_dashboard/src/ui_helpers.py 06_bi_dashboard/src/i18n.py 06_bi_dashboard/src/tabs/*.py
python -m pytest -v tests/test_pipeline_integrity.py
python -c "from streamlit.testing.v1 import AppTest; at = AppTest.from_file('06_bi_dashboard/src/app.py', default_timeout=60).run(); assert not at.exception; at.radio(key='app_lang').set_value('th').run(); assert not at.exception; print('Dashboard AppTest OK')"
```
