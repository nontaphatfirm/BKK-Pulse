# BKK-Pulse Lean V3.5+ — Portable Agent Runbook & Engineering Standards

> **Audience:** Teammates & AI Coding Agents running on **any machine** (Windows / macOS / Linux).  
> **Scope:** Self-contained instructions to set up, run (`--detach`), monitor, download, verify, and extend the **Lean V3.5+ Hybrid CV Pipeline** without breaking [`DATA_CONTRACT.md`](../../DATA_CONTRACT.md) or teammates' `main` branch.

---

## 1. Agent Quick-Start Rules (Read Before Making Any Change)

1. **Branch Isolation:** Always work on branch `feat/03-cv-yolo-support` (or a new feature branch). **Never** push directly to `main` and **never** overwrite `03_cv_yolo_pipeline/src/` or `data/vehicle_counts.parquet` before team PR review.
2. **Suite Location:** All Lean V3.5+ scripts live in `03_cv_yolo_pipeline/v34_suite/` (and mirrored in `bkk_pulse_v3_colab_suite.zip`).
3. **Architecture Single Source of Truth:** Read [`V35_LEAN_UNIVERSAL_ARCHITECTURE.md`](./V35_LEAN_UNIVERSAL_ARCHITECTURE.md) before modifying detection/fusion logic.
4. **Data Contract Single Source of Truth:** Read [`DATA_CONTRACT.md`](../../DATA_CONTRACT.md) before modifying any output schema.

---

## 2. Portable Cloud Execution (Modal A100-40GB with `--detach`)

Use `--detach` for all GPU jobs so the job continues running on Modal Cloud even if the local terminal, SSH session, or laptop is closed/powered off.

### 2.1 One-Time Setup on Any New Machine

```bash
# Install Modal CLI (recommended via uv, or pip install modal)
uv tool install modal

# Authenticate Modal workspace in browser
modal setup

# Verify shared Volume exists and inspect uploaded inputs
modal volume ls bkk-pulse-v34-vol /inputs
```

Required files inside Modal Volume `bkk-pulse-v34-vol:/inputs/`:
- `/inputs/bkk_pulse_colab.zip` (60,029 valid CCTV images + 200 day/night median backgrounds + manifest)
- `/inputs/bkk_pulse_v3_colab_suite.zip` (latest Lean V3.5+ scripts)
- `/inputs/vehicle_counts.parquet` (baseline reference from `origin/main`)

If you edited any `.py` script locally, repack and upload the suite zip before running:

```bash
# Upload updated suite zip (cross-platform)
modal volume put --force bkk-pulse-v34-vol ./bkk_pulse_v3_colab_suite.zip /inputs/bkk_pulse_v3_colab_suite.zip
```

### 2.2 Run Stage 1 — Canary Validation (2 Cams: `26, 136`, ~4 min on A100-40GB)

Always run Canary first after code changes to verify zero GPU warnings, contract compliance, and visual quality before spending full 100-cam GPU time:

```bash
# Detached Canary run (re-runs Track A imgsz=512 + Single-Pass 640px Student + ProbEn + Qwen3-VL-4B)
modal run --detach 03_cv_yolo_pipeline/v34_suite/modal_run_v34.py --dry-run --force-rerun
```

### 2.3 Run Stage 2 — Full 100-Camera Production (60,029 Frames, ~1.5–2.5 hr on A100-40GB)

```bash
# Detached Full 100-cam run (auto-resumes per camera & per stage if interrupted)
modal run --detach 03_cv_yolo_pipeline/v34_suite/modal_run_v34.py
```

### 2.4 Monitoring & Downloading Results (Safe After Closing Terminal)

```bash
# Check running/completed Modal apps
modal app list

# Stream live logs of a detached app
modal app logs <APP_ID>

# Inspect outputs on Modal Volume
modal volume ls bkk-pulse-v34-vol /outputs_canary
modal volume ls bkk-pulse-v34-vol /outputs

# Download results locally
# NOTE (Windows): If Windows Defender Controlled Folder Access blocks modal.exe writing inside Documents/,
# download to a temp path (e.g. C:\Temp\modal_out) first, then copy into your project folder.
modal volume get bkk-pulse-v34-vol /outputs_canary ./modal_v35_canary
modal volume get bkk-pulse-v34-vol /outputs ./modal_v35_full
```

---

## 3. Hard Engineering Standards & Non-Negotiable Invariants

Any code edit or pull request **must** satisfy every item below:

### 3.1 `DATA_CONTRACT.md` Output Invariants (`vehicle_counts_v3.parquet`)
- **Shape:** Exactly `60,029 × 13` rows/columns for full 100-cam run (`1,207 × 13` for 2-cam Canary `26, 136`).
- **Nulls:** Strictly `0` nulls across all 13 columns.
- **Types & Keys:** `cam_id` (`int64`), `timestamp` (timezone-naive `datetime64[us]`, Asia/Bangkok UTC+7), Primary Key `(cam_id, timestamp)`.
- **Bounds & Physics:**
  - `road_occupancy_ratio <= 1.0`
  - `road_roi_area >= 0.15 * img_w * img_h`
  - **Cam `395` Exception:** Never hardcode `352 × 288` — Cam `395` is `348 × 261`. Always read actual frame dimensions.
  - **Monotonic Evening Curve:** Mean vehicles per hour from `17h → 21h` must decrease smoothly (no night hallucination spike).
  - **Smooth Twilight `foreground_ratio`:** Exclude auto-detected OSD text masks from `roi_vals` while preserving `eff_roi_area`.
  - **Safety Flags:** `allow_unanchored_silhouette=False`, `enable_physics_rescue=False`.

### 3.2 Anti-Overfitting ("Lean Universal") Standards
- **No Rule-Soup Overfitting:** Do NOT add camera-ID-specific `if/else` hacks or magic pixel thresholds tuned to 1–4 sample images.
- **Scale & Perspective Invariance:** All geometry gates must scale relative to each camera's self-calibrated **Median-per-Bin `expected_car_size(cam_id, y2)`** or relative frame quantiles (e.g., `P85` jam guard).
- **Model & VLM Discipline:**
  - Whole-image VLM counts suffer Dense Counting Collapse on `352×288` congested frames — never tune detector thresholds solely to minimize whole-image VLM MAE on dense jams. Use **Camera-Grouped Holdout** + **Crop-Level VLM** adjudication.
  - Keep strict 4-class mapping (`0: car` incl. 3W/tuk-tuk, `1: motorcycle` excl. bicycle, `2: bus`, `3: truck`).

### 3.3 Modern Library Compatibility Standards (Zero Deprecation Warnings)
- **Ultralytics 8.4+:** Use `_fp16_predict_kwargs(use_cuda)` → passes `quantize=16` on Ultralytics 8.4+ (fallback `half=True` on older versions). Never hardcode `half=True`.
- **Hugging Face Hub 2.x:** Use `HF_XET_HIGH_PERFORMANCE=1` (never deprecated `HF_HUB_ENABLE_HF_TRANSFER=1`).
- **Transformers 5.x (Qwen3-VL / Qwen2.5-VL):** Use `AutoModelForImageTextToText`, `dtype=...`, and `size={"shortest_edge": ..., "longest_edge": ...}` (with automatic fallback for older versions).

---

## 4. Local Verification & Side-by-Side Visual Audit

### 4.1 Syntax & Contract Verification (Before Every Push)

```bash
# 1) Compile-check all suite scripts
python -m py_compile 03_cv_yolo_pipeline/v34_suite/*.py

# 2) Validate canonical repo tables (run from BKK-Pulse repo root)
python run_pipeline.py --check-contract --strict
```

### 4.2 Side-by-Side Visual Comparison Web UI (Friend vs Lean V3.5+)

```bash
python 03_cv_yolo_pipeline/v34_suite/compare_friend_vs_v34_web.py \
  --out-dir ./modal_v35_canary \
  --port 8788
# Open http://127.0.0.1:8788/ in browser (Keys: Left/Right arrows, B=boxes, R=ROI)
```

---

## 5. Key Output Artifacts Produced by Modal/Colab Run

| Artifact | Purpose |
| :--- | :--- |
| `vehicle_counts_v3.parquet` | Drop-in `DATA_CONTRACT.md` compliant Table 3 (`60,029 × 13`) |
| `curbside_parked_events.parquet` | Separated roadside parked-vehicle events (`>= 20 min` static) for bottleneck audit |
| `teacher_active_boxes_60029.parquet` | Final ProbEn active bounding boxes for visual audit & fast-path student distillation |
| `full_60029_verification_diff.parquet` | Frame-by-frame diff vs `origin/main` baseline (`missing`, `overcount`, `truck_swap`, `dispute_score`) |
| `v3_summary_report.json` | Run metadata (`pipeline_version`, class totals, twilight `fg`, VLM scorecard) |
| `track_a_vlm_judge/vlm_audit_results.parquet` | Stratified VLM (`Qwen3-VL-4B-Instruct`) audit results |
