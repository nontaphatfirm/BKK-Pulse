# BKK-Pulse Lean V3.5+ Universal Architecture (Anti-Overfit, Camera-Invariant Design)

> **Philosophy:** Avoid **"Rule-Soup Overfitting"** (brittle magic thresholds like `0.18*w`, `0.08*h`, `c_nwd = 7.0/7.5/6.5`, `>= 20 cars` tuned to 4 sample frames that silently break on the other 96 cameras).  
> Instead, build on 3 timeless principles:
> 1. **Invariance** — geometry & physics rules independent of camera tilt, zoom, lane count, or horizon height.
> 2. **Self-Calibration** — each camera automatically computes its own scale (`expected_car_size`, traffic-jam `P85`, OSD mask) from its own ~600 frames.
> 3. **The Bitter Lesson** — let the multi-expert ensemble, Crop-Level VLM adjudicator, and distilled 640px Student learn subtle distinctions instead of hand-crafted `if/else` heuristics.

---

## 1. Replacing Overfit Heuristics with Camera-Invariant Principles

| Problem | Overfit Heuristic (Discarded) | Universal / Camera-Invariant Solution (Works on All 100 Cams) |
| :--- | :--- | :--- |
| **Cross-Tile Duplicates & ProbEn Independence** | 3 separate `c_nwd` values (`7.0 / 7.5 / 6.5`) + hardcoded `y2 < 0.40 H` zone | **1 Axiom: 1 Expert = Max 1 Vote.** Stage 2A Intra-Model Dedup → Stage 2B Inter-Model ProbEn with standard `IoU` + `IoS` and one scale-linked `NWD` (no hardcoded horizon `y2`). |
| **`4W` vs `2W` & Lane-Splitting Motorcycles** | Complex magic rules (`cx < x1 + 0.18*w`, `y2 >= y2_4w - 0.08*h`, `ar >= 1.15`) | **1 Universal Geometric Rule:** Cross-group prune ONLY on **Same-Object (`IoU >= 0.45`)** OR **Strict Interior Containment (`IoS >= 0.80` with bottom/side edges NOT protruding outside the larger box)**. Naturally preserves foreground & side-by-side lane-splitters across any camera angle. |
| **Missing `truck` vs Foreground Pickup** | Fixed `0.014*W*H` floor (fails wide-angle) or `h_ratio >= 1.30` (fails top-down footbridge views) | **Per-Camera Self-Calibration:** Fit `expected_car_size(cam_id, y2)` from consensus `car` boxes as a light sanity floor (`area >= 1.1 * e_area`), then trust **Ensemble Class Log-Odds + Crop-Level VLM** for `car vs truck`. |
| **Parked Cars vs Traffic Jam** | Fixed `>= 20 cars` (2-lane jams start at 8; 6-lane free-flow has 20) + 3 stacked color gates | **Time Physics + Relative Camera Scale:** Stationary `>= 30 min` (3 consecutive frames) exempted when camera count `> P85` of that camera, using lighting-invariant **Sobel Edge NCC**. |
| **Dense Day & Night Congestion** | Custom crop offsets (`0.02..0.98, 0.06..0.56`) or per-camera wire hacks | **Clean Upstream Signal:** `imgsz=512`, `conf=0.12`, standard `upper_half` perspective crop + automatic night glare suppression when `hour >= 18` or low luma. |
| **OSD Timestamp & Static Traps** | Multiple day/night height bands | **Auto Per-Camera OSD Mask** detected once from `bg_day` + `bg_night` + sample frames + Macro-Static (`>= 25%` of frames). |

---

## 2. The 8 Core Mechanisms of Lean V3.5+ (Reduced from ~30+ Parameters)

1. **Stage 1 — Upstream Signal (Track A GPU):**
   - `imgsz=512`, `conf=0.12`, 2–3 standard views (`full` + `upper_half` + `night_lags` when `hour >= 18` or low luma) + retain `rider`.
   - Shared LetterBox Tensor across 4 YOLO experts + `RT-DETR-L` Transformer.
2. **Stage 2A — Intra-Model Cross-View Dedup:**
   - Enforce **1 model = max 1 vote** (`IoU >= 0.45` or `IoS >= 0.75` + single `NWD` for small boxes) so ProbEn's conditional independence holds.
3. **Stage 2B — Inter-Model ProbEn:**
   - Cal-DETR + Bayesian Log-Odds with unified day/night threshold; unlock solo `VisDrone` / `UVH-26` only when supported by BG motion evidence (recovers distant queues without hardcoded `y2` zones).
4. **Stage 3A — Strict Containment Pruning (Unified):**
   - One unified pruning rule for `4W-in-Heavy`, `4W-wrapper`, `2W-in-2W`, and `2W-in-4W`: **Same-Object (`IoU >= 0.45`)** OR **Strict Interior (`IoS >= 0.80`, bottom edge not protruding)**.
5. **Stage 3B — Self-Calibrated Truck Sanity + Crop-Level VLM:**
   - Remove fixed `0.014 * W * H` floor; keep light `area >= 1.1 * expected_car_area(cam_id, y2)` sanity floor, and route disputed `car vs truck` boxes to **Crop-Level Qwen2.5-VL** instead of hand-written `lcv`/height rules.
6. **Stage 4 — Two-Timescale Static + Zero-Cost OSD:**
   - Auto per-camera OSD mask + Macro-Static (`>= 25%`) + Micro-Static (`>= 3` consecutive frames, Sobel Edge NCC, bypassed when frame count `> P85` of that camera).
7. **Stage 5 — Learned Generalization (Track B Student):**
   - Single-Pass **`640px` rect `yolo26m`** trained with **Uncertainty-Aware Filtering** (only high-consensus Teacher or VLM-verified boxes) — learns 100-camera generalization better than any hand-crafted `if/else`.
8. **Stage 6 — Contract Guarantee (`DATA_CONTRACT.md`):**
   - Clipped union bbox in `roi_mask` (`road_occupancy_ratio <= 1.0`), Smooth Twilight FG excluding OSD pixels, `0 nulls`, exact `60,029 × 13`.

---

## 3. Anti-Overfit Validation Protocol (Camera-Grouped Holdout)

Never tune parameters solely on `cam 26, 136`:
1. **Split Human Gold Set (30–50 frames across ~15 cameras) strictly by camera:**
   - **Dev Cameras (7–8 cams):** includes `cam 26`, `cam 136`, and inspected edge cases — used for diagnosis & tuning the 8 mechanisms.
   - **Blind Test Cameras (7–8 unseen cams):** stratified across footbridge high-angle, low-pole, night, rain, narrow 2-lane, and 6-lane intersections — **never viewed during tuning**.
2. **Occam's Razor Rule:**
   - Every proposed rule must be evaluated on **Blind Test Cameras** per class (`car / moto / bus / truck`) from cached Parquet on CPU (seconds per run).
   - If a rule helps `cam 26` but degrades Blind Cameras (or improves MAE by `< 0.2` vehicles/frame), **delete it immediately**.
