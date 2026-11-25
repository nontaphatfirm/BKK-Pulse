# BKK-Pulse CV Pipeline: Comparison, Peer Review Findings & V3.5+ Hybrid Upgrade Plan

> **Status:** Planning & Architecture Review (`feat/03-cv-yolo-support`)  
> **Scope:** Deep comparison between **Main Pipeline (Task 03 by `@nontaphatfirm`)**, **V3.4 Suite**, and **Peer Review Evidence** from Google Drive (`V3_Final_Deliverables`), culminating in the **V3.5+ Hybrid Optimal Architecture**.

---

## 1. Peer Review Reality Check (`@nontaphatfirm`'s Feedback on 3 Dense CCTV Frames)

After reviewing the earlier `V3_Final_Deliverables` on Google Drive, `@nontaphatfirm` flagged a critical finding with 3 real dense-traffic Bangkok CCTV frames (`352×288` low-res):

| Case | Scene Description | Current `main` Pipeline (Friend) | Qwen2.5-VL-7B ("Ground Truth") | Earlier `V3_Final_Deliverables` | Key Takeaway |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Image 1** | Heavy daytime jam with 20+ lane-splitting motorcycles & long car queue | **55** (`C:29, M:24, T:2`) | **25** (`C:15, M:10`) | **~26** | VLM missed >50% of real vehicles; `main` closely matches visual ground truth |
| **Image 2** (`TF2-HK-U39-01`) | Multi-lane arterial gridlock extending to horizon (50+ vehicles) | **63** (`C:56, M:7`) | **17** (`C:15, M:2`) | **~32** | VLM collapsed to ~27% recall; earlier V3 missed ~half of horizon queue |
| **Image 3** (`RW-3-3-CAM2`, `19:10:22`) | Nighttime 4-way intersection jam with dense distant headlights | **61** (`C:56, M:5`) | **13** (`C:10, M:3`) | **~30** | VLM only counted ~13 foreground vehicles (missed ~75%+); `main` captured dense night queue far better |

### What This Proves
1. **Whole-Image VLM Counting Fails on Low-Res Dense CCTV ("Dense Counting Collapse"):**
   - A 7B VLM (`Qwen2.5-VL-7B`) fed a whole `352×288` crowded frame systematically undercounts distant/dense queues by **55%–78%** (`13–25` vs `55–63` real vehicles).
   - **Goodhart's Law / Evaluation Trap:** Using whole-image VLM MAE as the "Ground Truth" oracle **penalizes high-recall detectors** (like `main` or multi-scale ensembles) and rewards undercounting!
2. **Earlier V3 Undercounted Dense Traffic Queues:**
   - In all 3 congested scenes, `main` (`55–63` vehicles) was substantially closer to human visual reality than earlier `V3_Final_Deliverables` (`26–32` vehicles).
3. **Correct Role for VLM Going Forward:**
   - **Never** use whole-image VLM counts as Ground Truth.
   - Replace with: (a) a **30–50 frame Human-Verified Gold Set** stratified across 10–15 cameras (including dense queues & night scenes), and (b) **Crop-Level VLM Adjudication** only on disputed bounding boxes (`car vs truck`, `motorcycle vs person`).

---

## 2. Side-by-Side Comparison: Current `main` (Task 03) vs V3.4 Suite

### 2.1 GPU Runtime & Compute (`NVIDIA A100-SXM4-40GB`, 60,029 Frames)

| Dimension | Current `main` (Task 03) | V3.4 Suite (Modal A100-40GB) |
| :--- | :--- | :--- |
| **Execution Environment** | Colab A100-40GB (**3 separate sessions**: cams `1–32`, `33–83`, `84–100`) | Modal A100-40GB (**single uninterrupted run** via `--detach`) |
| **Track A (60k frames)** | Multi-hour across 3 sessions (OSD `TELEA` inpainting + 5 separate YOLO preprocesses + rendering `60,029` annotated JPEGs = `3.92 GB`) | **~40–75 min** *(Canary measured `35.4–63.5 s/cam` using **Shared LetterBox Tensor** = 4× less CPU prep, no 60k JPEG rendering)* |
| **Track B + Joint + VLM** | None (stops after Track A) | ProbEn (~2–3 min) + Student 512px 35 ep & 2-tile infer (~35–60 min) + VLM (~10–20 min) |
| **Total Wall-Clock & Cost** | Multi-hour (3 Colab sessions) | **~1.5–2.5 hrs** (~$3.5–$6.0 out of $30 Modal starter credit) |

### 2.2 Techniques & Architecture

| Component | Current `main` (Task 03) | V3.4 Suite |
| :--- | :--- | :--- |
| **Detector Ensemble** | **6 YOLO weights** (5 active/frame, day/night swap) — single CNN/YOLO architecture family | **5 Orthogonal Experts** (`YOLO26-X`, `VisDrone-YOLO11-X`, `UVH-26-MV-YOLO11-X`, `BDD100k-YOLO26-M` + **`RT-DETR-L` Transformer**) + **Distilled Student** |
| **Preprocessing / Views** | OSD `TELEA` inpainting + `orig / enh / deglare` + multi-scale crops | **Shared LetterBox Tensor** + **LAGS** night glare suppression + **Vectorized Exact-p90 HiT Focus** (`np.partition`, ~1.9–2.5 ms/frame) |
| **Fusion & Post-Processing** | Two-tier weighted voting + heuristic multi-family bonuses (`+0.06/+0.10/+0.16`) + `_resolve_cross_group_conflicts` + Rider-on-2W promotion | **Cal-DETR** + **SAHI-IOS** + **NWD** + **Bayesian ProbEn** + **Perspective Depth Law** + **Week Static Trap** + **4-Gate ZNCC Curbside Parked** |
| **Contract & Physics** | `road_occupancy_ratio` can exceed `1.0` (`max=1.2703`); night `foreground_ratio` rises (`0.332` vs day `0.277`) | Strict `road_occupancy_ratio <= 1.0` + **Smooth Twilight FG** (fixes `18:00` cliff) + **Cleanlab ObjectLab** |

---

## 3. Root-Cause Audit of V3.4 Weaknesses (Canary `cam 26, 136` Findings)

Observed on Canary `cam 26` (`2026-08-25 09:30`, `2026-08-26 11:25`, `2026-08-27 15:55`):

| `cam 26` Timestamp | `main` (`C/M/T/Tot`) | V3.4 (`C/M/T/Tot`) | Qwen2.5-VL (`C/M/T/Tot`) | Observed Failure Mode |
| :--- | :---: | :---: | :---: | :--- |
| `08-25 09:30` | `5 / 3 / 9 / 17` | `20 / 7 / 2 / 29` | `3 / 4 / 0 / 7` | V3.4 double-counted overlapping `4W+2W` boxes & `far_mid` cars |
| `08-26 11:25` | `4 / 2 / 7 / 13` | `20 / 3 / 0 / 23` | `15 / 2 / 4 / 21` | **V3.4 demoted all 4 real mid/far trucks to `car` (`truck=0`)** |
| `08-27 15:55` | `13 / 5 / 6 / 24` | `26 / 8 / 1 / 35` | `3 / 4 / 0 / 7` | VLM suffered Dense Counting Collapse (`7` vs `24–35`); V3.4 had duplicate `car`/`moto` boxes |

### Five Deep Architectural & Mathematical Traps Identified

1. **Trap 1 — Whole-Image VLM Evaluation Trap (Goodhart's Law):**
   - Tuning thresholds against whole-image Qwen2.5-VL-7B counts will destroy distant-vehicle recall in dense traffic.
2. **Trap 2 — `4W vs 2W` Overlap & `2W` Duplicates (Without Killing Lane-Splitting Motorcycles):**
   - V3.4 processed `kept_2w` and `kept_4w` in isolated loops with **no cross-group pruning** (causing `car [23,202,104,287]` and `moto [22,184,54,244]` to both be counted on the same object) and **disabled IOS dedup for `2W`** (counting `rider+bike` and `bike` as 2 motorcycles).
   - *Caution for Bangkok traffic:* Naive IoS deletion of `2W` inside `4W` would wrongly delete real motorcycles lane-splitting in front of cars/buses!
   - **Root Fix:** Use **`y2` Ground-Contact Geometry** (`y2_2w >= y2_4w - margin` keeps genuine foreground lane-splitting motorcycles; drops wheels/mirrors/interior false positives) + **Rider-on-2W Union Association** before fusion + enable `2W` IOS dedup (`>= 0.75`).
3. **Trap 3 — Truck Size Floor & Front-Facing Perspective Bias:**
   - V3.4's fixed floor `0.014 * fw * fh` (~`1,419 px²`) wipes out distant/mid-distance real trucks (`A ∝ 1/z²`).
   - Meanwhile, pure area ratios (`1.65 * e_area`) can confuse wide SUVs/vans with trucks while missing narrow head-on 6-wheel trucks.
   - **Root Fix:** Fit `expected_car_size(cam_id, y2)` with **Robust Regression (Huber / Median-per-bin)** on `>= 3`-model consensus cars; prioritize **height ratio (`bh / eh`)** over raw area + Soft Log-Odds from Asian-traffic experts (**UVH-26-MV** & **BDD100k**), caching **Top-2 class logits (`car`, `truck`)** from Track A.
4. **Trap 4 — ProbEn Independence Violation (Multi-View Double Voting):**
   - Feeding `full` + `far_mid` + `HiT` boxes from the *same* detector into Bayesian Log-Odds ProbEn violates conditional independence — **1 wrong detector gets 2–3 votes**, pushing posterior above threshold and creating shifted duplicate `car` boxes across tile borders.
   - **Root Fix (Two-Stage Fusion):**
     - **Stage A — Intra-Model Cross-View Dedup:** Deduplicate each model's own boxes across `full / far_mid / HiT` first (using NWD for `< 400 px²` and dropping inner-tile-edge clipped boxes overlapping `full` boxes) so **1 expert = max 1 vote per vehicle**.
     - **Stage B — Inter-Model ProbEn:** Run Cal-DETR + ProbEn across the 5 truly independent experts with a **Zone-Aware Threshold `thr_p(y2)`** so raising threshold doesn't erase distant vehicles.
5. **Trap 5 — Static/Parked Time-Scale Mismatch & ZNCC Fragility (`cam 26` had `static_removed=0`):**
   - `>= 35%` week-wide threshold only catches permanent signs, missing 2–3 hr parked cars (`1.8%` of a week); ZNCC `>= 0.87` breaks under JPEG compression, cloud shadows, and 1–2 px wind jitter (`0.68–0.82`).
   - **Root Fix:**
     - **Zero-Cost OSD Masking** (compute OSD mask once per camera, `< 0.01 ms`, instead of slow TELEA inpainting).
     - **Two-Timescale Static Filter:** Macro-Static (`>= 25%` of week = permanent signs/traps) + Micro-Static (`IoU >= 0.75` for 3 consecutive frames = temporarily parked) with relaxed ZNCC (`~0.75`) or gradient/SSIM structural similarity.
     - **Auto Road Corridor Mask** from moving-vehicle heatmap across all 600 frames/camera.

---

## 4. Compute, Memory & Track B Student Optimization (Modal A100-40GB)

- **Track A GPU Inference:** Keep **Shared LetterBox Tensor** (4× less CPU prep), push **Cross-Camera Dynamic Batching + Pinned Memory + `torch.inference_mode()`** to cut Track A time by another 30–50%, and **decouple inference from fusion** (store `model_id`, `view_id`, `bbox`, `top2_class_logits` in Parquet so fusion tuning runs in seconds on CPU with **0 GPU re-runs**).
- **Track B Student (`yolo26m`) — Replace 2-Tile `512px` with Single-Pass `640px`:**
  - `2 × 512 × 512 = 524,288 px` (+ tile stitching/NMS overhead & seam duplicates) vs **Single-Pass `640×480` / `640×640` = `307,200–409,600 px`** (**22–41% less compute**, zero seam duplicates, better global context for `truck` vs `car`).
  - **Uncertainty-Aware Distillation:** Weight/ignore loss on disputed Teacher boxes (using Consensus + Cleanlab ObjectLab) to prevent Garbage-In, Garbage-Out.

---

## 5. Priority Implementation Roadmap (V3.5+ Hybrid)

| Priority | Action Item | Accuracy Impact | Time / Memory Impact | Requires GPU Re-Run? |
| :---: | :--- | :--- | :--- | :---: |
| **1** | Build **Human-Verified Gold Set (30–50 frames)** across 10–15 cameras (dense day, night, pickups, trucks) | Eliminates VLM Dense Counting Collapse bias | ~30 min one-time manual audit | No |
| **2** | Upgrade `postprocess_v3_proben_sahi.py` to **Two-Stage Fusion** (Intra-Model → Inter-Model ProbEn) + **`y2` 4W/2W Gate** + **Height-first Truck** | Fixes duplicate `car`/`moto`, `4W+2W` overlap, and distant `truck` loss | **+1–3 s** total on CPU/Numba | No (runs on cached raw Parquet) |
| **3** | Add **Zero-Cost OSD Mask** + **Two-Timescale Static Filter** (Macro `>=25%` + Micro 3-frame `IoU>=0.75`, ZNCC `~0.75`) | Catches temporary curbside parking & static traps missed in `cam 26` | **+1–2 s** on CPU | No |
| **4** | Convert `colab_vlm_judge_disputed.py` to **Crop-Level Adjudicator** on disputed boxes only | Dramatically higher `car vs truck` / `moto vs person` precision | Faster & lower VRAM | VLM stage only (~10 min) |
| **5** | Upgrade Track B Student to **Single-Pass `640px` + Uncertainty Weighting** + A100 Cross-Camera Batching | Cleaner Student without tile seams | **-22–41%** Student infer compute | Full Modal A100 run |
