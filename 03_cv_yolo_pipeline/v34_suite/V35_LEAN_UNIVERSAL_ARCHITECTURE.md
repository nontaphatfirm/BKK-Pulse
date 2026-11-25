# BKK-Pulse Lean V3.5+ Universal Architecture (Anti-Overfit, Camera-Invariant & 2026 SOTA Stack)

> **Single Source of Truth** for the BKK-Pulse V3.5+ CV pipeline (`feat/03-cv-yolo-support`).  
> **Philosophy:** Eliminate **"Rule-Soup Overfitting"** (magic constants tuned to 4 sample frames that silently fail on the other 96 cameras). Build on 3 principles:
> 1. **Invariance** — geometry & physics rules independent of camera tilt, zoom, lane count, or horizon height.
> 2. **Self-Calibration** — each camera computes its own scale (`expected_car_size`, traffic-jam `P85`, OSD mask) from its own ~600 frames.
> 3. **The Bitter Lesson** — let NMS-Free domain-matched detectors, Crop-Level VLM adjudication, and a single-pass `640px` distilled Student learn subtle distinctions instead of hand-crafted `if/else` heuristics.

---

## 1. Replacing Overfit Heuristics with Camera-Invariant Principles

| Problem | Overfit Heuristic (Discarded) | Universal / Camera-Invariant Solution (Works on All 100 Cams) |
| :--- | :--- | :--- |
| **Cross-Tile Duplicates & ProbEn Independence** | 3 separate `c_nwd` values (`7.0 / 7.5 / 6.5`) + hardcoded `y2 < 0.40 H` zone | **1 Axiom: 1 Expert = Max 1 Vote.** Stage 2A Intra-Model Dedup → Stage 2B Inter-Model ProbEn (`arXiv:2104.02904`) with standard `IoU` + `IoS` and one scale-linked `NWD` (`arXiv:2110.13389`, no hardcoded horizon `y2`). |
| **`4W` vs `2W` & Lane-Splitting Motorcycles** | Complex magic rules (`cx < x1 + 0.18*w`, `y2 >= y2_4w - 0.08*h`, `ar >= 1.15`) | **1 Universal Geometric Rule:** Cross-group prune ONLY on **Same-Object (`IoU >= 0.45`)** OR **Strict Interior Containment (`IoS >= 0.80` with bottom/side edges NOT protruding outside the larger box)**. Preserves foreground & side-by-side lane-splitters across any camera angle. |
| **Missing `truck` vs Foreground Pickup** | Fixed `0.014*W*H` floor (fails wide-angle) or `h_ratio >= 1.30` (fails top-down footbridge views) | **Per-Camera Self-Calibration:** Fit `expected_car_size(cam_id, y2)` from consensus `car` boxes as a light sanity floor (`area >= 1.1 * e_area`), then trust **Ensemble Class Log-Odds + Crop-Level VLM** for `car vs truck`. |
| **Parked Cars vs Traffic Jam** | Fixed `>= 20 cars` (2-lane jams start at 8; 6-lane free-flow has 20) + 3 stacked color gates | **Time Physics + Relative Camera Scale:** Stationary `>= 30 min` (3 consecutive frames) exempted when camera count `> P85` of that camera, using lighting-invariant **Sobel Edge NCC**. |
| **Dense Day & Night Congestion** | Custom crop offsets (`0.02..0.98, 0.06..0.56`) or per-camera wire hacks | **Clean Upstream Signal:** `imgsz=512`, `conf=0.12`, standard `upper_half` perspective crop + automatic night glare suppression (`LAGS`-inspired) when `hour >= 18` or low luma. |
| **OSD Timestamp & Static Traps** | Multiple day/night height bands | **Auto Per-Camera OSD Mask** detected once from `bg_day` + `bg_night` + sample frames + Macro-Static (`>= 25%` of frames). |

---

## 2. SOTA Model Stack Selection (Tier 1 Production vs Tier 2 Future Research)

### 2.1 Core Object Detectors (5 Orthogonal Experts + Distilled Student)
- **Why NMS-Free + Domain-Matched (`UVH-26`, `arXiv:2511.02563`):** `UVH-26` was trained on 2,800 Asian city CCTV cameras (1.8M boxes, +31.5% mAP over COCO).
- **Tier 1 Upgrade (Selected):**
  - Keep **4 YOLO experts** (`YOLO26-X`, `VisDrone-YOLO11-X`, `UVH-26-MV-YOLOv11-X`, `BDD100k-YOLO26-M`) running via **Shared LetterBox Tensor**.
  - Upgrade COCO `rtdetr-l.pt` → **`UVH-26-MV-RT-DETRv2-X`** (`arXiv:2407.17140`, NMS-Free Transformer trained directly on Asian CCTV; fallback `rtdetr-l.pt` if format/runtime incompatible).
  - Upgrade Track B Student → **Single-Pass `640px` rect `yolo26m`** trained with **Uncertainty-Aware Distillation** (`arXiv:2406.06999` + `MixPL`-style augmentation) — 22–41% less compute than 2-tile `512px`, zero tile seams, better global `truck` context.
- **Tier 2 (Future Work — Do NOT build for this deadline):** Fine-tuning `RF-DETR` (`arXiv:2511.09554`) / `D-FINE` / `DEIM` from scratch, P2 Stride-4 / `SuperYOLO` SR-assisted heads, or `CountGD++` / `APGCC` hybrid point-box heads.

### 2.2 Next-Gen VLM Stack (Replacing Whole-Image `Qwen2.5-VL-7B`)
Whole-image `Qwen2.5-VL-7B` suffers severe **Dense Counting Collapse** on `352×288` congested frames (`13–25` counted vs `55–63` real vehicles). Split VLM into two specialized, much stronger 4B models:

| Role | Selected Model | VRAM (BF16) | Why Selected |
| :--- | :--- | :---: | :--- |
| **Production Crop-Level Adjudicator** (`car vs truck`, `moto vs person` on disputed boxes) | **`Qwen/Qwen3-VL-4B-Instruct`** *(safest drop-in)* or **`Qwen/Qwen3.5-4B`** *(with `enable_thinking=False`)* | ~8 GB (or ~5 GB FP8) | Half the VRAM & ~2× faster than `Qwen2.5-VL-7B`, yet outperforms `Qwen2.5-VL-7B` (and `Qwen3-VL-30B-A3B` for `Qwen3.5-4B`) on fine-grained vision; processes 5,000 disputed crops in ~1–2 min on Modal A100 via vLLM. |
| **Audit / Recall Sanity Oracle** (Gold Set 30–50 frames, NOT 60k) | **`allenai/Molmo2-4B`** *(CVPR 2026, `arXiv:2601.10611`)* | ~8.5 GB | Trained on `PixMo-Points`/`PixMo-Count` to output exact `(x, y)` points per vehicle, filterable directly via `roi_mask` — visually verifiable and solves whole-image counting collapse. |

---

## 3. The 8 Core Mechanisms of Lean V3.5+

1. **Stage 1 — Upstream Signal (Track A GPU):** `imgsz=512`, `conf=0.12`, 2–3 standard views (`full` + `upper_half` + `night_lags` when `hour >= 18` or low luma) + retain `rider`. Shared LetterBox Tensor across 4 YOLO experts + Asian-CCTV Transformer (`UVH-26-MV-RT-DETRv2-X` / fallback `rtdetr-l.pt`).
2. **Stage 2A — Intra-Model Cross-View Dedup:** Enforce **1 model = max 1 vote** (`IoU >= 0.45` or `IoS >= 0.75` + single scale-linked `NWD` for small boxes) so ProbEn's conditional independence holds.
3. **Stage 2B — Inter-Model ProbEn:** `Cal-DETR` (`arXiv:2311.03570`) + Bayesian Log-Odds (`arXiv:2104.02904`) with unified day/night threshold; unlock solo `VisDrone` / `UVH-26` only when supported by BG motion evidence.
4. **Stage 3A — Strict Containment Pruning (Unified):** One unified rule for `4W-in-Heavy`, `4W-wrapper`, `2W-in-2W`, and `2W-in-4W`: **Same-Object (`IoU >= 0.45`)** OR **Strict Interior (`IoS >= 0.80`, bottom edge not protruding)**.
5. **Stage 3B — Self-Calibrated Truck Sanity + Crop-Level VLM:** Remove fixed `0.014 * W * H` floor; keep light `area >= 1.1 * expected_car_area(cam_id, y2)` sanity floor, and route disputed `car vs truck` / `moto vs person` boxes to **Crop-Level `Qwen3-VL-4B-Instruct` / `Qwen3.5-4B`**.
6. **Stage 4 — Two-Timescale Static + Zero-Cost OSD:** Auto per-camera OSD mask + Macro-Static (`>= 25%`) + Micro-Static (`>= 3` consecutive frames, Sobel Edge NCC, bypassed when frame count `> P85` of that camera).
7. **Stage 5 — Learned Generalization (Track B Student):** Single-Pass **`640px` rect `yolo26m`** trained with **Uncertainty-Aware Filtering** (high-consensus Teacher + VLM-verified boxes only).
8. **Stage 6 — Contract Guarantee (`DATA_CONTRACT.md`):** Clipped union bbox in `roi_mask` (`road_occupancy_ratio <= 1.0`), Smooth Twilight FG excluding OSD pixels, `0 nulls`, exact `60,029 × 13`.

---

## 4. Concrete Execution Plan (Recommended Order)

1. **Step 1 — CPU Phase 1 (Cost: $0, runs in seconds on cached Canary Parquet):**
   - Implement Lean V3.5+ Stages 2A, 2B, 3A, 3B, 4, 6 in `postprocess_v3_proben_sahi.py`, `physics_night_light_and_morphology.py`, and `postprocess_v3_contract.py`.
   - Build a **Camera-Grouped Holdout** evaluator (Dev Cams vs Blind Test Cams, 30–50 human-verified frames across ~15 cameras) and apply **Occam's Razor** (drop any rule that fails Blind Cameras or improves MAE by `< 0.2`).
2. **Step 2 — VLM Crop Adjudicator Upgrade (`colab_vlm_judge_disputed.py`):**
   - Switch from whole-image `Qwen2.5-VL-7B` counting to **Crop-Level Adjudication** with **`Qwen/Qwen3-VL-4B-Instruct`** (or `Qwen/Qwen3.5-4B` with `enable_thinking=False`), plus an optional **`allenai/Molmo2-4B`** pointing audit script for the Gold Set.
3. **Step 3 — Track A & Track B GPU Upgrade (`colab_fast_verify_60k.py`, `colab_train_distill_student.py`, `modal_run_v34.py`):**
   - Enable `imgsz=512`, `conf=0.12`, `upper_half`, `hour >= 18` night trigger, optional `UVH-26-MV-RT-DETRv2-X` swap, and Single-Pass `640px` Uncertainty-Aware Student.
   - Run 2-cam Canary on Modal A100 (~4 min) → verify on comparison UI (`:8788`) & Blind Gold Set → launch full 100-cam Modal A100 run (`--detach`, ~$4–$6).
