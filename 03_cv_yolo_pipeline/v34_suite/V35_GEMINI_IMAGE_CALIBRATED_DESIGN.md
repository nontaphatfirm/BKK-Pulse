# BKK-Pulse V3.5+ Hybrid — Image-Calibrated Technical Design (from 4 Real BMA CCTV Samples)

> **Source:** Deep visual & code audit calibrated directly on 4 real Bangkok CCTV frames:
> - `sample_01`: Dense daytime lane-splitting motorcycles (~20+ bikes shoulder-to-shoulder next to cars + tuk-tuk + caged pickup)
> - `sample_02`: `TF2-HK-U39-01` — 6-lane bumper-to-bumper arterial gridlock under thick overhead black cables (`y ≈ 0.22–0.38 H`)
> - `sample_03`: `RW-3-3-CAM2` (`19:10:22`) — Well-lit nighttime intersection under BTS tracks with 25–35 headlight blooms in upper-left (`y ≈ 0.10–0.42 H`) + dual bottom OSD strips
> - `sample_04`: `cam 26` side-by-side (`main` vs V3.4) — Truck `-83.5%` loss, `truck 75% + car 100%` cab overlap, stacked `moto 80%/76%/73%`, and overlapping horizon `car` boxes

---

## 1. Visual Failure Decoding (4 Real Samples vs V3.4 Code)

| Sample | Real Scene Characteristics | Line-Level Root Cause in V3.4 |
| :--- | :--- | :--- |
| **`sample_01` (Daytime Lane-Splitting)** | ~20+ motorcycles stopped side-by-side right next to car doors & bumpers (`3–8 px` apart), plus tuk-tuk (bottom-right) & caged pickup (top-left) | Naive `y2_2w < y2_4w` kills motorcycles riding beside car doors (their wheel `y2` is higher than the car's front bumper). Wide `NWD`/`IoS` collapses adjacent motorcycles into 1. |
| **`sample_02` (`TF2-HK-U39-01` Gridlock)** | 6 lanes bumper-to-bumper to horizon (`6–10 px`), thick overhead black wires across `y ≈ 0.22–0.38 H`, billboard with person top-right | `imgsz=448` + `conf=0.18` misses cars under wires; `c_nwd=12.0` / loose IoU merges bumper-to-bumper cars; static wires in `bg_day` spike `ncc_edge_bg` falsely as static scene. |
| **`sample_03` (`RW-3-3-CAM2` Night)** | Bright streetlights on road, but 25–35 headlight blooms packed in upper-left (`y ≈ 0.10–0.42 H`) + 2 bottom OSD strips | `is_dark = float(bgr.mean()) < 88.0` ignores `hour >= 18` & `glare_ratio` → bright intersections (`mean_luma ~ 90–105`) **skip `night_lags` completely**; soft-knee at `205` fails to suppress `165–205` headlight halos. |
| **`sample_04` (`cam 26` Side-by-Side)** | V3.4 = `28` boxes vs Friend = `17`; (1) mid/far 6-wheeler & box trucks demoted to `car`, (2) left-lane `truck 75%` overlapped by `car 100%` on cab, (3) `moto 80%/76%/73%` stacked, (4) horizon `car` boxes duplicated | (1) Fixed `0.014 * fw * fh` floor wipes mid/far trucks, (2) missing `_suppress_heavy_vehicle_subparts`, (3) `2W` IOS dedup disabled + no cross-group gate, (4) shifted `full`/`far_mid`/`student` boxes split across clusters via `if mid in cl["models"]: continue`. |

---

## 2. Calibrated V3.5+ Hybrid Engineering Fixes

### 2.1 Preserve Lane-Splitting Motorcycles (`sample_01`) While Pruning `moto` Duplicates & `4W+2W` Overlaps (`sample_04`)
- **Case A — `4W` vs `2W` Cross-Group Gate:**
  - **ALWAYS KEEP `2W`** if EITHER:
    1. **Foreground Lane-Splitter (front of car/bumper):** `y2_2w >= y2_4w - max(4.0, 0.08 * h_4w)` AND `IoU < 0.42`
    2. **Side-by-Side Lane-Splitter (beside car door, `sample_01`):** `cx_2w < x1_4w + 0.18 * w_4w` OR `cx_2w > x2_4w - 0.18 * w_4w` with `IoU < 0.28` AND `(has_rider == 1 or bh_2w / bw_2w >= 1.15)`
  - **DROP `2W`** ONLY when **Interior False Positive** (wheel/mirror/reflection on chassis):
    - `IoS >= 0.65` AND `cx_2w` inside `[x1_4w + 0.18*w_4w, x2_4w - 0.18*w_4w]` AND `y2_2w < y2_4w - max(6.0, 0.12 * h_4w)` — OR `IoU >= 0.36` with `p_fused_4w > p_fused_2w`.
- **Case B — `2W` vs `2W` Dedup:**
  - **Intra-Model (cross-tile):** `IoU >= 0.45` OR `NWD(c=7.0) >= 0.72` (tightened from `9.0` to respect X-separation).
  - **Post-Cluster (after ProbEn):** Allow `IoS >= 0.78` **ONLY when X-concentric** (`abs(cx_a - cx_b) <= 0.35 * min(w_a, w_b)`). Collapses `rider+bike` over `bike` without merging shoulder-to-shoulder bikes (`5 px` apart).
- **Case C — `tuk-tuk / 3W` (`sample_01` bottom-right):**
  - Preserve `from_three_wheeler` in `raw_cls` so `car_to_moto_perspective` skips converting tuk-tuks into `motorcycle`.

### 2.2 Dense Distant Traffic Recall — Day & Night (`sample_02`, `sample_03`)
- **Night Trigger & Highlight Knee (`colab_fast_verify_60k.py`):**
  - Trigger `is_dark = (hour >= 18) or (mean_luma < 92.0) or (glare_ratio > 0.04)` (where `glare_ratio = (gray > 235).mean()`).
  - Lower `make_night_lags_view` soft-knee from `205.0` → **`165.0`** (`over = np.maximum(0.0, y_f - 165.0); y_sup = y_f - 0.68 * over`).
- **Horizon Tile Geometry (`colab_fast_verify_60k.py`):**
  - Change `far_mid` to **`[0.02*W, 0.06*H, 0.98*W, 0.56*H]`** (`96%` width so upper-left night queues in `sample_03` are never clipped; `50%` height gives `~3.5×` zoom at `imgsz=512` under `sample_02` wires).
  - At night, add **`far_mid_lags`** (cropped from `night_lags`) for all experts.
- **Tighter `NWD` & Wire-Safe Far-Zone Gate (`postprocess_v3_proben_sahi.py`):**
  - Reduce `c_nwd` for tiny far vehicles (`area < 300 px²`) from `12.0` → **`7.5`** (intra) and **`6.5`** (post-cluster tiny); keep `4W` post-cluster `IoU` dedup at **`0.46`**.
  - In **Far Zone (`y2 < 0.40 * H`)**: allow solo `VisDrone` / `UVH-26` (`car` & `2W`) at `raw_conf >= 0.36` (day) / `0.32` (night).
  - **Wire-Safe Static Gate:** Reject as static ONLY when `ncc_edge_bg >= 0.72` **AND** `fg_bg_15 < 0.18` (prevents overhead wires in `sample_02` from causing false static rejection).

### 2.3 Recover Mid/Far `truck` (`-83.5%` Fix) & Remove `truck+car` / Horizon `car` Duplicates (`sample_04`)
- **Perspective-Relative Height-First Heavy Gate:**
  - Replace fixed `0.014 * fw * fh` floor with **`min_heavy_area = max(90.0, 1.25 * e_area)`**.
  - Fit `expected_car_size(cam_id, y2)` via **Median-per-Bin (8 bins) + Huber** using ONLY `>= 3`-model consensus `car` boxes (excluding `pickup`/`van`/`lcv`).
  - Accept `truck`/`bus` when **`h_ratio >= 1.30` OR (`area_ratio >= 1.50` AND `h_ratio >= 1.15`)** backed by `COCO | UVH-26 (full) | BDD100k`.
  - **Thai Road `pickup` vs `lcv` Rule:** Always `pickup -> car`, but preserve `raw_cls="lcv"` from `UVH-26` — during `4W` fusion, if `h_ratio >= 1.32` (box truck / 4–6 wheeler), count `lcv` as `truck` vote, else `car`.
- **Heavy Vehicle Sub-Part Suppression (`_suppress_heavy_vehicle_subparts_v35`):**
  - After `bus`/`truck` classification, drop any `car` (or non-lane-splitting `2W`) with `area_s < 0.55 * area_heavy` AND (`IoS >= 0.45` OR center inside heavy box) AND **`y2_s <= y2_heavy + 4.0`** (removes `car 100%` on truck cab while keeping white cars driving ahead with `y2_s > y2_heavy + 6.0`).
- **Horizon `car` Duplicate Pruning:**
  - Stage 2A Intra-Model Dedup: add `NWD(c=7.5) >= 0.68` (enforces 1 model = 1 box).
  - Stage 2B Post-Cluster `4W` Dedup: `IoU >= 0.46` OR `IoS >= 0.75` OR (`area < 400 px²` AND `NWD(c=6.5) >= 0.72`).
- **Zero-Cost OSD Mask:** Compute once per camera from `bg_day` + `bg_night` to veto OSD text boxes and exclude OSD pixels from `compute_twilight_smooth_fg()`.

---

## 3. Updates to `postprocess_v3_contract.py` & `predict_yolo26x.py`
- **`postprocess_v3_contract.py`:**
  - Add `osd_mask: np.ndarray | None = None` to `compute_twilight_smooth_fg()` (`eff_mask = roi_mask & (~osd_mask)` while keeping `eff_roi_area = max(roi_mask.sum(), 0.15 * W * H)` per `DATA_CONTRACT.md`).
  - Keep `box_in_roi()` identical to Friend's `RoadRoiProvider.box_in_roi`.
  - Use as shared contract utility & validator module; keep all fusion logic unified in `postprocess_v3_proben_sahi.py`.
- **`predict_yolo26x.py`:**
  - Keep out of 60k production; use as a local visual debugger for the 40-frame Gold Set (`--from-parquet` mode to render V3.5+ boxes vs Friend's ensemble immediately after CPU tuning).

---

## 4. Parameter Summary & Phase Split (Phase 1 CPU-Only vs Phase 2 Modal A100 GPU)

| Tuning Area | V3.4 (Previous) | V3.5+ Hybrid (Calibrated on 4 Real Samples) | Phase |
| :--- | :--- | :--- | :---: |
| **`2W` Intra / Post Dedup** | Intra: `IoU>=0.42, IoS>=0.75` / Post: no `IoS` | Intra: +`NWD(c=7.0)>=0.72` / Post: `IoS>=0.78` only if `\|Δcx\| <= 0.35*min_w` | **Phase 1 (CPU)** |
| **`4W` vs `2W` Cross-Group Gate** | None | Drop interior `2W` (`IoS>=0.65` + centered `cx` + floating `y2`); keep foreground (`y2`) & side-by-side (`cx` edge + upright/rider) | **Phase 1 (CPU)** |
| **`truck/bus` Size & Sub-Parts** | `max(1.65*e_area, 0.014*W*H)`, no subpart prune | `max(90, 1.25*e_area)` + Height-First `h_ratio>=1.30` + conditional `lcv` + `_suppress_heavy_vehicle_subparts_v35` | **Phase 1 (CPU)** |
| **`4W` Far-Zone & Wire-Safe Gate** | `c_nwd=12.0`, drop solo VisDrone `car` | `c_nwd=7.5` (intra) / `6.5` (post tiny), `IoU>=0.46`, Far-Zone (`y2<0.40H`) solo VisDrone/UVH + Wire-Safe (`ncc>=0.72 & fg15<0.18`) | **Phase 1 (CPU)** |
| **Static / Parked Filter (`cam 26`)** | Macro `35%`, Micro `ZNCC>=0.87` | Macro `25%` day / `30%` night + Micro `±2px` shift-tolerant (`ZNCC>=0.75` or `EdgeNCC>=0.68`) + Traffic-Jam Guard (`>=20` veh) | **Phase 1 (CPU)** |
| **OSD Mask in `compute_twilight_smooth_fg`** | No OSD mask | Per-camera `osd_mask` excludes OSD text strips from `foreground_ratio` & BG NCC | **Phase 1 (CPU)** |
| **Night Trigger & `far_mid` Tile** | `luma<88`, knee `205`, `far_mid=[.08,.02,.92,.65]` | `(hour>=18 \| luma<92 \| glare>0.04)`, knee `165`, `far_mid=[.02,.06,.98,.56]` + `far_mid_lags`, `imgsz=512`, `conf=0.12` | **Phase 2 (GPU)** |
