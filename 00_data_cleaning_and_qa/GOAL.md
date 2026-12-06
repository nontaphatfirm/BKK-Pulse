# Task 00: Automated Image Quality Gate & Metadata Cleansing (`GOAL.md`)

> **Module Owner:** All 6 Team Members *(Completed -- Data `V2.1` Locked on `main`)*  
> **Implementation Script:** [`src/clean_dataset_v1.py`](src/clean_dataset_v1.py)  
> **Output Directory:** [`Dataset_Clean_V1/`](../Dataset_Clean_V1/README.md)  
> **Audit Checklist:** [`CAMERA_AUDIT_CHECKLIST.md`](CAMERA_AUDIT_CHECKLIST.md)

---

## 1. Objective & Scope

Before running object detection or spatio-temporal traffic modeling, raw CCTV streams must be sanitized to prevent corrupted frames and misaligned metadata from biasing downstream models. This module implements:

1. **A 5-Stage Automated Image Quality Gate + Peer QA Exclusions** inspecting all **61,319 raw images** across 100 cameras and isolating **1,290 filtered frames (2.10%)** (`1,109` automated + `181` `manual_excluded`), leaving **60,029 valid frames (97.90%)** (`V2.1`).
2. **ASCII Filename Standardization** (`<cam_id>_<YYYYMMDD_HHMMSS>.jpg`) to eliminate Windows OpenCV (`cv2.imread`) Unicode path failures caused by Thai characters in raw filenames.
3. **Metadata Cleansing & Spatial Enrichment** repairing misaligned `location_en` rows, stripping system noise (`connect BMAcctv`, `17/5000`, `(See Yellow)`), restoring 28-character truncated Thai location strings, and adding `district`, `corridor`, `pair_id`, `pair_type`, and `direction`.

---

## 2. The 5-Stage Automated Image Quality Gate

Executed via [`src/clean_dataset_v1.py`](src/clean_dataset_v1.py) and logged in [`Dataset_Clean_V1/image_quality_manifest.parquet`](../Dataset_Clean_V1/image_quality_manifest.parquet):

| Stage | Quality Status (`status`) | Detection Rule & Technical Fingerprint | Frames Filtered |
| :---: | :--- | :--- | :---: |
| **Gate 1** | `white_error` | `file_size < 2,000 bytes` OR `brightness_mean >= 254.5` (blank white HTTP placeholder images during stream timeouts) | **504** |
| **Gate 2** | `no_signal_error` | `file_size == 8,782 bytes` guarded by `127.0 <= brightness_mean <= 129.0 and contrast_std >= 100.0`, OR (`8,700 <= file_size <= 8,900` with `127.5 <= brightness_mean <= 128.5` and `contrast_std >= 111.0`), capturing `gst-launch-0.10` rainbow test bars on Cameras `432` (17 frames) and `1804` (16 frames) | **33** |
| **Gate 3** | `corrupt_color` | **Gray P-Frame:** `127.0 <= brightness_mean <= 132.0` and `contrast_std < 16.0` (11 frames); **Green Screen (YUV Drop):** `g_mean - r_mean > 40.0` and `g_mean - b_mean > 40.0` (8 frames). *(All 32 original `quality_warning` frames excluded cleanly by `V2.0`; `0` warnings remain)* | **19** |
| **Peer QA** | `manual_excluded` | Explicit filename exclusions in `MANUAL_EXCLUDED_IMAGES` (`V1.1` + `V2.0` surgical `cam_id=500` sweep across Batches 2–6; evaluated *before* Gate 4 inside `is_primary_error` so excluded frames cannot serve as frozen references) | **181** |
| **Gate 4** | `frozen` | Pixel-wise Mean Absolute Difference `mad_from_prev == 0.0` against the preceding valid frame of the same camera (e.g., Cam `150`: 124 frozen frames; Cam `938`: 98; Cam `939`: 95; Cam `206`: 95; Cam `395`: 72) | **553** |
| **Gate 5** | `valid` | Strict timestamp extraction from filename (`_YYYYMMDD_HHMMSS.jpg`), bypassing on-screen display (OSD) text due to `1970-01-01` CMOS battery resets | **60,029** *(Valid)* |

---

## 3. Metadata Cleansing & Spatial Enrichment (`cctv_info_cleaned`)

The raw `Dataset/cctv_info.csv` contained severe row-shift errors and truncated text. Version 1 cleansing in [`Dataset_Clean_V1/cctv_info_cleaned.parquet`](../Dataset_Clean_V1/cctv_info_cleaned.parquet) performs:

1. **English Location Realignment:** Reconciles shifted `location_en` entries against actual `(lat, lon)` coordinates and Thai camera labels (e.g., Cam `529` at Phutthamonthon Sai 2 was previously mislabeled as Henri Dunant; Cam `619` at Henri Dunant was mislabeled as Pathum Wan Intersection; Cam `1188` at Phutthamonthon Sai 2 was mislabeled as Ratchathewi Intersection).
2. **Corridor Assignment (`corridor`):** Categorizes all 100 cameras into **7 major urban corridors** (verified in `cctv_info_cleaned.parquet`):
   - `Old Town - Dusit - Rama 5` (32 cameras)
   - `Ratchadaphisek` (18 cameras)
   - `Thon Buri - Charoen Nakhon - Borommaratchachonnani` (14 cameras)
   - `Phahon Yothin - Lat Phrao` (12 cameras)
   - `Pathum Wan - Phetchaburi - Victory Monument` (11 cameras)
   - `Sathon - Naradhiwas - Rama 3` (10 cameras)
   - `East Bangkok (Ramkhamhaeng - On Nut)` (3 cameras)
3. **Directional & Pair Classification (`pair_id`, `pair_type`, `direction`):**
   - Classifies flow orientation into `Inbound` (23 cameras), `Outbound` (18 cameras), and `None` (59 bidirectional/intersection-box cameras) in `V2.1` *(after moving undivided/multi-directional junction cameras to `"None"` in `V1.1`, `PR #12` / `V2.1`, and `CHG-B4-14`)*.
   - Identifies **6 True Bidirectional Footbridge Pairs (`footbridge_bidirectional`)** (`136/137`, `178/179`, `126/127`, `224/225`, `176/177`, `1132/1078`) for reversible-lane tidal analysis in Task 04.

---

## 4. Team Peer-Review Protocol (Action Required by All 6 Members)

> [!IMPORTANT]
> - **Google Drive (`Dataset_Clean_V1/`) is READ-ONLY:** Use Drive only to inspect images and reference tables. Do **not** edit, delete, or re-upload files on Google Drive.
> - **Branch & PR Only (Never Push Directly to `main`):** Create your own branch (e.g., `chore/00-qa-<your-name>`) and open a Pull Request into `main` so teammates' edits do not conflict.

To audit metadata and image accuracy (completed for `V2.0` -> `V2.1` Final Lock):

1. Open [`CAMERA_AUDIT_CHECKLIST.md`](CAMERA_AUDIT_CHECKLIST.md), where the 100 cameras are divided into **6 batches (16-17 cameras per member)**: Batch 1 (**Siravid Thongsook**), Batch 2 (**Alangkorn Thongkhong**), Batch 3 (**Nontapat Auetrongjit**), Batch 4 (**Sira Tongsima**), Batch 5 (**Pranithi Tungmunkij**), Batch 6 (**Chawin Sinman**).
2. Create a personal QA branch from `main` (`git checkout -b chore/00-qa-<your-name>`).
3. Cross-check **every camera** in your batch via Google Drive (`Dataset_Clean_V1/cctv_images/<cam_id>/`) and Google Maps `(lat, lon)`:
   - **Image-Level Visual Sweep (All Images):** Quickly scan through **all frames** in `cctv_images/<cam_id>/` (e.g., using thumbnail/grid view) to catch any severely broken, heavily distorted/corrupted, pitch-black outage, 100%-blocked, or frozen frames that were not filtered out automatically. *(Do **not** flag rainy, wet-road, or headlight-glare frames—Task `04_ds_traffic_analytics` needs them.)*
   - **Metadata & Direction Verification:** Verify `location_en`, `location_th`, `district`, `corridor`, `direction` (`Inbound` vs. `Outbound` vs. `None`), and `pair_id` using day/night frames and Google Maps `(lat, lon)`.
4. Record fixes **only on GitHub** (do **not** manually edit `.parquet`/`.csv` files or upload anything to Drive):
   - Update `CAMERA_CURATION` (for metadata) or `MANUAL_EXCLUDED_IMAGES` (for broken/corrupted filenames, e.g., `"169_20260827_081012.jpg": "corrupt_artifact"`) in [`src/clean_dataset_v1.py`](src/clean_dataset_v1.py).
   - Log exact Before -> After details (including filenames of any bad frames found) in [`../Dataset_Clean_V1/CLEANING_CHANGELOG.md`](../Dataset_Clean_V1/CLEANING_CHANGELOG.md).
   - Check off `[x]` your verified cameras in [`CAMERA_AUDIT_CHECKLIST.md`](CAMERA_AUDIT_CHECKLIST.md), then push your branch and open a **PR into `main`**.
5. **Final Consolidation (Maintainer Only):** Once PRs are merged into `main`, the maintainer runs the final build once and syncs the locked `V2.1` dataset to Google Drive:

   ```bash
   python 00_data_cleaning_and_qa/src/clean_dataset_v1.py
   # (or add --skip-copy if only metadata changed)
   python run_pipeline.py --check-contract
   ```

   *(Note: `--skip-copy` preserves [`../Dataset_Clean_V1/README.md`](../Dataset_Clean_V1/README.md) and [`CLEANING_CHANGELOG.md`](../Dataset_Clean_V1/CLEANING_CHANGELOG.md); default runs also preserve them unless `--overwrite-readme` is explicitly passed.)*

---

## 5. Definition of Done

- [x] Execute 5-stage Automated Image Quality Gate across all 61,319 images (`Dataset_Clean_V1/`).
- [x] Generate `cctv_info_cleaned.parquet` and `image_quality_manifest.parquet`.
- [x] Document `V1.0` cleaning rules, team audit guide, and version changelog in [`Dataset_Clean_V1/README.md`](../Dataset_Clean_V1/README.md) and [`Dataset_Clean_V1/CLEANING_CHANGELOG.md`](../Dataset_Clean_V1/CLEANING_CHANGELOG.md).
- [x] Batches 1–6 peer audit PRs (`#2, #4, #6, #7, #8, #9`), `cam_id=225` visual sweep (`100/100` `[x]`), and `CHG-B4-02` resolution (`500`: `-78` corrupt frames, `1188`: `607` kept) consolidated into `main`, locking `V2.0` (`60,029` valid images, `0` warnings).
- [x] `V2.1` metadata polish (`PR #12` / `CHG-B6-02` + `CHG-B4-14`) refined camera descriptions/directions/coords (`Inbound: 23`, `Outbound: 18`, `"None": 59`; `411–414` coords) and rebuilt `cctv_info_cleaned` (`0` image changes, `60,029` valid frames).
