# V4 Active Learning Tools

## Current generated artifacts

- `camera_split.json`: deterministic camera-disjoint split (seed 20261126).
- `selected_frames.parquet` / `.csv`: 964 sampled frames; all 964 map to clean source images inside the 1.55 GB `cctv_images.zip` (not the annotated `image_zips` previews).
- `FRIEND_60K_FAILURE_AUDIT.md`: count/quality signals for mining candidates, explicitly not human ground truth. `v4_proposals.json` contains 5-model WBF proposals from the exact selected 964 clean images (35,540 proposals); these are review candidates, not labels. Held-out gold frames are camera-disjoint and balanced 12 day/12 night, including the three specified rain/night cases.
- `recovered_v36_raw.parquet`, timing and VLM report: recovered from Modal `outputs_v36_canary8`; retain locally for CPU replay. `v4_proposals.json` / `v4_autolabel_timing.json`: 5-expert proposals for the exact 964-frame clean bundle, run on L40S; proposal-only, not ground truth.

## Triage

From the repository root run:

```powershell
python 03_cv_yolo_pipeline/v4_active_learning/triage_app.py --port 8790
```

Open `http://127.0.0.1:8790/`. By default the UI loads `v4_proposals_clean.json` (9,449 filtered boxes; 9.80/frame mean) and shows 244 frames (120 train-night hard + 100 validation + 24 held-out test); pass `--rapid-only` for the 144 hard/test subset or `--all-frames` for all 964. The default set is required before training because validation and test labels must be human-reviewed. Drag to add boxes, choose classes with `1` car, `2` motorcycle, `3` bus, `4` truck (or hover a box and press `1..4` to reclassify); Space accepts all boxes & advances, `A` strips `vlm_rescue` boxes & advances, Backspace rejects, right-click removes a box, `Z` undoes (per-frame), `D` toggles adaptive deglare, `V` toggles Qwen overlay, `S` toggles synthetic rain preview, `R` toggles Road ROI, and Export JSON downloads the decisions. The server atomically writes `triage_decisions.json` when filesystem writes are available; otherwise the browser keeps a localStorage copy and warns visibly. Keep the downloaded JSON alongside the manifest and pass it to `export_labels.py`.

## Label export

```powershell
python 03_cv_yolo_pipeline/v4_active_learning/export_labels.py --decisions path\to\triage_decisions.json --out path\to\labels
```

Outputs COCO JSON and YOLO normalized TXT with `0 car, 1 motorcycle, 2 bus, 3 truck`. Review the exported labels before training; train-day frames without human review use V3.6 teacher pseudo-labels, while hard-night, validation, and held-out test frames require human-reviewed decisions. The camera ZIP previews contain Friend overlays and must never be used for training.

## Synthetic augmentation

`day_to_night_rain_aug.py` performs deterministic, geometry-preserving photometric transformations with Pillow and NumPy. After the human-reviewed export passes preflight, create 450 distinct synthetic train-day images without modifying validation/test:

```powershell
python 03_cv_yolo_pipeline/v4_active_learning/build_synthetic_train.py --dataset .\v4_export --out .\v4_export_synthetic --count 450 --seed 20261126
```

The builder duplicates each selected image's boxes and YOLO labels, records source IDs/seeds/SHA-256 in `v4_synthetic_manifest.json`, and writes a new dataset directory. Review the synthetic montage against the real-night validation set before using this augmentation as a performance claim.
## Important limits

No human annotations have been entered yet, no V4 checkpoint exists, and no V4 training, held-out showdown, or 100-camera production inference has run. The V3.6 teacher inference used to create the 964-frame review proposals has run. Do not report V4 accuracy or cost until those steps finish. `mine_v4_dataset.py` can write files normally outside the restricted host process; in this workspace its output was materialized using the stdout bundle workaround.


## Training preparation (only after review)

1. In the triage UI, review boxes/images and export `triage_decisions.json`.
2. Export split-specific labels and clean images:

```powershell
python 03_cv_yolo_pipeline/v4_active_learning/export_labels.py --decisions path\to\triage_decisions.json --out path\to\v4_export
```

The exporter keeps train/valid/test separate, prefixes filenames with camera ID to avoid collisions, validates manifest indexes/classes/box bounds, and writes RF-DETR COCO (`train`, `valid`, `test`, each with `_annotations.coco.json`) plus YOLO `images/`/`labels/`, `dataset.yaml`, and `v4_dataset_manifest.json`. The manifest reports per-split camera coverage; the default 244-frame human triage is required; the 144-frame rapid subset alone is not enough. Held-out cameras are never added to train. Use a new empty output directory for each export.

3. Upload the reviewed dataset and the 342 MB UVH-26 checkpoint to the existing Modal volume, then launch the guarded L40S trainer:

```powershell
modal volume put bkk-pulse-v34-vol .\v4_export_synthetic /datasets/v4_export
modal volume put bkk-pulse-v34-vol .\UVH-26-MV-YOLOv11-X.pt /checkpoints/UVH-26-MV-YOLOv11-X.pt
modal run 03_cv_yolo_pipeline/v4_active_learning/modal_train_v4.py --dataset-rel datasets/v4_export --weights-rel checkpoints/UVH-26-MV-YOLOv11-X.pt
```

The trainer checks human-reviewed COCO exports, class IDs, camera-disjointness (75/10/15), image existence, and box bounds before scheduling either GPU job. The trainer rejects non-human-reviewed validation/test frames, unsupported training label sources, camera overlap, invalid boxes, missing files, and incomplete 75/10/15 camera coverage. RF-DETR training explicitly sets `run_test=False`; the held-out test split is never evaluated during training or checkpoint selection. This command has only been syntax/preflight-reviewed; no V4 model training has run. RF-DETR dataset layout and training call follow the official RF-DETR guide; YOLO uses the official Ultralytics Python training flow.

## Held-out scoring and production contract

After V4 inference, create a predictions JSON with a `systems` map. Each system must include exactly one record per reviewed test image:

```json
{"systems":{"v4_adapted_2_model":[{"cam_id":26,"timestamp":"2026-08-25 20:30:42","predictions":[{"category_id":1,"bbox":[10,20,30,40],"score":0.91}]}]}}
```

Run the scorer with the human-reviewed test COCO export. It reports per-class and total count MAE, day/night and optional coarse weather-rain MAE, COCO mAP50 and mAP50:95, camera-clustered 95% bootstrap interval, and Friend count MAE on identical frames when the canonical Friend Parquet is supplied. `rain_mm>0` is only a weather proxy, not visual rain ground truth. The 24 gold-eval frames are an exploratory sample, not sufficient to claim performance over all 15 held-out cameras.

```powershell
python 03_cv_yolo_pipeline/v4_active_learning/score_v4_candidates.py --ground-truth .\v4_export_synthetic\test\_annotations.coco.json --predictions .\v4_predictions.json --friend-parquet .\data\vehicle_counts.parquet --weather-parquet .\data\external_weather_poi.parquet --out .\v4_scorecard.json
python 03_cv_yolo_pipeline/v4_active_learning/validate_v4_contract.py --parquet .\v4_vehicle_counts.parquet --out .\v4_contract_report.json
```

The production validator checks exact DATA_CONTRACT columns/types, full 60,029-key coverage against `image_quality_manifest.parquet[is_valid]`, unique keys, non-null finite metrics, derived totals/PCU/occupancy, and camera-specific 15% ROI floor. It reports but does not reject occupancy above 1.0: the canonical contract and existing production data allow this for tall vehicle boxes extending beyond the road ROI polygon (baseline maximum 1.2703). Do not clamp it to satisfy a conflicting draft gate.

No V4 checkpoint, held-out prediction scorecard, or V4 100-camera output exists yet. The validator has passed against the current canonical Friend output; this proves the validator accepts the repository contract, not that any V4 output is complete.
## Qwen3-VL 2D rescue proposals

Run the VLM job only after the V3.6 proposal checkpoint exists. It uses `Qwen/Qwen3-VL-8B-Instruct` on L40S, converts selected inputs to a LAB luminance-CLAHE view without drawing the ROI, requests `[x1,y1,x2,y2]` at 0..1000 scale, preserves raw responses, and renders overlays. It targets 120 hard/night train candidates, 40 validation-night frames, and 24 held-out frames (184 total). Coordinate sanity is forced to cam 26 20:30 and blind cam 126 day before the rest. A malformed/truncated response is marked invalid, never an empty-frame label.

```powershell
modal run 03_cv_yolo_pipeline/v4_active_learning/modal_vlm_rescue_v4.py --limit 184
modal volume get bkk-pulse-v34-vol outputs_v4_vlm_rescue/v4_vlm_rescue_raw.json .\v4_vlm_rescue_raw.json
python 03_cv_yolo_pipeline/v4_active_learning/merge_vlm_rescue_v4.py --raw .\v4_vlm_rescue_raw.json
python 03_cv_yolo_pipeline/v4_active_learning/triage_app.py --port 8790 --proposals 03_cv_yolo_pipeline/v4_active_learning/v4_proposals_with_vlm.json
```

The merge keeps VLM proposals only when ROI coverage is at least 0.20 and both IoU <0.30 and IoS <0.55 against every V3.6 proposal. Qwen boxes display as dashed purple `VLM` candidates. No perspective expected-area bound is applied in this tool because a camera-calibrated expected-area prior has not been implemented; the merge report states this limitation. VLM-generated coordinates/counts remain unverified. Human inspection is required for all accepted training, validation and test frames. Qwen output is only a proposal source, never ground truth.

The fixed visual examples are rendered by `render_v4_review_examples.py` and saved under `v4_review_renders/`. They use clean source frames and CPU replay boxes, with a visible post-NMS count and the corresponding Friend count; treat them as targeted examples only.
