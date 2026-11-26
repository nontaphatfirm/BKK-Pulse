# Friend 60K Failure-Signal Audit (CPU, reproducible descriptive audit)

**Purpose.** Rank candidate frames for review and motivate domain adaptation. This is a weak-label / consistency audit of the existing Friend output, not verified detector error or ground truth.

## Dataset and observed distribution

- `vehicle_counts.parquet`: **60,029 frames, 100 cameras, 13 columns**; all records are present in the current output.
- Total vehicle count: mean **10.52**, 95th percentile **27**, maximum **69**. Mean class counts: car **7.31**, motorcycle **2.44**, bus **0.16**, truck **0.61** per frame.
- Night is defined here as local timestamp hour `>=18`: **12,727 frames**. Night mean total count **8.67**, mean foreground ratio **0.332**, mean road occupancy **0.164**. Daytime (<18) means are **11.02**, **0.277**, and **0.182** respectively.
- Failure ranking signal: `foreground_ratio - 1.2 * road_occupancy_ratio`. Across all frames its median is **0.008**, p95 **0.550**, p99 **0.736**, max **0.984**; the top 1% is **601 frames**. The formula is a triage heuristic; scene geometry, shadows, wet-road glare, ROI mismatch, and oversized boxes can all affect it.
- By camera, the highest mean mismatch scores are cam `1815` (**0.482**), `158` (**0.443**), `206` (**0.431**), `599` (**0.430**), `546` (**0.405**), `938` (**0.353**), `141` (**0.349**), `135` (**0.339**). These rankings identify where to inspect first; they do not prove that Friend is wrong.
- The joined quality manifest flags **19,706** frames for night/dark/glare conditions. Such flags guide sampling only.

## Why domain adaptation is the next experiment

Bangkok CCTV is low resolution (`352×288`), has elevated/oblique viewpoints, dense overlapping motorcycles, strong day/night domain shift, headlight bloom and rain reflections. Adding more zero-shot experts or tiles may recover objects, but also increases runtime/cost and can produce inconsistent box semantics. V4 tests whether a shared four-class box convention, camera-disjoint fine-tuning, audited hard-frame labels and geometry-preserving night/rain augmentation improve accuracy enough to justify training and deployment.

The V4 split is camera-disjoint (75 train / 10 validation / 15 held-out cameras). Selection uses Friend counts and image-quality fields to locate informative examples; it does **not** turn Friend counts into labels. V3.6 and Qwen3-VL outputs are also proposals only. The held-out set must remain out of training and checkpoint selection, and reported performance must be scored against human-reviewed boxes/counts on identical frames.

## V4 evidence currently available

- 964 clean frames were sampled and mapped to the original image archive; 720 train-day, 120 train hard/night, 100 validation, 24 held-out review candidates.
- V3.6 five-expert inference produced **35,540 box proposals on 962/964 frames**. These are review proposals, not accuracy evidence.
- Candidate Qwen3-VL rescue is run only on 184 selected hard/night/evaluation frames. Its output must remain visibly separate in triage and human-reviewed; model-generated zero, class or box is never treated as truth.
- V4 checkpoint, human-reviewed export, held-out scorecard and 60,029-row V4 production output do not exist yet.

## Reproduction

`mine_v4_dataset.py` reads the Friend parquet and image-quality manifest; it computes camera-disjoint splits and the `foreground_ratio - 1.2*road_occupancy_ratio` signal. The descriptive statistics above were independently recomputed from the current `data/vehicle_counts.parquet` with pandas. Preserve the source hashes and version the manifest before comparing later runs.
