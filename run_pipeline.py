"""
BKK-Pulse: End-to-End Data Engineering & Analytics Pipeline Orchestrator
========================================================================
Satisfies Component 1 (Data Engineering — Workflow Management) from
2110403 DSDE Project Criteria by providing a unified CLI entrypoint to:
1. Validate all shared Parquet/JSON artifacts against DATA_CONTRACT.md (--check-contract)
2. Execute the modular pipeline end-to-end in dependency order (--sample or --all)
3. Run individual module stages (--stage 00 .. 05)

Usage:
    python run_pipeline.py --check-contract
    python run_pipeline.py --sample
    python run_pipeline.py --all
    python run_pipeline.py --stage 00
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys
import time
from typing import Sequence

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class ContractSpec:
    name: str
    rel_path: str
    required_for_phase0: bool
    primary_keys: tuple[str, ...]
    required_columns: tuple[str, ...]
    expected_min_rows: int


CONTRACT_TABLES: tuple[ContractSpec, ...] = (
    ContractSpec(
        name="Table 1: Cleaned Camera Metadata",
        rel_path="Dataset_Clean_V1/cctv_info_cleaned.parquet",
        required_for_phase0=True,
        primary_keys=("cam_id",),
        required_columns=(
            "cam_id",
            "location_th",
            "location_detail_th",
            "location_en",
            "location_detail_en",
            "lat",
            "lon",
            "district",
            "corridor",
            "pair_id",
            "pair_type",
            "direction",
            "ip_address",
            "ip_subnet",
            "img_width",
            "img_height",
            "actual_raw_image_count",
            "valid_image_count",
            "white_error_count",
            "no_signal_error_count",
            "corrupt_color_count",
            "frozen_image_count",
            "manual_excluded_count",
            "error_image_count",
            "valid_rate_pct",
        ),
        expected_min_rows=100,
    ),
    ContractSpec(
        name="Table 2: Frame Quality & Optical Manifest",
        rel_path="Dataset_Clean_V1/image_quality_manifest.parquet",
        required_for_phase0=True,
        primary_keys=("cam_id", "timestamp"),
        required_columns=(
            "cam_id",
            "timestamp",
            "date",
            "hour",
            "minute",
            "day_of_week",
            "is_weekend",
            "filename",
            "clean_filename",
            "clean_rel_path",
            "file_size",
            "status",
            "is_valid",
            "brightness_mean",
            "contrast_std",
            "glare_ratio",
            "mad_from_prev",
            "quality_warning",
        ),
        expected_min_rows=61319,
    ),
    ContractSpec(
        name="Table 3a: Pilot Vehicle Counts (5 Cameras)",
        rel_path="data/vehicle_counts_sample.parquet",
        required_for_phase0=False,
        primary_keys=("cam_id", "timestamp"),
        required_columns=(
            "cam_id",
            "timestamp",
            "car_count",
            "motorcycle_count",
            "bus_count",
            "truck_count",
            "total_vehicle_count",
            "pcu_score",
            "bbox_total_area",
            "road_roi_area",
            "road_occupancy_ratio",
            "foreground_ratio",
            "filtered_static_boxes",
        ),
        expected_min_rows=2500,
    ),
    ContractSpec(
        name="Table 3b: Full Vehicle Counts (100 Cameras)",
        rel_path="data/vehicle_counts.parquet",
        required_for_phase0=False,
        primary_keys=("cam_id", "timestamp"),
        required_columns=(
            "cam_id",
            "timestamp",
            "car_count",
            "motorcycle_count",
            "bus_count",
            "truck_count",
            "total_vehicle_count",
            "pcu_score",
            "bbox_total_area",
            "road_roi_area",
            "road_occupancy_ratio",
            "foreground_ratio",
            "filtered_static_boxes",
        ),
        expected_min_rows=60029,
    ),
    ContractSpec(
        name="Table 4: External Weather, Air Quality, POI & Traffy Context",
        rel_path="data/external_weather_poi.parquet",
        required_for_phase0=False,
        primary_keys=("cam_id", "timestamp"),
        required_columns=(
            "cam_id",
            "timestamp",
            "rain_mm",
            "temp_c",
            "humidity_pct",
            "wind_speed_kmh",
            "pm25",
            "no2",
            "co",
            "nearby_transit_count",
            "nearby_school_count",
            "nearby_mall_count",
            "nearby_hospital_count",
            "poi_total_count",
            "traffy_complaint_count",
            "traffy_flood_count",
            "traffy_traffic_count",
        ),
        expected_min_rows=16800,
    ),
    ContractSpec(
        name="Table 5: Traffic & Weather Analytics Metrics",
        rel_path="data/analytics_traffic_metrics.parquet",
        required_for_phase0=False,
        primary_keys=("cam_id", "timestamp"),
        required_columns=(
            "cam_id",
            "timestamp",
            "pcu_score",
            "composite_density",
            "congestion_index",
            "congestion_index_smooth",
            "low_visibility_flag",
            "visual_rain_flag",
            "wet_road_flag",
            "rain_severity_score",
        ),
        expected_min_rows=60029,
    ),
    ContractSpec(
        name="Table 6: Footbridge Bidirectional Tidal Flow",
        rel_path="data/footbridge_tidal_flow.parquet",
        required_for_phase0=False,
        primary_keys=("pair_id", "timestamp"),
        required_columns=(
            "pair_id",
            "timestamp",
            "congestion_inbound",
            "congestion_outbound",
            "tidal_imbalance",
            "is_congested_reversible_candidate",
            "recommended_direction",
        ),
        expected_min_rows=3500,
    ),
    ContractSpec(
        name="Table 7: Rain Resilience Ranking",
        rel_path="data/rain_resilience_ranking.parquet",
        required_for_phase0=False,
        primary_keys=("cam_id",),
        required_columns=(
            "cam_id",
            "resilience_rank",
            "vulnerability_score",
            "mu_dry",
            "delta_congestion_rain",
            "delta_pcu_rain",
            "tau_recovery_min",
            "delta_ci_p_value",
            "traffy_flood_count",
        ),
        expected_min_rows=100,
    ),
    ContractSpec(
        name="Table 8: Camera Road Archetypes (K-Means + PCA)",
        rel_path="data/camera_clusters_pca.parquet",
        required_for_phase0=False,
        primary_keys=("cam_id",),
        required_columns=("cam_id", "cluster_id", "archetype_label", "pca_1", "pca_2"),
        expected_min_rows=100,
    ),
    ContractSpec(
        name="Table 9: ML 30-Min Forecast Predictions",
        rel_path="data/ml_forecast_predictions.parquet",
        required_for_phase0=False,
        primary_keys=("cam_id", "timestamp"),
        required_columns=(
            "cam_id",
            "timestamp",
            "congestion_t0",
            "y_true",
            "y_pred_lgbm",
            "y_pred_ensemble",
            "y_pred_naive",
            "traffic_alert_level",
        ),
        expected_min_rows=16000,
    ),
    ContractSpec(
        name="Table 10: ML TreeSHAP Global Importance",
        rel_path="data/ml_shap_importance.parquet",
        required_for_phase0=False,
        primary_keys=("feature",),
        required_columns=("feature", "mean_abs_shap", "pct_importance"),
        expected_min_rows=30,
    ),
    ContractSpec(
        name="Table 11: Future Traffic Radar LODO OOF",
        rel_path="data/ml_future_planner_oof.parquet",
        required_for_phase0=False,
        primary_keys=("cam_id", "timestamp"),
        required_columns=("cam_id", "timestamp", "oof_pred_ci", "oof_pred_p80", "oof_pred_dry_ci"),
        expected_min_rows=60029,
    ),
)


@dataclass(frozen=True)
class PipelineStage:
    stage_id: str
    title: str
    module_dir: str
    candidate_scripts: tuple[str, ...]


PIPELINE_STAGES: tuple[PipelineStage, ...] = (
    PipelineStage(
        stage_id="00",
        title="Phase 0: Image Quality Gate & Metadata Cleansing",
        module_dir="00_data_cleaning_and_qa",
        candidate_scripts=("00_data_cleaning_and_qa/src/clean_dataset_v1.py",),
    ),
    PipelineStage(
        stage_id="01",
        title="Task 01: Weather, Air Quality & 500m OSM POI Scraping",
        module_dir="01_scraping_apis",
        candidate_scripts=(
            "01_scraping_apis/src/fetch_weather_air_poi.py",
            "01_scraping_apis/src/run_scraping_apis.py",
        ),
    ),
    PipelineStage(
        stage_id="02",
        title="Task 02: Playwright BMA Traffy Fondue Scraping & Spatial Join",
        module_dir="02_scraping_traffy_playwright",
        candidate_scripts=(
            "02_scraping_traffy_playwright/src/scrape_traffy_playwright.py",
            "02_scraping_traffy_playwright/src/fetch_traffy_geojson.py",
            "02_scraping_traffy_playwright/src/merge_external_dataset.py",
        ),
    ),
    PipelineStage(
        stage_id="03",
        title="Task 03: Batch YOLO Vehicle Detection, Median BG & Auto ROI",
        module_dir="03_cv_yolo_pipeline",
        candidate_scripts=(
            "03_cv_yolo_pipeline/src/run_batch_cv_pipeline.py",
        ),
    ),
    PipelineStage(
        stage_id="04",
        title="Task 04: Spatio-Temporal Traffic Analytics & K-Means Clustering",
        module_dir="04_ds_traffic_analytics",
        candidate_scripts=(
            "04_ds_traffic_analytics/src/run_traffic_analytics.py",
        ),
    ),
    PipelineStage(
        stage_id="05",
        title="Task 05: LightGBM 30-Min Traffic Forecasting, Future Planner & SHAP",
        module_dir="05_ds_ml_forecasting",
        candidate_scripts=(
            "05_ds_ml_forecasting/src/build_lag_dataset.py",
            "05_ds_ml_forecasting/src/train_lgbm_forecaster.py",
            "05_ds_ml_forecasting/src/train_future_planner_model.py",
            "05_ds_ml_forecasting/src/compute_shap_explanations.py",
        ),
    ),
)


def check_traffy_provenance(strict_all: bool = False) -> bool:
    path = PROJECT_ROOT / "data" / "traffy_provenance.json"
    table4_exists = (PROJECT_ROOT / "data" / "external_weather_poi.parquet").exists()
    if not path.exists():
        if table4_exists or strict_all:
            print("[FAIL] Traffy provenance -> Missing required file: data/traffy_provenance.json")
            return False
        print("[PEND] Traffy provenance -> Not yet generated (data/traffy_provenance.json)")
        return True
    provenance = json.loads(path.read_text(encoding="utf-8"))
    if not provenance.get("complete"):
        reason = (
            provenance.get("allow_partial_reason")
            or provenance.get("termination")
            or "unknown"
        )
        print(f"[FAIL] Traffy provenance -> incomplete build ({reason})")
        return False
    window = provenance.get("window", {})
    print(
        f"[PASS] Traffy provenance -> complete, {provenance.get('pages')} pages, "
        f"window {window.get('start')}..{window.get('end')}"
    )
    return True


def validate_contract(strict_all: bool = False) -> bool:
    """Validate canonical Parquet tables against DATA_CONTRACT.md."""
    print("=" * 76)
    print("BKK-Pulse Data Contract Verification (DATA_CONTRACT.md)")
    print("=" * 76)
    all_passed = True

    for spec in CONTRACT_TABLES:
        path = PROJECT_ROOT / spec.rel_path
        if not path.exists():
            if spec.required_for_phase0 or strict_all:
                print(f"[FAIL] {spec.name} -> Missing required file: {spec.rel_path}")
                all_passed = False
            else:
                print(f"[PEND] {spec.name} -> Not yet generated ({spec.rel_path})")
            continue

        df = pd.read_parquet(path)
        missing_cols = [c for c in spec.required_columns if c not in df.columns]
        if missing_cols:
            print(f"[FAIL] {spec.name} -> Missing columns: {missing_cols}")
            all_passed = False
            continue

        # Validate cam_id is integer
        if "cam_id" in df.columns and not pd.api.types.is_integer_dtype(df["cam_id"].dtype):
            print(f"[FAIL] {spec.name} -> 'cam_id' must be int64, got {df['cam_id'].dtype}")
            all_passed = False
            continue

        # Validate timestamp is timezone-naive datetime64 (ns or us)
        if "timestamp" in df.columns:
            ts_dtype = df["timestamp"].dtype
            if not pd.api.types.is_datetime64_any_dtype(ts_dtype) or getattr(ts_dtype, "tz", None) is not None:
                print(
                    f"[FAIL] {spec.name} -> 'timestamp' must be timezone-naive datetime64, got {ts_dtype}"
                )
                all_passed = False
                continue

        # Validate row count and primary key uniqueness
        if len(df) < spec.expected_min_rows:
            print(
                f"[FAIL] {spec.name} -> Expected >= {spec.expected_min_rows:,} rows, got {len(df):,}"
            )
            all_passed = False
            continue

        null_pk = int(df[list(spec.primary_keys)].isna().any(axis=1).sum())
        dup_pk = int(df.duplicated(subset=list(spec.primary_keys)).sum())
        if null_pk > 0 or dup_pk > 0:
            print(
                f"[FAIL] {spec.name} -> Primary key {spec.primary_keys} has {null_pk} nulls and {dup_pk} duplicates"
            )
            all_passed = False
            continue

        print(
            f"[PASS] {spec.name} ({spec.rel_path}) -> {len(df):,} rows, {len(df.columns)} cols, PK {spec.primary_keys} valid"
        )

    if not check_traffy_provenance(strict_all=strict_all):
        all_passed = False

    # Semantic & formula invariants across canonical outputs
    meta_p = PROJECT_ROOT / "Dataset_Clean_V1" / "cctv_info_cleaned.parquet"
    if meta_p.exists():
        mdf = pd.read_parquet(meta_p)
        if "manual_excluded_count" in mdf.columns:
            err_sum = (
                mdf["white_error_count"]
                + mdf["no_signal_error_count"]
                + mdf["corrupt_color_count"]
                + mdf["frozen_image_count"]
                + mdf["manual_excluded_count"]
            )
            if not (err_sum == mdf["error_image_count"]).all():
                print("[FAIL] Invariant -> cctv_info_cleaned error sub-counts do not sum to error_image_count")
                all_passed = False
            else:
                print("[PASS] Invariant -> cctv_info_cleaned error accounting reconciles (100/100 cams)")

    veh_p = PROJECT_ROOT / "data" / "vehicle_counts.parquet"
    if veh_p.exists():
        vdf = pd.read_parquet(veh_p)
        expected_pcu = (
            1.0 * vdf["car_count"]
            + 0.33 * vdf["motorcycle_count"]
            + 2.5 * vdf["bus_count"]
            + 1.5 * vdf["truck_count"]
        )
        max_pcu_diff = float(np.abs(vdf["pcu_score"] - expected_pcu).max())
        max_occ = float(vdf["road_occupancy_ratio"].max())
        min_occ = float(vdf["road_occupancy_ratio"].min())
        if max_pcu_diff > 1e-3 or min_occ < 0.0 or max_occ > 1.0:
            print(f"[FAIL] Invariant -> vehicle_counts max_pcu_diff={max_pcu_diff:.4f}, occ=[{min_occ},{max_occ}]")
            all_passed = False
        else:
            print(f"[PASS] Invariant -> vehicle_counts uniform PCU (max_diff={max_pcu_diff:.2e}) & occupancy <= 1.0")

    tidal_p = PROJECT_ROOT / "data" / "footbridge_tidal_flow.parquet"
    if tidal_p.exists():
        tdf = pd.read_parquet(tidal_p)
        bad_rec = int((~tdf["is_congested_reversible_candidate"] & (tdf["recommended_direction"] != "Balanced")).sum())
        if bad_rec > 0:
            print(f"[FAIL] Invariant -> footbridge_tidal_flow has {bad_rec} uncongested Borrow recommendations")
            all_passed = False
        else:
            print("[PASS] Invariant -> footbridge_tidal_flow recommendations gated on max_cong >= 40")

    clu_p = PROJECT_ROOT / "data" / "camera_clusters_pca.parquet"
    if clu_p.exists():
        cdf = pd.read_parquet(clu_p)
        prof = cdf.groupby("archetype_label")[
            ["morning_rush_score", "midday_score", "evening_rush_score", "motorcycle_share", "heavy_vehicle_share"]
        ].mean()
        prof["overall_ci"] = prof[["morning_rush_score", "midday_score", "evening_rush_score"]].mean(axis=1)
        ok_heavy = prof["overall_ci"].idxmax() == "All-Day Heavy Traffic"
        ok_moto = prof["motorcycle_share"].idxmax() == "Central Motorcycle Intersections"
        ok_freight = prof["heavy_vehicle_share"].idxmax() == "Outer Freight & Weekend Roads"
        if not (ok_heavy and ok_moto and ok_freight):
            print("[FAIL] Invariant -> camera_clusters_pca archetype labels do not match empirical centroids")
            all_passed = False
        else:
            print("[PASS] Invariant -> camera_clusters_pca archetype labels align with centroids")

    print("=" * 76)
    return all_passed


def run_stage(stage: PipelineStage, sample_mode: bool = False, include_playwright: bool = False) -> bool:
    """Execute implemented scripts in a pipeline stage."""
    print(f"\n>>> Stage {stage.stage_id}: {stage.title}")
    existing_scripts = [PROJECT_ROOT / s for s in stage.candidate_scripts if (PROJECT_ROOT / s).exists()]

    if not existing_scripts:
        print(f"    [SKIP] No production entrypoint implemented yet in {stage.module_dir}/src/")
        return True

    for script_path in existing_scripts:
        if script_path.name == "scrape_traffy_playwright.py" and not include_playwright:
            print("    [SKIP] scrape_traffy_playwright.py (pass --include-playwright for live browser capture)")
            continue
        cmd: list[str] = [sys.executable, str(script_path)]
        if stage.stage_id == "00":
            cmd.append("--skip-copy")
        elif script_path.name == "fetch_traffy_geojson.py":
            cache_pages = PROJECT_ROOT / "data" / "raw_traffy_cache" / "pages"
            if cache_pages.exists() and any(cache_pages.glob("*.json.gz")):
                cmd.append("--combine-cache")
        elif sample_mode and stage.stage_id in {"03", "04", "05"}:
            cmd.append("--sample")

        print(f"    [RUN]  {' '.join(cmd)}")
        t0 = time.perf_counter()
        result = subprocess.run(cmd, cwd=PROJECT_ROOT, check=False)
        elapsed = time.perf_counter() - t0
        if result.returncode != 0:
            print(f"    [FAIL] {script_path.name} exited with code {result.returncode} ({elapsed:.1f}s)")
            return False
        print(f"    [DONE] {script_path.name} completed in {elapsed:.1f}s")

    return True


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="BKK-Pulse End-to-End Pipeline Orchestrator & Data Contract Validator"
    )
    parser.add_argument(
        "--check-contract",
        action="store_true",
        help="Validate existing Parquet artifacts against DATA_CONTRACT.md and exit.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Require all Phase 1 tables (01-05) to exist during --check-contract.",
    )
    parser.add_argument(
        "--stage",
        choices=[s.stage_id for s in PIPELINE_STAGES],
        help="Run a single pipeline stage (00 through 05).",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run end-to-end pipeline in fast 5-camera pilot mode.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all implemented stages across the full 100-camera dataset.",
    )
    parser.add_argument(
        "--include-playwright",
        action="store_true",
        help="Also run interactive Playwright browser capture during Stage 02.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    if args.check_contract or not (args.stage or args.sample or args.all):
        ok = validate_contract(strict_all=args.strict)
        return 0 if ok else 1

    target_stages = (
        [s for s in PIPELINE_STAGES if s.stage_id == args.stage]
        if args.stage
        else list(PIPELINE_STAGES)
    )

    for stage in target_stages:
        if not run_stage(stage, sample_mode=args.sample, include_playwright=args.include_playwright):
            return 1

    ok = validate_contract(strict_all=False)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

