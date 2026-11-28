"""
Stratified Ground-Truth Vehicle Counting Audit Utility (Module 03).

Generates a deterministic 40-frame stratified sample across 5 regimes
(Day Normal, Night/Glare, Rain/Wet, High Congestion, Far-Field Cam 1815)
so human annotators can log true vehicle counts (`gt_car`, `gt_motorcycle`,
`gt_bus`, `gt_truck`) and evaluate real Counting MAE, RMSE, MAPE, and Bias
without circular multi-model agreement metrics.

Usage:
    python 03_cv_yolo_pipeline/src/prepare_gt_audit.py --generate
    python 03_cv_yolo_pipeline/src/prepare_gt_audit.py --evaluate
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "Dataset_Clean_V1" / "image_quality_manifest.parquet"
VEH_PATH = PROJECT_ROOT / "data" / "vehicle_counts.parquet"
ANALYTICS_PATH = PROJECT_ROOT / "data" / "analytics_traffic_metrics.parquet"
DEFAULT_CSV_PATH = PROJECT_ROOT / "03_cv_yolo_pipeline" / "workspace" / "gt_audit_template.csv"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "03_cv_yolo_pipeline" / "workspace" / "gt_audit_metrics.json"


def generate_audit_template(
    out_csv: Path = DEFAULT_CSV_PATH,
    n_per_stratum: int = 8,
    seed: int = 42,
) -> Path:
    """Create a 40-frame stratified CSV template for manual vehicle counting."""
    man = pd.read_parquet(
        MANIFEST_PATH,
        columns=["cam_id", "timestamp", "hour", "clean_rel_path", "is_valid", "brightness_mean", "glare_ratio"],
    )
    man = man[man["is_valid"]].copy()
    veh = pd.read_parquet(VEH_PATH)
    df = veh.merge(man, on=["cam_id", "timestamp"], how="inner")

    if ANALYTICS_PATH.exists():
        ana = pd.read_parquet(
            ANALYTICS_PATH,
            columns=["cam_id", "timestamp", "congestion_index", "visual_rain_flag", "wet_road_flag"],
        )
        df = df.merge(ana, on=["cam_id", "timestamp"], how="left")
    else:
        df["congestion_index"] = df["road_occupancy_ratio"] * 100.0
        df["visual_rain_flag"] = False
        df["wet_road_flag"] = False

    rng = np.random.default_rng(seed)
    strata_masks = [
        ("far_field_cam1815", df["cam_id"] == 1815),
        ("rain_or_wet", df["visual_rain_flag"].fillna(False) | df["wet_road_flag"].fillna(False)),
        ("night_glare", (df["hour"] >= 18) | (df["brightness_mean"] < 80.0) | (df["glare_ratio"] > 0.05)),
        ("high_congestion", df["congestion_index"] >= 65.0),
        ("day_normal", (df["hour"] < 18) & (df["congestion_index"] < 65.0)),
    ]

    chosen_idx: list[int] = []
    chosen_strata: dict[int, str] = {}
    used_keys: set[tuple[int, pd.Timestamp]] = set()

    for stratum_name, mask in strata_masks:
        pool = df[mask].copy()
        pool = pool[~pool.apply(lambda r: (int(r["cam_id"]), r["timestamp"]) in used_keys, axis=1)]
        if pool.empty:
            continue
        k = min(n_per_stratum, len(pool))
        pick = rng.choice(pool.index.to_numpy(), size=k, replace=False)
        for idx in pick:
            chosen_idx.append(int(idx))
            chosen_strata[int(idx)] = stratum_name
            used_keys.add((int(df.loc[idx, "cam_id"]), df.loc[idx, "timestamp"]))

    sample = df.loc[chosen_idx].copy()
    sample["stratum"] = [chosen_strata[i] for i in chosen_idx]
    sample["gt_car"] = ""
    sample["gt_motorcycle"] = ""
    sample["gt_bus"] = ""
    sample["gt_truck"] = ""
    sample["notes"] = ""

    cols = [
        "stratum",
        "cam_id",
        "timestamp",
        "clean_rel_path",
        "car_count",
        "motorcycle_count",
        "bus_count",
        "truck_count",
        "total_vehicle_count",
        "pcu_score",
        "gt_car",
        "gt_motorcycle",
        "gt_bus",
        "gt_truck",
        "notes",
    ]
    sample = sample[cols].sort_values(["stratum", "cam_id", "timestamp"]).reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(out_csv, index=False)
    print(f"[GT Audit] Generated {len(sample)} stratified frames -> {out_csv.relative_to(PROJECT_ROOT)}")
    return out_csv


def evaluate_audit_csv(
    csv_path: Path = DEFAULT_CSV_PATH,
    out_json: Path = DEFAULT_METRICS_PATH,
) -> dict:
    """Compute Counting MAE, RMSE, MAPE, and Bias from completed ground-truth CSV."""
    df = pd.read_csv(csv_path)
    gt_cols = ["gt_car", "gt_motorcycle", "gt_bus", "gt_truck"]
    pred_cols = ["car_count", "motorcycle_count", "bus_count", "truck_count"]

    complete_mask = df[gt_cols].notna().all(axis=1)
    done = df[complete_mask].copy()
    if done.empty:
        print("[GT Audit] No completed human annotations yet (gt_* columns are blank).")
        return {"annotated_frames": 0}

    for c in gt_cols:
        done[c] = pd.to_numeric(done[c], errors="raise").astype(float)

    done["gt_total"] = done[gt_cols].sum(axis=1)
    done["pred_total"] = done[pred_cols].sum(axis=1)
    done["gt_pcu"] = (
        1.0 * done["gt_car"]
        + 0.33 * done["gt_motorcycle"]
        + 2.5 * done["gt_bus"]
        + 1.5 * done["gt_truck"]
    )
    done["pred_pcu"] = (
        1.0 * done["car_count"]
        + 0.33 * done["motorcycle_count"]
        + 2.5 * done["bus_count"]
        + 1.5 * done["truck_count"]
    )

    def _err_stats(yt: np.ndarray, yp: np.ndarray) -> dict[str, float]:
        err = yp - yt
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        bias = float(np.mean(err))
        nonzero = yt > 0
        mape = float(np.mean(np.abs(err[nonzero]) / yt[nonzero]) * 100.0) if nonzero.any() else 0.0
        return {
            "mae": round(mae, 3),
            "rmse": round(rmse, 3),
            "bias": round(bias, 3),
            "mape_pct": round(mape, 2),
        }

    report = {
        "annotated_frames": int(len(done)),
        "total_vehicle_count": _err_stats(done["gt_total"].to_numpy(), done["pred_total"].to_numpy()),
        "pcu_score": _err_stats(done["gt_pcu"].to_numpy(), done["pred_pcu"].to_numpy()),
        "per_class": {
            cls_name: _err_stats(done[f"gt_{cls_name}"].to_numpy(), done[f"{cls_name}_count"].to_numpy())
            for cls_name in ("car", "motorcycle", "bus", "truck")
        },
        "by_stratum": {
            str(s): {
                "n": int(len(g)),
                **_err_stats(g["gt_total"].to_numpy(), g["pred_total"].to_numpy()),
            }
            for s, g in done.groupby("stratum")
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Module 03 Stratified Ground-Truth Audit Utility")
    parser.add_argument("--generate", action="store_true", help="Generate stratified CSV template.")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate completed CSV annotations.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV_PATH)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.generate or (not args.evaluate and not args.csv.exists()):
        generate_audit_template(args.csv)
    if args.evaluate:
        evaluate_audit_csv(args.csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
