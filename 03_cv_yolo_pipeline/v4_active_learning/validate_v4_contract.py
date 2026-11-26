"""Validate a V4 production Parquet against DATA_CONTRACT.md and the clean-image manifest."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["cam_id", "timestamp", "car_count", "motorcycle_count", "bus_count", "truck_count", "total_vehicle_count", "pcu_score", "bbox_total_area", "road_roi_area", "road_occupancy_ratio", "foreground_ratio", "filtered_static_boxes"]
INT_COLUMNS = ["cam_id", "car_count", "motorcycle_count", "bus_count", "truck_count", "total_vehicle_count", "filtered_static_boxes"]
FLOAT_COLUMNS = ["pcu_score", "bbox_total_area", "road_roi_area", "road_occupancy_ratio", "foreground_ratio"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parquet", required=True, type=Path)
    ap.add_argument("--manifest", type=Path, default=Path("Dataset_Clean_V1/image_quality_manifest.parquet"))
    ap.add_argument("--camera-info", type=Path, default=Path("Dataset_Clean_V1/cctv_info_cleaned.parquet"))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    out = pd.read_parquet(args.parquet)
    manifest = pd.read_parquet(args.manifest)
    cameras = pd.read_parquet(args.camera_info)
    missing = sorted(set(COLUMNS) - set(out.columns))
    extra = sorted(set(out.columns) - set(COLUMNS))
    if missing or extra:
        raise ValueError(f"Contract columns mismatch; missing={missing}, extra={extra}")
    if out.isna().any().any():
        raise ValueError(f"Null values in columns: {out.columns[out.isna().any()].tolist()}")
    if out["timestamp"].dt.tz is not None:
        raise ValueError("timestamp must be timezone-naive local Asia/Bangkok wall time")
    for col in INT_COLUMNS:
        if not pd.api.types.is_dtype_equal(out[col].dtype, np.dtype("int64")):
            raise ValueError(f"{col} must be int64; got {out[col].dtype}")
    for col in FLOAT_COLUMNS:
        if not pd.api.types.is_dtype_equal(out[col].dtype, np.dtype("float64")):
            raise ValueError(f"{col} must be float64; got {out[col].dtype}")
    if out.duplicated(["cam_id", "timestamp"]).any():
        raise ValueError("Duplicate (cam_id,timestamp) primary keys")
    if len(out) != 60029 or out.cam_id.nunique() != 100:
        raise ValueError(f"Expected 60,029 rows across 100 cameras; got {len(out)} rows / {out.cam_id.nunique()} cameras")

    valid = manifest.loc[manifest["is_valid"].astype(bool), ["cam_id", "timestamp"]].copy()
    valid["timestamp"] = pd.to_datetime(valid["timestamp"]).dt.tz_localize(None)
    keys = ["cam_id", "timestamp"]
    compared = out[keys].merge(valid[keys], on=keys, how="outer", indicator=True)
    missing_keys = int((compared["_merge"] == "right_only").sum())
    extra_keys = int((compared["_merge"] == "left_only").sum())
    if missing_keys or extra_keys or len(valid) != 60029:
        raise ValueError(f"Frame-key mismatch against is_valid manifest: missing={missing_keys}, extra={extra_keys}, manifest_valid={len(valid)}")

    if (out[INT_COLUMNS[1:]] < 0).any().any():
        raise ValueError("Negative counts or filtered_static_boxes")
    if not np.isfinite(out[FLOAT_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite float metric")
    total = out["car_count"] + out["motorcycle_count"] + out["bus_count"] + out["truck_count"]
    if not np.array_equal(total.to_numpy(), out["total_vehicle_count"].to_numpy()):
        raise ValueError("total_vehicle_count does not equal the sum of class counts")
    expected_pcu = out.car_count + .33*out.motorcycle_count + 2.5*out.bus_count + 2.5*out.truck_count
    if not np.allclose(expected_pcu, out.pcu_score, atol=1e-4, rtol=0):
        raise ValueError("pcu_score does not match DATA_CONTRACT weights")
    if (out[["bbox_total_area", "road_roi_area"]] < 0).any().any() or (out.road_roi_area <= 0).any():
        raise ValueError("Invalid area metrics")
    if ((out.foreground_ratio < 0) | (out.foreground_ratio > 1)).any():
        raise ValueError("foreground_ratio must be in [0,1]")
    expected_occ = out.bbox_total_area / out.road_roi_area
    if not np.allclose(expected_occ.round(4), out.road_occupancy_ratio, atol=1e-4, rtol=0):
        raise ValueError("road_occupancy_ratio does not equal bbox_total_area / road_roi_area")

    info = cameras[["cam_id", "img_width", "img_height"]].copy()
    checked = out[["cam_id", "road_roi_area"]].merge(info, on="cam_id", how="left", validate="many_to_one")
    if checked[["img_width", "img_height"]].isna().any().any():
        raise ValueError("Missing frame dimensions for one or more cameras")
    frame_area = checked.img_width.astype(float) * checked.img_height.astype(float)
    area_overflow = int((out.bbox_total_area.to_numpy() > frame_area.to_numpy() + 1e-6).sum())
    if area_overflow:
        raise ValueError(f"{area_overflow} rows have union box area larger than the image")
    roi_floor_violations = int((checked.road_roi_area + 1e-6 < .15*frame_area).sum())
    if roi_floor_violations:
        raise ValueError(f"{roi_floor_violations} rows violate 15% road ROI floor")

    report = {"parquet": str(args.parquet), "rows": len(out), "columns": len(out.columns), "cameras": int(out.cam_id.nunique()),
              "manifest_valid_rows": len(valid), "missing_keys": missing_keys, "extra_keys": extra_keys,
              "null_cells": int(out.isna().sum().sum()), "negative_counts": 0, "roi_floor_violations": roi_floor_violations, "bbox_area_overflow_rows": area_overflow,
              "max_road_occupancy_ratio": float(out.road_occupancy_ratio.max()),
              "occupancy_over_1_rows": int((out.road_occupancy_ratio > 1).sum()),
              "derived_total_max_abs_error": int((total-out.total_vehicle_count).abs().max()),
              "derived_pcu_max_abs_error": float((expected_pcu-out.pcu_score).abs().max()), "status": "PASS",
              "evening_hour_summary": out.loc[out.timestamp.dt.hour.between(17,21)].groupby(out.timestamp.dt.hour).agg(frames=("cam_id","size"),mean_total=("total_vehicle_count","mean"),mean_foreground_ratio=("foreground_ratio","mean")).round(4).to_dict(orient="index")}
    # DATA_CONTRACT.md explicitly permits observed occupancy above 1.0 when tall boxes extend outside the ROI polygon.
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()