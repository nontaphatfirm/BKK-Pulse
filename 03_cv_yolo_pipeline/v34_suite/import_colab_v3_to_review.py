"""Import Colab V3 full-60,029 GPU verification diffs into local Vehicle Review UI cache (`audit-v1.json`)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pandas as pd


DEFAULT_CACHE = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "BKKPulseReview" / "audit-v1.json"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Merge Colab GPU V3 full verification results into BKKPulseReview audit-v1.json.")
    p.add_argument("--diff-parquet", type=Path, required=True, help="full_60029_verification_diff.parquet downloaded from Colab.")
    p.add_argument("--audit-json", type=Path, default=DEFAULT_CACHE)
    return p.parse_args()


def _parse_frame_key(key: str) -> tuple[int, pd.Timestamp] | None:
    try:
        parts = key.split("/")[-1].replace(".jpg", "").split("_")
        cid = int(parts[0])
        ts = pd.to_datetime(f"{parts[1]}_{parts[2]}", format="%Y%m%d_%H%M%S")
        return cid, pd.Timestamp(ts)
    except Exception:
        return None


def main() -> None:
    args = parse_args()
    if not args.audit_json.exists():
        raise FileNotFoundError(f"Review cache not found: {args.audit_json}")

    backup = args.audit_json.with_name("audit-v1.pre_colab.json")
    if not backup.exists():
        shutil.copy2(args.audit_json, backup)
        print(f"Backed up existing cache -> {backup}")

    with open(args.audit_json, "r", encoding="utf-8") as f:
        audit = json.load(f)

    # audit-v1.json stores {"order": [all 60029 keys], "frames": {key: [risk, "F1|F2", unexp_fg, blobs, ml_prob, ml_pred]}}
    order_list: list[str] = list(audit.get("order", []))
    frames: dict[str, list] = dict(audit.get("frames", {}))
    all_keys = list(dict.fromkeys(order_list + list(frames.keys())))

    diff_df = pd.read_parquet(args.diff_parquet)
    diff_df["timestamp"] = pd.to_datetime(diff_df["timestamp"]).astype("datetime64[us]")
    diff_map = {(int(r.cam_id), pd.Timestamp(r.timestamp)): r for r in diff_df.itertuples(index=False)}

    updated = 0
    for key in all_keys:
        parsed = _parse_frame_key(key)
        if parsed is None:
            continue
        row = diff_map.get(parsed)
        if row is None or pd.isna(getattr(row, "ver_total", np.nan)):
            continue

        entry = list(frames.get(key, [0.0, "", 0.0, 0, 0.0, float(row.ver_total)]))
        old_risk = float(entry[0])
        flag_tokens = [t for t in str(entry[1]).split("|") if t and t != "OK"]
        flag_set = set(flag_tokens)

        if bool(getattr(row, "missing_vehicle_flag", False)):
            flag_set.update(["SEVERE_UNDERCOUNT", "V3_GPU_MISSING"])
        if bool(getattr(row, "overcount_flag", False)):
            flag_set.update(["ML_OVERCOUNT", "V3_GPU_OVERCOUNT"])
        if bool(getattr(row, "truck_swap_flag", False)):
            flag_set.update(["TRUCK_BUS_CONFUSION", "V3_GPU_TRUCK_SWAP"])
        if bool(getattr(row, "cleanlab_issue_flag", False)):
            flag_set.update(["ML_META_HIGH_RISK", "V3_CLEANLAB_ISSUE"])
        if int(getattr(row, "curbside_parked_count", 0) or 0) > 0:
            flag_set.add("CURBSIDE_PARKED")

        disp = float(getattr(row, "dispute_score", 0.0))
        new_risk = round(max(old_risk, min(100.0, disp * 3.0)), 1)
        if flag_set:
            frames[key] = [
                new_risk,
                "|".join(sorted(flag_set)),
                float(entry[2]),
                int(entry[3]),
                max(float(entry[4]), round(1.0 - float(getattr(row, "cleanlab_quality_score", 1.0)), 3)),
                round(float(row.ver_total), 1),
            ]
        elif key in frames:
            frames[key][0] = new_risk
            frames[key][5] = round(float(row.ver_total), 1)
        updated += 1

    audit["frames"] = frames
    audit["order"] = sorted(
        all_keys,
        key=lambda k: float(frames[k][0]) if k in frames else 0.0,
        reverse=True,
    )

    with open(args.audit_json, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False)
    print(f"Updated {updated}/{len(diff_map)} Colab-verified frames in {args.audit_json} (total flagged={len(frames)}). Refresh http://127.0.0.1:8765/!")


if __name__ == "__main__":
    main()
