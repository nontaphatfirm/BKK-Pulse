"""Compare V3.6 fused-box counts before/after CPU NMS against the 48-frame VLM audit."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    base = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fused", type=Path, default=base / "recovered_v36_fused_boxes.parquet")
    ap.add_argument("--vlm-audit", type=Path, required=True, help="Path to v36_vlm_audit.parquet")
    args = ap.parse_args()

    if not args.vlm_audit.is_file():
        raise FileNotFoundError(f"VLM audit parquet not found: {args.vlm_audit}")

    spec = importlib.util.spec_from_file_location("cpu_replay", base / "cpu_canary_replay.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    b = pd.read_parquet(args.fused)
    v = pd.read_parquet(args.vlm_audit)
    b["ts_int"] = pd.to_datetime(b.ts_int, unit="us").astype("int64")
    v["ts_int"] = pd.to_datetime(v.timestamp).astype("int64")

    counts = []
    for r in v.itertuples():
        g = b[(b.cam_id == r.cam_id) & (b.ts_int == r.ts_int)]
        boxes = [
            {"cls": int(x.cls_id), "xyxy": (float(x.x1), float(x.y1), float(x.x2), float(x.y2)), "p": float(x.p_fused)}
            for x in g.itertuples()
        ]
        kept, _ = mod.prune(boxes)
        counts.append(
            {
                "cam_id": int(r.cam_id),
                "ts_int": int(r.ts_int),
                "v36_box_total": len(boxes),
                "after_cpu_nms_total": len(kept),
                "vlm_total": int(r.vlm_total),
                "vlm_consistent": bool(r.vlm_consistent),
                "friend_total": int(r.friend_total),
            }
        )
    d = pd.DataFrame(counts)
    d["before_abs_err"] = (d.v36_box_total - d.vlm_total).abs()
    d["after_abs_err"] = (d.after_cpu_nms_total - d.vlm_total).abs()
    q = d[d.vlm_consistent & (d.vlm_total > 0)]
    qc = d[d.vlm_consistent]
    print(
        json.dumps(
            {
                "matched_frames": len(d),
                "consistent_frames_including_zero": len(qc),
                "consistent_nonzero_frames": len(q),
                "before_mae_vlm_consistent_including_zero": float(qc.before_abs_err.mean()) if len(qc) else None,
                "after_mae_vlm_consistent_including_zero": float(qc.after_abs_err.mean()) if len(qc) else None,
                "before_mae_vlm_consistent": float(q.before_abs_err.mean()) if len(q) else None,
                "after_mae_vlm_consistent": float(q.after_abs_err.mean()) if len(q) else None,
                "before_mae_all48": float(d.before_abs_err.mean()),
                "after_mae_all48": float(d.after_abs_err.mean()),
                "mean_boxes_removed_per_frame": float((d.v36_box_total - d.after_cpu_nms_total).mean()),
                "note": "VLM judgments are not ground truth; this is a consistency proxy only.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
