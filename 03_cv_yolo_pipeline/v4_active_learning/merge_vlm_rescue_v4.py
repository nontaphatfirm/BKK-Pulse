"""Merge Qwen VLM proposals into the human review queue; never labels or GT."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

CLS_ALIAS = {
    "car": "car",
    "sedan": "car",
    "suv": "car",
    "van": "car",
    "pickup": "car",
    "taxi": "car",
    "motorcycle": "motorcycle",
    "motorbike": "motorcycle",
    "scooter": "motorcycle",
    "bus": "bus",
    "truck": "truck",
}
CLS_TO_ID = {"car": 0, "motorcycle": 1, "bus": 2, "truck": 3}


def iou(a: list[float], b: list[float]) -> tuple[float, float]:
    """Compute (IoU, IoS) for two xyxy boxes."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + ab - inter, 1e-9), inter / max(min(aa, ab), 1e-9)


def _roi_mask(cam_rois: list, width: int, height: int) -> np.ndarray:
    img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(img)
    for poly in cam_rois or []:
        pts = [
            (
                max(0, min(width - 1, int(round(float(x) * width)))),
                max(0, min(height - 1, int(round(float(y) * height)))),
            )
            for x, y in poly
        ]
        if len(pts) >= 3:
            draw.polygon(pts, fill=1)
    mask = np.asarray(img, dtype=np.uint8)
    if not mask.any():
        mask[:, :] = 1
    return mask


def _extract_raw_boxes(frame: dict) -> list[dict] | None:
    text = str(frame.get("raw_response", ""))
    decoder = json.JSONDecoder()
    for start, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            payload, _ = decoder.raw_decode(text[start:])
            if isinstance(payload, dict) and isinstance(payload.get("boxes"), list):
                return payload["boxes"]
        except json.JSONDecodeError:
            continue
    if isinstance(frame.get("boxes"), list) and frame.get("parse_status") == "ok":
        # Convert already-parsed pixel boxes into normalized xyxy format if needed.
        w = max(1.0, float(frame.get("width", 1)))
        h = max(1.0, float(frame.get("height", 1)))
        return [
            {
                "class": b.get("class", ""),
                "bbox_1000_xyxy": [
                    float(b["x1"]) * 1000.0 / w,
                    float(b["y1"]) * 1000.0 / h,
                    float(b["x2"]) * 1000.0 / w,
                    float(b["y2"]) * 1000.0 / h,
                ],
            }
            for b in frame["boxes"]
            if all(k in b for k in ("x1", "y1", "x2", "y2"))
        ]
    return None


def main() -> None:
    base = Path(__file__).resolve().parent
    default_props = base / "v4_proposals_clean.json"
    if not default_props.exists():
        default_props = base / "v4_proposals.json"

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=base / "selected_frames.csv")
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--proposals", type=Path, default=default_props)
    p.add_argument("--rois", type=Path, default=base.parent / "v34_suite" / "camera_rois_fixed.json")
    p.add_argument("--friend-parquet", type=Path, default=base.parents[1] / "data" / "vehicle_counts.parquet")
    p.add_argument("--out", type=Path, default=base / "v4_proposals_with_vlm.json")
    a = p.parse_args()

    with a.manifest.open(encoding="utf-8-sig", newline="") as f:
        _ = list(csv.DictReader(f))
    raw = json.loads(a.raw.read_text(encoding="utf-8"))
    frame_records = raw.get("results") if "results" in raw else raw.get("frames", [])
    if not isinstance(frame_records, list):
        raise ValueError(f"Expected 'results' or 'frames' list in {a.raw}")

    merged = json.loads(a.proposals.read_text(encoding="utf-8"))
    rois = json.loads(a.rois.read_text(encoding="utf-8")).get("cameras", {})
    friend = pd.read_parquet(a.friend_parquet)
    friend["timestamp"] = pd.to_datetime(friend["timestamp"])
    friend_map = {
        (int(r.cam_id), pd.Timestamp(r.timestamp)): int(r.total_vehicle_count)
        for r in friend.itertuples()
    }

    totals = {
        "vlm_frames": len(frame_records),
        "parsed_frames": 0,
        "raw_boxes": 0,
        "invalid_box_skipped": 0,
        "roi_rejected": 0,
        "overlap_rejected": 0,
        "vlm_duplicate_rejected": 0,
        "kept_candidates": 0,
        "malformed_frames": 0,
    }
    frame_audit: dict[str, dict] = {}

    for frame in frame_records:
        ix = int(frame["manifest_index"])
        w, h = int(frame["width"]), int(frame["height"])
        boxes = _extract_raw_boxes(frame)
        if boxes is None:
            totals["malformed_frames"] += 1
            continue

        totals["parsed_frames"] += 1
        totals["raw_boxes"] += len(boxes)
        seen_vlm: list[tuple[str, list[float]]] = []
        cam = int(frame["cam_id"])
        frame_ts = pd.Timestamp(frame["timestamp"])
        friend_total = friend_map.get((cam, frame_ts))
        v36_total = len(merged.get(str(ix), []))
        frame_audit[str(ix)] = {
            "cam_id": cam,
            "timestamp": str(frame_ts),
            "vlm_total": len(boxes),
            "friend_total": friend_total,
            "v36_total": v36_total,
            "vlm_unreliable": bool(len(boxes) == 0 and friend_total is not None and min(friend_total, v36_total) >= 5),
        }

        valid_boxes: list[tuple[str, float, float, float, float]] = []
        for item in boxes:
            if not isinstance(item, dict):
                totals["invalid_box_skipped"] += 1
                continue
            raw_cls = str(item.get("class", "")).strip().lower()
            cls = CLS_ALIAS.get(raw_cls)
            coords_1000 = item.get("bbox_1000_xyxy")
            if cls is None or not isinstance(coords_1000, list) or len(coords_1000) != 4:
                totals["invalid_box_skipped"] += 1
                continue
            try:
                x1, y1, x2, y2 = (float(v) for v in coords_1000)
            except (TypeError, ValueError):
                totals["invalid_box_skipped"] += 1
                continue
            if not all(0.0 <= v <= 1000.0 for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
                totals["invalid_box_skipped"] += 1
                continue
            valid_boxes.append((cls, x1, y1, x2, y2))

        valid_boxes.sort(key=lambda b: (b[3] - b[1]) * (b[4] - b[2]), reverse=True)
        mask = _roi_mask(rois.get(str(cam), {}).get("polygons_norm", []), w, h)

        for cls, x1, y1, x2, y2 in valid_boxes:
            coords = [x1 * w / 1000.0, y1 * h / 1000.0, x2 * w / 1000.0, y2 * h / 1000.0]
            xa, ya, xb, yb = (int(round(v)) for v in coords)
            xa, xb = max(0, min(w, xa)), max(0, min(w, xb))
            ya, yb = max(0, min(h, ya)), max(0, min(h, yb))
            if xb <= xa or yb <= ya:
                continue
            roi_frac = float(mask[ya:yb, xa:xb].mean()) if mask[ya:yb, xa:xb].size else 0.0
            if roi_frac < 0.20:
                totals["roi_rejected"] += 1
                continue
            overlaps = False
            for existing in merged.get(str(ix), []):
                ov, ios = iou(coords, [existing["x1"], existing["y1"], existing["x2"], existing["y2"]])
                if ov >= 0.30 or ios >= 0.55:
                    overlaps = True
                    break
            if overlaps:
                totals["overlap_rejected"] += 1
                continue
            duplicate = False
            for old_cls, old_coords in seen_vlm:
                ov, ios = iou(coords, old_coords)
                if cls == old_cls and (ov >= 0.55 or ios >= 0.75):
                    duplicate = True
                    break
            if duplicate:
                totals["vlm_duplicate_rejected"] += 1
                continue
            seen_vlm.append((cls, coords))
            merged.setdefault(str(ix), []).append(
                {
                    "x1": round(coords[0], 2),
                    "y1": round(coords[1], 2),
                    "x2": round(coords[2], 2),
                    "y2": round(coords[3], 2),
                    "cls": CLS_TO_ID[cls],
                    "p": 0.0,
                    "source": "vlm_rescue_candidate",
                    "support_models": [],
                    "roi_frac": round(roi_frac, 3),
                    "needs_human_review": True,
                }
            )
            totals["kept_candidates"] += 1

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    frame_audit_path = a.out.with_name("v4_vlm_frame_audit.json")
    frame_audit_path.write_text(json.dumps(frame_audit, ensure_ascii=False, indent=2), encoding="utf-8")
    totals["vlm_unreliable_zero_frames"] = sum(bool(v["vlm_unreliable"]) for v in frame_audit.values())
    report = {
        "filter_summary": totals,
        "semantics": "VLM and V3.6 boxes are review proposals only; no automatic GT labels",
        "filter_rules": "keep Qwen box only when ROI fraction >=0.20 and IoU<0.30 and IoS<0.55 against every V3.6 proposal on frame",
        "frame_audit_file": str(frame_audit_path),
        "unimplemented_constraint": "Perspective expected-area bounds are not enforced because no camera-calibrated expected-area prior is available; human review is mandatory",
    }
    a.out.with_name("v4_vlm_merge_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
