"""CPU-only filter & Foot-Point/Containment NMS for V4 WBF proposals (Pillow/NumPy only)."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CLS_NAMES = ("car", "motorcycle", "bus", "truck")
ANCHOR_HINTS = ("yolo26x", "bdd100k", "rfdetr")


def build_roi_mask(roi_info: dict | None, width: int, height: int) -> np.ndarray:
    """Rasterize normalized camera ROI polygons into a boolean mask."""
    img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(img)
    if roi_info:
        for poly in roi_info.get("polygons_norm") or []:
            pts = [
                (
                    max(0, min(width - 1, int(round(float(px) * width)))),
                    max(0, min(height - 1, int(round(float(py) * height)))),
                )
                for px, py in poly
            ]
            if len(pts) >= 3:
                draw.polygon(pts, fill=1)
    mask = np.asarray(img, dtype=bool)
    if not mask.any():
        mask[:, :] = True
    return mask


def iou_ios(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> tuple[float, float]:
    """Return (IoU, IoS) between two xyxy boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0, 0.0
    aa = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-9, aa + ab - inter), inter / min(aa, ab)


def box_roi_stats(
    box: dict,
    mask: np.ndarray,
    width: int,
    height: int,
    p_val: float,
    n_models: int,
) -> tuple[bool, float, bool]:
    """Check ROI containment with V4 border-truncation relaxation.

    Returns (passes_roi_gate, roi_frac, strictly_in_roi).
    """
    x1, y1, x2, y2 = float(box["x1"]), float(box["y1"]), float(box["x2"]), float(box["y2"])
    bx = max(0, min(width - 1, int(round(0.5 * (x1 + x2)))))
    by = max(0, min(height - 1, int(round(0.85 * y2 + 0.15 * y1))))
    ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
    ix2 = max(ix1 + 1, min(width, int(round(x2))))
    iy2 = max(iy1 + 1, min(height, int(round(y2))))
    roi_frac = float(mask[iy1:iy2, ix1:ix2].mean())
    strictly_in_roi = bool(mask[by, bx]) or (roi_frac >= 0.35)
    if strictly_in_roi:
        return True, roi_frac, True
    touches_border = (x1 <= 0.01 * width) or (x2 >= 0.99 * width) or (y2 >= 0.99 * height)
    if touches_border and n_models >= 2 and p_val >= 0.35 and roi_frac >= 0.18:
        return True, roi_frac, False
    return False, roi_frac, False


def filter_frame_proposals(
    boxes: list[dict],
    roi_mask: np.ndarray,
    width: int,
    height: int,
    is_night: bool = False,
    include_outside_roi: bool = False,
) -> tuple[list[dict], Counter]:
    """Filter low-confidence noise, giant outside-ROI FPs, and same/cross-class duplicates."""
    stats: Counter = Counter()
    frame_area = float(max(1, width * height))
    candidates: list[dict] = []

    for raw_b in boxes:
        stats["raw"] += 1
        x1 = max(0.0, min(float(width), float(raw_b["x1"])))
        y1 = max(0.0, min(float(height), float(raw_b["y1"])))
        x2 = max(0.0, min(float(width), float(raw_b["x2"])))
        y2 = max(0.0, min(float(height), float(raw_b["y2"])))
        if x2 <= x1 + 1.0 or y2 <= y1 + 1.0:
            stats["invalid_tiny"] += 1
            continue
        cls = int(raw_b["cls"])
        if cls not in (0, 1, 2, 3):
            stats["invalid_cls"] += 1
            continue
        p_val = float(raw_b.get("p", 0.0))
        support = list(raw_b.get("support_models", []))
        n_m = len(support)

        if cls in (2, 3):
            has_anchor = any(hint in str(m).lower() for m in support for hint in ANCHOR_HINTS)
            if (n_m <= 1 and (p_val < 0.55 or not has_anchor)) or (
                n_m >= 2 and (p_val < 0.28 or not has_anchor)
            ):
                stats["conf_or_heavy_rejected"] += 1
                continue
        else:
            p_multi = 0.20 if is_night else 0.22
            p_solo = 0.40 if is_night else 0.44
            if (n_m <= 1 and p_val < p_solo) or (n_m >= 2 and p_val < p_multi):
                stats["conf_rejected"] += 1
                continue

        passes_roi, roi_frac, strictly_in_roi = box_roi_stats(
            {"x1": x1, "y1": y1, "x2": x2, "y2": y2}, roi_mask, width, height, p_val, n_m
        )
        area = (x2 - x1) * (y2 - y1)
        if roi_frac < 0.20 and (area > 0.15 * frame_area or cls in (2, 3)):
            stats["outside_roi_giant_or_heavy_rejected"] += 1
            continue
        if not passes_roi and not include_outside_roi:
            stats["roi_rejected"] += 1
            continue

        item = dict(raw_b)
        item.update(
            {
                "x1": round(x1, 2),
                "y1": round(y1, 2),
                "x2": round(x2, 2),
                "y2": round(y2, 2),
                "cls": cls,
                "p": round(p_val, 4),
                "source": "v36_clean_proposal",
                "support_models": support,
                "roi_frac": round(roi_frac, 3),
                "outside_roi": not strictly_in_roi,
            }
        )
        candidates.append(item)

    candidates.sort(key=lambda b: (float(b["p"]), len(b["support_models"])), reverse=True)
    kept: list[dict] = []
    for b in candidates:
        bx = (b["x1"], b["y1"], b["x2"], b["y2"])
        bw, bh = max(1.0, bx[2] - bx[0]), max(1.0, bx[3] - bx[1])
        bcx, ba = 0.5 * (bx[0] + bx[2]), bw * bh
        bd = math.hypot(bw, bh)
        drop = False
        for a in kept:
            ax = (a["x1"], a["y1"], a["x2"], a["y2"])
            aw, ah = max(1.0, ax[2] - ax[0]), max(1.0, ax[3] - ax[1])
            acx, aa = 0.5 * (ax[0] + ax[2]), aw * ah
            ad = math.hypot(aw, ah)
            iou_v, ios_v = iou_ios(ax, bx)
            if a["cls"] == b["cls"]:
                xios = max(0.0, min(ax[2], bx[2]) - max(ax[0], bx[0])) / max(1.0, min(aw, bw))
                foot = math.hypot(acx - bcx, ax[3] - bx[3]) / max(1e-6, min(ad, bd))
                aligned = abs(ax[3] - bx[3]) <= 0.25 * max(ah, bh)
                if b["cls"] == 1:
                    dup = (
                        (iou_v >= 0.48)
                        or (ios_v >= 0.68 and xios >= 0.65 and aligned)
                        or (ios_v >= 0.78 and foot <= 0.38)
                        or (ios_v >= 0.85)
                    )
                else:
                    dup = (iou_v >= 0.50) or (ios_v >= 0.75 and min(aa, ba) < 0.55 * max(aa, ba)) or (ios_v >= 0.84)
                if dup:
                    stats["same_class_nms_removed"] += 1
                    drop = True
                    break
            else:
                if a["cls"] in (0, 2, 3) and b["cls"] in (0, 2, 3):
                    if iou_v >= 0.48 or (ios_v >= 0.75 and b["cls"] == 0 and a["cls"] in (2, 3) and ba < 0.65 * aa):
                        stats["cross_4w_removed"] += 1
                        drop = True
                        break
                elif (a["cls"] in (0, 2, 3) and b["cls"] == 1) or (a["cls"] == 1 and b["cls"] in (0, 2, 3)):
                    if iou_v >= 0.48:
                        stats["cross_2w4w_removed"] += 1
                        drop = True
                        break
                    if (
                        a["cls"] in (0, 2, 3)
                        and b["cls"] == 1
                        and ba < 0.70 * aa
                        and ios_v >= 0.80
                        and bx[3] <= ax[3] + 2.0
                        and bx[0] >= ax[0] - 2.0
                        and bx[2] <= ax[2] + 2.0
                    ):
                        stats["cross_2w4w_removed"] += 1
                        drop = True
                        break
        if not drop:
            kept.append(b)
    stats["kept"] = len(kept)
    return kept, stats


def filter_all_proposals(
    proposals: dict[str, list[dict]],
    manifest_rows: list[dict],
    rois: dict[str, dict],
    include_outside_roi: bool = False,
) -> tuple[dict[str, list[dict]], dict]:
    """Filter an entire proposals dict against manifest metadata and camera ROIs."""
    roi_masks: dict[tuple[int, int, int], np.ndarray] = {}
    cleaned: dict[str, list[dict]] = {}
    totals: Counter = Counter()
    cls_counts: Counter = Counter()
    by_reason: dict[str, list[int]] = {}
    same_ios65_after = 0

    for idx, row in enumerate(manifest_rows):
        cid = int(row["cam_id"])
        w, h = int(float(row["width"])), int(float(row["height"]))
        hr = int(float(row.get("hour", 12)))
        rk = (cid, w, h)
        if rk not in roi_masks:
            roi_masks[rk] = build_roi_mask(rois.get(str(cid)), w, h)
        kept, frame_stats = filter_frame_proposals(
            proposals.get(str(idx), []),
            roi_masks[rk],
            w,
            h,
            is_night=(hr >= 18),
            include_outside_roi=include_outside_roi,
        )
        cleaned[str(idx)] = kept
        totals.update(frame_stats)
        reason = str(row.get("sampling_reason", "unknown"))
        by_reason.setdefault(reason, []).append(len(kept))
        for b in kept:
            cls_counts[CLS_NAMES[b["cls"]]] += 1
        for i in range(len(kept)):
            ax = (kept[i]["x1"], kept[i]["y1"], kept[i]["x2"], kept[i]["y2"])
            for j in range(i + 1, len(kept)):
                if kept[i]["cls"] != kept[j]["cls"]:
                    continue
                bx = (kept[j]["x1"], kept[j]["y1"], kept[j]["x2"], kept[j]["y2"])
                if iou_ios(ax, bx)[1] > 0.65:
                    same_ios65_after += 1

    total_kept = sum(len(v) for v in cleaned.values())
    frames_with_boxes = sum(1 for v in cleaned.values() if v)
    report = {
        "frames_total": len(manifest_rows),
        "frames_with_boxes": frames_with_boxes,
        "include_outside_roi": include_outside_roi,
        "raw_boxes": int(totals["raw"]),
        "kept_boxes": total_kept,
        "mean_boxes_per_frame": round(total_kept / max(1, len(manifest_rows)), 2),
        "same_class_ios_gt_065_after": same_ios65_after,
        "class_counts": dict(cls_counts),
        "class_pct": {k: round(100.0 * v / max(1, total_kept), 2) for k, v in cls_counts.items()},
        "mean_by_sampling_reason": {k: round(float(np.mean(v)), 2) for k, v in by_reason.items()},
        "filter_breakdown": dict(totals),
    }
    return cleaned, report


def main() -> None:
    base = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--proposals", type=Path, default=base / "v4_proposals.json")
    ap.add_argument("--manifest", type=Path, default=base / "selected_frames.csv")
    ap.add_argument("--rois", type=Path, default=base.parent / "v34_suite" / "camera_rois_fixed.json")
    ap.add_argument("--out", type=Path, default=base / "v4_proposals_clean.json")
    ap.add_argument("--report", type=Path, default=base / "v4_proposals_clean_report.json")
    ap.add_argument("--include-outside-roi", action="store_true")
    args = ap.parse_args()

    with args.manifest.open(encoding="utf-8-sig", newline="") as f:
        manifest_rows = list(csv.DictReader(f))
    proposals = json.loads(args.proposals.read_text(encoding="utf-8"))
    rois = json.loads(args.rois.read_text(encoding="utf-8")).get("cameras", {})
    cleaned, report = filter_all_proposals(
        proposals, manifest_rows, rois, include_outside_roi=args.include_outside_roi
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(cleaned, ensure_ascii=False), encoding="utf-8")
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
