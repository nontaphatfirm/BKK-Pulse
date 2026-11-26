"""Score per-frame candidate predictions against human-reviewed COCO held-out boxes."""
from __future__ import annotations
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

CLASS_IDS = (1, 2, 3, 4)
CLASS_NAMES = {1: "car", 2: "motorcycle", 3: "bus", 4: "truck"}
COUNT_COLUMNS = {1: "car_count", 2: "motorcycle_count", 3: "bus_count", 4: "truck_count"}


def key(cam_id: int, timestamp: object) -> tuple[int, str]:
    ts = pd.Timestamp(timestamp)
    if ts.tzinfo is not None:
        raise ValueError("timestamps must be timezone-naive local Bangkok time per DATA_CONTRACT.md")
    return int(cam_id), ts.strftime("%Y-%m-%d %H:%M:%S")


def iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, aw, ah = a; bx1, by1, bw, bh = b
    ix = max(0.0, min(ax1 + aw, bx1 + bw) - max(ax1, bx1))
    iy = max(0.0, min(ay1 + ah, by1 + bh) - max(ay1, by1))
    inter = ix * iy
    return inter / max(aw * ah + bw * bh - inter, 1e-12)


def average_precision(gt_by_image: dict[int, list[dict]], pred_by_image: dict[int, list[dict]], cat: int, threshold: float) -> float | None:
    positives = sum(1 for boxes in gt_by_image.values() for b in boxes if int(b["category_id"]) == cat)
    if positives == 0:
        return None
    gt = {image_id: [b for b in boxes if int(b["category_id"]) == cat] for image_id, boxes in gt_by_image.items()}
    preds = [(float(p.get("score", 1.0)), image_id, p) for image_id, boxes in pred_by_image.items() for p in boxes if int(p["category_id"]) == cat]
    preds.sort(key=lambda x: x[0], reverse=True)
    used: dict[int, set[int]] = defaultdict(set)
    tp = np.zeros(len(preds), dtype=float); fp = np.zeros(len(preds), dtype=float)
    for i, (_, image_id, pred) in enumerate(preds):
        candidates = gt.get(image_id, [])
        overlaps = [iou(pred["bbox"], box["bbox"]) if j not in used[image_id] else -1.0 for j, box in enumerate(candidates)]
        best = int(np.argmax(overlaps)) if overlaps else -1
        if best >= 0 and overlaps[best] >= threshold:
            used[image_id].add(best); tp[i] = 1.0
        else:
            fp[i] = 1.0
    if not len(preds):
        return 0.0
    tp = np.cumsum(tp); fp = np.cumsum(fp)
    recall = tp / positives; precision = tp / np.maximum(tp + fp, 1e-12)
    return float(np.mean([np.max(precision[recall >= r], initial=0.0) for r in np.linspace(0.0, 1.0, 101)]))


def camera_bootstrap_ci(rows: list[dict], rng: np.random.Generator, repetitions: int = 1000) -> list[float] | None:
    cameras = sorted({int(r["cam_id"]) for r in rows})
    if len(cameras) < 2:
        return None
    values = {cam: [abs(float(r["pred_total"]) - float(r["gt_total"])) for r in rows if int(r["cam_id"]) == cam] for cam in cameras}
    samples = np.empty(repetitions, dtype=float)
    for i in range(repetitions):
        chosen = rng.choice(cameras, size=len(cameras), replace=True)
        errors = [err for cam in chosen for err in values[int(cam)]]
        samples[i] = float(np.mean(errors))
    return [float(np.quantile(samples, .025)), float(np.quantile(samples, .975))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ground-truth", required=True, type=Path, help="COCO annotation JSON from human-reviewed held-out test export")
    ap.add_argument("--predictions", required=True, type=Path, help="JSON: {systems: {system_name: [{cam_id,timestamp,predictions:[{category_id,bbox:[x,y,w,h],score}]}]}}")
    ap.add_argument("--friend-parquet", type=Path, help="Optional canonical Friend vehicle_counts.parquet for same-frame count comparison")
    ap.add_argument("--weather-parquet", type=Path, help="Optional hourly weather table; rain_mm>0 is only a coarse rain proxy")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    coco = json.loads(args.ground_truth.read_text(encoding="utf-8"))
    images = {int(x["id"]): x for x in coco.get("images", [])}
    if not images or any(x.get("human_reviewed") is not True for x in images.values()):
        raise ValueError("Ground truth must contain non-empty human-reviewed images only")
    categories = {int(c["id"]): c["name"] for c in coco.get("categories", [])}
    if categories != CLASS_NAMES:
        raise ValueError(f"Unexpected COCO classes: {categories}")
    gt_by_image: dict[int, list[dict]] = {i: [] for i in images}
    for ann in coco.get("annotations", []):
        gt_by_image[int(ann["image_id"])].append(ann)
    key_to_id = {key(im["cam_id"], im["timestamp"]): iid for iid, im in images.items()}
    if len(key_to_id) != len(images):
        raise ValueError("Duplicate held-out image key")
    metadata = {iid: {**im, "hour": pd.Timestamp(im["timestamp"]).hour} for iid, im in images.items()}

    weather_rain: set[tuple[int, str]] = set()
    if args.weather_parquet:
        weather = pd.read_parquet(args.weather_parquet)
        required = {"cam_id", "timestamp", "rain_mm"}
        if not required.issubset(weather.columns):
            raise ValueError(f"Weather table missing columns: {sorted(required - set(weather.columns))}")
        weather_rain = {(int(row.cam_id), pd.Timestamp(row.timestamp).strftime("%Y-%m-%d %H")) for row in weather.itertuples() if pd.notna(row.rain_mm) and float(row.rain_mm) > 0}

    payload = json.loads(args.predictions.read_text(encoding="utf-8"))
    systems = payload.get("systems")
    if not isinstance(systems, dict) or not systems:
        raise ValueError("Predictions JSON must have non-empty 'systems' object")
    friend_by_key = {}
    if args.friend_parquet:
        friend = pd.read_parquet(args.friend_parquet)
        needed = {"cam_id", "timestamp", *COUNT_COLUMNS.values()}
        if not needed.issubset(friend.columns):
            raise ValueError(f"Friend table missing columns: {sorted(needed - set(friend.columns))}")
        for row in friend.itertuples():
            k = key(row.cam_id, row.timestamp)
            if k in key_to_id:
                friend_by_key[k] = {cat: int(getattr(row, COUNT_COLUMNS[cat])) for cat in CLASS_IDS}

    report = {"ground_truth_frames": len(images), "heldout_camera_count": len({int(im['cam_id']) for im in images.values()}),
              "warning": "The 24-frame gold-eval sample is an exploratory slice, not a statistically sufficient estimate for all 15 held-out cameras.",
              "rain_definition": "weather rain_mm > 0 at the same camera-hour; coarse proxy, not visual rain ground truth" if args.weather_parquet else None,
              "systems": {}}
    for system_index, (system_name, records) in enumerate(systems.items()):
        if not isinstance(records, list):
            raise ValueError(f"System {system_name!r} predictions must be a list")
        pred_by_image: dict[int, list[dict]] = {iid: [] for iid in images}
        seen = set()
        for record in records:
            k = key(record["cam_id"], record["timestamp"])
            if k not in key_to_id:
                raise ValueError(f"Prediction for frame outside human test set: {k}")
            if k in seen:
                raise ValueError(f"Duplicate prediction frame for {system_name}: {k}")
            seen.add(k); iid = key_to_id[k]
            for pred in record.get("predictions", []):
                cat = int(pred["category_id"]); box = list(map(float, pred["bbox"]))
                image = images[iid]
                score = float(pred.get("score", 1.0))
                if (cat not in CLASS_IDS or len(box) != 4 or box[2] <= 0 or box[3] <= 0
                    or box[0] < 0 or box[1] < 0 or box[0]+box[2] > float(image["width"])+1
                    or box[1]+box[3] > float(image["height"])+1 or not 0.0 <= score <= 1.0):
                    raise ValueError(f"Invalid prediction box/score in {system_name}: {pred}")
                pred_by_image[iid].append({"category_id": cat, "bbox": box, "score": score})
        if seen != set(key_to_id):
            raise ValueError(f"{system_name} has {len(seen)}/{len(key_to_id)} frames; inference must cover the exact held-out set")

        rows = []
        for iid, im in images.items():
            gt_counts = {cat: sum(1 for a in gt_by_image[iid] if int(a["category_id"]) == cat) for cat in CLASS_IDS}
            pred_counts = {cat: sum(1 for p in pred_by_image[iid] if int(p["category_id"]) == cat) for cat in CLASS_IDS}
            rows.append({"image_id": iid, "cam_id": int(im["cam_id"]), "timestamp": im["timestamp"],
                         "hour": metadata[iid]["hour"], "gt_counts": gt_counts, "pred_counts": pred_counts,
                         "gt_total": sum(gt_counts.values()), "pred_total": sum(pred_counts.values()), "key": key(im["cam_id"], im["timestamp"])})

        def summarize(subset: list[dict]) -> dict:
            if not subset:
                return {"frames": 0, "total_count_mae": None, "class_mae": {CLASS_NAMES[c]: None for c in CLASS_IDS}}
            total_err = [abs(r["pred_total"] - r["gt_total"]) for r in subset]
            return {"frames": len(subset), "total_count_mae": float(np.mean(total_err)),
                    "class_mae": {CLASS_NAMES[c]: float(np.mean([abs(r["pred_counts"][c] - r["gt_counts"][c]) for r in subset])) for c in CLASS_IDS}}

        by_class_counts = {CLASS_NAMES[c]: float(np.mean([abs(r["pred_counts"][c] - r["gt_counts"][c]) for r in rows])) for c in CLASS_IDS}
        night = [r for r in rows if r["hour"] >= 18]; day = [r for r in rows if r["hour"] < 18]
        rain = [r for r in rows if (int(r["cam_id"]), pd.Timestamp(r["timestamp"]).strftime("%Y-%m-%d %H")) in weather_rain]
        aps = {CLASS_NAMES[c]: [average_precision(gt_by_image, pred_by_image, c, thr) for thr in np.arange(.50, .951, .05)] for c in CLASS_IDS}
        ap50_values = [vals[0] for vals in aps.values() if vals[0] is not None]
        ap5095_values = [v for vals in aps.values() for v in vals if v is not None]
        rng = np.random.default_rng(20261126 + system_index)
        friend_rows = []
        for r in rows:
            fk = r["key"]
            if fk in friend_by_key:
                friend_total = sum(friend_by_key[fk].values())
                friend_rows.append({"cam_id": r["cam_id"], "pred_total": friend_total, "gt_total": r["gt_total"], "gt_counts": r["gt_counts"], "pred_counts": friend_by_key[fk]})
        entry = {"frames": len(rows), "cameras": len({r['cam_id'] for r in rows}), "total_count_mae": float(np.mean([abs(r["pred_total"]-r["gt_total"]) for r in rows])),
                 "total_count_mae_camera_bootstrap_95ci": camera_bootstrap_ci(rows, rng), "class_mae": by_class_counts,
                 "day": summarize(day), "night_hour_ge_18": summarize(night), "weather_rain_proxy": summarize(rain) if args.weather_parquet else None,
                 "mAP50": float(np.mean(ap50_values)) if ap50_values else None,
                 "mAP50_95": float(np.mean(ap5095_values)) if ap5095_values else None,
                 "AP50_by_class": {CLASS_NAMES[c]: aps[CLASS_NAMES[c]][0] for c in CLASS_IDS},
                 "friend_count_mae_on_same_frames": summarize(friend_rows) if friend_rows else None,
                 "friend_frames_available": len(friend_rows)}
        report["systems"][system_name] = entry

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()