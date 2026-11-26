"""Export V4 labels: clean teacher pseudo-labels for train-day; human review for hard, val, and test."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from filter_v4_proposals import build_roi_mask, filter_frame_proposals

CLASSES = ["car", "motorcycle", "bus", "truck"]
SPLITS = ("train", "validation", "test")
EXPECTED_CAMERAS = {"train": 75, "validation": 10, "test": 15}


def read_object(path: Path) -> dict:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return obj


def validate_decisions(decisions: dict, row_count: int) -> None:
    for key, value in decisions.items():
        try:
            index = int(key)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid manifest row key {key!r}") from exc
        if index < 0 or index >= row_count:
            raise ValueError(f"Decision row {index} is outside the {row_count}-row manifest")
        if not isinstance(value, dict) or value.get("decision") not in {"accept", "reject", "pending"}:
            raise ValueError(f"Invalid decision record at manifest row {index}")
        if not isinstance(value.get("boxes", []), list):
            raise ValueError(f"Decision boxes must be a list at manifest row {index}")


def convert_boxes(boxes: list[dict], width: int, height: int, row_index: int) -> list[dict]:
    converted = []
    for box_index, box in enumerate(boxes):
        try:
            cls = int(box["cls"])
            x1, y1, x2, y2 = (float(box[k]) for k in ("x1", "y1", "x2", "y2"))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Malformed box {box_index} at row {row_index}") from exc
        if cls not in range(4):
            raise ValueError(f"Unknown class {cls} at row {row_index}")
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"Out-of-frame or zero-area box at row {row_index}: {(x1, y1, x2, y2)}")
        converted.append(
            {
                "cls": cls,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "confidence": float(box.get("p", box.get("confidence", 1.0))),
                "support_models": list(box.get("support_models", [])),
                "proposal_source": str(box.get("source", "manual")),
            }
        )
    return converted


def _resolve_zip(row: dict, fallback_zip: Path | None) -> Path:
    zp = Path(str(row.get("image_zip_path", "")))
    if zp.is_file():
        return zp
    if fallback_zip is not None and fallback_zip.is_file():
        return fallback_zip
    raise FileNotFoundError(f"Clean image ZIP not found at {zp} or fallback {fallback_zip}")


def main() -> None:
    base = Path(__file__).resolve().parent
    default_props = base / "v4_proposals_clean.json"
    if not default_props.exists():
        default_props = base / "v4_proposals.json"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=base / "selected_frames.csv")
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--proposals", type=Path, default=default_props)
    parser.add_argument("--images-zip", type=Path, default=base / "selected_964_clean_images.zip")
    parser.add_argument("--rois", type=Path, default=base.parent / "v34_suite" / "camera_rois_fixed.json")
    parser.add_argument("--include-outside-roi", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--coco-id-base", type=int, choices=[0, 1], default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 964:
        raise ValueError(f"Expected the versioned 964-frame manifest, found {len(rows)} rows")
    decisions = read_object(args.decisions)
    proposals = read_object(args.proposals)
    rois = json.loads(args.rois.read_text(encoding="utf-8")).get("cameras", {}) if args.rois.exists() else {}
    validate_decisions(decisions, len(rows))
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Output directory must be empty to avoid stale export files: {args.out}")

    datasets = {split: {"images": [], "annotations": []} for split in SPLITS}
    camera_sets = {split: set() for split in SPLITS}
    output_names = {split: set() for split in SPLITS}
    roi_masks: dict[tuple[int, int, int], object] = {}
    image_sources: Counter[str] = Counter()
    class_sources: Counter[str] = Counter()
    annotation_id = 1
    skipped = 0

    for row_index, row in enumerate(rows):
        split = row["split"]
        if split not in datasets:
            raise ValueError(f"Unexpected split {split!r} at row {row_index}")
        width, height = int(float(row["width"])), int(float(row["height"]))
        cam_id = int(row["cam_id"])
        decision = decisions.get(str(row_index), {})

        if decision.get("decision") == "accept":
            source = "human_reviewed"
            boxes = decision.get("boxes", [])
        elif decision.get("decision") == "reject":
            skipped += 1
            continue
        elif split == "train" and row["sampling_reason"] == "day_clean_stratified":
            source = "v36_teacher_pseudo"
            raw_boxes = proposals.get(str(row_index), [])
            # Guarantee clean filtered teacher pseudo-labels even if raw proposals file is passed.
            needs_filter = any(b.get("source") == "v36_wbf_proposal" for b in raw_boxes)
            if needs_filter or not args.include_outside_roi:
                rk = (cam_id, width, height)
                if rk not in roi_masks:
                    roi_masks[rk] = build_roi_mask(rois.get(str(cam_id)), width, height)
                boxes, _ = filter_frame_proposals(
                    raw_boxes,
                    roi_masks[rk],
                    width,
                    height,
                    is_night=(int(float(row.get("hour", 12))) >= 18),
                    include_outside_roi=args.include_outside_roi,
                )
            else:
                boxes = raw_boxes
            if not boxes:
                skipped += 1
                continue
        else:
            skipped += 1
            continue

        if row.get("image_exists", "").lower() != "true":
            raise FileNotFoundError(f"Selected clean image unavailable at row {row_index}")
        boxes = convert_boxes(boxes, width, height, row_index)
        original_name = Path(row["clean_filename"]).name
        filename = f"cam{cam_id}_{original_name}"
        if filename in output_names[split]:
            raise ValueError(f"Duplicate output file in {split}: {filename}")
        output_names[split].add(filename)
        folder = "valid" if split == "validation" else split
        destination = args.out / folder / "images" / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        zip_path = _resolve_zip(row, args.images_zip)
        with ZipFile(zip_path) as archive:
            image_bytes = archive.read(row["image_zip_member"])
        destination.write_bytes(image_bytes)

        image_id = len(datasets[split]["images"]) + 1
        datasets[split]["images"].append(
            {
                "id": image_id,
                "file_name": f"images/{filename}",
                "width": width,
                "height": height,
                "cam_id": cam_id,
                "timestamp": row["timestamp"],
                "manifest_index": row_index,
                "split": split,
                "sampling_reason": row["sampling_reason"],
                "label_source": source,
                "human_reviewed": source == "human_reviewed",
            }
        )
        camera_sets[split].add(cam_id)
        image_sources[source] += 1
        yolo_lines = []
        for box in boxes:
            cls = box["cls"]
            x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
            bw, bh = x2 - x1, y2 - y1
            datasets[split]["annotations"].append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": cls + args.coco_id_base,
                    "bbox": [x1, y1, bw, bh],
                    "area": bw * bh,
                    "iscrowd": 0,
                    "label_source": source,
                    "confidence": box["confidence"],
                    "support_models": box["support_models"],
                    "proposal_source": box["proposal_source"],
                }
            )
            annotation_id += 1
            class_sources[f"{source}:{CLASSES[cls]}"] += 1
            yolo_lines.append(
                f"{cls} {(x1 + x2) / (2 * width):.6f} {(y1 + y2) / (2 * height):.6f} {bw / width:.6f} {bh / height:.6f}"
            )
        label_path = args.out / folder / "labels" / f"{Path(filename).stem}.txt"
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text("\n".join(yolo_lines), encoding="utf-8")

    categories = [
        {"id": i + args.coco_id_base, "name": name, "supercategory": "vehicle"}
        for i, name in enumerate(CLASSES)
    ]
    for split, data in datasets.items():
        folder = "valid" if split == "validation" else split
        (args.out / folder).mkdir(parents=True, exist_ok=True)
        (args.out / folder / "_annotations.coco.json").write_text(
            json.dumps({"images": data["images"], "annotations": data["annotations"], "categories": categories}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    (args.out / "classes.txt").write_text("\n".join(CLASSES), encoding="utf-8")
    yaml_text = (
        "path: .\ntrain: train/images\nval: valid/images\ntest: test/images\nnames:\n"
        "  0: car\n  1: motorcycle\n  2: bus\n  3: truck\n"
    )
    (args.out / "dataset.yaml").write_text(yaml_text, encoding="utf-8")
    (args.out / "bkk_v4.yaml").write_text(yaml_text, encoding="utf-8")

    summary = {
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "decisions_sha256": hashlib.sha256(args.decisions.read_bytes()).hexdigest(),
        "proposals_sha256": hashlib.sha256(args.proposals.read_bytes()).hexdigest(),
        "proposals_file": str(args.proposals.name),
        "domain_mode": "clean_full_frame",
        "coco_id_base": args.coco_id_base,
        "include_outside_roi": args.include_outside_roi,
        "skipped_unreviewed_or_rejected": skipped,
        "image_sources": dict(image_sources),
        "class_source_counts": dict(class_sources),
        "splits": {
            split: {
                "images": len(data["images"]),
                "boxes": len(data["annotations"]),
                "camera_count": len(camera_sets[split]),
                "cameras": sorted(camera_sets[split]),
                "expected_camera_count": EXPECTED_CAMERAS[split],
                "complete_camera_coverage": len(camera_sets[split]) == EXPECTED_CAMERAS[split],
                "all_human_reviewed": all(i["human_reviewed"] for i in data["images"]),
            }
            for split, data in datasets.items()
        },
    }
    summary["ready_for_training_preflight"] = (
        all(summary["splits"][split]["complete_camera_coverage"] and summary["splits"][split]["boxes"] > 0 for split in SPLITS)
        and summary["splits"]["validation"]["all_human_reviewed"]
        and summary["splits"]["test"]["all_human_reviewed"]
    )
    (args.out / "v4_dataset_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
