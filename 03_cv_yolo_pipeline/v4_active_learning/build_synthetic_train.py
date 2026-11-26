"""Build a reproducible, train-only synthetic night/rain augmentation dataset."""
from __future__ import annotations
import argparse
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

from PIL import Image


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, type=Path, help="Clean split export from export_labels.py")
    ap.add_argument("--out", required=True, type=Path, help="New output directory; never overwrite the reviewed clean export")
    ap.add_argument("--count", type=int, default=450)
    ap.add_argument("--seed", type=int, default=20261126)
    args = ap.parse_args()
    if args.count <= 0:
        raise ValueError("--count must be positive")
    summary_path = args.dataset / "v4_dataset_manifest.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Not an exported V4 dataset: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not summary.get("ready_for_training_preflight"):
        raise ValueError("Source dataset has not passed human-review and camera-split preflight")
    src_train_json = args.dataset / "train" / "_annotations.coco.json"
    coco = json.loads(src_train_json.read_text(encoding="utf-8"))
    images = {int(x["id"]): x for x in coco["images"]}
    annotations = coco["annotations"]
    candidates = [x for x in images.values() if x.get("sampling_reason") == "day_clean_stratified" and x.get("split") == "train"]
    if len(candidates) < args.count:
        raise ValueError(f"Need {args.count} distinct train day-clean images; found {len(candidates)}")
    if args.out.exists():
        if any(args.out.iterdir()):
            raise FileExistsError(f"Output directory must be new or empty: {args.out}")
        args.out.rmdir()
    shutil.copytree(args.dataset, args.out, copy_function=shutil.copy2)

    sys.path.insert(0, str(Path(__file__).parent))
    from day_to_night_rain_aug import augment
    rng = random.Random(args.seed)
    selected = sorted(rng.sample(candidates, args.count), key=lambda x: int(x["manifest_index"]))
    anns_by_image: dict[int, list[dict]] = {int(image_id): [] for image_id in images}
    for ann in annotations:
        anns_by_image[int(ann["image_id"])].append(ann)
    next_image_id = max(images, default=0) + 1
    next_ann_id = max((int(a["id"]) for a in annotations), default=0) + 1
    new_images = []; new_anns = []; generated = []
    synthetic_class_counts = {1: 0, 2: 0, 3: 0, 4: 0}
    synthetic_source_counts: dict[str, int] = {}
    synthetic_class_by_source: dict[str, dict[int, int]] = {}
    for parent in selected:
        parent_id = int(parent["id"])
        source_path = args.out / "train" / parent["file_name"]
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        seed = args.seed + int(parent["manifest_index"])
        with Image.open(source_path) as im:
            aug = augment(im, [{"x1": a["bbox"][0], "y1": a["bbox"][1], "x2": a["bbox"][0]+a["bbox"][2], "y2": a["bbox"][1]+a["bbox"][3], "cls": int(a["category_id"])-1} for a in anns_by_image[parent_id]], seed)
            name = f"synthetic/{Path(parent['file_name']).stem}_rain_{seed}.jpg"
            image_path = args.out / "train" / "images" / name
            image_path.parent.mkdir(parents=True, exist_ok=True)
            aug.save(image_path, format="JPEG", quality=92, optimize=True)
        copy = dict(parent)
        copy.update({"id": next_image_id, "file_name": f"images/{name}", "label_source": "synthetic_" + str(parent.get("label_source", "unknown")),
                     "human_reviewed": bool(parent.get("human_reviewed", False)), "synthetic": True,
                     "synthetic_parent_image_id": parent_id, "synthetic_seed": seed})
        new_images.append(copy)
        synthetic_source_counts[copy["label_source"]] = synthetic_source_counts.get(copy["label_source"], 0) + 1
        for ann in anns_by_image[parent_id]:
            dup = dict(ann); dup.update({"id": next_ann_id, "image_id": next_image_id,
                                         "label_source": copy["label_source"], "synthetic_parent_annotation_id": int(ann["id"])})
            src_counts = synthetic_class_by_source.setdefault(copy["label_source"], {1: 0, 2: 0, 3: 0, 4: 0})
            new_anns.append(dup); synthetic_class_counts[int(ann["category_id"])] += 1; next_ann_id += 1
            src_counts[int(ann["category_id"])] += 1
        source_yolo = args.out / "train" / "labels" / f"{Path(parent['file_name']).stem}.txt"
        target_yolo = args.out / "train" / "labels" / f"synthetic/{Path(name).stem}.txt"
        target_yolo.parent.mkdir(parents=True, exist_ok=True)
        target_yolo.write_text(source_yolo.read_text(encoding="utf-8") if source_yolo.exists() else "", encoding="utf-8")
        digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
        generated.append({"image_id": next_image_id, "parent_image_id": parent_id, "manifest_index": parent["manifest_index"],
                          "seed": seed, "file_name": copy["file_name"], "sha256": digest,
                          "label_source": copy["label_source"], "boxes": len(anns_by_image[parent_id])})
        next_image_id += 1
    coco["images"].extend(new_images); coco["annotations"].extend(new_anns)
    out_json = args.out / "train" / "_annotations.coco.json"
    out_json.write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {"source_dataset": str(args.dataset), "source_manifest_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
                "seed": args.seed, "synthetic_count": len(generated), "source_sampling_reason": "day_clean_stratified",
                "split_policy": "train only; held-out and validation files are copied unchanged",
                "augmentation": "day_to_night_rain_aug.augment; geometry-preserving; gamma 0.32-0.58",
                "generated": generated}
    (args.out / "v4_synthetic_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    source_labels = args.out / "v4_dataset_manifest.json"
    old = json.loads(source_labels.read_text(encoding="utf-8")); old["synthetic_train_images"] = len(generated); old["synthetic_train_boxes"] = len(new_anns)
    old["splits"]["train"]["images"] += len(generated); old["splits"]["train"]["boxes"] += len(new_anns)
    old.setdefault("synthetic_class_counts", {})
    old["synthetic_manifest_sha256"] = hashlib.sha256((args.out / "v4_synthetic_manifest.json").read_bytes()).hexdigest()
    for src, count in synthetic_source_counts.items():
        old.setdefault("image_sources", {})[src] = old.setdefault("image_sources", {}).get(src, 0) + count
    for cid, count in synthetic_class_counts.items():
        cls_name = {1: "car", 2: "motorcycle", 3: "bus", 4: "truck"}[cid]
        old["synthetic_class_counts"][cls_name] = count
    for src, counts in synthetic_class_by_source.items():
        for cid, count in counts.items():
            if count:
                cls_name = {1: "car", 2: "motorcycle", 3: "bus", 4: "truck"}[cid]
                key = f"{src}:{cls_name}"
                previous = old.setdefault("class_source_counts", {}).get(key, 0)
                old["class_source_counts"][key] = previous + count
    source_labels.write_text(json.dumps(old, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.out), "synthetic_images": len(generated), "synthetic_boxes": len(new_anns),
                      "val_test_untouched": True, "synthetic_manifest": str(args.out / "v4_synthetic_manifest.json")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
