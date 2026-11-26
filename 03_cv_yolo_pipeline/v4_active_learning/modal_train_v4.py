"""Modal L40S trainers for V4; refuses to train until split-safe human-reviewed exports exist."""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

import modal

APP = modal.App("bkk-pulse-v4-train")
VOL = modal.Volume.from_name("bkk-pulse-v34-vol")
IMG = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .uv_pip_install("rfdetr[train]", "ultralytics>=8.4.120", "pyarrow", "pandas", "pyyaml")
    .env({"PYTHONUNBUFFERED": "1", "HF_XET_HIGH_PERFORMANCE": "1"})
)
MOUNT = "/vol"
EXPECTED_CLASSES = ["car", "motorcycle", "bus", "truck"]


def check_export(root: Path) -> dict:
    """Preflight check for split separation, human review coverage, and valid box geometry."""
    names = ["train", "valid", "test"]
    camera_sets = {}
    nimg = {}
    nann = {}
    for split in names:
        p = root / split / "_annotations.coco.json"
        if not p.is_file():
            raise FileNotFoundError(f"Missing COCO annotations: {p}")
        obj = json.loads(p.read_text(encoding="utf-8"))
        cats = {int(c["id"]): c["name"] for c in obj["categories"]}
        valid_1 = {1: "car", 2: "motorcycle", 3: "bus", 4: "truck"}
        valid_0 = {0: "car", 1: "motorcycle", 2: "bus", 3: "truck"}
        if cats not in (valid_1, valid_0):
            raise ValueError(f"Bad category map in {split}: {cats}")
        files = {int(i["id"]): i for i in obj["images"]}
        if not files:
            raise ValueError(f"{split} has no human-reviewed images")
        if not obj["annotations"]:
            raise ValueError(f"{split} has no boxes; review labels before training/evaluation")
        for im in files.values():
            reviewed = im.get("human_reviewed") is True
            source = im.get("label_source")
            if split in ("valid", "test") and not reviewed:
                raise ValueError(f"{split} contains a non-human-reviewed frame; refusing teacher-label evaluation")
            if split == "train":
                if im.get("synthetic") is True:
                    parent = files.get(int(im.get("synthetic_parent_image_id", -1)))
                    if (
                        parent is None
                        or parent.get("sampling_reason") != "day_clean_stratified"
                        or source != "synthetic_" + str(parent.get("label_source"))
                    ):
                        raise ValueError("synthetic training image lacks a valid train-day parent/provenance")
                elif source not in ("human_reviewed", "v36_teacher_pseudo"):
                    raise ValueError(f"train image has unsupported label source: {source!r}")
            if not (root / split / im["file_name"]).is_file():
                raise FileNotFoundError(root / split / im["file_name"])
        for an in obj["annotations"]:
            if int(an["image_id"]) not in files:
                raise ValueError("Annotation references absent image")
            x, y, w, h = map(float, an["bbox"])
            im = files[int(an["image_id"])]
            if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > im["width"] + 1 or y + h > im["height"] + 1:
                raise ValueError("Invalid/out-of-frame box")
        camera_sets[split] = {int(i["cam_id"]) for i in obj["images"]}
        nimg[split] = len(files)
        nann[split] = len(obj["annotations"])
    if camera_sets["train"] & camera_sets["valid"] or camera_sets["train"] & camera_sets["test"] or camera_sets["valid"] & camera_sets["test"]:
        raise ValueError("Camera leakage across train/valid/test")
    if (len(camera_sets["train"]), len(camera_sets["valid"]), len(camera_sets["test"])) != (75, 10, 15):
        raise ValueError("Expected 75/10/15 camera-disjoint split")
    return {"images": nimg, "annotations": nann, "cameras": {k: len(v) for k, v in camera_sets.items()}}


def _stage_coco_for_rfdetr(src_root: Path, dst_root: Path) -> Path:
    """Copy dataset to local NVMe and ensure Roboflow COCO supercategory metadata is populated."""
    if dst_root.exists():
        shutil.rmtree(dst_root)
    shutil.copytree(src_root, dst_root)
    for split in ("train", "valid", "test"):
        ann_path = dst_root / split / "_annotations.coco.json"
        if not ann_path.is_file():
            continue
        obj = json.loads(ann_path.read_text(encoding="utf-8"))
        for cat in obj.get("categories", []):
            cat.setdefault("supercategory", "vehicle")
        ann_path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    return dst_root


@APP.function(image=IMG, gpu="L40S", cpu=8, timeout=7200, volumes={MOUNT: VOL})
def train_rf(dataset_rel: str = "datasets/v4_export", epochs: int = 18, resolution: int = 672):
    if resolution % 56 != 0 or resolution % 32 != 0:
        raise ValueError(f"RF-DETR resolution must be divisible by both 56 and 32; got {resolution}")
    VOL.reload()
    root = Path(MOUNT) / dataset_rel
    summary = check_export(root)
    ds_manifest = json.loads((root / "v4_dataset_manifest.json").read_text(encoding="utf-8"))
    local_ds = _stage_coco_for_rfdetr(root, Path("/tmp/rfdetr_dataset"))

    from rfdetr import RFDETRLarge

    out = Path(MOUNT) / "models/v4/rfdetr_large"
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    model = RFDETRLarge()
    model.train(
        dataset_dir=str(local_ds),
        epochs=epochs,
        batch_size=4,
        grad_accum_steps=4,
        lr=1e-4,
        lr_encoder=1e-5,
        resolution=resolution,
        output_dir=str(out),
        early_stopping=True,
        early_stopping_patience=5,
        early_stopping_use_ema=True,
        run_test=False,
        seed=20261126,
    )
    checkpoints = sorted(out.rglob("*.pth"), key=lambda p: (p.name != "checkpoint_best_total.pth", p.name))
    if not checkpoints:
        raise FileNotFoundError(f"RF-DETR training returned without a .pth checkpoint under {out}")
    manifest = {
        **summary,
        "model": "RFDETR-L",
        "class_names": EXPECTED_CLASSES,
        "resolution": resolution,
        "domain_mode": ds_manifest.get("domain_mode", "clean_full_frame"),
        "coco_id_base": ds_manifest.get("coco_id_base", 1),
        "checkpoint": str(checkpoints[0]),
        "checkpoint_candidates": [str(p) for p in checkpoints],
        "seconds": round(time.perf_counter() - started, 2),
        "dataset_manifest_sha256": hashlib.sha256((root / "v4_dataset_manifest.json").read_bytes()).hexdigest(),
        "run_test": False,
        "selection_split": "valid",
    }
    (out / "v4_training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    VOL.commit()
    return manifest


@APP.function(image=IMG, gpu="L40S", cpu=8, timeout=7200, volumes={MOUNT: VOL})
def train_yolo(dataset_rel: str = "datasets/v4_export", weights_rel: str = "checkpoints/UVH-26-MV-YOLOv11-X.pt", epochs: int = 30):
    VOL.reload()
    root = Path(MOUNT) / dataset_rel
    summary = check_export(root)
    ds_manifest = json.loads((root / "v4_dataset_manifest.json").read_text(encoding="utf-8"))
    weights = Path(MOUNT) / weights_rel
    if not weights.is_file():
        raise FileNotFoundError(f"Upload UVH-26 checkpoint to volume path {weights}")

    import yaml
    from ultralytics import YOLO

    out = Path(MOUNT) / "models/v4/uvh26_yolo11x"
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((root / "dataset.yaml").read_text(encoding="utf-8"))
    cfg["path"] = str(root.resolve())
    # Write modal YAML to container-local /tmp to avoid concurrent writes inside shared dataset dir.
    modal_cfg = Path("/tmp/dataset.modal.yaml")
    modal_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    started = time.perf_counter()
    model = YOLO(str(weights))
    result = model.train(
        data=str(modal_cfg),
        epochs=epochs,
        imgsz=640,
        lr0=5e-4,
        freeze=10,
        mosaic=0.3,
        mixup=0.0,
        fliplr=0.5,
        hsv_v=0.35,
        project=str(out),
        name="camera_disjoint",
        seed=20261126,
        patience=7,
    )
    save_dir = Path(getattr(result, "save_dir", out / "camera_disjoint"))
    best = save_dir / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(f"Ultralytics training returned without best.pt at {best}")
    manifest = {
        **summary,
        "model": "UVH26-YOLO11x",
        "class_names": EXPECTED_CLASSES,
        "domain_mode": ds_manifest.get("domain_mode", "clean_full_frame"),
        "out": str(save_dir),
        "best": str(best),
        "seconds": round(time.perf_counter() - started, 2),
        "dataset_manifest_sha256": hashlib.sha256((root / "v4_dataset_manifest.json").read_bytes()).hexdigest(),
        "validation_split": "valid",
        "test_used": False,
    }
    (save_dir / "v4_training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    VOL.commit()
    return manifest


@APP.local_entrypoint()
def main(
    dataset_rel: str = "datasets/v4_export",
    weights_rel: str = "checkpoints/UVH-26-MV-YOLOv11-X.pt",
    epochs_rf: int = 18,
    epochs_yolo: int = 30,
):
    rf_call = train_rf.spawn(dataset_rel, epochs_rf)
    yolo_call = train_yolo.spawn(dataset_rel, weights_rel, epochs_yolo)
    print(json.dumps({"submitted": {"rfdetr": rf_call.object_id, "yolo": yolo_call.object_id}}, indent=2), flush=True)
    rf = rf_call.get()
    yolo = yolo_call.get()
    print(json.dumps({"rfdetr": rf, "yolo": yolo}, indent=2), flush=True)
