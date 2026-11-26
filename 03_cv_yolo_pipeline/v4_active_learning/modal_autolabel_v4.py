"""Run V3.6 teachers on the exact 964 clean V4 frames and create review proposals."""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import modal

APP = modal.App("bkk-pulse-v4-autolabel")
VOLUME_NAME = "bkk-pulse-v34-vol"
VOLUME = modal.Volume.from_name(VOLUME_NAME)
MOUNT = "/vol"
IMAGE = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("unzip", "libgl1", "libglib2.0-0")
    .uv_pip_install(
        "torch", "torchvision", "ultralytics", "rfdetr", "supervision",
        "transformers>=4.57.0", "polars", "numba", "ensemble-boxes", "cleanlab",
        "pyarrow", "pandas", "numpy", "opencv-python-headless", "pillow",
    )
    .env({
        "HF_XET_HIGH_PERFORMANCE": "1",
        "HF_HOME": "/vol/cache/hf",
        "TORCH_HOME": "/vol/cache/torch",
        "YOLO_CONFIG_DIR": "/vol/cache/ultralytics",
        "PYTHONUNBUFFERED": "1",
    })
)


def _extract_named_members(archive_path: Path, root: Path, predicate) -> list[Path]:
    extracted = []
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            if not predicate(info.filename) or info.is_dir():
                continue
            target = root / info.filename
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(info))
            extracted.append(target)
    return extracted


def _iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-9)


def _fuse_proposals(raw, manifest_rows: list[dict]) -> tuple[dict[str, list[dict]], dict]:
    import pandas as pd
    from ensemble_boxes import weighted_boxes_fusion

    index_by_filename = {r["clean_filename"]: str(i) for i, r in enumerate(manifest_rows)}
    proposals: dict[str, list[dict]] = defaultdict(list)
    if raw.empty:
        return {}, {"frames_with_raw_detections": 0, "proposal_boxes": 0}
    required = {"filename", "model", "canon_cls", "conf", "img_w", "img_h", "x1", "y1", "x2", "y2"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Raw inference output missing columns: {sorted(missing)}")

    for (filename, class_name), frame_cls in raw.groupby(["filename", "canon_cls"], sort=False):
        manifest_index = index_by_filename.get(str(filename))
        if manifest_index is None or class_name not in ("car", "motorcycle", "bus", "truck"):
            continue
        width, height = int(frame_cls.img_w.iloc[0]), int(frame_cls.img_h.iloc[0])
        model_boxes, model_scores, model_labels, model_names = [], [], [], []
        for model, group in frame_cls.groupby("model", sort=False):
            candidates = []
            for row in group.itertuples(index=False):
                score = float(row.conf)
                box = [
                    max(0.0, min(1.0, float(row.x1) / width)),
                    max(0.0, min(1.0, float(row.y1) / height)),
                    max(0.0, min(1.0, float(row.x2) / width)),
                    max(0.0, min(1.0, float(row.y2) / height)),
                ]
                if box[2] <= box[0] or box[3] <= box[1] or score < 0.18:
                    continue
                candidates.append((score, box))
            candidates.sort(key=lambda item: item[0], reverse=True)
            kept = []
            for score, box in candidates:
                if all(_iou(box, other) < 0.62 for _, other in kept):
                    kept.append((score, box))
            if kept:
                model_names.append(str(model))
                model_boxes.append([box for _, box in kept])
                model_scores.append([score for score, _ in kept])
                model_labels.append([0] * len(kept))
        if not model_boxes:
            continue
        fused_boxes, fused_scores, _ = weighted_boxes_fusion(
            model_boxes, model_scores, model_labels,
            weights=[1.0] * len(model_boxes), iou_thr=0.50, skip_box_thr=0.18,
            conf_type="avg", allows_overflow=False,
        )
        for norm_box, score in zip(fused_boxes, fused_scores):
            box = [
                max(0.0, min(float(width), float(norm_box[0]) * width)),
                max(0.0, min(float(height), float(norm_box[1]) * height)),
                max(0.0, min(float(width), float(norm_box[2]) * width)),
                max(0.0, min(float(height), float(norm_box[3]) * height)),
            ]
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            supporters = []
            for model, group in frame_cls.groupby("model", sort=False):
                if any(_iou(box, [float(r.x1), float(r.y1), float(r.x2), float(r.y2)]) >= 0.30
                       for r in group.itertuples(index=False)):
                    supporters.append(str(model))
            proposals[manifest_index].append({
                "x1": round(box[0], 2), "y1": round(box[1], 2),
                "x2": round(box[2], 2), "y2": round(box[3], 2),
                "cls": ("car", "motorcycle", "bus", "truck").index(str(class_name)),
                "p": round(float(score), 4),
                "source": "v36_wbf_proposal",
                "support_models": supporters,
            })
    for boxes in proposals.values():
        boxes.sort(key=lambda b: (b["p"], len(b["support_models"])), reverse=True)
    return dict(proposals), {
        "frames_with_proposals": len(proposals),
        "proposal_boxes": sum(map(len, proposals.values())),
    }


@APP.function(image=IMAGE, gpu="L40S", cpu=8, memory=32768, timeout=21600, volumes={MOUNT: VOLUME})
def run_selected_autolabel():
    import pandas as pd
    import torch

    start = time.perf_counter()
    VOLUME.reload()
    inputs = Path(MOUNT) / "inputs"
    manifest_path = inputs / "v4" / "selected_frames.csv"
    clean_zip = inputs / "v4" / "selected_964_clean_images.zip"
    suite_zip = inputs / "bkk_pulse_v3_colab_suite.zip"
    data_zip = inputs / "bkk_pulse_colab.zip"
    friend = inputs / "vehicle_counts.parquet"
    for required in (manifest_path, clean_zip, suite_zip, data_zip, friend):
        if not required.is_file():
            raise FileNotFoundError(required)

    with manifest_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 964 or len({r["clean_filename"] for r in rows}) != 964:
        raise ValueError("Expected 964 unique clean frames in the V4 manifest")

    work = Path("/tmp/bkk_v4_autolabel")
    if work.exists():
        import shutil
        shutil.rmtree(work)
    image_dir = work / "images"
    data_dir = work / "data"
    suite_dir = work / "suite"
    output = work / "raw"
    image_dir.mkdir(parents=True)
    suite_dir.mkdir(parents=True)
    selected_members = {r["image_zip_member"]: r for r in rows}
    with zipfile.ZipFile(clean_zip) as z:
        source_hashes = json.loads(z.read("v4_source_sha256.json"))
        for member, row in selected_members.items():
            content = z.read(member)
            if hashlib.sha256(content).hexdigest() != source_hashes.get(member):
                raise ValueError(f"Clean source hash mismatch: {member}")
            target = image_dir / row["clean_filename"]
            target.write_bytes(content)
    if len(list(image_dir.glob("*.jpg"))) != 964:
        raise ValueError("Selected image extraction did not yield 964 JPEGs")

    _extract_named_members(suite_zip, suite_dir, lambda n: n.endswith("colab_fast_verify_60k.py")
                           or n.endswith("camera_rois_fixed.json")
                           or n.endswith("postprocess_v3_proben_sahi.py")
                           or n.endswith("physics_night_light_and_morphology.py")
                           or n.endswith("postprocess_v3_contract.py"))
    fast_script = next(suite_dir.rglob("colab_fast_verify_60k.py"), None)
    if fast_script is None:
        raise FileNotFoundError("V3.6 inference script is missing from the Modal suite archive")
    suite_root = fast_script.parent
    roi_path = suite_root / "camera_rois_fixed.json"
    if not roi_path.is_file():
        raise FileNotFoundError("V3.6 camera ROI definition is missing")

    def selected_data_member(name: str) -> bool:
        n = name.replace("\\", "/")
        return (n.endswith("image_quality_manifest.parquet")
                or "/median_backgrounds/" in f"/{n}"
                or "/models/" in f"/{n}")
    _extract_named_members(data_zip, data_dir, selected_data_member)
    manifest_candidates = list(data_dir.rglob("image_quality_manifest.parquet"))
    if not manifest_candidates:
        raise FileNotFoundError("Quality manifest missing from V3.6 input archive")
    bg_dir = next((p for p in data_dir.rglob("median_backgrounds") if p.is_dir()), None)

    model_candidates = [
        data_dir / "models" / "yolo26x.pt",
        data_dir / "models" / "dronefreak--visdrone-yolo11x" / "best.pt",
        data_dir / "models" / "iisc-aim--UVH-26" / "UVH-26-MV-YOLOv11-X.pt",
        data_dir / "models" / "dronefreak--bdd100k-yolo26m" / "best.pt",
    ]
    models = [str(p) for p in model_candidates if p.is_file()]
    if len(models) < 3:
        raise FileNotFoundError(f"Expected V3.6 YOLO expert checkpoints; found {models}")
    models.append("rfdetr:large")
    camera_ids = sorted({int(r["cam_id"]) for r in rows})

    cmd = [
        sys.executable, "-u", str(fast_script),
        "--images-dir", str(image_dir), "--rois", str(roi_path),
        "--friend-parquet", str(friend), "--out-dir", str(output),
        "--models", *models,
        "--tiles", "2", "--imgsz", "640", "--conf", "0.12", "--batch", "0",
        "--roi-tight", "--telea-osd", "--night-5tiles", "--bg-dir", str(bg_dir),
        "--cam-ids", ",".join(map(str, camera_ids)), "--skip-post", "--no-trt", "--force-rerun",
    ]
    print(f"[V4 AUTOLABEL] {len(rows)} clean images, {len(camera_ids)} cameras, "
          f"GPU={torch.cuda.get_device_name(0)}, experts={models}", flush=True)
    subprocess.run(cmd, cwd=str(suite_root), check=True)
    raw_path = output / "raw_verifier_boxes_60029.parquet"
    if not raw_path.is_file():
        raise FileNotFoundError(raw_path)
    raw = pd.read_parquet(raw_path)
    proposals_raw, stats = _fuse_proposals(raw, rows)
    output_dir = Path(MOUNT) / "outputs_v4_autolabel"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "v4_proposals_raw.json").write_text(
        json.dumps(proposals_raw, ensure_ascii=False), encoding="utf-8"
    )
    # Apply CPU confidence, ROI/border-aware, and Foot-Point NMS filter before saving clean review proposals.
    filter_script = inputs / "v4" / "filter_v4_proposals.py"
    if filter_script.is_file():
        import importlib.util
        spec = importlib.util.spec_from_file_location("filter_v4_proposals", filter_script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        rois_obj = json.loads(roi_path.read_text(encoding="utf-8")).get("cameras", {})
        cleaned, clean_report = mod.filter_all_proposals(proposals_raw, rows, rois_obj)
    else:
        cleaned = {
            k: [b for b in v if float(b.get("p", 0.0)) >= (0.44 if len(b.get("support_models", [])) <= 1 else 0.22)]
            for k, v in proposals_raw.items()
        }
        clean_report = {"kept_boxes": sum(map(len, cleaned.values())), "filter_mode": "inline_fallback"}
    (output_dir / "v4_proposals_clean.json").write_text(json.dumps(cleaned, ensure_ascii=False), encoding="utf-8")
    (output_dir / "v4_proposals_clean_report.json").write_text(json.dumps(clean_report, indent=2), encoding="utf-8")
    (output_dir / "v4_proposals.json").write_text(json.dumps(cleaned, ensure_ascii=False), encoding="utf-8")
    stats.update({
        "selected_frames": len(rows), "cameras": len(camera_ids), "raw_boxes": len(raw),
        "clean_proposal_boxes": clean_report.get("kept_boxes"),
        "gpu": torch.cuda.get_device_name(0), "models": models,
        "inference_seconds": round(time.perf_counter() - start, 2),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "source_zip_sha256": hashlib.sha256(clean_zip.read_bytes()).hexdigest(),
        "proposal_semantics": "V3.6 raw detections fused and filtered by confidence/ROI/Foot-Point NMS for human review; not labels or accuracy ground truth",
    })
    (output_dir / "v4_autolabel_timing.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    VOLUME.commit()
    print(json.dumps(stats, indent=2), flush=True)
    return json.dumps(stats)


@APP.local_entrypoint()
def main():
    print(run_selected_autolabel.remote())
