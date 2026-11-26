"""Modal 4x L40S sharded production inference + CPU ProbEn + DATA_CONTRACT validator for V4 (60,029 frames)."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import modal

APP = modal.App("bkk-pulse-v4-100cams")
VOL = modal.Volume.from_name("bkk-pulse-v34-vol")
MOUNT = "/vol"
IMAGE = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "unzip")
    .uv_pip_install(
        "rfdetr[train]",
        "ultralytics>=8.4.120",
        "supervision",
        "pyarrow",
        "pandas",
        "numpy",
        "pyyaml",
        "ensemble-boxes",
        "numba",
        "polars",
        "opencv-python-headless",
        "pillow",
    )
    .env({"PYTHONUNBUFFERED": "1", "HF_XET_HIGH_PERFORMANCE": "1"})
)

CANONICAL_CLASSES = ("car", "motorcycle", "bus", "truck")
VISDRONE_MAP = {
    "car": "car",
    "van": "car",
    "tricycle": "car",
    "awning-tricycle": "car",
    "motor": "motorcycle",
    "motorcycle": "motorcycle",
    "bus": "bus",
    "truck": "truck",
}
FNAME_RE = re.compile(r"^(\d+)_(\d{8})_(\d{6})\.(?:jpg|jpeg|png)$", re.IGNORECASE)


def _atomic_parquet(df, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, dst)


@APP.function(
    image=IMAGE,
    gpu="L40S",
    cpu=8,
    memory=32768,
    timeout=18000,
    retries=modal.Retries(max_retries=2, initial_delay=5.0),
    volumes={MOUNT: VOL},
)
def infer_shard_gpu(
    shard_idx: int,
    total_shards: int,
    rf_weights_rel: str = "models/v4/rfdetr_large/checkpoint_best_total.pth",
    yolo_weights_rel: str = "models/v4/uvh26_yolo11x/camera_disjoint/weights/best.pt",
    visdrone_weights_rel: str = "",
    dataset_rel: str = "datasets/v4_export",
    dry_run: bool = False,
    force_rerun: bool = False,
    conf: float = 0.12,
) -> dict:
    import pandas as pd
    import torch
    from PIL import Image
    from rfdetr import RFDETRLarge
    from ultralytics import YOLO

    VOL.reload()
    started = time.perf_counter()
    inputs_dir = Path(MOUNT) / "inputs"
    data_zip = inputs_dir / "bkk_pulse_colab.zip"
    rf_weights = Path(MOUNT) / rf_weights_rel
    yolo_weights = Path(MOUNT) / yolo_weights_rel
    ds_manifest_path = Path(MOUNT) / dataset_rel / "v4_dataset_manifest.json"
    for req in (data_zip, rf_weights, yolo_weights):
        if not req.is_file():
            raise FileNotFoundError(req)

    # Verify training domain parity before launching full inference.
    if ds_manifest_path.is_file():
        ds_domain = json.loads(ds_manifest_path.read_text(encoding="utf-8")).get("domain_mode", "clean_full_frame")
        for m_p in (rf_weights.parent / "v4_training_manifest.json", yolo_weights.parents[1] / "v4_training_manifest.json"):
            if m_p.is_file():
                tr_domain = json.loads(m_p.read_text(encoding="utf-8")).get("domain_mode")
                if tr_domain and tr_domain != ds_domain:
                    raise ValueError(f"Domain mismatch: {m_p} ({tr_domain}) vs {ds_domain}")

    out_root = Path(MOUNT) / ("outputs_v4_100cams_canary" if dry_run else "outputs_v4_100cams")
    ckpt_dir = out_root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Extract manifest and index clean images for assigned cameras.
    work = Path(f"/tmp/bkk_v4_shard_{shard_idx}")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(data_zip) as zf:
        man_member = next((n for n in zf.namelist() if n.endswith("image_quality_manifest.parquet")), None)
        if man_member is None:
            raise FileNotFoundError("image_quality_manifest.parquet missing from bkk_pulse_colab.zip")
        man_path = work / "image_quality_manifest.parquet"
        man_path.write_bytes(zf.read(man_member))
        man = pd.read_parquet(man_path)
        valid = man[man["is_valid"].astype(bool)].copy()
        valid["timestamp"] = pd.to_datetime(valid["timestamp"]).astype("datetime64[us]")
        all_cams = [26, 136] if dry_run else sorted(valid["cam_id"].astype(int).unique().tolist())
        shard_cams = [c for i, c in enumerate(all_cams) if (i % total_shards) == shard_idx]
        pending_cams = [
            c
            for c in shard_cams
            if force_rerun or not ((ckpt_dir / f"cam_{c}_raw.parquet").is_file() and (ckpt_dir / f"cam_{c}_raw.parquet").stat().st_size > 0)
        ]
        if not pending_cams:
            return {"shard": shard_idx, "cameras": shard_cams, "skipped": True, "gpu_seconds": 0.0}

        # Load models once for all pending cameras in this shard.
        rf_model = RFDETRLarge(num_classes=4, pretrain_weights=str(rf_weights), resolution=672)
        yolo_model = YOLO(str(yolo_weights))
        yolo_names = {int(k): str(v).strip().lower() for k, v in dict(getattr(yolo_model, "names", {})).items()}
        if [yolo_names.get(i) for i in range(4)] != list(CANONICAL_CLASSES):
            raise ValueError(f"Expected 4-class canonical YOLO head, got {yolo_names}")

        vis_model = None
        vis_names: dict[int, str] = {}
        if visdrone_weights_rel:
            vp = Path(MOUNT) / visdrone_weights_rel
            if not vp.is_file():
                raise FileNotFoundError(vp)
            vis_model = YOLO(str(vp))
            vis_names = {int(k): str(v).strip().lower() for k, v in dict(getattr(vis_model, "names", {})).items()}

        # Index zip members by camera for direct NVMe streaming without unpacking unused shards.
        members_by_cam: dict[int, dict[str, str]] = {}
        for name in zf.namelist():
            fn = Path(name).name
            m = FNAME_RE.match(fn)
            if m:
                cid_m = int(m.group(1))
                if cid_m in pending_cams:
                    members_by_cam.setdefault(cid_m, {})[fn] = name

        for pos, cid in enumerate(pending_cams, 1):
            cam_rows = valid[valid["cam_id"].astype(int) == cid].sort_values("timestamp")
            cam_dir = work / f"cam_{cid}"
            cam_dir.mkdir(parents=True, exist_ok=True)
            img_paths: list[str] = []
            meta_list: list[tuple[int, object, str, int, int]] = []
            c_members = members_by_cam.get(cid, {})
            for r in cam_rows.itertuples(index=False):
                fn = f"{cid}_{pd.Timestamp(r.timestamp).strftime('%Y%m%d_%H%M%S')}.jpg"
                member = c_members.get(fn) or str(getattr(r, "clean_rel_path", ""))
                dst = cam_dir / fn
                dst.write_bytes(zf.read(member))
                with Image.open(dst) as im:
                    w, h = im.size
                img_paths.append(str(dst))
                meta_list.append((cid, r.timestamp, fn, w, h))

            raw_records: list[dict] = []
            with torch.inference_mode():
                # 1. Fine-tuned 4-class BKK-RF-DETR-L
                for ip, (c_i, ts_v, fn, w, h) in zip(img_paths, meta_list):
                    with Image.open(ip) as im:
                        det = rf_model.predict(im.convert("RGB"), threshold=conf)
                    for box, sc, cl_id in zip(getattr(det, "xyxy", []), getattr(det, "confidence", []), getattr(det, "class_id", [])):
                        c_idx = int(cl_id)
                        if c_idx not in range(4):
                            if (c_idx - 1) in range(4):
                                c_idx -= 1
                            else:
                                continue
                        x1, y1, x2, y2 = (max(0.0, min(float(w), float(box[0]))), max(0.0, min(float(h), float(box[1]))), max(0.0, min(float(w), float(box[2]))), max(0.0, min(float(h), float(box[3]))))
                        if x2 <= x1 or y2 <= y1:
                            continue
                        raw_records.append(
                            {
                                "cam_id": c_i, "timestamp": ts_v, "filename": fn, "img_w": w, "img_h": h,
                                "model": "bkk_rfdetr_l", "tile": "full",
                                "raw_cls": CANONICAL_CLASSES[c_idx], "canon_cls": CANONICAL_CLASSES[c_idx],
                                "conf": round(float(sc), 4), "x1": round(x1, 2), "y1": round(y1, 2), "x2": round(x2, 2), "y2": round(y2, 2),
                            }
                        )

                # 2. Fine-tuned 4-class BKK-UVH26-YOLO11x
                y_preds = yolo_model.predict(source=img_paths, imgsz=640, conf=conf, batch=64, verbose=False)
                for res, (c_i, ts_v, fn, w, h) in zip(y_preds, meta_list):
                    if res.boxes is None or len(res.boxes) == 0:
                        continue
                    for (x1, y1, x2, y2), sc, cl_id in zip(res.boxes.xyxy.detach().cpu().numpy(), res.boxes.conf.detach().cpu().numpy(), res.boxes.cls.detach().cpu().numpy().astype(int)):
                        if int(cl_id) not in range(4):
                            continue
                        canon = CANONICAL_CLASSES[int(cl_id)]
                        x1f, y1f = max(0.0, min(float(w), float(x1))), max(0.0, min(float(h), float(y1)))
                        x2f, y2f = max(0.0, min(float(w), float(x2))), max(0.0, min(float(h), float(y2)))
                        if x2f <= x1f or y2f <= y1f:
                            continue
                        raw_records.append(
                            {
                                "cam_id": c_i, "timestamp": ts_v, "filename": fn, "img_w": w, "img_h": h,
                                "model": "bkk_uvh26_yolo11x", "tile": "full", "raw_cls": canon, "canon_cls": canon,
                                "conf": round(float(sc), 4), "x1": round(x1f, 2), "y1": round(y1f, 2), "x2": round(x2f, 2), "y2": round(y2f, 2),
                            }
                        )

                # 3. Optional 3rd model (VisDrone YOLO)
                if vis_model is not None:
                    v_preds = vis_model.predict(source=img_paths, imgsz=640, conf=conf, batch=64, verbose=False)
                    for res, (c_i, ts_v, fn, w, h) in zip(v_preds, meta_list):
                        if res.boxes is None or len(res.boxes) == 0:
                            continue
                        for (x1, y1, x2, y2), sc, cl_id in zip(res.boxes.xyxy.detach().cpu().numpy(), res.boxes.conf.detach().cpu().numpy(), res.boxes.cls.detach().cpu().numpy().astype(int)):
                            raw_cls = vis_names.get(int(cl_id), "")
                            canon = VISDRONE_MAP.get(raw_cls)
                            if canon is None:
                                continue
                            x1f, y1f = max(0.0, min(float(w), float(x1))), max(0.0, min(float(h), float(y1)))
                            x2f, y2f = max(0.0, min(float(w), float(x2))), max(0.0, min(float(h), float(y2)))
                            if x2f <= x1f or y2f <= y1f:
                                continue
                            raw_records.append(
                                {
                                    "cam_id": c_i, "timestamp": ts_v, "filename": fn, "img_w": w, "img_h": h,
                                    "model": "visdrone_yolo11x", "tile": "full", "raw_cls": raw_cls, "canon_cls": canon,
                                    "conf": round(float(sc), 4), "x1": round(x1f, 2), "y1": round(y1f, 2), "x2": round(x2f, 2), "y2": round(y2f, 2),
                                }
                            )

            cam_df = pd.DataFrame(raw_records)
            _atomic_parquet(cam_df, ckpt_dir / f"cam_{cid}_raw.parquet")
            shutil.rmtree(cam_dir, ignore_errors=True)
            if pos % 5 == 0 or pos == len(pending_cams):
                VOL.commit()
            print(f"[SHARD {shard_idx}] cam={cid} ({pos}/{len(pending_cams)}) rows={len(cam_df)}", flush=True)

    return {"shard": shard_idx, "cameras": shard_cams, "ran": pending_cams, "gpu_seconds": round(time.perf_counter() - started, 2)}


@APP.function(image=IMAGE, cpu=16, memory=32768, timeout=7200, volumes={MOUNT: VOL})
def postprocess_and_validate_cpu(dry_run: bool = False) -> dict:
    import pandas as pd

    VOL.reload()
    started = time.perf_counter()
    inputs_dir = Path(MOUNT) / "inputs"
    out_root = Path(MOUNT) / ("outputs_v4_100cams_canary" if dry_run else "outputs_v4_100cams")
    ckpt_dir = out_root / "checkpoints"
    parts = sorted(ckpt_dir.glob("cam_*_raw.parquet"))
    if not parts:
        raise FileNotFoundError(f"No camera raw checkpoints found in {ckpt_dir}")

    raw_all = pd.concat([pd.read_parquet(p) for p in parts if pd.read_parquet(p).shape[0] >= 0], ignore_index=True)
    raw_pq = out_root / "v4_raw_boxes.parquet"
    _atomic_parquet(raw_all, raw_pq)

    work = Path("/tmp/bkk_v4_cpu_meta")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["unzip", "-q", "-n", str(inputs_dir / "bkk_pulse_colab.zip"), "*image_quality_manifest.parquet", "*cctv_info_cleaned.parquet", "*median_backgrounds/*", "-d", str(work)],
        check=True,
    )
    manifest_pq = next(work.rglob("image_quality_manifest.parquet"))
    cam_info_pq = next(work.rglob("cctv_info_cleaned.parquet"))
    bg_dir = next((p for p in work.rglob("median_backgrounds") if p.is_dir()), None)

    suite_dir = inputs_dir / "v34_suite"
    v4_dir = inputs_dir / "v4"
    post_cmd = [
        sys.executable,
        str(suite_dir / "postprocess_v3_proben_sahi.py"),
        "--teacher-raw",
        str(raw_pq),
        "--rois",
        str(suite_dir / "camera_rois_fixed.json"),
        "--friend-parquet",
        str(inputs_dir / "vehicle_counts.parquet"),
        "--manifest",
        str(manifest_pq),
        "--images-zip",
        str(inputs_dir / "bkk_pulse_colab.zip"),
        "--out-root",
        str(out_root),
        "--profile",
        "v4_adapted",
        "--skip-sqlite",
        "--workers",
        "12",
    ]
    if bg_dir is not None:
        post_cmd.extend(["--bg-dir", str(bg_dir)])
    if dry_run:
        post_cmd.extend(["--cam-ids", "26,136"])
    subprocess.run(post_cmd, cwd=str(suite_dir), check=True)

    v4_parquet = out_root / "vehicle_counts_v4.parquet"
    shutil.copy2(out_root / "vehicle_counts_v3.parquet", v4_parquet)

    contract_report = out_root / "v4_contract_report.json"
    if not dry_run:
        subprocess.run(
            [
                sys.executable,
                str(v4_dir / "validate_v4_contract.py"),
                "--parquet",
                str(v4_parquet),
                "--manifest",
                str(manifest_pq),
                "--camera-info",
                str(cam_info_pq),
                "--out",
                str(contract_report),
            ],
            check=True,
        )
    prod_manifest = {
        "dry_run": dry_run,
        "parquet": str(v4_parquet),
        "raw_boxes": int(len(raw_all)),
        "cpu_seconds": round(time.perf_counter() - started, 2),
        "contract_report": str(contract_report) if contract_report.is_file() else None,
    }
    (out_root / "v4_production_manifest.json").write_text(json.dumps(prod_manifest, indent=2), encoding="utf-8")
    VOL.commit()
    return prod_manifest


@APP.local_entrypoint()
def main(
    shards: int = 4,
    rf_weights_rel: str = "models/v4/rfdetr_large/checkpoint_best_total.pth",
    yolo_weights_rel: str = "models/v4/uvh26_yolo11x/camera_disjoint/weights/best.pt",
    visdrone_weights_rel: str = "",
    dataset_rel: str = "datasets/v4_export",
    dry_run: bool = False,
    force_rerun: bool = False,
):
    eff_shards = 1 if dry_run else max(1, shards)
    calls = [
        infer_shard_gpu.spawn(
            shard_idx=s,
            total_shards=eff_shards,
            rf_weights_rel=rf_weights_rel,
            yolo_weights_rel=yolo_weights_rel,
            visdrone_weights_rel=visdrone_weights_rel,
            dataset_rel=dataset_rel,
            dry_run=dry_run,
            force_rerun=force_rerun,
        )
        for s in range(eff_shards)
    ]
    shard_results = [c.get() for c in calls]
    cpu_result = postprocess_and_validate_cpu.remote(dry_run=dry_run)
    print(json.dumps({"shards": shard_results, "cpu": cpu_result}, indent=2))
