"""Modal L40S showdown evaluator for V4 (valid checkpoint selection & frozen held-out test)."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import modal

APP = modal.App("bkk-pulse-v4-showdown")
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


def _check_domain_parity(dataset_root: Path, rf_dir: Path, yolo_dir: Path) -> str:
    ds_man = json.loads((dataset_root / "v4_dataset_manifest.json").read_text(encoding="utf-8"))
    ds_domain = ds_man.get("domain_mode", "clean_full_frame")
    for man_path in (rf_dir / "v4_training_manifest.json", yolo_dir / "v4_training_manifest.json"):
        if man_path.is_file():
            m = json.loads(man_path.read_text(encoding="utf-8"))
            if m.get("domain_mode") and m.get("domain_mode") != ds_domain:
                raise ValueError(f"Train/eval domain mismatch: {man_path} has {m.get('domain_mode')} vs {ds_domain}")
    return ds_domain


def _run_rfdetr_4class(weights_path: Path, images: list[dict], split_dir: Path, resolution: int = 672, conf: float = 0.12) -> list[dict]:
    from PIL import Image
    from rfdetr import RFDETRLarge

    model = RFDETRLarge(num_classes=4, pretrain_weights=str(weights_path), resolution=resolution)
    rows: list[dict] = []
    for im_meta in images:
        img_path = split_dir / im_meta["file_name"]
        with Image.open(img_path) as pil_im:
            rgb = pil_im.convert("RGB")
            w, h = rgb.size
            det = model.predict(rgb, threshold=conf)
        xyxy = getattr(det, "xyxy", [])
        confs = getattr(det, "confidence", [])
        clss = getattr(det, "class_id", [])
        for box, sc, cid in zip(xyxy, confs, clss):
            c_idx = int(cid)
            if c_idx not in range(4):
                # Handle 1-based COCO class_id outputs safely if returned by wrapper.
                if (c_idx - 1) in range(4):
                    c_idx -= 1
                else:
                    continue
            x1, y1, x2, y2 = (float(v) for v in box)
            x1, y1 = max(0.0, min(float(w), x1)), max(0.0, min(float(h), y1))
            x2, y2 = max(0.0, min(float(w), x2)), max(0.0, min(float(h), y2))
            if x2 <= x1 or y2 <= y1:
                continue
            rows.append(
                {
                    "cam_id": int(im_meta["cam_id"]),
                    "timestamp": im_meta["timestamp"],
                    "img_w": w,
                    "img_h": h,
                    "model": "bkk_rfdetr_l",
                    "tile": "full",
                    "raw_cls": CANONICAL_CLASSES[c_idx],
                    "canon_cls": CANONICAL_CLASSES[c_idx],
                    "conf": float(sc),
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                }
            )
    return rows


def _run_yolo_4class(weights_path: Path, images: list[dict], split_dir: Path, model_tag: str, imgsz: int = 640, conf: float = 0.12, visdrone_mode: bool = False) -> list[dict]:
    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    names = {int(k): str(v).strip().lower() for k, v in dict(getattr(model, "names", {})).items()}
    if not visdrone_mode and [names.get(i) for i in range(4)] != list(CANONICAL_CLASSES):
        raise ValueError(f"Expected 4-class canonical head on {weights_path}, got {names}")

    paths = [str(split_dir / im["file_name"]) for im in images]
    preds = model.predict(source=paths, imgsz=imgsz, conf=conf, batch=32, verbose=False)
    rows: list[dict] = []
    for im_meta, res in zip(images, preds):
        if res.boxes is None or len(res.boxes) == 0:
            continue
        w, h = int(im_meta["width"]), int(im_meta["height"])
        xyxy = res.boxes.xyxy.detach().cpu().numpy()
        confs = res.boxes.conf.detach().cpu().numpy()
        clss = res.boxes.cls.detach().cpu().numpy().astype(int)
        for (x1, y1, x2, y2), sc, cid in zip(xyxy, confs, clss):
            if visdrone_mode:
                raw_name = names.get(int(cid), "")
                canon = VISDRONE_MAP.get(raw_name)
                if canon is None:
                    continue
            else:
                if int(cid) not in range(4):
                    continue
                canon = CANONICAL_CLASSES[int(cid)]
                raw_name = canon
            x1f, y1f = max(0.0, min(float(w), float(x1))), max(0.0, min(float(h), float(y1)))
            x2f, y2f = max(0.0, min(float(w), float(x2))), max(0.0, min(float(h), float(y2)))
            if x2f <= x1f or y2f <= y1f:
                continue
            rows.append(
                {
                    "cam_id": int(im_meta["cam_id"]),
                    "timestamp": im_meta["timestamp"],
                    "img_w": w,
                    "img_h": h,
                    "model": model_tag,
                    "tile": "full",
                    "raw_cls": raw_name,
                    "canon_cls": canon,
                    "conf": float(sc),
                    "x1": x1f,
                    "y1": y1f,
                    "x2": x2f,
                    "y2": y2f,
                }
            )
    return rows


def _fuse_system(raw_rows: list[dict], images: list[dict], rois: dict[int, dict], post_mod) -> list[dict]:
    import numpy as np
    import pandas as pd

    raw_df = pd.DataFrame(raw_rows)
    if raw_df.empty:
        return [
            {"cam_id": int(im["cam_id"]), "timestamp": im["timestamp"], "predictions": []}
            for im in images
        ]
    raw_df["timestamp"] = pd.to_datetime(raw_df["timestamp"]).astype("datetime64[us]")
    cal_df, _, model_fam_map = post_mod.calibrate_boxes_vectorized(raw_df, profile="v4_adapted")
    cal_df["ts_int"] = cal_df["timestamp"].astype("int64")
    cal_df = cal_df.sort_values(["cam_id", "ts_int"], kind="mergesort")

    by_cam_imgs: dict[int, list[dict]] = {}
    for im in images:
        by_cam_imgs.setdefault(int(im["cam_id"]), []).append(im)

    records: list[dict] = []
    for cid, cam_imgs in sorted(by_cam_imgs.items()):
        cam_imgs.sort(key=lambda r: r["timestamp"])
        ts_list = [int(pd.Timestamp(im["timestamp"]).as_unit("us").value) for im in cam_imgs]
        hours_arr = [int(pd.Timestamp(im["timestamp"]).hour) for im in cam_imgs]
        sub = cal_df[cal_df["cam_id"] == cid]
        car_fit = sub[(sub["cls_id"] == 0) & (sub["conf"] >= 0.35)][["conf", "x1", "y1", "x2", "y2"]]
        per_frame_boxes, _, _, _, _, _, _ = post_mod.fuse_and_filter_camera(
            cid=cid,
            ts_list=ts_list,
            hours_arr=hours_arr,
            roi_info=rois.get(cid, {}),
            car_fit_df=car_fit,
            model_fam_map=model_fam_map,
            arr_ts_int=sub["ts_int"].to_numpy(dtype=np.int64),
            arr_fw=sub["img_w"].to_numpy(dtype=np.int32),
            arr_fh=sub["img_h"].to_numpy(dtype=np.int32),
            arr_mid=sub["model_id"].to_numpy(dtype=np.int16),
            arr_cid=sub["cls_id"].to_numpy(dtype=np.int8),
            arr_full=sub["is_full"].to_numpy(dtype=np.int8),
            arr_rawc=sub["conf"].to_numpy(dtype=np.float32),
            arr_calp=sub["cal_p"].to_numpy(dtype=np.float32),
            arr_xyxy=sub[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float32),
            profile="v4_adapted",
        )
        for im, dets in zip(cam_imgs, per_frame_boxes):
            preds = [
                {
                    "category_id": int(clid) + 1,
                    "bbox": [round(float(b[0]), 2), round(float(b[1]), 2), round(float(b[2] - b[0]), 2), round(float(b[3] - b[1]), 2)],
                    "score": float(pf),
                }
                for clid, b, pf in dets
                if b[2] > b[0] and b[3] > b[1]
            ]
            records.append({"cam_id": int(im["cam_id"]), "timestamp": im["timestamp"], "predictions": preds})
    return records


@APP.function(image=IMAGE, gpu="L40S", cpu=8, memory=32768, timeout=7200, volumes={MOUNT: VOL})
def evaluate_showdown(
    dataset_rel: str = "datasets/v4_export",
    rf_weights_rel: str = "models/v4/rfdetr_large/checkpoint_best_total.pth",
    yolo_weights_rel: str = "models/v4/uvh26_yolo11x/camera_disjoint/weights/best.pt",
    visdrone_weights_rel: str = "",
    split: str = "valid",
    confirm_frozen_test: bool = False,
) -> dict:
    if split == "test" and not confirm_frozen_test:
        raise ValueError("Refusing to evaluate held-out 'test' split without confirm_frozen_test=True")
    VOL.reload()
    started = time.perf_counter()
    dataset_root = Path(MOUNT) / dataset_rel
    split_dir = dataset_root / split
    gt_path = split_dir / "_annotations.coco.json"
    rf_weights = Path(MOUNT) / rf_weights_rel
    yolo_weights = Path(MOUNT) / yolo_weights_rel
    for req in (gt_path, rf_weights, yolo_weights):
        if not req.is_file():
            raise FileNotFoundError(req)

    domain_mode = _check_domain_parity(dataset_root, rf_weights.parent, yolo_weights.parents[1])

    # Load v34 postprocess + v4 scorer from mounted suite/scripts on volume
    inputs_dir = Path(MOUNT) / "inputs"
    v4_dir = inputs_dir / "v4"
    suite_dir = inputs_dir / "v34_suite"
    sys.path.insert(0, str(suite_dir))
    import postprocess_v3_proben_sahi as post_mod
    from postprocess_v3_contract import load_rois

    rois = load_rois(suite_dir / "camera_rois_fixed.json")
    coco = json.loads(gt_path.read_text(encoding="utf-8"))
    images = coco["images"]

    rf_rows = _run_rfdetr_4class(rf_weights, images, split_dir)
    yolo_rows = _run_yolo_4class(yolo_weights, images, split_dir, model_tag="bkk_uvh26_yolo11x")
    systems = {"v4_adapted_2_model": _fuse_system(rf_rows + yolo_rows, images, rois, post_mod)}

    if visdrone_weights_rel:
        vis_weights = Path(MOUNT) / visdrone_weights_rel
        if not vis_weights.is_file():
            raise FileNotFoundError(vis_weights)
        vis_rows = _run_yolo_4class(vis_weights, images, split_dir, model_tag="visdrone_yolo11x", visdrone_mode=True)
        systems["v4_adapted_3_model"] = _fuse_system(rf_rows + yolo_rows + vis_rows, images, rois, post_mod)

    out_dir = Path(MOUNT) / "outputs_v4_showdown" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "v4_predictions.json"
    score_path = out_dir / "v4_scorecard.json"
    pred_path.write_text(json.dumps({"domain_mode": domain_mode, "systems": systems}, indent=2), encoding="utf-8")

    cmd = [
        sys.executable,
        str(v4_dir / "score_v4_candidates.py"),
        "--ground-truth",
        str(gt_path),
        "--predictions",
        str(pred_path),
        "--out",
        str(score_path),
    ]
    friend_pq = inputs_dir / "vehicle_counts.parquet"
    weather_pq = inputs_dir / "external_weather_poi.parquet"
    if friend_pq.is_file():
        cmd.extend(["--friend-parquet", str(friend_pq)])
    if weather_pq.is_file():
        cmd.extend(["--weather-parquet", str(weather_pq)])
    subprocess.run(cmd, check=True)
    scorecard = json.loads(score_path.read_text(encoding="utf-8"))
    scorecard["elapsed_seconds"] = round(time.perf_counter() - started, 2)
    score_path.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    VOL.commit()
    return scorecard


@APP.local_entrypoint()
def main(
    dataset_rel: str = "datasets/v4_export",
    rf_weights_rel: str = "models/v4/rfdetr_large/checkpoint_best_total.pth",
    yolo_weights_rel: str = "models/v4/uvh26_yolo11x/camera_disjoint/weights/best.pt",
    visdrone_weights_rel: str = "",
    split: str = "valid",
    confirm_frozen_test: bool = False,
):
    res = evaluate_showdown.remote(
        dataset_rel=dataset_rel,
        rf_weights_rel=rf_weights_rel,
        yolo_weights_rel=yolo_weights_rel,
        visdrone_weights_rel=visdrone_weights_rel,
        split=split,
        confirm_frozen_test=confirm_frozen_test,
    )
    print(json.dumps(res, indent=2))
