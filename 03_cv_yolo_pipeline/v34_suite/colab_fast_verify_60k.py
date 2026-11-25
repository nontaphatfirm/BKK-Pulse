"""Track A Stage 1: Orthogonal GPU verification + Cleanlab ObjectLab across ALL 60,029 BKK-Pulse frames.

Upgraded V3.4 suite edition supporting:
  1. Shared pre-letterboxed tensor pipeline across all YOLO experts (eliminates 4x redundant CPU preprocess)
     while keeping RT-DETR on its native stretch preprocessing, plus automatic CUDA OOM batch backoff
  2. TensorRT FP16 static batch engines + PyTorch FP16 fallback
  3. Arbitrary heterogeneous detectors (--models yolo26x.pt rtdetr-l.pt visdrone.pt ...)
  4. Multi-process 1-vote-per-model Weighted Boxes Fusion (WBF) + fixed Road ROI (camera_rois_fixed.json)
  5. Real Cleanlab ObjectLab label-quality & omission scoring comparing primary CNN boxes vs
     orthogonal Transformer / WBF predictions across ALL covered frames
  6. Atomic local-SSD checkpointing with asynchronous retry-protected Google Drive backup
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import nullcontext
import gc
import multiprocessing as mp
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np
import pandas as pd

from postprocess_v3_contract import (
    CANONICAL_CLASSES,
    GROUP_2W,
    _fallback_wbf,
    _iou_xyxy,
    box_in_roi,
    build_roi_mask,
    load_rois,
)


RAW_LABEL_MAP_DEFAULT = {
    "car": "car",
    "sedan": "car",
    "hatchback": "car",
    "suv": "car",
    "muv": "car",
    "van": "car",
    "taxi": "car",
    "tempo": "car",
    "auto-rickshaw": "car",
    "tricycle": "car",
    "awning-tricycle": "car",
    "three-wheeler": "car",
    "motorbike": "motorcycle",
    "motorcycle": "motorcycle",
    "motor": "motorcycle",
    "two-wheeler": "motorcycle",
    "tempo-traveller": "bus",
    "bus": "bus",
    "mini-bus": "bus",
    "coach": "bus",
    "truck": "truck",
    "mini-truck": "truck",
    "van-truck": "truck",
    "pickup": "car",
    "lcv": "car",
}

RAW_COLS = [
    "cam_id",
    "timestamp",
    "filename",
    "img_w",
    "img_h",
    "model",
    "tile",
    "raw_cls",
    "canon_cls",
    "conf",
    "x1",
    "y1",
    "x2",
    "y2",
]

FNAME_RE = re.compile(r"^(\d+)_(\d{8})_(\d{6})\.(?:jpg|jpeg|png)$", re.IGNORECASE)
_TLS = threading.local()


def _empty_raw_df() -> pd.DataFrame:
    """Return a strictly typed empty raw-boxes DataFrame so Polars concat/sink never hits null/string schema drift."""
    return pd.DataFrame(
        {
            "cam_id": pd.Series(dtype="int64"),
            "timestamp": pd.Series(dtype="datetime64[us]"),
            "filename": pd.Series(dtype="string"),
            "img_w": pd.Series(dtype="int32"),
            "img_h": pd.Series(dtype="int32"),
            "model": pd.Series(dtype="string"),
            "tile": pd.Series(dtype="string"),
            "raw_cls": pd.Series(dtype="string"),
            "canon_cls": pd.Series(dtype="string"),
            "conf": pd.Series(dtype="float32"),
            "x1": pd.Series(dtype="float32"),
            "y1": pd.Series(dtype="float32"),
            "x2": pd.Series(dtype="float32"),
            "y2": pd.Series(dtype="float32"),
        }
    )


def _atomic_to_parquet(df: pd.DataFrame, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, dst)


def _atomic_to_csv(df: pd.DataFrame, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp"
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, dst)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Track A Stage 1: Orthogonal Shared-Tensor + Cleanlab ObjectLab Audit (60,029 frames).")
    p.add_argument("--images-dir", type=Path, required=True)
    p.add_argument("--rois", type=Path, required=True)
    p.add_argument("--friend-parquet", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--models", nargs="+", default=["yolo11x.pt", "rtdetr-l.pt"])
    p.add_argument("--tiles", type=int, default=3, choices=[1, 2, 3], help="1=full; 2=full+far_mid; 3=adds HiT/night_lags focus.")
    p.add_argument("--adaptive-focus", action="store_true", help="Enable HiT-inspired YOLA self-contrast adaptive focus zoom.")
    p.add_argument("--night-lags-view", action="store_true", default=True, help="Add LAGS glare-suppressed low-light view on dark frames.")
    p.add_argument("--no-night-lags-view", dest="night_lags_view", action="store_false")
    p.add_argument("--imgsz", type=int, default=448)
    p.add_argument("--batch", type=int, default=0)
    p.add_argument("--conf", type=float, default=0.18)
    p.add_argument("--final-conf", type=float, default=0.25)
    p.add_argument("--wbf-iou", type=float, default=0.50)
    p.add_argument("--no-trt", action="store_true")
    p.add_argument("--no-shared-tensor", action="store_true", help="Disable shared LetterBox tensor optimization for YOLO experts.")
    p.add_argument("--pickup-as-truck", action="store_true")
    p.add_argument("--cam-ids", type=str, default="")
    p.add_argument("--cam-slice", type=str, default="")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--top-vlm", type=int, default=2500)
    p.add_argument("--post-only", action="store_true")
    p.add_argument("--skip-post", action="store_true", help="Skip legacy WBF CPU postprocess (use when postprocess_v3_proben_sahi runs downstream).")
    p.add_argument("--force-rerun", action="store_true", help="Ignore existing local/Drive per-camera checkpoints and re-run target cameras.")
    p.add_argument("--engine-dir", type=Path, default=None, help="Local directory for TensorRT .engine cache (defaults to out-dir/trt_engines).")
    p.add_argument("--ckpt-dir", type=Path, default=None, help="Local SSD directory for resumable per-camera checkpoints.")
    p.add_argument("--drive-ckpt-dir", type=Path, default=None, help="Optional Drive dir for retry-protected checkpoint backup & resume.")
    return p.parse_args()


def _safe_copy_retry(src: Path, dst: Path, retries: int = 3) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            tmp = dst.parent / f".{dst.name}.tmp"
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
            return True
        except Exception as exc:
            if attempt + 1 >= retries:
                print(f"[WARN] Drive sync failed for {dst.name} after {retries} attempts ({exc}); continuing on local SSD.", flush=True)
            else:
                time.sleep(1.5 * (attempt + 1))
    return False


def detect_compute_profile(requested_batch: int) -> tuple[str, bool, int, int]:
    """Return (desc, use_cuda, yolo_batch, rtdetr_batch) tuned safely for 5-model VRAM headroom."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            if hasattr(torch, "set_float32_matmul_precision"):
                torch.set_float32_matmul_precision("high")
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024**3)
            name = props.name
            if requested_batch > 0:
                return f"cuda:0 ({name}, {vram_gb:.1f} GB)", True, requested_batch, min(requested_batch, 32)
            if vram_gb >= 35.0:
                return f"cuda:0 ({name}, {vram_gb:.1f} GB)", True, 224, 96
            if vram_gb >= 18.0:
                return f"cuda:0 ({name}, {vram_gb:.1f} GB)", True, 64, 32
            if vram_gb >= 10.0:
                return f"cuda:0 ({name}, {vram_gb:.1f} GB)", True, 32, 16
            return f"cuda:0 ({name}, {vram_gb:.1f} GB)", True, 16, 8
    except Exception:
        pass
    b = requested_batch if requested_batch > 0 else 8
    return "cpu", False, b, min(b, 8)


def scan_images_by_camera(images_dir: Path) -> dict[int, list[dict[str, Any]]]:
    by_cam: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for root, _, files in os.walk(images_dir):
        for fn in files:
            m = FNAME_RE.match(fn)
            if not m:
                continue
            cid = int(m.group(1))
            ts = pd.to_datetime(f"{m.group(2)}_{m.group(3)}", format="%Y%m%d_%H%M%S")
            by_cam[cid].append(
                {
                    "cam_id": cid,
                    "timestamp": ts,
                    "filename": fn,
                    "path": os.path.join(root, fn),
                }
            )
    for cid in by_cam:
        by_cam[cid].sort(key=lambda r: r["timestamp"])
    return dict(sorted(by_cam.items()))


def _is_transformer_detector(model_spec: str) -> bool:
    stem = Path(model_spec).stem.lower()
    return any(k in stem for k in ("rtdetr", "rt-detr", "dfine", "rfdetr"))


def load_or_export_detector(model_spec: str, use_cuda: bool, use_trt: bool, imgsz: int, batch: int, engine_dir: Path):
    from ultralytics import RTDETR, YOLO

    is_rtdetr = _is_transformer_detector(model_spec)
    cls = RTDETR if is_rtdetr else YOLO
    model = cls(model_spec)
    names = dict(getattr(model, "names", {}))
    p_spec = Path(model_spec)
    raw_stem = f"{p_spec.parent.name}_{p_spec.stem}" if p_spec.stem.lower() == "best" and p_spec.parent.name else p_spec.stem
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_stem)

    if use_cuda and use_trt:
        engine_dir.mkdir(parents=True, exist_ok=True)
        target_engine = engine_dir / f"{stem}_b{batch}_s{imgsz}_fp16.engine"
        if not target_engine.exists():
            print(f"[TRT] Exporting {model_spec} -> {target_engine.name} in isolated subprocess (FP16, batch={batch}, imgsz={imgsz})...", flush=True)
            t0 = time.perf_counter()
            del model
            gc.collect()
            import torch

            torch.cuda.empty_cache()
            exp_cls = "RTDETR" if is_rtdetr else "YOLO"
            exp_code = (
                f"from pathlib import Path; import shutil; from ultralytics import {exp_cls}; "
                f"m = {exp_cls}({model_spec!r}); "
                f"out = Path(str(m.export(format='engine', device=0, half=True, batch={batch}, imgsz={imgsz}, workspace=4, dynamic=False))); "
                f"dst = Path({str(target_engine)!r}); "
                f"shutil.move(str(out), str(dst)) if out.exists() and out.resolve() != dst.resolve() else None"
            )
            res_sub = subprocess.run([sys.executable, "-c", exp_code], check=False)
            if res_sub.returncode == 0 and target_engine.exists():
                print(f"[TRT] Built {target_engine.name} in {time.perf_counter() - t0:.1f}s", flush=True)
            else:
                print(f"[WARN] Subprocess TRT export failed (rc={res_sub.returncode}) for {model_spec}; falling back to PyTorch FP16.", flush=True)
                model = cls(model_spec)
        if target_engine.exists():
            if "model" in locals():
                del model
                gc.collect()
            if use_cuda:
                import torch

                torch.cuda.empty_cache()
            trt_model = cls(str(target_engine))
            if not getattr(trt_model, "names", None):
                trt_model.names = names
            return stem, trt_model, names, True, is_rtdetr
    return stem, model, names, False, is_rtdetr


def make_night_lags_view(bgr: np.ndarray) -> np.ndarray:
    """LAGS-YOLO inspired luminance-adaptive glare suppression + shadow contrast recovery."""
    clahe = getattr(_TLS, "clahe", None)
    if clahe is None:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 6))
        _TLS.clahe = clahe
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y_u8, cr, cb = cv2.split(ycrcb)
    y_eq = clahe.apply(y_u8).astype(np.float32)
    y_f = y_u8.astype(np.float32)
    # Soft-knee highlight compression above luma 185 suppresses wet-road headlight bloom
    over = np.maximum(0.0, y_f - 185.0)
    y_sup = y_f - 0.55 * over
    # Apply shadow boost ONLY on dark/mid pixels; preserve suppressed highlights
    dark_gate = np.clip((175.0 - y_f) / 105.0, 0.0, 1.0)
    y_out = np.clip((1.0 - 0.65 * dark_gate) * y_sup + (0.65 * dark_gate) * y_eq, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(cv2.merge([y_out, cr, cb]), cv2.COLOR_YCrCb2BGR)


def _letterbox_rgb_chw(bgr: np.ndarray, imgsz: int) -> tuple[np.ndarray, float, float, float]:
    """Square LetterBox resize + BGR->RGB + HWC->CHW uint8 done once per tile for all YOLO experts."""
    ch, cw = bgr.shape[:2]
    r = min(float(imgsz) / float(ch), float(imgsz) / float(cw))
    new_w = max(1, min(imgsz, int(round(cw * r))))
    new_h = max(1, min(imgsz, int(round(ch * r))))
    resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR) if (cw != new_w or ch != new_h) else bgr
    dw = 0.5 * (imgsz - new_w)
    dh = 0.5 * (imgsz - new_h)
    top = int(round(dh - 0.1))
    left = int(round(dw - 0.1))
    bottom = imgsz - new_h - top
    right = imgsz - new_w - left
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    rgb_chw = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))
    return rgb_chw, r, float(left), float(top)


_FP16_KW_CACHE: dict[bool, dict[str, Any]] = {}


def _fp16_predict_kwargs(use_cuda: bool) -> dict[str, Any]:
    """Use Ultralytics 8.4+ `quantize=16` when available to avoid deprecated `half=` warnings."""
    if use_cuda in _FP16_KW_CACHE:
        return _FP16_KW_CACHE[use_cuda]
    if not use_cuda:
        _FP16_KW_CACHE[False] = {}
        return {}
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT

        if "quantize" in DEFAULT_CFG_DICT:
            _FP16_KW_CACHE[True] = {"quantize": 16}
            return _FP16_KW_CACHE[True]
    except Exception:
        pass
    _FP16_KW_CACHE[True] = {"half": True}
    return _FP16_KW_CACHE[True]


def decode_frame_tiles(args: tuple[dict[str, Any], int, np.ndarray | None, bool, bool, int, bool, bool]):
    rec, n_tiles, roi_mask, use_adaptive, use_night_lags, imgsz, pre_lb, keep_raw = args
    bgr = cv2.imread(rec["path"], cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    h, w = bgr.shape[:2]
    raw_tiles = [("full", 0, 0, w, h, bgr)]
    mean_luma = float(bgr.mean())
    gray_luma = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    glare_ratio = float((gray_luma > 235).mean())
    ts_rec = rec.get("timestamp")
    hr = int(ts_rec.hour) if ts_rec is not None and hasattr(ts_rec, "hour") else 12
    is_dark = (hr >= 18) or (mean_luma < 90.0) or (glare_ratio > 0.04)
    lags_bgr = make_night_lags_view(bgr) if (use_night_lags and is_dark and n_tiles >= 2) else None
    if n_tiles >= 2:
        # Camera-invariant upper_half perspective tile (uses glare-suppressed LAGS view on dark/rainy frames at 0 extra tile cost)
        y1 = max(16, int(0.55 * h))
        if w > 16 and y1 > 16:
            src_far = lags_bgr if lags_bgr is not None else bgr
            raw_tiles.append(("far_mid", 0, 0, w, y1, src_far[0:y1, 0:w]))
    if lags_bgr is not None:
        raw_tiles.append(("night_lags", 0, 0, w, h, lags_bgr))
    elif (n_tiles >= 3 or use_adaptive) and roi_mask is not None:
        from physics_night_light_and_morphology import compute_hit_adaptive_groups, compute_yola_shape_change

        rm = roi_mask if roi_mask.shape[:2] == (h, w) else cv2.resize(roi_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        y_map = compute_yola_shape_change(bgr, None, roi_mask=rm)
        hit = compute_hit_adaptive_groups(y_map, [], rm)
        for tag, fx0, fy0, fx1, fy1 in hit.get("focus_crops", [])[:1]:
            if fy1 > fy0 + 16 and fx1 > fx0 + 16:
                raw_tiles.append((tag, fx0, fy0, fx1, fy1, bgr[fy0:fy1, fx0:fx1]))

    out_tiles = []
    for ttag, x0, y0, x1, y1, crop_bgr in raw_tiles:
        if pre_lb:
            lb_chw, ratio, pad_x, pad_y = _letterbox_rgb_chw(crop_bgr, imgsz)
        else:
            lb_chw, ratio, pad_x, pad_y = None, 1.0, 0.0, 0.0
        out_tiles.append((ttag, x0, y0, x1, y1, crop_bgr if keep_raw else None, lb_chw, ratio, pad_x, pad_y))
    return rec, w, h, out_tiles


def prepare_camera_tiles(
    records: list[dict[str, Any]],
    n_tiles: int,
    roi_mask: np.ndarray | None,
    use_adaptive: bool,
    use_night_lags: bool,
    pool: ThreadPoolExecutor,
    imgsz: int = 448,
    pre_lb: bool = False,
    keep_raw: bool = True,
) -> tuple[list[np.ndarray], list[np.ndarray], list[tuple[str, Any, int, int, str, int, int, int, int, float, float, float]]]:
    decoded = [
        x
        for x in pool.map(
            decode_frame_tiles,
            [(r, n_tiles, roi_mask, use_adaptive, use_night_lags, imgsz, pre_lb, keep_raw) for r in records],
        )
        if x is not None
    ]
    tile_imgs: list[np.ndarray] = []
    lb_imgs: list[np.ndarray] = []
    tile_meta: list[tuple[str, Any, int, int, str, int, int, int, int, float, float, float]] = []
    for rec, fw, fh, tiles in decoded:
        for ttag, x0, y0, x1, y1, crop_bgr, lb_chw, ratio, pad_x, pad_y in tiles:
            if crop_bgr is not None:
                tile_imgs.append(crop_bgr)
            if lb_chw is not None:
                lb_imgs.append(lb_chw)
            tile_meta.append((rec["filename"], rec["timestamp"], fw, fh, ttag, x0, y0, x1, y1, ratio, pad_x, pad_y))
    decoded.clear()
    return tile_imgs, lb_imgs, tile_meta


def _extract_chunk_rows(
    preds: list[Any],
    valid_len: int,
    start: int,
    tile_meta: list[tuple[str, Any, int, int, str, int, int, int, int, float, float, float]],
    cam_id: int,
    model_tag: str,
    id_to_name: dict[int, str],
    label_map: dict[str, str],
    from_letterbox: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    is_uvh = "uvh" in model_tag.lower()
    for offset in range(valid_len):
        res = preds[offset]
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            continue
        fname, ts, fw, fh, ttag, x0, y0, x1, y1, ratio, pad_x, pad_y = tile_meta[start + offset]
        cw, ch = x1 - x0, y1 - y0
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        clss = boxes.cls.detach().cpu().numpy().astype(int)
        names_dict = id_to_name or getattr(res, "names", {})

        for (bx1, by1, bx2, by2), sc, cid in zip(xyxy, confs, clss):
            raw_name = str(names_dict.get(int(cid), "")).strip().lower()
            canon = label_map.get(raw_name)
            if canon is None:
                continue
            if is_uvh and ttag not in ("full", "night_lags") and canon in ("bus", "truck"):
                continue

            if from_letterbox:
                lx1 = float(np.clip((bx1 - pad_x) / ratio, 0.0, cw))
                ly1 = float(np.clip((by1 - pad_y) / ratio, 0.0, ch))
                lx2 = float(np.clip((bx2 - pad_x) / ratio, 0.0, cw))
                ly2 = float(np.clip((by2 - pad_y) / ratio, 0.0, ch))
            else:
                lx1, ly1, lx2, ly2 = float(bx1), float(by1), float(bx2), float(by2)

            if ttag not in ("full", "night_lags"):
                if x0 > 0 and lx1 < 3.0:
                    continue
                if y0 > 0 and ly1 < 3.0:
                    continue
                if x1 < fw and (cw - lx2) < 3.0:
                    continue
                if y1 < fh and (ch - ly2) < 3.0:
                    continue
            gx1 = float(np.clip(lx1 + x0, 0.0, fw))
            gy1 = float(np.clip(ly1 + y0, 0.0, fh))
            gx2 = float(np.clip(lx2 + x0, 0.0, fw))
            gy2 = float(np.clip(ly2 + y0, 0.0, fh))
            if gx2 <= gx1 or gy2 <= gy1:
                continue
            rows.append(
                {
                    "cam_id": cam_id,
                    "timestamp": ts,
                    "filename": fname,
                    "img_w": fw,
                    "img_h": fh,
                    "model": model_tag,
                    "tile": ttag,
                    "raw_cls": raw_name,
                    "canon_cls": canon,
                    "conf": round(float(sc), 4),
                    "x1": round(gx1, 2),
                    "y1": round(gy1, 2),
                    "x2": round(gx2, 2),
                    "y2": round(gy2, 2),
                }
            )
    return rows


def run_camera_inference(
    cam_id: int,
    records: list[dict[str, Any]],
    loaded_models: list[tuple[str, Any, dict[int, str], bool, int, bool]],
    label_map: dict[str, str],
    n_tiles: int,
    imgsz: int,
    conf_thresh: float,
    use_cuda: bool,
    pool: ThreadPoolExecutor,
    roi_mask: np.ndarray | None = None,
    use_adaptive: bool = False,
    use_night_lags: bool = True,
    predecoded: tuple[list[np.ndarray], list[np.ndarray], list[tuple[str, Any, int, int, str, int, int, int, int, float, float, float]]] | None = None,
    shared_tensor_state: dict[str, Any] | None = None,
) -> pd.DataFrame:
    if predecoded is not None:
        tile_imgs, lb_imgs, tile_meta = predecoded
    else:
        has_shared = bool(shared_tensor_state and shared_tensor_state.get("enabled", False))
        tile_imgs, lb_imgs, tile_meta = prepare_camera_tiles(
            records, n_tiles, roi_mask, use_adaptive, use_night_lags, pool, imgsz=imgsz, pre_lb=has_shared, keep_raw=True
        )
    if not tile_meta:
        return pd.DataFrame()

    raw_rows: list[dict[str, Any]] = []
    n_total = len(tile_meta)
    state = shared_tensor_state if shared_tensor_state is not None else {"enabled": False, "runtime_batch": {}}
    use_shared = bool(state.get("enabled", False) and len(lb_imgs) == n_total)
    rt_batch_map: dict[str, int] = state.setdefault("runtime_batch", {})

    if use_cuda:
        import torch

        ctx = torch.inference_mode()
        oom_exc = torch.cuda.OutOfMemoryError
    else:
        torch = None  # type: ignore[assignment]
        ctx = nullcontext()
        oom_exc = MemoryError

    # Group non-TRT YOLO models that can share a single GPU letterboxed tensor per chunk
    shared_yolo_models = [m for m in loaded_models if use_shared and (not m[5]) and (not m[3])]
    other_models = [m for m in loaded_models if m not in shared_yolo_models]

    with ctx:
        # 1) Fast Path: 1x H2D + 1x LetterBox tensor shared across all PyTorch YOLO experts
        if shared_yolo_models:
            group_key = "__shared_yolo__"
            cur_batch = rt_batch_map.get(group_key, min(m[4] for m in shared_yolo_models))
            start = 0
            fallback_to_raw = False

            while start < n_total:
                end = min(start + cur_batch, n_total)
                valid_len = end - start
                chunk_rows: list[dict[str, Any]] = []
                gpu_tensor = None
                try:
                    batch_u8 = np.stack(lb_imgs[start:end], axis=0)
                    t_cpu = torch.from_numpy(batch_u8) if torch is not None else None
                    if use_cuda and t_cpu is not None:
                        gpu_tensor = t_cpu.pin_memory().to(0, non_blocking=True).float().div_(255.0)
                    else:
                        import torch as _t

                        gpu_tensor = _t.from_numpy(batch_u8).float().div_(255.0)

                    fp16_kw = _fp16_predict_kwargs(use_cuda)
                    for model_tag, model_obj, id_to_name, is_trt, _, _ in shared_yolo_models:
                        preds = model_obj.predict(
                            source=gpu_tensor,
                            batch=valid_len,
                            imgsz=imgsz,
                            conf=conf_thresh,
                            device=(0 if use_cuda else "cpu"),
                            verbose=False,
                            **fp16_kw,
                        )
                        chunk_rows.extend(
                            _extract_chunk_rows(preds, valid_len, start, tile_meta, cam_id, model_tag, id_to_name, label_map, from_letterbox=True)
                        )
                    raw_rows.extend(chunk_rows)
                    start = end
                except oom_exc:
                    del gpu_tensor, chunk_rows
                    if use_cuda and torch is not None:
                        torch.cuda.empty_cache()
                    if cur_batch <= 4:
                        raise
                    cur_batch = max(4, cur_batch // 2)
                    rt_batch_map[group_key] = cur_batch
                    print(f"[OOM BACKOFF] Shared YOLO batch reduced -> {cur_batch} on cam={cam_id}; retrying chunk.", flush=True)
                except Exception as exc:
                    del gpu_tensor, chunk_rows
                    print(f"[WARN] Shared tensor path hit ({exc}); safely falling back to native raw-chunk predict for YOLO experts.", flush=True)
                    state["enabled"] = False
                    fallback_to_raw = True
                    break
                finally:
                    gpu_tensor = None

            if fallback_to_raw:
                # Re-run only remaining models/tiles cleanly via standard native path
                other_models = list(shared_yolo_models) + list(other_models)
                raw_rows.clear()

        # 2) Native Path: RT-DETR, TensorRT engines, and any fallback YOLO models (with OOM auto-backoff)
        for model_tag, model_obj, id_to_name, is_trt, m_batch, _ in other_models:
            cur_batch = m_batch if is_trt else rt_batch_map.get(model_tag, m_batch)
            start = 0
            while start < n_total:
                end = min(start + cur_batch, n_total)
                chunk = tile_imgs[start:end]
                valid_len = len(chunk)
                if is_trt and valid_len < m_batch:
                    chunk = chunk + [chunk[-1]] * (m_batch - valid_len)
                fp16_kw = _fp16_predict_kwargs(use_cuda)
                try:
                    preds = model_obj.predict(
                        source=chunk,
                        batch=len(chunk),
                        imgsz=imgsz,
                        conf=conf_thresh,
                        device=(0 if use_cuda else "cpu"),
                        verbose=False,
                        **fp16_kw,
                    )
                    raw_rows.extend(
                        _extract_chunk_rows(preds, valid_len, start, tile_meta, cam_id, model_tag, id_to_name, label_map, from_letterbox=False)
                    )
                    start = end
                except oom_exc:
                    if use_cuda and torch is not None:
                        torch.cuda.empty_cache()
                    if is_trt or cur_batch <= 4:
                        raise
                    cur_batch = max(4, cur_batch // 2)
                    rt_batch_map[model_tag] = cur_batch
                    print(f"[OOM BACKOFF] {model_tag} batch reduced -> {cur_batch} on cam={cam_id}; retrying chunk.", flush=True)

    tile_imgs.clear()
    lb_imgs.clear()
    tile_meta.clear()
    return pd.DataFrame(raw_rows)


def _postprocess_one_cam_wbf(
    task: tuple[int, pd.DataFrame, dict[str, Any] | None, list[str], str, float, float],
) -> tuple[
    dict[tuple[int, pd.Timestamp], dict[str, int]],
    dict[tuple[int, pd.Timestamp], list[tuple[int, float, list[float]]]],
    dict[tuple[int, pd.Timestamp], list[tuple[int, float, list[float]]]],
]:
    cv2.setNumThreads(0)
    cid_i, cam_df, roi_info, model_names, primary_model, wbf_iou, final_conf = task
    try:
        from ensemble_boxes import weighted_boxes_fusion

        has_wbf_pkg = True
    except Exception:
        has_wbf_pkg = False

    cls_to_id = {c: i for i, c in enumerate(CANONICAL_CLASSES)}
    roi_cache: dict[tuple[int, int], np.ndarray] = {}
    frame_lookup: dict[tuple[int, pd.Timestamp], dict[str, int]] = {}
    primary_boxes: dict[tuple[int, pd.Timestamp], list[tuple[int, float, list[float]]]] = {}
    wbf_boxes: dict[tuple[int, pd.Timestamp], list[tuple[int, float, list[float]]]] = {}

    if cam_df.empty:
        return frame_lookup, primary_boxes, wbf_boxes

    cam_df = cam_df.sort_values("conf", ascending=False)
    for ts, grp in cam_df.groupby("timestamp", sort=False):
        ts_p = pd.Timestamp(ts)
        fw = int(grp["img_w"].iloc[0])
        fh = int(grp["img_h"].iloc[0])
        rk = (fw, fh)
        if rk not in roi_cache:
            roi_cache[rk] = build_roi_mask(roi_info, fw, fh)
        rmask = roi_cache[rk]

        per_model_4w: dict[str, list[tuple[int, float, list[float]]]] = defaultdict(list)
        per_model_2w: dict[str, list[tuple[int, float, list[float]]]] = defaultdict(list)
        prim_px: list[tuple[int, float, list[float]]] = []

        for m_name, m_grp in grp.groupby("model", sort=False):
            kept_4w: list[np.ndarray] = []
            kept_2w: list[np.ndarray] = []
            for row in m_grp.itertuples(index=False):
                nb = [
                    float(np.clip(row.x1 / fw, 0.0, 1.0)),
                    float(np.clip(row.y1 / fh, 0.0, 1.0)),
                    float(np.clip(row.x2 / fw, 0.0, 1.0)),
                    float(np.clip(row.y2 / fh, 0.0, 1.0)),
                ]
                arr = np.array(nb, dtype=np.float64)
                c_id = cls_to_id[row.canon_cls]
                px_b = [float(row.x1), float(row.y1), float(row.x2), float(row.y2)]
                if row.canon_cls in GROUP_2W:
                    if all(_iou_xyxy(arr, k) < 0.45 for k in kept_2w):
                        kept_2w.append(arr)
                        per_model_2w[m_name].append((c_id, float(row.conf), nb))
                        if m_name == primary_model and box_in_roi(*px_b, rmask) and float(row.conf) >= 0.25:
                            prim_px.append((c_id, float(row.conf), px_b))
                else:
                    if all(_iou_xyxy(arr, k) < 0.45 for k in kept_4w):
                        kept_4w.append(arr)
                        per_model_4w[m_name].append((c_id, float(row.conf), nb))
                        if m_name == primary_model and box_in_roi(*px_b, rmask) and float(row.conf) >= 0.25:
                            prim_px.append((c_id, float(row.conf), px_b))

        counts = {c: 0 for c in CANONICAL_CLASSES}
        wbf_px: list[tuple[int, float, list[float]]] = []
        for bucket in (per_model_4w, per_model_2w):
            boxes_list = [[x[2] for x in bucket.get(m, [])] for m in model_names]
            scores_list = [[x[1] for x in bucket.get(m, [])] for m in model_names]
            labels_list = [[x[0] for x in bucket.get(m, [])] for m in model_names]
            if not any(boxes_list):
                continue
            weights = [1.0] * len(model_names)
            if has_wbf_pkg and len(model_names) > 1:
                fb, fs, fl = weighted_boxes_fusion(
                    boxes_list, scores_list, labels_list, weights=weights, iou_thr=wbf_iou, skip_box_thr=0.05
                )
            else:
                fb, fs, fl = _fallback_wbf(boxes_list, scores_list, labels_list, weights, iou_thr=wbf_iou)

            for b, s, l in zip(fb, fs, fl):
                px_b = [float(b[0] * fw), float(b[1] * fh), float(b[2] * fw), float(b[3] * fh)]
                if not box_in_roi(*px_b, rmask):
                    continue
                c_i = int(round(l))
                wbf_px.append((c_i, float(s), px_b))
                if float(s) >= final_conf:
                    counts[CANONICAL_CLASSES[c_i]] += 1

        k = (cid_i, ts_p)
        frame_lookup[k] = counts
        primary_boxes[k] = prim_px
        wbf_boxes[k] = wbf_px

    return frame_lookup, primary_boxes, wbf_boxes


def _compute_cleanlab_scores(
    ordered_keys: list[tuple[int, pd.Timestamp]],
    primary_boxes_by_frame: dict[tuple[int, pd.Timestamp], list[tuple[int, float, list[float]]]],
    wbf_boxes_by_frame: dict[tuple[int, pd.Timestamp], list[tuple[int, float, list[float]]]],
) -> tuple[np.ndarray, np.ndarray]:
    """Run Cleanlab ObjectLab scoring when available (primary CNN vs orthogonal WBF)."""
    n = len(ordered_keys)
    q_scores = np.ones(n, dtype=np.float64)
    issue_flags = np.zeros(n, dtype=bool)
    if n == 0:
        return q_scores, issue_flags
    try:
        from cleanlab.object_detection.filter import find_label_issues
        from cleanlab.object_detection.rank import get_label_quality_scores
    except Exception:
        return q_scores, issue_flags

    labels_list: list[dict[str, Any]] = []
    preds_list: list[Any] = []
    K = len(CANONICAL_CLASSES)

    for key in ordered_keys:
        p_boxes = primary_boxes_by_frame.get(key, [])
        if p_boxes:
            b_arr = np.array([b[2] for b in p_boxes], dtype=np.float64)
            l_arr = np.array([b[0] for b in p_boxes], dtype=int)
        else:
            b_arr = np.empty((0, 4), dtype=np.float64)
            l_arr = np.empty((0,), dtype=int)
        labels_list.append({"bboxes": b_arr, "labels": l_arr, "image_name": f"{key[0]}_{key[1]}"})

        by_cls = [[] for _ in range(K)]
        for cls_i, sc, box in wbf_boxes_by_frame.get(key, []):
            by_cls[int(cls_i)].append([box[0], box[1], box[2], box[3], sc])
        per_cls_arrays = [
            np.array(by_cls[k], dtype=np.float64) if by_cls[k] else np.empty((0, 5), dtype=np.float64)
            for k in range(K)
        ]
        preds_list.append(np.array(per_cls_arrays, dtype=object))

    try:
        q_scores = get_label_quality_scores(labels_list, preds_list)
        issue_flags = find_label_issues(labels_list, preds_list)
        print(f"[CLEANLAB ObjectLab] Scored {n} frames | issues flagged={int(issue_flags.sum())} ({100.0*issue_flags.mean():.2f}%)", flush=True)
    except Exception as exc:
        print(f"[WARN] Cleanlab ObjectLab skipped ({exc}); using geometric dispute ranking.", flush=True)
    return q_scores, issue_flags


def run_cpu_postprocess(
    raw_df: pd.DataFrame,
    friend_df: pd.DataFrame,
    rois: dict[int, dict[str, Any]],
    out_dir: Path,
    wbf_iou: float,
    final_conf: float,
    top_vlm: int,
    ran_cam_ids: set[int] | None = None,
    workers: int = 8,
) -> None:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    model_names = sorted(raw_df["model"].unique().tolist()) if not raw_df.empty else []
    primary_model = next(
        (m for m in model_names if "yolo26x" in m.lower()),
        next(
            (m for m in model_names if "yolo11x" in m.lower() and "visdrone" not in m.lower() and "uvh" not in m.lower()),
            model_names[0] if model_names else "",
        ),
    )

    frame_lookup: dict[tuple[int, pd.Timestamp], dict[str, int]] = {}
    primary_boxes_by_frame: dict[tuple[int, pd.Timestamp], list[tuple[int, float, list[float]]]] = {}
    wbf_boxes_by_frame: dict[tuple[int, pd.Timestamp], list[tuple[int, float, list[float]]]] = {}

    if not raw_df.empty:
        slim_cols = ["cam_id", "timestamp", "img_w", "img_h", "model", "canon_cls", "conf", "x1", "y1", "x2", "y2"]
        tasks = [
            (int(cid), grp[slim_cols[1:]].copy(), rois.get(int(cid)), model_names, primary_model, wbf_iou, final_conf)
            for cid, grp in raw_df.groupby("cam_id", sort=False)
        ]
        safe_workers = max(1, min(int(workers), os.cpu_count() or 4, len(tasks)))
        if safe_workers <= 1 or len(tasks) <= 1:
            for t_item in tasks:
                fl, pb, wb = _postprocess_one_cam_wbf(t_item)
                frame_lookup.update(fl)
                primary_boxes_by_frame.update(pb)
                wbf_boxes_by_frame.update(wb)
        else:
            with ProcessPoolExecutor(max_workers=safe_workers, mp_context=mp.get_context("spawn")) as pool:
                for fl, pb, wb in pool.map(_postprocess_one_cam_wbf, tasks):
                    frame_lookup.update(fl)
                    primary_boxes_by_frame.update(pb)
                    wbf_boxes_by_frame.update(wb)

    f = friend_df.copy()
    f["timestamp"] = pd.to_datetime(f["timestamp"]).astype("datetime64[us]")
    ordered_keys = [(int(r.cam_id), pd.Timestamp(r.timestamp)) for r in f.itertuples(index=False)]

    # Run Cleanlab ObjectLab across covered keys
    cov_indices = [idx for idx, k in enumerate(ordered_keys) if k in frame_lookup]
    cov_keys = [ordered_keys[idx] for idx in cov_indices]
    cl_q_cov, cl_iss_cov = _compute_cleanlab_scores(cov_keys, primary_boxes_by_frame, wbf_boxes_by_frame)
    cl_q_all = np.ones(len(f), dtype=np.float64)
    cl_iss_all = np.zeros(len(f), dtype=bool)
    for pos, orig_idx in enumerate(cov_indices):
        cl_q_all[orig_idx] = float(cl_q_cov[pos])
        cl_iss_all[orig_idx] = bool(cl_iss_cov[pos])

    ver_cols = {f"ver_{c}": [] for c in CANONICAL_CLASSES}
    for k in ordered_keys:
        c_dict = frame_lookup.get(k)
        is_ran = (ran_cam_ids is None) or (k[0] in ran_cam_ids)
        for c in CANONICAL_CLASSES:
            ver_cols[f"ver_{c}"].append((0 if c_dict is None else c_dict[c]) if is_ran else np.nan)
    for c_name, vals in ver_cols.items():
        f[c_name] = vals

    covered = f["cam_id"].isin(ran_cam_ids) if ran_cam_ids is not None else pd.Series(True, index=f.index)
    f["ver_total"] = f[[f"ver_{c}" for c in CANONICAL_CLASSES]].sum(axis=1, min_count=4)
    f["ver_pcu"] = (
        1.0 * f["ver_car"] + 0.33 * f["ver_motorcycle"] + 2.5 * f["ver_bus"] + 2.5 * f["ver_truck"]
    ).round(2)

    f["diff_car"] = f["ver_car"] - f["car_count"]
    f["diff_moto"] = f["ver_motorcycle"] - f["motorcycle_count"]
    f["diff_bus"] = f["ver_bus"] - f["bus_count"]
    f["diff_truck"] = f["truck_count"] - f["ver_truck"]
    f["diff_total"] = f["ver_total"] - f["total_vehicle_count"]
    f["abs_diff_total"] = f["diff_total"].abs()

    f["cleanlab_quality_score"] = np.round(cl_q_all, 4)
    f["cleanlab_issue_flag"] = cl_iss_all
    f["missing_vehicle_flag"] = covered & (
        ((f["total_vehicle_count"] == 0) & (f["ver_total"] >= 1))
        | ((f["diff_total"] >= 2) & ((f["diff_total"] / f["ver_total"].clip(lower=1.0)) >= 0.20))
        | (f["diff_moto"] >= 2)
    )
    f["overcount_flag"] = covered & (
        ((-f["diff_total"]) >= 6) & (((-f["diff_total"]) / f["total_vehicle_count"].clip(lower=1.0)) >= 0.40)
    )
    f["truck_swap_flag"] = covered & (
        (f["diff_truck"] >= 2) & (f["truck_count"] >= 2 * f["ver_truck"].clip(lower=1.0))
    )
    f["any_verified_issue"] = covered & (
        f["missing_vehicle_flag"] | f["overcount_flag"] | f["truck_swap_flag"] | f["cleanlab_issue_flag"]
    )
    f["dispute_score"] = (
        f["abs_diff_total"].fillna(0.0)
        + 2.5 * f["diff_truck"].clip(lower=0.0).fillna(0.0)
        + 8.0 * f["missing_vehicle_flag"].astype(float)
        + 6.0 * f["overcount_flag"].astype(float)
        + 5.0 * (1.0 - f["cleanlab_quality_score"]) * covered.astype(float)
    ).round(2)

    _atomic_to_parquet(f, out_dir / "full_60029_verification_diff.parquet")

    all_issues = (
        f[f["any_verified_issue"]]
        .sort_values(["dispute_score", "abs_diff_total"], ascending=False)
        .reset_index(drop=True)
    )
    _atomic_to_csv(all_issues, out_dir / "full_60029_all_issues_list.csv")

    cam_summary = (
        f[covered]
        .groupby("cam_id", as_index=False)
        .agg(
            frames=("timestamp", "count"),
            friend_mean_tot=("total_vehicle_count", "mean"),
            ver_mean_tot=("ver_total", "mean"),
            mean_abs_diff=("abs_diff_total", "mean"),
            missing_pct=("missing_vehicle_flag", lambda s: round(100.0 * s.mean(), 2)),
            overcount_pct=("overcount_flag", lambda s: round(100.0 * s.mean(), 2)),
            truck_swap_pct=("truck_swap_flag", lambda s: round(100.0 * s.mean(), 2)),
            cleanlab_mean_q=("cleanlab_quality_score", "mean"),
            friend_truck_sum=("truck_count", "sum"),
            ver_truck_sum=("ver_truck", "sum"),
        )
        .sort_values("mean_abs_diff", ascending=False)
    )
    _atomic_to_csv(cam_summary, out_dir / "camera_verification_summary_100.csv")

    vlm_top = (
        f[covered & (f["dispute_score"] > 0)]
        .sort_values(["dispute_score", "cleanlab_quality_score"], ascending=[False, True])
        .head(top_vlm)
    )
    _atomic_to_csv(vlm_top, out_dir / "top_disputed_for_vlm.csv")

    print(
        f"[CPU POST] Covered={int(covered.sum())}/{len(f)} | issues={len(all_issues)} "
        f"(missing={int(f['missing_vehicle_flag'].sum())}, over={int(f['overcount_flag'].sum())}, "
        f"truck_swap={int(f['truck_swap_flag'].sum())}, cleanlab={int(f['cleanlab_issue_flag'].sum())}) | "
        f"Top VLM={len(vlm_top)} in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


def main() -> None:
    cv2.setNumThreads(0)
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.ckpt_dir or (args.out_dir / "checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    friend_df = pd.read_parquet(args.friend_parquet)
    rois = load_rois(args.rois)

    ran_cam_ids: set[int] | None = None
    if args.cam_ids.strip():
        ran_cam_ids = {int(x.strip()) for x in args.cam_ids.split(",") if x.strip()}

    drv_ckpt = args.drive_ckpt_dir
    if drv_ckpt is not None and drv_ckpt.exists() and (not args.force_rerun):
        restored = 0
        for p_drv in sorted(drv_ckpt.glob("cam_*_raw.parquet")):
            try:
                p_cid = int(p_drv.stem.split("_")[1])
            except Exception:
                continue
            if ran_cam_ids is not None and p_cid not in ran_cam_ids:
                continue
            dst_l = ckpt_dir / p_drv.name
            if not (dst_l.exists() and dst_l.stat().st_size > 0) and p_drv.stat().st_size > 0:
                if _safe_copy_retry(p_drv, dst_l):
                    restored += 1
        if restored:
            print(f"[RESUME] Restored {restored} per-camera checkpoints from Drive -> {ckpt_dir}", flush=True)

    if not args.post_only:
        dev_desc, use_cuda, yolo_batch, rtdetr_batch = detect_compute_profile(args.batch)
        shared_enabled = (not args.no_shared_tensor) and (args.imgsz % 32 == 0)
        print(
            f"[ENV] Device={dev_desc} | yolo_batch={yolo_batch} | rtdetr_batch={rtdetr_batch} | imgsz={args.imgsz} "
            f"| tiles={args.tiles} | TRT={not args.no_trt} | shared_lb_tensor={shared_enabled} | force_rerun={args.force_rerun}",
            flush=True,
        )

        by_cam = scan_images_by_camera(args.images_dir)
        cam_ids = sorted(by_cam.keys())
        if ran_cam_ids is not None:
            cam_ids = [c for c in cam_ids if c in ran_cam_ids]
        if args.cam_slice.strip():
            s_str, e_str = args.cam_slice.split(":")
            cam_ids = cam_ids[int(s_str) if s_str else 0 : int(e_str) if e_str else len(cam_ids)]
        ran_cam_ids = set(cam_ids)
        print(f"[DATA] Indexed {sum(len(by_cam[c]) for c in cam_ids)} images across {len(cam_ids)} cameras.", flush=True)

        label_map = dict(RAW_LABEL_MAP_DEFAULT)
        if args.pickup_as_truck:
            label_map["pickup"] = "truck"
            label_map["lcv"] = "truck"

        pending_cams = [
            (idx, cid)
            for idx, cid in enumerate(cam_ids, 1)
            if args.force_rerun or not ((ckpt_dir / f"cam_{cid}_raw.parquet").exists() and (ckpt_dir / f"cam_{cid}_raw.parquet").stat().st_size > 0)
        ]

        engine_dir = args.engine_dir or (args.out_dir / "trt_engines")
        loaded_models: list[tuple[str, Any, dict[int, str], bool, int, bool]] = []
        if pending_cams:
            for m in args.models:
                m_b = rtdetr_batch if _is_transformer_detector(m) else yolo_batch
                stem, m_obj, names, is_trt, is_rtdetr = load_or_export_detector(m, use_cuda, not args.no_trt, args.imgsz, m_b, engine_dir)
                loaded_models.append((stem, m_obj, names, is_trt, m_b, is_rtdetr))
        else:
            print("[RESUME] All target cameras already checkpointed; skipping GPU model load.", flush=True)

        shared_state: dict[str, Any] = {"enabled": shared_enabled, "runtime_batch": {}}
        t_start = time.perf_counter()

        def _submit_prefetch(p_pool: ThreadPoolExecutor, d_pool: ThreadPoolExecutor, c_id: int):
            r_inf = rois.get(c_id, {})
            r_w, r_h = r_inf.get("img_size", [352, 288])
            c_m = build_roi_mask(r_inf, int(r_w), int(r_h))
            return p_pool.submit(
                prepare_camera_tiles,
                by_cam[c_id],
                args.tiles,
                c_m,
                args.adaptive_focus,
                args.night_lags_view,
                d_pool,
                args.imgsz,
                bool(shared_state["enabled"]),
                True,
            )

        with ThreadPoolExecutor(max_workers=args.workers) as pool, ThreadPoolExecutor(max_workers=1) as prefetch_pool, ThreadPoolExecutor(max_workers=1) as drive_pool:
            next_fut = _submit_prefetch(prefetch_pool, pool, pending_cams[0][1]) if pending_cams else None
            drive_futs = []
            for pos, (idx, cid) in enumerate(pending_cams):
                recs = by_cam[cid]
                ckpt_pq = ckpt_dir / f"cam_{cid}_raw.parquet"
                t_c = time.perf_counter()
                predecoded = next_fut.result() if next_fut is not None else None
                if pos + 1 < len(pending_cams):
                    next_fut = _submit_prefetch(prefetch_pool, pool, pending_cams[pos + 1][1])
                else:
                    next_fut = None

                roi_inf = rois.get(cid, {})
                rw, rh = roi_inf.get("img_size", [352, 288])
                c_roi = build_roi_mask(roi_inf, int(rw), int(rh))
                cam_df = run_camera_inference(
                    cam_id=cid,
                    records=recs,
                    loaded_models=loaded_models,
                    label_map=label_map,
                    n_tiles=args.tiles,
                    imgsz=args.imgsz,
                    conf_thresh=args.conf,
                    use_cuda=use_cuda,
                    pool=pool,
                    roi_mask=c_roi,
                    use_adaptive=args.adaptive_focus,
                    use_night_lags=args.night_lags_view,
                    predecoded=predecoded,
                    shared_tensor_state=shared_state,
                )
                if cam_df.empty:
                    cam_df = _empty_raw_df()
                _atomic_to_parquet(cam_df, ckpt_pq)
                if drv_ckpt is not None:
                    drive_futs.append(drive_pool.submit(_safe_copy_retry, ckpt_pq, drv_ckpt / ckpt_pq.name))
                dt = time.perf_counter() - t_c
                print(
                    f"[{idx}/{len(cam_ids)}] cam={cid} ({len(recs)} imgs, {len(cam_df)} raw) "
                    f"in {dt:.1f}s ({len(recs)/max(dt,1e-3):.1f} img/s) | total={time.perf_counter()-t_start:.1f}s",
                    flush=True,
                )
                del cam_df, predecoded
                if (pos + 1) % 25 == 0:
                    gc.collect()
                    if use_cuda:
                        import torch

                        torch.cuda.empty_cache()
            for dfut in drive_futs:
                dfut.result()

        # Free GPU models before CPU multiprocessing stage to reduce RAM pressure
        loaded_models.clear()
        gc.collect()
        if use_cuda:
            import torch

            torch.cuda.empty_cache()

    part_paths = sorted(ckpt_dir.glob("cam_*_raw.parquet"))
    if ran_cam_ids is not None:
        part_paths = [p for p in part_paths if int(p.stem.split("_")[1]) in ran_cam_ids]
    raw_pq = args.out_dir / "raw_verifier_boxes_60029.parquet"
    merged_polars = False
    if part_paths and args.skip_post:
        try:
            import polars as pl
            import pyarrow.parquet as pq_meta

            non_empty_paths = [p for p in part_paths if pq_meta.read_metadata(str(p)).num_rows > 0]
            if not non_empty_paths:
                _atomic_to_parquet(_empty_raw_df(), raw_pq)
                print(f"[RAW-POLARS] All {len(part_paths)} cam checkpoints empty; wrote typed empty -> {raw_pq}", flush=True)
            else:
                tmp_pq = raw_pq.parent / f".{raw_pq.name}.tmp"
                pl.concat([pl.scan_parquet(str(p)) for p in non_empty_paths], how="vertical_relaxed").sink_parquet(str(tmp_pq))
                os.replace(tmp_pq, raw_pq)
                n_rows_pl = int(pl.scan_parquet(str(raw_pq)).select(pl.len()).collect().item())
                print(f"[RAW-POLARS] Stream-merged {len(non_empty_paths)}/{len(part_paths)} non-empty cams ({n_rows_pl:,} raw boxes) -> {raw_pq}", flush=True)
            merged_polars = True
        except Exception as exc_pl:
            print(f"[WARN] Polars streaming merge fallback ({exc_pl}); using Pandas concat.", flush=True)

    if not merged_polars:
        raw_parts = [pd.read_parquet(p) for p in part_paths]
        non_empty = [df for df in raw_parts if not df.empty]
        raw_all = pd.concat(non_empty, ignore_index=True) if non_empty else _empty_raw_df()
        _atomic_to_parquet(raw_all, raw_pq)
        print(f"[RAW] Saved {len(raw_all):,} raw boxes -> {raw_pq}", flush=True)
        if not args.skip_post:
            run_cpu_postprocess(
                raw_df=raw_all,
                friend_df=friend_df,
                rois=rois,
                out_dir=args.out_dir,
                wbf_iou=args.wbf_iou,
                final_conf=args.final_conf,
                top_vlm=args.top_vlm,
                ran_cam_ids=ran_cam_ids,
                workers=args.workers,
            )
        else:
            print("[RAW] --skip-post enabled; skipping redundant WBF CPU postprocess.", flush=True)
    else:
        print("[RAW] --skip-post enabled; skipping redundant WBF CPU postprocess.", flush=True)


if __name__ == "__main__":
    main()