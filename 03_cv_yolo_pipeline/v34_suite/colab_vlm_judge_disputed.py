"""Track A Stage 2: Surgical Qwen2.5-VL-7B offline batch verifier via vLLM on disputed frames.

Upgraded V3.4 suite edition:
  1. Runs on the 50/50 interleaved Disputed + Stratified sample (`top_disputed_for_vlm.csv`) with
     2x ROI-highlighted overlays so the VLM counts ONLY inside active road polygons.
  2. Uses vLLM with Prefix Caching (`dtype="half"` for AWQ on L4) and cleanly frees GPU VRAM
     before falling back to HuggingFace `transformers` with automatic CUDA OOM batch backoff (2 -> 1).
  3. Parallelizes ROI overlay rendering via ThreadPoolExecutor and saves atomic retry-protected
     checkpoints to Google Drive after every chunk.
  4. Tracks and reports `parse_fail_count` and `missing_img_count` transparently in the accuracy report.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from postprocess_v3_contract import load_rois


JSON_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)

SYSTEM_PROMPT = (
    "You are an expert Bangkok traffic CCTV auditor. Count ONLY active/queued vehicles INSIDE the bright "
    "green road boundary polygon. Exclude billboards, painted road arrows/crosswalks, shadows, and parked cars outside active lanes. "
    "First count by depth zone inside the green polygon: far lane zone ('far_n'), middle road ('mid_n'), near foreground ('near_n'), "
    "so far/small vehicles are not skipped. Then sum total counts using strict taxonomy: "
    "'car' includes sedans, SUVs, vans, pickup trucks, taxis, and tuk-tuks/three-wheelers; "
    "'motorcycle' is motorbikes/scooters (not bicycles); "
    "'bus' is public buses/coaches/minibuses; "
    "'truck' is heavy 6+ wheel box/flatbed/dump/semi trucks ONLY (never sedans/pickups). "
    "Respond strictly in JSON matching: "
    '{"far_n": int, "mid_n": int, "near_n": int, "car": int, "motorcycle": int, "bus": int, "truck": int, "notes": str}.'
)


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


def _atomic_write_text(text: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, dst)


def _build_vlm_row(r: Any, fn: str, parsed: dict[str, Any], raw_text: str) -> dict[str, Any]:
    vlm_tot = parsed["car"] + parsed["motorcycle"] + parsed["bus"] + parsed["truck"]
    return {
        "cam_id": int(r.cam_id),
        "timestamp": pd.Timestamp(r.timestamp),
        "filename": fn,
        "vlm_stratum": str(getattr(r, "vlm_stratum", "DISPUTED_TOP")),
        "friend_total": int(r.total_vehicle_count),
        "friend_truck": int(r.truck_count),
        "ver_total": float(getattr(r, "ver_total", np.nan)),
        "ver_truck": float(getattr(r, "ver_truck", np.nan)),
        "vlm_far_n": parsed["far_n"],
        "vlm_mid_n": parsed["mid_n"],
        "vlm_near_n": parsed["near_n"],
        "vlm_car": parsed["car"],
        "vlm_motorcycle": parsed["motorcycle"],
        "vlm_bus": parsed["bus"],
        "vlm_truck": parsed["truck"],
        "vlm_total": vlm_tot,
        "vlm_notes": parsed["notes"],
        "raw_text": raw_text.strip()[:240],
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Surgical vLLM Qwen2.5-VL verifier over disputed CCTV frames.")
    p.add_argument("--disputed-csv", type=Path, required=True)
    p.add_argument("--images-dir", type=Path, default=None, help="Directory of CCTV images (optional if --images-zip is provided).")
    p.add_argument("--images-zip", type=Path, default=None, help="Optional zip archive (reads target frames directly without unzipping 60k files).")
    p.add_argument("--rois", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--drive-sync-dir", type=Path, default=None, help="Optional Google Drive dir for real-time atomic chunk backup & resume.")
    p.add_argument("--v3-parquet", type=Path, default=None, help="Optional vehicle_counts_v3.parquet to include joint V3.5+ vs VLM metrics in report.")
    p.add_argument("--force-rerun", action="store_true", help="Ignore existing VLM results and re-run from scratch.")
    p.add_argument("--model", type=str, default="AUTO", help="AUTO selects Qwen3-VL-4B-Instruct (fallback Qwen2.5-VL-7B).")
    p.add_argument("--max-frames", type=int, default=500)
    p.add_argument("--chunk-size", type=int, default=128)
    p.add_argument("--scale", type=int, default=2)
    p.add_argument("--workers", type=int, default=8)
    return p.parse_args()


def pick_vlm_model(requested: str) -> str:
    if requested != "AUTO":
        return requested
    # Qwen3-VL-4B-Instruct (~8GB BF16) beats Qwen2.5-VL-7B on vision benchmarks at half the VRAM & 2x speed
    return "Qwen/Qwen3-VL-4B-Instruct"


def index_images(images_dir: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for root, _, files in os.walk(images_dir):
        for fn in files:
            if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                mapping[fn] = os.path.join(root, fn)
    return mapping


def render_roi_overlay_bgr_pil(bgr: np.ndarray, roi_info: dict[str, Any] | None, scale: int = 2) -> Image.Image | None:
    if bgr is None:
        return None
    h, w = bgr.shape[:2]
    tw, th = w * scale, h * scale
    up = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_CUBIC)
    if roi_info and roi_info.get("polygons_norm"):
        mask = np.zeros((th, tw), dtype=np.uint8)
        for poly in roi_info["polygons_norm"]:
            pts = np.array([[int(round(px * tw)), int(round(py * th))] for px, py in poly], dtype=np.int32)
            if len(pts) >= 3:
                cv2.fillPoly(mask, [pts], 255)
                cv2.polylines(up, [pts], True, (0, 255, 80), 2)
        outside = mask == 0
        up[outside] = (up[outside].astype(np.float32) * 0.55).astype(np.uint8)
    return Image.fromarray(cv2.cvtColor(up, cv2.COLOR_BGR2RGB))


def render_roi_overlay_pil(img_path: str, roi_info: dict[str, Any] | None, scale: int = 2) -> Image.Image | None:
    bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return render_roi_overlay_bgr_pil(bgr, roi_info, scale=scale)


def _to_nonneg_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return max(0, int(round(float(val))))
    except Exception:
        return default


def parse_vlm_json(text: str) -> dict[str, Any]:
    matches = JSON_RE.findall(text.strip())
    if not matches:
        return {"car": None, "motorcycle": None, "bus": None, "truck": None, "far_n": 0, "mid_n": 0, "near_n": 0, "notes": f"parse_fail:{text[:80]}"}
    last_err = ""
    for cand in reversed(matches):
        try:
            obj = json.loads(cand)
        except Exception as exc:
            last_err = str(exc)
            continue
        if isinstance(obj, dict) and any(k in obj for k in ("car", "motorcycle", "bus", "truck")):
            return {
                "far_n": _to_nonneg_int(obj.get("far_n", 0)),
                "mid_n": _to_nonneg_int(obj.get("mid_n", 0)),
                "near_n": _to_nonneg_int(obj.get("near_n", 0)),
                "car": _to_nonneg_int(obj.get("car", 0)),
                "motorcycle": _to_nonneg_int(obj.get("motorcycle", 0)),
                "bus": _to_nonneg_int(obj.get("bus", 0)),
                "truck": _to_nonneg_int(obj.get("truck", 0)),
                "notes": str(obj.get("notes", ""))[:160],
            }
    return {"car": None, "motorcycle": None, "bus": None, "truck": None, "far_n": 0, "mid_n": 0, "near_n": 0, "notes": f"json_err:{last_err or text[:80]}"}


def bootstrap_ci(arr: np.ndarray, n_boot: int = 500) -> tuple[float, float]:
    if len(arr) == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(42)
    means = np.array([rng.choice(arr, size=len(arr), replace=True).mean() for _ in range(n_boot)])
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _release_cuda_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass


def main() -> None:
    cv2.setNumThreads(0)
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rois = load_rois(args.rois)
    path_map = index_images(args.images_dir) if (args.images_dir is not None and args.images_dir.is_dir()) else {}
    zip_obj = None
    zip_index: dict[str, str] = {}
    zip_lock = None
    if (not path_map) and args.images_zip is not None and args.images_zip.is_file():
        import threading
        from zipfile import ZipFile

        zip_obj = ZipFile(args.images_zip, "r")
        zip_lock = threading.Lock()
        for nm in zip_obj.namelist():
            if nm.lower().endswith((".jpg", ".jpeg", ".png")):
                zip_index[Path(nm).name] = nm
        print(f"[VLM] Indexed {len(zip_index):,} images directly from zip -> {args.images_zip.name}", flush=True)

    disp = pd.read_csv(args.disputed_csv).head(args.max_frames).copy()
    disp["timestamp"] = pd.to_datetime(disp["timestamp"]).astype("datetime64[us]")

    out_pq = args.out_dir / "vlm_audit_results.parquet"
    drv_dir = args.drive_sync_dir
    if drv_dir is not None:
        drv_dir.mkdir(parents=True, exist_ok=True)
        drv_pq = drv_dir / "vlm_audit_results.parquet"
        if (not args.force_rerun) and drv_pq.exists() and drv_pq.stat().st_size > 0 and not out_pq.exists():
            if _safe_copy_retry(drv_pq, out_pq):
                print(f"[VLM RESUME] Restored existing progress from Drive -> {out_pq}", flush=True)

    def _save_progress(rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        df_prog = pd.DataFrame(rows)
        df_prog["timestamp"] = pd.to_datetime(df_prog["timestamp"]).astype("datetime64[us]")
        _atomic_to_parquet(df_prog, out_pq)
        if drv_dir is not None:
            _safe_copy_retry(out_pq, drv_dir / out_pq.name)

    done_keys: set[tuple[int, pd.Timestamp]] = set()
    existing_rows: list[dict[str, Any]] = []
    if (not args.force_rerun) and out_pq.exists() and out_pq.stat().st_size > 0:
        prev = pd.read_parquet(out_pq)
        prev["timestamp"] = pd.to_datetime(prev["timestamp"]).astype("datetime64[us]")
        existing_rows = prev.to_dict("records")
        done_keys = {(int(r["cam_id"]), pd.Timestamp(r["timestamp"])) for r in existing_rows}

    todo = [
        r
        for r in disp.itertuples(index=False)
        if (int(r.cam_id), pd.Timestamp(r.timestamp)) not in done_keys
    ]
    print(f"[VLM] Total disputed={len(disp)} | already_done={len(done_keys)} | remaining={len(todo)}", flush=True)

    parse_fail_count = 0
    missing_img_count = 0

    def _prepare_item(r: Any):
        fn = f"{int(r.cam_id)}_{pd.Timestamp(r.timestamp).strftime('%Y%m%d_%H%M%S')}.jpg"
        img_path = path_map.get(fn)
        if img_path:
            pil_im = render_roi_overlay_pil(img_path, rois.get(int(r.cam_id)), scale=args.scale)
        elif zip_obj is not None and fn in zip_index:
            with zip_lock:
                raw_b = zip_obj.read(zip_index[fn])
            bgr = cv2.imdecode(np.frombuffer(raw_b, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                return None
            pil_im = render_roi_overlay_bgr_pil(bgr, rois.get(int(r.cam_id)), scale=args.scale)
        else:
            return None
        if pil_im is None:
            return None
        return r, fn, pil_im

    if todo:
        from qwen_vl_utils import process_vision_info
        from transformers import AutoProcessor

        model_id = pick_vlm_model(args.model)
        backend = "vllm"
        llm = None
        sampling_params = None
        tf_model = None

        try:
            from vllm import LLM, SamplingParams

            print(f"[VLM] Initializing vLLM engine: {model_id}", flush=True)
            vllm_kw: dict[str, Any] = dict(
                model=model_id,
                tensor_parallel_size=1,
                max_model_len=4096,
                gpu_memory_utilization=0.85,
                enable_prefix_caching=True,
                limit_mm_per_prompt={"image": 1, "video": 0},
                mm_processor_kwargs={"max_pixels": 768 * 28 * 28, "min_pixels": 256 * 28 * 28},
            )
            if model_id.endswith("-AWQ"):
                vllm_kw["dtype"] = "half"
            try:
                llm = LLM(**vllm_kw)
            except TypeError:
                vllm_kw.pop("enable_prefix_caching", None)
                llm = LLM(**vllm_kw)
            processor = AutoProcessor.from_pretrained(model_id)
            sampling_params = SamplingParams(temperature=0.0, max_tokens=220)
        except Exception as exc:
            # Release any partially allocated vLLM CUDA memory before initializing HuggingFace fallback
            llm = None
            _release_cuda_memory()
            import torch

            backend = "transformers"
            print(f"[WARN] vLLM unavailable/failed ({exc}); falling back to HuggingFace transformers VLM.", flush=True)
            try:
                from transformers import AutoModelForImageTextToText as _VLMCls
            except ImportError:
                try:
                    from transformers import Qwen2_5_VLForConditionalGeneration as _VLMCls
                except ImportError:
                    from transformers import AutoModelForVision2Seq as _VLMCls

            if model_id.endswith("-AWQ"):
                if torch.cuda.is_available() and (torch.cuda.get_device_properties(0).total_memory / (1024**3)) >= 18.0:
                    model_id = "Qwen/Qwen3-VL-4B-Instruct"
                else:
                    model_id = "Qwen/Qwen2.5-VL-3B-Instruct"

            dtype = (
                torch.bfloat16
                if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
                else (torch.float16 if torch.cuda.is_available() else torch.float32)
            )
            size_cfg = {"shortest_edge": 256 * 28 * 28, "longest_edge": 768 * 28 * 28}

            def _load_tf_vlm(mid: str):
                try:
                    proc = AutoProcessor.from_pretrained(mid, size=size_cfg)
                except TypeError:
                    proc = AutoProcessor.from_pretrained(mid, min_pixels=256 * 28 * 28, max_pixels=768 * 28 * 28)
                if hasattr(proc, "tokenizer"):
                    proc.tokenizer.padding_side = "left"
                try:
                    mdl = _VLMCls.from_pretrained(mid, dtype=dtype, device_map="auto")
                except TypeError:
                    mdl = _VLMCls.from_pretrained(mid, torch_dtype=dtype, device_map="auto")
                mdl.eval()
                return proc, mdl

            try:
                processor, tf_model = _load_tf_vlm(model_id)
            except Exception as exc_q3:
                if model_id != "Qwen/Qwen2.5-VL-7B-Instruct":
                    print(f"[WARN] Could not load {model_id} ({exc_q3}); falling back to Qwen/Qwen2.5-VL-7B-Instruct.", flush=True)
                    model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
                    processor, tf_model = _load_tf_vlm(model_id)
                else:
                    raise
            print(f"[VLM] Loaded transformers fallback: {model_id} (dtype={dtype})", flush=True)

        t0 = time.perf_counter()
        safe_workers = max(1, min(int(args.workers), os.cpu_count() or 4))

        with ThreadPoolExecutor(max_workers=safe_workers) as img_pool:
            if backend == "vllm":
                for start in range(0, len(todo), args.chunk_size):
                    batch_rows = todo[start : start + args.chunk_size]
                    prepared = list(img_pool.map(_prepare_item, batch_rows))
                    llm_inputs = []
                    valid_meta = []
                    for item in prepared:
                        if item is None:
                            missing_img_count += 1
                            continue
                        r, fn, pil_im = item
                        msgs = [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image", "image": pil_im},
                                    {"type": "text", "text": "Count all moving/queued traffic INSIDE the green polygon. JSON only."},
                                ],
                            },
                        ]
                        prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                        img_inputs, _ = process_vision_info(msgs)
                        llm_inputs.append({"prompt": prompt, "multi_modal_data": {"image": img_inputs}})
                        valid_meta.append((r, fn))

                    if not llm_inputs:
                        continue
                    outputs = llm.generate(llm_inputs, sampling_params=sampling_params)
                    for (r, fn), out in zip(valid_meta, outputs):
                        raw_text = out.outputs[0].text
                        parsed = parse_vlm_json(raw_text)
                        if parsed["car"] is None:
                            parse_fail_count += 1
                            continue
                        existing_rows.append(_build_vlm_row(r, fn, parsed, raw_text))
                    _save_progress(existing_rows)
                    print(
                        f"[VLM] Processed {min(start + args.chunk_size, len(todo))}/{len(todo)} "
                        f"(valid={len(existing_rows)}, parse_fail={parse_fail_count}) in {time.perf_counter() - t0:.1f}s",
                        flush=True,
                    )
            else:
                import torch

                vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
                is_small_vlm = any(tok in model_id.lower() for tok in ("3b", "4b"))
                if vram_gb >= 35.0:
                    tf_batch = 16 if is_small_vlm else 8
                elif vram_gb >= 18.0:
                    tf_batch = 8 if is_small_vlm else 4
                else:
                    tf_batch = 2
                print(f"[VLM-TF] Auto micro-batch={tf_batch} (VRAM={vram_gb:.1f} GB, model={model_id})", flush=True)
                save_every = max(24, tf_batch * 2)
                oom_exc = torch.cuda.OutOfMemoryError if torch.cuda.is_available() else MemoryError
                start = 0
                since_save = 0

                while start < len(todo):
                    end = min(start + tf_batch, len(todo))
                    batch_rows = todo[start:end]
                    prepared = list(img_pool.map(_prepare_item, batch_rows))
                    texts = []
                    images = []
                    valid_meta = []
                    for item in prepared:
                        if item is None:
                            missing_img_count += 1
                            continue
                        r, fn, pil_im = item
                        msgs = [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image", "image": pil_im},
                                    {"type": "text", "text": "Count all moving/queued traffic INSIDE the green polygon. JSON only."},
                                ],
                            },
                        ]
                        texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
                        img_inputs, _ = process_vision_info(msgs)
                        images.append(img_inputs[0] if isinstance(img_inputs, list) else img_inputs)
                        valid_meta.append((r, fn))

                    if not valid_meta:
                        start = end
                        continue

                    try:
                        inputs = processor(text=texts, images=images, padding=True, return_tensors="pt").to(tf_model.device)
                        with torch.inference_mode():
                            try:
                                gen_ids = tf_model.generate(
                                    **inputs,
                                    max_new_tokens=220,
                                    do_sample=False,
                                    temperature=None,
                                    top_p=None,
                                    top_k=None,
                                )
                            except TypeError:
                                gen_ids = tf_model.generate(**inputs, max_new_tokens=220, do_sample=False)
                        trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, gen_ids)]
                        out_texts = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    except oom_exc:
                        _release_cuda_memory()
                        if tf_batch <= 1:
                            raise
                        tf_batch = max(1, tf_batch // 2)
                        print(f"[OOM BACKOFF] Transformers VLM micro-batch reduced -> {tf_batch}; retrying.", flush=True)
                        continue

                    for (r, fn), raw_text in zip(valid_meta, out_texts):
                        parsed = parse_vlm_json(raw_text)
                        if parsed["car"] is None:
                            parse_fail_count += 1
                            continue
                        existing_rows.append(_build_vlm_row(r, fn, parsed, raw_text))

                    start = end
                    since_save += len(batch_rows)
                    if since_save >= save_every or start >= len(todo):
                        _save_progress(existing_rows)
                        since_save = 0
                        print(
                            f"[VLM-TF] Processed {start}/{len(todo)} "
                            f"(valid={len(existing_rows)}, parse_fail={parse_fail_count}) in {time.perf_counter() - t0:.1f}s",
                            flush=True,
                        )

        del llm, tf_model
        _release_cuda_memory()

    print(f"[VLM STATS] parse_fail={parse_fail_count} | missing_img={missing_img_count}", flush=True)
    if not out_pq.exists() or out_pq.stat().st_size == 0:
        print("[WARN] No valid VLM JSON responses recorded; skipping summary report.", flush=True)
        return

    vlm_df = pd.read_parquet(out_pq)
    vlm_df["timestamp"] = pd.to_datetime(vlm_df["timestamp"]).astype("datetime64[us]")
    _atomic_to_csv(vlm_df, args.out_dir / "vlm_audit_results.csv")

    if not vlm_df.empty:
        f_err = np.abs(vlm_df["friend_total"] - vlm_df["vlm_total"]).to_numpy(dtype=float)
        v_valid = vlm_df["ver_total"].notna()
        v_err = np.abs(vlm_df.loc[v_valid, "ver_total"] - vlm_df.loc[v_valid, "vlm_total"]).to_numpy(dtype=float)
        by_stratum: dict[str, Any] = {}
        if "vlm_stratum" in vlm_df.columns:
            for st, grp in vlm_df.groupby("vlm_stratum"):
                fe = np.abs(grp["friend_total"] - grp["vlm_total"]).to_numpy(dtype=float)
                ve_sub = grp.loc[grp["ver_total"].notna()]
                ve = np.abs(ve_sub["ver_total"] - ve_sub["vlm_total"]).to_numpy(dtype=float)
                by_stratum[str(st)] = {
                    "n": int(len(grp)),
                    "friend_mae": round(float(fe.mean()), 3),
                    "verifier_mae": round(float(ve.mean()), 3) if len(ve) else None,
                    "verifier_within_3_pct": round(float((ve <= 3).mean() * 100.0), 2) if len(ve) else None,
                }
        report = {
            "n_vlm_verified": int(len(vlm_df)),
            "parse_fail_count": int(parse_fail_count),
            "missing_img_count": int(missing_img_count),
            "friend_vs_vlm_mae": round(float(f_err.mean()), 3),
            "friend_vs_vlm_mae_ci95": [round(x, 3) for x in bootstrap_ci(f_err)],
            "friend_within_3_pct": round(float((f_err <= 3).mean() * 100.0), 2),
            "verifier_vs_vlm_mae": round(float(v_err.mean()), 3) if len(v_err) else None,
            "verifier_vs_vlm_mae_ci95": [round(x, 3) for x in bootstrap_ci(v_err)] if len(v_err) else None,
            "verifier_within_3_pct": round(float((v_err <= 3).mean() * 100.0), 2) if len(v_err) else None,
            "friend_truck_sum": int(vlm_df["friend_truck"].sum()),
            "vlm_truck_sum": int(vlm_df["vlm_truck"].sum()),
            "by_stratum": by_stratum,
        }
        if args.v3_parquet is not None and args.v3_parquet.exists():
            v3_df = pd.read_parquet(args.v3_parquet)
            v3_df["timestamp"] = pd.to_datetime(v3_df["timestamp"]).astype("datetime64[us]")
            jm = vlm_df.merge(
                v3_df[["cam_id", "timestamp", "total_vehicle_count", "truck_count"]],
                on=["cam_id", "timestamp"],
                how="inner",
            ).dropna(subset=["total_vehicle_count", "vlm_total"])
            if not jm.empty:
                j_err = np.abs(jm["total_vehicle_count"] - jm["vlm_total"]).to_numpy(dtype=float)
                report["v35_joint_n_matched"] = int(len(jm))
                report["v35_joint_vs_vlm_mae"] = round(float(j_err.mean()), 3)
                report["v35_joint_vs_vlm_mae_ci95"] = [round(x, 3) for x in bootstrap_ci(j_err)]
                report["v35_joint_within_3_pct"] = round(float((j_err <= 3).mean() * 100.0), 2)
                report["v35_joint_truck_sum"] = int(jm["truck_count"].sum())
        _atomic_write_text(json.dumps(report, indent=2), args.out_dir / "vlm_ground_truth_accuracy_report.json")
        print("[VLM ACCURACY REPORT]", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()