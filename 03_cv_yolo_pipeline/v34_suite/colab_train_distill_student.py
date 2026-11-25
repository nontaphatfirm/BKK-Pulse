"""Track B: Cross-Resolution Teacher-Student Knowledge Distillation -> Best Student -> Full 60,029 V3 Output.

Upgraded V3.4 suite edition:
  1. (`build-dataset`): Consumes cached ProbEn active Teacher boxes (`--teacher-active-boxes`) when provided
     — or runs multi-process `fuse_and_filter_camera()` fallback — to build a leak-free stratified YOLO
     dataset (~6,000 frames, Day/18h/Night balanced, Aug 31 val split with chronological Canary fallback).
  2. (`train`): Fine-tunes ONE domain-adapted Student detector (`yolo26m.pt`, fallback `yolo11m.pt`) at
     imgsz=512 with RAM-checked caching, safe VRAM batch sizing, full `best.pt`+`last.pt` Drive resume,
     and finished-epoch (`epoch=-1`) crash protection.
  3. (`infer-all`): Runs 2-tile (`full + far_mid + night_lags`) Student inference across all target cameras
     with CUDA OOM auto-backoff and asynchronous retry-protected Google Drive checkpointing.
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
import shutil
import time
from typing import Any

import cv2
import numpy as np
import pandas as pd

from colab_fast_verify_60k import _fp16_predict_kwargs, make_night_lags_view
from postprocess_v3_contract import (
    CANONICAL_CLASSES,
    load_rois,
    process_raw_boxes_to_contract,
)
from postprocess_v3_proben_sahi import (
    FAM_COCO,
    FAM_UVH26,
    _index_images_by_cam,
    _warmup_numba,
    calibrate_boxes_vectorized,
    fuse_and_filter_camera,
)


CLS_TO_ID = {c: i for i, c in enumerate(CANONICAL_CLASSES)}
ID_TO_CLS = {i: c for i, c in enumerate(CANONICAL_CLASSES)}
STU_RAW_COLS = [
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Track B: Cross-Resolution Teacher-Student Distillation for 60,029 BMA CCTV frames.")
    p.add_argument("--stage", choices=["all", "build-dataset", "train", "infer-all"], default="all")
    p.add_argument("--images-dir", type=Path, required=True)
    p.add_argument("--rois", type=Path, required=True)
    p.add_argument("--raw-teacher-boxes", type=Path, required=True, help="raw_verifier_boxes_60029.parquet from Track A.")
    p.add_argument("--teacher-active-boxes", type=Path, default=None, help="Optional cached ProbEn active boxes from Cell 3 to skip re-fusing.")
    p.add_argument("--diff-parquet", type=Path, default=None, help="full_60029_verification_diff.parquet (optional Cleanlab quality filter).")
    p.add_argument("--friend-parquet", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--bg-dir", type=Path, default=None)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--drive-ckpt-dir", type=Path, default=None, help="Optional Google Drive directory for real-time epoch & per-camera checkpoints + auto-resume.")
    p.add_argument("--force-rerun", action="store_true", help="Ignore existing Drive checkpoints and re-run from scratch.")
    p.add_argument("--base-model", type=str, default="yolo26m.pt", help="Preferred student init (auto-falls back to yolo11m.pt if missing).")
    p.add_argument("--student-weights", type=Path, default=None, help="Existing student .pt when running infer-all only.")
    p.add_argument("--imgsz", type=int, default=512)
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--train-batch", type=int, default=0, help="0=auto (64 A100 / 32 L4 / 16 T4).")
    p.add_argument("--infer-batch", type=int, default=0)
    p.add_argument("--infer-tiles", type=int, default=2, choices=[1, 2], help="1=full only; 2=full + far_mid + night_lags (kills daytime far drop).")
    p.add_argument("--frames-per-cam", type=int, default=60)
    p.add_argument("--conf-teacher", type=float, default=0.30, help="Min ProbEn-calibrated Teacher p_fused for pseudo-label distillation.")
    p.add_argument("--conf-student", type=float, default=0.25)
    p.add_argument("--enable-physics-rescue", action="store_true", default=False, help="Keep False so Student night counts never inflate ghosts.")
    p.add_argument("--skip-contract", action="store_true", help="Skip redundant standalone contract build when Cell 5 runs Joint ProbEn.")
    p.add_argument("--cam-ids", type=str, default="", help="Optional comma-separated camera IDs for Canary testing.")
    p.add_argument("--no-trt", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    return p.parse_args()


def _parse_cam_ids(cam_ids_str: str) -> set[int] | None:
    if not cam_ids_str or not cam_ids_str.strip():
        return None
    return {int(x.strip()) for x in cam_ids_str.split(",") if x.strip()}


def _available_ram_gb() -> float:
    try:
        import psutil

        return float(psutil.virtual_memory().available) / (1024**3)
    except Exception:
        pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    kb = float(line.split()[1])
                    return kb / (1024**2)
    except Exception:
        pass
    return 12.0


def _index_images(images_dir: Path) -> dict[tuple[int, str], str]:
    by_fn: dict[tuple[int, str], str] = {}
    for root, _, files in os.walk(images_dir):
        for fn in files:
            if fn.lower().endswith(".jpg") and "_" in fn:
                try:
                    cid = int(fn.split("_", 1)[0])
                    by_fn[(cid, fn)] = os.path.join(root, fn)
                except ValueError:
                    continue
    return by_fn


def select_stratified_distill_frames(
    friend_df: pd.DataFrame,
    diff_df: pd.DataFrame | None,
    frames_per_cam: int,
) -> pd.DataFrame:
    """Select stratified frames per camera balanced over Day (06-17), Twilight (18h), Night (19-21)."""
    base = friend_df[["cam_id", "timestamp", "total_vehicle_count", "foreground_ratio"]].copy()
    base["timestamp"] = pd.to_datetime(base["timestamp"])
    base["hour"] = base["timestamp"].dt.hour
    base["date_str"] = base["timestamp"].dt.strftime("%Y-%m-%d")

    if diff_df is not None and not diff_df.empty:
        d = diff_df.copy()
        d["timestamp"] = pd.to_datetime(d["timestamp"])
        cols = [c for c in ["cam_id", "timestamp", "cleanlab_quality_score", "ver_total", "missing_vehicle_flag"] if c in d.columns]
        base = base.merge(d[cols], on=["cam_id", "timestamp"], how="left")
    if "cleanlab_quality_score" not in base.columns:
        base["cleanlab_quality_score"] = 1.0
    if "missing_vehicle_flag" not in base.columns:
        base["missing_vehicle_flag"] = False
    base["cleanlab_quality_score"] = base["cleanlab_quality_score"].fillna(0.8)
    base["missing_vehicle_flag"] = base["missing_vehicle_flag"].fillna(False).astype(bool)
    base["sample_priority"] = base["cleanlab_quality_score"] + 0.35 * base["missing_vehicle_flag"].astype(float)

    selected = []
    rng = np.random.default_rng(42)
    for cid, grp in base.groupby("cam_id", sort=True):
        grp = grp.sort_values(["sample_priority", "total_vehicle_count"], ascending=[False, False])
        day = grp[grp["hour"] <= 17]
        twi = grp[grp["hour"] == 18]
        ngt = grp[grp["hour"] >= 19]

        take_twi = min(len(twi), max(2, int(round(0.15 * frames_per_cam))))
        take_ngt = min(len(ngt), max(3, int(round(0.30 * frames_per_cam))))
        take_day = min(len(day), max(2, frames_per_cam - take_twi - take_ngt))

        picks = []
        for sub, k in ((day, take_day), (twi, take_twi), (ngt, take_ngt)):
            if k <= 0 or sub.empty:
                continue
            # Density-stratified sampling (Low/Med/High incl. 0-3 quiet/empty frames) so Student learns clean negatives
            cnt_col = "ver_total" if ("ver_total" in sub.columns and sub["ver_total"].notna().any()) else "total_vehicle_count"
            vals = sub[cnt_col].fillna(0.0).to_numpy(dtype=float)
            q33, q67 = float(np.percentile(vals, 33)), float(np.percentile(vals, 67))
            low_sub = sub[vals <= max(3.0, q33)]
            mid_sub = sub[(vals > max(3.0, q33)) & (vals <= max(q33 + 1.0, q67))]
            high_sub = sub[vals > max(q33 + 1.0, q67)]

            k_low = max(1, int(round(0.25 * k))) if (k >= 3 and not low_sub.empty) else 0
            k_high = max(1, int(round(0.45 * k))) if (not high_sub.empty) else 0
            k_mid = max(0, k - k_low - k_high)
            chosen_idx: list[int] = []
            for b_sub, kb in ((low_sub, k_low), (mid_sub, k_mid), (high_sub, k_high)):
                if kb <= 0 or b_sub.empty:
                    continue
                pool_b = b_sub.sort_values("sample_priority", ascending=False).head(min(len(b_sub), kb * 3))
                got = rng.choice(pool_b.index.to_numpy(), size=min(kb, len(pool_b)), replace=False).tolist()
                chosen_idx.extend(got)
            if len(chosen_idx) < min(k, len(sub)):
                rem = sub.loc[~sub.index.isin(chosen_idx)]
                need = min(k, len(sub)) - len(chosen_idx)
                if not rem.empty and need > 0:
                    extra = rng.choice(rem.index.to_numpy(), size=min(need, len(rem)), replace=False).tolist()
                    chosen_idx.extend(extra)
            if chosen_idx:
                picks.append(base.loc[chosen_idx])
        if picks:
            selected.append(pd.concat(picks, ignore_index=True))

    if not selected:
        raise ValueError("select_stratified_distill_frames() produced 0 frames!")
    out = pd.concat(selected, ignore_index=True).drop_duplicates(["cam_id", "timestamp"]).reset_index(drop=True)

    # Leak-free validation split on Aug 31; fallback to last 15% chronologically per camera if empty (e.g., Canary)
    out["split"] = np.where(out["date_str"] == "2026-08-31", "val", "train")
    if int((out["split"] == "val").sum()) == 0 or int((out["split"] == "train").sum()) == 0:
        out = out.sort_values(["cam_id", "timestamp"]).reset_index(drop=True)
        val_mask = np.zeros(len(out), dtype=bool)
        for _, g_idx in out.groupby("cam_id", sort=True).groups.items():
            idxs = list(g_idx)
            if len(idxs) >= 2:
                n_val = max(1, min(len(idxs) - 1, int(round(0.15 * len(idxs)))))
                val_mask[idxs[-n_val:]] = True
        if not val_mask.any() and len(out) >= 2:
            val_mask[-1] = True
        out["split"] = np.where(val_mask, "val", "train")
        print("[DISTILL DATA] Aug 31 absent in subset; used leak-free chronological tail split for val.", flush=True)

    print(
        f"[DISTILL DATA] Selected {len(out)} frames across {out['cam_id'].nunique()} cams "
        f"(train={(out['split']=='train').sum()}, val={(out['split']=='val').sum()})",
        flush=True,
    )
    return out


def _atomic_copy(src: Path, dst: Path, retries: int = 3) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            tmp = dst.parent / f".{dst.name}.tmp"
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
            return True
        except Exception as exc:
            if attempt + 1 >= retries:
                print(f"[WARN] Atomic copy failed for {dst.name} after {retries} attempts ({exc})", flush=True)
            else:
                time.sleep(1.5 * (attempt + 1))
    return False


def _atomic_to_parquet(df: pd.DataFrame, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, dst)


def _link_or_copy(src: str, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        return
    try:
        os.symlink(os.path.abspath(src), dst)
    except OSError:
        shutil.copy2(src, dst)


def _build_distill_cam_worker(task: tuple[Any, ...]) -> tuple[int, int, int]:
    """Worker for fallback parallel distillation dataset creation when cached active boxes are absent."""
    cv2.setNumThreads(0)
    (
        cid_i,
        ts_list,
        hours_list,
        roi_info,
        car_fit_df,
        model_fam_map,
        images_dir_str,
        bg_str,
        cam_fname_map,
        cam_sel_splits,
        conf_teacher,
        ds_dir_str,
        arr_ts_int,
        arr_fw,
        arr_fh,
        arr_mid,
        arr_cid,
        arr_full,
        arr_rawc,
        arr_calp,
        arr_xyxy,
    ) = task

    per_frame_boxes, det_labels, _, _, _, fw, fh = fuse_and_filter_camera(
        cid=cid_i,
        ts_list=ts_list,
        hours_arr=hours_list,
        roi_info=roi_info,
        car_fit_df=car_fit_df,
        model_fam_map=model_fam_map,
        arr_ts_int=arr_ts_int,
        arr_fw=arr_fw,
        arr_fh=arr_fh,
        arr_mid=arr_mid,
        arr_cid=arr_cid,
        arr_full=arr_full,
        arr_rawc=arr_rawc,
        arr_calp=arr_calp,
        arr_xyxy=arr_xyxy,
        images_dir_str=images_dir_str,
        bg_day_str=bg_str,
        cam_fname_map=cam_fname_map,
    )

    ds_dir = Path(ds_dir_str)
    written = 0
    total_labels = 0
    skipped = 0

    for fi, ts_int in enumerate(ts_list):
        split = cam_sel_splits.get(int(ts_int))
        if split is None:
            continue
        ts_pd = pd.Timestamp(int(ts_int), unit="us")
        fn = f"{cid_i}_{ts_pd.strftime('%Y%m%d_%H%M%S')}.jpg"
        src_img = cam_fname_map.get(fn)
        if not src_img:
            continue

        yolo_lines = []
        for (clid, bx, pf), status in zip(per_frame_boxes[fi], det_labels[fi]):
            if status != "active":
                skipped += 1
                continue
            if float(pf) < conf_teacher:
                continue
            x1n, y1n, x2n, y2n = bx[0] / fw, bx[1] / fh, bx[2] / fw, bx[3] / fh
            bw_n, bh_n = x2n - x1n, y2n - y1n
            if bw_n <= 0.005 or bh_n <= 0.005:
                continue
            cx = min(max(0.5 * (x1n + x2n), 0.0), 1.0)
            cy = min(max(0.5 * (y1n + y2n), 0.0), 1.0)
            yolo_lines.append(f"{int(clid)} {cx:.6f} {cy:.6f} {min(bw_n, 1.0):.6f} {min(bh_n, 1.0):.6f}")

        dst_img = ds_dir / "images" / split / fn
        _link_or_copy(src_img, dst_img)
        (ds_dir / "labels" / split / (Path(fn).stem + ".txt")).write_text(
            ("\n".join(yolo_lines) + "\n") if yolo_lines else "",
            encoding="utf-8",
        )
        written += 1
        total_labels += len(yolo_lines)

    return written, total_labels, skipped


def build_distillation_dataset(args: argparse.Namespace) -> Path:
    """Create YOLO format dataset from calibrated ProbEn+SAHI+NWD active-only Teacher boxes."""
    t0 = time.perf_counter()
    ds_dir = args.work_dir / "distill_yolo_ds"
    yaml_path = ds_dir / "bkk_distill.yaml"
    done_marker = ds_dir / ".build_done.ok"

    if (not args.force_rerun) and done_marker.exists() and yaml_path.exists():
        n_tr = len(list((ds_dir / "labels" / "train").glob("*.txt")))
        n_va = len(list((ds_dir / "labels" / "val").glob("*.txt")))
        if n_tr >= 1 and n_va >= 1:
            print(f"[DISTILL BUILD] Reusing existing local dataset (train={n_tr}, val={n_va}) -> {yaml_path}", flush=True)
            return yaml_path

    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (ds_dir / sub).mkdir(parents=True, exist_ok=True)

    wanted_c = _parse_cam_ids(args.cam_ids)
    friend_df = pd.read_parquet(args.friend_parquet)
    friend_df["timestamp"] = pd.to_datetime(friend_df["timestamp"]).astype("datetime64[us]")
    if wanted_c is not None:
        friend_df = friend_df[friend_df["cam_id"].isin(wanted_c)].reset_index(drop=True)

    diff_df = pd.read_parquet(args.diff_parquet) if args.diff_parquet and args.diff_parquet.exists() else None
    if diff_df is not None and wanted_c is not None:
        diff_df = diff_df[diff_df["cam_id"].isin(wanted_c)].reset_index(drop=True)

    sel_df = select_stratified_distill_frames(friend_df, diff_df, args.frames_per_cam)
    sel_df["ts_int"] = pd.to_datetime(sel_df["timestamp"]).astype("datetime64[us]").astype("int64")

    images_dir_str = str(args.images_dir)
    fname_map_by_cam = _index_images_by_cam(images_dir_str)
    written = 0
    total_labels = 0
    skipped_static_or_parked = 0

    # Fast Path: Use cached ProbEn active boxes exported directly by Cell 3 (0 redundant re-fusion)
    if args.teacher_active_boxes and args.teacher_active_boxes.exists():
        print(f"[DISTILL BUILD] Fast-path loading cached ProbEn active boxes -> {args.teacher_active_boxes}", flush=True)
        act_df = pd.read_parquet(args.teacher_active_boxes)
        if wanted_c is not None and not act_df.empty:
            act_df = act_df[act_df["cam_id"].isin(wanted_c)]
        if not act_df.empty:
            act_df = act_df[act_df["p_fused"] >= args.conf_teacher]

        boxes_by_frame: dict[tuple[int, int], list[tuple[int, float, float, float, float, int, int]]] = defaultdict(list)
        if not act_df.empty:
            for r in act_df.itertuples(index=False):
                boxes_by_frame[(int(r.cam_id), int(r.ts_int))].append(
                    (int(r.cls_id), float(r.x1), float(r.y1), float(r.x2), float(r.y2), int(r.img_w), int(r.img_h))
                )

        for r in sel_df.itertuples(index=False):
            cid_i = int(r.cam_id)
            ts_int = int(r.ts_int)
            ts_pd = pd.Timestamp(ts_int, unit="us")
            split = str(r.split)
            fn = f"{cid_i}_{ts_pd.strftime('%Y%m%d_%H%M%S')}.jpg"
            src_img = fname_map_by_cam.get(cid_i, {}).get(fn)
            if not src_img:
                continue

            yolo_lines = []
            for clid, x1, y1, x2, y2, fw, fh in boxes_by_frame.get((cid_i, ts_int), []):
                if fw <= 0 or fh <= 0:
                    continue
                x1n, y1n, x2n, y2n = x1 / fw, y1 / fh, x2 / fw, y2 / fh
                bw_n, bh_n = x2n - x1n, y2n - y1n
                if bw_n <= 0.005 or bh_n <= 0.005:
                    continue
                cx = min(max(0.5 * (x1n + x2n), 0.0), 1.0)
                cy = min(max(0.5 * (y1n + y2n), 0.0), 1.0)
                yolo_lines.append(f"{clid} {cx:.6f} {cy:.6f} {min(bw_n, 1.0):.6f} {min(bh_n, 1.0):.6f}")

            dst_img = ds_dir / "images" / split / fn
            _link_or_copy(src_img, dst_img)
            (ds_dir / "labels" / split / (Path(fn).stem + ".txt")).write_text(
                ("\n".join(yolo_lines) + "\n") if yolo_lines else "",
                encoding="utf-8",
            )
            written += 1
            total_labels += len(yolo_lines)
    else:
        # Parallel Fallback: Run ProbEn + 4-Gate Parked across selected cameras in parallel
        rois = load_rois(args.rois)
        raw_df = pd.read_parquet(args.raw_teacher_boxes)
        if wanted_c is not None and not raw_df.empty:
            raw_df = raw_df[raw_df["cam_id"].isin(wanted_c)].reset_index(drop=True)
        raw_df["timestamp"] = pd.to_datetime(raw_df["timestamp"]).astype("datetime64[us]")
        raw_df["canon_cls"] = np.where(
            raw_df["raw_cls"].astype(str).str.lower().isin(["pickup", "lcv"]),
            "car",
            raw_df["canon_cls"],
        )

        raw_cal, _, model_fam_map = calibrate_boxes_vectorized(raw_df)
        del raw_df
        raw_cal["ts_int"] = raw_cal["timestamp"].astype("int64")
        raw_cal = raw_cal.sort_values(["cam_id", "ts_int"], kind="mergesort")

        cam_slices: dict[int, tuple[int, int]] = {}
        c_arr = raw_cal["cam_id"].to_numpy(dtype=np.int64)
        if len(c_arr):
            ch = np.flatnonzero(c_arr[1:] != c_arr[:-1]) + 1
            st = np.concatenate(([0], ch))
            en = np.concatenate((ch, [len(c_arr)]))
            for s_i, e_i in zip(st, en):
                cam_slices[int(c_arr[s_i])] = (int(s_i), int(e_i))

        g_ts_int = raw_cal["ts_int"].to_numpy(dtype=np.int64)
        g_fw = raw_cal["img_w"].to_numpy(dtype=np.int32)
        g_fh = raw_cal["img_h"].to_numpy(dtype=np.int32)
        g_mid = raw_cal["model_id"].to_numpy(dtype=np.int16)
        g_fam = raw_cal["fam_id"].to_numpy(dtype=np.int8)
        g_cid = raw_cal["cls_id"].to_numpy(dtype=np.int8)
        g_full = raw_cal["is_full"].to_numpy(dtype=np.int8)
        g_rawc = raw_cal["conf"].to_numpy(dtype=np.float32)
        g_calp = raw_cal["cal_p"].to_numpy(dtype=np.float32)
        g_xyxy = raw_cal[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float32)

        all_frames = friend_df[["cam_id", "timestamp"]].drop_duplicates().sort_values(["cam_id", "timestamp"]).copy()
        all_frames["ts_int"] = all_frames["timestamp"].astype("int64")
        all_frames["hour"] = all_frames["timestamp"].dt.hour.astype(int)

        sel_by_cam: dict[int, dict[int, str]] = defaultdict(dict)
        for r in sel_df.itertuples(index=False):
            sel_by_cam[int(r.cam_id)][int(r.ts_int)] = str(r.split)

        tasks = []
        for cid, m_grp in all_frames.groupby("cam_id", sort=True):
            cid_i = int(cid)
            if cid_i not in sel_by_cam:
                continue
            sl = cam_slices.get(cid_i)
            if sl is None:
                continue
            s_i, e_i = sl
            sub_mask = (g_cid[s_i:e_i] == 0) & (np.isin(g_fam[s_i:e_i], [FAM_COCO, FAM_UVH26])) & (g_rawc[s_i:e_i] >= 0.35)
            if not sub_mask.any():
                sub_mask = (g_cid[s_i:e_i] == 0) & (g_rawc[s_i:e_i] >= 0.35)
            car_fit_df = pd.DataFrame(
                {
                    "conf": g_rawc[s_i:e_i][sub_mask],
                    "x1": g_xyxy[s_i:e_i, 0][sub_mask],
                    "y1": g_xyxy[s_i:e_i, 1][sub_mask],
                    "x2": g_xyxy[s_i:e_i, 2][sub_mask],
                    "y2": g_xyxy[s_i:e_i, 3][sub_mask],
                }
            )
            bg_path = args.bg_dir / f"{cid_i}_bg.jpg" if args.bg_dir else None
            bg_str = str(bg_path) if (bg_path and bg_path.exists()) else ""
            tasks.append(
                (
                    cid_i,
                    m_grp["ts_int"].tolist(),
                    m_grp["hour"].tolist(),
                    rois.get(cid_i, {}),
                    car_fit_df,
                    model_fam_map,
                    images_dir_str,
                    bg_str,
                    fname_map_by_cam.get(cid_i, {}),
                    sel_by_cam[cid_i],
                    float(args.conf_teacher),
                    str(ds_dir),
                    g_ts_int[s_i:e_i],
                    g_fw[s_i:e_i],
                    g_fh[s_i:e_i],
                    g_mid[s_i:e_i],
                    g_cid[s_i:e_i],
                    g_full[s_i:e_i],
                    g_rawc[s_i:e_i],
                    g_calp[s_i:e_i],
                    g_xyxy[s_i:e_i],
                )
            )

        del raw_cal
        _warmup_numba()
        safe_workers = max(1, min(int(args.workers), os.cpu_count() or 4, len(tasks)))
        if safe_workers <= 1 or len(tasks) <= 1:
            for t_item in tasks:
                w_c, l_c, s_c = _build_distill_cam_worker(t_item)
                written += w_c
                total_labels += l_c
                skipped_static_or_parked += s_c
        else:
            with ProcessPoolExecutor(max_workers=safe_workers, mp_context=mp.get_context("spawn")) as pool:
                for w_c, l_c, s_c in pool.map(_build_distill_cam_worker, tasks):
                    written += w_c
                    total_labels += l_c
                    skipped_static_or_parked += s_c

    n_tr = len(list((ds_dir / "images" / "train").glob("*")))
    n_va = len(list((ds_dir / "images" / "val").glob("*")))
    assert n_tr >= 1 and n_va >= 1, f"Invalid distillation dataset split: train={n_tr}, val={n_va}"

    yaml_path.write_text(
        f"path: {ds_dir.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: car\n"
        "  1: motorcycle\n"
        "  2: bus\n"
        "  3: truck\n",
        encoding="utf-8",
    )
    done_marker.write_text("ok", encoding="utf-8")
    print(
        f"[DISTILL BUILD] Wrote {written} frames (train={n_tr}, val={n_va}, {total_labels:,} active labels, "
        f"filtered {skipped_static_or_parked:,} static/parked) -> {yaml_path} in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return yaml_path


def train_distilled_student(args: argparse.Namespace, yaml_path: Path) -> Path:
    import torch
    from ultralytics import YOLO

    best_dst = args.work_dir / "bkk_pulse_best_student.pt"
    drv = args.drive_ckpt_dir
    if drv is not None and (not args.force_rerun):
        drv_best = drv / "bkk_pulse_best_student.pt"
        if drv_best.exists() and (drv / ".train_done.ok").exists():
            _atomic_copy(drv_best, best_dst)
            print(f"[DISTILL TRAIN] Resumed finished student weights from Drive -> {best_dst}", flush=True)
            return best_dst

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

    run_dir = args.work_dir / "student_runs"
    weights_dir = run_dir / "bkk_student" / "weights"
    local_last = weights_dir / "last.pt"
    local_best = weights_dir / "best.pt"
    resume_flag = False

    if drv is not None and (not args.force_rerun):
        drv_last = drv / "train_ckpt" / "last.pt"
        drv_best_ck = drv / "train_ckpt" / "best.pt"
        if drv_last.exists() and drv_last.stat().st_size > 0:
            _atomic_copy(drv_last, local_last)
            if drv_best_ck.exists() and drv_best_ck.stat().st_size > 0:
                _atomic_copy(drv_best_ck, local_best)
            try:
                ckpt_meta = torch.load(str(local_last), map_location="cpu", weights_only=False)
                ckpt_ep = ckpt_meta.get("epoch", 0) if isinstance(ckpt_meta, dict) else 0
            except Exception:
                ckpt_ep = 0
            if ckpt_ep == -1:
                src_fin = local_best if (local_best.exists() and local_best.stat().st_size > 0) else local_last
                _atomic_copy(src_fin, best_dst)
                _atomic_copy(best_dst, drv / "bkk_pulse_best_student.pt")
                (drv / ".train_done.ok").write_text("ok", encoding="utf-8")
                print(f"[DISTILL TRAIN] Checkpoint already finished (epoch=-1); finalized -> {best_dst}", flush=True)
                return best_dst
            drv_csv = drv / "train_ckpt" / "results.csv"
            if drv_csv.exists():
                _atomic_copy(drv_csv, run_dir / "bkk_student" / "results.csv")
            resume_flag = True
            print(f"[DISTILL TRAIN] Restored interrupted checkpoint (epoch={ckpt_ep}, best_restored={local_best.exists()}) -> resuming {local_last}", flush=True)

    n_train = len(list((yaml_path.parent / "images" / "train").glob("*")))
    train_batch = args.train_batch
    if train_batch <= 0:
        if torch.cuda.is_available():
            vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            train_batch = 64 if vram >= 35.0 else (32 if vram >= 18.0 else 16)
        else:
            train_batch = 8
    # Clamp batch size safely for small Canary datasets so DataLoader never yields 0 batches
    train_batch = max(2, min(train_batch, max(2, n_train // 2)))

    avail_ram = _available_ram_gb()
    cache_mode: str | bool = "ram" if (avail_ram >= 16.0 or n_train <= 500) else False
    safe_workers = max(1, min(int(args.workers), os.cpu_count() or 4))
    print(
        f"[DISTILL TRAIN] n_train={n_train} | epochs={args.epochs} | imgsz={args.imgsz} | batch={train_batch} "
        f"| cache={cache_mode} (avail_ram={avail_ram:.1f}GB) | workers={safe_workers}",
        flush=True,
    )

    if resume_flag and local_last.exists():
        model = YOLO(str(local_last))
    else:
        try:
            model = YOLO(args.base_model)
        except Exception:
            print(f"[WARN] Could not load {args.base_model}; falling back to yolo11m.pt", flush=True)
            model = YOLO("yolo11m.pt")

    if drv is not None:
        drv_train_ckpt = drv / "train_ckpt"
        drv_train_ckpt.mkdir(parents=True, exist_ok=True)

        def _sync_epoch_to_drive(trainer) -> None:
            total_ep = int(getattr(trainer, "epochs", args.epochs))
            ep = min(total_ep, int(getattr(trainer, "epoch", 0)) + 1)
            if (ep % 5 == 0) or (ep >= total_ep):
                s_dir = Path(trainer.save_dir)
                for rel in ("weights/last.pt", "weights/best.pt", "results.csv"):
                    src_f = s_dir / rel
                    if src_f.exists() and src_f.stat().st_size > 0:
                        _atomic_copy(src_f, drv_train_ckpt / src_f.name)
                print(f"[DRIVE CKPT] Synced epoch {ep}/{total_ep} weights -> {drv_train_ckpt}", flush=True)

        model.add_callback("on_fit_epoch_end", _sync_epoch_to_drive)

    if resume_flag:
        results = model.train(resume=True)
    else:
        results = model.train(
            data=str(yaml_path),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=train_batch,
            cache=cache_mode,
            workers=safe_workers,
            optimizer="auto",
            save_period=5,
            patience=8,
            cos_lr=True,
            lr0=0.008,
            hsv_h=0.015,
            hsv_s=0.45,
            hsv_v=0.45,
            degrees=0.0,
            perspective=0.0,
            erasing=0.10,
            scale=0.25,
            mosaic=0.6,
            close_mosaic=8,
            project=str(run_dir),
            name="bkk_student",
            exist_ok=True,
        )

    best_src = Path(results.save_dir) / "weights" / "best.pt"
    if not best_src.exists():
        best_src = Path(results.save_dir) / "weights" / "last.pt"
    _atomic_copy(best_src, best_dst)
    if drv is not None:
        _atomic_copy(best_dst, drv / "bkk_pulse_best_student.pt")
        (drv / ".train_done.ok").write_text("ok", encoding="utf-8")
    print(f"[DISTILL TRAIN] Saved best domain-adapted student -> {best_dst}", flush=True)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best_dst


def infer_all_with_student(args: argparse.Namespace, student_pt: Path) -> None:
    import torch
    from ultralytics import YOLO

    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
    batch = args.infer_batch
    if batch <= 0:
        if use_cuda:
            vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if args.infer_tiles == 1:
                batch = 256 if vram >= 35.0 else (128 if vram >= 18.0 else 48)
            else:
                batch = 128 if vram >= 35.0 else (64 if vram >= 18.0 else 32)
        else:
            batch = 8

    model = YOLO(str(student_pt))
    is_trt = False
    if use_cuda and not args.no_trt:
        eng_path = args.work_dir / f"student_b{batch}_s{args.imgsz}_fp16.engine"
        if not eng_path.exists():
            try:
                exp = model.export(format="engine", device=0, half=True, batch=batch, imgsz=args.imgsz, workspace=4, dynamic=False)
                if Path(str(exp)).exists() and Path(str(exp)).resolve() != eng_path.resolve():
                    shutil.move(str(exp), str(eng_path))
            except Exception as exc:
                print(f"[WARN] Student TensorRT export failed ({exc}); using PyTorch FP16.", flush=True)
        if eng_path.exists():
            model = YOLO(str(eng_path))
            is_trt = True

    wanted_c = _parse_cam_ids(args.cam_ids)
    raw_pq = args.work_dir / "student_raw_boxes_60029.parquet"
    drv = args.drive_ckpt_dir
    infer_ckpt_dir = args.work_dir / "infer_ckpt"
    infer_ckpt_dir.mkdir(parents=True, exist_ok=True)
    drv_infer_dir = (drv / "infer_ckpt") if drv is not None else None

    if drv_infer_dir is not None and drv_infer_dir.exists() and (not args.force_rerun):
        restored = 0
        for p_drv in sorted(drv_infer_dir.glob("cam_*_stu.parquet")):
            try:
                p_cid = int(p_drv.stem.split("_")[1])
            except Exception:
                continue
            if wanted_c is not None and p_cid not in wanted_c:
                continue
            dst_l = infer_ckpt_dir / p_drv.name
            if not (dst_l.exists() and dst_l.stat().st_size > 0) and p_drv.stat().st_size > 0:
                if _atomic_copy(p_drv, dst_l):
                    restored += 1
        if restored:
            print(f"[STUDENT INFER] Restored {restored} per-camera checkpoints from Drive.", flush=True)

    skip_gpu_infer = False
    if drv is not None and (not args.force_rerun):
        drv_raw = drv / "student_raw_boxes_60029.parquet"
        if drv_raw.exists() and (drv / ".infer_done.ok").exists():
            _atomic_copy(drv_raw, raw_pq)
            skip_gpu_infer = True
            print(f"[STUDENT INFER] Resumed finished raw boxes from Drive -> {raw_pq}", flush=True)

    if not skip_gpu_infer:
        path_map = _index_images(args.images_dir)
        by_cam: dict[int, list[tuple[tuple[int, str], str]]] = defaultdict(list)
        for k_it, p_it in sorted(path_map.items(), key=lambda x: (x[0][0], x[0][1])):
            by_cam[k_it[0]].append((k_it, p_it))
        cam_ids = sorted(by_cam.keys())
        if wanted_c is not None:
            cam_ids = [c for c in cam_ids if c in wanted_c]
        pending_cams = [
            cid
            for cid in cam_ids
            if args.force_rerun or not ((infer_ckpt_dir / f"cam_{cid}_stu.parquet").exists() and (infer_ckpt_dir / f"cam_{cid}_stu.parquet").stat().st_size > 0)
        ]
        n_target_frames = sum(len(by_cam[c]) for c in cam_ids)
        print(
            f"[STUDENT INFER] Target={n_target_frames:,} frames across {len(cam_ids)} cams | pending={len(pending_cams)} "
            f"(tiles={args.infer_tiles}, batch={batch}, imgsz={args.imgsz}, TRT={is_trt})",
            flush=True,
        )

        def _rect_letterbox_rgb_chw(bgr: np.ndarray, dst_w: int, dst_h: int) -> tuple[np.ndarray, float, float, float]:
            ch, cw = bgr.shape[:2]
            r = min(float(dst_w) / float(cw), float(dst_h) / float(ch))
            nw = max(1, min(dst_w, int(round(cw * r))))
            nh = max(1, min(dst_h, int(round(ch * r))))
            resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (cw != nw or ch != nh) else bgr
            dw = 0.5 * (dst_w - nw)
            dh = 0.5 * (dst_h - nh)
            top = int(round(dh - 0.1))
            left = int(round(dw - 0.1))
            bottom = dst_h - nh - top
            right = dst_w - nw - left
            padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
            return np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)), r, float(left), float(top)

        use_rect_tensor = bool((args.infer_tiles == 1) and (not is_trt) and (args.imgsz % 32 == 0))

        def _load(item):
            (cid, fn), p = item
            bgr = cv2.imread(p, cv2.IMREAD_COLOR)
            if bgr is None:
                return None
            fh, fw = bgr.shape[:2]
            ts = pd.to_datetime(fn.split("_", 1)[1].rsplit(".", 1)[0], format="%Y%m%d_%H%M%S")
            tiles = [("full", 0, 0, fw, fh, bgr)]
            if args.infer_tiles >= 2:
                gray_l = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                is_dark = (int(ts.hour) >= 18) or (float(bgr.mean()) < 90.0) or (float((gray_l > 235).mean()) > 0.04)
                lags_b = make_night_lags_view(bgr) if is_dark else None
                y1 = max(16, int(0.55 * fh))
                if fw > 16 and y1 > 16:
                    src_f = lags_b if lags_b is not None else bgr
                    tiles.append(("far_mid", 0, 0, fw, y1, src_f[0:y1, 0:fw]))
                if lags_b is not None:
                    tiles.append(("night_lags", 0, 0, fw, fh, lags_b))
            return cid, ts, fn, fw, fh, tiles

        def _decode_cam(d_pool: ThreadPoolExecutor, items):
            loaded = [x for x in d_pool.map(_load, items) if x is not None]
            tile_imgs: list[np.ndarray] = []
            lb_imgs: list[np.ndarray] = []
            tile_meta: list[tuple[int, pd.Timestamp, str, int, int, str, int, int, int, int, float, float, float]] = []
            rect_h = args.imgsz
            rect_w = args.imgsz
            if use_rect_tensor and loaded:
                fw0, fh0 = loaded[0][3], loaded[0][4]
                if fw0 > 0 and fh0 > 0:
                    rect_h = min(args.imgsz, max(64, int(np.ceil((fh0 / fw0) * args.imgsz / 32.0)) * 32))
            for cid, ts, fn, fw, fh, tiles in loaded:
                for ttag, x0, y0, x1, y1, crop_bgr in tiles:
                    tile_imgs.append(crop_bgr)
                    if use_rect_tensor:
                        chw, r_lb, px, py = _rect_letterbox_rgb_chw(crop_bgr, rect_w, rect_h)
                        lb_imgs.append(chw)
                        tile_meta.append((cid, ts, fn, fw, fh, ttag, x0, y0, x1, y1, r_lb, px, py))
                    else:
                        tile_meta.append((cid, ts, fn, fw, fh, ttag, x0, y0, x1, y1, 1.0, 0.0, 0.0))
            return tile_imgs, lb_imgs, tile_meta, (rect_h, rect_w)

        t0 = time.perf_counter()
        cur_batch = batch
        oom_exc = torch.cuda.OutOfMemoryError if use_cuda else MemoryError
        ctx = torch.inference_mode() if use_cuda else nullcontext()

        with (
            ThreadPoolExecutor(max_workers=args.workers) as pool,
            ThreadPoolExecutor(max_workers=1) as pre_pool,
            ThreadPoolExecutor(max_workers=1) as drive_pool,
            ctx,
        ):
            next_fut = pre_pool.submit(_decode_cam, pool, by_cam[pending_cams[0]]) if pending_cams else None
            drive_futs = []
            for pos, cid in enumerate(pending_cams):
                tile_imgs, lb_imgs, tile_meta, rect_hw = next_fut.result() if next_fut is not None else ([], [], [], (args.imgsz, args.imgsz))
                if pos + 1 < len(pending_cams):
                    next_fut = pre_pool.submit(_decode_cam, pool, by_cam[pending_cams[pos + 1]])
                else:
                    next_fut = None

                cam_rows: list[dict[str, Any]] = []
                t_s = 0
                while t_s < len(tile_imgs):
                    t_e = min(t_s + cur_batch, len(tile_imgs))
                    valid_len = t_e - t_s
                    fp16_kw = _fp16_predict_kwargs(use_cuda)
                    from_lb = False
                    gpu_t = None
                    try:
                        if use_rect_tensor and len(lb_imgs) == len(tile_imgs):
                            batch_u8 = np.stack(lb_imgs[t_s:t_e], axis=0)
                            t_cpu = torch.from_numpy(batch_u8)
                            gpu_t = (
                                t_cpu.pin_memory().to(0, non_blocking=True).float().div_(255.0)
                                if use_cuda
                                else t_cpu.float().div_(255.0)
                            )
                            preds = model.predict(
                                source=gpu_t,
                                batch=valid_len,
                                imgsz=list(rect_hw),
                                conf=args.conf_student,
                                device=(0 if use_cuda else "cpu"),
                                verbose=False,
                                **fp16_kw,
                            )
                            from_lb = True
                        else:
                            chunk = tile_imgs[t_s:t_e]
                            if is_trt and valid_len < batch:
                                chunk = chunk + [chunk[-1]] * (batch - valid_len)
                            preds = model.predict(
                                source=chunk,
                                batch=len(chunk),
                                imgsz=args.imgsz,
                                conf=args.conf_student,
                                device=(0 if use_cuda else "cpu"),
                                verbose=False,
                                **fp16_kw,
                            )
                    except oom_exc:
                        gpu_t = None
                        if use_cuda:
                            torch.cuda.empty_cache()
                        if is_trt or cur_batch <= 4:
                            raise
                        cur_batch = max(4, cur_batch // 2)
                        print(f"[OOM BACKOFF] Student infer batch reduced -> {cur_batch} on cam={cid}; retrying chunk.", flush=True)
                        continue
                    except Exception as exc_rt:
                        if use_rect_tensor:
                            gpu_t = None
                            use_rect_tensor = False
                            print(f"[WARN] Student rect-tensor path hit ({exc_rt}); falling back to native predict.", flush=True)
                            continue
                        raise
                    finally:
                        gpu_t = None

                    for offset in range(valid_len):
                        cid_m, ts, fn, fw, fh, ttag, x0, y0, x1, y1, r_lb, px, py = tile_meta[t_s + offset]
                        cw, ch = x1 - x0, y1 - y0
                        boxes = preds[offset].boxes
                        if boxes is None or len(boxes) == 0:
                            continue
                        xyxy = boxes.xyxy.detach().cpu().numpy()
                        confs = boxes.conf.detach().cpu().numpy()
                        clss = boxes.cls.detach().cpu().numpy().astype(int)
                        for (bx1, by1, bx2, by2), sc, c_id in zip(xyxy, confs, clss):
                            cname = ID_TO_CLS.get(int(c_id))
                            if cname is None:
                                continue
                            if from_lb:
                                lx1 = float(np.clip((bx1 - px) / r_lb, 0.0, cw))
                                ly1 = float(np.clip((by1 - py) / r_lb, 0.0, ch))
                                lx2 = float(np.clip((bx2 - px) / r_lb, 0.0, cw))
                                ly2 = float(np.clip((by2 - py) / r_lb, 0.0, ch))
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
                            cam_rows.append(
                                {
                                    "cam_id": cid_m,
                                    "timestamp": ts,
                                    "filename": fn,
                                    "img_w": fw,
                                    "img_h": fh,
                                    "model": "distilled_student",
                                    "tile": ttag,
                                    "raw_cls": cname,
                                    "canon_cls": cname,
                                    "conf": round(float(sc), 4),
                                    "x1": round(gx1, 2),
                                    "y1": round(gy1, 2),
                                    "x2": round(gx2, 2),
                                    "y2": round(gy2, 2),
                                }
                            )
                    t_s = t_e

                cam_df = pd.DataFrame(cam_rows) if cam_rows else pd.DataFrame(columns=STU_RAW_COLS)
                ck_dst = infer_ckpt_dir / f"cam_{cid}_stu.parquet"
                _atomic_to_parquet(cam_df, ck_dst)
                if drv_infer_dir is not None:
                    drive_futs.append(drive_pool.submit(_atomic_copy, ck_dst, drv_infer_dir / ck_dst.name))
                if (pos + 1) % 10 == 0 or (pos + 1) == len(pending_cams):
                    print(f"[STUDENT INFER] Checkpointed {pos+1}/{len(pending_cams)} pending cams in {time.perf_counter() - t0:.1f}s", flush=True)
                del cam_df, tile_imgs, lb_imgs, tile_meta
            for dfut in drive_futs:
                dfut.result()

        cam_set = set(cam_ids)
        part_paths = [p for p in sorted(infer_ckpt_dir.glob("cam_*_stu.parquet")) if int(p.stem.split("_")[1]) in cam_set]
        parts = [pd.read_parquet(p) for p in part_paths]
        non_empty = [d for d in parts if not d.empty]
        raw_df = pd.concat(non_empty, ignore_index=True) if non_empty else pd.DataFrame(columns=STU_RAW_COLS)
        _atomic_to_parquet(raw_df, raw_pq)
        if drv is not None:
            _atomic_copy(raw_pq, drv / raw_pq.name)
            (drv / ".infer_done.ok").write_text("ok", encoding="utf-8")
        dt = time.perf_counter() - t0
        print(f"[STUDENT INFER] Finished all {len(cam_ids)} cameras ({len(raw_df):,} boxes) in {dt:.1f}s", flush=True)
    else:
        raw_df = pd.read_parquet(raw_pq)

    if args.skip_contract:
        print(f"[SKIP CONTRACT] --skip-contract set; raw student boxes ready at {raw_pq}", flush=True)
        return

    rois = load_rois(args.rois)
    man_df = pd.read_parquet(args.manifest) if args.manifest and args.manifest.exists() else None
    v3_dir = args.work_dir / "final_v3_outputs"
    v3_df, _ = process_raw_boxes_to_contract(
        raw_df=raw_df,
        rois=rois,
        manifest_df=man_df,
        bg_dir=args.bg_dir,
        images_dir=args.images_dir,
        out_dir=v3_dir,
        wbf_iou=0.50,
        final_conf=args.conf_student,
        enable_physics_rescue=args.enable_physics_rescue,
    )

    friend_df = pd.read_parquet(args.friend_parquet)
    friend_df["timestamp"] = pd.to_datetime(friend_df["timestamp"]).astype("datetime64[us]")
    if wanted_c is not None:
        friend_df = friend_df[friend_df["cam_id"].isin(wanted_c)].reset_index(drop=True)
    cmp_df = friend_df.merge(v3_df, on=["cam_id", "timestamp"], suffixes=("_old", "_v3"))
    cmp_df["delta_total"] = cmp_df["total_vehicle_count_v3"] - cmp_df["total_vehicle_count_old"]
    cmp_df["delta_truck"] = cmp_df["truck_count_old"] - cmp_df["truck_count_v3"]
    cmp_df.to_csv(v3_dir / "student_vs_friend_full_diff.csv", index=False, encoding="utf-8-sig")
    print(f"[DONE] Final V3 Parquet & Comparison CSV saved in {v3_dir}", flush=True)


def main() -> None:
    cv2.setNumThreads(0)
    args = parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = args.work_dir / "distill_yolo_ds" / "bkk_distill.yaml"
    student_pt = args.student_weights or (args.work_dir / "bkk_pulse_best_student.pt")

    if args.stage in ("all", "build-dataset"):
        yaml_path = build_distillation_dataset(args)
    if args.stage in ("all", "train"):
        student_pt = train_distilled_student(args, yaml_path)
    if args.stage in ("all", "infer-all"):
        infer_all_with_student(args, student_pt)


if __name__ == "__main__":
    main()