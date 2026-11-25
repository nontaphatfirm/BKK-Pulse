"""Modal Cloud GPU runner for BKK-Pulse V3.4 (Track A + Track B + Joint ProbEn + VLM).

Usage on Windows / Linux (with `uv`):
  1. uv tool install modal
  2. modal setup
  3. modal volume create bkk-pulse-v34-vol
     modal volume put bkk-pulse-v34-vol bkk_pulse_colab.zip /inputs/bkk_pulse_colab.zip
     modal volume put bkk-pulse-v34-vol bkk_pulse_v3_colab_suite.zip /inputs/bkk_pulse_v3_colab_suite.zip
     modal volume put bkk-pulse-v34-vol vehicle_counts.parquet /inputs/vehicle_counts.parquet
  4. Canary (2 cams 26,136 on A100-40GB, ~3-5 min):
     modal run modal_run_v34.py --dry-run
  5. Full 100 cameras (60,029 frames on A100-40GB):
     modal run modal_run_v34.py
  6. Download results:
     modal volume get bkk-pulse-v34-vol /outputs ./modal_v34_outputs
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

import modal


APP_NAME = "bkk-pulse-v34"
VOL_NAME = "bkk-pulse-v34-vol"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("unzip", "libgl1", "libglib2.0-0")
    .uv_pip_install(
        "torch",
        "torchvision",
        "ultralytics",
        "polars",
        "numba",
        "ensemble-boxes",
        "cleanlab",
        "pyarrow",
        "pandas",
        "numpy",
        "opencv-python-headless",
        "pillow",
        "qwen-vl-utils",
        "accelerate",
        "transformers",
    )
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "PYTHONUNBUFFERED": "1"})
)


def _sync_dir(src_dir: Path, dst_dir: Path, patterns: list[str] | None = None) -> list[Path]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    if not src_dir.exists():
        return []
    copied: list[Path] = []
    seen: set[Path] = set()
    for pat in (patterns or ["*"]):
        for item in sorted(src_dir.glob(pat)):
            if item.is_file() and item not in seen:
                seen.add(item)
                target = dst_dir / item.name
                tmp = dst_dir / f".{item.name}.tmp"
                shutil.copy2(item, tmp)
                os.replace(tmp, target)
                copied.append(target)
    return copied


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=8,
    memory=32768,
    timeout=36000,
    volumes={"/vol": vol},
)
def run_bkk_pulse_v34(dry_run: bool = False, skip_vlm: bool = False, force_rerun: bool = False) -> str:
    vol_inputs = Path("/vol/inputs")
    data_zip = vol_inputs / "bkk_pulse_colab.zip"
    suite_zip = vol_inputs / "bkk_pulse_v3_colab_suite.zip"
    friend_pq = vol_inputs / "vehicle_counts.parquet"

    for req in (data_zip, suite_zip, friend_pq):
        if not req.exists():
            raise FileNotFoundError(f"Missing {req} in Modal Volume '{VOL_NAME}'! Upload via `modal volume put` first.")

    nvme_root = Path("/tmp/bkk_v3_work")
    suite_dir = nvme_root / "suite"
    data_dir = nvme_root / "data_bundle"
    local_out = nvme_root / ("outputs_canary" if dry_run else "outputs")
    vol_out = Path("/vol") / ("outputs_canary" if dry_run else "outputs")

    if suite_dir.exists():
        shutil.rmtree(suite_dir)
    suite_dir.mkdir(parents=True, exist_ok=True)
    shutil.unpack_archive(str(suite_zip), str(suite_dir))
    if not (suite_dir / "colab_fast_verify_60k.py").exists():
        nested = next(suite_dir.rglob("colab_fast_verify_60k.py"), None)
        if nested is not None:
            suite_dir = nested.parent

    data_dir.mkdir(parents=True, exist_ok=True)
    if not (data_dir / ".unpacked.ok").exists():
        print(f"[UNPACK] {data_zip} -> {data_dir} ...", flush=True)
        subprocess.run(["unzip", "-q", "-n", str(data_zip), "-d", str(data_dir)], check=True)
        (data_dir / ".unpacked.ok").write_text("ok", encoding="utf-8")

    images_dir = data_dir / "Dataset_Clean_V1" / "cctv_images"
    if not images_dir.is_dir():
        images_dir = next(p for p in (data_dir / "cctv_images", data_dir) if p.is_dir() and any(p.rglob("11_*.jpg")))
    manifest_pq = data_dir / "Dataset_Clean_V1" / "image_quality_manifest.parquet"
    bg_dir = data_dir / "data" / "median_backgrounds"
    rois_json = suite_dir / "camera_rois_fixed.json"

    os.chdir(str(suite_dir))
    local_out.mkdir(parents=True, exist_ok=True)
    vol_out.mkdir(parents=True, exist_ok=True)

    cam_ids = "26,136" if dry_run else ""
    eff_epochs = "2" if dry_run else "35"
    eff_fpc = "10" if dry_run else "60"
    eff_vlm = "8" if dry_run else "500"

    ver_local = local_out / "track_a_verify_60k"
    ver_vol = vol_out / "track_a_verify_60k"
    ver_local.mkdir(parents=True, exist_ok=True)
    ver_vol.mkdir(parents=True, exist_ok=True)

    # 1) Track A Stage 1: 5 Orthogonal Experts (Lean V3.5+: imgsz=512, conf=0.15, auto resume)
    done_a_marker = ver_vol / ".track_a_v35_done.ok"
    active_pq = ver_local / "teacher_active_boxes_60029.parquet"
    if (
        (not force_rerun)
        and done_a_marker.exists()
        and (ver_vol / "raw_verifier_boxes_60029.parquet").exists()
        and (ver_vol / "teacher_active_boxes_60029.parquet").exists()
    ):
        print("[RESUME] Track A V3.5+ already complete on Volume; syncing to local NVMe.", flush=True)
        _sync_dir(ver_vol, ver_local, ["*.parquet", "*.csv"])
        if (vol_out / "vehicle_counts_v3.parquet").exists():
            _sync_dir(vol_out, local_out, ["vehicle_counts_v3.parquet"])
    else:
        model_list = [
            str(data_dir / "models" / "yolo26x.pt"),
            str(data_dir / "models" / "dronefreak--visdrone-yolo11x" / "best.pt"),
            str(data_dir / "models" / "iisc-aim--UVH-26" / "UVH-26-MV-YOLOv11-X.pt"),
            str(data_dir / "models" / "dronefreak--bdd100k-yolo26m" / "best.pt"),
            "rtdetr-l.pt",
        ]
        cmd_a = [
            sys.executable, "-u", str(suite_dir / "colab_fast_verify_60k.py"),
            "--images-dir", str(images_dir),
            "--rois", str(rois_json),
            "--friend-parquet", str(friend_pq),
            "--out-dir", str(ver_local),
            "--ckpt-dir", str(ver_local / "checkpoints_v35"),
            "--drive-ckpt-dir", str(ver_vol / "checkpoints_v35"),
            "--models", *model_list,
            "--tiles", "3", "--imgsz", "512", "--conf", "0.15", "--batch", "0", "--night-lags-view", "--no-trt",
        ]
        if cam_ids:
            cmd_a.extend(["--cam-ids", cam_ids])
        subprocess.run(cmd_a, check=True)

        # Calibrate Teacher + Export Active Boxes Cache (Lean V3.5+ ProbEn)
        cmd_cal_t = [
            sys.executable, "-u", str(suite_dir / "postprocess_v3_proben_sahi.py"),
            "--teacher-raw", str(ver_local / "raw_verifier_boxes_60029.parquet"),
            "--rois", str(rois_json),
            "--friend-parquet", str(friend_pq),
            "--manifest", str(manifest_pq),
            "--images-dir", str(images_dir),
            "--bg-dir", str(bg_dir),
            "--out-root", str(local_out),
            "--save-active-boxes", str(active_pq),
            "--skip-sqlite",
        ]
        if cam_ids:
            cmd_cal_t.extend(["--cam-ids", cam_ids])
        subprocess.run(cmd_cal_t, check=True)
        _sync_dir(ver_local, ver_vol, ["*.parquet", "*.csv"])
        _sync_dir(local_out, vol_out, ["vehicle_counts_v3.parquet"])
        done_a_marker.write_text("ok", encoding="utf-8")
        vol.commit()

    # 2) Track B: Fast-Path Uncertainty-Aware Distillation -> Single-Pass 640px Student
    tb_local = local_out / "track_b_distill_student"
    tb_vol = vol_out / "track_b_distill_student"
    local_stu = data_dir / "models" / "yolo26m.pt"
    cmd_b = [
        sys.executable, "-u", str(suite_dir / "colab_train_distill_student.py"),
        "--stage", "all",
        "--images-dir", str(images_dir),
        "--rois", str(rois_json),
        "--raw-teacher-boxes", str(ver_local / "raw_verifier_boxes_60029.parquet"),
        "--teacher-active-boxes", str(active_pq),
        "--diff-parquet", str(ver_local / "full_60029_verification_diff.parquet"),
        "--friend-parquet", str(friend_pq),
        "--manifest", str(manifest_pq),
        "--bg-dir", str(bg_dir),
        "--work-dir", str(tb_local),
        "--drive-ckpt-dir", str(tb_vol / "checkpoints_v35"),
        "--base-model", str(local_stu) if local_stu.exists() else "yolo26m.pt",
        "--epochs", eff_epochs,
        "--frames-per-cam", eff_fpc,
        "--imgsz", "640",
        "--conf-teacher", "0.40",
        "--train-batch", "0",
        "--infer-tiles", "1",
        "--skip-contract",
        "--no-trt",
    ]
    if cam_ids:
        cmd_b.extend(["--cam-ids", cam_ids])
    if force_rerun:
        cmd_b.append("--force-rerun")
    subprocess.run(cmd_b, check=True)
    _sync_dir(tb_local, tb_vol, ["bkk_pulse_best_student.pt", "*.parquet"])
    vol.commit()

    # 3) Joint V3.4 ProbEn + SAHI + NWD + Cal-DETR + Curbside Parked Fusion
    fg_ref = local_out / "_fg_source_ref.parquet"
    if (local_out / "vehicle_counts_v3.parquet").exists():
        shutil.copy2(local_out / "vehicle_counts_v3.parquet", fg_ref)
    cmd_j = [
        sys.executable, "-u", str(suite_dir / "postprocess_v3_proben_sahi.py"),
        "--teacher-raw", str(ver_local / "raw_verifier_boxes_60029.parquet"),
        "--student-raw", str(tb_local / "student_raw_boxes_60029.parquet"),
        "--rois", str(rois_json),
        "--friend-parquet", str(friend_pq),
        "--manifest", str(manifest_pq),
        "--images-dir", str(images_dir),
        "--bg-dir", str(bg_dir),
        "--out-root", str(local_out),
        "--skip-sqlite",
    ]
    if cam_ids:
        cmd_j.extend(["--cam-ids", cam_ids])
    if fg_ref.exists():
        cmd_j.extend(["--fg-source", str(fg_ref)])
    subprocess.run(cmd_j, check=True)
    if fg_ref.exists():
        fg_ref.unlink()

    _sync_dir(local_out, vol_out, ["vehicle_counts_v3.parquet", "vehicle_counts_sample_v3.parquet", "curbside_parked_events.parquet", "full_60029_all_issues_list.csv", "v3_summary_report.json"])
    _sync_dir(ver_local, ver_vol, ["*.csv", "full_60029_verification_diff.parquet"])
    _sync_dir(tb_local / "final_v3_outputs", tb_vol / "final_v3_outputs", ["*"])
    vol.commit()

    # 4) Track A Stage 2: VLM Judge (transformers fallback built-in)
    if not skip_vlm:
        vlm_local = local_out / "track_a_vlm_judge"
        vlm_vol = vol_out / "track_a_vlm_judge"
        subprocess.run([
            sys.executable, "-u", str(suite_dir / "colab_vlm_judge_disputed.py"),
            "--disputed-csv", str(ver_local / "top_disputed_for_vlm.csv"),
            "--images-dir", str(images_dir),
            "--rois", str(rois_json),
            "--out-dir", str(vlm_local),
            "--drive-sync-dir", str(vlm_vol),
            "--model", "AUTO",
            "--max-frames", eff_vlm,
        ], check=True)
        _sync_dir(vlm_local, vlm_vol, ["*.parquet", "*.csv", "*.json"])
        vol.commit()

    return f"BKK-Pulse V3.4 completed on Modal! Outputs saved in Volume '{VOL_NAME}' -> {vol_out}"


@app.local_entrypoint()
def main(dry_run: bool = False, skip_vlm: bool = False, force_rerun: bool = False) -> None:
    msg = run_bkk_pulse_v34.remote(dry_run=dry_run, skip_vlm=skip_vlm, force_rerun=force_rerun)
    print(msg)
