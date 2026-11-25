"""Modal Cloud GPU/CPU runner for BKK-Pulse Lean V3.5+ (Track A + Track B + Joint ProbEn + Qwen3-VL).

Cost-optimal split architecture (100% `--detach` safe via Cloud Orchestrator):
  - `run_bkk_pulse_v35_orchestrator` (cpu=1, ~$0.01/hr): sequences all stages in the cloud so
    you can close your laptop immediately after `modal run --detach modal_run_v34.py`.
  - `stage_track_a_gpu` (A100-40GB): 5 Orthogonal Experts (`--tiles 2 --night-lags-view --imgsz 512 --conf 0.12 --skip-post`),
    with periodic `vol.commit()` every 120s + Modal Retries so preemption never loses checkpoints.
  - `stage_cpu_postprocess` (cpu=16, NO GPU): ProbEn + Containment + Truck Sanity + Auto-OSD + Two-Timescale Static + Contract.
  - `stage_track_b_gpu` (A100-40GB): Fast-Path Distill (`--conf-teacher 0.30`) -> Single-Pass Rect 640px Student (`batch=256`).
  - `stage_vlm_gpu` (A100-40GB): `Qwen3-VL-4B-Instruct` (`AUTO`, auto `tf_batch=16`, reads images directly from zip without 60k unzip).

Usage on Windows / macOS / Linux:
  1. uv tool install modal && modal setup
  2. modal volume put --force bkk-pulse-v34-vol ./bkk_pulse_v3_colab_suite.zip /inputs/bkk_pulse_v3_colab_suite.zip
  3. Canary (2 cams 26,136, ~2-4 min):
       modal run --detach modal_run_v34.py --dry-run --force-rerun
  4. Full 100 cameras (60,029 frames, ~50-75 min):
       modal run --detach modal_run_v34.py
  5. Download results:
       modal volume get bkk-pulse-v34-vol /outputs ./modal_v35_full
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading

import modal


APP_NAME = "bkk-pulse-v35"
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
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HOME": "/vol/cache/hf",
            "TORCH_HOME": "/vol/cache/torch",
            "YOLO_CONFIG_DIR": "/vol/cache/ultralytics",
            "PYTHONUNBUFFERED": "1",
        }
    )
)


class _PeriodicVolCommitter:
    """Background daemon that commits Modal Volume every N seconds during long subprocess runs."""

    def __init__(self, volume: modal.Volume, interval_sec: int = 120) -> None:
        self._vol = volume
        self._interval = max(30, int(interval_sec))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                self._vol.commit()
                print(f"[VOL] Periodic volume commit succeeded (interval={self._interval}s).", flush=True)
            except Exception as exc:
                print(f"[WARN] Periodic volume commit skipped ({exc}).", flush=True)

    def __enter__(self) -> "_PeriodicVolCommitter":
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._stop.set()
        self._thread.join(timeout=10.0)
        try:
            self._vol.commit()
        except Exception as exc:
            print(f"[WARN] Final volume commit error ({exc}).", flush=True)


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


def _ensure_cache_dirs() -> None:
    for d in ("/vol/cache/hf", "/vol/cache/torch", "/vol/cache/ultralytics", "/vol/cache/weights"):
        Path(d).mkdir(parents=True, exist_ok=True)


def _unpack_data_bundle(data_zip: Path, data_dir: Path, unpack_mode: str) -> None:
    """Fast selective unzip so Canary, Joint CPU, and VLM never waste GPU seconds unpacking 60k unused images.

    unpack_mode:
      - 'none': do not unpack anything (e.g., VLM reading straight from --images-zip)
      - 'meta_only': unpack manifest + median backgrounds only (e.g., Joint CPU passing --images-zip)
      - 'canary': unpack only cam 26, 136 images + manifest + median backgrounds + models
      - 'full': unpack entire bundle
    """
    if unpack_mode == "none":
        return
    marker = data_dir / f".unpacked_{unpack_mode}.ok"
    if marker.exists() or (data_dir / ".unpacked_full.ok").exists():
        return
    data_dir.mkdir(parents=True, exist_ok=True)

    if unpack_mode == "meta_only":
        print(f"[UNPACK-META] Extracting manifest & median backgrounds -> {data_dir} ...", flush=True)
        res = subprocess.run(
            ["unzip", "-q", "-n", str(data_zip), "*image_quality_manifest.parquet", "*median_backgrounds/*", "-d", str(data_dir)],
            check=False,
        )
        if res.returncode not in (0, 11):
            subprocess.run(["unzip", "-q", "-n", str(data_zip), "-d", str(data_dir)], check=True)
    elif unpack_mode == "canary":
        print(f"[UNPACK-CANARY] Selective unzip (cams 26,136 + meta + models) -> {data_dir} ...", flush=True)
        res = subprocess.run(
            [
                "unzip", "-q", "-n", str(data_zip),
                "*cctv_images/26/*", "*cctv_images/136/*",
                "*image_quality_manifest.parquet", "*median_backgrounds/*", "models/*",
                "-d", str(data_dir),
            ],
            check=False,
        )
        if res.returncode not in (0, 11) or not (data_dir / "Dataset_Clean_V1" / "image_quality_manifest.parquet").exists():
            print("[UNPACK-CANARY] Pattern fallback -> full unzip.", flush=True)
            subprocess.run(["unzip", "-q", "-n", str(data_zip), "-d", str(data_dir)], check=True)
    else:
        print(f"[UNPACK-FULL] {data_zip} -> {data_dir} ...", flush=True)
        subprocess.run(["unzip", "-q", "-n", str(data_zip), "-d", str(data_dir)], check=True)
    marker.write_text("ok", encoding="utf-8")


def _prepare_workspace(dry_run: bool, unpack_mode: str | None = None) -> dict[str, Path]:
    vol.reload()
    _ensure_cache_dirs()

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

    eff_mode = unpack_mode if unpack_mode is not None else ("canary" if dry_run else "full")
    _unpack_data_bundle(data_zip, data_dir, eff_mode)

    images_dir = data_dir / "Dataset_Clean_V1" / "cctv_images"
    if eff_mode in ("canary", "full") and not images_dir.is_dir():
        images_dir = next(
            (p for p in (data_dir / "cctv_images", data_dir) if p.is_dir() and any(p.rglob("26_*.jpg"))),
            images_dir,
        )
    manifest_pq = data_dir / "Dataset_Clean_V1" / "image_quality_manifest.parquet"
    bg_dir = data_dir / "data" / "median_backgrounds"
    rois_json = suite_dir / "camera_rois_fixed.json"

    os.chdir(str(suite_dir))
    local_out.mkdir(parents=True, exist_ok=True)
    vol_out.mkdir(parents=True, exist_ok=True)
    return {
        "suite_dir": suite_dir,
        "data_dir": data_dir,
        "data_zip": data_zip,
        "local_out": local_out,
        "vol_out": vol_out,
        "images_dir": images_dir,
        "manifest_pq": manifest_pq,
        "bg_dir": bg_dir,
        "rois_json": rois_json,
        "friend_pq": friend_pq,
    }


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=8,
    memory=32768,
    timeout=18000,
    retries=modal.Retries(max_retries=2, initial_delay=5.0),
    volumes={"/vol": vol},
)
def stage_track_a_gpu(dry_run: bool = False, force_rerun: bool = False) -> str:
    """GPU Stage 1: 5 Orthogonal Experts (tiles=2 daytime / 3 night, imgsz=512, conf=0.12, --skip-post)."""
    vol.reload()
    vol_out = Path("/vol") / ("outputs_canary" if dry_run else "outputs")
    ver_vol = vol_out / "track_a_verify_60k"
    done_raw_marker = ver_vol / ".track_a_v35_raw_done.ok"
    if (not force_rerun) and done_raw_marker.exists() and (ver_vol / "raw_verifier_boxes_60029.parquet").exists():
        print("[RESUME] Track A raw inference already complete on Volume; skipping GPU stage before unzip.", flush=True)
        return "track_a_resumed"

    ws = _prepare_workspace(dry_run=dry_run)
    ver_local = ws["local_out"] / "track_a_verify_60k"
    ver_local.mkdir(parents=True, exist_ok=True)
    ver_vol.mkdir(parents=True, exist_ok=True)

    if force_rerun:
        for stale in (ver_vol / "checkpoints_v35", ver_local / "checkpoints_v35"):
            if stale.exists():
                shutil.rmtree(stale)
        for stale_f in (done_raw_marker, ver_vol / ".track_a_v35_done.ok"):
            if stale_f.exists():
                stale_f.unlink()
        vol.commit()
        print("[FORCE-RERUN] Cleared stale Track A V3.5+ checkpoints on Volume.", flush=True)

    cam_ids = "26,136" if dry_run else ""
    data_dir = ws["data_dir"]
    rtdetr_cached = "/vol/cache/weights/rtdetr-l.pt"
    model_list = [
        str(data_dir / "models" / "yolo26x.pt"),
        str(data_dir / "models" / "dronefreak--visdrone-yolo11x" / "best.pt"),
        str(data_dir / "models" / "iisc-aim--UVH-26" / "UVH-26-MV-YOLOv11-X.pt"),
        str(data_dir / "models" / "dronefreak--bdd100k-yolo26m" / "best.pt"),
        rtdetr_cached,
    ]
    cmd_a = [
        sys.executable,
        "-u",
        str(ws["suite_dir"] / "colab_fast_verify_60k.py"),
        "--images-dir",
        str(ws["images_dir"]),
        "--rois",
        str(ws["rois_json"]),
        "--friend-parquet",
        str(ws["friend_pq"]),
        "--out-dir",
        str(ver_local),
        "--ckpt-dir",
        str(ver_local / "checkpoints_v35"),
        "--drive-ckpt-dir",
        str(ver_vol / "checkpoints_v35"),
        "--models",
        *model_list,
        "--tiles",
        "2",
        "--imgsz",
        "512",
        "--conf",
        "0.12",
        "--batch",
        "0",
        "--night-lags-view",
        "--skip-post",
        "--no-trt",
    ]
    if cam_ids:
        cmd_a.extend(["--cam-ids", cam_ids])
    if force_rerun:
        cmd_a.append("--force-rerun")

    with _PeriodicVolCommitter(vol, interval_sec=120):
        subprocess.run(cmd_a, check=True)
        _sync_dir(ver_local, ver_vol, ["raw_verifier_boxes_60029.parquet"])
        done_raw_marker.write_text("ok", encoding="utf-8")
    return "track_a_gpu_done"


@app.function(
    image=image,
    cpu=16,
    memory=32768,
    timeout=7200,
    volumes={"/vol": vol},
)
def stage_cpu_postprocess(mode: str = "teacher", dry_run: bool = False, force_rerun: bool = False) -> str:
    """CPU-16 Stage (NO GPU billing): ProbEn + Containment + Truck Sanity + Auto-OSD + Static + Contract."""
    vol.reload()
    vol_out = Path("/vol") / ("outputs_canary" if dry_run else "outputs")
    ver_vol = vol_out / "track_a_verify_60k"
    if mode == "teacher":
        done_t_marker = ver_vol / ".track_a_v35_done.ok"
        if (
            (not force_rerun)
            and done_t_marker.exists()
            and (ver_vol / "teacher_active_boxes_60029.parquet").exists()
            and (vol_out / "vehicle_counts_v3.parquet").exists()
        ):
            print("[RESUME] Teacher ProbEn calibration already complete on Volume.", flush=True)
            return "cpu_teacher_resumed"

    # In 'joint' mode we reuse foreground_ratio via --fg-source and read micro-static patches straight from --images-zip!
    ws = _prepare_workspace(dry_run=dry_run, unpack_mode=("meta_only" if mode == "joint" else None))
    ver_local = ws["local_out"] / "track_a_verify_60k"
    tb_local = ws["local_out"] / "track_b_distill_student"
    tb_vol = ws["vol_out"] / "track_b_distill_student"
    ver_local.mkdir(parents=True, exist_ok=True)
    tb_local.mkdir(parents=True, exist_ok=True)

    cam_ids = "26,136" if dry_run else ""

    if mode == "teacher":
        _sync_dir(ver_vol, ver_local, ["raw_verifier_boxes_60029.parquet"])
        active_pq = ver_local / "teacher_active_boxes_60029.parquet"
        cmd_cal = [
            sys.executable,
            "-u",
            str(ws["suite_dir"] / "postprocess_v3_proben_sahi.py"),
            "--teacher-raw",
            str(ver_local / "raw_verifier_boxes_60029.parquet"),
            "--rois",
            str(ws["rois_json"]),
            "--friend-parquet",
            str(ws["friend_pq"]),
            "--manifest",
            str(ws["manifest_pq"]),
            "--images-dir",
            str(ws["images_dir"]),
            "--bg-dir",
            str(ws["bg_dir"]),
            "--out-root",
            str(ws["local_out"]),
            "--save-active-boxes",
            str(active_pq),
            "--workers",
            "16",
            "--skip-sqlite",
        ]
        if cam_ids:
            cmd_cal.extend(["--cam-ids", cam_ids])
        subprocess.run(cmd_cal, check=True)
        _sync_dir(ver_local, ver_vol, ["teacher_active_boxes_60029.parquet", "full_60029_verification_diff.parquet", "*.csv"])
        _sync_dir(ws["local_out"], ws["vol_out"], ["vehicle_counts_v3.parquet"])
        (ver_vol / ".track_a_v35_done.ok").write_text("ok", encoding="utf-8")
        vol.commit()
        return "cpu_teacher_done"

    # mode == "joint"
    _sync_dir(ver_vol, ver_local, ["raw_verifier_boxes_60029.parquet", "full_60029_verification_diff.parquet"])
    _sync_dir(tb_vol, tb_local, ["student_raw_boxes_60029.parquet"])
    fg_ref = ws["local_out"] / "_fg_source_ref.parquet"
    if (ws["vol_out"] / "vehicle_counts_v3.parquet").exists():
        shutil.copy2(ws["vol_out"] / "vehicle_counts_v3.parquet", fg_ref)

    active_joint_pq = ws["local_out"] / "teacher_active_boxes_60029.parquet"
    cmd_j = [
        sys.executable,
        "-u",
        str(ws["suite_dir"] / "postprocess_v3_proben_sahi.py"),
        "--teacher-raw",
        str(ver_local / "raw_verifier_boxes_60029.parquet"),
        "--student-raw",
        str(tb_local / "student_raw_boxes_60029.parquet"),
        "--rois",
        str(ws["rois_json"]),
        "--friend-parquet",
        str(ws["friend_pq"]),
        "--manifest",
        str(ws["manifest_pq"]),
        "--images-zip",
        str(ws["data_zip"]),
        "--bg-dir",
        str(ws["bg_dir"]),
        "--out-root",
        str(ws["local_out"]),
        "--save-active-boxes",
        str(active_joint_pq),
        "--workers",
        "16",
        "--skip-sqlite",
    ]
    if cam_ids:
        cmd_j.extend(["--cam-ids", cam_ids])
    if fg_ref.exists():
        cmd_j.extend(["--fg-source", str(fg_ref)])
    subprocess.run(cmd_j, check=True)
    if fg_ref.exists():
        fg_ref.unlink()

    _sync_dir(
        ws["local_out"],
        ws["vol_out"],
        [
            "vehicle_counts_v3.parquet",
            "vehicle_counts_sample_v3.parquet",
            "curbside_parked_events.parquet",
            "teacher_active_boxes_60029.parquet",
            "full_60029_all_issues_list.csv",
            "v3_summary_report.json",
        ],
    )
    _sync_dir(ver_local, ver_vol, ["*.csv", "full_60029_verification_diff.parquet"])
    _sync_dir(tb_local / "final_v3_outputs", tb_vol / "final_v3_outputs", ["*"])
    vol.commit()
    return "cpu_joint_done"


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=8,
    memory=32768,
    timeout=18000,
    retries=modal.Retries(max_retries=2, initial_delay=5.0),
    volumes={"/vol": vol},
)
def stage_track_b_gpu(dry_run: bool = False, force_rerun: bool = False) -> str:
    """GPU Stage 2: Fast-Path Active Distillation (--conf-teacher 0.30) -> Single-Pass Rect 640px Student."""
    vol.reload()
    vol_out = Path("/vol") / ("outputs_canary" if dry_run else "outputs")
    tb_vol = vol_out / "track_b_distill_student"
    if (
        (not force_rerun)
        and (tb_vol / "checkpoints_v35" / ".infer_done.ok").exists()
        and (tb_vol / "student_raw_boxes_60029.parquet").exists()
    ):
        print("[RESUME] Track B Student train+infer already complete on Volume; skipping GPU stage before unzip.", flush=True)
        return "track_b_resumed"

    ws = _prepare_workspace(dry_run=dry_run)
    ver_local = ws["local_out"] / "track_a_verify_60k"
    ver_vol = ws["vol_out"] / "track_a_verify_60k"
    tb_local = ws["local_out"] / "track_b_distill_student"
    ver_local.mkdir(parents=True, exist_ok=True)
    tb_local.mkdir(parents=True, exist_ok=True)
    tb_vol.mkdir(parents=True, exist_ok=True)

    if force_rerun:
        stale_tb = tb_vol / "checkpoints_v35"
        if stale_tb.exists():
            shutil.rmtree(stale_tb)
        for stale_f in (tb_vol / "student_raw_boxes_60029.parquet", tb_vol / "bkk_pulse_best_student.pt"):
            if stale_f.exists():
                stale_f.unlink()
        vol.commit()
        print("[FORCE-RERUN] Cleared stale Track B V3.5+ checkpoints & outputs on Volume.", flush=True)

    _sync_dir(ver_vol, ver_local, ["raw_verifier_boxes_60029.parquet", "teacher_active_boxes_60029.parquet", "full_60029_verification_diff.parquet"])

    cam_ids = "26,136" if dry_run else ""
    eff_epochs = "2" if dry_run else "35"
    eff_fpc = "10" if dry_run else "60"
    local_stu = ws["data_dir"] / "models" / "yolo26m.pt"
    base_stu = str(local_stu) if local_stu.exists() else "/vol/cache/weights/yolo26m.pt"

    cmd_b = [
        sys.executable,
        "-u",
        str(ws["suite_dir"] / "colab_train_distill_student.py"),
        "--stage",
        "all",
        "--images-dir",
        str(ws["images_dir"]),
        "--rois",
        str(ws["rois_json"]),
        "--raw-teacher-boxes",
        str(ver_local / "raw_verifier_boxes_60029.parquet"),
        "--teacher-active-boxes",
        str(ver_local / "teacher_active_boxes_60029.parquet"),
        "--diff-parquet",
        str(ver_local / "full_60029_verification_diff.parquet"),
        "--friend-parquet",
        str(ws["friend_pq"]),
        "--manifest",
        str(ws["manifest_pq"]),
        "--bg-dir",
        str(ws["bg_dir"]),
        "--work-dir",
        str(tb_local),
        "--drive-ckpt-dir",
        str(tb_vol / "checkpoints_v35"),
        "--base-model",
        base_stu,
        "--epochs",
        eff_epochs,
        "--frames-per-cam",
        eff_fpc,
        "--imgsz",
        "640",
        "--conf-teacher",
        "0.30",
        "--train-batch",
        "0",
        "--infer-tiles",
        "1",
        "--skip-contract",
        "--no-trt",
    ]
    if cam_ids:
        cmd_b.extend(["--cam-ids", cam_ids])
    if force_rerun:
        cmd_b.append("--force-rerun")

    with _PeriodicVolCommitter(vol, interval_sec=120):
        subprocess.run(cmd_b, check=True)
        _sync_dir(tb_local, tb_vol, ["bkk_pulse_best_student.pt", "student_raw_boxes_60029.parquet"])
    return "track_b_gpu_done"


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=8,
    memory=32768,
    timeout=10800,
    retries=modal.Retries(max_retries=2, initial_delay=5.0),
    volumes={"/vol": vol},
)
def stage_vlm_gpu(dry_run: bool = False, force_rerun: bool = False) -> str:
    """GPU Stage 3: Qwen3-VL-4B-Instruct (AUTO, auto tf_batch=16, reads straight from --images-zip without 60k unzip)."""
    ws = _prepare_workspace(dry_run=dry_run, unpack_mode="none")
    ver_local = ws["local_out"] / "track_a_verify_60k"
    ver_vol = ws["vol_out"] / "track_a_verify_60k"
    vlm_local = ws["local_out"] / "track_a_vlm_judge"
    vlm_vol = ws["vol_out"] / "track_a_vlm_judge"
    ver_local.mkdir(parents=True, exist_ok=True)
    vlm_local.mkdir(parents=True, exist_ok=True)
    vlm_vol.mkdir(parents=True, exist_ok=True)

    if force_rerun:
        stale_vlm = vlm_vol / "vlm_audit_results.parquet"
        if stale_vlm.exists():
            stale_vlm.unlink()
        vol.commit()
        print("[FORCE-RERUN] Cleared stale VLM audit results on Volume.", flush=True)

    _sync_dir(ver_vol, ver_local, ["top_disputed_for_vlm.csv"])
    _sync_dir(ws["vol_out"], ws["local_out"], ["vehicle_counts_v3.parquet"])

    eff_vlm = "8" if dry_run else "500"
    cmd_vlm = [
        sys.executable,
        "-u",
        str(ws["suite_dir"] / "colab_vlm_judge_disputed.py"),
        "--disputed-csv",
        str(ver_local / "top_disputed_for_vlm.csv"),
        "--images-zip",
        str(ws["data_zip"]),
        "--rois",
        str(ws["rois_json"]),
        "--out-dir",
        str(vlm_local),
        "--drive-sync-dir",
        str(vlm_vol),
        "--v3-parquet",
        str(ws["local_out"] / "vehicle_counts_v3.parquet"),
        "--model",
        "AUTO",
        "--max-frames",
        eff_vlm,
    ]
    if force_rerun:
        cmd_vlm.append("--force-rerun")

    with _PeriodicVolCommitter(vol, interval_sec=120):
        subprocess.run(cmd_vlm, check=True)
        _sync_dir(vlm_local, vlm_vol, ["*.parquet", "*.csv", "*.json"])
        _sync_dir(vlm_local, ws["vol_out"], ["vlm_audit_results.parquet", "vlm_ground_truth_accuracy_report.json"])
    return "vlm_gpu_done"


@app.function(
    image=modal.Image.debian_slim(python_version="3.11"),
    cpu=1,
    memory=512,
    timeout=43200,
)
def run_bkk_pulse_v35_orchestrator(dry_run: bool = False, skip_vlm: bool = False, force_rerun: bool = False) -> str:
    """Lightweight cloud orchestrator so `modal run --detach` stays 100% laptop-closable across GPU/CPU splits."""
    mode_lbl = "CANARY (cams 26,136)" if dry_run else "FULL (100 cams / 60,029 frames)"
    print(f"=== [ORCHESTRATOR] Starting BKK-Pulse Lean V3.5+ {mode_lbl} | skip_vlm={skip_vlm} | force_rerun={force_rerun} ===", flush=True)

    r1 = stage_track_a_gpu.remote(dry_run=dry_run, force_rerun=force_rerun)
    print(f"[ORCHESTRATOR] 1/5 Track A GPU: {r1}", flush=True)

    r2 = stage_cpu_postprocess.remote(mode="teacher", dry_run=dry_run, force_rerun=force_rerun)
    print(f"[ORCHESTRATOR] 2/5 Teacher CPU-16 ProbEn: {r2}", flush=True)

    r3 = stage_track_b_gpu.remote(dry_run=dry_run, force_rerun=force_rerun)
    print(f"[ORCHESTRATOR] 3/5 Track B Student GPU: {r3}", flush=True)

    r4 = stage_cpu_postprocess.remote(mode="joint", dry_run=dry_run, force_rerun=force_rerun)
    print(f"[ORCHESTRATOR] 4/5 Joint CPU-16 Fusion & Contract: {r4}", flush=True)

    r5 = "skipped"
    if not skip_vlm:
        r5 = stage_vlm_gpu.remote(dry_run=dry_run, force_rerun=force_rerun)
    print(f"[ORCHESTRATOR] 5/5 VLM GPU: {r5}", flush=True)

    vol_out = "/outputs_canary" if dry_run else "/outputs"
    return f"BKK-Pulse Lean V3.5+ completed ({mode_lbl})! Stages: {r1}, {r2}, {r3}, {r4}, {r5} -> Volume '{VOL_NAME}:{vol_out}'"


@app.local_entrypoint()
def main(dry_run: bool = False, skip_vlm: bool = False, force_rerun: bool = False):
    print(f"[MODAL] Submitting Lean V3.5+ Orchestrator (dry_run={dry_run}, skip_vlm={skip_vlm}, force_rerun={force_rerun})...")
    msg = run_bkk_pulse_v35_orchestrator.remote(dry_run=dry_run, skip_vlm=skip_vlm, force_rerun=force_rerun)
    print(msg)
