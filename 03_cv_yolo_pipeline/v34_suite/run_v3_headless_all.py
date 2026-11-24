"""Standalone zero-Colab headless V3 pipeline runner for Camber Cloud L4 / any Linux GPU VM."""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import pandas as pd


SUITE_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Standalone Headless BKK-Pulse V3 Full Pipeline (Track A + Track B + VLM).")
    p.add_argument("--data-zip", type=Path, required=True, help="Path to bkk_pulse_colab.zip (2.36 GB bundle).")
    p.add_argument("--friend-parquet", type=Path, required=True, help="Path to friend vehicle_counts.parquet.")
    p.add_argument("--rois", type=Path, default=SUITE_DIR / "camera_rois_fixed.json")
    p.add_argument("--work-dir", type=Path, default=Path("./v3_work"))
    p.add_argument("--out-dir", type=Path, default=Path("./v3_outputs"))
    p.add_argument("--tiles", type=int, default=3, choices=[1, 2, 3])
    p.add_argument("--imgsz", type=int, default=448)
    p.add_argument("--student-imgsz", type=int, default=512)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--frames-per-cam", type=int, default=60)
    p.add_argument("--max-vlm-frames", type=int, default=500)
    p.add_argument("--skip-vlm", action="store_true")
    p.add_argument("--use-trt", action="store_true", help="Enable TensorRT FP16 build (off by default to prevent SIGKILL OOM).")
    return p.parse_args()


def _find_images_dir(data_dir: Path) -> Path:
    for cand in (data_dir / "Dataset_Clean_V1" / "cctv_images", data_dir / "cctv_images", data_dir):
        if cand.is_dir() and any(cand.rglob("11_*.jpg")):
            return cand
    raise FileNotFoundError(f"Could not locate CCTV images directory under {data_dir}")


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
                if item.resolve() != target.resolve():
                    shutil.copy2(item, target)
                copied.append(target)
    return copied


def main() -> None:
    args = parse_args()
    work_dir = args.work_dir.resolve()
    out_dir = args.out_dir.resolve()
    data_dir = work_dir / "data_bundle"
    engine_dir = work_dir / "trt_engines"
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine_dir.mkdir(parents=True, exist_ok=True)

    if not args.data_zip.exists():
        raise FileNotFoundError(f"Missing --data-zip: {args.data_zip}")
    if not args.friend_parquet.exists():
        raise FileNotFoundError(f"Missing --friend-parquet: {args.friend_parquet}")
    if not args.rois.exists():
        raise FileNotFoundError(f"Missing --rois: {args.rois}")

    sentinel = data_dir / ".unpacked.ok"
    if not sentinel.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        print(f"[UNPACK] {args.data_zip} -> {data_dir} ...", flush=True)
        shutil.unpack_archive(str(args.data_zip), str(data_dir))
        sentinel.write_text("ok", encoding="utf-8")

    images_dir = _find_images_dir(data_dir)
    manifest_pq = data_dir / "Dataset_Clean_V1" / "image_quality_manifest.parquet"
    bg_dir = data_dir / "data" / "median_backgrounds"

    models: list[str] = []
    for cand in (
        data_dir / "models" / "yolo26x.pt",
        data_dir / "models" / "dronefreak--visdrone-yolo11x" / "best.pt",
        data_dir / "models" / "iisc-aim--UVH-26" / "UVH-26-MV-YOLOv11-X.pt",
        data_dir / "models" / "dronefreak--bdd100k-yolo26m" / "best.pt",
    ):
        if cand.exists():
            models.append(str(cand))
    if not models:
        models.append("yolo11x.pt")
    models.append("rtdetr-l.pt")

    run_status = {
        "track_a_verify_60k": "pending",
        "track_b_distill_student": "pending",
        "contract_audit": "pending",
        "track_a_vlm_judge": "pending",
    }

    ver_out = out_dir / "track_a_verify_60k"
    ver_ckpt = ver_out / "checkpoints_v34"
    cmd_ver = [
        sys.executable, "-u", str(SUITE_DIR / "colab_fast_verify_60k.py"),
        "--images-dir", str(images_dir),
        "--rois", str(args.rois),
        "--friend-parquet", str(args.friend_parquet),
        "--out-dir", str(ver_out),
        "--engine-dir", str(engine_dir),
        "--ckpt-dir", str(ver_ckpt),
        "--models", *models,
        "--tiles", str(args.tiles),
        "--imgsz", str(args.imgsz),
        "--batch", str(args.batch),
        "--night-lags-view",
    ]
    if not args.use_trt:
        cmd_ver.append("--no-trt")
    print("[STEP 1/5] Track A Stage 1:", " ".join(cmd_ver), flush=True)
    subprocess.run(cmd_ver, check=True)
    cmd_cal_t = [
        sys.executable, "-u", str(SUITE_DIR / "postprocess_v3_proben_sahi.py"),
        "--teacher-raw", str(ver_out / "raw_verifier_boxes_60029.parquet"),
        "--rois", str(args.rois),
        "--friend-parquet", str(args.friend_parquet),
        "--manifest", str(manifest_pq),
        "--images-dir", str(images_dir),
        "--bg-dir", str(bg_dir),
        "--out-root", str(out_dir),
        "--skip-sqlite",
    ]
    subprocess.run(cmd_cal_t, check=True)
    run_status["track_a_verify_60k"] = "ok"

    tb_work = work_dir / "track_b_distill_student"
    tb_out = out_dir / "track_b_distill_student"
    raw_teacher = ver_out / "raw_verifier_boxes_60029.parquet"
    diff_pq = ver_out / "full_60029_verification_diff.parquet"
    cmd_tb = [
        sys.executable, "-u", str(SUITE_DIR / "colab_train_distill_student.py"),
        "--stage", "all",
        "--images-dir", str(images_dir),
        "--rois", str(args.rois),
        "--raw-teacher-boxes", str(raw_teacher),
        "--diff-parquet", str(diff_pq),
        "--friend-parquet", str(args.friend_parquet),
        "--work-dir", str(tb_work),
        "--base-model", "yolo26m.pt",
        "--epochs", str(args.epochs),
        "--frames-per-cam", str(args.frames_per_cam),
        "--imgsz", str(args.student_imgsz),
        "--train-batch", str(min(args.batch, 32)),
        "--infer-batch", str(args.batch),
        "--infer-tiles", "2",
    ]
    if manifest_pq.exists():
        cmd_tb.extend(["--manifest", str(manifest_pq)])
    if bg_dir.is_dir():
        cmd_tb.extend(["--bg-dir", str(bg_dir)])
    if not args.use_trt:
        cmd_tb.append("--no-trt")
    print("[STEP 2/5] Track B Distillation:", " ".join(cmd_tb), flush=True)
    subprocess.run(cmd_tb, check=True)
    _sync_dir(tb_work, tb_out, ["bkk_pulse_best_student.pt", "*.parquet"])
    _sync_dir(tb_work / "final_v3_outputs", tb_out / "final_v3_outputs", ["*"])
    run_status["track_b_distill_student"] = "ok"

    print("[STEP 3/5] Joint ProbEn+SAHI+NWD+CalDETR+CurbParked Fusion...", flush=True)
    cmd_joint = [
        sys.executable, "-u", str(SUITE_DIR / "postprocess_v3_proben_sahi.py"),
        "--teacher-raw", str(raw_teacher),
        "--student-raw", str(tb_out / "student_raw_boxes_60029.parquet"),
        "--rois", str(args.rois),
        "--friend-parquet", str(args.friend_parquet),
        "--manifest", str(manifest_pq),
        "--images-dir", str(images_dir),
        "--bg-dir", str(bg_dir),
        "--out-root", str(out_dir),
        "--skip-sqlite",
    ]
    if (out_dir / "vehicle_counts_v3.parquet").exists():
        cmd_joint.extend(["--fg-source", str(out_dir / "vehicle_counts_v3.parquet")])
    subprocess.run(cmd_joint, check=True)

    v3_pq = out_dir / "vehicle_counts_v3.parquet"
    old_df = pd.read_parquet(args.friend_parquet)
    v3_df = pd.read_parquet(v3_pq)
    summary = {
        "rows": int(len(v3_df)),
        "nulls": int(v3_df.isna().sum().sum()),
        "max_occupancy_ratio": round(float(v3_df["road_occupancy_ratio"].max()), 4),
        "hour_18_fg_old": round(float(old_df[pd.to_datetime(old_df["timestamp"]).dt.hour == 18]["foreground_ratio"].mean()), 4),
        "hour_18_fg_v3": round(float(v3_df[pd.to_datetime(v3_df["timestamp"]).dt.hour == 18]["foreground_ratio"].mean()), 4),
        "totals": {
            col: {"old": int(old_df[col].sum()), "v3": int(v3_df[col].sum())}
            for col in ("car_count", "motorcycle_count", "bus_count", "truck_count", "total_vehicle_count")
        },
    }
    assert summary["rows"] == 60029 and summary["nulls"] == 0 and summary["max_occupancy_ratio"] <= 1.0, f"Contract violation: {summary}"
    (out_dir / "v3_summary_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    run_status["contract_audit"] = "ok"
    print("[STEP 3/4] Contract Audit PASS:", json.dumps(summary, indent=2), flush=True)

    if args.skip_vlm:
        run_status["track_a_vlm_judge"] = "skipped"
    else:
        vlm_out = out_dir / "track_a_vlm_judge"
        try:
            cmd_vlm = [
                sys.executable, "-u", str(SUITE_DIR / "colab_vlm_judge_disputed.py"),
                "--disputed-csv", str(ver_out / "top_disputed_for_vlm.csv"),
                "--images-dir", str(images_dir),
                "--rois", str(args.rois),
                "--out-dir", str(vlm_out),
                "--model", "AUTO",
                "--max-frames", str(args.max_vlm_frames),
            ]
            print("[STEP 4/4] Track A Stage 2 VLM:", " ".join(cmd_vlm), flush=True)
            subprocess.run(cmd_vlm, check=True)
            run_status["track_a_vlm_judge"] = "ok"
        except Exception as exc:
            run_status["track_a_vlm_judge"] = f"failed: {exc}"
            print(f"[WARN] VLM Stage 2 failed ({exc}); keeping Track A/B outputs intact.", flush=True)

    shutil.copy2(args.rois, out_dir / "camera_rois_fixed.json")
    bundle_zip = out_dir / "BKK_Pulse_V3_Download_Bundle.zip"
    include_pats = [
        "vehicle_counts_v3.parquet",
        "vehicle_counts_sample_v3.parquet",
        "curbside_parked_events.parquet",
        "track_a_verify_60k/*.csv",
        "track_a_verify_60k/full_60029_verification_diff.parquet",
        "track_a_vlm_judge/*.parquet",
        "track_a_vlm_judge/*.csv",
        "track_a_vlm_judge/*.json",
        "track_b_distill_student/bkk_pulse_best_student.pt",
        "track_b_distill_student/final_v3_outputs/*",
        "v3_summary_report.json",
        "camera_rois_fixed.json",
    ]
    with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        added: set[str] = set()
        for pat in include_pats:
            for p in sorted(out_dir.glob(pat)):
                if p.is_file():
                    arc = str(p.relative_to(out_dir))
                    if arc not in added:
                        zf.write(p, arcname=arc)
                        added.add(arc)

    gpu_name = "unknown"
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass

    done_payload = {
        "completed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "gpu": gpu_name,
        "run_status": run_status,
        "out_dir": str(out_dir),
        "outputs_files": {
            str(f.relative_to(out_dir)).replace("\\", "/"): int(f.stat().st_size)
            for f in sorted(out_dir.rglob("*"))
            if f.is_file() and "checkpoints" not in f.parts
        },
    }
    (out_dir / "DONE_V3.json").write_text(json.dumps(done_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ALL DONE] Bundle={bundle_zip.name} | DONE_V3.json written in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
