"""Local CPU full 100-camera Night Static Light Atlas + YOLA + HiT audit over ALL 12,727 night/twilight frames (hour >= 18)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from typing import Any
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd

from postprocess_v3_contract import build_roi_mask, compute_twilight_smooth_fg, load_rois
from physics_night_light_and_morphology import (
    build_night_static_light_atlas,
    compute_hit_adaptive_groups,
    compute_yola_shape_change,
    extract_transient_vehicle_lights,
)


ROOT = Path(r"C:\Users\prani\Documents\01_University\Project\BKK-Pulse")
COLAB_DRIVE = ROOT / "_drive_analysis" / "colab_drive"
SUITE_DIR = COLAB_DRIVE / "bkk_pulse_v3_colab_suite"
EXTRACTED = COLAB_DRIVE / "bkk_pulse_colab_extracted"
FULL_DIR = COLAB_DRIVE / "audit_outputs" / "full_lists"

RAW_ZIP = ROOT / "_drive_analysis" / "BKK-Pulse_Drive" / "Dataset_Clean_V2_Final" / "cctv_images.zip"
BG_DIR = EXTRACTED / "data" / "median_backgrounds"
ROIS_JSON = SUITE_DIR / "camera_rois_fixed.json"
FRIEND_PQ = COLAB_DRIVE / "BKK_Pulse_Colab_Outputs" / "vehicle_counts.parquet"
MANIFEST_PQ = EXTRACTED / "Dataset_Clean_V1" / "image_quality_manifest.parquet"
CCTV_PQ = ROOT / "_drive_analysis" / "cctv_info_cleaned.parquet"


def main() -> None:
    t0 = time.perf_counter()
    FULL_DIR.mkdir(parents=True, exist_ok=True)

    friend_df = pd.read_parquet(FRIEND_PQ)
    friend_df["timestamp"] = pd.to_datetime(friend_df["timestamp"]).astype("datetime64[us]")
    friend_df["hour"] = friend_df["timestamp"].dt.hour

    man_df = pd.read_parquet(MANIFEST_PQ)[["cam_id", "timestamp", "brightness_mean", "glare_ratio"]]
    man_df["timestamp"] = pd.to_datetime(man_df["timestamp"]).astype("datetime64[us]")

    meta_df = pd.read_parquet(CCTV_PQ)[["cam_id", "location_th", "location_en", "corridor"]]
    rois = load_rois(ROIS_JSON)

    sub = (
        friend_df[friend_df["hour"] >= 18]
        .merge(man_df, on=["cam_id", "timestamp"], how="left")
        .merge(meta_df, on="cam_id", how="left")
        .sort_values(["cam_id", "timestamp"])
        .reset_index(drop=True)
    )

    with ZipFile(RAW_ZIP, "r") as zf:
        raw_by_base = {Path(n).name: n for n in zf.namelist() if n.endswith(".jpg")}

    cam_groups = {int(cid): g.reset_index(drop=True) for cid, g in sub.groupby("cam_id", sort=True)}
    cam_ids = sorted(cam_groups.keys())
    chunks = [cam_ids[i::8] for i in range(8)]

    def _worker(cid_chunk: list[int]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        atlas_rows: list[dict[str, Any]] = []
        frame_rows: list[dict[str, Any]] = []
        with ZipFile(RAW_ZIP, "r") as zf:
            for cid in cid_chunk:
                g = cam_groups[cid]
                roi_inf = rois.get(cid, {})
                rw, rh = roi_inf.get("img_size", [352, 288])
                rmask = build_roi_mask(roi_inf, int(rw), int(rh))

                bg_d_p = BG_DIR / f"{cid}_bg.jpg"
                bg_n_p = BG_DIR / f"{cid}_bg_night.jpg"
                bg_d_bgr = cv2.imread(str(bg_d_p), cv2.IMREAD_COLOR) if bg_d_p.exists() else None
                bg_n_bgr = cv2.imread(str(bg_n_p), cv2.IMREAD_COLOR) if bg_n_p.exists() else None
                bg_d_g = cv2.cvtColor(bg_d_bgr, cv2.COLOR_BGR2GRAY) if bg_d_bgr is not None else None
                bg_n_g = cv2.cvtColor(bg_n_bgr, cv2.COLOR_BGR2GRAY) if bg_n_bgr is not None else None

                # Build camera Night Static Light Atlas from up to 40 night (hour >= 19) frames
                night_rows = g[g["hour"] >= 19]
                step = max(1, len(night_rows) // 40)
                night_bgrs = []
                for nr in night_rows.iloc[::step].head(40).itertuples(index=False):
                    fn = f"{cid}_{pd.Timestamp(nr.timestamp).strftime('%Y%m%d_%H%M%S')}.jpg"
                    mem = raw_by_base.get(fn)
                    if mem:
                        arr = cv2.imdecode(np.frombuffer(zf.read(mem), np.uint8), cv2.IMREAD_COLOR)
                        if arr is not None:
                            night_bgrs.append(arr)

                atlas = build_night_static_light_atlas(night_bgrs, bg_night_bgr=bg_n_bgr)
                smask = atlas["static_light_mask"]
                rmask_resized = rmask if (smask is None or smask.shape[:2] == rmask.shape[:2]) else (cv2.resize(rmask.astype(np.uint8), (smask.shape[1], smask.shape[0]), interpolation=cv2.INTER_NEAREST) > 0)
                atlas_rows.append(
                    {
                        "cam_id": cid,
                        "location_th": str(g["location_th"].iloc[0]),
                        "location_en": str(g["location_en"].iloc[0]),
                        "corridor": str(g["corridor"].iloc[0]),
                        "n_night_frames_sampled": int(atlas["n_night_frames"]),
                        "static_light_frame_pct": round(100.0 * float(smask.mean()), 2) if smask is not None else 0.0,
                        "static_light_roi_pct": round(100.0 * float(smask[rmask_resized].mean()), 2) if (smask is not None and rmask_resized.any()) else 0.0,
                    }
                )

                for r in g.itertuples(index=False):
                    fn = f"{cid}_{pd.Timestamp(r.timestamp).strftime('%Y%m%d_%H%M%S')}.jpg"
                    mem = raw_by_base.get(fn)
                    if not mem:
                        continue
                    bgr = cv2.imdecode(np.frombuffer(zf.read(mem), np.uint8), cv2.IMREAD_COLOR)
                    if bgr is None:
                        continue
                    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                    fh, fw = gray.shape[:2]
                    rm = rmask if rmask.shape[:2] == (fh, fw) else build_roi_mask(roi_inf, fw, fh)

                    bright = float(gray.mean()) if pd.isna(r.brightness_mean) else float(r.brightness_mean)
                    is_night = (int(r.hour) >= 19) or (bright < 98.0)
                    bg_act = bg_n_bgr if is_night else bg_d_bgr

                    fg_v3 = compute_twilight_smooth_fg(gray, bg_d_g, bg_n_g, rm)
                    yola_sc = compute_yola_shape_change(bgr, bg_act, roi_mask=rm)
                    t_l = extract_transient_vehicle_lights(
                        bgr, bg_act, smask if (is_night and smask is not None and smask.shape[:2] == (fh, fw)) else None, rm, yola_sc
                    )
                    hit = compute_hit_adaptive_groups(yola_sc, t_l["transient_blobs"] if is_night else [], rm)

                    roi_vals = yola_sc[rm]
                    yola_act_pct = round(100.0 * float((roi_vals >= 0.30).mean()), 2) if roi_vals.size else 0.0
                    yola_mean = round(float(roi_vals.mean()), 4) if roi_vals.size else 0.0
                    n_trans = len(t_l["transient_blobs"]) if is_night else 0
                    f_tot = int(r.total_vehicle_count)

                    miss_flag = bool(
                        (f_tot == 0 and (yola_act_pct >= 5.0 or n_trans >= 4))
                        or (is_night and n_trans >= max(8, 2 * f_tot) and yola_act_pct >= 8.0)
                        or (is_night and yola_act_pct >= 12.0 and f_tot <= 6)
                        or (int(r.hour) == 18 and float(r.foreground_ratio) - fg_v3 >= 0.15)
                    )

                    frame_rows.append(
                        {
                            "cam_id": cid,
                            "location_th": str(r.location_th),
                            "filename": fn,
                            "timestamp": r.timestamp,
                            "hour": int(r.hour),
                            "brightness_mean": round(bright, 2),
                            "is_night_actual": is_night,
                            "friend_car": int(r.car_count),
                            "friend_moto": int(r.motorcycle_count),
                            "friend_bus": int(r.bus_count),
                            "friend_truck": int(r.truck_count),
                            "friend_total": f_tot,
                            "friend_fg_old": round(float(r.foreground_ratio), 4),
                            "fg_v3_regime_matched": fg_v3,
                            "yola_roi_mean": yola_mean,
                            "yola_active_roi_pct": yola_act_pct,
                            "transient_vehicle_lights": n_trans,
                            "rejected_static_non_veh_px": int(t_l["rejected_static_px"]) if is_night else 0,
                            "rejected_wet_glare_blobs": int(t_l["rejected_wet_glare"]) if is_night else 0,
                            "hit_token_compression_ratio": hit["token_compression_ratio"],
                            "night_yola_anomaly_flag": miss_flag,
                        }
                    )
        return atlas_rows, frame_rows

    all_atlas: list[dict[str, Any]] = []
    all_frames: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for a_res, f_res in pool.map(_worker, chunks):
            all_atlas.extend(a_res)
            all_frames.extend(f_res)

    atlas_df = pd.DataFrame(all_atlas).sort_values("cam_id").reset_index(drop=True)
    frames_df = pd.DataFrame(all_frames).sort_values(["night_yola_anomaly_flag", "yola_active_roi_pct"], ascending=[False, False]).reset_index(drop=True)

    atlas_csv = FULL_DIR / "night_static_light_atlas_100cams.csv"
    frames_csv = FULL_DIR / "all_12727_night_twilight_yola_audit.csv"
    atlas_df.to_csv(atlas_csv, index=False, encoding="utf-8-sig")
    frames_df.to_csv(frames_csv, index=False, encoding="utf-8-sig")

    dt = time.perf_counter() - t0
    print(f"[100-CAM NIGHT/TWILIGHT YOLA AUDIT] Processed {len(frames_df)} frames across {len(atlas_df)} cameras in {dt:.1f}s")
    print(
        f"Static Non-Vehicle Light Atlas across 100 cams: mean_frame={atlas_df['static_light_frame_pct'].mean():.2f}%, "
        f"mean_roi={atlas_df['static_light_roi_pct'].mean():.2f}% (max_roi={atlas_df['static_light_roi_pct'].max():.2f}%)"
    )
    h18 = frames_df[frames_df["hour"] == 18]
    h19_21 = frames_df[frames_df["hour"] >= 19]
    print(f"18:00 Twilight FG (n={len(h18)}): friend_old={h18['friend_fg_old'].mean():.4f} -> fg_v3={h18['fg_v3_regime_matched'].mean():.4f}")
    print(f"19-21 Night FG (n={len(h19_21)}): friend_old={h19_21['friend_fg_old'].mean():.4f} -> fg_v3={h19_21['fg_v3_regime_matched'].mean():.4f}")
    print(f"HiT Adaptive Quadtree mean token ratio (night/twilight): {frames_df['hit_token_compression_ratio'].mean():.3f}")
    print(f"Night/Twilight YOLA anomaly flagged: {int(frames_df['night_yola_anomaly_flag'].sum())} / {len(frames_df)} ({100.0*frames_df['night_yola_anomaly_flag'].mean():.2f}%)")

    c11_targets = [
        "11_20260826_201509.jpg", "11_20260825_193509.jpg", "11_20260825_194509.jpg",
        "11_20260825_200509.jpg", "11_20260826_182508.jpg", "11_20260826_204508.jpg",
    ]
    print("\n=== CAM 11 NIGHT/TWILIGHT SAMPLES IN NEW LOCAL YOLA AUDIT ===")
    pd.set_option("display.width", 220)
    print(
        frames_df[frames_df["filename"].isin(c11_targets)][
            ["filename", "friend_total", "friend_fg_old", "fg_v3_regime_matched", "yola_active_roi_pct", "transient_vehicle_lights", "hit_token_compression_ratio", "night_yola_anomaly_flag"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
