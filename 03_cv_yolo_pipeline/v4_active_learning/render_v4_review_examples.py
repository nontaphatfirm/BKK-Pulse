"""Render fixed V3.6 canary examples for manual V4 review, with CPU NMS replay."""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cpu_canary_replay import prune  # noqa: E402

EXAMPLES = [
    (26, "2026-08-26 07:15:43", "dev_01_cam26_0715"),
    (136, "2026-08-25 18:36:12", "dev_03_cam136_1836"),
    (126, "2026-08-25 10:30:00", "blind_cam126_day"),
]


def main() -> None:
    root = HERE.parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fused", type=Path, default=HERE / "recovered_v36_fused_boxes.parquet")
    ap.add_argument("--manifest", type=Path, default=root / "Dataset_Clean_V1" / "image_quality_manifest.parquet")
    ap.add_argument("--counts", type=Path, default=root / "data" / "vehicle_counts.parquet")
    ap.add_argument("--images-zip", type=Path, default=HERE / "selected_964_clean_images.zip")
    ap.add_argument("--out", type=Path, default=HERE / "v4_review_renders")
    args = ap.parse_args()

    boxes = pd.read_parquet(args.fused)
    boxes["timestamp"] = pd.to_datetime(boxes["ts_int"], unit="us")
    manifest = pd.read_parquet(args.manifest)
    manifest["timestamp"] = pd.to_datetime(manifest.timestamp)
    counts = pd.read_parquet(args.counts)
    counts["timestamp"] = pd.to_datetime(counts.timestamp)

    source_zip = args.images_zip
    if not source_zip.is_file():
        alt = root.parent / "_drive_analysis" / "BKK-Pulse_Drive" / "Dataset_Clean_V2_Final" / "cctv_images.zip"
        if alt.is_file():
            source_zip = alt
    if not source_zip.is_file():
        raise FileNotFoundError(f"Clean image archive missing: {source_zip}")

    args.out.mkdir(parents=True, exist_ok=True)
    colors = {0: (255, 55, 55), 1: (50, 235, 90), 2: (60, 150, 255), 3: (255, 175, 30)}
    names = {0: "car", 1: "motorcycle", 2: "bus", 3: "truck"}
    header_h = 24

    with zipfile.ZipFile(source_zip) as archive:
        available = set(archive.namelist())
        for cam, stamp, label in EXAMPLES:
            ts = pd.Timestamp(stamp)
            m = manifest[(manifest.cam_id.astype(int) == cam) & (manifest.timestamp == ts)]
            if m.empty:
                raise ValueError(f"Clean image missing from quality manifest: {cam} {ts}")
            member = str(m.iloc[0].clean_rel_path)
            if member not in available:
                alt_zip = root.parent / "_drive_analysis" / "BKK-Pulse_Drive" / "Dataset_Clean_V2_Final" / "cctv_images.zip"
                if alt_zip.is_file():
                    with zipfile.ZipFile(alt_zip) as full_arch:
                        raw_bytes = full_arch.read(member)
                else:
                    raise FileNotFoundError(f"Member {member} not in {source_zip}")
            else:
                raw_bytes = archive.read(member)

            import io
            image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            canvas = Image.new("RGB", (image.width, image.height + header_h), (16, 18, 22))
            canvas.paste(image, (0, header_h))

            g = boxes[(boxes.cam_id.astype(int) == cam) & (boxes.timestamp == ts)]
            before = [
                {"cls": int(r.cls_id), "xyxy": (float(r.x1), float(r.y1), float(r.x2), float(r.y2)), "p": float(r.p_fused)}
                for r in g.itertuples()
            ]
            kept, removed = prune(before)
            draw = ImageDraw.Draw(canvas)
            for b in kept:
                x1, y1, x2, y2 = b["xyxy"]
                draw.rectangle((x1, header_h + y1, x2, header_h + y2), outline=colors[b["cls"]], width=2)
                draw.text((x1, max(header_h, header_h + y1 - 11)), names[b["cls"]], fill=colors[b["cls"]])
            row = counts[(counts.cam_id.astype(int) == cam) & (counts.timestamp == ts)]
            friend_total = int(row.total_vehicle_count.iloc[0]) if len(row) else None
            draw.text((4, 5), f"{label} | V3.6 CPU-NMS {len(before)} -> {len(kept)} | Friend count={friend_total}", fill="white")
            canvas.save(args.out / f"{label}.jpg", quality=95)
            print(f"{label}: member={member} boxes={len(before)}->{len(kept)} removed={removed} friend={friend_total}")


if __name__ == "__main__":
    main()
