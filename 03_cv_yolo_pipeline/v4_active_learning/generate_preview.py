"""Render 6 clean-vs-synthetic pairs with aligned V3.6 clean proposal boxes (not ground truth)."""
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import random
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw
from day_to_night_rain_aug import augment


def main() -> None:
    root = Path(__file__).resolve().parent
    default_props = root / "v4_proposals_clean.json"
    if not default_props.exists():
        default_props = root / "v4_proposals.json"

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=root / "selected_frames.csv")
    ap.add_argument("--proposals", type=Path, default=default_props)
    ap.add_argument("--images-zip", type=Path, default=root / "selected_964_clean_images.zip")
    ap.add_argument("--out", type=Path, default=root / "synthetic_rain_preview.jpg")
    ap.add_argument("--emit-base64", action="store_true")
    args = ap.parse_args()

    with args.manifest.open(encoding="utf-8-sig", newline="") as f:
        manifest = list(csv.DictReader(f))
    proposals = json.loads(args.proposals.read_text(encoding="utf-8"))
    train_day = [
        (i, row)
        for i, row in enumerate(manifest)
        if row["split"] == "train" and row["sampling_reason"] == "day_clean_stratified"
    ]
    by_cam: dict[int, list[tuple[int, dict]]] = {}
    for i, row in train_day:
        by_cam.setdefault(int(row["cam_id"]), []).append((i, row))
    rng = random.Random(20261126)
    cam_ids = sorted(by_cam)
    rng.shuffle(cam_ids)
    selected = []
    for cam in cam_ids:
        selected.append(rng.choice(by_cam[cam]))
        if len(selected) == 6:
            break

    cell_w, cell_h = 704, 334
    y_img_off = 32
    sheet = Image.new("RGB", (cell_w * 3, cell_h * 2), (22, 24, 28))
    draw = ImageDraw.Draw(sheet)
    colors = {0: (245, 72, 72), 1: (74, 228, 118), 2: (70, 170, 255), 3: (255, 177, 57)}

    zip_path = Path(manifest[0]["image_zip_path"])
    if not zip_path.is_file():
        zip_path = args.images_zip

    with ZipFile(zip_path) as archive:
        for n, (manifest_index, row) in enumerate(selected):
            x0, y0 = (n % 3) * cell_w, (n // 3) * cell_h
            image = Image.open(io.BytesIO(archive.read(row["image_zip_member"]))).convert("RGB")
            boxes = sorted(proposals.get(str(manifest_index), []), key=lambda b: float(b.get("p", 0)), reverse=True)
            boxes = [b for b in boxes if float(b.get("p", 0)) >= 0.25][:24]
            synthetic = augment(image, boxes, seed=20261126 + manifest_index)
            draw.text((x0 + 4, y0 + 2), f"cam {row['cam_id']}  {row['timestamp']}  |  {len(boxes)} clean proposals", fill=(245, 245, 245))
            sheet.paste(image, (x0, y0 + y_img_off))
            sheet.paste(synthetic, (x0 + 352, y0 + y_img_off))
            draw.text((x0 + 5, y0 + 16), "CLEAN SOURCE", fill=(255, 255, 255))
            draw.text((x0 + 357, y0 + 16), "SYNTHETIC NIGHT / RAIN", fill=(255, 255, 255))
            for box in boxes:
                color = colors.get(int(box["cls"]), (255, 255, 255))
                for offset in (0, 352):
                    rect = (
                        x0 + offset + float(box["x1"]),
                        y0 + y_img_off + float(box["y1"]),
                        x0 + offset + float(box["x2"]),
                        y0 + y_img_off + float(box["y2"]),
                    )
                    draw.rectangle(rect, outline=color, width=1)
            draw.line((x0 + 352, y0 + y_img_off, x0 + 352, y0 + y_img_off + image.height), fill=(95, 98, 105), width=1)

    if args.emit_base64:
        out = io.BytesIO()
        sheet.save(out, format="JPEG", quality=92)
        print(base64.b64encode(out.getvalue()).decode("ascii"))
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(args.out, format="JPEG", quality=92)
        print(f"Saved preview sheet -> {args.out}")


if __name__ == "__main__":
    main()
