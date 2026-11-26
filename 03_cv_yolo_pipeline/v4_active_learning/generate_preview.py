"""Render 6 clean-vs-synthetic pairs with V3.6 proposal boxes (not ground truth)."""
from __future__ import annotations
import base64
import csv
import io
import json
import random
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from day_to_night_rain_aug import augment

ROOT = Path(__file__).parent
manifest = list(csv.DictReader((ROOT / "selected_frames.csv").open(encoding="utf-8-sig", newline="")))
proposals = json.loads((ROOT / "v4_proposals.json").read_text(encoding="utf-8"))
train_day = [(i, row) for i, row in enumerate(manifest)
             if row["split"] == "train" and row["sampling_reason"] == "day_clean_stratified"]
by_cam = {}
for i, row in train_day:
    by_cam.setdefault(int(row["cam_id"]), []).append((i, row))
rng = random.Random(20261126)
cam_ids = sorted(by_cam)
rng.shuffle(cam_ids)
selected = []
for cam in cam_ids:
    candidates = by_cam[cam]
    selected.append(rng.choice(candidates))
    if len(selected) == 6:
        break

cell_w, cell_h = 704, 334
sheet = Image.new("RGB", (cell_w * 3, cell_h * 2), (22, 24, 28))
draw = ImageDraw.Draw(sheet)
colors = {0: (245, 72, 72), 1: (74, 228, 118), 2: (70, 170, 255), 3: (255, 177, 57)}
with ZipFile(manifest[0]["image_zip_path"]) as archive:
    for n, (manifest_index, row) in enumerate(selected):
        x0, y0 = (n % 3) * cell_w, (n // 3) * cell_h
        image = Image.open(io.BytesIO(archive.read(row["image_zip_member"]))).convert("RGB")
        boxes = sorted(proposals.get(str(manifest_index), []), key=lambda b: float(b.get("p", 0)), reverse=True)
        boxes = [b for b in boxes if float(b.get("p", 0)) >= 0.32][:24]
        synthetic = augment(image, boxes, seed=20261126 + manifest_index)
        draw.text((x0 + 4, y0 + 2), f"cam {row['cam_id']}  {row['timestamp']}  |  {len(boxes)} pseudo proposals",
                  fill=(245, 245, 245))
        sheet.paste(image, (x0, y0 + 32))
        sheet.paste(synthetic, (x0 + 352, y0 + 32))
        draw.text((x0 + 5, y0 + 15), "CLEAN SOURCE", fill=(255, 255, 255))
        draw.text((x0 + 357, y0 + 15), "SYNTHETIC NIGHT / RAIN", fill=(255, 255, 255))
        for box in boxes:
            color = colors.get(int(box["cls"]), (255, 255, 255))
            for offset in (0, 352):
                rect = (x0 + offset + float(box["x1"]), y0 + 24 + float(box["y1"]),
                        x0 + offset + float(box["x2"]), y0 + 24 + float(box["y2"]))
                draw.rectangle(rect, outline=color, width=1)
        draw.line((x0 + 352, y0 + 32, x0 + 352, y0 + 320), fill=(95, 98, 105), width=1)

out = io.BytesIO()
sheet.save(out, format="JPEG", quality=91)
print(base64.b64encode(out.getvalue()).decode("ascii"))
