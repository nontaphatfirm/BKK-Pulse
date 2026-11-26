"""Deterministic geometry-preserving synthetic Bangkok night/rain augmentation."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def augment(image: Image.Image, boxes: list[dict], seed: int) -> Image.Image:
    """Apply photometric night/rain effects; source box coordinates remain unchanged."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    source = image.convert("RGB")
    width, height = source.size
    rgb = np.asarray(source, dtype=np.float32) / 255.0
    mean_luma = float(rgb.mean())

    # Nonlinear exposure drop plus warm Bangkok sodium/LED ambient cast.
    # Bright sunlit frames receive stronger exposure compression so they match real night frames.
    gamma = rng.uniform(0.32, 0.46) if mean_luma > 0.45 else rng.uniform(0.36, 0.56)
    dark = np.power(np.clip(rgb, 0.0, 1.0), 1.0 / gamma)
    exposure_scale = rng.uniform(0.55, 0.72) if mean_luma > 0.45 else rng.uniform(0.70, 0.90)
    dark *= exposure_scale * np.array(
        [rng.uniform(0.92, 1.08), rng.uniform(0.80, 0.94), rng.uniform(0.65, 0.84)], dtype=np.float32
    )[None, None, :]
    dark += np.array([0.008, 0.007, 0.005], dtype=np.float32)[None, None, :]
    night = np.uint8(np.clip(dark * 255.0, 0, 255))
    base = Image.fromarray(night, "RGB").convert("RGBA")

    # Atmospheric mist wash, then bloom around remaining bright regions.
    luma = np.asarray(base.convert("RGB"), dtype=np.float32).mean(axis=2)
    bright = np.uint8(np.clip((luma - 70.0) * 1.3, 0, 255))
    bright_layer = Image.fromarray(bright, "L").filter(ImageFilter.GaussianBlur(max(3.0, width / 75.0)))
    bloom = Image.new("RGBA", (width, height), (255, 224, 174, 0))
    bloom.putalpha(bright_layer.point(lambda x: int(x * 0.28)))
    base = Image.alpha_composite(base, bloom)
    fog = Image.new("RGBA", (width, height), (140, 155, 175, 16))
    base = Image.alpha_composite(base, fog)

    # Box-guided headlights/taillights and wet-road vertical reflections.
    lights = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    lamp_draw = ImageDraw.Draw(lights)
    for box in boxes:
        try:
            x1, y1, x2, y2 = (float(box[k]) for k in ("x1", "y1", "x2", "y2"))
        except (KeyError, TypeError, ValueError):
            continue
        x1, x2 = max(0.0, min(width - 1.0, x1)), max(0.0, min(width, x2))
        y1, y2 = max(0.0, min(height - 1.0, y1)), max(0.0, min(height, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        bw, bh = x2 - x1, y2 - y1
        if rng.random() < 0.62:
            color = (255, 236, 188, 145) if rng.random() < 0.74 else (255, 58, 50, 138)
            rad = max(1.0, min(bw, bh) * 0.06)
            for fraction in (0.25, 0.75):
                cx, cy = x1 + bw * fraction, y2 - max(1.0, bh * 0.12)
                lamp_draw.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=color)
                glow = max(2.2, rad * 3.5)
                lamp_draw.ellipse((cx - glow, cy - glow, cx + glow, cy + glow), fill=(color[0], color[1], color[2], 34))
            center = x1 + bw * 0.5
            reflection_end = min(height - 1.0, y2 + max(4.0, bh * rng.uniform(0.30, 0.78)))
            lamp_draw.line(
                (center, y2, center + rng.uniform(-1.5, 1.5), reflection_end),
                fill=(color[0], color[1], color[2], 40),
                width=max(1, round(bw * 0.10)),
            )
    lights = lights.filter(ImageFilter.GaussianBlur(1.8))
    base = Image.alpha_composite(base, lights)

    # Directional rain streaks, sampled deterministically at CCTV resolution.
    rain = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    rain_draw = ImageDraw.Draw(rain)
    count = max(36, width * height // 560)
    for _ in range(count):
        x, y = rng.randrange(width), rng.randrange(height)
        length = rng.randrange(5, 15)
        rain_draw.line(
            (x, y, min(width - 1, x + rng.randrange(1, 3)), min(height - 1, y + length)),
            fill=(195, 208, 222, rng.randrange(18, 56)),
            width=1,
        )
    base = Image.alpha_composite(base, rain)

    # Sensor noise and slight local contrast loss; no geometric transform is applied.
    out = np.asarray(base.convert("RGB"), dtype=np.float32)
    noise = np_rng.normal(0.0, 2.8, (height, width, 1))
    out = np.clip(out + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--boxes", type=Path)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    image = Image.open(args.image)
    boxes = json.loads(args.boxes.read_text(encoding="utf-8")) if args.boxes else []
    result = augment(image, boxes, args.seed)
    result.save(args.out, quality=92)
    print(
        json.dumps(
            {
                "seed": args.seed,
                "output": str(args.out),
                "boxes_preserved": len(boxes),
                "size": result.size,
                "gamma": "0.32-0.56",
                "geometry_changed": False,
            }
        )
    )


if __name__ == "__main__":
    main()
