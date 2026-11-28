"""
Apply a selected degradation to a single image.

Environment: deepfakebench

Usage:
    python scripts/degrade_image.py --image input.jpg --output degraded.png --operation jpeg --intensity 50
"""

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image


INTENSITIES = {
    "jpeg": [10, 30, 50, 70, 85],
    "resize": [15, 30, 50, 65, 80],
    "sharing": [1, 2, 4, 8],
    "noise": [5, 15, 40],
}


def jpeg_compress(img, quality):
    buffer = BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as compressed:
        return compressed.copy()


def operation_jpeg(img, intensity):
    return jpeg_compress(img, intensity)


def operation_resize(img, intensity):
    size = (int(img.width * intensity / 100), int(img.height * intensity / 100))
    return img.resize(size, Image.Resampling.LANCZOS)


def operation_sharing(img, intensity):
    for _ in range(intensity):
        img = img.resize((int(img.width * 0.9), int(img.height * 0.9)), Image.Resampling.LANCZOS)
        img = jpeg_compress(img, quality=50)
    return img


def operation_noise(img, intensity):
    pixels = np.asarray(img, dtype=np.float32)
    rng = np.random.default_rng(seed=42)
    noise = rng.normal(0, intensity, size=pixels.shape)
    pixels = np.clip(pixels + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(pixels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--operation", choices=INTENSITIES, required=True)
    parser.add_argument("--intensity", type=int, required=True)
    args = parser.parse_args()

    if args.intensity not in INTENSITIES[args.operation]:
        parser.error(f"Valid intensities for {args.operation}: {INTENSITIES[args.operation]}")

    operations = {
        "jpeg": operation_jpeg,
        "resize": operation_resize,
        "sharing": operation_sharing,
        "noise": operation_noise,
    }

    with Image.open(args.image) as image:
        img = image.convert("RGB")
        result = operations[args.operation](img, args.intensity)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(output, format="PNG")


if __name__ == "__main__":
    main()
