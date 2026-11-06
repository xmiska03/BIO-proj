"""
Generate dataset JSON files for original and degraded images

Usage:
    python scripts/prepare_json.py
    python scripts/prepare_json.py --use-preprocessed

Creates JSON files in data_json/unpreprocessed/ by default
With --use-preprocessed, uses aligned face images from frames/
and saves JSON files to data_json/preprocessed/
"""

import argparse
import json
from pathlib import Path

SOURCE = Path("data")
TARGET = Path("data_json")

DATASETS = {
    "DeepFakeFace": [
        ("real", "DeepFakeFace_real"),
        ("fake/text2img", "DeepFakeFace_fake"),
        ("fake/inpainting", "DeepFakeFace_fake"),
        ("fake/insight", "DeepFakeFace_fake"),
    ],
    "HiDF": [
        ("real", "HiDF_real"),
        ("fake", "HiDF_fake"),
    ],
}

parser = argparse.ArgumentParser()
parser.add_argument("--use-preprocessed", action="store_true")
args = parser.parse_args()

mode = "preprocessed" if args.use_preprocessed else "unpreprocessed"
TARGET = TARGET / mode

for dataset_dir in sorted(SOURCE.iterdir()):
    if not dataset_dir.is_dir():
        continue

    dataset_name = dataset_dir.name

    base_name = next(
        (name for name in DATASETS
         if dataset_name == name or dataset_name.startswith(name + "_")),
        None
    )
    if base_name is None:
        continue

    groups = DATASETS[base_name]

    if args.use_preprocessed:
        if not all((dataset_dir / folder / "frames").is_dir() for folder, _ in groups):
            print(f"Skipping {dataset_name}: not preprocessed")
            continue
    elif not all((dataset_dir / folder).is_dir() for folder, _ in groups):
        print(f"Skipping {dataset_name}: missing folders")
        continue

    dataset = {
        dataset_name: {
            f"{base_name}_real": {"test": {}},
            f"{base_name}_fake": {"test": {}},
        }
    }

    count = 0

    for folder, label in groups:
        if args.use_preprocessed:
            frame_root = dataset_dir / folder / "frames"
            frame_directories = sorted(
                path for path in frame_root.iterdir() if path.is_dir()
            )
            images = [d / f"{d.name}.png" for d in frame_directories]
        else:
            images = sorted(
                path for path in (dataset_dir / folder).iterdir()
                if path.is_file()
                and path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
            )

        for image in images:
            if not image.is_file():
                raise FileNotFoundError(image)

            path = image
            name = f"{folder.replace('/', '_')}_{image.stem}"

            dataset[dataset_name][label]["test"][name] = {
                "label": label,
                "frames": [path.as_posix()],
            }
            count += 1

    if count == 0:
        print(f"Skipping {dataset_name}: no images found")
        continue

    output = TARGET / f"{dataset_name}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dataset, indent=2), encoding="utf-8")

    print(f"Created {output} with {count} images")
