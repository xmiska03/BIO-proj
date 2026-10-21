"""
use:
    python scripts/prepare_deepfakebench.py [--use-preprocessed]
"""

import argparse
import json
from pathlib import Path

SOURCE = Path("data")
TARGET = Path("external/DeepfakeBench/preprocessing/dataset_json")
USE_PREPROCESSED = False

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

# parse args
parser = argparse.ArgumentParser()
parser.add_argument("--use-preprocessed", action="store_true")
args = parser.parse_args()
if args.use_preprocessed:
    USE_PREPROCESSED = True


for dataset_name, groups in DATASETS.items():
    dataset = {
        dataset_name: {
            f"{dataset_name}_real": {"test": {}},
            f"{dataset_name}_fake": {"test": {}},
        }
    }

    count = 0

    for folder, label in groups:
        if not USE_PREPROCESSED:
            # use JPG images that are directly in the folder
            images = sorted((SOURCE / dataset_name / folder).iterdir())

            for image in images:
                if image.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                    continue

                path = Path("../../data") / dataset_name / folder / image.name
                assert (Path("external/DeepfakeBench") / path).is_file()

                name = f"{folder.replace('/', '_')}_{image.stem}"

                dataset[dataset_name][label]["test"][name] = {
                    "label": label,
                    "frames": [path.as_posix()],
                }
                count += 1
        else:
            # use PNG images that are in "frames"
            frame_directories = sorted(
                path
                for path in (SOURCE / dataset_name / folder / "frames").iterdir()
                if path.is_dir()
            )

            for frame_directory in frame_directories:
                image_name = f"{frame_directory.name}.png"
                image_path = frame_directory / image_name
                if not image_path.is_file():
                    raise FileNotFoundError(image_path)

                path = (
                    Path("../../data")
                    / dataset_name
                    / folder
                    / "frames"
                    / frame_directory.name
                    / image_name
                )

                name = f"{folder.replace('/', '_')}_{frame_directory.name}"

                dataset[dataset_name][label]["test"][name] = {
                    "label": label,
                    "frames": [path.as_posix()],
                }
                count += 1

    #assert count == 300, f"Expected 300 images for {dataset_name}, found {count}"

    output = TARGET / f"{dataset_name}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dataset, indent=2), encoding="utf-8")

    print(f"Created {output} with {count} images")
