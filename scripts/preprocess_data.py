"""
Run DeepfakeBench face preprocessing on selected datasets.

Environment: deepfakebench

Usage:
    python scripts/preprocess_data.py
    python scripts/preprocess_data.py --dataset DeepFakeFace
    python scripts/preprocess_data.py --dataset DeepFakeFace_jpeg_85

Runs "external/DeepfakeBench/preprocessing/preprocess.py", modified to support
PNG images, degraded datasets and dataset selection via --dataset.

Without --dataset, preprocesses all datasets found in data/.
"""

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT / "data"
PREPROCESSING = PROJECT / "external/DeepfakeBench/preprocessing"


def list_datasets():
    datasets = []
    for path in sorted(DATA_DIR.iterdir()):
        if path.is_dir() and (
            path.name in ("DeepFakeFace", "HiDF")
            or path.name.startswith(("DeepFakeFace_", "HiDF_"))
        ):
            datasets.append(path.name)
    return datasets


def run_one(dataset_name):
    print(f"\n=== Preprocessing {dataset_name} ===")
    subprocess.run(
        [sys.executable, "preprocess.py", "--dataset", dataset_name],
        cwd=PREPROCESSING,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str)
    args = parser.parse_args()

    if args.dataset:
        datasets = [args.dataset]
    else:
        datasets = list_datasets()

    if not datasets:
        print("No datasets found in data/")
        return

    for dataset_name in datasets:
        run_one(dataset_name)


if __name__ == "__main__":
    main()