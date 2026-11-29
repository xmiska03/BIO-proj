"""
Run DeepfakeBench face detection, alignment and cropping

Environment: deepfakebench

Usage:
    python scripts/preprocess_data.py
    python scripts/preprocess_data.py --check-compression
    python scripts/preprocess_data.py --dataset DeepFakeFace_jpeg_85
    python scripts/preprocess_data.py --image input.jpg --output aligned.png

Preprocesses all datasets in data/ by default, or a selected dataset or image
Uses the modified DeepfakeBench preprocessing implementation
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


def run_one(dataset_name, check_compression):
    print(f"\n=== Preprocessing {dataset_name} ===")
    if check_compression:
        subprocess.run(
            [sys.executable, "preprocess.py", "--check-compression", "--dataset", dataset_name],
            cwd=PREPROCESSING,
            check=True,
        )
    else:
        subprocess.run(
            [sys.executable, "preprocess.py", "--dataset", dataset_name],
            cwd=PREPROCESSING,
            check=True,
        )

def run_image(image_path, output_path):
    """Align and crop one face using DeepfakeBench preprocessing."""
    import cv2
    import dlib

    sys.path.insert(0, str(PREPROCESSING))
    from preprocess import extract_aligned_face_dlib

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    predictor_path = PREPROCESSING / "dlib_tools/shape_predictor_81_face_landmarks.dat"
    face_detector = dlib.get_frontal_face_detector()
    face_predictor = dlib.shape_predictor(str(predictor_path))

    aligned, landmarks, _ = extract_aligned_face_dlib(
        face_detector,
        face_predictor,
        image,
        res=None,
    )

    if aligned is None or landmarks is None:
        raise RuntimeError(f"Face detection or alignment failed: {image_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(output_path), aligned):
        raise IOError(f"Cannot save aligned image: {output_path}")


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dataset", type=str)
    group.add_argument("--image", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-compression", action="store_true")
    args = parser.parse_args()

    if args.image:
        if args.output is None:
            parser.error("--output is required with --image")

        run_image(args.image, args.output)
        return

    if args.output is not None:
        parser.error("--output requires --image")

    if args.dataset:
        datasets = [args.dataset]
    else:
        datasets = list_datasets()

    if not datasets:
        print("No datasets found in data/")
        return

    for dataset_name in datasets:
        run_one(dataset_name, args.check_compression)


if __name__ == "__main__":
    main()