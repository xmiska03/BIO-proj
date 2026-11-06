"""
Evaluate DeepfakeBench detectors or predict a single image

Environment: deepfakebench

Usage:
    python scripts/test_dfb.py --detector_path training/config/detector/ucf.yaml \
        --weights_path training/weights/ucf_best.pth \
        --test_dataset DeepFakeFace HiDF
    python scripts/test_dfb.py --detector_path training/config/detector/ucf.yaml \
        --weights_path training/weights/ucf_best.pth \
        --test_dataset DeepFakeFace --use-preprocessed

Runs the modified DeepfakeBench evaluation script
Uses unpreprocessed images by default, or aligned faces with --use-preprocessed
Saves predictions and metrics to results/<mode>/<detector>/<dataset>/<degradation>/
Also supports --image for single-image prediction without saving results
"""

import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DFB = PROJECT / "external/DeepfakeBench"

subprocess.run(
    [sys.executable, "training/test.py", *sys.argv[1:]],
    cwd=DFB,
    check=True,
)
