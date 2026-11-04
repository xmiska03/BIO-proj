"""
Run DeepfakeBench evaluation for a selected detector.

Environment: deepfakebench

Usage:
    python scripts/test_dfb.py --detector_path training/config/detector/ucf.yaml \
        --test_dataset DeepFakeFace HiDF \
        --weights_path training/weights/ucf_best.pth

Runs "external/DeepfakeBench/training/test.py", modified to export
predictions and metrics using scripts/results_utils.py.
Saves results to results/models/<detector>/<dataset>/<degradation>/.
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
