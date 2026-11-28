from pathlib import Path
from PIL import Image
import numpy as np


def estimate_compression(image):
    """
    Estimate JPEG blocking artifacts in a Pillow image.
    Returns blocking artifact score.
    """

    gray = np.asarray(image.convert("L"), dtype=np.float32)

    if gray.shape[0] < 16 or gray.shape[1] < 16:
        raise ValueError("Image must be at least 16x16 pixels.")

    horizontal = np.abs(np.diff(gray, axis=1))
    vertical = np.abs(np.diff(gray, axis=0))

    h_boundary = np.arange(1, gray.shape[1]) % 8 == 0
    v_boundary = np.arange(1, gray.shape[0]) % 8 == 0

    boundary_diff = np.concatenate([
        horizontal[:, h_boundary].ravel(),
        vertical[v_boundary, :].ravel()
    ])

    non_boundary_diff = np.concatenate([
        horizontal[:, ~h_boundary].ravel(),
        vertical[~v_boundary, :].ravel()
    ])

    score = np.mean(boundary_diff) / (
        np.mean(non_boundary_diff) + 1e-8
    )

    return float(score)

