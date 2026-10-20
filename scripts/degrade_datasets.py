"""Dataset degradation script.

Usage: python scripts/degrade_datasets.py

Degrades the datasets using JPEG compression, resizing, adding noise
and "repeated sharing" (multiple cycles of resizing and compression).

@file degrade_datasets.py
@author Zuzana Miškaňová (xmiska03)
"""

from PIL import Image
import numpy as np
from io import BytesIO
from pathlib import Path


DATASETS_TO_DEGRADE = ["DeepFakeFace", "HiDF"]
JPEG_QUALITIES = [10, 30, 50, 70, 85]
RESIZE_PERCENTAGES = [15, 30, 50, 65, 80]
SHARING_REPETITIONS = [1, 2, 4, 8]
NOISE_STDDEVS = [5, 15, 40]


"""Composes a path for a newly created file.

@param dataset: Name of the dataset.
@param inner_path: Relative path of the image in the dataset.
@param name: Base file name without the suffix.
@param suffix: Suffix used to identify the degradation variant.
@return: Path for the newly created file.
"""
def compose_path(dataset, inner_path, name, suffix):
    return f"data/{dataset}{suffix}/{inner_path}/{name}{suffix}.jpg"

"""Compresses an image using JPEG compression and saves it.

@param img: Image to be compressed and saved.
@param path_str: Destination path.
@param quality: JPEG quality used for compression. Defaults to 100.
"""
def save_jpeg(img, path_str, quality=100):
    path = Path(path_str)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="JPEG", quality=quality)

"""Performs JPEG compression (without saving the image as a file).

@param img: Image to be compressed.
@param quality: JPEG quality used for compression.
@return: Compressed image.
"""
def jpeg_compress(img, quality):
    buffer = BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)

    with Image.open(buffer) as compressed:
        return compressed.copy()



"""Compresses the given image according to all `JPEG_QUALITIES` 
and saves the created images.

@param img: Image to be compressed.
@param name: Base file name without the suffix.
@param inner_path: Relative path of the image in the dataset.
@param dataset: Name of the dataset.
"""
def operation_compress(img, name, inner_path, dataset):
    for jpeg_quality in JPEG_QUALITIES:
        suffix = f"_jpeg_{jpeg_quality}"
        path = compose_path(dataset, inner_path, name, suffix)
        save_jpeg(img, path, jpeg_quality)


"""Resizes the given image according to all `RESIZE_PERCENTAGES` 
and saves the created images.

@param img: Image to be resized.
@param name: Base file name without the suffix.
@param inner_path: Relative path of the image in the dataset.
@param dataset: Name of the dataset.
"""
def operation_resize(img, name, inner_path, dataset):
    for resize_percentage in RESIZE_PERCENTAGES:
        new_img = img.resize(
            (
                int(img.width * resize_percentage / 100),
                int(img.height * resize_percentage / 100)
            ), 
            Image.Resampling.LANCZOS
        )
        suffix = f"_resize_{resize_percentage}"
        path = compose_path(dataset, inner_path, name, suffix)
        save_jpeg(new_img, path)


"""Repeatedly resizes and compresses the image. The counts of repetitions 
are defined by `SHARING_REPETITIONS`.

Resizes to 90% and compresses using JPEG compression, quality 50, in each cycle.

@param img: Image to be degraded by "repeated sharing".
@param name: Base file name without the suffix.
@param inner_path: Relative path of the image in the dataset.
@param dataset: Name of the dataset.
"""
def operation_repeated_sharing(img, name, inner_path, dataset):
    for repetitions in SHARING_REPETITIONS:
        new_img = img.copy()
        for i in range(repetitions):
            new_img = new_img.resize(
                (int(new_img.width * 0.9), int(new_img.height * 0.9)), 
                Image.Resampling.LANCZOS
            )
            if i == repetitions - 1:
                # last repetion, save
                suffix = f"_sharing_{repetitions}"
                path = compose_path(dataset, inner_path, name, suffix)
                save_jpeg(new_img, path, quality=50)
            else:
                # not the last repetition, compress and continue
                new_img = jpeg_compress(new_img, quality=50)


"""Adds Gaussian noise to the given image according to all standard deviations 
defined in `NOISE_STDDEVS` and saves the created images.

@param img: Image to be degraded.
@param name: Base file name without the suffix.
@param inner_path: Relative path of the image in the dataset.
@param dataset: Name of the dataset.
"""
def operation_noise(img, name, inner_path, dataset):
    for stddev in NOISE_STDDEVS:
        pixels = np.asarray(img, dtype=np.float32)
        rng = np.random.default_rng(seed=42)
        noise = rng.normal(loc=0, scale=stddev, size=pixels.shape)
        noisy_pixels = np.clip(pixels + noise, 0, 255).astype(np.uint8)
        new_img = Image.fromarray(noisy_pixels)

        suffix = f"_noise_{stddev}"
        path = compose_path(dataset, inner_path, name, suffix)
        save_jpeg(new_img, path)


for dataset in DATASETS_TO_DEGRADE:
    directory = Path(f"data/{dataset}")

    print(f"\nProcessing dataset {dataset} - processed pictures (total 300): ")
    i = 0
    
    # process all pictures in the dataset
    for path in directory.rglob("*.jpg"):
        if path.is_file():
            name = str(path.name)[:-4]
            inner_path = str(path.parent)[len(dataset)+9:]

            # load image and perform all operations on it
            img = Image.open(path).convert("RGB")
            operation_compress(img, name, inner_path, dataset)
            operation_resize(img, name, inner_path, dataset)
            operation_repeated_sharing(img, name, inner_path, dataset)
            operation_noise(img, name, inner_path, dataset)

            # print progress
            i += 1
            print(i, end=" ", flush=True)

