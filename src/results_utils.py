"""Save predictions and metrics in the same format for all detectors."""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
)

PROJECT = Path(__file__).resolve().parents[1]
BASE_DATASETS = ("DeepFakeFace", "HiDF")
THRESHOLD = 0.5
JSON_DIR = PROJECT / "data_json"
RESULTS_DIR = PROJECT / "results"


def get_mode(use_preprocessed):
    return "preprocessed" if use_preprocessed else "unpreprocessed"


def dataset_info(name):
    for base in BASE_DATASETS:
        if name == base:
            return base, "clean"
        if name.startswith(base + "_"):
            return base, name[len(base) + 1:]
    raise ValueError(f"Unknown dataset: {name}")


def parse_label(value):
    value = str(value).lower()
    if value in ("0", "real") or value.endswith("_real"):
        return 0
    if value in ("1", "fake") or value.endswith("_fake"):
        return 1
    raise ValueError(f"Unknown label: {value}")


def load_sample_info(dataset_name, use_preprocessed):
    """Map frame paths from data_json to stable sample IDs and true labels."""
    _, variant = dataset_info(dataset_name)
    json_path = JSON_DIR / get_mode(use_preprocessed) / f"{dataset_name}.json"

    with json_path.open(encoding="utf-8") as f:
        data = json.load(f)[dataset_name]
    
    info = {}
    sample_ids = set()
    for group in data.values():
        for name, sample in group["test"].items():
            frames = sample["frames"]
            if len(frames) != 1:
                raise ValueError(f"Expected one frame per sample: {dataset_name}/{name}")

            sample_id = name
            if variant != "clean":
                suffix = "_" + variant
                if not sample_id.endswith(suffix):
                    raise ValueError(f"Missing suffix {suffix} in sample {name}")
                sample_id = sample_id[:-len(suffix)]

            path = str(Path(frames[0]))
            if path in info or sample_id in sample_ids:
                raise ValueError(f"Duplicate frame or sample ID in {dataset_name}: {name}")
            info[path] = {"sample_id": sample_id, "label": parse_label(sample["label"])}
            sample_ids.add(sample_id)
    return info


def count_input_images(dataset_name):
    """Count source images, excluding preprocessed frames, masks and landmarks."""
    root = PROJECT / "data" / dataset_name
    if not root.is_dir():
        raise FileNotFoundError(root)
    return sum(
        1 for p in root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
        and not set(p.relative_to(root).parts[:-1]) & {"frames", "landmarks", "masks"}
    )


def save_results(detector, dataset_name, paths, labels, scores, *, use_preprocessed):
    """Save one CSV row per image and calculate dataset-level metrics."""
    base, variant = dataset_info(dataset_name)
    info = load_sample_info(dataset_name, use_preprocessed)
    paths = [str(Path(path)) for path in paths]
    labels = np.asarray(labels).reshape(-1)
    scores = np.asarray(scores, dtype=float).reshape(-1)

    if not (len(paths) == len(labels) == len(scores) == len(info)):
        raise ValueError(
            f"{dataset_name}: expected {len(info)} predictions, got "
            f"{len(paths)} paths, {len(labels)} labels, {len(scores)} scores"
        )
    if len(set(paths)) != len(paths):
        raise ValueError(f"Duplicate image paths for {dataset_name}")
    if not np.all(np.isfinite(scores)) or np.any((scores < 0) | (scores > 1)):
        raise ValueError("score_fake must be a finite probability between 0 and 1")

    rows = []
    for path, label, score in zip(paths, labels, scores):
        if path not in info:
            raise ValueError(f"Image not found in {dataset_name}.json: {path}")
        sample = info[path]
        if int(label) != sample["label"]:
            raise ValueError(f"Label mismatch for {path}: {label} != {sample['label']}")
        rows.append({
            "sample_id": sample["sample_id"],
            "label": int(label),
            "score_fake": float(score),
            "predicted_label": int(score >= THRESHOLD),
            "path": path,
        })

    # Stable ordering in the saved CSV, even when the loader shuffles the dataset.
    rows.sort(key=lambda row: row["sample_id"])
    y = np.array([row["label"] for row in rows])
    predictions = np.array([row["predicted_label"] for row in rows])
    scores = np.array([row["score_fake"] for row in rows])
    tn, fp, fn, tp = (int(x) for x in confusion_matrix(y, predictions, labels=[0, 1]).ravel())

    auc = ap = eer = None
    if len(set(y)) == 2:
        auc = float(roc_auc_score(y, scores))
        ap = float(average_precision_score(y, scores))
        fpr, tpr, _ = roc_curve(y, scores)
        eer = float(np.interp(0, fpr - (1 - tpr), fpr))

    total_input = count_input_images(dataset_name)
    if len(rows) > total_input:
        raise ValueError(f"{dataset_name}: {len(rows)} predictions but {total_input} input files")

    metrics = {
        "detector": detector,
        "dataset": base,
        "degradation": variant,
        "threshold": THRESHOLD,
        "total_input": total_input,
        "processed": len(rows),
        "preprocessing_failed": total_input - len(rows),
        "detection_rate": len(rows) / total_input if total_input else None,
        "accuracy": float(accuracy_score(y, predictions)),
        "auc": auc,
        "ap": ap,
        "f1_fake": float(f1_score(y, predictions, zero_division=0)),
        "f1_macro": float(f1_score(y, predictions, labels=[0, 1], average="macro", zero_division=0)),
        "precision_fake": float(precision_score(y, predictions, zero_division=0)),
        "recall_fake": float(recall_score(y, predictions, zero_division=0)),
        "specificity": tn / (tn + fp) if (tn + fp) else None,
        "eer": eer,
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }

    output_dir = RESULTS_DIR / get_mode(use_preprocessed) / detector / base / variant
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["sample_id", "label", "score_fake", "predicted_label", "path"])
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    auc_text = f"{auc:.4f}" if auc is not None else "N/A"
    print(f"{detector} / {dataset_name}: ACC={metrics['accuracy']:.4f}, "
          f"AUC={auc_text}, F1={metrics['f1_fake']:.4f} ({len(rows)}/{total_input})")
    print(f"Saved to {output_dir}")
    return metrics
