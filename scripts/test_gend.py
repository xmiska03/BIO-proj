import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
JSON_DIR = PROJECT / "external/DeepfakeBench/preprocessing/dataset_json"
OUTPUT_DIR = PROJECT / "results/GenD"


def parse_label(value):
    label = str(value).lower()
    if label in ("0", "real") or label.endswith("_real"):
        return 0
    if label in ("1", "fake") or label.endswith("_fake"):
        return 1
    raise ValueError(f"Unknown label: {value!r}")


def resolve_path(raw_path):
    path = Path(raw_path)
    candidates = [path] if path.is_absolute() else [
        PROJECT / path,
        PROJECT / "external/DeepfakeBench" / path,
        PROJECT / "external/DeepfakeBench/preprocessing" / path,
        PROJECT / "data" / path,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Image not found: {raw_path}")


def load_dataset(name):
    with (JSON_DIR / f"{name}.json").open(encoding="utf-8") as file:
        data = json.load(file)[name]

    samples = []

    def visit(node, keys=()):
        if not isinstance(node, dict):
            return
        if "frames" in node and "label" in node:
            frames = node["frames"]
            if len(frames) != 1:
                raise ValueError(f"Expected one frame for {name}/{'/'.join(keys)}, got {len(frames)}")
            raw_path = frames[0]
            samples.append({
                "dataset": name,
                "sample": "/".join(keys),
                "label": parse_label(node["label"]),
                "path": raw_path,
                "image_path": resolve_path(raw_path),
            })
            return
        for key, child in node.items():
            if key not in ("train", "val"):
                visit(child, keys + (key,))

    visit(data)
    if not samples:
        raise ValueError(f"No test samples found in {name}.json")
    paths = [s["image_path"] for s in samples]
    if len(set(paths)) != len(paths):
        raise ValueError(f"Duplicate images in {name}.json")
    counts = Counter(s["label"] for s in samples)
    print(f"{name}: {len(samples)} samples (real={counts[0]}, fake={counts[1]})")
    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["PE", "CLIP"], required=True)
    parser.add_argument("--test_dataset", nargs="+", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    output_dir = OUTPUT_DIR / args.model
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")

    samples = [sample for name in args.test_dataset for sample in load_dataset(name)]
    sys.path.insert(0, str(PROJECT / "external/GenD"))

    import torch
    from PIL import Image
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    from src.hf.modeling_gend import GenD

    device = "cuda" if torch.cuda.is_available() else "cpu"

    models = {
        "PE": "yermandy/GenD_PE_L",
        "CLIP": "yermandy/GenD_CLIP_L_14",
    }

    model, info = GenD.from_pretrained(
        models[args.model],
        output_loading_info=True,
    )
    # Print information about the loaded model due to warnings
    print("Missing keys:", info["missing_keys"])
    print("Unexpected keys:", info["unexpected_keys"])
    print("Meta parameters:", [
        name for name, p in model.named_parameters() if p.is_meta
    ])
    model = model.to(device).eval()

    with torch.inference_mode():
        for start in range(0, len(samples), args.batch_size):
            batch = samples[start:start + args.batch_size]
            tensors = []
            for item in batch:
                with Image.open(item["image_path"]) as image:
                    tensors.append(model.feature_extractor.preprocess(image.convert("RGB")))
            logits = model(torch.stack(tensors).to(device))
            scores = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist()
            for item, score in zip(batch, scores):
                item["score_fake"] = float(score)
                item["predicted_label"] = int(score >= 0.5)
            print(f"\rProcessed {start + len(batch)}/{len(samples)}", end="", flush=True)
    print()

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "scores.csv").open("w", newline="", encoding="utf-8") as file:
        columns = ["dataset", "sample", "label", "path", "score_fake", "predicted_label"]
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(samples)

    metrics = {}
    for name in args.test_dataset:
        subset = [s for s in samples if s["dataset"] == name]
        y = [s["label"] for s in subset]
        scores = [s["score_fake"] for s in subset]
        pred = [s["predicted_label"] for s in subset]
        result = {
            "total": len(subset),
            "accuracy": accuracy_score(y, pred),
            "auc": roc_auc_score(y, scores) if len(set(y)) == 2 else None,
            "f1_fake_at_0.5": f1_score(y, pred, zero_division=0),
            "f1_macro_at_0.5": f1_score(y, pred, average="macro", zero_division=0),
        }
        metrics[name] = result
        auc = f"{result['auc']:.4f}" if result["auc"] is not None else "N/A"
        print(f"{name}: ACC={result['accuracy']:.4f}, AUC={auc}, "
              f"F1={result['f1_fake_at_0.5']:.4f} ({len(subset)} images)")

    (output_dir / "scores.metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved results to {output_dir}")


if __name__ == "__main__":
    main()
