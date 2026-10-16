
import json
from pathlib import Path

SOURCE = Path("data")
TARGET = Path("external/DeepfakeBench/preprocessing/dataset_json")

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

for dataset_name, groups in DATASETS.items():
    dataset = {
        dataset_name: {
            f"{dataset_name}_real": {"test": {}},
            f"{dataset_name}_fake": {"test": {}},
        }
    }

    count = 0

    for folder, label in groups:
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

    assert count == 300, f"Expected 300 images for {dataset_name}, found {count}"

    output = TARGET / f"{dataset_name}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dataset, indent=2), encoding="utf-8")

    print(f"Created {output} with {count} images")
