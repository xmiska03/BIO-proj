import json
import pandas as pd
from pathlib import Path
import degrade_datasets
import matplotlib.pyplot as plt


RESULTS_DIRECTORY = "results/preprocessed"
FIGURES_DIRECTORY = "figures"
DATASETS = ["DeepFakeFace", "HiDF"]
DEGRADATIONS = ["jpeg", "resize", "sharing", "noise"]
COLORS = ["#5D75C4", "#CA7243", "#4BAA43", "#8D5DA3"]

DEGRADATION_NAMES_DICT = {
    "jpeg": "JPEG komprese", 
    "resize": "Změna rozlišení", 
    "sharing": "Simulace opakovaného sdílení", 
    "noise": "Přidání gaussovského šumu"
}
DEGRADATION_LABELS_DICT = {
    "jpeg": sorted([f"jpeg_{x}" for x in degrade_datasets.JPEG_QUALITIES], reverse=True),
    "resize": sorted([f"resize_{x}" for x in degrade_datasets.RESIZE_PERCENTAGES], reverse=True),
    "sharing": [f"sharing_{x}" for x in degrade_datasets.SHARING_REPETITIONS],
    "noise": [f"noise_{x}" for x in degrade_datasets.NOISE_STDDEVS]
}


def load_data(dir):
    """
    @brief Loads data from all JSON files in `dir` into a pandas DataFrame.
    @param dir Directory containing the JSON files (string).
    @return DataFrame containing loaded data.
    """
    paths = list(Path(dir).rglob("*.json"))
    data = []

    for path in paths:
        with path.open("r", encoding="utf-8") as f:
            item = json.load(f)

        confusion_matrix = item.pop("confusion_matrix")
        item.update(confusion_matrix)

        data.append(item)

    return pd.DataFrame(data)


def plot_auc(df, dataset, degradation):
    degradation_name = DEGRADATION_NAMES_DICT[degradation]
    degradation_labels = ["clean"] + DEGRADATION_LABELS_DICT[degradation]
    df_to_plot = df[
        df["degradation"].isin(degradation_labels) 
        & (df["dataset"] == dataset)
    ]

    pivot = df_to_plot.pivot(
        index="degradation",
        columns="detector",
        values="auc"
    ).reindex(degradation_labels)

    pivot.plot(
        kind="bar",
        figsize=(6, 4),
        width=0.6,
        rot=0,
        color=COLORS
    )

    plt.xlabel(degradation_name)
    plt.ylabel("AUC")
    plt.ylim(0, 1)
    plt.title(f"{dataset}, {degradation_name} - AUC")
    plt.legend(title="detektor", loc="lower left")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    path = Path(f"{FIGURES_DIRECTORY}/AUC_{dataset}_{degradation}.pdf")
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, bbox_inches="tight")


def main():
    df = load_data(RESULTS_DIRECTORY)
    print(df["preprocessing_failed"].describe())

    for dataset in DATASETS:
        for degradation in DEGRADATIONS:
            plot_auc(df, dataset, degradation)

    

if __name__ == "__main__":
    main()