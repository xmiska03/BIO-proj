"""This script generates figures for the documentation.

Usage: python scripts/visualize_results.py

Divedes the results into eight categories by dataset and type of degradation.
The following figures are created in each category:
    - AUC for every detector
    - FPR and FNR for every detector
    - preprocessing success

Also creates histograms of scores for chosen detectors, datasets and types of degradation. 

@file visualize_results.py
@author Zuzana Miškaňová (xmiska03)
"""

import json
import pandas as pd
from pathlib import Path
import degrade_datasets
import matplotlib.pyplot as plt


RESULTS_DIRECTORY = "results/preprocessed"
RESULTS_WITH_CHECK_DIRECTORY = "results/preprocessed_check"
FIGURES_DIRECTORY = "figures"
DATASETS = ["DeepFakeFace", "HiDF"]
DETECTORS = ["effort", "gend_clip", "gend_pe", "ucf"]
DEGRADATIONS = ["jpeg", "resize", "sharing", "noise"]
COLORS = ["#5D75C4", "#CA7243", "#4BAA43", "#8D5DA3"]
COLORS2 = ["#5D75C4", "#CA43BA", "#4BAA43", "#7B4934"]
DOUBLE_COLORS = ["#ABBBF5", "#435DB1", "#EAB699", "#D06A34", 
                 "#A5D8A0", "#2CA721", "#DAA9F0", "#7A3F96"]
DOUBLE_COLORS2 = ["#ABBBF5", "#435DB1", "#EA99DF", "#D034BB", 
                 "#A5D8A0", "#2CA721", "#B58E71", "#543919"]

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
DETECTOR_LABELS_DICT = {
    "effort": "Effort",
    "gend_pe": "GenD-PE",
    "gend_clip": "GenD-CLIP",
    "ucf": "UCF"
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


def plot_auc(df, dataset, degradation, with_check=False):
    """
    @brief Plots AUC for each detector and saves the figure.
    @param df DataFrame containing the data.
    @param dataset Name of the dataset to select. 
    @param degradation Type of degradation to select.
    """
    degradation_name = DEGRADATION_NAMES_DICT[degradation]
    degradation_labels = ["clean"] + DEGRADATION_LABELS_DICT[degradation]
    df_to_plot = df[
        df["degradation"].isin(degradation_labels) 
        & (df["dataset"] == dataset)
    ]
    colors = COLORS
    if with_check:
        colors = COLORS2

    pivot = df_to_plot.pivot(
        index="degradation",
        columns="detector",
        values="auc"
    ).reindex(degradation_labels)

    pivot.plot(
        kind="bar",
        figsize=(7, 4),
        width=0.6,
        rot=0,
        color=colors,
        zorder=2
    )

    plt.axhline(y=0.5, color="#CA4343", linestyle='--', zorder=1)
    plt.xlabel(degradation_name)
    plt.ylabel("AUC")
    plt.ylim(0, 1)
    plt.title(f"{dataset}, {degradation_name} - AUC")
    plt.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=4
    )
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    filename = f"AUC_{dataset}_{degradation}"
    if with_check:
        filename = filename + "_with_check"
    path = Path(f"{FIGURES_DIRECTORY}/{filename}.pdf")
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def plot_fpr_fnr(df, dataset, degradation, with_check=False):
    """
    @brief Plots FPR and FNR for each detector and saves the figure.
    @param df DataFrame containing the data.
    @param dataset Name of the dataset to select. 
    @param degradation Type of degradation to select.
    """
    degradation_name = DEGRADATION_NAMES_DICT[degradation]
    degradation_labels = ["clean"] + DEGRADATION_LABELS_DICT[degradation]
    df_to_plot = df[
        df["degradation"].isin(degradation_labels) 
        & (df["dataset"] == dataset)
    ]
    colors = DOUBLE_COLORS
    if with_check:
        colors = DOUBLE_COLORS2

    pivot = df_to_plot.pivot(
        index="degradation",
        columns="detector",
        values=["FPR", "FNR"]
    ).reindex(degradation_labels)

    pivot = pivot.swaplevel(0, 1, axis=1).sort_index(axis=1, level=0)

    pivot.plot(
        kind="bar",
        figsize=(7, 4),
        width=0.6,
        rot=0,
        color=colors,
        zorder=2
    )

    plt.axhline(y=0.5, color="#CA4343", linestyle='--', zorder=1)
    plt.xlabel(degradation_name)
    plt.ylabel("FPR a FNR")
    plt.ylim(0, 1)
    plt.title(f"{dataset}, {degradation_name} - FPR a FNR")
    plt.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=4
    )
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    filename = f"FPR_FNR_{dataset}_{degradation}"
    if with_check:
        filename = filename + "_with_check"
    path = Path(f"{FIGURES_DIRECTORY}/{filename}.pdf")
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def plot_preprocessing(df, dataset, degradation, with_check=False):
    """
    @brief Plots preprocessing success as a pie chart and saves the figure.
    @param df DataFrame containing the data.
    @param dataset Name of the dataset to select. 
    @param degradation Type of degradation to select.
    @param with_check Whether JPEG compression check was included in preprocessing.
    """
    degradation_labels = ["clean"] + DEGRADATION_LABELS_DICT[degradation]
    df_to_plot = df[
        df["degradation"].isin(degradation_labels) 
        & (df["dataset"] == dataset)
        & (df["detector"] == "effort") # choose any detector, preproc. is the same
    ]

    _, axes = plt.subplots(1, len(degradation_labels), figsize=(7, 3))
    main_color = COLORS[0]
    if with_check:
        main_color = COLORS[2]

    for ax, degr_label in zip(axes, degradation_labels):
        rate = df_to_plot[df_to_plot["degradation"] == degr_label]["preprocessed_rate"].iloc[0]
        ax.pie(
            [rate, 1 - rate],
            startangle=90,
            colors=[main_color, "white"]
        )
        ax.set_title(degr_label)

    plt.tight_layout()

    filename = f"preprocessing_{dataset}_{degradation}"
    if with_check:
        filename = filename + "_with_check"
    path = Path(f"{FIGURES_DIRECTORY}/{filename}.pdf")
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def create_accuracy_table(df, degradation):
    """
    @brief Creates a LaTeX-style table of accuracy.
    @param df DataFrame containing the data. 
    @param degradation Type of degradation to select.
    """
    degradation_labels = ["clean"] + DEGRADATION_LABELS_DICT[degradation]
    df_to_plot = df[
        df["degradation"].isin(degradation_labels)
    ]

    print(f"\n *** {degradation} *** \n")

    for degradation in degradation_labels:
        row = [degradation.replace("_", r"\_")]

        for dataset in DATASETS:
            for detector in DETECTORS:
                values = df_to_plot[
                    (df_to_plot["dataset"] == dataset) &
                    (df_to_plot["detector"] == detector) &
                    (df_to_plot["degradation"] == degradation)
                ]
                if not values.empty:
                    acc = values.iloc[0]["accuracy"] * 100
                    row.append(f"{acc:.2f}")
                else:
                    row.append("-")

        print(" & ".join(row) + r" \\")


def plot_scores(dataset, degradation_label, detector):
    df = pd.read_csv(f"results/preprocessed/{detector}/{dataset}/{degradation_label}/predictions.csv")
    real_scores = df[df["label"] == 0]["score_fake"]
    fake_scores = df[df["label"] == 1]["score_fake"]
    fig, ax = plt.subplots(figsize=(7,3))
    bins = 25

    ax.hist(
        [real_scores, fake_scores],
        bins=bins,
        range=(0, 1),
        label=["real (target=0)", "fake (target=1)"],
        color=["green", "red"],
        alpha=0.7
    )

    ax.axvline(x=0.5, color="black", linestyle="--", label="rozh. práh = 0.5")
    ax.set_xlabel("Skóre")
    ax.set_ylabel("Počet snímků")
    ax.set_ylim(0, 77)
    ax.set_title(f"{dataset}, {degradation_label}, {DETECTOR_LABELS_DICT[detector]} - rozložení skóre")
    ax.legend(loc="upper left")
    fig.tight_layout()

    path = Path(f"{FIGURES_DIRECTORY}/scores_{dataset}_{degradation_label}_{detector}.pdf")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    # part 1: visualize statistics
    
    df = load_data(RESULTS_DIRECTORY)

    df["FPR"] = df["fp"] / (df["fp"] + df["tn"])
    df["FNR"] = df["fn"] / (df["fn"] + df["tp"])
    df["preprocessed_rate"] = df["processed"] / df["total_input"]

    """
    for dataset in DATASETS:
        for degradation in DEGRADATIONS:
            plot_auc(df, dataset, degradation)
            plot_fpr_fnr(df, dataset, degradation)
            plot_preprocessing(df, dataset, degradation)

    for degradation in DEGRADATIONS:        
        create_accuracy_table(df, degradation)
        
    # part 2: visualize scores   
    # only for effort and chosen operations
    
    for degradation_label in ["clean", "jpeg_10", "resize_30", "sharing_8", "noise_40"]:
        for dataset in DATASETS:
            plot_scores(dataset, degradation_label, "effort")
    """

    # part 3: visualize statics for jpeg compression with compression check
    degradation = "jpeg"
    df_check = load_data(RESULTS_WITH_CHECK_DIRECTORY)
    
    df_check["FPR"] = df_check["fp"] / (df_check["fp"] + df_check["tn"])
    df_check["FNR"] = df_check["fn"] / (df_check["fn"] + df_check["tp"])
    df_check["preprocessed_rate"] = df_check["processed"] / df_check["total_input"]
    
    for dataset in DATASETS:
        plot_preprocessing(df_check, dataset, degradation, with_check=True)

    # create a combined dataframe and plot figures for effort and gend_pe without/with check
    df["detector"] = df["detector"].replace("effort", "effort-after-check")
    df["detector"] = df["detector"].replace("ucf", "ucf-after-check")
    df["detector"] = df["detector"].replace("gend_pe", "gend_pe-after-check")
    df["detector"] = df["detector"].replace("gend_clip", "gend_clip-after-check")
    df_combined = pd.concat([df, df_check], ignore_index=True)
    detectors_to_plot = ["effort", "effort-after-check", "gend_pe", "gend_pe-after-check"]
    df_combined_filtered = df_combined[
        df_combined["detector"].isin(detectors_to_plot)
    ]

    for dataset in DATASETS:
        plot_auc(df_combined_filtered, dataset, degradation, with_check=True)
        plot_fpr_fnr(df_combined_filtered, dataset, degradation, with_check=True)



if __name__ == "__main__":
    main()
