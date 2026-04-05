"""Visualization for MS subtype classification results."""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay

from ai_ms.utils.plotting import setup_plot_style, COLORS


def plot_feature_importances(importances: dict[str, float]) -> plt.Figure:
    """Plot feature importance from the subtype classifier."""
    setup_plot_style()

    features = list(importances.keys())
    values = list(importances.values())

    # Pretty labels
    label_map = {
        "snfl_pg_ml": "sNfL (pg/mL)",
        "corpus_callosum_damage_score": "Corpus Callosum\nDamage",
        "t2_lesion_count": "T2 Lesion Count",
        "edss_score": "EDSS Score",
        "disease_duration_years": "Disease Duration\n(years)",
        "age": "Age",
    }
    labels = [label_map.get(f, f) for f in features]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(labels[::-1], values[::-1],
                   color=[COLORS["ms_aggressive"] if v > 0.15 else COLORS["myelin"]
                          for v in values[::-1]],
                   edgecolor="white")

    for bar, val in zip(bars, values[::-1]):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=10)

    ax.set_xlabel("Feature Importance (Gini)")
    ax.set_title("MS Biological Subtype Classifier\nFeature Importances",
                 fontweight="bold")
    fig.tight_layout()
    return fig


def plot_subtype_distribution(df) -> plt.Figure:
    """Plot sNfL distribution by MS subtype."""
    setup_plot_style()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # sNfL distribution
    ax = axes[0]
    for subtype, color, label in [("aggressive", COLORS["ms_aggressive"], "Aggressive"),
                                   ("stable", COLORS["ms_stable"], "Stable")]:
        data = df[df["subtype"] == subtype]["snfl_pg_ml"]
        ax.hist(data, bins=20, alpha=0.6, color=color, label=label, edgecolor="white")
    ax.set_xlabel("sNfL (pg/mL)")
    ax.set_ylabel("Count")
    ax.set_title("sNfL Distribution by Subtype", fontweight="bold")
    ax.legend()

    # Corpus callosum damage vs sNfL scatter
    ax = axes[1]
    for subtype, color, label in [("aggressive", COLORS["ms_aggressive"], "Aggressive"),
                                   ("stable", COLORS["ms_stable"], "Stable")]:
        mask = df["subtype"] == subtype
        ax.scatter(df[mask]["snfl_pg_ml"], df[mask]["corpus_callosum_damage_score"],
                   c=color, alpha=0.6, label=label, edgecolors="black", linewidth=0.5)
    ax.set_xlabel("sNfL (pg/mL)")
    ax.set_ylabel("Corpus Callosum Damage Score")
    ax.set_title("sNfL vs CC Damage by Subtype", fontweight="bold")
    ax.legend()

    fig.suptitle("MS Biological Subtype Analysis", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm: np.ndarray,
                          labels: list[str] = None) -> plt.Figure:
    """Plot confusion matrix."""
    setup_plot_style()
    if labels is None:
        labels = ["Stable", "Aggressive"]

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues", aspect="equal")

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=16, fontweight="bold",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")

    ax.set_title("Confusion Matrix\nMS Subtype Classification", fontweight="bold")
    plt.colorbar(im)
    fig.tight_layout()
    return fig
