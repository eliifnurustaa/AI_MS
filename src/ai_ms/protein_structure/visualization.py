"""Visualization tools for protein structure comparison."""

import numpy as np
import matplotlib.pyplot as plt

from ai_ms.config import BENCHMARK_METRICS
from ai_ms.utils.plotting import setup_plot_style, COLORS, create_radar_chart


def plot_model_comparison_bars() -> plt.Figure:
    """Create bar chart comparing AF2, ESMFold, and OmegaFold metrics."""
    setup_plot_style()

    models = list(BENCHMARK_METRICS.keys())
    metrics = {
        "TM-Score": [BENCHMARK_METRICS[m]["median_tm_score"] for m in models],
        "GDT-TS (%)": [BENCHMARK_METRICS[m]["median_gdt_ts"] for m in models],
        "pLDDT": [BENCHMARK_METRICS[m]["median_plddt"] for m in models],
    }

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    colors = [COLORS["alphafold2"], COLORS["esmfold"], COLORS["omegafold"]]

    for ax, (metric_name, values) in zip(axes, metrics.items()):
        bars = ax.bar(models, values, color=colors, edgecolor="white", linewidth=1.5)
        ax.set_title(metric_name, fontweight="bold")
        ax.set_ylabel(metric_name)

        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    f"{val}", ha="center", va="bottom", fontweight="bold")

    fig.suptitle("Protein Structure Prediction Model Comparison\n"
                 "(1,337 chains, PDB July 2022-2024)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_rmsd_comparison() -> plt.Figure:
    """Create RMSD comparison chart (lower is better)."""
    setup_plot_style()

    models = list(BENCHMARK_METRICS.keys())
    rmsd_values = [BENCHMARK_METRICS[m]["median_rmsd"] for m in models]
    colors = [COLORS["alphafold2"], COLORS["esmfold"], COLORS["omegafold"]]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(models, rmsd_values, color=colors, edgecolor="white", linewidth=1.5)
    ax.set_ylabel("Median RMSD (Å)")
    ax.set_title("RMSD Comparison (Lower = Better)", fontweight="bold")
    ax.invert_yaxis()

    for bar, val in zip(bars, rmsd_values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() - 0.05,
                f"{val} Å", ha="center", va="top", fontweight="bold", color="white")

    fig.tight_layout()
    return fig


def plot_plddt_profile(plddt_scores: np.ndarray, protein_name: str = "Protein",
                       highlight_regions: list[tuple[int, int]] | None = None) -> plt.Figure:
    """Plot per-residue pLDDT confidence profile.

    Args:
        plddt_scores: Per-residue confidence scores.
        protein_name: Name for the title.
        highlight_regions: List of (start, end) tuples to highlight.
    """
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(12, 4))

    residues = np.arange(1, len(plddt_scores) + 1)

    # Color by confidence level
    colors = np.where(plddt_scores > 90, "#0053D6",
             np.where(plddt_scores > 70, "#65CBF3",
             np.where(plddt_scores > 50, "#FFDB13", "#FF7D45")))

    ax.bar(residues, plddt_scores, color=colors, width=1.0)

    if highlight_regions:
        for start, end in highlight_regions:
            ax.axvspan(start, end, alpha=0.2, color="red",
                       label=f"Region {start}-{end}")

    ax.set_xlabel("Residue Number")
    ax.set_ylabel("pLDDT Score")
    ax.set_title(f"Per-Residue Confidence: {protein_name}", fontweight="bold")
    ax.set_ylim(0, 100)
    ax.axhline(y=90, color="gray", linestyle="--", alpha=0.5, label="Very High (>90)")
    ax.axhline(y=70, color="gray", linestyle=":", alpha=0.5, label="High (>70)")
    ax.legend(loc="lower right")

    fig.tight_layout()
    return fig


def plot_speed_accuracy_tradeoff() -> plt.Figure:
    """Scatter plot showing speed vs accuracy tradeoff."""
    setup_plot_style()

    data = {
        "AlphaFold2": {"accuracy": 0.96, "speed": 1, "color": COLORS["alphafold2"]},
        "ESMFold": {"accuracy": 0.95, "speed": 20, "color": COLORS["esmfold"]},
        "OmegaFold": {"accuracy": 0.93, "speed": 15, "color": COLORS["omegafold"]},
    }

    fig, ax = plt.subplots(figsize=(8, 6))

    for name, d in data.items():
        ax.scatter(d["speed"], d["accuracy"], s=300, c=d["color"],
                   edgecolors="black", linewidth=1.5, zorder=5)
        ax.annotate(name, (d["speed"], d["accuracy"]),
                    xytext=(10, 10), textcoords="offset points",
                    fontsize=12, fontweight="bold")

    ax.set_xlabel("Relative Speed (x faster than AF2)", fontsize=12)
    ax.set_ylabel("Median TM-Score", fontsize=12)
    ax.set_title("Speed vs Accuracy Tradeoff\nProtein Structure Prediction Models",
                 fontweight="bold")
    ax.set_xlim(-1, 25)
    ax.set_ylim(0.90, 0.98)

    fig.tight_layout()
    return fig
