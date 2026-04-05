"""Common plotting theme and helpers for the AI-MS framework."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Color palette for the project
COLORS = {
    "alphafold2": "#4285F4",    # Google blue
    "esmfold": "#0668E1",       # Meta blue
    "omegafold": "#34A853",     # Green
    "ms_aggressive": "#EA4335", # Red
    "ms_stable": "#34A853",     # Green
    "oligodendrocyte": "#9C27B0",  # Purple
    "macrophage": "#FF9800",       # Orange
    "bridge": "#F44336",           # Red
    "myelin": "#2196F3",        # Blue
    "lesion": "#FF5722",        # Deep orange
    "healthy": "#4CAF50",       # Green
}


def setup_plot_style():
    """Apply consistent plotting style across all modules."""
    plt.rcParams.update({
        "figure.figsize": (10, 6),
        "figure.dpi": 100,
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save_figure(fig: plt.Figure, filename: str, output_dir: str | Path = "figures"):
    """Save figure to disk in both PNG and SVG formats."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{filename}.png", bbox_inches="tight", dpi=150)
    fig.savefig(output_dir / f"{filename}.svg", bbox_inches="tight")


def create_radar_chart(categories: list[str], values_dict: dict[str, list[float]],
                       title: str = "") -> plt.Figure:
    """Create a radar/spider chart for multi-metric comparison.

    Args:
        categories: Metric names.
        values_dict: {model_name: [values]} mapping.
        title: Chart title.

    Returns:
        matplotlib Figure.
    """
    setup_plot_style()
    n = len(categories)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    color_map = {
        "AlphaFold2": COLORS["alphafold2"],
        "ESMFold": COLORS["esmfold"],
        "OmegaFold": COLORS["omegafold"],
    }

    for name, values in values_dict.items():
        vals = values + values[:1]
        color = color_map.get(name, "#333333")
        ax.plot(angles, vals, "o-", linewidth=2, label=name, color=color)
        ax.fill(angles, vals, alpha=0.1, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    ax.set_title(title, size=16, y=1.1)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))

    return fig
