"""Brain connectivity and activation map visualization."""

import numpy as np
import matplotlib.pyplot as plt

from ai_ms.config import BRAIN_NETWORKS
from ai_ms.utils.plotting import setup_plot_style, COLORS


def plot_brain_activation(activation: np.ndarray, title: str = "Brain Activation",
                          lesion_mask: np.ndarray | None = None) -> plt.Figure:
    """Plot 1D cortical activation as a heatmap-style bar.

    Args:
        activation: (n_vertices,) cortical activation.
        title: Plot title.
        lesion_mask: Optional lesion mask to highlight.
    """
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(14, 3))

    n = len(activation)
    x = np.arange(n)

    # Plot as image for smooth heatmap
    ax.imshow(activation.reshape(1, -1), aspect="auto", cmap="hot",
              vmin=0, vmax=1, extent=[0, n, 0, 1])

    if lesion_mask is not None:
        lesion_indices = np.where(lesion_mask)[0]
        if len(lesion_indices) > 0:
            ax.axvspan(lesion_indices[0], lesion_indices[-1], alpha=0.3,
                       color="cyan", label="MS Lesion")
            ax.legend(loc="upper right")

    # Mark brain networks
    vertices_per_network = n // len(BRAIN_NETWORKS)
    for i, name in enumerate(BRAIN_NETWORKS):
        center = (i + 0.5) * vertices_per_network
        ax.axvline(x=(i + 1) * vertices_per_network, color="white",
                   linewidth=0.5, alpha=0.5)
        short_name = name.split("(")[0].strip()[:15]
        ax.text(center, 1.15, short_name, ha="center", fontsize=7,
                rotation=0, transform=ax.get_xaxis_transform())

    ax.set_xlabel("Cortical Vertex")
    ax.set_ylabel("")
    ax.set_title(title, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_connectivity_matrix(conn_matrix: np.ndarray,
                             labels: list[str] | None = None,
                             title: str = "Functional Connectivity") -> plt.Figure:
    """Plot functional connectivity matrix as a heatmap."""
    setup_plot_style()

    if labels is None:
        labels = [n.split("(")[0].strip()[:15] for n in BRAIN_NETWORKS[:conn_matrix.shape[0]]]

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(conn_matrix, cmap="RdBu_r", vmin=-1, vmax=1, aspect="equal")

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)

    # Add correlation values
    for i in range(conn_matrix.shape[0]):
        for j in range(conn_matrix.shape[1]):
            ax.text(j, i, f"{conn_matrix[i, j]:.2f}",
                    ha="center", va="center", fontsize=8,
                    color="white" if abs(conn_matrix[i, j]) > 0.5 else "black")

    plt.colorbar(im, label="Correlation")
    ax.set_title(title, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_reorganization_comparison(original: np.ndarray, lesioned: np.ndarray,
                                   compensated: np.ndarray,
                                   lesion_mask: np.ndarray) -> plt.Figure:
    """Plot three-panel comparison of healthy, lesioned, and reorganized brain."""
    setup_plot_style()
    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)

    n = len(original)
    extent = [0, n, 0, 1]

    titles = ["Healthy Brain", "After MS Lesion (Demyelination)",
              "After Functional Reorganization (Neuroplasticity)"]
    data = [original, lesioned, compensated]

    for ax, d, t in zip(axes, data, titles):
        ax.imshow(d.reshape(1, -1), aspect="auto", cmap="hot",
                  vmin=0, vmax=1, extent=extent)
        ax.set_title(t, fontsize=11, fontweight="bold")
        ax.set_ylabel("")

        # Highlight lesion
        lesion_idx = np.where(lesion_mask)[0]
        if len(lesion_idx) > 0:
            ax.axvspan(lesion_idx[0], lesion_idx[-1], alpha=0.3,
                       color="cyan", linewidth=2)

    axes[-1].set_xlabel("Cortical Vertex")

    fig.suptitle("MS Lesion Impact & Brain Functional Reorganization\n"
                 "(TRIBE v2 In-Silico Simulation)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig
