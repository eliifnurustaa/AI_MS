"""Network graph visualization for PPI analysis."""

import networkx as nx
import matplotlib.pyplot as plt
import numpy as np

from ai_ms.utils.plotting import setup_plot_style, COLORS


def plot_ppi_network(G: nx.Graph, bridge_proteins: list[str] | None = None,
                     title: str = "Oligodendrocyte-Macrophage PPI Network") -> plt.Figure:
    """Visualize the bipartite PPI network with bridge proteins highlighted.

    Args:
        G: PPI network graph.
        bridge_proteins: List of bridge protein names to highlight.
        title: Plot title.
    """
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(14, 10))

    cell_types = nx.get_node_attributes(G, "cell_type")
    if bridge_proteins is None:
        bridge_proteins = [n for n in G.nodes() if cell_types.get(n) == "bridge"]

    # Node colors by cell type
    node_colors = []
    node_sizes = []
    for node in G.nodes():
        ct = cell_types.get(node, "unknown")
        if node in bridge_proteins:
            node_colors.append(COLORS["bridge"])
            node_sizes.append(800)
        elif ct == "oligodendrocyte":
            node_colors.append(COLORS["oligodendrocyte"])
            node_sizes.append(500)
        elif ct == "macrophage":
            node_colors.append(COLORS["macrophage"])
            node_sizes.append(500)
        else:
            node_colors.append("#999999")
            node_sizes.append(400)

    # Layout
    pos = nx.spring_layout(G, seed=42, k=2.0)

    # Draw edges
    edge_types = nx.get_edge_attributes(G, "interaction_type")
    for edge in G.edges():
        etype = edge_types.get(edge, "")
        color = "#CCCCCC"
        style = "solid"
        if "bridge" in etype:
            color = "#FF9800"
            style = "dashed"
        ax.plot([pos[edge[0]][0], pos[edge[1]][0]],
                [pos[edge[0]][1], pos[edge[1]][1]],
                color=color, alpha=0.4, linewidth=0.8, linestyle=style)

    # Draw nodes
    for i, node in enumerate(G.nodes()):
        ax.scatter(pos[node][0], pos[node][1], s=node_sizes[i],
                   c=node_colors[i], edgecolors="black", linewidth=1, zorder=5)
        ax.annotate(node, pos[node], fontsize=7, ha="center", va="bottom",
                    xytext=(0, 8), textcoords="offset points", fontweight="bold")

    # Legend
    import matplotlib.patches as mpatches
    legend_elements = [
        mpatches.Patch(facecolor=COLORS["oligodendrocyte"], label="Oligodendrocyte"),
        mpatches.Patch(facecolor=COLORS["macrophage"], label="Macrophage"),
        mpatches.Patch(facecolor=COLORS["bridge"], label="Bridge Protein"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=10)

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.axis("off")
    fig.tight_layout()
    return fig


def plot_ois_ranking(ois_data: list[dict], top_k: int = 10) -> plt.Figure:
    """Plot Overall Importance Score ranking of bridge proteins."""
    setup_plot_style()

    data = sorted(ois_data, key=lambda x: x["ois"], reverse=True)[:top_k]
    proteins = [d["protein"] for d in data]
    scores = [d["ois"] for d in data]
    is_bridge = [d.get("is_bridge", False) for d in data]

    colors = [COLORS["bridge"] if b else "#999999" for b in is_bridge]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(proteins[::-1], scores[::-1], color=colors[::-1],
                   edgecolor="white", height=0.7)
    ax.set_xlabel("Overall Importance Score (OIS)")
    ax.set_title("BriFin Bridge Protein Detection\nOligodendrocyte-Macrophage Network",
                 fontweight="bold")

    for bar, score in zip(bars, scores[::-1]):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{score:.3f}", va="center", fontsize=9)

    fig.tight_layout()
    return fig
