"""Bridge protein detection using BriFin-inspired algorithms.

BriFin (Bridge Finder) combines Integer Linear Programming (ILP),
PageRank, and Betweenness centrality to identify protein pairs that
serve as communication bridges between oligodendrocytes and macrophages.
"""

import networkx as nx
import numpy as np
from scipy.optimize import linprog


def compute_pagerank_scores(G: nx.Graph, alpha: float = 0.85) -> dict[str, float]:
    """Compute PageRank centrality for all nodes.

    PageRank identifies globally important proteins in the network.

    Args:
        G: PPI network graph.
        alpha: Damping factor (default 0.85).

    Returns:
        {protein: pagerank_score} mapping.
    """
    return nx.pagerank(G, alpha=alpha)


def compute_betweenness_scores(G: nx.Graph) -> dict[str, float]:
    """Compute Betweenness centrality for all nodes.

    Betweenness identifies proteins that serve as bottlenecks
    (bridges) in the network communication paths.
    """
    return nx.betweenness_centrality(G)


def detect_bridge_proteins(G: nx.Graph, alpha: float = 0.5,
                           top_k: int = 10) -> list[dict]:
    """Detect bridge proteins using BriFin-inspired scoring.

    Combines PageRank (global importance) and Betweenness (bottleneck role)
    into an Overall Importance Score (OIS).

    Args:
        G: PPI network graph.
        alpha: Weight for PageRank vs Betweenness (0-1).
        top_k: Number of top bridge proteins to return.

    Returns:
        List of bridge protein dicts sorted by OIS.
    """
    pagerank = compute_pagerank_scores(G)
    betweenness = compute_betweenness_scores(G)

    # Normalize scores to [0, 1]
    pr_max = max(pagerank.values()) or 1
    bt_max = max(betweenness.values()) or 1

    pr_norm = {k: v / pr_max for k, v in pagerank.items()}
    bt_norm = {k: v / bt_max for k, v in betweenness.items()}

    # Compute OIS (Overall Importance Score)
    cell_types = nx.get_node_attributes(G, "cell_type")
    results = []

    for node in G.nodes():
        cell_type = cell_types.get(node, "unknown")
        ois = alpha * pr_norm.get(node, 0) + (1 - alpha) * bt_norm.get(node, 0)

        # Identify if node connects both cell types
        neighbor_types = {cell_types.get(n, "unknown") for n in G.neighbors(node)}
        is_bridge = "oligodendrocyte" in neighbor_types and "macrophage" in neighbor_types

        results.append({
            "protein": node,
            "cell_type": cell_type,
            "pagerank": round(pr_norm.get(node, 0), 4),
            "betweenness": round(bt_norm.get(node, 0), 4),
            "ois": round(ois, 4),
            "is_bridge": is_bridge,
            "degree": G.degree(node),
            "oligo_connections": sum(1 for n in G.neighbors(node)
                                     if cell_types.get(n) == "oligodendrocyte"),
            "macro_connections": sum(1 for n in G.neighbors(node)
                                     if cell_types.get(n) == "macrophage"),
        })

    # Sort by OIS, prioritizing bridge proteins
    results.sort(key=lambda x: (x["is_bridge"], x["ois"]), reverse=True)
    return results[:top_k]


def find_complementary_bridge_pairs(G: nx.Graph, bridges: list[dict],
                                    top_k: int = 5) -> list[dict]:
    """Find complementary bridge protein pairs using ILP concepts.

    BriFin doesn't just rank individual proteins - it identifies PAIRS
    that complement each other by covering different biological pathways.

    Args:
        G: PPI network graph.
        bridges: List of bridge protein dicts from detect_bridge_proteins.
        top_k: Number of top pairs to return.

    Returns:
        List of complementary pair dicts.
    """
    bridge_names = [b["protein"] for b in bridges if b["is_bridge"]]
    if len(bridge_names) < 2:
        return []

    pairs = []
    for i in range(len(bridge_names)):
        for j in range(i + 1, len(bridge_names)):
            p1, p2 = bridge_names[i], bridge_names[j]

            # Compute complementarity: neighbors covered by pair
            n1 = set(G.neighbors(p1))
            n2 = set(G.neighbors(p2))
            union_coverage = len(n1 | n2)
            overlap = len(n1 & n2)
            complementarity = 1.0 - (overlap / max(union_coverage, 1))

            # Combined OIS
            ois1 = next((b["ois"] for b in bridges if b["protein"] == p1), 0)
            ois2 = next((b["ois"] for b in bridges if b["protein"] == p2), 0)
            combined_ois = (ois1 + ois2) / 2

            # Pair score: high OIS + high complementarity
            pair_score = 0.6 * combined_ois + 0.4 * complementarity

            pairs.append({
                "protein_1": p1,
                "protein_2": p2,
                "combined_ois": round(combined_ois, 4),
                "complementarity": round(complementarity, 4),
                "pair_score": round(pair_score, 4),
                "union_coverage": union_coverage,
                "overlap": overlap,
            })

    pairs.sort(key=lambda x: x["pair_score"], reverse=True)
    return pairs[:top_k]


def ilp_optimal_bridge_set(G: nx.Graph, max_bridges: int = 3) -> list[str]:
    """Find optimal bridge protein set using Integer Linear Programming.

    Simplified ILP formulation: maximize network coverage while
    minimizing the number of bridge proteins selected.

    Args:
        G: PPI network graph.
        max_bridges: Maximum number of bridge proteins to select.

    Returns:
        List of selected bridge protein names.
    """
    cell_types = nx.get_node_attributes(G, "cell_type")
    bridge_candidates = [n for n in G.nodes() if cell_types.get(n) == "bridge"]

    if not bridge_candidates:
        return []

    n = len(bridge_candidates)

    # Coverage vectors: for each candidate, which edges are covered
    all_edges = list(G.edges())
    m = len(all_edges)

    # Objective: maximize total coverage (minimize negative coverage)
    coverage_matrix = np.zeros((n, m))
    for i, candidate in enumerate(bridge_candidates):
        for j, (u, v) in enumerate(all_edges):
            if candidate in (u, v):
                coverage_matrix[i, j] = 1.0

    # Objective: maximize sum of unique edges covered
    c = -coverage_matrix.sum(axis=1)  # negative for minimization

    # Constraint: select at most max_bridges
    A_ub = np.ones((1, n))
    b_ub = np.array([max_bridges])

    # Bounds: 0 <= x <= 1 (LP relaxation)
    bounds = [(0, 1)] * n

    result = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")

    if result.success:
        # Select top candidates by LP solution
        selected_idx = np.argsort(-result.x)[:max_bridges]
        return [bridge_candidates[i] for i in selected_idx]

    return bridge_candidates[:max_bridges]
