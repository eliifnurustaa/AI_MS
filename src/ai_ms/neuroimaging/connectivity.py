"""Functional connectivity analysis for MS brain networks.

Computes connectivity matrices and graph-theoretic metrics used to
characterize disconnection syndromes in MS. Graph theory algorithms
detect topological differences between healthy and MS brains.
"""

import numpy as np
import networkx as nx

from ai_ms.config import BRAIN_NETWORKS


def compute_connectivity_matrix(activation: np.ndarray,
                                n_regions: int | None = None) -> np.ndarray:
    """Compute functional connectivity matrix from brain activation.

    Parcellates the cortical surface into regions and computes
    pairwise Pearson correlations (simplified to region mean signals).

    Args:
        activation: (n_vertices,) cortical activation array.
        n_regions: Number of brain parcels. Defaults to number of brain networks.

    Returns:
        (n_regions, n_regions) connectivity matrix.
    """
    if n_regions is None:
        n_regions = len(BRAIN_NETWORKS)

    n = len(activation)
    parcel_size = n // n_regions

    # Extract mean activation per parcel
    parcel_signals = []
    for i in range(n_regions):
        start = i * parcel_size
        end = min(start + parcel_size, n)
        parcel_signals.append(activation[start:end])

    # Compute correlation matrix
    conn = np.zeros((n_regions, n_regions))
    for i in range(n_regions):
        for j in range(n_regions):
            if i == j:
                conn[i, j] = 1.0
            else:
                min_len = min(len(parcel_signals[i]), len(parcel_signals[j]))
                if min_len > 1:
                    corr = np.corrcoef(parcel_signals[i][:min_len],
                                       parcel_signals[j][:min_len])[0, 1]
                    conn[i, j] = corr if not np.isnan(corr) else 0.0

    return conn


def connectivity_to_graph(conn_matrix: np.ndarray,
                          threshold: float = 0.1,
                          labels: list[str] | None = None) -> nx.Graph:
    """Convert connectivity matrix to a NetworkX graph.

    Args:
        conn_matrix: (N, N) connectivity matrix.
        threshold: Minimum absolute correlation to include an edge.
        labels: Node labels (default: brain network names).

    Returns:
        Weighted NetworkX Graph.
    """
    if labels is None:
        labels = BRAIN_NETWORKS[:conn_matrix.shape[0]]

    G = nx.Graph()
    n = conn_matrix.shape[0]

    for i in range(n):
        G.add_node(i, label=labels[i] if i < len(labels) else f"Region_{i}")

    for i in range(n):
        for j in range(i + 1, n):
            weight = abs(conn_matrix[i, j])
            if weight > threshold:
                G.add_edge(i, j, weight=weight)

    return G


def compute_graph_metrics(G: nx.Graph) -> dict:
    """Compute graph-theoretic metrics for brain connectivity.

    These metrics characterize the brain network topology and
    detect disconnection patterns in MS.

    Returns:
        Dict with clustering, path length, modularity, efficiency.
    """
    metrics = {
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "density": round(nx.density(G), 4),
    }

    if G.number_of_edges() > 0:
        metrics["average_clustering"] = round(nx.average_clustering(G, weight="weight"), 4)
        metrics["transitivity"] = round(nx.transitivity(G), 4)

        if nx.is_connected(G):
            metrics["avg_path_length"] = round(nx.average_shortest_path_length(G), 4)
            metrics["global_efficiency"] = round(nx.global_efficiency(G), 4)
        else:
            # For disconnected graphs, compute on largest component
            largest_cc = max(nx.connected_components(G), key=len)
            subG = G.subgraph(largest_cc)
            metrics["avg_path_length"] = round(nx.average_shortest_path_length(subG), 4)
            metrics["global_efficiency"] = round(nx.global_efficiency(G), 4)
            metrics["n_components"] = nx.number_connected_components(G)

        # Node-level metrics
        degree_cent = nx.degree_centrality(G)
        metrics["hub_nodes"] = sorted(degree_cent.items(), key=lambda x: x[1], reverse=True)[:3]
    else:
        metrics["average_clustering"] = 0.0
        metrics["note"] = "No edges in graph (fully disconnected)"

    return metrics


def compare_healthy_vs_ms(healthy_activation: np.ndarray,
                          ms_activation: np.ndarray) -> dict:
    """Compare connectivity between healthy and MS brain states.

    MS typically shows:
    - Reduced global efficiency
    - Increased path length (disconnection)
    - Altered clustering patterns
    - Reduced inter-network connectivity
    """
    conn_healthy = compute_connectivity_matrix(healthy_activation)
    conn_ms = compute_connectivity_matrix(ms_activation)

    G_healthy = connectivity_to_graph(conn_healthy)
    G_ms = connectivity_to_graph(conn_ms)

    metrics_healthy = compute_graph_metrics(G_healthy)
    metrics_ms = compute_graph_metrics(G_ms)

    # Compute differences
    comparison = {
        "healthy": metrics_healthy,
        "ms": metrics_ms,
        "differences": {},
    }

    for key in ["density", "average_clustering", "global_efficiency"]:
        if key in metrics_healthy and key in metrics_ms:
            diff = metrics_ms[key] - metrics_healthy[key]
            comparison["differences"][key] = round(diff, 4)

    # Connectivity matrix difference
    comparison["connectivity_change_mean"] = round(
        float(np.mean(np.abs(conn_ms - conn_healthy))), 4)

    return comparison
