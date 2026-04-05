"""Oligodendrocyte-macrophage PPI network construction.

Builds bipartite protein-protein interaction networks representing
the cellular interface between myelin-producing oligodendrocytes
and myelin-destroying macrophages in MS pathogenesis.
"""

import networkx as nx
import numpy as np


# Curated oligodendrocyte proteins involved in myelination
OLIGODENDROCYTE_PROTEINS = {
    "MBP": {"full_name": "Myelin Basic Protein", "function": "myelin_structure"},
    "PLP1": {"full_name": "Proteolipid Protein 1", "function": "myelin_structure"},
    "MOG": {"full_name": "Myelin Oligodendrocyte Glycoprotein", "function": "myelin_surface"},
    "MAG": {"full_name": "Myelin Associated Glycoprotein", "function": "axon_signaling"},
    "CNP": {"full_name": "2',3'-Cyclic-nucleotide 3'-phosphodiesterase", "function": "myelin_integrity"},
    "SOX10": {"full_name": "SRY-Box Transcription Factor 10", "function": "differentiation"},
    "OLIG2": {"full_name": "Oligodendrocyte Transcription Factor 2", "function": "differentiation"},
    "NKX2-2": {"full_name": "NK2 Homeobox 2", "function": "differentiation"},
    "CLDN11": {"full_name": "Claudin-11", "function": "tight_junctions"},
    "SIRT2": {"full_name": "Sirtuin 2", "function": "myelin_wrapping"},
    "BCAS1": {"full_name": "Breast Carcinoma Amplified Sequence 1", "function": "myelination_marker"},
    "GALC": {"full_name": "Galactosylceramidase", "function": "lipid_metabolism"},
}

# Curated macrophage/immune proteins involved in demyelination
MACROPHAGE_PROTEINS = {
    "CD68": {"full_name": "CD68 Macrosialin", "function": "phagocytosis"},
    "CD14": {"full_name": "CD14 Monocyte Marker", "function": "innate_immunity"},
    "ITGAM": {"full_name": "Integrin Alpha M (CD11b)", "function": "adhesion"},
    "TNF": {"full_name": "Tumor Necrosis Factor Alpha", "function": "inflammation"},
    "IL1B": {"full_name": "Interleukin 1 Beta", "function": "inflammation"},
    "IL6": {"full_name": "Interleukin 6", "function": "inflammation"},
    "TGFB1": {"full_name": "Transforming Growth Factor Beta 1", "function": "immunoregulation"},
    "MMP9": {"full_name": "Matrix Metalloproteinase 9", "function": "tissue_degradation"},
    "FCGR1A": {"full_name": "Fc Gamma Receptor 1A", "function": "antibody_response"},
    "TLR4": {"full_name": "Toll-Like Receptor 4", "function": "pathogen_recognition"},
    "NOS2": {"full_name": "Nitric Oxide Synthase 2", "function": "oxidative_damage"},
    "CSF1R": {"full_name": "Colony Stimulating Factor 1 Receptor", "function": "macrophage_survival"},
}

# Known/putative bridge proteins (shared signaling intermediaries)
BRIDGE_PROTEINS = {
    "ITGB1": {"full_name": "Integrin Beta-1", "cell_type": "bridge"},
    "HSP90AA1": {"full_name": "Heat Shock Protein 90-alpha", "cell_type": "bridge"},
    "TFRC": {"full_name": "Transferrin Receptor Protein 1", "cell_type": "bridge"},
    "APP": {"full_name": "Amyloid Precursor Protein", "cell_type": "bridge"},
    "PKM": {"full_name": "Pyruvate Kinase M", "cell_type": "bridge"},
    "ACTB": {"full_name": "Beta-Actin", "cell_type": "bridge"},
    "GAPDH": {"full_name": "Glyceraldehyde-3-Phosphate Dehydrogenase", "cell_type": "bridge"},
    "HSPA8": {"full_name": "Heat Shock Cognate 71 kDa", "cell_type": "bridge"},
}


def build_oligodendrocyte_macrophage_network(seed: int = 42) -> nx.Graph:
    """Build a bipartite PPI network between oligodendrocytes and macrophages.

    Bridge proteins serve as intermediaries connecting the two cell types.
    This models the cellular interface where demyelination occurs.

    Args:
        seed: Random seed for synthetic interaction generation.

    Returns:
        NetworkX Graph with cell_type node attributes.
    """
    rng = np.random.default_rng(seed)
    G = nx.Graph()

    # Add oligodendrocyte proteins
    for name, info in OLIGODENDROCYTE_PROTEINS.items():
        G.add_node(name, cell_type="oligodendrocyte", **info)

    # Add macrophage proteins
    for name, info in MACROPHAGE_PROTEINS.items():
        G.add_node(name, cell_type="macrophage", **info)

    # Add bridge proteins
    for name, info in BRIDGE_PROTEINS.items():
        G.add_node(name, **info)

    # Intra-oligodendrocyte interactions
    oligo_pairs = [
        ("MBP", "PLP1"), ("MBP", "CNP"), ("SOX10", "OLIG2"),
        ("SOX10", "MBP"), ("MAG", "MOG"), ("SIRT2", "MBP"),
        ("NKX2-2", "OLIG2"), ("GALC", "PLP1"), ("CLDN11", "PLP1"),
        ("BCAS1", "SOX10"),
    ]
    for a, b in oligo_pairs:
        G.add_edge(a, b, interaction_type="intracellular",
                   confidence=round(rng.uniform(0.6, 1.0), 2))

    # Intra-macrophage interactions
    macro_pairs = [
        ("TNF", "IL1B"), ("TNF", "IL6"), ("CD68", "FCGR1A"),
        ("ITGAM", "CD14"), ("TLR4", "NOS2"), ("MMP9", "TNF"),
        ("CSF1R", "TGFB1"), ("IL1B", "IL6"),
    ]
    for a, b in macro_pairs:
        G.add_edge(a, b, interaction_type="intracellular",
                   confidence=round(rng.uniform(0.6, 1.0), 2))

    # Bridge protein connections (intercellular)
    bridge_oligo = [
        ("ITGB1", "MBP"), ("ITGB1", "MAG"), ("ITGB1", "PLP1"),
        ("HSP90AA1", "SOX10"), ("HSP90AA1", "MBP"), ("HSP90AA1", "CNP"),
        ("TFRC", "GALC"), ("TFRC", "MBP"),
        ("APP", "MAG"), ("APP", "MOG"),
        ("PKM", "MBP"), ("PKM", "SIRT2"),
        ("ACTB", "MBP"), ("ACTB", "CNP"),
        ("GAPDH", "PLP1"), ("HSPA8", "MBP"),
    ]
    for a, b in bridge_oligo:
        G.add_edge(a, b, interaction_type="bridge_oligo",
                   confidence=round(rng.uniform(0.5, 0.9), 2))

    bridge_macro = [
        ("ITGB1", "ITGAM"), ("ITGB1", "CD14"), ("ITGB1", "TNF"),
        ("HSP90AA1", "TLR4"), ("HSP90AA1", "TNF"), ("HSP90AA1", "NOS2"),
        ("TFRC", "CD68"), ("TFRC", "CSF1R"),
        ("APP", "TNF"), ("APP", "MMP9"),
        ("PKM", "IL6"), ("PKM", "CD68"),
        ("ACTB", "ITGAM"), ("ACTB", "CD68"),
        ("GAPDH", "IL1B"), ("HSPA8", "TLR4"),
    ]
    for a, b in bridge_macro:
        G.add_edge(a, b, interaction_type="bridge_macro",
                   confidence=round(rng.uniform(0.5, 0.9), 2))

    return G


def get_network_statistics(G: nx.Graph) -> dict:
    """Compute basic network statistics."""
    cell_types = nx.get_node_attributes(G, "cell_type")
    return {
        "total_nodes": G.number_of_nodes(),
        "total_edges": G.number_of_edges(),
        "oligodendrocyte_proteins": sum(1 for v in cell_types.values() if v == "oligodendrocyte"),
        "macrophage_proteins": sum(1 for v in cell_types.values() if v == "macrophage"),
        "bridge_proteins": sum(1 for v in cell_types.values() if v == "bridge"),
        "density": round(nx.density(G), 4),
        "average_clustering": round(nx.average_clustering(G), 4),
        "connected_components": nx.number_connected_components(G),
    }
