"""MBP protein-protein interaction (PPI) network.

MBP is not just a passive insulator - it participates in a vast PPI
network regulating myelinogenesis, RNA biology, and cell signaling.
Key interaction partners include STAU1, TDP-43, hnRNP A0, Ddx28, CTNND1.
"""

from dataclasses import dataclass

import networkx as nx
import numpy as np


@dataclass
class ProteinInteraction:
    """A protein-protein interaction involving MBP."""
    partner: str
    partner_full_name: str
    interaction_type: str
    biological_function: str
    evidence: str
    confidence: float  # 0-1


# MBP interaction partners from the literature
MBP_INTERACTIONS = [
    ProteinInteraction(
        "STAU1", "Staufen Double-Stranded RNA Binding Protein 1",
        "RNA-mediated", "mRNA transport and translational regulation in oligodendrocytes",
        "Co-immunoprecipitation", 0.9,
    ),
    ProteinInteraction(
        "TDP-43", "TAR DNA-Binding Protein 43",
        "RNA-binding", "Gene expression regulation and RNA processing",
        "Proximity ligation assay", 0.85,
    ),
    ProteinInteraction(
        "hnRNP_A0", "Heterogeneous Nuclear Ribonucleoprotein A0",
        "RNA-binding", "Translational machinery regulation",
        "Yeast two-hybrid + co-IP", 0.8,
    ),
    ProteinInteraction(
        "Ddx28", "DEAD-Box Helicase 28",
        "Enzymatic", "RNA helicase activity in mitochondrial RNA processing",
        "Mass spectrometry", 0.75,
    ),
    ProteinInteraction(
        "CTNND1", "Catenin Delta 1 (p120-catenin)",
        "Cell adhesion", "Intercellular interactions in Schwann cells and oligodendrocytes",
        "Co-immunoprecipitation", 0.7,
    ),
    ProteinInteraction(
        "SH3GL3", "SH3 Domain Containing GRB2-Like 3 (Endophilin A3)",
        "Membrane dynamics", "Endocytosis and membrane remodeling during myelination",
        "Affinity purification-MS", 0.65,
    ),
    ProteinInteraction(
        "Actin", "Beta-Actin (ACTB)",
        "Cytoskeletal", "Cytoskeletal organization during oligodendrocyte process extension",
        "Co-sedimentation assay", 0.9,
    ),
    ProteinInteraction(
        "Calmodulin", "Calmodulin (CALM1)",
        "Calcium signaling", "Calcium-dependent regulation of MBP-membrane interactions",
        "ITC binding assay", 0.85,
    ),
]


def build_mbp_interaction_network() -> nx.Graph:
    """Build a NetworkX graph of MBP's protein interaction network.

    Returns:
        NetworkX Graph with MBP at center and interaction partners.
    """
    G = nx.Graph()

    # Add MBP as central node
    G.add_node("MBP", node_type="autoantigen", full_name="Myelin Basic Protein",
               is_idp=True, role="central")

    # Add interaction partners
    for interaction in MBP_INTERACTIONS:
        G.add_node(interaction.partner,
                   node_type="interactor",
                   full_name=interaction.partner_full_name,
                   function=interaction.biological_function)
        G.add_edge("MBP", interaction.partner,
                   interaction_type=interaction.interaction_type,
                   confidence=interaction.confidence,
                   evidence=interaction.evidence)

    return G


def analyze_interaction_network(G: nx.Graph) -> dict:
    """Analyze the MBP interaction network using graph metrics.

    Returns:
        Dict with network statistics and centrality measures.
    """
    return {
        "num_nodes": G.number_of_nodes(),
        "num_edges": G.number_of_edges(),
        "density": round(nx.density(G), 4),
        "degree_centrality": {
            node: round(val, 4)
            for node, val in sorted(
                nx.degree_centrality(G).items(),
                key=lambda x: x[1], reverse=True
            )
        },
        "betweenness_centrality": {
            node: round(val, 4)
            for node, val in sorted(
                nx.betweenness_centrality(G).items(),
                key=lambda x: x[1], reverse=True
            )
        },
        "functional_categories": _categorize_interactions(),
    }


def _categorize_interactions() -> dict[str, list[str]]:
    """Group MBP interactions by functional category."""
    categories = {}
    for interaction in MBP_INTERACTIONS:
        cat = interaction.interaction_type
        if cat not in categories:
            categories[cat] = []
        categories[cat].append(interaction.partner)
    return categories
