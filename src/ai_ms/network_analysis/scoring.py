"""Overall Importance Score (OIS) calculation for bridge proteins.

Implements the BriFin scoring system that combines multiple centrality
metrics and validates against known MS-associated proteins.
"""

import numpy as np
import pandas as pd
import networkx as nx

from ai_ms.config import BRIFIN_BRIDGE_PROTEINS


def compute_ois(G: nx.Graph, alpha_values: list[float] | None = None) -> pd.DataFrame:
    """Compute Overall Importance Score across multiple alpha parametrizations.

    BriFin's OIS combines PageRank and Betweenness centrality with
    parametric weighting. The report shows that 77-100% of detected
    bridge proteins were previously associated with MS in literature.

    Args:
        G: PPI network graph.
        alpha_values: List of alpha weights to test (default: 0.1 to 0.9).

    Returns:
        DataFrame with OIS scores per protein per alpha value.
    """
    if alpha_values is None:
        alpha_values = [0.1, 0.3, 0.5, 0.7, 0.9]

    pagerank = nx.pagerank(G, alpha=0.85)
    betweenness = nx.betweenness_centrality(G)

    pr_max = max(pagerank.values()) or 1
    bt_max = max(betweenness.values()) or 1

    rows = []
    for node in G.nodes():
        pr = pagerank.get(node, 0) / pr_max
        bt = betweenness.get(node, 0) / bt_max

        row = {"protein": node}
        for alpha in alpha_values:
            ois = alpha * pr + (1 - alpha) * bt
            row[f"OIS_alpha={alpha}"] = round(ois, 4)

        row["mean_OIS"] = round(np.mean([row[f"OIS_alpha={a}"] for a in alpha_values]), 4)
        row["pagerank_norm"] = round(pr, 4)
        row["betweenness_norm"] = round(bt, 4)
        rows.append(row)

    df = pd.DataFrame(rows)
    df = df.sort_values("mean_OIS", ascending=False).reset_index(drop=True)
    return df


def validate_against_literature(detected_bridges: list[str]) -> dict:
    """Validate detected bridge proteins against known MS associations.

    BriFin validation showed 77-100% of detected bridges were
    previously reported in MS literature.

    Args:
        detected_bridges: List of detected bridge protein symbols.

    Returns:
        Validation report with overlap statistics.
    """
    known_ms_proteins = {p["symbol"] for p in BRIFIN_BRIDGE_PROTEINS}

    # Extended set of MS-associated proteins from literature
    literature_ms_proteins = known_ms_proteins | {
        "TNF", "IL6", "IL1B", "MBP", "MOG", "PLP1", "MAG",
        "ITGAM", "CD68", "MMP9", "TGFB1", "CXCL10", "CCL2",
        "STAT3", "NFE2L2", "SOD2", "HIF1A",
    }

    overlap = set(detected_bridges) & literature_ms_proteins
    known_overlap = set(detected_bridges) & known_ms_proteins

    return {
        "detected_count": len(detected_bridges),
        "literature_validated_count": len(overlap),
        "literature_validation_pct": round(len(overlap) / max(len(detected_bridges), 1) * 100, 1),
        "brifin_known_overlap": list(known_overlap),
        "brifin_known_overlap_pct": round(len(known_overlap) / max(len(detected_bridges), 1) * 100, 1),
        "novel_candidates": list(set(detected_bridges) - literature_ms_proteins),
        "reference": "Yazıcı et al., Bilkent University - BriFin model",
    }


def get_clinical_validation_data() -> pd.DataFrame:
    """Return clinical qRT-PCR validation data from BriFin study.

    The study validated BriFin predictions using qRT-PCR on PBMCs
    from 8 RRMS patients and 7 healthy controls.
    HSP90AA1 and TFRC showed significantly reduced expression in MS.
    """
    return pd.DataFrame([
        {
            "protein": "HSP90AA1",
            "ms_expression_change": "decreased",
            "p_value": 0.05,
            "significance": "significant",
            "sample_ms": 8,
            "sample_control": 7,
            "method": "qRT-PCR on PBMCs",
        },
        {
            "protein": "TFRC",
            "ms_expression_change": "decreased",
            "p_value": 0.001,
            "significance": "highly significant",
            "sample_ms": 8,
            "sample_control": 7,
            "method": "qRT-PCR on PBMCs",
        },
        {
            "protein": "ITGB1",
            "ms_expression_change": "altered",
            "p_value": 0.08,
            "significance": "trend",
            "sample_ms": 8,
            "sample_control": 7,
            "method": "qRT-PCR on PBMCs",
        },
    ])
