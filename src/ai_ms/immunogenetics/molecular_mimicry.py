"""Molecular mimicry analysis for MS autoimmunity.

Tests whether structural similarities between myelin proteins and
other self-antigens (AQP4, AQP5) could explain T-cell cross-reactivity
through the molecular mimicry hypothesis.
"""

from dataclasses import dataclass

import numpy as np
from ai_ms.protein_structure.sequences import (
    MBP_85_99_PEPTIDE,
    MOG_EXTRACELLULAR,
    AQP4_PARTIAL,
)


@dataclass
class MimicryResult:
    """Result of molecular mimicry analysis between two peptides."""
    peptide_a: str
    peptide_b: str
    sequence_identity: float
    physicochemical_similarity: float
    cross_reactivity_risk: str  # "high", "moderate", "low"


# Amino acid similarity matrix (simplified BLOSUM-like)
_AA_GROUPS = {
    "hydrophobic": set("AVILMFYW"),
    "polar": set("STNQ"),
    "positive": set("KRH"),
    "negative": set("DE"),
    "special": set("CGP"),
}


def compute_sequence_identity(seq1: str, seq2: str) -> float:
    """Compute pairwise sequence identity between two aligned sequences.

    Uses the shorter sequence length for normalization.
    """
    min_len = min(len(seq1), len(seq2))
    if min_len == 0:
        return 0.0
    matches = sum(a == b for a, b in zip(seq1[:min_len], seq2[:min_len]))
    return matches / min_len


def compute_physicochemical_similarity(seq1: str, seq2: str) -> float:
    """Compute physicochemical similarity based on amino acid properties.

    Two residues are considered similar if they belong to the same
    physicochemical group (hydrophobic, polar, charged, etc.).
    """
    min_len = min(len(seq1), len(seq2))
    if min_len == 0:
        return 0.0

    similar = 0
    for a, b in zip(seq1[:min_len], seq2[:min_len]):
        if a == b:
            similar += 1.0
        else:
            for group in _AA_GROUPS.values():
                if a in group and b in group:
                    similar += 0.5
                    break

    return similar / min_len


def analyze_mimicry_candidates() -> list[MimicryResult]:
    """Analyze molecular mimicry between MBP and other MS-relevant proteins.

    Tests cross-reactivity potential between:
    - MBP85-99 and MOG epitopes
    - MBP85-99 and AQP4/AQP5 epitopes (NMO-related)
    """
    mbp_peptide = MBP_85_99_PEPTIDE

    # Extract candidate epitope regions from other proteins
    candidates = [
        ("MOG_35-55", MOG_EXTRACELLULAR[34:55] if len(MOG_EXTRACELLULAR) > 55 else MOG_EXTRACELLULAR[:15]),
        ("MOG_1-20", MOG_EXTRACELLULAR[:20]),
        ("AQP4_61-80", AQP4_PARTIAL[60:80] if len(AQP4_PARTIAL) > 80 else AQP4_PARTIAL[:15]),
    ]

    results = []
    for name, candidate_seq in candidates:
        seq_id = compute_sequence_identity(mbp_peptide, candidate_seq)
        phys_sim = compute_physicochemical_similarity(mbp_peptide, candidate_seq)

        # Cross-reactivity risk assessment
        combined = 0.4 * seq_id + 0.6 * phys_sim
        risk = "high" if combined > 0.5 else ("moderate" if combined > 0.3 else "low")

        results.append(MimicryResult(
            peptide_a=f"MBP85-99 ({mbp_peptide})",
            peptide_b=f"{name} ({candidate_seq[:15]}...)",
            sequence_identity=round(seq_id, 3),
            physicochemical_similarity=round(phys_sim, 3),
            cross_reactivity_risk=risk,
        ))

    return results


def explain_mimicry_hypothesis() -> dict:
    """Explain the molecular mimicry hypothesis in MS context."""
    return {
        "hypothesis": (
            "Molecular mimicry proposes that structural similarities between "
            "microbial antigens and self-proteins (e.g., MBP, MOG) can activate "
            "autoreactive T cells that cross-react with myelin components."
        ),
        "ms_relevance": (
            "In MS, T cells initially primed against viral or bacterial peptides "
            "may recognize MBP/MOG epitopes presented by HLA-DR2, triggering "
            "demyelination through cross-reactivity."
        ),
        "af3_application": (
            "AlphaFold 3 can model peptide-MHC-TCR trimolecular complexes to "
            "predict cross-reactivity between MBP, MOG, Neurofilament, and "
            "potential viral mimics at atomic resolution."
        ),
        "key_examples": [
            "EBV EBNA-1 → potential MBP cross-reactivity",
            "AQP5 → AQP4 cross-reactivity (Sjögren → NMO spectrum)",
            "MOG → MBP epitope sharing in progressive MS",
        ],
    }
