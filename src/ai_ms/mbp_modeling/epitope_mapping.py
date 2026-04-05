"""Immunodominant epitope identification for MBP in MS.

Maps T-cell and B-cell epitopes on MBP, with focus on the
MBP85-99 region that is the primary target of autoreactive
T cells in HLA-DRB1*15:01 positive MS patients.
"""

from dataclasses import dataclass

import numpy as np

from ai_ms.config import MBP_IMMUNODOMINANT_EPITOPE


@dataclass
class Epitope:
    """Represents an immunological epitope on MBP."""
    name: str
    start: int
    end: int
    sequence: str
    epitope_type: str  # "T-cell" or "B-cell"
    hla_restriction: str
    immunodominance_score: float  # 0-1
    pathogenicity: str  # "high", "moderate", "low"


# Known MBP epitopes relevant to MS
MBP_EPITOPES = [
    Epitope("MBP13-32", 13, 32, "SKYLATASTMDHARHGFLPR", "T-cell",
            "HLA-DR2", 0.6, "moderate"),
    Epitope("MBP83-99", 83, 99, "ENPVVHFFKNIVTPRT", "T-cell",
            "HLA-DRB1*15:01", 1.0, "high"),
    Epitope("MBP85-99", 85, 99, "PVVHFFKNIVTPRT", "T-cell",
            "HLA-DRB1*15:01", 0.95, "high"),
    Epitope("MBP111-129", 111, 129, "LSRFSWGAEGQRPGFGYGG", "T-cell",
            "HLA-DR4", 0.5, "moderate"),
    Epitope("MBP143-168", 143, 168, "GVDAQGTLSKIFKLGGRDSRSGSPMA", "T-cell",
            "HLA-DRB1*04:01", 0.4, "low"),
    Epitope("MBP1-11", 1, 11, "MASQKRPSQRH", "B-cell",
            "N/A", 0.3, "low"),
]


def map_epitopes_on_sequence(sequence: str) -> list[dict]:
    """Map all known epitopes onto an MBP sequence.

    Returns:
        List of epitope annotations with position and properties.
    """
    results = []
    for ep in MBP_EPITOPES:
        # Check if epitope region falls within the sequence
        if ep.end <= len(sequence):
            results.append({
                "name": ep.name,
                "start": ep.start,
                "end": ep.end,
                "sequence": ep.sequence,
                "type": ep.epitope_type,
                "hla_restriction": ep.hla_restriction,
                "immunodominance": ep.immunodominance_score,
                "pathogenicity": ep.pathogenicity,
                "is_immunodominant": ep.immunodominance_score >= 0.9,
            })
    return results


def compute_epitope_density(sequence_length: int,
                            epitopes: list[dict] | None = None) -> np.ndarray:
    """Compute per-residue epitope density score.

    Residues within multiple overlapping epitopes have higher scores.

    Returns:
        (N,) array of epitope density (0-1).
    """
    if epitopes is None:
        epitopes = [{"start": e.start, "end": e.end, "immunodominance": e.immunodominance_score}
                    for e in MBP_EPITOPES]

    density = np.zeros(sequence_length)
    for ep in epitopes:
        start = ep["start"] - 1  # 0-indexed
        end = min(ep["end"], sequence_length)
        weight = ep.get("immunodominance", 0.5)
        density[start:end] += weight

    # Normalize
    max_val = density.max()
    if max_val > 0:
        density /= max_val

    return density


def identify_immunodominant_region(sequence: str) -> dict:
    """Identify the primary immunodominant region for MS.

    The MBP85-99 peptide is the key immunodominant determinant
    recognized by pathogenic T cells restricted to HLA-DRB1*15:01.

    Returns:
        Dict with immunodominant region details.
    """
    ep = MBP_IMMUNODOMINANT_EPITOPE
    region_seq = sequence[ep["start"] - 1:ep["end"]]

    return {
        "name": ep["name"],
        "residues": f"{ep['start']}-{ep['end']}",
        "sequence": region_seq,
        "hla_restriction": "HLA-DRB1*15:01 (HLA-DR2)",
        "anchor_residues": {
            "P1": {"position": 85, "residue": "Val", "role": "MHC anchor"},
            "P4": {"position": 89, "residue": "Phe", "role": "MHC anchor (P4 pocket)"},
        },
        "tcr_contact_residues": {
            "P2": {"position": 86, "residue": "His"},
            "P3": {"position": 87, "residue": "Phe"},
            "P5": {"position": 90, "residue": "Lys"},
        },
        "pathogenicity": "Highest - primary target of autoreactive CD4+ T cells in MS",
    }
