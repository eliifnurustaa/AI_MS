"""Structural quality metrics for protein structure comparison.

Implements TM-score, RMSD, and GDT-TS calculations used to evaluate
AlphaFold2, ESMFold, and OmegaFold predictions.
"""

import numpy as np


def compute_rmsd(coords1: np.ndarray, coords2: np.ndarray) -> float:
    """Compute Root Mean Square Deviation between two coordinate sets.

    Args:
        coords1: (N, 3) array of atomic coordinates.
        coords2: (N, 3) array of atomic coordinates.

    Returns:
        RMSD in Angstroms.
    """
    if coords1.shape != coords2.shape:
        raise ValueError("Coordinate arrays must have the same shape")
    diff = coords1 - coords2
    return float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1))))


def compute_tm_score(coords1: np.ndarray, coords2: np.ndarray,
                     l_target: int | None = None) -> float:
    """Compute Template Modeling score (simplified).

    A TM-score of 1.0 indicates a perfect match. Scores above 0.5 generally
    indicate the same fold. This is a simplified implementation that captures
    the essential distance-dependent weighting.

    Args:
        coords1: (N, 3) reference coordinates.
        coords2: (N, 3) predicted coordinates (after optimal superposition).
        l_target: Target protein length for normalization. Defaults to N.

    Returns:
        TM-score between 0 and 1.
    """
    n = coords1.shape[0]
    l_target = l_target or n

    # d0 scaling factor (Zhang & Skolnick, 2004)
    d0 = 1.24 * (l_target - 15) ** (1.0 / 3.0) - 1.8
    d0 = max(d0, 0.5)

    distances = np.sqrt(np.sum((coords1 - coords2) ** 2, axis=1))
    scores = 1.0 / (1.0 + (distances / d0) ** 2)
    return float(np.sum(scores) / l_target)


def compute_gdt_ts(coords1: np.ndarray, coords2: np.ndarray) -> float:
    """Compute Global Distance Test - Total Score.

    GDT-TS is the average percentage of residues within 1, 2, 4, and 8 Å
    of their reference positions after optimal superposition.

    Args:
        coords1: (N, 3) reference coordinates.
        coords2: (N, 3) predicted coordinates.

    Returns:
        GDT-TS as a percentage (0-100).
    """
    distances = np.sqrt(np.sum((coords1 - coords2) ** 2, axis=1))
    n = len(distances)
    thresholds = [1.0, 2.0, 4.0, 8.0]
    percentages = [np.sum(distances <= t) / n * 100 for t in thresholds]
    return float(np.mean(percentages))


def compute_plddt_confidence(plddt_scores: np.ndarray) -> dict:
    """Categorize pLDDT confidence scores.

    AlphaFold2 and ESMFold output per-residue confidence scores (pLDDT)
    ranging from 0-100:
        - Very high (>90): Well-resolved regions
        - High (70-90): Generally reliable
        - Low (50-70): Caution, possible disorder
        - Very low (<50): Likely disordered or unresolved

    Args:
        plddt_scores: Array of per-residue pLDDT values.

    Returns:
        Dictionary with percentage of residues in each confidence category.
    """
    n = len(plddt_scores)
    return {
        "very_high_pct": float(np.sum(plddt_scores > 90) / n * 100),
        "high_pct": float(np.sum((plddt_scores > 70) & (plddt_scores <= 90)) / n * 100),
        "low_pct": float(np.sum((plddt_scores > 50) & (plddt_scores <= 70)) / n * 100),
        "very_low_pct": float(np.sum(plddt_scores <= 50) / n * 100),
        "mean_plddt": float(np.mean(plddt_scores)),
    }
