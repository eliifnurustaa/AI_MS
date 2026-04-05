"""Intrinsic disorder prediction and scoring for MBP.

MBP is an Intrinsically Disordered Protein (IDP) that lacks a stable
3D structure in solution. This module implements disorder prediction
heuristics based on amino acid composition and physicochemical properties.
"""

import numpy as np

from ai_ms.config import HYDROPATHY_KYTE_DOOLITTLE, AMINO_ACID_CHARGE


def compute_disorder_score(sequence: str, window: int = 21) -> np.ndarray:
    """Compute per-residue disorder propensity score (IUPred-like heuristic).

    Disorder propensity is estimated from local amino acid composition:
    - High charge density → promotes disorder
    - Low hydrophobicity → promotes disorder
    - High proline/glycine content → promotes disorder

    Args:
        sequence: Amino acid sequence.
        window: Sliding window size for local averaging.

    Returns:
        (N,) array of disorder scores (0-1, higher = more disordered).
    """
    n = len(sequence)
    half_w = window // 2

    # Per-residue properties
    hydropathy = np.array([HYDROPATHY_KYTE_DOOLITTLE.get(aa, 0.0) for aa in sequence])
    charge = np.array([abs(AMINO_ACID_CHARGE.get(aa, 0.0)) for aa in sequence])
    disorder_prone = np.array([1.0 if aa in "GPSEQKRDN" else 0.0 for aa in sequence])

    # Sliding window averages
    disorder_scores = np.zeros(n)
    for i in range(n):
        start = max(0, i - half_w)
        end = min(n, i + half_w + 1)
        window_slice = slice(start, end)

        mean_hydro = np.mean(hydropathy[window_slice])
        mean_charge = np.mean(charge[window_slice])
        mean_disorder = np.mean(disorder_prone[window_slice])

        # Combine: low hydropathy + high charge + disorder-prone AAs
        score = (1.0 - (mean_hydro + 4.5) / 9.0) * 0.4 + mean_charge * 0.3 + mean_disorder * 0.3
        disorder_scores[i] = np.clip(score, 0, 1)

    return disorder_scores


def compute_charge_profile(sequence: str, window: int = 11) -> dict[str, np.ndarray]:
    """Compute sliding-window charge distribution profile.

    MBP is highly positively charged, which is essential for its
    interaction with negatively charged lipid bilayers.

    Returns:
        Dict with 'positive', 'negative', and 'net_charge' profiles.
    """
    n = len(sequence)
    half_w = window // 2

    pos = np.array([1.0 if aa in "KRH" else 0.0 for aa in sequence])
    neg = np.array([1.0 if aa in "DE" else 0.0 for aa in sequence])

    pos_profile = np.zeros(n)
    neg_profile = np.zeros(n)
    for i in range(n):
        start = max(0, i - half_w)
        end = min(n, i + half_w + 1)
        pos_profile[i] = np.mean(pos[start:end])
        neg_profile[i] = np.mean(neg[start:end])

    return {
        "positive": pos_profile,
        "negative": neg_profile,
        "net_charge": pos_profile - neg_profile,
    }


def compute_hydropathy_profile(sequence: str, window: int = 9) -> np.ndarray:
    """Compute Kyte-Doolittle hydropathy profile.

    Identifies hydrophobic regions that interact with lipid bilayers.
    """
    n = len(sequence)
    half_w = window // 2
    hydro = np.array([HYDROPATHY_KYTE_DOOLITTLE.get(aa, 0.0) for aa in sequence])

    profile = np.zeros(n)
    for i in range(n):
        start = max(0, i - half_w)
        end = min(n, i + half_w + 1)
        profile[i] = np.mean(hydro[start:end])

    return profile


def classify_idp_regions(disorder_scores: np.ndarray,
                         threshold: float = 0.5) -> list[dict]:
    """Classify protein regions as ordered or disordered.

    Args:
        disorder_scores: Per-residue disorder propensity.
        threshold: Cutoff for disorder classification.

    Returns:
        List of region dicts with start, end, type, and mean score.
    """
    regions = []
    n = len(disorder_scores)
    current_type = "disordered" if disorder_scores[0] >= threshold else "ordered"
    start = 0

    for i in range(1, n):
        region_type = "disordered" if disorder_scores[i] >= threshold else "ordered"
        if region_type != current_type:
            regions.append({
                "start": start + 1,  # 1-indexed
                "end": i,
                "type": current_type,
                "mean_score": float(np.mean(disorder_scores[start:i])),
                "length": i - start,
            })
            current_type = region_type
            start = i

    regions.append({
        "start": start + 1,
        "end": n,
        "type": current_type,
        "mean_score": float(np.mean(disorder_scores[start:])),
        "length": n - start,
    })

    return regions
