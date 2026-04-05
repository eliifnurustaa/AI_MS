"""Membrane-bound state modeling for MBP.

AlphaFold2 predicts that MBP, despite being intrinsically disordered
in solution, adopts specific helical conformations when interacting
with lipid membranes. Three helical regions were identified in the
mouse 18.5-kDa isoform: T33-D46, V83-T92, Y142-L154.
"""

from dataclasses import dataclass

import numpy as np

from ai_ms.config import (
    MBP_HELICAL_REGIONS,
    MBP_MEMBRANE_PENETRATION_DEPTH,
    HYDROPATHY_KYTE_DOOLITTLE,
)


@dataclass
class HelicalRegion:
    """Represents a predicted helical region in membrane-bound MBP."""
    name: str
    start: int
    end: int
    sequence: str
    hydrophobic_moment: float
    membrane_penetration_depth: float  # Angstroms
    helix_probability: float


def identify_helical_regions(sequence: str) -> list[HelicalRegion]:
    """Identify helical regions in MBP based on AF2 predictions.

    The three helical segments identified by AlphaFold2 in membrane-bound
    mouse MBP 18.5-kDa:
    - Helix 1: T33-D46 (N-terminal amphipathic helix)
    - Helix 2: V83-T92 (central helix, deepest membrane penetration ~12Å)
    - Helix 3: Y142-L154 (C-terminal helix)

    Args:
        sequence: MBP amino acid sequence.

    Returns:
        List of HelicalRegion objects.
    """
    regions = []

    for hr in MBP_HELICAL_REGIONS:
        start = hr["start"] - 1  # Convert to 0-indexed
        end = hr["end"]

        if end > len(sequence):
            end = len(sequence)

        subseq = sequence[start:end]
        h_moment = compute_hydrophobic_moment(subseq)

        # Central helix (V83-T92) penetrates deepest (~12 Å)
        if hr["start"] == 83:
            penetration = MBP_MEMBRANE_PENETRATION_DEPTH
        else:
            penetration = MBP_MEMBRANE_PENETRATION_DEPTH * 0.6

        regions.append(HelicalRegion(
            name=hr["name"],
            start=hr["start"],
            end=hr["end"],
            sequence=subseq,
            hydrophobic_moment=h_moment,
            membrane_penetration_depth=penetration,
            helix_probability=min(0.95, 0.7 + h_moment * 0.3),
        ))

    return regions


def compute_hydrophobic_moment(sequence: str, angle: float = 100.0) -> float:
    """Compute hydrophobic moment for a peptide segment.

    The hydrophobic moment measures the amphipathicity of a helix.
    High values indicate one face is hydrophobic (membrane-interacting)
    and the other is hydrophilic (solvent-exposed).

    Args:
        sequence: Amino acid sequence of the helical segment.
        angle: Angular spacing between residues (100° for α-helix).

    Returns:
        Hydrophobic moment (normalized 0-1).
    """
    n = len(sequence)
    if n == 0:
        return 0.0

    hydro = [HYDROPATHY_KYTE_DOOLITTLE.get(aa, 0.0) for aa in sequence]
    angle_rad = np.radians(angle)

    sin_sum = sum(h * np.sin(i * angle_rad) for i, h in enumerate(hydro))
    cos_sum = sum(h * np.cos(i * angle_rad) for i, h in enumerate(hydro))

    moment = np.sqrt(sin_sum ** 2 + cos_sum ** 2) / n

    # Normalize to 0-1 range (max possible ~4.5)
    return float(min(moment / 4.5, 1.0))


def compute_membrane_interaction_profile(sequence: str,
                                         window: int = 11) -> np.ndarray:
    """Compute per-residue membrane interaction propensity.

    Combines hydrophobicity and amphipathicity to estimate where
    in the sequence membrane binding is most likely.

    Returns:
        (N,) array of membrane interaction scores (0-1).
    """
    n = len(sequence)
    half_w = window // 2
    profile = np.zeros(n)

    for i in range(n):
        start = max(0, i - half_w)
        end = min(n, i + half_w + 1)
        subseq = sequence[start:end]

        # Mean hydropathy (normalized)
        hydro = np.mean([HYDROPATHY_KYTE_DOOLITTLE.get(aa, 0) for aa in subseq])
        hydro_norm = (hydro + 4.5) / 9.0  # normalize to 0-1

        # Hydrophobic moment
        h_moment = compute_hydrophobic_moment(subseq)

        # Combined score: both hydrophobicity and amphipathicity
        profile[i] = 0.5 * hydro_norm + 0.5 * h_moment

    return profile


def simulate_membrane_binding_energy(helical_regions: list[HelicalRegion]) -> dict:
    """Estimate relative binding energies for membrane interaction.

    Based on AF2 predictions, the central helix (85-96 residues in human MBP)
    binds lipid head groups and penetrates ~12 Å into the membrane.

    Returns:
        Dict with binding energy estimates per region.
    """
    results = {}
    for hr in helical_regions:
        # Simplified energy: proportional to penetration depth and hydrophobic moment
        energy = -(hr.membrane_penetration_depth * hr.hydrophobic_moment * 2.5)
        results[hr.name] = {
            "sequence": hr.sequence,
            "residues": f"{hr.start}-{hr.end}",
            "penetration_depth_A": hr.membrane_penetration_depth,
            "hydrophobic_moment": round(hr.hydrophobic_moment, 3),
            "estimated_binding_energy_kcal": round(energy, 2),
            "helix_probability": round(hr.helix_probability, 3),
        }
    return results
