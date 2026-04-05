"""ESM-3 inspired nanobody generation pipeline.

Simulates de novo therapeutic protein design using concepts from ESM-3:
- Multi-track generative model (sequence + structure + function)
- Iterative masked token filling
- Evolutionary-scale protein language model reasoning
"""

from dataclasses import dataclass, field

import numpy as np

from ai_ms.config import AMINO_ACIDS


@dataclass
class NanobodyCandidate:
    """A de novo designed nanobody candidate."""
    name: str
    sequence: str
    target: str
    cdr3_sequence: str  # Complementarity Determining Region 3
    predicted_affinity: float  # 0-1
    stability_score: float  # 0-1
    immunogenicity_risk: float  # 0-1 (lower is better)
    generation_method: str
    metadata: dict = field(default_factory=dict)

    @property
    def length(self) -> int:
        return len(self.sequence)


# Nanobody framework template (VHH scaffold)
VHH_FRAMEWORK = {
    "FR1": "QVQLVESGGGLVQPGGSLRLSCAAS",
    "CDR1": None,  # Variable
    "FR2": "WVRQAPGKGLEWVS",
    "CDR2": None,  # Variable
    "FR3": "RFTISRDNSKNTLYLQMNSLRAEDTAVYYC",
    "CDR3": None,  # Variable (most important for binding)
    "FR4": "WGQGTLVTVSS",
}


def generate_nanobody_candidates(target_name: str, n_candidates: int = 5,
                                 seed: int = 42) -> list[NanobodyCandidate]:
    """Generate de novo nanobody candidates using ESM-3 concepts.

    This simulates the ESM-3 iterative generation process:
    1. Start with a masked nanobody template
    2. Fill CDR regions using evolutionary language model logic
    3. Score candidates for affinity, stability, and immunogenicity

    Args:
        target_name: Name of the therapeutic target (e.g., "Tfii-i", "CEMIP").
        n_candidates: Number of candidates to generate.
        seed: Random seed.

    Returns:
        List of NanobodyCandidate objects sorted by predicted affinity.
    """
    rng = np.random.default_rng(seed)
    candidates = []

    # CDR length distributions (typical for VHH nanobodies)
    cdr1_lengths = [6, 7, 8]
    cdr2_lengths = [6, 7, 8]
    cdr3_lengths = [9, 10, 11, 12, 13, 14, 15, 16]

    for i in range(n_candidates):
        # Generate CDR sequences (simulating ESM-3 masked filling)
        cdr1 = _generate_cdr(rng.choice(cdr1_lengths), rng)
        cdr2 = _generate_cdr(rng.choice(cdr2_lengths), rng)
        cdr3 = _generate_cdr(rng.choice(cdr3_lengths), rng, enriched_aromatics=True)

        # Assemble full nanobody sequence
        sequence = (VHH_FRAMEWORK["FR1"] + cdr1 + VHH_FRAMEWORK["FR2"] +
                    cdr2 + VHH_FRAMEWORK["FR3"] + cdr3 + VHH_FRAMEWORK["FR4"])

        # Score candidates (simplified heuristics)
        affinity = _score_affinity(cdr3, target_name, rng)
        stability = _score_stability(sequence, rng)
        immunogenicity = _score_immunogenicity(sequence, rng)

        candidates.append(NanobodyCandidate(
            name=f"Nb-{target_name[:4]}-{i + 1:03d}",
            sequence=sequence,
            target=target_name,
            cdr3_sequence=cdr3,
            predicted_affinity=round(affinity, 3),
            stability_score=round(stability, 3),
            immunogenicity_risk=round(immunogenicity, 3),
            generation_method="ESM-3 inspired iterative masked filling (simulated)",
            metadata={
                "cdr1": cdr1,
                "cdr2": cdr2,
                "cdr3": cdr3,
                "total_length": len(sequence),
                "framework": "VHH (camelid single-domain antibody)",
            },
        ))

    # Sort by affinity (descending)
    candidates.sort(key=lambda c: c.predicted_affinity, reverse=True)
    return candidates


def _generate_cdr(length: int, rng: np.random.Generator,
                  enriched_aromatics: bool = False) -> str:
    """Generate a CDR sequence with biologically plausible composition."""
    if enriched_aromatics:
        # CDR3 is enriched in aromatic and charged residues for binding
        weights = np.array([
            1.0 if aa in "YFWH" else  # aromatics (binding)
            0.8 if aa in "DNGST" else  # polar (turns)
            0.5 if aa in "RKLE" else   # charged/hydrophobic
            0.3
            for aa in AMINO_ACIDS
        ])
    else:
        weights = np.ones(len(AMINO_ACIDS))

    weights = weights / weights.sum()
    indices = rng.choice(len(AMINO_ACIDS), size=length, p=weights)
    return "".join(AMINO_ACIDS[i] for i in indices)


def _score_affinity(cdr3: str, target: str, rng: np.random.Generator) -> float:
    """Heuristic affinity scoring based on CDR3 properties."""
    aromatic_fraction = sum(1 for aa in cdr3 if aa in "FYW") / len(cdr3)
    length_bonus = 1.0 if 10 <= len(cdr3) <= 14 else 0.8
    base_score = 0.3 + aromatic_fraction * 0.4 + rng.uniform(0, 0.2)
    return min(base_score * length_bonus, 1.0)


def _score_stability(sequence: str, rng: np.random.Generator) -> float:
    """Heuristic stability scoring."""
    # Penalize extreme charge imbalance and high cysteine count
    charge = sum(1 for aa in sequence if aa in "KRH") - sum(1 for aa in sequence if aa in "DE")
    charge_penalty = min(abs(charge) / len(sequence), 0.3)
    return max(0.5 + rng.uniform(0, 0.4) - charge_penalty, 0.1)


def _score_immunogenicity(sequence: str, rng: np.random.Generator) -> float:
    """Heuristic immunogenicity risk scoring (lower is better)."""
    # VHH nanobodies have low immunogenicity due to small size and humanization
    base = 0.1 + rng.uniform(0, 0.2)
    return min(base, 1.0)
