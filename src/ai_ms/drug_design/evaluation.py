"""Binding affinity and biocompatibility scoring for drug candidates."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ai_ms.drug_design.nanobody_design import NanobodyCandidate
from ai_ms.drug_design.bbb_transport import Nanocarrier


@dataclass
class DrugCandidate:
    """Complete drug candidate combining nanobody + nanocarrier."""
    nanobody: NanobodyCandidate
    carrier: Nanocarrier
    composite_score: float
    development_stage: str


def evaluate_candidates(nanobodies: list[NanobodyCandidate],
                        carriers: list[Nanocarrier]) -> list[DrugCandidate]:
    """Evaluate all nanobody-carrier combinations.

    Scores each combination based on:
    - Nanobody binding affinity
    - Nanobody stability
    - Carrier BBB crossing ability
    - Overall immunogenicity

    Returns:
        Sorted list of DrugCandidate objects.
    """
    candidates = []

    for nb in nanobodies:
        for carrier in carriers:
            score = (
                0.35 * nb.predicted_affinity +
                0.20 * nb.stability_score +
                0.25 * carrier.bbb_crossing_score +
                0.20 * (1.0 - nb.immunogenicity_risk)
            )

            stage = "Lead optimization" if score > 0.7 else (
                "Hit-to-lead" if score > 0.5 else "Screening"
            )

            candidates.append(DrugCandidate(
                nanobody=nb,
                carrier=carrier,
                composite_score=round(score, 3),
                development_stage=stage,
            ))

    candidates.sort(key=lambda c: c.composite_score, reverse=True)
    return candidates


def generate_evaluation_report(candidates: list[DrugCandidate],
                               top_k: int = 10) -> pd.DataFrame:
    """Generate a summary report of top drug candidates."""
    rows = []
    for c in candidates[:top_k]:
        rows.append({
            "Nanobody": c.nanobody.name,
            "Target": c.nanobody.target,
            "CDR3 Length": len(c.nanobody.cdr3_sequence),
            "Affinity": c.nanobody.predicted_affinity,
            "Stability": c.nanobody.stability_score,
            "Carrier": c.carrier.name,
            "BBB Score": c.carrier.bbb_crossing_score,
            "Coating": c.carrier.coating,
            "Composite Score": c.composite_score,
            "Stage": c.development_stage,
        })
    return pd.DataFrame(rows)
