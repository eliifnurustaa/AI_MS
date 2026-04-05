"""Protein structure prediction wrappers for AlphaFold2, ESMFold, and OmegaFold.

Provides abstract and concrete prediction interfaces. In demo mode,
generates synthetic structures for testing and visualization.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class StructurePrediction:
    """Result from a protein structure prediction."""
    model_name: str
    sequence: str
    ca_coordinates: np.ndarray          # (N, 3) Cα coordinates
    plddt_scores: np.ndarray            # (N,) per-residue confidence
    prediction_time_sec: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def length(self) -> int:
        return len(self.sequence)

    @property
    def mean_plddt(self) -> float:
        return float(np.mean(self.plddt_scores))


class StructurePredictor(ABC):
    """Abstract base class for protein structure predictors."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        ...

    @abstractmethod
    def predict(self, sequence: str) -> StructurePrediction:
        ...


class AlphaFold2Predictor(StructurePredictor):
    """AlphaFold2 prediction wrapper.

    AF2 uses Multiple Sequence Alignment (MSA) + Evoformer architecture.
    In demo mode, generates synthetic predictions with AF2-characteristic
    performance (high accuracy, high confidence, slower speed).
    """

    @property
    def model_name(self) -> str:
        return "AlphaFold2"

    def predict(self, sequence: str, seed: int = 42) -> StructurePrediction:
        rng = np.random.default_rng(seed)
        n = len(sequence)

        coords = _generate_backbone_trace(n, rng)

        # AF2 produces high-confidence predictions (median pLDDT ~92.65)
        plddt = rng.normal(92.65, 5.0, n)
        plddt = np.clip(plddt, 30, 100)

        # AF2 is slower due to MSA computation (~3-5 hours for large proteins)
        time_estimate = n * 0.05  # simplified: ~50ms per residue

        return StructurePrediction(
            model_name=self.model_name,
            sequence=sequence,
            ca_coordinates=coords,
            plddt_scores=plddt,
            prediction_time_sec=time_estimate,
            metadata={"msa_required": True, "evoformer_blocks": 48},
        )


class ESMFoldPredictor(StructurePredictor):
    """ESMFold prediction wrapper.

    ESMFold is an alignment-free protein language model (pLM) that
    achieves 10-30x faster predictions than AF2 by eliminating MSA.
    Uses ESM-2 (15B parameters) as its backbone.
    """

    @property
    def model_name(self) -> str:
        return "ESMFold"

    def predict(self, sequence: str, seed: int = 43) -> StructurePrediction:
        rng = np.random.default_rng(seed)
        n = len(sequence)

        coords = _generate_backbone_trace(n, rng)
        # Add slightly more noise to reflect lower accuracy
        coords += rng.normal(0, 0.3, coords.shape)

        # ESMFold: median pLDDT ~87.40
        plddt = rng.normal(87.40, 7.0, n)
        plddt = np.clip(plddt, 20, 100)

        # ESMFold is 10-30x faster (30 sec to few minutes on A100)
        time_estimate = n * 0.002  # ~2ms per residue

        return StructurePrediction(
            model_name=self.model_name,
            sequence=sequence,
            ca_coordinates=coords,
            plddt_scores=plddt,
            prediction_time_sec=time_estimate,
            metadata={"msa_required": False, "plm_parameters": "15B"},
        )


class OmegaFoldPredictor(StructurePredictor):
    """OmegaFold prediction wrapper.

    OmegaFold is another alignment-free predictor that combines
    protein language model embeddings with geometric processing.
    """

    @property
    def model_name(self) -> str:
        return "OmegaFold"

    def predict(self, sequence: str, seed: int = 44) -> StructurePrediction:
        rng = np.random.default_rng(seed)
        n = len(sequence)

        coords = _generate_backbone_trace(n, rng)
        coords += rng.normal(0, 0.4, coords.shape)

        # OmegaFold: median pLDDT ~89.00
        plddt = rng.normal(89.00, 6.5, n)
        plddt = np.clip(plddt, 20, 100)

        time_estimate = n * 0.003

        return StructurePrediction(
            model_name=self.model_name,
            sequence=sequence,
            ca_coordinates=coords,
            plddt_scores=plddt,
            prediction_time_sec=time_estimate,
            metadata={"msa_required": False, "architecture": "geometric_processing"},
        )


def get_all_predictors() -> list[StructurePredictor]:
    """Return instances of all available predictors."""
    return [AlphaFold2Predictor(), ESMFoldPredictor(), OmegaFoldPredictor()]


def _generate_backbone_trace(n_residues: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a synthetic protein backbone trace with realistic geometry."""
    coords = np.zeros((n_residues, 3))
    # Walk with ~3.8 Å Cα-Cα distance and slight helical tendency
    phi = 0.0
    for i in range(1, n_residues):
        phi += rng.normal(0.3, 0.2)
        theta = rng.normal(1.5, 0.3)
        dx = 3.8 * np.sin(theta) * np.cos(phi)
        dy = 3.8 * np.sin(theta) * np.sin(phi)
        dz = 3.8 * np.cos(theta)
        coords[i] = coords[i - 1] + np.array([dx, dy, dz])
    return coords
