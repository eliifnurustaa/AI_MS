"""MS lesion masking and functional reorganization simulation.

Simulates how MS lesions affect brain activation patterns and how
the brain compensates through neuroplasticity (functional reorganization).
TRIBE v2 enables in-silico testing without fatiguing real patients.
"""

from dataclasses import dataclass

import numpy as np

from ai_ms.config import TRIBE_V2_CONFIG, BRAIN_NETWORKS


@dataclass
class LesionProfile:
    """An MS lesion profile for simulation."""
    name: str
    location: str
    affected_network: str
    lesion_mask: np.ndarray  # Binary mask of affected vertices
    severity: float  # 0-1
    lesion_volume_mm3: float


@dataclass
class ReorganizationResult:
    """Result of functional reorganization simulation."""
    original_activation: np.ndarray
    lesioned_activation: np.ndarray
    compensated_activation: np.ndarray
    compensation_regions: list[str]
    functional_loss_pct: float
    compensation_efficiency: float


def create_ms_lesion(location: str = "corpus_callosum",
                     severity: float = 0.7,
                     n_cortical: int | None = None,
                     seed: int = 42) -> LesionProfile:
    """Create a simulated MS lesion at a specified brain location.

    Common MS lesion locations:
    - corpus_callosum: Connects brain hemispheres (early MS marker)
    - periventricular: Around ventricles (most common in MS)
    - motor_cortex: Affects motor function
    - visual_cortex: Causes visual symptoms
    - language_areas: Affects speech/comprehension

    Args:
        location: Brain region for lesion placement.
        severity: Lesion severity (0-1, fraction of signal loss).
        n_cortical: Number of cortical vertices.
        seed: Random seed.
    """
    if n_cortical is None:
        n_cortical = TRIBE_V2_CONFIG["cortical_vertices"]

    rng = np.random.default_rng(seed)
    mask = np.zeros(n_cortical, dtype=bool)
    vertices_per_network = n_cortical // len(BRAIN_NETWORKS)

    location_map = {
        "corpus_callosum": (0, "Default Mode Network (DMN)"),
        "periventricular": (0, "Default Mode Network (DMN)"),
        "motor_cortex": (3, "Motor Network"),
        "visual_cortex": (1, "Visual Network"),
        "language_areas": (4, "Language Network (Broca/Wernicke)"),
        "auditory_cortex": (2, "Auditory Network"),
    }

    idx, network = location_map.get(location, (0, "Default Mode Network (DMN)"))

    # Create lesion area (5-15% of the affected network)
    network_start = idx * vertices_per_network
    network_end = min(network_start + vertices_per_network, n_cortical)
    lesion_size = int(vertices_per_network * rng.uniform(0.05, 0.15))
    lesion_center = rng.integers(network_start, network_end)
    lesion_start = max(network_start, lesion_center - lesion_size // 2)
    lesion_end = min(network_end, lesion_start + lesion_size)
    mask[lesion_start:lesion_end] = True

    volume = lesion_size * 2.0  # approximate mm³ per vertex

    return LesionProfile(
        name=f"MS_lesion_{location}",
        location=location,
        affected_network=network,
        lesion_mask=mask,
        severity=severity,
        lesion_volume_mm3=volume,
    )


def apply_lesion_to_activation(activation: np.ndarray,
                               lesion: LesionProfile) -> np.ndarray:
    """Apply an MS lesion to a brain activation pattern.

    Reduces activation in lesioned areas proportional to severity.
    """
    lesioned = activation.copy()
    lesioned[lesion.lesion_mask] *= (1.0 - lesion.severity)
    return lesioned


def simulate_functional_reorganization(original: np.ndarray,
                                       lesion: LesionProfile,
                                       compensation_factor: float = 0.6,
                                       seed: int = 42) -> ReorganizationResult:
    """Simulate brain functional reorganization after MS lesion.

    In MS, neuroplasticity causes:
    1. Hyperactivation in perilesional areas
    2. Recruitment of contralateral homologous regions
    3. Increased prefrontal engagement for cognitive tasks

    Args:
        original: Original (healthy) brain activation.
        lesion: MS lesion profile.
        compensation_factor: How much the brain compensates (0-1).
        seed: Random seed.
    """
    rng = np.random.default_rng(seed)
    n = len(original)

    # Apply lesion damage
    lesioned = apply_lesion_to_activation(original, lesion)

    # Functional loss in lesion area
    lost_signal = np.sum(original[lesion.lesion_mask] - lesioned[lesion.lesion_mask])

    # Compensation: boost activity in surrounding areas
    compensated = lesioned.copy()

    # Perilesional hyperactivation
    mask_expanded = np.zeros(n, dtype=bool)
    lesion_indices = np.where(lesion.lesion_mask)[0]
    if len(lesion_indices) > 0:
        expand = len(lesion_indices) // 2
        start = max(0, lesion_indices[0] - expand)
        end = min(n, lesion_indices[-1] + expand)
        mask_expanded[start:end] = True
        mask_expanded[lesion.lesion_mask] = False  # exclude lesion itself

        boost = lost_signal * compensation_factor / max(np.sum(mask_expanded), 1)
        compensated[mask_expanded] += boost * rng.uniform(0.5, 1.5, np.sum(mask_expanded))

    compensated = np.clip(compensated, 0, 1)

    # Calculate metrics
    functional_loss = 1.0 - np.mean(lesioned) / max(np.mean(original), 1e-10)
    comp_efficiency = (np.mean(compensated) - np.mean(lesioned)) / max(np.mean(original) - np.mean(lesioned), 1e-10)

    # Identify compensation regions
    comp_regions = []
    vertices_per_network = n // len(BRAIN_NETWORKS)
    for i, name in enumerate(BRAIN_NETWORKS):
        start = i * vertices_per_network
        end = min(start + vertices_per_network, n)
        if np.any(mask_expanded[start:end]):
            comp_regions.append(name)

    return ReorganizationResult(
        original_activation=original,
        lesioned_activation=lesioned,
        compensated_activation=compensated,
        compensation_regions=comp_regions,
        functional_loss_pct=round(functional_loss * 100, 1),
        compensation_efficiency=round(np.clip(comp_efficiency, 0, 1), 3),
    )
