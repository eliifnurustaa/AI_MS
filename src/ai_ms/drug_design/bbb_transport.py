"""Blood-Brain Barrier (BBB) nanotransport modeling.

Models nanocarrier design for delivering therapeutic proteins across
the BBB to MS lesion sites. Implements concepts including:
- Polysorbate 80 (PS80) coating for lipoprotein receptor targeting
- Transcytosis simulation
- Particle size and charge optimization
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Nanocarrier:
    """A nanocarrier design for BBB crossing."""
    name: str
    payload: str
    diameter_nm: float
    surface_charge_mV: float  # Zeta potential
    coating: str
    targeting_ligand: str
    bbb_crossing_score: float  # 0-1
    stability_hours: float
    drug_loading_pct: float


def design_nanocarriers(payload_name: str, payload_size_kda: float,
                        n_designs: int = 5, seed: int = 42) -> list[Nanocarrier]:
    """Design nanocarrier variants for BBB delivery of therapeutic proteins.

    Uses PS80 coating strategy for lipoprotein receptor-mediated transcytosis.

    Args:
        payload_name: Name of the therapeutic protein payload.
        payload_size_kda: Molecular weight of the payload in kDa.
        n_designs: Number of design variants.
        seed: Random seed.

    Returns:
        List of Nanocarrier designs sorted by BBB crossing score.
    """
    rng = np.random.default_rng(seed)
    carriers = []

    coatings = [
        ("Polysorbate 80 (PS80)", "LRP1 (Low-density lipoprotein receptor-related protein 1)"),
        ("Transferrin", "Transferrin Receptor (TfR)"),
        ("ApoE peptide", "LDL Receptor"),
        ("Angiopep-2", "LRP1"),
        ("PEG-PS80 hybrid", "LRP1 + stealth"),
    ]

    for i in range(min(n_designs, len(coatings))):
        coating, ligand = coatings[i]

        # Optimal diameter: 80-200 nm for BBB transcytosis
        diameter = rng.uniform(80, 200)

        # Slightly negative or neutral surface charge preferred
        charge = rng.uniform(-25, -5)

        # BBB crossing score based on size, charge, and coating
        size_score = 1.0 - abs(diameter - 120) / 120  # optimal ~120nm
        charge_score = 1.0 - abs(charge + 15) / 30  # optimal ~-15mV
        coating_bonus = 0.2 if "PS80" in coating else 0.1

        bbb_score = np.clip(0.3 * size_score + 0.3 * charge_score + 0.2 * coating_bonus + rng.uniform(0, 0.2), 0, 1)

        # Drug loading depends on payload size vs carrier size
        loading = np.clip(5.0 + rng.uniform(-2, 5) - payload_size_kda / 50, 1, 15)

        carriers.append(Nanocarrier(
            name=f"NC-{payload_name[:4]}-{i + 1:02d}",
            payload=payload_name,
            diameter_nm=round(diameter, 1),
            surface_charge_mV=round(charge, 1),
            coating=coating,
            targeting_ligand=ligand,
            bbb_crossing_score=round(bbb_score, 3),
            stability_hours=round(rng.uniform(24, 72), 1),
            drug_loading_pct=round(loading, 1),
        ))

    carriers.sort(key=lambda c: c.bbb_crossing_score, reverse=True)
    return carriers


def simulate_transcytosis(carrier: Nanocarrier) -> dict:
    """Simulate transcytosis of a nanocarrier across the BBB.

    Models the three-step process:
    1. Receptor binding on blood-side endothelium
    2. Vesicular transport through endothelial cell
    3. Release on brain-side (abluminal surface)
    """
    rng = np.random.default_rng(hash(carrier.name) % 2**31)

    binding_efficiency = carrier.bbb_crossing_score * rng.uniform(0.7, 1.0)
    transport_efficiency = binding_efficiency * rng.uniform(0.5, 0.8)
    release_efficiency = transport_efficiency * rng.uniform(0.6, 0.9)

    return {
        "carrier": carrier.name,
        "step_1_receptor_binding": {
            "receptor": carrier.targeting_ligand,
            "efficiency": round(binding_efficiency, 3),
            "mechanism": "Receptor-mediated endocytosis",
        },
        "step_2_vesicular_transport": {
            "efficiency": round(transport_efficiency, 3),
            "mechanism": "Clathrin-dependent transcytosis",
            "transit_time_min": round(rng.uniform(15, 45), 1),
        },
        "step_3_brain_release": {
            "efficiency": round(release_efficiency, 3),
            "mechanism": "Exocytosis at abluminal surface",
        },
        "overall_bbb_penetration": round(release_efficiency, 3),
        "estimated_brain_concentration_pct": round(release_efficiency * carrier.drug_loading_pct, 2),
    }


def optimize_carrier_properties() -> dict:
    """Return optimal nanocarrier property ranges for BBB crossing."""
    return {
        "optimal_diameter_nm": {"min": 80, "max": 200, "ideal": 120},
        "optimal_zeta_potential_mV": {"min": -25, "max": -5, "ideal": -15},
        "recommended_coating": "Polysorbate 80 (PS80)",
        "mechanism": (
            "PS80-coated nanoparticles adsorb ApoE from blood plasma, "
            "enabling recognition by LRP1 receptors on brain endothelial cells. "
            "This triggers receptor-mediated transcytosis across the BBB."
        ),
        "advantages": [
            "Non-invasive BBB crossing",
            "Targeted delivery to MS lesion sites",
            "Reduced systemic side effects",
            "Compatible with protein therapeutics",
        ],
        "challenges": [
            "Drug loading capacity for large proteins",
            "Maintaining protein stability during encapsulation",
            "Achieving sufficient brain concentration",
            "Long-term biocompatibility",
        ],
    }
