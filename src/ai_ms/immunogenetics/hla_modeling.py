"""HLA-DRB1*15:01 / HLA-DR2 structural modeling for MS.

HLA-DRB1*15:01 is the strongest genetic risk factor for MS.
The HLA-DR2 molecule presents myelin-derived peptides (especially MBP85-99)
to autoreactive CD4+ T cells, triggering the autoimmune cascade.
"""

from dataclasses import dataclass, field


@dataclass
class HLAAllele:
    """Representation of an HLA allele with structural features."""
    name: str
    gene: str
    allele_group: str
    protein_variant: str
    associated_disease: str
    odds_ratio: float
    binding_pockets: dict = field(default_factory=dict)


# HLA-DRB1*15:01 (HLA-DR2) - primary MS susceptibility allele
HLA_DR2 = HLAAllele(
    name="HLA-DRB1*15:01",
    gene="HLA-DRB1",
    allele_group="15",
    protein_variant="01",
    associated_disease="Multiple Sclerosis",
    odds_ratio=3.08,  # typical OR from GWAS studies
    binding_pockets={
        "P1": {
            "character": "hydrophobic",
            "preferred_residues": ["Val", "Ile", "Leu", "Met"],
            "depth": "deep",
            "key_residue": "Val (from MBP)",
        },
        "P4": {
            "character": "large_hydrophobic",
            "preferred_residues": ["Phe", "Tyr", "Trp"],
            "depth": "deep",
            "key_residue": "Phe (from MBP)",
            "critical_feature": "DRβ-71 Ala creates expanded pocket for large aromatics",
        },
        "P6": {
            "character": "polar/small",
            "preferred_residues": ["Ser", "Thr", "Gly"],
            "depth": "moderate",
        },
        "P7": {
            "character": "hydrophobic",
            "preferred_residues": ["Val", "Ile", "Leu"],
            "depth": "moderate",
        },
        "P9": {
            "character": "polar",
            "preferred_residues": ["Arg", "Lys", "Gln"],
            "depth": "shallow",
        },
    },
)

# Other HLA alleles for comparison
HLA_DRB1_0301 = HLAAllele(
    name="HLA-DRB1*03:01",
    gene="HLA-DRB1",
    allele_group="03",
    protein_variant="01",
    associated_disease="Neuromyelitis Optica / Sjögren Syndrome",
    odds_ratio=1.5,
    binding_pockets={
        "P4": {
            "character": "small_hydrophobic",
            "preferred_residues": ["Ala", "Val", "Ile"],
            "depth": "shallow",
            "critical_feature": "Cannot accommodate large aromatic side chains like Phe",
        },
    },
)


def get_dr2_structural_features() -> dict:
    """Return key structural features of HLA-DR2 relevant to MS.

    The critical feature is the P4 pocket: DRβ chain position 71 contains
    Alanine (small residue), creating enough space to accommodate the large
    aromatic Phenylalanine side chain from MBP peptide position P4.
    """
    return {
        "allele": HLA_DR2.name,
        "disease_association": "Multiple Sclerosis (strongest genetic risk factor)",
        "odds_ratio": HLA_DR2.odds_ratio,
        "critical_structural_feature": {
            "position": "DRβ-71",
            "residue": "Alanine (Ala)",
            "effect": "Creates expanded P4 pocket that accommodates Phe from MBP85-99",
            "ms_relevance": "Enables high-affinity binding of MBP immunodominant peptide",
        },
        "binding_pockets": HLA_DR2.binding_pockets,
        "key_difference_from_DR3": {
            "DR2_P4": "Large pocket (Ala-71) → fits Phe",
            "DR3_P4": "Small pocket → cannot fit Phe → different peptide repertoire",
        },
    }


def compare_hla_alleles() -> list[dict]:
    """Compare MS-associated vs non-MS HLA alleles."""
    alleles = [HLA_DR2, HLA_DRB1_0301]
    return [
        {
            "allele": a.name,
            "disease": a.associated_disease,
            "odds_ratio": a.odds_ratio,
            "p4_pocket": a.binding_pockets.get("P4", {}).get("character", "unknown"),
            "mbp_binding": "High affinity" if "large" in a.binding_pockets.get("P4", {}).get("character", "") else "Low affinity",
        }
        for a in alleles
    ]
