"""Project-wide configuration constants and paths."""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Random seed for reproducibility
RANDOM_SEED = 42

# Amino acid properties
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

HYDROPATHY_KYTE_DOOLITTLE = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}

AMINO_ACID_CHARGE = {
    "D": -1, "E": -1,  # negative
    "K": 1, "R": 1, "H": 0.5,  # positive (H partially at physiological pH)
}

# AlphaFold/ESMFold/OmegaFold benchmark metrics (Table 1 from report)
# Based on 1,337 protein chains (July 2022 - July 2024 PDB entries)
BENCHMARK_METRICS = {
    "AlphaFold2": {
        "median_tm_score": 0.96,
        "median_gdt_ts": 94.0,
        "median_rmsd": 1.30,
        "median_plddt": 92.65,
    },
    "ESMFold": {
        "median_tm_score": 0.95,
        "median_gdt_ts": 90.0,
        "median_rmsd": 1.74,
        "median_plddt": 87.40,
    },
    "OmegaFold": {
        "median_tm_score": 0.93,
        "median_gdt_ts": 89.0,
        "median_rmsd": 1.98,
        "median_plddt": 89.00,
    },
}

# MBP helical regions (membrane-bound state, mouse 18.5-kDa isoform)
MBP_HELICAL_REGIONS = [
    {"name": "Helix 1", "start": 33, "end": 46, "residues": "T33-D46"},
    {"name": "Helix 2", "start": 83, "end": 92, "residues": "V83-T92"},
    {"name": "Helix 3", "start": 142, "end": 154, "residues": "Y142-L154"},
]

# MBP immunodominant epitope
MBP_IMMUNODOMINANT_EPITOPE = {"start": 85, "end": 99, "name": "MBP85-99"}

# Membrane penetration depth (Angstroms)
MBP_MEMBRANE_PENETRATION_DEPTH = 12.0

# HLA-DRB1*15:01 binding pocket anchor residues
HLA_DR2_ANCHOR_RESIDUES = {
    "P1": {"residue": "Val", "role": "anchor", "exposure": "buried"},
    "P2": {"residue": "His", "role": "TCR_contact", "exposure": "solvent_exposed"},
    "P3": {"residue": "Phe", "role": "TCR_contact", "exposure": "solvent_exposed"},
    "P4": {"residue": "Phe", "role": "anchor", "exposure": "buried"},
    "P5": {"residue": "Lys", "role": "TCR_contact", "exposure": "solvent_exposed"},
}

# DRβ chain position 71: Ala creates space for P4 Phe
HLA_DR2_BETA_71 = "Ala"

# BriFin top bridge proteins (oligodendrocyte-macrophage network)
BRIFIN_BRIDGE_PROTEINS = [
    {"symbol": "ITGB1", "name": "Integrin Beta-1", "ois_rank": 1},
    {"symbol": "HSP90AA1", "name": "Heat Shock Protein 90-alpha", "ois_rank": 2},
    {"symbol": "TFRC", "name": "Transferrin Receptor Protein 1", "ois_rank": 3},
    {"symbol": "APP", "name": "Amyloid Precursor Protein", "ois_rank": 4},
    {"symbol": "PKM", "name": "Pyruvate Kinase M", "ois_rank": 5},
]

# Remyelination targets
REMYELINATION_TARGETS = {
    "Tfii-i": {
        "gene": "Gtf2i",
        "mechanism": "Blocks Mbp and Sox10 gene expression",
        "therapeutic_strategy": "Inhibition promotes remyelination",
    },
    "CEMIP": {
        "gene": "CEMIP",
        "mechanism": "Degrades hyaluronan, blocks OPC maturation",
        "therapeutic_strategy": "Inhibition allows oligodendrocyte differentiation",
    },
    "ESI1": {
        "gene": "N/A",
        "mechanism": "Modulates gene silencing, activates myelin components",
        "therapeutic_strategy": "Small molecule activator of remyelination",
    },
    "Clemastine": {
        "gene": "CHRM1",
        "mechanism": "Muscarinic M1 receptor antagonist",
        "therapeutic_strategy": "Promotes OPC differentiation (TRAP-MS trial)",
    },
}

# TRIBE v2 model parameters
TRIBE_V2_CONFIG = {
    "cortical_vertices": 20_484,
    "subcortical_voxels": 8_802,
    "total_brain_points": 70_000,  # approximate
    "transformer_layers": 8,
    "attention_heads": 8,
    "temporal_window_sec": 100,
    "fmri_sampling_hz": 1.0,
    "neural_sampling_hz": 2.0,
    "text_context_tokens": 1024,
    "video_frames": 64,
    "video_window_sec": 4,
    "training_subjects": 720,
    "training_hours": 500,
    "spatial_resolution_improvement": 70,  # 70x over previous models
    "text_encoder": "LLaMA-3.2-3B",
    "video_encoder": "V-JEPA2-Giant",
    "audio_encoder": "Wav2Vec-BERT-2.0",
}

# Brain functional networks
BRAIN_NETWORKS = [
    "Default Mode Network (DMN)",
    "Visual Network",
    "Auditory Network",
    "Motor Network",
    "Language Network (Broca/Wernicke)",
]
