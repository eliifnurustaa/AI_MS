"""Data I/O helpers for protein sequences, PDB files, and clinical data."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


def parse_fasta(fasta_text: str) -> dict[str, str]:
    """Parse FASTA format text into {header: sequence} dict."""
    sequences = {}
    current_header = None
    current_seq = []

    for line in fasta_text.strip().split("\n"):
        line = line.strip()
        if line.startswith(">"):
            if current_header:
                sequences[current_header] = "".join(current_seq)
            current_header = line[1:].strip()
            current_seq = []
        elif line:
            current_seq.append(line)

    if current_header:
        sequences[current_header] = "".join(current_seq)

    return sequences


def sequence_to_onehot(sequence: str, alphabet: str = "ACDEFGHIKLMNPQRSTVWY") -> np.ndarray:
    """Convert amino acid sequence to one-hot encoding.

    Args:
        sequence: Amino acid sequence string.
        alphabet: Amino acid alphabet for encoding.

    Returns:
        (L, 20) one-hot array.
    """
    aa_to_idx = {aa: i for i, aa in enumerate(alphabet)}
    n = len(sequence)
    k = len(alphabet)
    onehot = np.zeros((n, k), dtype=np.float32)
    for i, aa in enumerate(sequence):
        if aa in aa_to_idx:
            onehot[i, aa_to_idx[aa]] = 1.0
    return onehot


def generate_synthetic_coordinates(n_residues: int, seed: int = 42) -> np.ndarray:
    """Generate synthetic 3D coordinates for testing.

    Produces a plausible protein backbone trace by random walking
    with ~3.8 Å Cα-Cα distance.

    Args:
        n_residues: Number of residues.
        seed: Random seed.

    Returns:
        (N, 3) coordinate array.
    """
    rng = np.random.default_rng(seed)
    coords = np.zeros((n_residues, 3))
    for i in range(1, n_residues):
        direction = rng.normal(size=3)
        direction = direction / np.linalg.norm(direction)
        coords[i] = coords[i - 1] + direction * 3.8  # Cα-Cα distance
    return coords


def generate_synthetic_clinical_data(n_patients: int = 100, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic MS clinical data for classification demos.

    Args:
        n_patients: Number of synthetic patients.
        seed: Random seed.

    Returns:
        DataFrame with sNfL levels, MRI features, and subtype labels.
    """
    rng = np.random.default_rng(seed)

    # Two biological subtypes: aggressive (high sNfL) vs stable (low sNfL)
    subtypes = rng.choice(["aggressive", "stable"], size=n_patients, p=[0.4, 0.6])

    snfl_levels = np.where(
        subtypes == "aggressive",
        rng.normal(45.0, 12.0, n_patients),  # high sNfL
        rng.normal(15.0, 5.0, n_patients),   # low sNfL
    )
    snfl_levels = np.clip(snfl_levels, 1.0, None)

    corpus_callosum_damage = np.where(
        subtypes == "aggressive",
        rng.normal(0.7, 0.15, n_patients),
        rng.normal(0.25, 0.1, n_patients),
    )
    corpus_callosum_damage = np.clip(corpus_callosum_damage, 0, 1)

    lesion_count = np.where(
        subtypes == "aggressive",
        rng.poisson(12, n_patients),
        rng.poisson(4, n_patients),
    )

    edss_score = np.where(
        subtypes == "aggressive",
        rng.normal(4.5, 1.5, n_patients),
        rng.normal(2.0, 1.0, n_patients),
    )
    edss_score = np.clip(edss_score, 0, 10)

    age = rng.normal(38, 10, n_patients).astype(int)
    age = np.clip(age, 18, 75)

    return pd.DataFrame({
        "patient_id": [f"MS-{i:04d}" for i in range(n_patients)],
        "age": age,
        "snfl_pg_ml": np.round(snfl_levels, 1),
        "corpus_callosum_damage_score": np.round(corpus_callosum_damage, 3),
        "t2_lesion_count": lesion_count,
        "edss_score": np.round(edss_score, 1),
        "disease_duration_years": rng.integers(1, 25, n_patients),
        "subtype": subtypes,
    })
