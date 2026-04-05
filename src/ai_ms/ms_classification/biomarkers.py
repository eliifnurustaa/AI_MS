"""sNfL biomarker data processing for MS subtype classification.

Serum Neurofilament Light Chain (sNfL) is a highly sensitive biomarker
for neuronal/axonal damage. Combined with MRI features (corpus callosum
damage), it enables classification of MS into biological subtypes.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ai_ms.utils.data_loader import generate_synthetic_clinical_data


@dataclass
class BiomarkerProfile:
    """Patient biomarker profile for MS classification."""
    patient_id: str
    snfl_pg_ml: float
    corpus_callosum_score: float
    t2_lesion_count: int
    edss: float
    risk_category: str


def load_biomarker_data(n_patients: int = 100, seed: int = 42) -> pd.DataFrame:
    """Load or generate synthetic MS biomarker data.

    Simulates a cohort with two biological subtypes:
    - Aggressive: High sNfL, early corpus callosum damage
    - Stable: Low sNfL, minimal early damage
    """
    return generate_synthetic_clinical_data(n_patients, seed)


def compute_snfl_risk_category(snfl_value: float) -> str:
    """Categorize sNfL level into risk categories.

    Based on population studies:
    - Normal: < 10 pg/mL
    - Elevated: 10-25 pg/mL
    - High: 25-50 pg/mL
    - Very High: > 50 pg/mL
    """
    if snfl_value < 10:
        return "normal"
    elif snfl_value < 25:
        return "elevated"
    elif snfl_value < 50:
        return "high"
    else:
        return "very_high"


def enrich_biomarker_data(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features to biomarker data.

    Computes risk categories, composite scores, and normalized features.
    """
    df = df.copy()
    df["snfl_risk"] = df["snfl_pg_ml"].apply(compute_snfl_risk_category)
    df["snfl_log"] = np.log1p(df["snfl_pg_ml"])

    # Composite damage score
    df["composite_damage"] = (
        0.4 * df["snfl_pg_ml"] / df["snfl_pg_ml"].max() +
        0.3 * df["corpus_callosum_damage_score"] +
        0.3 * df["t2_lesion_count"] / df["t2_lesion_count"].max()
    )

    # Binary subtype label
    df["subtype_label"] = (df["subtype"] == "aggressive").astype(int)

    return df


def get_feature_descriptions() -> dict:
    """Return descriptions of all biomarker features."""
    return {
        "snfl_pg_ml": {
            "name": "Serum Neurofilament Light Chain",
            "unit": "pg/mL",
            "significance": "Highly sensitive marker of neuronal/axonal damage",
            "ms_relevance": "Elevated in aggressive MS, predicts future disability",
        },
        "corpus_callosum_damage_score": {
            "name": "Corpus Callosum Damage Score",
            "unit": "0-1 normalized",
            "significance": "Early demyelination in corpus callosum indicates aggressive course",
            "ms_relevance": "Key MRI feature differentiating biological subtypes",
        },
        "t2_lesion_count": {
            "name": "T2-weighted Lesion Count",
            "unit": "count",
            "significance": "Total number of demyelinating lesions on MRI",
            "ms_relevance": "Higher count associated with worse prognosis",
        },
        "edss_score": {
            "name": "Expanded Disability Status Scale",
            "unit": "0-10",
            "significance": "Standard clinical disability measure in MS",
            "ms_relevance": "Higher scores indicate greater neurological disability",
        },
    }
