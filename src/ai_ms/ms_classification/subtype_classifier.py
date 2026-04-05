"""ML classifier for MS biological subtypes.

Implements a machine learning pipeline that classifies MS patients into
two biological subtypes (aggressive vs stable) using sNfL biomarkers
and MRI features. Uses Random Forest as the primary classifier
(LightGBM-equivalent for this demonstration).
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
)

from ai_ms.ms_classification.biomarkers import load_biomarker_data, enrich_biomarker_data


@dataclass
class ClassificationResult:
    """Result of MS subtype classification."""
    accuracy: float
    precision: float
    recall: float
    f1: float
    auc_roc: float
    confusion_matrix: np.ndarray
    feature_importances: dict[str, float]
    cv_scores: np.ndarray
    classification_report: str


FEATURE_COLUMNS = [
    "snfl_pg_ml",
    "corpus_callosum_damage_score",
    "t2_lesion_count",
    "edss_score",
    "disease_duration_years",
    "age",
]


def train_subtype_classifier(n_patients: int = 200,
                             seed: int = 42) -> ClassificationResult:
    """Train and evaluate the MS subtype classifier.

    Uses stratified 5-fold cross-validation with Random Forest
    to classify patients into aggressive vs stable subtypes.

    Args:
        n_patients: Number of synthetic patients.
        seed: Random seed.

    Returns:
        ClassificationResult with performance metrics.
    """
    # Load and prepare data
    df = load_biomarker_data(n_patients, seed)
    df = enrich_biomarker_data(df)

    X = df[FEATURE_COLUMNS].values
    y = df["subtype_label"].values

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train classifier
    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        random_state=seed,
        class_weight="balanced",
    )

    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_scores = cross_val_score(clf, X_scaled, y, cv=cv, scoring="roc_auc")

    # Final fit for metrics
    clf.fit(X_scaled, y)
    y_pred = clf.predict(X_scaled)
    y_prob = clf.predict_proba(X_scaled)[:, 1]

    # Feature importances
    importances = dict(zip(FEATURE_COLUMNS, clf.feature_importances_))
    importances = dict(sorted(importances.items(), key=lambda x: x[1], reverse=True))

    return ClassificationResult(
        accuracy=round(accuracy_score(y, y_pred), 3),
        precision=round(precision_score(y, y_pred), 3),
        recall=round(recall_score(y, y_pred), 3),
        f1=round(f1_score(y, y_pred), 3),
        auc_roc=round(roc_auc_score(y, y_prob), 3),
        confusion_matrix=confusion_matrix(y, y_pred),
        feature_importances={k: round(v, 4) for k, v in importances.items()},
        cv_scores=cv_scores,
        classification_report=classification_report(
            y, y_pred, target_names=["Stable", "Aggressive"]
        ),
    )


def predict_patient_subtype(snfl: float, cc_damage: float, lesion_count: int,
                            edss: float, duration: int, age: int,
                            seed: int = 42) -> dict:
    """Predict subtype for a single patient.

    Args:
        snfl: sNfL level (pg/mL).
        cc_damage: Corpus callosum damage score (0-1).
        lesion_count: T2 lesion count.
        edss: EDSS score.
        duration: Disease duration in years.
        age: Patient age.

    Returns:
        Prediction dict with subtype and confidence.
    """
    # Train on full synthetic dataset
    df = load_biomarker_data(200, seed)
    df = enrich_biomarker_data(df)

    X_train = df[FEATURE_COLUMNS].values
    y_train = df["subtype_label"].values

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=seed)
    clf.fit(X_train_scaled, y_train)

    # Predict for new patient
    X_new = np.array([[snfl, cc_damage, lesion_count, edss, duration, age]])
    X_new_scaled = scaler.transform(X_new)

    prob = clf.predict_proba(X_new_scaled)[0]
    pred_class = clf.predict(X_new_scaled)[0]

    return {
        "predicted_subtype": "aggressive" if pred_class == 1 else "stable",
        "confidence": round(float(max(prob)), 3),
        "probability_aggressive": round(float(prob[1]), 3),
        "probability_stable": round(float(prob[0]), 3),
        "risk_factors": {
            "snfl_pg_ml": snfl,
            "corpus_callosum_damage": cc_damage,
            "t2_lesions": lesion_count,
            "edss": edss,
        },
    }
