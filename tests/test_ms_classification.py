"""Tests for the MS classification module."""

import pytest
import numpy as np

from ai_ms.ms_classification.biomarkers import (
    load_biomarker_data, enrich_biomarker_data, compute_snfl_risk_category,
)
from ai_ms.ms_classification.subtype_classifier import (
    train_subtype_classifier, predict_patient_subtype,
)


class TestBiomarkers:
    def test_load_data(self):
        df = load_biomarker_data(50)
        assert len(df) == 50
        assert "snfl_pg_ml" in df.columns
        assert "subtype" in df.columns

    def test_enrich_data(self):
        df = load_biomarker_data(50)
        enriched = enrich_biomarker_data(df)
        assert "snfl_risk" in enriched.columns
        assert "composite_damage" in enriched.columns
        assert "subtype_label" in enriched.columns

    def test_snfl_risk_categories(self):
        assert compute_snfl_risk_category(5) == "normal"
        assert compute_snfl_risk_category(15) == "elevated"
        assert compute_snfl_risk_category(35) == "high"
        assert compute_snfl_risk_category(60) == "very_high"

    def test_subtype_distribution(self):
        df = load_biomarker_data(200)
        assert set(df["subtype"].unique()) == {"aggressive", "stable"}


class TestClassifier:
    def test_train_classifier(self):
        result = train_subtype_classifier(n_patients=100)
        assert result.accuracy > 0.7
        assert result.auc_roc > 0.7
        assert result.confusion_matrix.shape == (2, 2)
        assert len(result.feature_importances) > 0

    def test_feature_importances(self):
        result = train_subtype_classifier(n_patients=150)
        # sNfL should be among top features
        top_features = list(result.feature_importances.keys())[:3]
        assert "snfl_pg_ml" in top_features or "corpus_callosum_damage_score" in top_features

    def test_predict_single_patient(self):
        result = predict_patient_subtype(
            snfl=50.0, cc_damage=0.8, lesion_count=15,
            edss=5.0, duration=8, age=35,
        )
        assert result["predicted_subtype"] in ("aggressive", "stable")
        assert 0 <= result["confidence"] <= 1

    def test_cv_scores(self):
        result = train_subtype_classifier(n_patients=100)
        assert len(result.cv_scores) == 5
        assert np.mean(result.cv_scores) > 0.6
