"""Tests for the protein structure prediction module."""

import numpy as np
import pytest

from ai_ms.protein_structure.sequences import MS_PROTEINS, MBP_HUMAN_18_5KDA
from ai_ms.protein_structure.prediction import (
    AlphaFold2Predictor, ESMFoldPredictor, OmegaFoldPredictor, get_all_predictors,
)
from ai_ms.protein_structure.comparison import ModelBenchmark
from ai_ms.utils.metrics import compute_rmsd, compute_tm_score, compute_gdt_ts


class TestSequences:
    def test_ms_proteins_exist(self):
        assert len(MS_PROTEINS) >= 5
        assert "MBP_human_18.5kDa" in MS_PROTEINS
        assert "HLA-DRB1*15:01" in MS_PROTEINS

    def test_mbp_sequence_length(self):
        mbp = MS_PROTEINS["MBP_human_18.5kDa"]
        assert mbp["length"] == len(mbp["sequence"])
        assert mbp["is_idp"] is True

    def test_mbp_85_99_peptide(self):
        peptide = MS_PROTEINS["MBP85-99_peptide"]
        assert peptide["length"] == 15
        assert "FFKNIVTPR" in peptide["sequence"]


class TestPredictors:
    def test_alphafold2(self):
        pred = AlphaFold2Predictor()
        result = pred.predict("ACDEFGHIKLMNPQRSTVWY")
        assert result.model_name == "AlphaFold2"
        assert result.length == 20
        assert result.ca_coordinates.shape == (20, 3)
        assert result.mean_plddt > 80

    def test_esmfold_faster(self):
        seq = "ACDEFGHIKLMNPQRSTVWY"
        af2 = AlphaFold2Predictor().predict(seq)
        esm = ESMFoldPredictor().predict(seq)
        assert esm.prediction_time_sec < af2.prediction_time_sec

    def test_all_predictors(self):
        predictors = get_all_predictors()
        assert len(predictors) == 3


class TestBenchmark:
    def test_benchmark_dataframe(self):
        bm = ModelBenchmark()
        df = bm.to_dataframe()
        assert len(df) == 3
        assert "AlphaFold2" in df["Model"].values

    def test_radar_data(self):
        bm = ModelBenchmark()
        categories, values = bm.get_radar_data()
        assert len(categories) == 5
        assert "AlphaFold2" in values

    def test_recommend_model_no_homologs(self):
        bm = ModelBenchmark()
        assert bm.recommend_model(100, has_homologs=False) == "ESMFold"

    def test_recommend_model_default(self):
        bm = ModelBenchmark()
        assert bm.recommend_model(200, has_homologs=True) == "AlphaFold2"


class TestMetrics:
    def test_rmsd_identical(self):
        coords = np.random.default_rng(42).normal(size=(50, 3))
        assert compute_rmsd(coords, coords) == pytest.approx(0.0)

    def test_rmsd_positive(self):
        rng = np.random.default_rng(42)
        c1 = rng.normal(size=(50, 3))
        c2 = c1 + rng.normal(0, 1, (50, 3))
        assert compute_rmsd(c1, c2) > 0

    def test_tm_score_range(self):
        rng = np.random.default_rng(42)
        c1 = rng.normal(size=(100, 3))
        c2 = c1 + rng.normal(0, 0.5, (100, 3))
        score = compute_tm_score(c1, c2)
        assert 0 <= score <= 1

    def test_gdt_ts_range(self):
        rng = np.random.default_rng(42)
        c1 = rng.normal(size=(50, 3))
        c2 = c1 + rng.normal(0, 0.5, (50, 3))
        gdt = compute_gdt_ts(c1, c2)
        assert 0 <= gdt <= 100
