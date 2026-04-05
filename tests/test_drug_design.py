"""Tests for the drug design module."""

import pytest

from ai_ms.drug_design.targets import get_all_targets, get_high_priority_targets
from ai_ms.drug_design.nanobody_design import generate_nanobody_candidates
from ai_ms.drug_design.bbb_transport import (
    design_nanocarriers, simulate_transcytosis, optimize_carrier_properties,
)
from ai_ms.drug_design.evaluation import evaluate_candidates, generate_evaluation_report


class TestTargets:
    def test_all_targets(self):
        targets = get_all_targets()
        assert len(targets) >= 4

    def test_high_priority(self):
        targets = get_high_priority_targets()
        assert len(targets) >= 2
        assert all(t.priority == "high" for t in targets)
        names = {t.name for t in targets}
        assert "Tfii-i" in names
        assert "CEMIP" in names


class TestNanobodyDesign:
    def test_generate_candidates(self):
        candidates = generate_nanobody_candidates("Tfii-i", n_candidates=3)
        assert len(candidates) == 3
        assert all(c.target == "Tfii-i" for c in candidates)
        assert all(len(c.sequence) > 50 for c in candidates)

    def test_candidate_scores(self):
        candidates = generate_nanobody_candidates("CEMIP", n_candidates=5)
        for c in candidates:
            assert 0 <= c.predicted_affinity <= 1
            assert 0 <= c.stability_score <= 1
            assert 0 <= c.immunogenicity_risk <= 1

    def test_cdr3_present(self):
        candidates = generate_nanobody_candidates("Tfii-i")
        for c in candidates:
            assert len(c.cdr3_sequence) >= 9
            assert c.cdr3_sequence in c.sequence


class TestBBBTransport:
    def test_design_carriers(self):
        carriers = design_nanocarriers("TestNb", 15.0, n_designs=3)
        assert len(carriers) == 3
        assert all(80 <= c.diameter_nm <= 200 for c in carriers)

    def test_transcytosis_simulation(self):
        carriers = design_nanocarriers("TestNb", 15.0, n_designs=1)
        result = simulate_transcytosis(carriers[0])
        assert "step_1_receptor_binding" in result
        assert "overall_bbb_penetration" in result
        assert 0 <= result["overall_bbb_penetration"] <= 1

    def test_optimal_properties(self):
        props = optimize_carrier_properties()
        assert props["optimal_diameter_nm"]["ideal"] == 120
        assert "PS80" in props["recommended_coating"]


class TestEvaluation:
    def test_evaluate_combinations(self):
        nbs = generate_nanobody_candidates("Tfii-i", n_candidates=2)
        carriers = design_nanocarriers("Nb", 15.0, n_designs=2)
        candidates = evaluate_candidates(nbs, carriers)
        assert len(candidates) == 4  # 2 × 2
        assert candidates[0].composite_score >= candidates[-1].composite_score

    def test_evaluation_report(self):
        nbs = generate_nanobody_candidates("Tfii-i", n_candidates=2)
        carriers = design_nanocarriers("Nb", 15.0, n_designs=2)
        candidates = evaluate_candidates(nbs, carriers)
        report = generate_evaluation_report(candidates)
        assert "Composite Score" in report.columns
        assert len(report) <= 10
