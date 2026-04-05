"""Tests for the MBP modeling module."""

import numpy as np
import pytest

from ai_ms.protein_structure.sequences import MBP_HUMAN_18_5KDA, MBP_MOUSE_18_5KDA
from ai_ms.mbp_modeling.disorder_analysis import (
    compute_disorder_score, compute_charge_profile, classify_idp_regions,
)
from ai_ms.mbp_modeling.membrane_binding import (
    identify_helical_regions, compute_hydrophobic_moment,
    compute_membrane_interaction_profile,
)
from ai_ms.mbp_modeling.epitope_mapping import (
    map_epitopes_on_sequence, identify_immunodominant_region,
    compute_epitope_density,
)
from ai_ms.mbp_modeling.interaction_network import (
    build_mbp_interaction_network, analyze_interaction_network,
)


class TestDisorderAnalysis:
    def test_disorder_scores_range(self):
        scores = compute_disorder_score(MBP_HUMAN_18_5KDA)
        assert len(scores) == len(MBP_HUMAN_18_5KDA)
        assert np.all(scores >= 0)
        assert np.all(scores <= 1)

    def test_mbp_is_mostly_disordered(self):
        scores = compute_disorder_score(MBP_HUMAN_18_5KDA)
        # MBP is known to be mostly disordered
        assert np.mean(scores) > 0.3

    def test_charge_profile(self):
        profile = compute_charge_profile(MBP_HUMAN_18_5KDA)
        assert "positive" in profile
        assert "negative" in profile
        assert "net_charge" in profile
        # MBP is highly positively charged
        assert np.mean(profile["net_charge"]) > 0

    def test_classify_regions(self):
        scores = compute_disorder_score(MBP_HUMAN_18_5KDA)
        regions = classify_idp_regions(scores)
        assert len(regions) > 0
        assert all(r["type"] in ("ordered", "disordered") for r in regions)


class TestMembraneBinding:
    def test_helical_regions_count(self):
        regions = identify_helical_regions(MBP_MOUSE_18_5KDA)
        assert len(regions) == 3

    def test_helical_region_positions(self):
        regions = identify_helical_regions(MBP_MOUSE_18_5KDA)
        starts = [r.start for r in regions]
        assert 33 in starts
        assert 83 in starts
        assert 142 in starts

    def test_central_helix_deepest_penetration(self):
        regions = identify_helical_regions(MBP_MOUSE_18_5KDA)
        central = [r for r in regions if r.start == 83][0]
        others = [r for r in regions if r.start != 83]
        assert all(central.membrane_penetration_depth > o.membrane_penetration_depth for o in others)

    def test_hydrophobic_moment(self):
        moment = compute_hydrophobic_moment("AAAAALLLL")
        assert 0 <= moment <= 1

    def test_membrane_profile(self):
        profile = compute_membrane_interaction_profile(MBP_MOUSE_18_5KDA)
        assert len(profile) == len(MBP_MOUSE_18_5KDA)
        assert np.all(profile >= 0)


class TestEpitopeMapping:
    def test_epitope_count(self):
        epitopes = map_epitopes_on_sequence(MBP_HUMAN_18_5KDA)
        assert len(epitopes) > 0

    def test_immunodominant_region(self):
        result = identify_immunodominant_region(MBP_HUMAN_18_5KDA)
        assert result["name"] == "MBP85-99"
        assert "HLA-DRB1*15:01" in result["hla_restriction"]
        assert "P4" in result["anchor_residues"]

    def test_epitope_density(self):
        density = compute_epitope_density(len(MBP_HUMAN_18_5KDA))
        assert len(density) == len(MBP_HUMAN_18_5KDA)
        assert np.max(density) <= 1.0


class TestInteractionNetwork:
    def test_network_construction(self):
        G = build_mbp_interaction_network()
        assert "MBP" in G.nodes()
        assert G.number_of_nodes() > 5
        assert G.number_of_edges() > 5

    def test_network_analysis(self):
        G = build_mbp_interaction_network()
        analysis = analyze_interaction_network(G)
        assert "num_nodes" in analysis
        assert "degree_centrality" in analysis
        # MBP should have highest centrality as hub
        dc = analysis["degree_centrality"]
        assert list(dc.keys())[0] == "MBP"
