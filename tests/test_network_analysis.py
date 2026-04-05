"""Tests for the BriFin network analysis module."""

import pytest

from ai_ms.network_analysis.ppi_network import (
    build_oligodendrocyte_macrophage_network, get_network_statistics,
)
from ai_ms.network_analysis.bridge_detection import (
    detect_bridge_proteins, find_complementary_bridge_pairs, ilp_optimal_bridge_set,
)
from ai_ms.network_analysis.scoring import (
    compute_ois, validate_against_literature, get_clinical_validation_data,
)


class TestPPINetwork:
    def test_network_construction(self):
        G = build_oligodendrocyte_macrophage_network()
        stats = get_network_statistics(G)
        assert stats["total_nodes"] > 20
        assert stats["oligodendrocyte_proteins"] > 5
        assert stats["macrophage_proteins"] > 5
        assert stats["bridge_proteins"] > 3

    def test_network_connectivity(self):
        G = build_oligodendrocyte_macrophage_network()
        stats = get_network_statistics(G)
        assert stats["connected_components"] == 1


class TestBridgeDetection:
    def test_detect_bridges(self):
        G = build_oligodendrocyte_macrophage_network()
        bridges = detect_bridge_proteins(G, top_k=5)
        assert len(bridges) == 5
        assert all("protein" in b for b in bridges)
        assert all("ois" in b for b in bridges)

    def test_known_bridges_detected(self):
        G = build_oligodendrocyte_macrophage_network()
        bridges = detect_bridge_proteins(G, top_k=10)
        bridge_names = {b["protein"] for b in bridges if b["is_bridge"]}
        # At least some known BriFin proteins should be found
        known = {"ITGB1", "HSP90AA1", "TFRC"}
        assert len(bridge_names & known) > 0

    def test_complementary_pairs(self):
        G = build_oligodendrocyte_macrophage_network()
        bridges = detect_bridge_proteins(G, top_k=10)
        pairs = find_complementary_bridge_pairs(G, bridges)
        assert len(pairs) > 0
        assert "complementarity" in pairs[0]

    def test_ilp_bridge_set(self):
        G = build_oligodendrocyte_macrophage_network()
        selected = ilp_optimal_bridge_set(G, max_bridges=3)
        assert 1 <= len(selected) <= 3


class TestScoring:
    def test_ois_computation(self):
        G = build_oligodendrocyte_macrophage_network()
        df = compute_ois(G)
        assert len(df) > 0
        assert "mean_OIS" in df.columns
        assert df["mean_OIS"].iloc[0] >= df["mean_OIS"].iloc[-1]

    def test_literature_validation(self):
        result = validate_against_literature(["ITGB1", "HSP90AA1", "TFRC", "NOVELX"])
        assert result["detected_count"] == 4
        assert result["literature_validated_count"] >= 3
        assert "NOVELX" in result["novel_candidates"]

    def test_clinical_validation_data(self):
        df = get_clinical_validation_data()
        assert len(df) == 3
        assert "HSP90AA1" in df["protein"].values
        assert "TFRC" in df["protein"].values
