"""Tests for the neuroimaging module."""

import numpy as np
import pytest

from ai_ms.neuroimaging.tribe_model import TRIBEv2Simulator
from ai_ms.neuroimaging.lesion_simulation import (
    create_ms_lesion, apply_lesion_to_activation,
    simulate_functional_reorganization,
)
from ai_ms.neuroimaging.connectivity import (
    compute_connectivity_matrix, connectivity_to_graph,
    compute_graph_metrics, compare_healthy_vs_ms,
)


class TestTRIBEv2:
    def test_simulator_init(self):
        sim = TRIBEv2Simulator()
        assert sim.n_cortical == 20_484
        assert sim.n_subcortical == 8_802

    def test_text_encoding(self):
        sim = TRIBEv2Simulator()
        activation = sim.encode_text("The patient reads a sentence.")
        assert len(activation) == sim.n_cortical
        assert np.all(activation >= 0) and np.all(activation <= 1)

    def test_multimodal_response(self):
        sim = TRIBEv2Simulator()
        response = sim.predict_brain_response(stimulus_type="multimodal")
        assert response.stimulus_type == "multimodal"
        assert len(response.cortical_activation) == sim.n_cortical
        assert len(response.subcortical_activation) == sim.n_subcortical
        assert len(response.network_activations) > 0

    def test_zero_shot(self):
        sim = TRIBEv2Simulator()
        response = sim.zero_shot_prediction(subject_id="test")
        assert "zero-shot" in response.subject_id


class TestLesionSimulation:
    def test_create_lesion(self):
        lesion = create_ms_lesion("corpus_callosum", severity=0.7)
        assert lesion.severity == 0.7
        assert np.sum(lesion.lesion_mask) > 0

    def test_apply_lesion(self):
        sim = TRIBEv2Simulator()
        activation = sim.encode_text("Test sentence")
        lesion = create_ms_lesion("motor_cortex", severity=0.8)
        lesioned = apply_lesion_to_activation(activation, lesion)
        # Lesioned areas should have reduced activation
        assert np.mean(lesioned[lesion.lesion_mask]) < np.mean(activation[lesion.lesion_mask])

    def test_functional_reorganization(self):
        sim = TRIBEv2Simulator()
        activation = sim.encode_text("Test")
        lesion = create_ms_lesion("visual_cortex")
        result = simulate_functional_reorganization(activation, lesion)
        assert result.functional_loss_pct >= 0
        assert 0 <= result.compensation_efficiency <= 1


class TestConnectivity:
    def test_connectivity_matrix(self):
        rng = np.random.default_rng(42)
        activation = rng.uniform(0, 1, 20_484)
        conn = compute_connectivity_matrix(activation)
        assert conn.shape[0] == conn.shape[1]
        assert np.allclose(np.diag(conn), 1.0)

    def test_graph_from_connectivity(self):
        rng = np.random.default_rng(42)
        conn = rng.uniform(-0.5, 1.0, (5, 5))
        np.fill_diagonal(conn, 1.0)
        conn = (conn + conn.T) / 2
        G = connectivity_to_graph(conn, threshold=0.1)
        assert G.number_of_nodes() == 5

    def test_graph_metrics(self):
        rng = np.random.default_rng(42)
        activation = rng.uniform(0.1, 0.9, 20_484)
        conn = compute_connectivity_matrix(activation)
        G = connectivity_to_graph(conn)
        metrics = compute_graph_metrics(G)
        assert "n_nodes" in metrics
        assert "density" in metrics
