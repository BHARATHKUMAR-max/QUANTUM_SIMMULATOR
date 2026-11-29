"""Unit and Integration Tests for Trainability Visualizations (Day 41).

Tests coverage for:
- Data loaders for Day 39, Day 40, and VQC convergence files
- Variance breakdown and statistical aggregation
- Plotly figure generators (Charts A, B, C, D, E, F)
- Dropdown menu filters and log-scale layout settings
- End-to-end HTML and manifest export
- Graceful edge-case handling for missing/empty datasets
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest
import plotly.graph_objects as go

from backend.quantum.trainability_visualizations import (
    compute_variance_breakdown,
    create_depth_variance_chart,
    create_initialization_comparison_chart,
    create_layer_statistics_chart,
    create_norm_distributions_chart,
    create_qubit_variance_chart,
    create_vqc_convergence_chart,
    generate_all_trainability_charts,
    load_depth_entanglement_data,
    load_qubit_scaling_data,
    load_vqc_convergence_data,
    SIMULATOR_DISCLAIMER,
)


class TestDataLoaders:
    """Tests for trainability visualization data loaders."""

    def test_load_qubit_scaling_data(self):
        data = load_qubit_scaling_data("reports/trainability/qubit_scaling")
        assert "raw_trials" in data
        assert len(data["raw_trials"]) == 150
        assert "aggregate" in data
        assert "causal_cone" in data
        assert "per_qubit_comparison" in data["causal_cone"]

    def test_load_qubit_scaling_missing_dir(self, tmp_path):
        data = load_qubit_scaling_data(tmp_path / "nonexistent")
        assert data["raw_trials"] == []
        assert data["aggregate"] == {}
        assert data["causal_cone"] == {}

    def test_load_depth_entanglement_data(self):
        data = load_depth_entanglement_data("reports/trainability/depth_entanglement")
        assert "raw_trials" in data
        assert len(data["raw_trials"]) == 240
        assert "aggregate" in data
        assert "causal_cone" in data
        assert "linear_depth_1" in data["causal_cone"]
        assert "circular_depth_4" in data["causal_cone"]

    def test_load_depth_entanglement_missing_dir(self, tmp_path):
        data = load_depth_entanglement_data(tmp_path / "nonexistent")
        assert data["raw_trials"] == []
        assert data["aggregate"] == {}

    def test_load_vqc_convergence_data(self):
        data = load_vqc_convergence_data("reports/vqc_dataset_validation")
        assert "breast_cancer" in data
        assert len(data["breast_cancer"]) == 3
        assert "wine" in data
        assert len(data["wine"]) == 3
        # Check loss history presence
        bc_run0 = data["breast_cancer"][0]
        train_hist = bc_run0.get("trainability", {}).get("training_loss_history", [])
        assert len(train_hist) == 30


class TestStatisticalUtilities:
    """Tests for statistical aggregation utilities."""

    def test_compute_variance_breakdown(self):
        # Create synthetic trials for 2 qubits
        trials = [
            {"n_qubits": 2, "raw_gradient": [0.1, -0.1, 0.2, 0.0]},
            {"n_qubits": 2, "raw_gradient": [0.2, -0.2, 0.1, 0.0]},
            {"n_qubits": 4, "raw_gradient": [0.05, -0.05, 0.05, -0.05]},
        ]
        res = compute_variance_breakdown(trials, group_key="n_qubits")
        assert 2 in res
        assert 4 in res
        assert res[2]["sample_size"] == 2
        assert res[4]["sample_size"] == 1
        assert res[2]["within_vector_var_mean"] > 0
        assert res[2]["across_init_var_mean"] >= 0


class TestFigureGenerators:
    """Tests for interactive Plotly figure generators (Charts A through F)."""

    def test_chart_a_qubit_variance(self):
        fig = create_qubit_variance_chart()
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 4  # Full within, Full across, Active within, Active across, Theory
        assert fig.layout.yaxis.type == "log"
        assert "VQC Gradient Variance vs Qubit Count" in fig.layout.title.text
        # Verify dropdown presence
        assert len(fig.layout.updatemenus) == 1
        assert len(fig.layout.updatemenus[0].buttons) == 3
        # Verify disclaimer annotation
        assert any(SIMULATOR_DISCLAIMER in ann.text for ann in fig.layout.annotations)

    def test_chart_b_depth_variance(self):
        fig = create_depth_variance_chart()
        assert isinstance(fig, go.Figure)
        assert len(fig.data) == 4  # Lin Full, Lin Act, Circ Full, Circ Act
        assert fig.layout.yaxis.type == "log"
        assert "VQC Gradient Variance vs Circuit Depth" in fig.layout.title.text
        assert len(fig.layout.updatemenus) == 1
        assert len(fig.layout.updatemenus[0].buttons) == 4

    def test_chart_c_norm_distributions(self):
        fig = create_norm_distributions_chart()
        assert isinstance(fig, go.Figure)
        # 5 qubit traces + 8 depth/topology traces = 13 Box traces
        assert len(fig.data) == 13
        assert all(t.type == "box" for t in fig.data)
        assert len(fig.layout.updatemenus[0].buttons) == 3

    def test_chart_d_layer_statistics(self):
        fig = create_layer_statistics_chart()
        assert isinstance(fig, go.Figure)
        # Bar chart traces for Depth 4 & Depth 2
        assert len(fig.data) >= 4
        assert any(t.type == "bar" for t in fig.data)
        assert len(fig.layout.updatemenus[0].buttons) == 3

    def test_chart_e_vqc_convergence(self):
        fig = create_vqc_convergence_chart()
        assert isinstance(fig, go.Figure)
        # 3 seeds train + 3 seeds val + mean train band + mean train line + val band + val line per dataset
        assert len(fig.data) > 0
        assert "Loss Convergence" in fig.layout.title.text
        assert len(fig.layout.updatemenus[0].buttons) == 3

    def test_chart_f_initialization_comparison(self):
        fig = create_initialization_comparison_chart()
        assert isinstance(fig, go.Figure)
        assert len(fig.data) == 3  # Day 39 (150), Day 40 Linear (120), Day 40 Circular (120)
        assert len(fig.data[0].x) == 150
        assert len(fig.data[1].x) == 120
        assert len(fig.data[2].x) == 120
        assert len(fig.layout.updatemenus[0].buttons) == 3


class TestExportAndManifest:
    """Tests for chart generation, export, and manifest persistence."""

    def test_generate_all_trainability_charts_tempdir(self, tmp_path):
        out_dir = tmp_path / "visualizations"
        manifest = generate_all_trainability_charts(output_dir=out_dir)

        assert manifest["source_data"]["day_39_qubit_scaling"]["trials_loaded"] == 150
        assert manifest["source_data"]["day_40_depth_entanglement"]["trials_loaded"] == 240
        assert manifest["source_data"]["vqc_dataset_validation"]["runs_loaded"] == 6
        assert len(manifest["charts"]) == 6

        # Check all files exist on disk
        for c in manifest["charts"]:
            fpath = out_dir / c["filename"]
            assert fpath.exists()
            assert fpath.stat().st_size > 0

        manifest_file = out_dir / "visualization_manifest.json"
        assert manifest_file.exists()
        with open(manifest_file, "r", encoding="utf-8") as f:
            saved_manifest = json.load(f)
        assert saved_manifest["output_directory"] == str(out_dir.as_posix())

        readme_file = out_dir / "README.md"
        assert readme_file.exists()
        assert "Trainability Visualizations" in readme_file.read_text(encoding="utf-8")


class TestEdgeCases:
    """Tests for edge cases and graceful degradation."""

    def test_empty_data_figure_handling(self):
        # Empty dicts should not raise exceptions
        fig_a = create_qubit_variance_chart({})
        assert isinstance(fig_a, go.Figure)

        fig_b = create_depth_variance_chart({})
        assert isinstance(fig_b, go.Figure)

        fig_c = create_norm_distributions_chart({}, {})
        assert isinstance(fig_c, go.Figure)

        fig_d = create_layer_statistics_chart({})
        assert isinstance(fig_d, go.Figure)

        fig_e = create_vqc_convergence_chart({})
        assert isinstance(fig_e, go.Figure)

        fig_f = create_initialization_comparison_chart({}, {})
        assert isinstance(fig_f, go.Figure)
