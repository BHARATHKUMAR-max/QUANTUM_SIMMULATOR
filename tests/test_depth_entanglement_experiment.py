"""
Tests for Day 40: VQC Depth and Entanglement Trainability Experiment.

Verifies:
1. DepthEntanglementConfig validation, defaults, and dictionary export.
2. Analytical causal-cone derivation (compute_causal_cone_mask) for linear and circular topologies.
3. Execution of small synthetic runs with budget safety.
4. Verification of Day 40 saved experimental artifacts:
   - 8 architecture configurations (linear/circular x depths 1..4).
   - 240 trials recorded with unrounded gradients.
   - Correct parameter counts (18, 36, 54, 72).
   - Numerical verification of predicted structural zeros (< 1e-12).
   - All 6 JSON artifacts and 7 PNG plots exist and are non-empty.
   - Telemetry integrity and absence of budget overruns.
"""

import json
import os
import tempfile
import pytest
import numpy as np

from backend.quantum.depth_entanglement import (
    DepthEntanglementConfig,
    compute_causal_cone_mask,
    run_depth_entanglement_experiment,
    save_depth_entanglement_artifacts,
)


class TestDepthEntanglementConfig:
    """Tests for DepthEntanglementConfig schema and validation logic."""

    def test_01_default_config(self):
        cfg = DepthEntanglementConfig()
        assert cfg.n_qubits == 6
        assert list(cfg.depths) == [1, 2, 3, 4]
        assert list(cfg.entanglement_patterns) == ["linear", "circular"]
        assert cfg.rotation_gates == "RX+RY+RZ"
        assert cfg.n_initializations == 30
        assert cfg.master_seed == 42
        assert cfg.max_runtime_per_config_s == 600.0
        assert cfg.max_total_runtime_s == 3600.0

        d = cfg.to_dict()
        assert d["observable"] == "local Pauli-Z on wire 0"
        assert d["objective"] == "cost = (1.0 - expectation_z) / 2.0"
        assert d["initialization_distribution"] == "theta_i ~ Uniform(0, 2*pi)"

    def test_02_custom_valid_config(self):
        cfg = DepthEntanglementConfig(
            n_qubits=4,
            depths=[1, 2],
            entanglement_patterns=["linear"],
            n_initializations=10,
            master_seed=999,
        )
        assert cfg.n_qubits == 4
        assert list(cfg.depths) == [1, 2]
        assert list(cfg.entanglement_patterns) == ["linear"]
        assert cfg.n_initializations == 10

    def test_03_invalid_depths(self):
        with pytest.raises(ValueError, match="at least one depth"):
            DepthEntanglementConfig(depths=[])

        with pytest.raises(ValueError, match="depth must be >= 1"):
            DepthEntanglementConfig(depths=[0, 2])

    def test_04_invalid_entanglement(self):
        with pytest.raises(ValueError, match="Unsupported entanglement pattern"):
            DepthEntanglementConfig(entanglement_patterns=["invalid_pattern"])

    def test_05_invalid_initializations(self):
        with pytest.raises(ValueError, match="n_initializations must be >= 10"):
            DepthEntanglementConfig(n_initializations=5)


class TestCausalConeAnalyticalFormulas:
    """Tests analytical causal-cone mask derivation across linear and circular topologies."""

    @pytest.mark.parametrize(
        "depth,expected_active,expected_zeros",
        [
            (1, 2, 16),
            (2, 8, 28),
            (3, 17, 37),
            (4, 29, 43),
        ],
    )
    def test_06_linear_causal_cone_counts(self, depth, expected_active, expected_zeros):
        mask = compute_causal_cone_mask(n_qubits=6, depth=depth, entanglement="linear")
        assert mask.shape == (depth, 6, 3)
        n_active = int(np.sum(mask))
        n_zeros = int(mask.size - n_active)
        assert n_active == expected_active
        assert n_zeros == expected_zeros

    @pytest.mark.parametrize(
        "depth,expected_active,expected_zeros",
        [
            (1, 10, 8),
            (2, 28, 8),
            (3, 46, 8),
            (4, 64, 8),
        ],
    )
    def test_07_circular_causal_cone_counts(self, depth, expected_active, expected_zeros):
        mask = compute_causal_cone_mask(n_qubits=6, depth=depth, entanglement="circular")
        assert mask.shape == (depth, 6, 3)
        n_active = int(np.sum(mask))
        n_zeros = int(mask.size - n_active)
        assert n_active == expected_active
        assert n_zeros == expected_zeros


class TestSmallExecution:
    """Tests running a minimal depth-entanglement trial with budget guardrails."""

    @pytest.fixture
    def small_run(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = DepthEntanglementConfig(
                n_qubits=4,
                depths=[1],
                entanglement_patterns=["linear"],
                n_initializations=10,
                master_seed=123,
                output_dir=tmpdir,
            )
            res = run_depth_entanglement_experiment(cfg)
            yield res, tmpdir

    def test_08_small_run_completion(self, small_run):
        res, tmpdir = small_run
        assert len(res.configurations) == 1
        assert "linear_depth_1" in res.configurations
        agg = res.configurations["linear_depth_1"]
        assert agg.successful_initializations == 10
        assert agg.failed_initializations == 0
        assert agg.budget_exceeded is False

    def test_09_small_run_artifacts(self, small_run):
        res, tmpdir = small_run
        assert len(res.saved_files) >= 13  # 6 JSON + 7 PNG
        for fpath in res.saved_files:
            assert os.path.exists(fpath)
            assert os.path.getsize(fpath) > 0


class TestDay40GeneratedArtifacts:
    """Verifies the actual Day 40 experiment outputs in reports/trainability/depth_entanglement/."""

    BASE_DIR = os.path.join("reports", "trainability", "depth_entanglement")

    @pytest.fixture(autouse=True)
    def check_dir(self):
        if not os.path.isdir(self.BASE_DIR):
            pytest.skip(f"Day 40 directory {self.BASE_DIR} not found.")

    def test_10_all_json_artifacts_present(self):
        expected_jsons = [
            "experiment_config.json",
            "raw_initialization_results.json",
            "aggregate_results.json",
            "causal_cone_results.json",
            "reproducibility_metadata.json",
            "execution_summary.json",
        ]
        for fname in expected_jsons:
            fpath = os.path.join(self.BASE_DIR, fname)
            assert os.path.isfile(fpath), f"Missing JSON: {fname}"
            assert os.path.getsize(fpath) > 0, f"Empty JSON: {fname}"

    def test_11_all_plot_artifacts_present(self):
        expected_plots = [
            "gradient_variance_vs_depth.png",
            "gradient_l2_norm_vs_depth.png",
            "gradient_norm_distributions.png",
            "mean_absolute_gradient_vs_depth.png",
            "near_zero_gradient_fraction.png",
            "active_parameter_fraction.png",
            "gradient_runtime_vs_depth.png",
        ]
        for pname in expected_plots:
            ppath = os.path.join(self.BASE_DIR, pname)
            assert os.path.isfile(ppath), f"Missing plot: {pname}"
            assert os.path.getsize(ppath) > 10000, f"Plot suspiciously small: {pname}"

    def test_12_execution_summary_trial_counts(self):
        spath = os.path.join(self.BASE_DIR, "execution_summary.json")
        with open(spath, "r", encoding="utf-8") as f:
            summary = json.load(f)

        assert summary["total_configurations"] == 8
        assert summary["total_trials_requested"] == 240
        assert summary["total_trials_successful"] == 240
        assert summary["total_trials_failed"] == 0
        assert summary["overall_success_rate"] == 1.0
        assert summary["budget_exceeded_any_configuration"] is False

        # Verify device telemetry
        telem = summary["device_telemetry"]
        assert telem["device_name"] == "default.qubit"
        assert telem["total_gradient_evaluations"] == 240
        assert telem["quantum_hardware"] is False

    def test_13_raw_results_trial_structure(self):
        rpath = os.path.join(self.BASE_DIR, "raw_initialization_results.json")
        with open(rpath, "r", encoding="utf-8") as f:
            trials = json.load(f)

        assert len(trials) == 240
        for trial in trials:
            assert trial["run_status"] == "success"
            assert trial["n_qubits"] == 6
            d = trial["depth"]
            assert d in (1, 2, 3, 4)
            expected_p = d * 6 * 3
            assert trial["n_parameters"] == expected_p
            assert len(trial["raw_gradient"]) == expected_p
            assert all(np.isfinite(g) for g in trial["raw_gradient"])

    def test_14_numerical_structural_zero_verification(self):
        rpath = os.path.join(self.BASE_DIR, "raw_initialization_results.json")
        with open(rpath, "r", encoding="utf-8") as f:
            trials = json.load(f)

        # For every configuration, verify that coordinates outside the analytical causal cone are zero
        for ent in ("linear", "circular"):
            for d in (1, 2, 3, 4):
                cfg_id = f"{ent}_depth_{d}"
                cfg_trials = [t for t in trials if t["config_id"] == cfg_id]
                assert len(cfg_trials) == 30

                cone_mask = compute_causal_cone_mask(n_qubits=6, depth=d, entanglement=ent).flatten()
                grads_mat = np.array([t["raw_gradient"] for t in cfg_trials])
                max_coord_abs = np.max(np.abs(grads_mat), axis=0)

                # Coordinate outside causal cone must be machine zero (< 1e-12)
                inactive_coords = max_coord_abs[~cone_mask]
                if len(inactive_coords) > 0:
                    assert np.all(inactive_coords < 1e-12), (
                        f"Found non-zero gradient in predicted inactive parameter for {cfg_id}: "
                        f"max={np.max(inactive_coords)}"
                    )

                # Coordinate inside causal cone must be active (> 1e-12 for at least one init)
                active_coords = max_coord_abs[cone_mask]
                assert np.all(active_coords > 1e-12), (
                    f"Found zero gradient for predicted active parameter in {cfg_id}: "
                    f"min={np.min(active_coords)}"
                )

    def test_15_causal_cone_results_schema(self):
        cpath = os.path.join(self.BASE_DIR, "causal_cone_results.json")
        with open(cpath, "r", encoding="utf-8") as f:
            causal = json.load(f)

        assert len(causal) == 8
        expected_actives = {
            "linear_depth_1": 2,
            "linear_depth_2": 8,
            "linear_depth_3": 17,
            "linear_depth_4": 29,
            "circular_depth_1": 10,
            "circular_depth_2": 28,
            "circular_depth_3": 46,
            "circular_depth_4": 64,
        }
        for cid, expected_act in expected_actives.items():
            assert cid in causal
            assert causal[cid]["causally_active_parameters"] == expected_act
            assert causal[cid]["structural_zero_parameters"] == causal[cid]["total_parameters"] - expected_act
            assert causal[cid]["numerically_verified_structural_zeros"] == causal[cid]["structural_zero_parameters"]
