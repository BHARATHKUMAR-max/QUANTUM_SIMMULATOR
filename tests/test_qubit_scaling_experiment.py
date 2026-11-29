"""
Tests for Day 39: VQC Qubit-Scaling Trainability Experiment.

Verifies:
1. QubitScalingExperimentConfig data class and validation logic.
2. QubitScalingExperiment execution engine on small/synthetic and Day 39 outputs.
3. Verification of Day 39 artifacts:
   - 150 trials recorded across [2, 4, 6, 8, 10] qubits with depth=2, entanglement=linear.
   - Raw gradients preserved without premature truncation.
   - Aggregate statistics, failure containment, and numerical sanity.
   - 6 generated plots exist, non-empty, and adhere to formatting guidelines.
   - Device telemetry and reproducibility metadata integrity.
4. Error handling and failure containment.
"""

import json
import os
import tempfile
import pytest
import numpy as np

from backend.quantum.qubit_scaling import (
    QubitScalingExperimentConfig,
    QubitScalingExperimentResult,
    run_qubit_scaling_experiment,
    save_qubit_scaling_artifacts,
    generate_qubit_scaling_plots,
)


class TestQubitScalingConfig:
    """Tests for QubitScalingExperimentConfig validation and structure."""

    def test_01_default_config(self):
        config = QubitScalingExperimentConfig()
        assert list(config.qubit_counts) == [2, 4, 6, 8, 10]
        assert config.depth == 2
        assert config.entanglement == "linear"
        assert config.rotation_gates == "RX+RY+RZ"
        assert config.n_initializations == 30
        assert config.master_seed == 42
        assert config.near_zero_threshold == 0.001
        
        d = config.to_dict()
        assert d["observable"] == "local Pauli-Z on wire 0"
        assert d["objective"] == "cost = (1.0 - expectation_z) / 2.0"

    def test_02_custom_valid_config(self):
        config = QubitScalingExperimentConfig(
            qubit_counts=[2, 4],
            depth=1,
            entanglement="circular",
            n_initializations=10,
            master_seed=123,
        )
        assert list(config.qubit_counts) == [2, 4]
        assert config.depth == 1
        assert config.n_initializations == 10
        assert config.master_seed == 123

    def test_03_invalid_qubit_counts(self):
        with pytest.raises(ValueError, match="at least one qubit count"):
            QubitScalingExperimentConfig(qubit_counts=[])

        with pytest.raises(ValueError, match="outside supported range"):
            QubitScalingExperimentConfig(qubit_counts=[1, 4])

    def test_04_invalid_depth(self):
        with pytest.raises(ValueError, match="depth must be >= 1"):
            QubitScalingExperimentConfig(depth=0)

    def test_05_invalid_entanglement(self):
        with pytest.raises(ValueError, match="Unsupported entanglement"):
            QubitScalingExperimentConfig(entanglement="invalid_strategy")

    def test_06_invalid_initializations(self):
        with pytest.raises(ValueError, match="n_initializations must be >= 10"):
            QubitScalingExperimentConfig(n_initializations=0)


class TestQubitScalingExecutionSmall:
    """Tests for run_qubit_scaling_experiment using a minimal test configuration."""

    @pytest.fixture
    def small_run(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = QubitScalingExperimentConfig(
                qubit_counts=[2],
                depth=1,
                entanglement="linear",
                n_initializations=10,
                master_seed=999,
                output_dir=tmpdir,
            )
            result = run_qubit_scaling_experiment(config)
            artifacts = save_qubit_scaling_artifacts(result, tmpdir)
            yield result, tmpdir, artifacts

    def test_07_small_run_completion(self, small_run):
        result, tmpdir, artifacts = small_run
        summary = result.to_summary_dict()
        assert summary["total_configurations"] == 1
        assert summary["total_trials_requested"] == 10
        assert summary["total_trials_successful"] == 10
        assert summary["total_trials_failed"] == 0
        assert summary["overall_success_rate"] == 1.0

    def test_08_small_run_artifacts_exist(self, small_run):
        _, tmpdir, artifacts = small_run
        assert len(artifacts) >= 11  # 5 JSONs + 6 PNGs
        for fpath in artifacts:
            assert os.path.exists(fpath), f"Artifact missing: {fpath}"
            assert os.path.getsize(fpath) > 0, f"Artifact empty: {fpath}"

    def test_09_small_run_telemetry(self, small_run):
        result, _, _ = small_run
        telemetry = result.device_telemetry
        assert telemetry["device_name"] == "default.qubit"
        assert telemetry["device_type"] == "classical_statevector_simulator"
        assert telemetry["hardware_execution"] == "classical_cpu_only"
        assert telemetry["quantum_hardware"] is False
        assert telemetry["device_executions"] == 10


class TestDay39GeneratedArtifacts:
    """Tests verifying the actual Day 39 experimental output in reports/trainability/qubit_scaling."""

    BASE_DIR = os.path.join("reports", "trainability", "qubit_scaling")

    @pytest.fixture(autouse=True)
    def check_reports_dir_exists(self):
        if not os.path.isdir(self.BASE_DIR):
            pytest.skip(f"Day 39 output directory {self.BASE_DIR} not found.")

    def test_10_all_json_artifacts_present(self):
        expected_files = [
            "experiment_config.json",
            "raw_initialization_results.json",
            "aggregate_results.json",
            "reproducibility_metadata.json",
            "execution_summary.json",
        ]
        for fname in expected_files:
            fpath = os.path.join(self.BASE_DIR, fname)
            assert os.path.isfile(fpath), f"Missing JSON artifact: {fname}"
            assert os.path.getsize(fpath) > 0, f"Empty JSON artifact: {fname}"

    def test_11_all_plot_artifacts_present(self):
        expected_plots = [
            "gradient_variance_vs_qubits.png",
            "gradient_l2_norm_vs_qubits.png",
            "gradient_norm_distributions.png",
            "mean_absolute_gradient_vs_qubits.png",
            "near_zero_fraction_vs_qubits.png",
            "gradient_calculation_time_vs_qubits.png",
        ]
        for pname in expected_plots:
            ppath = os.path.join(self.BASE_DIR, pname)
            assert os.path.isfile(ppath), f"Missing plot: {pname}"
            # Plots should be legitimate images > 10KB
            assert os.path.getsize(ppath) > 10000, f"Plot file suspiciously small: {pname}"

    def test_12_experiment_config_content(self):
        cpath = os.path.join(self.BASE_DIR, "experiment_config.json")
        with open(cpath, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        assert cfg["qubit_counts"] == [2, 4, 6, 8, 10]
        assert cfg["depth"] == 2
        assert cfg["entanglement"] == "linear"
        assert cfg["rotation_gates"] == "RX+RY+RZ"
        assert cfg["n_initializations"] == 30
        assert cfg["master_seed"] == 42
        assert cfg["observable"] == "local Pauli-Z on wire 0"

    def test_13_raw_results_trial_count_and_gradients(self):
        rpath = os.path.join(self.BASE_DIR, "raw_initialization_results.json")
        with open(rpath, "r", encoding="utf-8") as f:
            raw = json.load(f)

        assert isinstance(raw, list)
        assert len(raw) == 150

        # Count trials per qubit
        qubit_counts = [2, 4, 6, 8, 10]
        qubit_trials = {q: [] for q in qubit_counts}
        for trial in raw:
            assert trial["non_finite_count"] == 0
            q = trial["n_qubits"]
            assert q in qubit_trials
            qubit_trials[q].append(trial)

            expected_params = 3 * q * 2  # 3 * n * L
            assert trial["depth"] == 2
            assert trial["n_parameters"] == expected_params
            assert "raw_quantum_gradient" in trial
            grads = trial["raw_quantum_gradient"]
            assert len(grads) == expected_params
            assert all(np.isfinite(g) for g in grads)

        for q in qubit_counts:
            assert len(qubit_trials[q]) == 30

    def test_14_execution_summary_values(self):
        spath = os.path.join(self.BASE_DIR, "execution_summary.json")
        with open(spath, "r", encoding="utf-8") as f:
            summary = json.load(f)

        assert summary["total_configurations"] == 5
        assert summary["total_trials_requested"] == 150
        assert summary["total_trials_successful"] == 150
        assert summary["total_trials_failed"] == 0
        assert summary["overall_success_rate"] == 1.0

        telemetry = summary["device_telemetry"]
        assert telemetry["device_name"] == "default.qubit"
        assert telemetry["device_executions"] == 150
        assert telemetry["quantum_hardware"] is False

        # Verify decay in mean within-vector variance
        q_sums = summary["qubit_summaries"]
        var_2 = q_sums["2"]["mean_within_vector_variance"]
        var_10 = q_sums["10"]["mean_within_vector_variance"]
        assert var_2 > var_10, "Mean within-vector variance should decay from 2 to 10 qubits"

        # Verify increase in near-zero fraction
        nz_2 = q_sums["2"]["mean_near_zero_fraction"]
        nz_10 = q_sums["10"]["mean_near_zero_fraction"]
        assert nz_10 > nz_2, "Near-zero fraction should increase from 2 to 10 qubits"

    def test_15_reproducibility_metadata(self):
        mpath = os.path.join(self.BASE_DIR, "reproducibility_metadata.json")
        with open(mpath, "r", encoding="utf-8") as f:
            meta = json.load(f)

        assert meta["master_seed"] == 42
        assert "pennylane_version" in meta
        assert "numpy_version" in meta
        assert "python_version" in meta
        assert "platform" in meta
        assert "timestamp" in meta
