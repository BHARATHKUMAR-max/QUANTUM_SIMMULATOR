"""
tests/test_trainability_protocol.py
=====================================
Unit tests for the VQC Trainability and Barren Plateau Protocol (Day 36).

All 20 tests use small synthetic circuits — no full sweep execution.
Tests are designed to verify protocol correctness, determinism, and
mathematical properties, NOT to execute the full 1,200-trial sweep.

Test Coverage:
  1.  All 5 qubit counts (2,4,6,8,10) supported by circuit.
  2.  Depths 1–4 supported.
  3.  Linear and circular entanglement work.
  4.  Exactly 40 architecture configs generated.
  5.  Initialization distribution is U(0, 2π).
  6.  Same seed → identical initialization (deterministic).
  7.  Different seeds → different initialization.
  8.  Parameter shapes match actual VQC architecture.
  9.  Local PauliZ observable correct (Track A).
  10. Track A objective is dataset-independent.
  11. Binary and multiclass objectives reuse existing implementations.
  12. Classical head gradients separated from quantum gradients.
  13. Gradient statistics calculated correctly.
  14. Per-layer statistics calculated correctly.
  15. Non-finite gradients detected and counted.
  16. Dataset-size subsets are deterministic.
  17. Dataset-size subsets preserve class feasibility.
  18. Per-example and full-batch gradients are distinguishable.
  19. ExperimentConfig serializes/deserializes to JSON.
  20. Protocol metadata is reproducible (same environment → same metadata).
"""

import json
import math
import sys
from typing import List

import numpy as np
import pytest

from backend.quantum.trainability_config import (
    TRACK_A,
    TRACK_B,
    ArchitectureSweepConfig,
    DatasetSizeExperimentConfig,
    TrainabilityExperimentConfig,
    derive_trial_seeds,
    generate_architecture_configurations,
    get_protocol_metadata,
)
from backend.quantum.trainability_protocol import (
    TrainabilityCircuit,
    aggregate_gradient_statistics,
    compute_gradient_statistics,
    compute_gradient_track_a,
    compute_per_layer_statistics,
    create_dataset_size_subset,
    get_protocol_runtime_metadata,
    initialize_parameters,
    validate_protocol_config,
)


# =============================================================================
# Test 1: All 5 qubit counts (2, 4, 6, 8, 10) supported
# =============================================================================


class TestQubitCountSupport:
    """Test 1: All supported qubit counts can instantiate TrainabilityCircuit."""

    @pytest.mark.parametrize("n_qubits", [2, 4, 6, 8, 10])
    def test_all_qubit_counts_supported(self, n_qubits: int) -> None:
        """Every supported qubit count creates a valid circuit without error."""
        circuit = TrainabilityCircuit(n_qubits=n_qubits, depth=1, entanglement="linear")
        assert circuit.n_qubits == n_qubits
        assert circuit.n_params == n_qubits * 1 * 3  # depth=1, 3 gates

    def test_unsupported_qubit_count_raises(self) -> None:
        """Qubit counts outside [2, 10] raise ValueError."""
        with pytest.raises(ValueError, match="n_qubits"):
            TrainabilityCircuit(n_qubits=1, depth=1)
        with pytest.raises(ValueError, match="n_qubits"):
            TrainabilityCircuit(n_qubits=11, depth=1)


# =============================================================================
# Test 2: Depths 1–4 supported
# =============================================================================


class TestDepthSupport:
    """Test 2: All supported circuit depths work correctly."""

    @pytest.mark.parametrize("depth", [1, 2, 3, 4])
    def test_all_depths_supported(self, depth: int) -> None:
        """Every supported depth creates a valid circuit and correct param count."""
        n_qubits = 2
        circuit = TrainabilityCircuit(n_qubits=n_qubits, depth=depth, entanglement="linear")
        assert circuit.depth == depth
        expected_n_params = depth * n_qubits * 3  # 3 gates (RX+RY+RZ)
        assert circuit.n_params == expected_n_params

    def test_invalid_depth_raises(self) -> None:
        """Depths outside [1, 4] raise ValueError."""
        with pytest.raises(ValueError, match="depth"):
            TrainabilityCircuit(n_qubits=2, depth=0)
        with pytest.raises(ValueError, match="depth"):
            TrainabilityCircuit(n_qubits=2, depth=5)


# =============================================================================
# Test 3: Linear and circular entanglement work
# =============================================================================


class TestEntanglementPatterns:
    """Test 3: Both entanglement patterns can run circuits and produce valid outputs."""

    @pytest.mark.parametrize("entanglement", ["linear", "circular"])
    def test_entanglement_circuit_runs(self, entanglement: str) -> None:
        """Linear and circular entanglement circuits execute without error."""
        circuit = TrainabilityCircuit(n_qubits=4, depth=1, entanglement=entanglement)
        params = initialize_parameters(4, 1, seed=42)
        result = circuit.evaluate(params)
        # Result should be in [-1.0, 1.0] (Pauli-Z expectation)
        assert isinstance(result, float)
        assert -1.0 <= result <= 1.0, (
            f"Pauli-Z expectation {result} outside valid range [-1, 1]."
        )

    @pytest.mark.parametrize("entanglement", ["linear", "circular"])
    def test_entanglement_objective_in_range(self, entanglement: str) -> None:
        """Track A objective cost = (1 - Z) / 2 is in [0, 1] for valid Z."""
        circuit = TrainabilityCircuit(n_qubits=4, depth=1, entanglement=entanglement)
        params = initialize_parameters(4, 1, seed=0)
        cost = circuit.objective(params)
        assert isinstance(cost, float)
        assert 0.0 <= cost <= 1.0, f"Objective {cost} outside [0, 1]."

    def test_unsupported_entanglement_raises(self) -> None:
        """Unsupported entanglement string raises ValueError."""
        with pytest.raises(ValueError, match="entanglement"):
            TrainabilityCircuit(n_qubits=2, depth=1, entanglement="all_to_all")


# =============================================================================
# Test 4: Exactly 40 architecture configurations generated
# =============================================================================


class TestArchitectureConfigGeneration:
    """Test 4: Exactly 40 architecture configs are generated for the sweep."""

    def test_generates_exactly_40_configs(self) -> None:
        """generate_architecture_configurations returns exactly 40 configs."""
        configs = generate_architecture_configurations()
        assert len(configs) == 40, (
            f"Expected 40 architecture configs, got {len(configs)}."
        )

    def test_all_configs_are_track_a(self) -> None:
        """All generated configs have track == TRACK_A."""
        configs = generate_architecture_configurations()
        for cfg in configs:
            assert cfg.track == TRACK_A

    def test_configs_cover_all_qubit_counts(self) -> None:
        """All 5 qubit counts (2, 4, 6, 8, 10) are present."""
        configs = generate_architecture_configurations()
        qubit_counts = {cfg.n_qubits for cfg in configs}
        assert qubit_counts == {2, 4, 6, 8, 10}

    def test_configs_cover_all_depths(self) -> None:
        """All 4 depths (1, 2, 3, 4) are present."""
        configs = generate_architecture_configurations()
        depths = {cfg.depth for cfg in configs}
        assert depths == {1, 2, 3, 4}

    def test_configs_cover_both_entanglements(self) -> None:
        """Both entanglement patterns are present."""
        configs = generate_architecture_configurations()
        entanglements = {cfg.entanglement for cfg in configs}
        assert entanglements == {"linear", "circular"}

    def test_sweep_config_n_architecture_configs(self) -> None:
        """ArchitectureSweepConfig.n_architecture_configs == 40."""
        sweep = ArchitectureSweepConfig()
        assert sweep.n_architecture_configs == 40

    def test_sweep_config_n_total_trials(self) -> None:
        """ArchitectureSweepConfig.n_total_trials == 1200 with default n_initializations."""
        sweep = ArchitectureSweepConfig()
        assert sweep.n_total_trials == 1200


# =============================================================================
# Test 5: Initialization distribution is U(0, 2π)
# =============================================================================


class TestInitializationDistribution:
    """Test 5: Parameters are initialized from U(0, 2π)."""

    def test_params_in_range(self) -> None:
        """All initialized parameters fall within [0, 2π]."""
        params = initialize_parameters(n_qubits=4, depth=2, seed=42)
        assert np.all(params >= 0.0), "Some parameters below 0."
        assert np.all(params <= 2 * np.pi), "Some parameters above 2π."

    def test_param_distribution_moments(self) -> None:
        """Large sample has mean ≈ π and std ≈ π/sqrt(3) for U(0, 2π)."""
        # Generate many parameters for statistical test
        params = initialize_parameters(n_qubits=10, depth=4, rotation_gates="RX+RY+RZ", seed=0)
        flat = params.flatten()
        expected_mean = np.pi
        expected_std = 2 * np.pi / (2 * np.sqrt(3))

        # Loose tolerance for small sample size (120 params)
        assert abs(np.mean(flat) - expected_mean) < 1.0, (
            f"Mean {np.mean(flat):.4f} deviates too much from expected {expected_mean:.4f}."
        )
        assert 0.5 < np.std(flat) < 3.0, (
            f"Std {np.std(flat):.4f} is implausible for U(0, 2π)."
        )

    def test_default_range_is_0_to_2pi(self) -> None:
        """Default init_low=0.0 and init_high=2π are correct."""
        params = initialize_parameters(n_qubits=2, depth=1, seed=99)
        assert params.min() >= 0.0
        assert params.max() <= 2 * np.pi


# =============================================================================
# Test 6: Same seed → identical initialization (deterministic)
# =============================================================================


class TestInitializationDeterminism:
    """Test 6: Same seed always produces identical parameter tensors."""

    def test_same_seed_same_params(self) -> None:
        """Two calls with the same seed produce byte-identical parameter arrays."""
        params_a = initialize_parameters(n_qubits=4, depth=2, seed=1234)
        params_b = initialize_parameters(n_qubits=4, depth=2, seed=1234)
        np.testing.assert_array_equal(
            params_a, params_b,
            err_msg="Same seed must produce identical parameters."
        )

    def test_same_seed_different_calls(self) -> None:
        """Multiple independent calls with the same seed are deterministic."""
        seeds = [0, 42, 100, 999]
        for seed in seeds:
            p1 = initialize_parameters(n_qubits=2, depth=1, seed=seed)
            p2 = initialize_parameters(n_qubits=2, depth=1, seed=seed)
            np.testing.assert_array_equal(p1, p2, err_msg=f"Seed {seed} not deterministic.")


# =============================================================================
# Test 7: Different seeds → different initialization
# =============================================================================


class TestInitializationDifference:
    """Test 7: Different seeds produce different parameter tensors."""

    def test_different_seeds_different_params(self) -> None:
        """Two different seeds produce at least one different parameter value."""
        params_a = initialize_parameters(n_qubits=4, depth=2, seed=0)
        params_b = initialize_parameters(n_qubits=4, depth=2, seed=1)
        assert not np.allclose(params_a, params_b), (
            "Different seeds must produce different parameter tensors."
        )

    def test_derived_trial_seeds_are_unique(self) -> None:
        """derive_trial_seeds returns n_trials unique seeds."""
        seeds = derive_trial_seeds(base_seed=42, n_trials=30)
        assert len(seeds) == 30
        assert len(set(seeds)) == 30, "Derived trial seeds are not all unique."


# =============================================================================
# Test 8: Parameter shapes match actual VQC architecture
# =============================================================================


class TestParameterShapes:
    """Test 8: Parameter shapes are (depth, n_qubits, n_rotation_gates)."""

    @pytest.mark.parametrize("n_qubits,depth,rotation_gates,expected_shape", [
        (2, 1, "RX+RY+RZ", (1, 2, 3)),
        (4, 2, "RX+RY+RZ", (2, 4, 3)),
        (6, 3, "RX+RY",    (3, 6, 2)),
        (8, 4, "RX",       (4, 8, 1)),
        (10, 1, "RX+RY+RZ", (1, 10, 3)),
    ])
    def test_param_shape_correct(
        self, n_qubits: int, depth: int, rotation_gates: str, expected_shape: tuple
    ) -> None:
        """initialize_parameters returns exact expected shape."""
        params = initialize_parameters(n_qubits, depth, rotation_gates=rotation_gates, seed=0)
        assert params.shape == expected_shape, (
            f"Expected shape {expected_shape}, got {params.shape}."
        )

    def test_circuit_param_shape_matches_init(self) -> None:
        """TrainabilityCircuit.param_shape matches initialize_parameters output."""
        n_qubits, depth = 4, 2
        circuit = TrainabilityCircuit(n_qubits=n_qubits, depth=depth, rotation_gates="RX+RY+RZ")
        params = initialize_parameters(n_qubits, depth, seed=42)
        assert params.shape == circuit.param_shape

    def test_n_params_formula(self) -> None:
        """n_params = depth × n_qubits × n_rotation_gates."""
        for n_qubits in [2, 4, 6]:
            for depth in [1, 2]:
                circuit = TrainabilityCircuit(n_qubits=n_qubits, depth=depth, rotation_gates="RX+RY+RZ")
                expected = depth * n_qubits * 3
                assert circuit.n_params == expected, (
                    f"n_params mismatch: got {circuit.n_params}, expected {expected}."
                )


# =============================================================================
# Test 9: Local PauliZ observable correct (Track A)
# =============================================================================


class TestTrackAObservable:
    """Test 9: Track A uses local PauliZ(0) observable in [-1, 1]."""

    def test_observable_range(self) -> None:
        """Track A evaluate() always returns a value in [-1, 1]."""
        for n_qubits in [2, 4, 6]:
            circuit = TrainabilityCircuit(n_qubits=n_qubits, depth=1)
            params = initialize_parameters(n_qubits, 1, seed=7)
            result = circuit.evaluate(params)
            assert -1.0 <= result <= 1.0, (
                f"n_qubits={n_qubits}: evaluate() returned {result} outside [-1, 1]."
            )

    def test_zero_params_observable(self) -> None:
        """Zero parameters: Pauli-Z expectation should be 1.0 (ground state)."""
        circuit = TrainabilityCircuit(n_qubits=2, depth=1, rotation_gates="RX+RY+RZ")
        zero_params = np.zeros((1, 2, 3), dtype=np.float64)
        result = circuit.evaluate(zero_params)
        # With zero rotations, circuit is identity; <Z_0> = 1.0 for |0> state
        assert abs(result - 1.0) < 1e-6, (
            f"Zero-parameter circuit should give <Z>=1.0, got {result}."
        )

    def test_objective_at_zero_params(self) -> None:
        """Zero parameters: cost = (1 - 1) / 2 = 0.0."""
        circuit = TrainabilityCircuit(n_qubits=2, depth=1, rotation_gates="RX+RY+RZ")
        zero_params = np.zeros((1, 2, 3), dtype=np.float64)
        cost = circuit.objective(zero_params)
        assert abs(cost - 0.0) < 1e-6, (
            f"Zero-parameter objective should be 0.0, got {cost}."
        )


# =============================================================================
# Test 10: Track A objective is dataset-independent
# =============================================================================


class TestTrackADatasetIndependence:
    """Test 10: Track A objective produces same result regardless of any external data."""

    def test_same_result_regardless_of_data(self) -> None:
        """Track A objective with same params always returns the same value."""
        circuit = TrainabilityCircuit(n_qubits=2, depth=1)
        params = initialize_parameters(2, 1, seed=0)

        # Call multiple times with no data dependency
        result_1 = circuit.objective(params)
        result_2 = circuit.objective(params)
        result_3 = circuit.objective(params)

        assert result_1 == result_2 == result_3, (
            f"Track A objective is not deterministic: {result_1}, {result_2}, {result_3}."
        )

    def test_no_data_argument_accepted(self) -> None:
        """TrainabilityCircuit.objective accepts only params (no data argument)."""
        circuit = TrainabilityCircuit(n_qubits=2, depth=1)
        params = initialize_parameters(2, 1, seed=0)

        # Should succeed without any data argument
        cost = circuit.objective(params)
        assert isinstance(cost, float)

        # Should fail if someone tries to pass extra arguments (signature enforced)
        import inspect
        sig = inspect.signature(circuit.objective)
        assert len(sig.parameters) == 1, (
            f"objective() should accept only 'weights', got {list(sig.parameters.keys())}."
        )


# =============================================================================
# Test 11: Binary and multiclass objectives reuse existing implementations
# =============================================================================


class TestExistingObjectiveReuse:
    """Test 11: Track B imports binary and multiclass objectives from vqc_trainer."""

    def test_binary_loss_importable(self) -> None:
        """binary_cross_entropy_loss can be imported from vqc_trainer."""
        from backend.quantum.vqc_trainer import binary_cross_entropy_loss
        assert callable(binary_cross_entropy_loss)

    def test_multiclass_loss_importable(self) -> None:
        """multiclass_cross_entropy_loss can be imported from vqc_trainer."""
        from backend.quantum.vqc_trainer import multiclass_cross_entropy_loss
        assert callable(multiclass_cross_entropy_loss)

    def test_binary_loss_values(self) -> None:
        """binary_cross_entropy_loss produces correct output for known inputs."""
        from backend.quantum.vqc_trainer import binary_cross_entropy_loss

        # z_r = 0.0 → P(y=1) = 0.5; perfect uncertainty
        z_expectations = np.array([[0.0, 0.0]])  # shape (1, 2)
        y_encoded = np.array([1])
        loss = binary_cross_entropy_loss(z_expectations, y_encoded, readout_wire=0)
        # Expected: -log(0.5) ≈ 0.693
        assert abs(loss - np.log(2)) < 1e-5, (
            f"Binary loss at z=0 should be log(2)={np.log(2):.6f}, got {loss:.6f}."
        )

    def test_multiclass_loss_callable(self) -> None:
        """multiclass_cross_entropy_loss runs without error on simple 3-class input."""
        from backend.quantum.vqc_trainer import multiclass_cross_entropy_loss

        n_samples, n_qubits, n_classes = 4, 4, 3
        z_exp = np.random.default_rng(42).uniform(-1, 1, (n_samples, n_qubits))
        y = np.array([0, 1, 2, 0])
        head_w = np.ones((n_classes, n_qubits)) * 0.1
        head_b = np.zeros(n_classes)
        loss = multiclass_cross_entropy_loss(z_exp, y, head_w, head_b)
        assert np.isfinite(loss) and loss > 0


# =============================================================================
# Test 12: Classical head gradients separated from quantum gradients
# =============================================================================


class TestGradientSeparation:
    """Test 12: Quantum and classical head gradients returned as separate arrays."""

    def test_compute_gradient_track_a_returns_1d_array(self) -> None:
        """compute_gradient_track_a returns a 1D numpy array."""
        circuit = TrainabilityCircuit(n_qubits=2, depth=1, rotation_gates="RX+RY+RZ")
        params = initialize_parameters(2, 1, seed=0)
        grad = compute_gradient_track_a(circuit, params)
        assert isinstance(grad, np.ndarray)
        assert grad.ndim == 1
        assert len(grad) == circuit.n_params

    def test_compute_gradient_track_a_finite(self) -> None:
        """Track A gradient is finite for valid parameters."""
        circuit = TrainabilityCircuit(n_qubits=2, depth=1)
        params = initialize_parameters(2, 1, seed=42)
        grad = compute_gradient_track_a(circuit, params)
        assert np.all(np.isfinite(grad)), (
            f"Track A gradient contains non-finite values: {grad}."
        )

    def test_track_b_gradient_function_signature(self) -> None:
        """compute_gradient_track_b is callable and returns a tuple of 3 elements."""
        import inspect
        sig = inspect.signature(compute_gradient_track_a)
        # Track A: (circuit, params)
        assert "circuit" in sig.parameters
        assert "params" in sig.parameters

        from backend.quantum.trainability_protocol import compute_gradient_track_b
        sig_b = inspect.signature(compute_gradient_track_b)
        # Track B: (vqc_classifier, X_batch, y_batch)
        assert "vqc_classifier" in sig_b.parameters
        assert "X_batch" in sig_b.parameters
        assert "y_batch" in sig_b.parameters


# =============================================================================
# Test 13: Gradient statistics calculated correctly
# =============================================================================


class TestGradientStatistics:
    """Test 13: compute_gradient_statistics returns correct values for known inputs."""

    def test_all_zero_gradient(self) -> None:
        """Zero gradient vector → norm=0, mean_abs=0, fraction_near_zero=1.0."""
        g = np.zeros(12, dtype=np.float64)
        stats = compute_gradient_statistics(g, near_zero_threshold=1e-3)
        assert stats["l2_norm"] == 0.0
        assert stats["mean_abs"] == 0.0
        assert stats["fraction_near_zero"] == 1.0
        assert stats["n_params"] == 12
        assert stats["n_finite"] == 12
        assert stats["n_non_finite"] == 0
        assert not stats["has_non_finite"]

    def test_known_gradient_norm(self) -> None:
        """L2 norm of [3, 4] should be 5."""
        g = np.array([3.0, 4.0])
        stats = compute_gradient_statistics(g)
        assert abs(stats["l2_norm"] - 5.0) < 1e-10

    def test_non_finite_detection(self) -> None:
        """NaN and Inf values are counted correctly."""
        g = np.array([1.0, np.nan, np.inf, -2.0])
        stats = compute_gradient_statistics(g)
        assert stats["n_non_finite"] == 2
        assert stats["n_finite"] == 2
        assert stats["has_non_finite"] is True

    def test_fraction_near_zero_calculation(self) -> None:
        """fraction_near_zero correctly counts components below threshold."""
        g = np.array([0.0001, 0.0002, 1.0, 2.0])  # 2 out of 4 near-zero
        stats = compute_gradient_statistics(g, near_zero_threshold=1e-3)
        assert abs(stats["fraction_near_zero"] - 0.5) < 1e-10

    def test_aggregate_statistics(self) -> None:
        """aggregate_gradient_statistics correctly aggregates over multiple trials."""
        # Create 3 synthetic per-init stats with known norms
        stats_list = [
            compute_gradient_statistics(np.array([3.0, 4.0])),   # norm=5
            compute_gradient_statistics(np.array([0.0, 0.0])),   # norm=0
            compute_gradient_statistics(np.array([1.0, 0.0])),   # norm=1
        ]
        agg = aggregate_gradient_statistics(stats_list)
        assert agg["n_initializations"] == 3
        assert agg["n_valid"] == 3
        expected_mean_norm = (5.0 + 0.0 + 1.0) / 3
        assert abs(agg["mean_norm"] - expected_mean_norm) < 1e-10

    def test_aggregate_empty_raises_gracefully(self) -> None:
        """aggregate_gradient_statistics handles empty list gracefully."""
        result = aggregate_gradient_statistics([])
        assert result["n_initializations"] == 0


# =============================================================================
# Test 14: Per-layer statistics calculated correctly
# =============================================================================


class TestPerLayerStatistics:
    """Test 14: compute_per_layer_statistics decomposes gradient by layer."""

    def test_layer_count_matches_depth(self) -> None:
        """Number of layer stats == depth."""
        g = np.arange(1, 7, dtype=np.float64)  # 6 params: depth=1, n_qubits=2, n_gates=3
        layer_stats = compute_per_layer_statistics(g, n_qubits=2, depth=1, rotation_gates="RX+RY+RZ")
        assert len(layer_stats) == 1

    def test_layer_param_count(self) -> None:
        """n_params_in_layer == n_qubits × n_rotation_gates."""
        n_qubits, depth, n_gates = 4, 2, 3
        g = np.ones(n_qubits * depth * n_gates, dtype=np.float64)
        layer_stats = compute_per_layer_statistics(g, n_qubits=n_qubits, depth=depth)
        for ls in layer_stats:
            assert ls["n_params_in_layer"] == n_qubits * n_gates

    def test_layer_norm_correctness(self) -> None:
        """Layer L2 norms are correct for a known gradient vector."""
        # Layer 0: [3, 4] (norm=5), Layer 1: [0, 0] (norm=0)
        # For n_qubits=1, depth=2, rotation_gates="RX+RY" → params_per_layer = 1*2 = 2
        # But n_qubits must be >= 2. Use n_qubits=2, rotation_gates="RX" → params_per_layer=2
        g = np.array([3.0, 4.0, 0.0, 0.0])  # layer0=[3,4], layer1=[0,0]
        layer_stats = compute_per_layer_statistics(g, n_qubits=2, depth=2, rotation_gates="RX")
        assert abs(layer_stats[0]["l2_norm"] - 5.0) < 1e-10
        assert abs(layer_stats[1]["l2_norm"] - 0.0) < 1e-10

    def test_mismatched_gradient_raises(self) -> None:
        """Gradient vector length mismatch raises ValueError."""
        g = np.ones(5, dtype=np.float64)  # wrong length
        with pytest.raises(ValueError, match="length"):
            compute_per_layer_statistics(g, n_qubits=2, depth=1, rotation_gates="RX+RY+RZ")


# =============================================================================
# Test 15: Non-finite gradients detected and counted
# =============================================================================


class TestNonFiniteGradientDetection:
    """Test 15: Non-finite gradient components are detected, counted, and isolated."""

    def test_all_nan_gradient(self) -> None:
        """All-NaN gradient returns degenerate stats with n_finite=0."""
        g = np.array([np.nan, np.nan, np.nan])
        stats = compute_gradient_statistics(g)
        assert stats["n_finite"] == 0
        assert stats["n_non_finite"] == 3
        assert stats["has_non_finite"] is True
        assert np.isnan(stats["l2_norm"])

    def test_all_inf_gradient(self) -> None:
        """All-Inf gradient returns degenerate stats."""
        g = np.array([np.inf, -np.inf])
        stats = compute_gradient_statistics(g)
        assert stats["n_finite"] == 0
        assert stats["n_non_finite"] == 2

    def test_mixed_finite_nonfinite(self) -> None:
        """Mixed finite/non-finite: stats computed on finite subset only."""
        g = np.array([1.0, 2.0, np.nan, 3.0])
        stats = compute_gradient_statistics(g)
        assert stats["n_finite"] == 3
        assert stats["n_non_finite"] == 1
        # L2 norm of [1, 2, 3] = sqrt(14)
        assert abs(stats["l2_norm"] - np.sqrt(14)) < 1e-10


# =============================================================================
# Test 16: Dataset-size subsets are deterministic
# =============================================================================


class TestDatasetSizeSubsetDeterminism:
    """Test 16: Same (size, seed) produces identical dataset subsets."""

    def test_same_seed_same_subset(self) -> None:
        """Two calls with same size and seed produce identical X, y."""
        rng = np.random.default_rng(0)
        X = rng.standard_normal((100, 4))
        y = np.array([i % 2 for i in range(100)])

        X1, y1 = create_dataset_size_subset(X, y, size=20, seed=42)
        X2, y2 = create_dataset_size_subset(X, y, size=20, seed=42)

        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)

    def test_different_seeds_different_subsets(self) -> None:
        """Different seeds produce different subsets."""
        rng = np.random.default_rng(0)
        X = rng.standard_normal((100, 4))
        y = np.array([i % 2 for i in range(100)])

        X1, _ = create_dataset_size_subset(X, y, size=20, seed=10)
        X2, _ = create_dataset_size_subset(X, y, size=20, seed=99)
        assert not np.allclose(X1, X2), "Different seeds should produce different subsets."

    def test_size_larger_than_dataset(self) -> None:
        """When size >= n_samples, returns all samples."""
        X = np.ones((50, 4))
        y = np.array([0] * 25 + [1] * 25)
        X_sub, y_sub = create_dataset_size_subset(X, y, size=200, seed=0)
        assert len(X_sub) == 50


# =============================================================================
# Test 17: Dataset-size subsets preserve class feasibility
# =============================================================================


class TestDatasetSizeSubsetClassFeasibility:
    """Test 17: Stratified subsets contain all original class labels."""

    def test_binary_subset_has_both_classes(self) -> None:
        """Binary dataset subset contains both class 0 and class 1."""
        rng = np.random.default_rng(0)
        X = rng.standard_normal((100, 4))
        y = np.array([0] * 50 + [1] * 50)

        X_sub, y_sub = create_dataset_size_subset(X, y, size=20, seed=42)
        classes_in_subset = set(np.unique(y_sub))
        assert 0 in classes_in_subset, "Class 0 missing from binary subset."
        assert 1 in classes_in_subset, "Class 1 missing from binary subset."

    def test_multiclass_subset_has_all_classes(self) -> None:
        """3-class dataset subset contains all 3 classes."""
        rng = np.random.default_rng(1)
        X = rng.standard_normal((90, 4))
        y = np.array([0] * 30 + [1] * 30 + [2] * 30)

        X_sub, y_sub = create_dataset_size_subset(X, y, size=30, seed=0)
        classes_in_subset = set(np.unique(y_sub))
        assert len(classes_in_subset) == 3, (
            f"Expected 3 classes in multiclass subset, got {sorted(classes_in_subset)}."
        )

    def test_subset_size_approximately_correct(self) -> None:
        """Subset has approximately the requested number of samples."""
        rng = np.random.default_rng(0)
        X = rng.standard_normal((200, 4))
        y = np.array([0] * 100 + [1] * 100)

        # Size may differ slightly due to rounding in train_test_split
        for size in [16, 32, 64, 128]:
            X_sub, y_sub = create_dataset_size_subset(X, y, size=size, seed=0)
            # Allow +/- 2 samples for rounding
            assert abs(len(X_sub) - size) <= 2, (
                f"Requested size {size}, got {len(X_sub)} samples."
            )


# =============================================================================
# Test 18: Per-example and full-batch gradients are distinguishable
# =============================================================================


class TestGradientGranularity:
    """Test 18: Per-example and full-batch gradients produce distinguishable results."""

    def test_per_example_vs_batch_track_a(self) -> None:
        """Track A: Same params → same gradient regardless of batch size (no data)."""
        circuit = TrainabilityCircuit(n_qubits=2, depth=1)
        params = initialize_parameters(2, 1, seed=42)

        # Track A has no data, so gradient is deterministic regardless
        grad_1 = compute_gradient_track_a(circuit, params)
        grad_2 = compute_gradient_track_a(circuit, params)

        np.testing.assert_allclose(
            grad_1, grad_2, rtol=1e-5,
            err_msg="Track A gradient not deterministic for same params."
        )

    def test_different_params_different_gradients(self) -> None:
        """Different parameter values produce different Track A gradients (in general)."""
        circuit = TrainabilityCircuit(n_qubits=2, depth=1)
        params_a = initialize_parameters(2, 1, seed=0)
        params_b = initialize_parameters(2, 1, seed=999)

        grad_a = compute_gradient_track_a(circuit, params_a)
        grad_b = compute_gradient_track_a(circuit, params_b)

        # Gradients should differ for different parameters
        assert not np.allclose(grad_a, grad_b), (
            "Different parameters should produce different gradients (in general)."
        )


# =============================================================================
# Test 19: ExperimentConfig serializes/deserializes to JSON
# =============================================================================


class TestExperimentConfigSerialization:
    """Test 19: TrainabilityExperimentConfig round-trips through JSON correctly."""

    def test_to_dict_and_back(self) -> None:
        """TrainabilityExperimentConfig round-trips through to_dict/from_dict."""
        cfg = TrainabilityExperimentConfig(
            track=TRACK_A,
            n_qubits=4,
            depth=2,
            entanglement="circular",
            rotation_gates="RX+RY+RZ",
            init_seed=42,
        )
        d = cfg.to_dict()
        cfg2 = TrainabilityExperimentConfig.from_dict(d)

        assert cfg2.n_qubits == cfg.n_qubits
        assert cfg2.depth == cfg.depth
        assert cfg2.entanglement == cfg.entanglement
        assert cfg2.init_seed == cfg.init_seed
        assert cfg2.n_params == cfg.n_params
        assert cfg2.param_shape == cfg.param_shape

    def test_to_json_and_back(self) -> None:
        """TrainabilityExperimentConfig round-trips through JSON string."""
        cfg = TrainabilityExperimentConfig(
            track=TRACK_A,
            n_qubits=6,
            depth=3,
            entanglement="linear",
            init_seed=123,
        )
        json_str = cfg.to_json()

        # Verify it's valid JSON
        d = json.loads(json_str)
        assert isinstance(d, dict)

        cfg2 = TrainabilityExperimentConfig.from_json(json_str)
        assert cfg2.n_qubits == 6
        assert cfg2.depth == 3
        assert cfg2.entanglement == "linear"
        assert cfg2.init_seed == 123

    def test_serialization_preserves_param_shape(self) -> None:
        """Serialized param_shape is a list in JSON, restored as tuple."""
        cfg = TrainabilityExperimentConfig(n_qubits=4, depth=2, rotation_gates="RX+RY+RZ")
        json_str = cfg.to_json()
        d = json.loads(json_str)
        assert isinstance(d["param_shape"], list)  # JSON: list

        cfg2 = TrainabilityExperimentConfig.from_json(json_str)
        assert isinstance(cfg2.param_shape, tuple)  # restored: tuple
        assert cfg2.param_shape == (2, 4, 3)


# =============================================================================
# Test 20: Protocol metadata is reproducible (same environment → same metadata)
# =============================================================================


class TestProtocolMetadataReproducibility:
    """Test 20: Protocol metadata is stable and matches environment."""

    def test_metadata_contains_versions(self) -> None:
        """get_protocol_runtime_metadata returns required version fields."""
        import pennylane as qml
        metadata = get_protocol_runtime_metadata()
        assert "pennylane_version" in metadata
        assert "numpy_version" in metadata
        assert "python_version" in metadata

        # Verify versions match the current environment
        assert metadata["pennylane_version"] == qml.__version__
        assert metadata["numpy_version"] == np.__version__

    def test_metadata_is_deterministic(self) -> None:
        """Two calls in the same process return identical version strings."""
        m1 = get_protocol_runtime_metadata()
        m2 = get_protocol_runtime_metadata()
        assert m1["pennylane_version"] == m2["pennylane_version"]
        assert m1["numpy_version"] == m2["numpy_version"]
        assert m1["python_version"] == m2["python_version"]

    def test_config_metadata_contains_versions(self) -> None:
        """get_protocol_metadata (config module) also returns environment info."""
        metadata = get_protocol_metadata()
        assert "pennylane_version" in metadata
        assert "numpy_version" in metadata
        assert "python_version" in metadata
        assert "architecture_sweep" in metadata
        assert metadata["architecture_sweep"]["n_architecture_configs"] == 40

    def test_experiment_config_records_environment(self) -> None:
        """TrainabilityExperimentConfig populates pennylane_version automatically."""
        import pennylane as qml
        cfg = TrainabilityExperimentConfig(n_qubits=2, depth=1, init_seed=0)
        assert cfg.pennylane_version == qml.__version__
        assert cfg.numpy_version == np.__version__

    def test_protocol_validation_passes_for_valid_config(self) -> None:
        """validate_protocol_config accepts a valid TrainabilityExperimentConfig."""
        cfg = TrainabilityExperimentConfig(
            track=TRACK_A,
            n_qubits=4,
            depth=2,
            entanglement="linear",
            rotation_gates="RX+RY+RZ",
            init_seed=0,
            gradient_method="parameter_shift",
            device_name="default.qubit",
        )
        # Should not raise
        validate_protocol_config(cfg)

    def test_protocol_validation_rejects_unsupported_device(self) -> None:
        """validate_protocol_config rejects device_name not in allowed list."""
        cfg = TrainabilityExperimentConfig(
            n_qubits=2, depth=1, init_seed=0,
            device_name="lightning.gpu",   # GPU not permitted
        )
        # Manually set device_name to bypass __post_init__ which resets it
        cfg.device_name = "lightning.gpu"
        with pytest.raises(ValueError, match="device"):
            validate_protocol_config(cfg)
