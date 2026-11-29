"""
tests/test_gradient_measurement.py
====================================
Comprehensive tests for VQC Gradient Measurement (Day 37 — QML Benchmark Studio).

Tests cover all 20 required points:
 1. Basic 2-qubit gradient calculation.
 2. 4-qubit gradient calculation.
 3. 6-qubit gradient calculation.
 4. Depths 1–4.
 5. Linear entanglement.
 6. Circular entanglement.
 7. Correct parameter gradient shape.
 8. Gradient L2 norm.
 9. Mean and mean absolute gradient.
10. Variance and standard deviation (population variance ddof=0).
11. Near-zero fraction.
12. All-zero gradients.
13. Non-finite gradient detection.
14. Per-layer gradient statistics.
15. Quantum/head gradient separation (Track B).
16. Reproducibility with identical seeds.
17. Different initializations producing independent measurements.
18. Finite-difference diagnostic on a small circuit.
19. JSON serialization.
20. Measurement timing metadata.
"""

import json
import math
import numpy as np
import pytest

from backend.quantum.gradient_measurement import (
    GradientMeasurementConfig,
    GradientMeasurementResult,
    GradientStatistics,
    LayerGradientStatistics,
    calculate_gradient_statistics,
    calculate_layer_gradient_statistics,
    measure_track_a_gradients,
    measure_vqc_gradients,
    validate_gradient_values,
)
from backend.quantum.trainability_config import TRACK_A, TRACK_B
from backend.quantum.vqc_classifier import VQCClassifier, VQCClassifierConfig


# =============================================================================
# 1. Basic Qubit Counts (2, 4, 6 qubits)
# =============================================================================

def test_01_basic_2_qubit_gradient_calculation():
    """Verify gradient computation on a 2-qubit circuit."""
    cfg = GradientMeasurementConfig(n_qubits=2, depth=1, init_seed=42)
    res = measure_vqc_gradients(cfg)
    assert res.status == "success"
    assert res.quantum_gradient_stats is not None
    assert res.n_quantum_params == 2 * 1 * 3
    assert len(res.raw_quantum_gradient) == 6
    assert res.quantum_gradient_stats.is_valid
    assert np.all(np.isfinite(res.raw_quantum_gradient))


def test_02_4_qubit_gradient_calculation():
    """Verify gradient computation on a 4-qubit circuit."""
    cfg = GradientMeasurementConfig(n_qubits=4, depth=1, init_seed=123)
    res = measure_vqc_gradients(cfg)
    assert res.status == "success"
    assert res.n_quantum_params == 4 * 1 * 3
    assert len(res.raw_quantum_gradient) == 12
    assert res.quantum_gradient_stats.is_valid


def test_03_6_qubit_gradient_calculation():
    """Verify gradient computation on a 6-qubit circuit."""
    cfg = GradientMeasurementConfig(n_qubits=6, depth=1, init_seed=7)
    res = measure_vqc_gradients(cfg)
    assert res.status == "success"
    assert res.n_quantum_params == 6 * 1 * 3
    assert len(res.raw_quantum_gradient) == 18
    assert res.quantum_gradient_stats.is_valid


# =============================================================================
# 2. Depths 1–4
# =============================================================================

@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_04_depths_1_to_4(depth):
    """Verify gradient calculation across all supported depths 1 through 4."""
    cfg = GradientMeasurementConfig(n_qubits=2, depth=depth, init_seed=42)
    res = measure_vqc_gradients(cfg)
    assert res.status == "success"
    expected_params = depth * 2 * 3
    assert res.n_quantum_params == expected_params
    assert len(res.raw_quantum_gradient) == expected_params
    assert len(res.layer_gradient_stats) == depth


# =============================================================================
# 3. Entanglement Patterns (Linear and Circular)
# =============================================================================

def test_05_linear_entanglement():
    """Verify gradient calculation with linear entanglement."""
    cfg = GradientMeasurementConfig(n_qubits=4, depth=2, entanglement="linear", init_seed=10)
    res = measure_vqc_gradients(cfg)
    assert res.status == "success"
    assert res.entanglement == "linear"
    assert res.quantum_gradient_stats.is_valid


def test_06_circular_entanglement():
    """Verify gradient calculation with circular entanglement."""
    cfg = GradientMeasurementConfig(n_qubits=4, depth=2, entanglement="circular", init_seed=10)
    res = measure_vqc_gradients(cfg)
    assert res.status == "success"
    assert res.entanglement == "circular"
    assert res.quantum_gradient_stats.is_valid


# =============================================================================
# 4. Parameter Gradient Shape Matching
# =============================================================================

@pytest.mark.parametrize("n_qubits,depth", [(2, 1), (3, 2), (4, 1)])
def test_07_correct_parameter_gradient_shape(n_qubits, depth):
    """Verify gradient shape matches (depth, n_qubits, n_rotation_gates)."""
    cfg = GradientMeasurementConfig(n_qubits=n_qubits, depth=depth, init_seed=99)
    res = measure_vqc_gradients(cfg)
    expected_shape = [depth, n_qubits, 3]
    assert res.param_shape == expected_shape
    assert len(res.raw_quantum_gradient) == depth * n_qubits * 3


# =============================================================================
# 5. Gradient Statistics Properties
# =============================================================================

def test_08_gradient_l2_norm():
    """Verify exact formula for L2 norm on known vector."""
    vec = np.array([3.0, 4.0, 0.0, 0.0, 12.0])
    stats = calculate_gradient_statistics(vec)
    expected_norm = np.sqrt(3**2 + 4**2 + 12**2)  # sqrt(9 + 16 + 144) = sqrt(169) = 13.0
    assert pytest.approx(stats.gradient_l2_norm, abs=1e-9) == expected_norm


def test_09_mean_and_mean_absolute_gradient():
    """Verify mean and mean absolute calculation."""
    vec = np.array([-2.0, 2.0, -4.0, 4.0])
    stats = calculate_gradient_statistics(vec)
    assert pytest.approx(stats.gradient_mean, abs=1e-9) == 0.0
    assert pytest.approx(stats.gradient_mean_abs, abs=1e-9) == 3.0
    assert pytest.approx(stats.gradient_min, abs=1e-9) == -4.0
    assert pytest.approx(stats.gradient_max, abs=1e-9) == 4.0
    assert pytest.approx(stats.gradient_max_abs, abs=1e-9) == 4.0


def test_10_variance_and_standard_deviation():
    """Verify population variance (ddof=0) and population std dev."""
    vec = np.array([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
    # mean = 40/8 = 5.0
    # squared diffs: (2-5)^2=9, (4-5)^2=1*3=3, (5-5)^2=0, (7-5)^2=4, (9-5)^2=16 -> sum = 32
    # pop var = 32 / 8 = 4.0, std = 2.0
    stats = calculate_gradient_statistics(vec)
    assert pytest.approx(stats.gradient_variance, abs=1e-9) == 4.0
    assert pytest.approx(stats.gradient_std, abs=1e-9) == 2.0
    assert stats.variance_convention == "population (ddof=0)"


def test_11_near_zero_fraction():
    """Verify near-zero count and fraction with given threshold."""
    vec = np.array([1e-5, 2e-4, 5e-4, 0.01, 0.1])
    stats = calculate_gradient_statistics(vec, near_zero_threshold=1e-3)
    # Elements < 1e-3: 1e-5, 2e-4, 5e-4 (3 out of 5)
    assert stats.near_zero_count == 3
    assert pytest.approx(stats.near_zero_fraction, abs=1e-9) == 3.0 / 5.0


def test_12_all_zero_gradients():
    """Verify handling of exact all-zero gradient vector."""
    vec = np.zeros(12, dtype=np.float64)
    stats = calculate_gradient_statistics(vec)
    assert stats.all_zero is True
    assert stats.gradient_l2_norm == 0.0
    assert stats.gradient_mean == 0.0
    assert stats.gradient_mean_abs == 0.0
    assert stats.gradient_variance == 0.0
    assert stats.gradient_std == 0.0
    assert stats.near_zero_count == 12
    assert stats.near_zero_fraction == 1.0
    assert stats.is_valid is True


def test_13_non_finite_gradient_detection():
    """Verify non-finite (NaN, Inf) gradients are detected and not silently replaced."""
    vec = np.array([1.0, np.nan, 2.0, np.inf, -np.inf, 3.0])
    stats = calculate_gradient_statistics(vec)
    assert stats.has_non_finite is True
    assert stats.is_valid is False
    assert stats.n_parameters == 6
    assert stats.n_finite == 3
    assert stats.n_non_finite == 3
    # Finite elements are [1.0, 2.0, 3.0]
    expected_norm = np.sqrt(1**2 + 2**2 + 3**2)
    assert pytest.approx(stats.gradient_l2_norm, abs=1e-9) == expected_norm

    # All non-finite case
    all_nan = np.array([np.nan, np.nan])
    nan_stats = calculate_gradient_statistics(all_nan)
    assert nan_stats.is_valid is False
    assert nan_stats.n_finite == 0
    assert nan_stats.n_non_finite == 2
    assert math.isnan(nan_stats.gradient_l2_norm)


# =============================================================================
# 6. Per-Layer Gradient Statistics
# =============================================================================

def test_14_per_layer_gradient_statistics():
    """Verify layer-level decomposition for depth=3, n_qubits=2, 3 gates."""
    depth, n_qubits, n_gates = 3, 2, 3
    param_shape = (depth, n_qubits, n_gates)
    n_per_layer = n_qubits * n_gates  # 6
    # Construct distinct values per layer
    layer0 = np.full(n_per_layer, 1.0)
    layer1 = np.full(n_per_layer, 2.0)
    layer2 = np.full(n_per_layer, 3.0)
    grad = np.concatenate([layer0, layer1, layer2])

    layer_stats = calculate_layer_gradient_statistics(grad, param_shape)
    assert len(layer_stats) == 3

    assert layer_stats[0].layer_index == 0
    assert layer_stats[0].n_parameters == 6
    assert pytest.approx(layer_stats[0].gradient_mean, abs=1e-9) == 1.0
    assert pytest.approx(layer_stats[0].gradient_l2_norm, abs=1e-9) == np.sqrt(6 * 1.0**2)

    assert layer_stats[1].layer_index == 1
    assert pytest.approx(layer_stats[1].gradient_mean, abs=1e-9) == 2.0

    assert layer_stats[2].layer_index == 2
    assert pytest.approx(layer_stats[2].gradient_mean, abs=1e-9) == 3.0


# =============================================================================
# 7. Quantum and Classical Head Gradient Separation (Track B)
# =============================================================================

def test_15_quantum_head_gradient_separation():
    """Verify Track B multiclass gradient separation (quantum vs classical head)."""
    # Fit a small 3-class VQCClassifier
    rng = np.random.default_rng(42)
    X = rng.standard_normal((12, 4))
    y = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2])

    cfg_clf = VQCClassifierConfig(n_qubits=4, depth=1, random_state=42)
    clf = VQCClassifier(config=cfg_clf)
    clf.fit(X, y)

    meas_cfg = GradientMeasurementConfig(
        track=TRACK_B,
        n_qubits=4,
        depth=1,
        dataset="synthetic_wine",
        dataset_size=len(X),
        is_binary=False,
    )
    res = measure_vqc_gradients(meas_cfg, vqc_classifier=clf, X_batch=X[:6], y_batch=y[:6])

    assert res.status == "success"
    assert res.track == TRACK_B
    # Quantum gradient is present and has length depth * n_qubits * 3 = 12
    assert res.quantum_gradient_stats is not None
    assert len(res.raw_quantum_gradient) == 12

    # Multiclass head gradients are separated
    assert res.head_w_gradient_stats is not None
    assert res.head_b_gradient_stats is not None
    assert res.raw_head_w_gradient is not None
    assert res.raw_head_b_gradient is not None
    # Head weight shape is (n_classes, n_qubits) = (3, 4) -> 12 parameters
    assert len(res.raw_head_w_gradient) == 12
    # Head bias shape is (3,) -> 3 parameters
    assert len(res.raw_head_b_gradient) == 3


# =============================================================================
# 8. Reproducibility & Seed Independence
# =============================================================================

def test_16_reproducibility_with_identical_seeds():
    """Verify that identical seeds produce identical parameter initializations and gradients."""
    cfg1 = GradientMeasurementConfig(n_qubits=2, depth=2, init_seed=777)
    cfg2 = GradientMeasurementConfig(n_qubits=2, depth=2, init_seed=777)

    res1 = measure_vqc_gradients(cfg1)
    res2 = measure_vqc_gradients(cfg2)

    np.testing.assert_allclose(
        res1.raw_quantum_gradient,
        res2.raw_quantum_gradient,
        rtol=1e-12,
        atol=1e-12,
        err_msg="Identical seeds must yield identical gradients.",
    )
    assert res1.quantum_gradient_stats.gradient_l2_norm == res2.quantum_gradient_stats.gradient_l2_norm


def test_17_different_initializations_produce_independent_measurements():
    """Verify that distinct seeds produce different gradients."""
    cfg1 = GradientMeasurementConfig(n_qubits=2, depth=2, init_seed=101)
    cfg2 = GradientMeasurementConfig(n_qubits=2, depth=2, init_seed=202)

    res1 = measure_vqc_gradients(cfg1)
    res2 = measure_vqc_gradients(cfg2)

    diff = np.max(np.abs(np.array(res1.raw_quantum_gradient) - np.array(res2.raw_quantum_gradient)))
    assert diff > 1e-4, "Different seeds should produce noticeably different parameter gradients."


# =============================================================================
# 9. Finite-Difference Diagnostic Validation
# =============================================================================

def test_18_finite_difference_diagnostic_on_small_circuit():
    """Verify finite-difference diagnostic matches autodiff on a small 2-qubit circuit."""
    cfg = GradientMeasurementConfig(
        n_qubits=2,
        depth=1,
        init_seed=42,
        validate_finite_diff=True,
        fd_epsilon=1e-4,
        fd_tolerance=1e-2,
    )
    res = measure_vqc_gradients(cfg)
    assert res.validation_status == "passed"
    assert res.validation_fd_max_relative_error is not None
    assert res.validation_fd_max_relative_error < 1e-2


# =============================================================================
# 10. Serialization and Timing Metadata
# =============================================================================

def test_19_json_serialization():
    """Verify GradientMeasurementResult serializes to valid JSON and deserializes cleanly."""
    cfg = GradientMeasurementConfig(n_qubits=2, depth=2, init_seed=42)
    res = measure_vqc_gradients(cfg)

    json_str = res.to_json()
    assert isinstance(json_str, str)

    parsed = json.loads(json_str)
    assert parsed["experiment_id"] == res.experiment_id
    assert parsed["n_qubits"] == 2
    assert parsed["depth"] == 2
    assert parsed["status"] == "success"
    assert "quantum_gradient_stats" in parsed
    assert len(parsed["layer_gradient_stats"]) == 2
    assert len(parsed["raw_quantum_gradient"]) == 12


def test_20_measurement_timing_metadata():
    """Verify timing breakdowns are non-negative and properly isolated."""
    cfg = GradientMeasurementConfig(n_qubits=2, depth=1, init_seed=42, validate_finite_diff=True)
    res = measure_vqc_gradients(cfg)

    assert res.circuit_construction_time_s >= 0.0
    assert res.gradient_calculation_time_s > 0.0
    assert res.validation_time_s >= 0.0
    assert res.total_measurement_time_s >= (
        res.circuit_construction_time_s + res.gradient_calculation_time_s + res.validation_time_s
    ) * 0.9  # allowing small float/measurement tolerance
