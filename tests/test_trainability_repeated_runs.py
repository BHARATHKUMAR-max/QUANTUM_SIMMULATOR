"""
tests/test_trainability_repeated_runs.py
=========================================
Unit tests for Repeated VQC Gradient Initializations (Day 38 — QML Benchmark Studio).

Tests cover all 24 required points:
 1. Minimum 10 initializations enforced.
 2. Diagnostic mode behaviour permits < 10 initializations.
 3. 20 and 30 initialization configurations accepted.
 4. Seed derivation reproducibility.
 5. Unique initialization seeds.
 6. Independent parameter tensors.
 7. Same master seed produces identical repeated results.
 8. Different master seeds produce different initialization sequences.
 9. Correct invocation of Day37 measurement module.
10. Individual result records have all required fields.
11. Aggregate mean calculated accurately.
12. Aggregate sample standard deviation (ddof=1, None if N < 2).
13. Median and IQR calculations.
14. Near-zero fraction aggregation.
15. Per-layer aggregation across initializations.
16. Failure containment (mocked exception does not crash sweep).
17. Numerical-invalid run handling (not counted as success).
18. Failed runs are not treated as zero gradients.
19. JSON save/load round-trip.
20. Incompatible parameter shape handling in layer aggregation.
21. Track A execution end-to-end.
22. Track B quantum/head gradient separation.
23. Global NumPy random state remains unchanged.
24. Timing metadata is preserved.
"""

import json
import os
import tempfile
import numpy as np
import pytest

from backend.quantum.trainability_config import (
    TRACK_A,
    TRACK_B,
    derive_trial_seeds,
)
from backend.quantum.trainability_repeated_runs import (
    InitializationRunResult,
    RepeatedInitializationConfig,
    RepeatedInitializationResult,
    aggregate_gradient_measurements,
    aggregate_per_layer_measurements,
    run_repeated_gradient_measurements,
    validate_initialization_seeds,
)
from backend.quantum.vqc_classifier import VQCClassifier, VQCClassifierConfig


# =============================================================================
# 1. Minimum 10 Initializations Enforced
# =============================================================================

def test_01_minimum_10_initializations_enforced():
    """Verify that fewer than 10 initializations raises ValueError in standard mode."""
    with pytest.raises(ValueError, match="at least 10"):
        RepeatedInitializationConfig(n_initializations=9, diagnostic_mode=False)

    with pytest.raises(ValueError, match="at least 10"):
        RepeatedInitializationConfig(n_initializations=1, diagnostic_mode=False)


# =============================================================================
# 2. Diagnostic Mode Behavior
# =============================================================================

def test_02_diagnostic_mode_behavior():
    """Verify diagnostic_mode or allow_small_samples permits < 10 initializations."""
    cfg1 = RepeatedInitializationConfig(n_initializations=3, diagnostic_mode=True)
    assert cfg1.n_initializations == 3
    assert cfg1.diagnostic_mode is True

    cfg2 = RepeatedInitializationConfig(n_initializations=2, allow_small_samples=True)
    assert cfg2.n_initializations == 2
    assert cfg2.diagnostic_mode is True


# =============================================================================
# 3. 20 and 30 Initialization Configurations Accepted
# =============================================================================

@pytest.mark.parametrize("n_inits", [10, 20, 30, 50])
def test_03_various_initialization_counts_accepted(n_inits):
    """Verify 10, 20, 30, and larger initialization counts are accepted."""
    cfg = RepeatedInitializationConfig(n_initializations=n_inits)
    assert cfg.n_initializations == n_inits


# =============================================================================
# 4. Seed Derivation Reproducibility
# =============================================================================

def test_04_seed_derivation_reproducibility():
    """Verify same master seed produces identical seed sequence."""
    seeds_a = derive_trial_seeds(base_seed=42, n_trials=10)
    seeds_b = derive_trial_seeds(base_seed=42, n_trials=10)
    assert seeds_a == seeds_b
    assert len(seeds_a) == 10


# =============================================================================
# 5. Unique Initialization Seeds
# =============================================================================

def test_05_unique_initialization_seeds():
    """Verify derived seeds are all unique integers and pass validation."""
    seeds = derive_trial_seeds(base_seed=12345, n_trials=30)
    assert len(seeds) == 30
    assert len(set(seeds)) == 30
    assert validate_initialization_seeds(seeds) is True

    # Check that duplicates raise ValueError
    with pytest.raises(ValueError, match="unique"):
        validate_initialization_seeds([1, 2, 3, 2])

    # Check non-integer raises TypeError
    with pytest.raises(TypeError, match="integer"):
        validate_initialization_seeds([1, 2, "3"])


# =============================================================================
# 6. Independent Parameter Tensors
# =============================================================================

def test_06_independent_parameter_tensors():
    """Verify each initialization seed produces an independent, non-identical parameter tensor."""
    from backend.quantum.trainability_protocol import initialize_parameters
    seeds = derive_trial_seeds(base_seed=999, n_trials=5)
    params = [initialize_parameters(2, 1, seed=s) for s in seeds]

    for i in range(len(params)):
        for j in range(i + 1, len(params)):
            diff = np.max(np.abs(params[i] - params[j]))
            assert diff > 1e-4, f"Parameters for seed {seeds[i]} and {seeds[j]} are identical!"


# =============================================================================
# 7. Same Master Seed Produces Identical Repeated Results
# =============================================================================

def test_07_same_master_seed_identical_results():
    """Verify complete repeated run reproducibility with identical master seed."""
    cfg1 = RepeatedInitializationConfig(n_qubits=2, depth=1, n_initializations=2, master_seed=42, diagnostic_mode=True)
    cfg2 = RepeatedInitializationConfig(n_qubits=2, depth=1, n_initializations=2, master_seed=42, diagnostic_mode=True)

    res1 = run_repeated_gradient_measurements(cfg1)
    res2 = run_repeated_gradient_measurements(cfg2)

    assert res1.successful_initializations == res2.successful_initializations
    for r1, r2 in zip(res1.individual_runs, res2.individual_runs):
        assert r1.initialization_seed == r2.initialization_seed
        assert pytest.approx(r1.gradient_l2_norm, abs=1e-12) == r2.gradient_l2_norm
        np.testing.assert_allclose(r1.raw_quantum_gradient, r2.raw_quantum_gradient, rtol=1e-12)


# =============================================================================
# 8. Different Master Seeds Produce Different Results
# =============================================================================

def test_08_different_master_seeds_different_results():
    """Verify different master seeds produce different seed sequences and gradients."""
    cfg1 = RepeatedInitializationConfig(n_qubits=2, depth=1, n_initializations=2, master_seed=111, diagnostic_mode=True)
    cfg2 = RepeatedInitializationConfig(n_qubits=2, depth=1, n_initializations=2, master_seed=222, diagnostic_mode=True)

    res1 = run_repeated_gradient_measurements(cfg1)
    res2 = run_repeated_gradient_measurements(cfg2)

    seeds1 = [r.initialization_seed for r in res1.individual_runs]
    seeds2 = [r.initialization_seed for r in res2.individual_runs]
    assert seeds1 != seeds2
    assert res1.individual_runs[0].gradient_l2_norm != res2.individual_runs[0].gradient_l2_norm


# =============================================================================
# 9. Correct Invocation of Day 37 Measurement Module
# =============================================================================

def test_09_correct_invocation_of_day37_module():
    """Verify that Day 37's measure_vqc_gradients is invoked properly for each seed."""
    cfg = RepeatedInitializationConfig(n_qubits=2, depth=1, n_initializations=2, master_seed=42, diagnostic_mode=True)
    res = run_repeated_gradient_measurements(cfg)

    assert len(res.individual_runs) == 2
    for r in res.individual_runs:
        assert r.run_status == "success"
        assert r.gradient_l2_norm is not None
        assert r.gradient_l2_norm > 0
        assert r.numerical_validation_status == "passed"


# =============================================================================
# 10. Individual Result Records Have All Required Fields
# =============================================================================

def test_10_individual_result_records_fields():
    """Verify each individual run record has all expected metadata and metrics."""
    cfg = RepeatedInitializationConfig(n_qubits=2, depth=1, n_initializations=2, master_seed=42, diagnostic_mode=True)
    res = run_repeated_gradient_measurements(cfg)
    r = res.individual_runs[0]

    assert r.experiment_id != ""
    assert r.configuration_id != ""
    assert r.track == TRACK_A
    assert r.n_qubits == 2
    assert r.depth == 1
    assert r.entanglement == "linear"
    assert r.initialization_index == 0
    assert isinstance(r.initialization_seed, int)
    assert r.param_shape == [1, 2, 3]
    assert r.n_parameters == 6
    assert r.objective != ""
    assert r.observable != ""
    assert r.gradient_l2_norm is not None
    assert r.gradient_mean is not None
    assert r.gradient_mean_abs is not None
    assert r.gradient_variance is not None
    assert r.gradient_std is not None
    assert r.near_zero_fraction is not None
    assert r.non_finite_count == 0
    assert len(r.per_layer_statistics) == 1
    assert r.gradient_calculation_duration >= 0.0
    assert r.run_status == "success"
    assert len(r.raw_quantum_gradient) == 6


# =============================================================================
# 11. Aggregate Mean
# =============================================================================

def test_11_aggregate_mean_calculation():
    """Verify aggregate mean of L2 norm and mean_abs over known synthetic runs."""
    runs = [
        InitializationRunResult(
            experiment_id="1", configuration_id="c", track="a", n_qubits=2, depth=1,
            entanglement="linear", rotation_gates="RX+RY+RZ", initialization_index=0,
            initialization_seed=1, param_shape=[1, 2, 3], n_parameters=6,
            gradient_l2_norm=2.0, gradient_mean_abs=0.5, gradient_variance=0.1,
            near_zero_fraction=0.0, run_status="success",
        ),
        InitializationRunResult(
            experiment_id="2", configuration_id="c", track="a", n_qubits=2, depth=1,
            entanglement="linear", rotation_gates="RX+RY+RZ", initialization_index=1,
            initialization_seed=2, param_shape=[1, 2, 3], n_parameters=6,
            gradient_l2_norm=4.0, gradient_mean_abs=1.5, gradient_variance=0.3,
            near_zero_fraction=0.2, run_status="success",
        ),
    ]
    agg = aggregate_gradient_measurements(runs)
    assert agg["successful_initializations"] == 2
    assert pytest.approx(agg["norm_distribution"]["mean_l2_norm"], abs=1e-9) == 3.0
    assert pytest.approx(agg["magnitude_distribution"]["mean_of_mean_abs"], abs=1e-9) == 1.0


# =============================================================================
# 12. Aggregate Sample Standard Deviation (ddof=1)
# =============================================================================

def test_12_aggregate_sample_std_ddof1():
    """Verify sample standard deviation with ddof=1, and None when N < 2."""
    runs = [
        InitializationRunResult(
            experiment_id="1", configuration_id="c", track="a", n_qubits=2, depth=1,
            entanglement="linear", rotation_gates="RX+RY+RZ", initialization_index=0,
            initialization_seed=1, param_shape=[1, 2, 3], n_parameters=6,
            gradient_l2_norm=10.0, gradient_mean_abs=1.0, gradient_variance=0.1,
            near_zero_fraction=0.0, run_status="success",
        ),
        InitializationRunResult(
            experiment_id="2", configuration_id="c", track="a", n_qubits=2, depth=1,
            entanglement="linear", rotation_gates="RX+RY+RZ", initialization_index=1,
            initialization_seed=2, param_shape=[1, 2, 3], n_parameters=6,
            gradient_l2_norm=20.0, gradient_mean_abs=2.0, gradient_variance=0.2,
            near_zero_fraction=0.1, run_status="success",
        ),
    ]
    agg = aggregate_gradient_measurements(runs)
    # Norms: 10, 20 -> diffs from mean 15 are -5, 5 -> sum sq = 50 -> sample var = 50/(2-1) = 50 -> sample std = sqrt(50)
    expected_std = np.sqrt(50.0)
    assert pytest.approx(agg["norm_distribution"]["std_l2_norm"], abs=1e-9) == expected_std

    # Single run -> sample std should be None
    agg_single = aggregate_gradient_measurements([runs[0]])
    assert agg_single["norm_distribution"]["std_l2_norm"] is None
    assert agg_single["magnitude_distribution"]["std_of_mean_abs"] is None


# =============================================================================
# 13. Median and IQR
# =============================================================================

def test_13_median_and_iqr_calculation():
    """Verify median, min, max, and IQR calculations."""
    norms = [1.0, 2.0, 5.0, 8.0, 10.0]
    runs = [
        InitializationRunResult(
            experiment_id=str(i), configuration_id="c", track="a", n_qubits=2, depth=1,
            entanglement="linear", rotation_gates="RX+RY+RZ", initialization_index=i,
            initialization_seed=i, param_shape=[1, 2, 3], n_parameters=6,
            gradient_l2_norm=val, gradient_mean_abs=0.1, gradient_variance=0.01,
            near_zero_fraction=0.0, run_status="success",
        )
        for i, val in enumerate(norms)
    ]
    agg = aggregate_gradient_measurements(runs)
    norm_dist = agg["norm_distribution"]
    assert pytest.approx(norm_dist["median_l2_norm"], abs=1e-9) == 5.0
    assert pytest.approx(norm_dist["min_l2_norm"], abs=1e-9) == 1.0
    assert pytest.approx(norm_dist["max_l2_norm"], abs=1e-9) == 10.0
    q25 = np.percentile(norms, 25)
    q75 = np.percentile(norms, 75)
    assert pytest.approx(norm_dist["iqr_l2_norm"], abs=1e-9) == (q75 - q25)


# =============================================================================
# 14. Near-Zero Fraction Aggregation
# =============================================================================

def test_14_near_zero_fraction_aggregation():
    """Verify near-zero metrics across initializations."""
    runs = [
        InitializationRunResult(
            experiment_id="1", configuration_id="c", track="a", n_qubits=2, depth=1,
            entanglement="linear", rotation_gates="RX+RY+RZ", initialization_index=0,
            initialization_seed=1, param_shape=[1, 2, 3], n_parameters=6,
            gradient_l2_norm=1.0, gradient_mean_abs=0.1, gradient_variance=0.01,
            near_zero_fraction=0.8, run_status="success",  # dominant near-zero (>0.5)
        ),
        InitializationRunResult(
            experiment_id="2", configuration_id="c", track="a", n_qubits=2, depth=1,
            entanglement="linear", rotation_gates="RX+RY+RZ", initialization_index=1,
            initialization_seed=2, param_shape=[1, 2, 3], n_parameters=6,
            gradient_l2_norm=1.0, gradient_mean_abs=0.1, gradient_variance=0.01,
            near_zero_fraction=0.2, run_status="success",  # not dominant (<0.5)
        ),
    ]
    agg = aggregate_gradient_measurements(runs)
    nz = agg["near_zero_behaviour"]
    assert pytest.approx(nz["mean_near_zero_fraction"], abs=1e-9) == 0.5
    assert pytest.approx(nz["median_near_zero_fraction"], abs=1e-9) == 0.5
    assert pytest.approx(nz["near_zero_initialization_fraction"], abs=1e-9) == 0.5


# =============================================================================
# 15. Per-Layer Aggregation
# =============================================================================

def test_15_per_layer_aggregation():
    """Verify per-layer statistics aggregation across runs."""
    runs = [
        InitializationRunResult(
            experiment_id="1", configuration_id="c", track="a", n_qubits=2, depth=2,
            entanglement="linear", rotation_gates="RX+RY+RZ", initialization_index=0,
            initialization_seed=1, param_shape=[2, 2, 3], n_parameters=12,
            gradient_l2_norm=2.0, gradient_mean_abs=0.2, gradient_variance=0.02,
            run_status="success",
            per_layer_statistics=[
                {"layer_index": 0, "n_parameters": 6, "gradient_l2_norm": 1.0, "gradient_mean": 0.1, "gradient_mean_abs": 0.1, "gradient_variance": 0.01, "near_zero_fraction": 0.0},
                {"layer_index": 1, "n_parameters": 6, "gradient_l2_norm": 2.0, "gradient_mean": 0.2, "gradient_mean_abs": 0.2, "gradient_variance": 0.02, "near_zero_fraction": 0.0},
            ],
        ),
        InitializationRunResult(
            experiment_id="2", configuration_id="c", track="a", n_qubits=2, depth=2,
            entanglement="linear", rotation_gates="RX+RY+RZ", initialization_index=1,
            initialization_seed=2, param_shape=[2, 2, 3], n_parameters=12,
            gradient_l2_norm=4.0, gradient_mean_abs=0.4, gradient_variance=0.04,
            run_status="success",
            per_layer_statistics=[
                {"layer_index": 0, "n_parameters": 6, "gradient_l2_norm": 3.0, "gradient_mean": 0.3, "gradient_mean_abs": 0.3, "gradient_variance": 0.03, "near_zero_fraction": 0.1},
                {"layer_index": 1, "n_parameters": 6, "gradient_l2_norm": 4.0, "gradient_mean": 0.4, "gradient_mean_abs": 0.4, "gradient_variance": 0.04, "near_zero_fraction": 0.1},
            ],
        ),
    ]
    layer_aggs = aggregate_per_layer_measurements(runs)
    assert len(layer_aggs) == 2
    # Layer 0: norms 1.0, 3.0 -> mean 2.0
    assert pytest.approx(layer_aggs[0]["mean_l2_norm"], abs=1e-9) == 2.0
    # Layer 1: norms 2.0, 4.0 -> mean 3.0
    assert pytest.approx(layer_aggs[1]["mean_l2_norm"], abs=1e-9) == 3.0


# =============================================================================
# 16. Failure Containment
# =============================================================================

def test_16_failure_containment(monkeypatch):
    """Verify that a failure in one initialization does not terminate the sweep."""
    from backend.quantum import trainability_repeated_runs

    # Mock measure_vqc_gradients to raise RuntimeError on the 2nd run
    orig_measure = trainability_repeated_runs.measure_vqc_gradients
    call_count = 0

    def mock_measure(config, *args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise RuntimeError("Simulated execution failure in trial 2")
        return orig_measure(config, *args, **kwargs)

    monkeypatch.setattr(trainability_repeated_runs, "measure_vqc_gradients", mock_measure)

    cfg = RepeatedInitializationConfig(n_qubits=2, depth=1, n_initializations=3, master_seed=42, diagnostic_mode=True)
    res = run_repeated_gradient_measurements(cfg)

    assert res.requested_initializations == 3
    assert res.successful_initializations == 2
    assert res.failed_initializations == 1
    assert res.individual_runs[1].run_status == "failed"
    assert "Simulated execution failure" in res.individual_runs[1].failure_message
    assert res.individual_runs[0].run_status == "success"
    assert res.individual_runs[2].run_status == "success"


# =============================================================================
# 17. Numerical-Invalid Run Handling
# =============================================================================

def test_17_numerical_invalid_run_handling():
    """Verify that a numerically invalid run is marked appropriately and not counted as success."""
    runs = [
        InitializationRunResult(
            experiment_id="1", configuration_id="c", track="a", n_qubits=2, depth=1,
            entanglement="linear", rotation_gates="RX+RY+RZ", initialization_index=0,
            initialization_seed=1, param_shape=[1, 2, 3], n_parameters=6,
            gradient_l2_norm=1.0, gradient_mean_abs=0.2, gradient_variance=0.02,
            run_status="success",
        ),
        InitializationRunResult(
            experiment_id="2", configuration_id="c", track="a", n_qubits=2, depth=1,
            entanglement="linear", rotation_gates="RX+RY+RZ", initialization_index=1,
            initialization_seed=2, param_shape=[1, 2, 3], n_parameters=6,
            non_finite_count=2, run_status="numerically_invalid",
            failure_message="NaN gradients detected",
        ),
    ]
    agg = aggregate_gradient_measurements(runs)
    assert agg["requested_initializations"] == 2
    assert agg["successful_initializations"] == 1
    assert agg["numerically_invalid_initializations"] == 1
    assert agg["failed_initializations"] == 0
    assert pytest.approx(agg["success_rate"], abs=1e-9) == 0.5
    assert pytest.approx(agg["failure_rate"], abs=1e-9) == 0.5


# =============================================================================
# 18. Failed Runs Are Not Treated as Zero Gradients
# =============================================================================

def test_18_failed_runs_not_treated_as_zero_gradients():
    """Verify failed runs are excluded from mean norm, not imputed as 0.0."""
    runs = [
        InitializationRunResult(
            experiment_id="1", configuration_id="c", track="a", n_qubits=2, depth=1,
            entanglement="linear", rotation_gates="RX+RY+RZ", initialization_index=0,
            initialization_seed=1, param_shape=[1, 2, 3], n_parameters=6,
            gradient_l2_norm=6.0, gradient_mean_abs=1.0, gradient_variance=0.1,
            run_status="success",
        ),
        InitializationRunResult(
            experiment_id="2", configuration_id="c", track="a", n_qubits=2, depth=1,
            entanglement="linear", rotation_gates="RX+RY+RZ", initialization_index=1,
            initialization_seed=2, param_shape=[1, 2, 3], n_parameters=6,
            run_status="failed",
        ),
    ]
    agg = aggregate_gradient_measurements(runs)
    # If failed was treated as 0.0, mean would be (6.0 + 0.0)/2 = 3.0. Correct is 6.0!
    assert pytest.approx(agg["norm_distribution"]["mean_l2_norm"], abs=1e-9) == 6.0


# =============================================================================
# 19. JSON Save/Load Round-Trip
# =============================================================================

def test_19_json_save_load_round_trip():
    """Verify RepeatedInitializationResult serializes to JSON, saves, and reloads identically."""
    cfg = RepeatedInitializationConfig(n_qubits=2, depth=1, n_initializations=2, master_seed=42, diagnostic_mode=True)
    res = run_repeated_gradient_measurements(cfg)

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "test_result.json")
        saved_path = res.save(filepath)
        assert os.path.exists(saved_path)

        loaded = RepeatedInitializationResult.load(saved_path)
        assert loaded.master_seed == res.master_seed
        assert loaded.requested_initializations == res.requested_initializations
        assert loaded.successful_initializations == res.successful_initializations
        assert len(loaded.individual_runs) == len(res.individual_runs)
        assert pytest.approx(
            loaded.aggregate_statistics["norm_distribution"]["mean_l2_norm"], abs=1e-9
        ) == res.aggregate_statistics["norm_distribution"]["mean_l2_norm"]


# =============================================================================
# 20. Incompatible Parameter Shape Handling
# =============================================================================

def test_20_incompatible_parameter_shape_handling():
    """Verify layer aggregation safely handles incompatible parameter shapes."""
    runs = [
        InitializationRunResult(
            experiment_id="1", configuration_id="c1", track="a", n_qubits=2, depth=1,
            entanglement="linear", rotation_gates="RX+RY+RZ", initialization_index=0,
            initialization_seed=1, param_shape=[1, 2, 3], n_parameters=6,
            gradient_l2_norm=1.0, run_status="success",
            per_layer_statistics=[{"layer_index": 0, "gradient_l2_norm": 1.0}],
        ),
        InitializationRunResult(
            experiment_id="2", configuration_id="c2", track="a", n_qubits=4, depth=2,
            entanglement="linear", rotation_gates="RX+RY+RZ", initialization_index=1,
            initialization_seed=2, param_shape=[2, 4, 3], n_parameters=24,  # different shape!
            gradient_l2_norm=2.0, run_status="success",
            per_layer_statistics=[{"layer_index": 0, "gradient_l2_norm": 1.0}, {"layer_index": 1, "gradient_l2_norm": 1.0}],
        ),
    ]
    # Incompatible shapes are filtered out; only runs matching the first run's shape are aggregated
    layer_aggs = aggregate_per_layer_measurements(runs)
    assert len(layer_aggs) == 1
    assert layer_aggs[0]["n_observations"] == 1


# =============================================================================
# 21. Track A Execution End-to-End
# =============================================================================

def test_21_track_a_execution():
    """Verify end-to-end Track A execution across 10 initializations."""
    cfg = RepeatedInitializationConfig(
        track=TRACK_A,
        n_qubits=2,
        depth=1,
        entanglement="linear",
        n_initializations=10,
        master_seed=42,
    )
    res = run_repeated_gradient_measurements(cfg)
    assert res.requested_initializations == 10
    assert res.successful_initializations == 10
    assert res.failed_initializations == 0
    assert res.success_rate == 1.0
    assert res.aggregate_statistics["norm_distribution"]["mean_l2_norm"] > 0
    assert res.aggregate_statistics["norm_distribution"]["std_l2_norm"] is not None


# =============================================================================
# 22. Track B Quantum/Head Gradient Separation
# =============================================================================

def test_22_track_b_quantum_head_gradient_separation():
    """Verify Track B repeated execution preserves quantum and classical head gradient separation."""
    rng = np.random.default_rng(42)
    X = rng.standard_normal((12, 4))
    y = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2])

    cfg_clf = VQCClassifierConfig(n_qubits=4, depth=1, random_state=42)
    clf = VQCClassifier(config=cfg_clf)
    clf.fit(X, y)

    cfg = RepeatedInitializationConfig(
        track=TRACK_B,
        n_qubits=4,
        depth=1,
        n_initializations=2,
        master_seed=42,
        diagnostic_mode=True,
        dataset="synthetic_wine",
        dataset_size=len(X),
        is_binary=False,
    )
    res = run_repeated_gradient_measurements(cfg, vqc_classifier=clf, X_batch=X[:6], y_batch=y[:6])

    assert res.successful_initializations == 2
    for r in res.individual_runs:
        assert r.run_status == "success"
        assert len(r.raw_quantum_gradient) == 12
        assert len(r.raw_head_w_gradient) == 12
        assert len(r.raw_head_b_gradient) == 3


# =============================================================================
# 23. Global NumPy Random State Remains Unchanged
# =============================================================================

def test_23_global_numpy_random_state_preserved():
    """Verify that running repeated gradient measurements does not mutate global NumPy RNG state."""
    # Seed global RNG and capture state
    np.random.seed(12345)
    state_before = np.random.get_state()

    cfg = RepeatedInitializationConfig(
        n_qubits=2,
        depth=1,
        n_initializations=3,
        master_seed=42,
        diagnostic_mode=True,
    )
    _ = run_repeated_gradient_measurements(cfg)

    state_after = np.random.get_state()
    # Compare state components (string, array of uint32, int, int, float)
    assert state_before[0] == state_after[0]
    np.testing.assert_array_equal(state_before[1], state_after[1])
    assert state_before[2:] == state_after[2:]


# =============================================================================
# 24. Timing Metadata Is Preserved
# =============================================================================

def test_24_timing_metadata_preserved():
    """Verify that timing duration is recorded for individual runs and metadata is attached."""
    cfg = RepeatedInitializationConfig(
        n_qubits=2,
        depth=1,
        n_initializations=2,
        master_seed=42,
        diagnostic_mode=True,
    )
    res = run_repeated_gradient_measurements(cfg)

    for r in res.individual_runs:
        assert r.gradient_calculation_duration > 0.0

    meta = res.reproducibility_metadata
    assert "pennylane_version" in meta
    assert "numpy_version" in meta
    assert "python_version" in meta
    assert "timestamp" in meta
    assert "sample_std_convention" in meta
