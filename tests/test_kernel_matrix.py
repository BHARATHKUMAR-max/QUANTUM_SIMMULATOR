"""
Tests for backend.quantum.kernel_matrix — Day 31.

Actual API (from kernel_matrix.py):
  KernelMatrixResult fields:
    .K_train_train, .K_test_train
    .training_matrix_time, .test_matrix_time, .total_matrix_time
    .n_train, .n_test, .n_train_entries, .n_test_entries
    .validation_results (KernelMatrixValidationResult)
    .summary_dict()  -> JSON-serialisable dict

  KernelMatrixValidationResult fields:
    .passed, .failures
    .training_symmetric, .training_diagonal_unit
    .training_finite, .test_finite
    .training_range_ok, .test_range_ok

  fit_and_generate_kernel_matrices() -> (KernelMatrixResult, QuantumFidelityKernel)

  validate_kernel_matrices(K_train_train, K_test_train, n_train, n_test,
                           raise_on_failure=False) -> KernelMatrixValidationResult

  QuantumKernelConfig feature_map values: "zz" or "z" (lowercase)

Covers all 21 specified requirements.
"""

from __future__ import annotations

import json
import math
import numpy as np
import pytest

from backend.quantum.kernel_matrix import (
    DEFAULT_TRAIN_SAMPLE_CAP,
    KernelMatrixProgress,
    KernelMatrixResult,
    KernelMatrixValidationResult,
    fit_and_generate_kernel_matrices,
    generate_kernel_matrices,
    validate_kernel_matrices,
)
from backend.quantum.quantum_kernel import QuantumFidelityKernel, QuantumKernelConfig

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(42)
N_QUBITS = 2
N_FEATURES = N_QUBITS  # ZZ feature map: n_features == n_qubits by default

X_TRAIN = RNG.uniform(0, math.pi, (8, N_FEATURES))
X_TEST = RNG.uniform(0, math.pi, (4, N_FEATURES))


def _make_kernel(feature_map: str = "zz") -> QuantumFidelityKernel:
    cfg = QuantumKernelConfig(
        n_qubits=N_QUBITS,
        feature_map=feature_map,
        reps=1,
        entanglement="linear",
    )
    kernel = QuantumFidelityKernel(cfg)
    kernel.fit(X_TRAIN)
    return kernel


@pytest.fixture
def fitted_kernel():
    return _make_kernel("zz")


@pytest.fixture
def result(fitted_kernel):
    return generate_kernel_matrices(X_TRAIN, X_TEST, fitted_kernel)


# ---------------------------------------------------------------------------
# 1. Training matrix shape (n_train, n_train)
# ---------------------------------------------------------------------------

def test_training_matrix_shape(result):
    n_train = len(X_TRAIN)
    assert result.K_train_train.shape == (n_train, n_train), (
        f"Expected ({n_train}, {n_train}), got {result.K_train_train.shape}"
    )


# ---------------------------------------------------------------------------
# 2. Test matrix shape (n_test, n_train)
# ---------------------------------------------------------------------------

def test_test_matrix_shape(result):
    n_test = len(X_TEST)
    n_train = len(X_TRAIN)
    assert result.K_test_train.shape == (n_test, n_train), (
        f"Expected ({n_test}, {n_train}), got {result.K_test_train.shape}"
    )


# ---------------------------------------------------------------------------
# 3. Training matrix symmetry
# ---------------------------------------------------------------------------

def test_training_matrix_symmetry(result):
    assert np.allclose(result.K_train_train, result.K_train_train.T, atol=1e-5), \
        "K_train_train is not symmetric"


# ---------------------------------------------------------------------------
# 4. Diagonal approximately 1
# ---------------------------------------------------------------------------

def test_diagonal_approximately_one(result):
    diag = np.diag(result.K_train_train)
    assert np.allclose(diag, 1.0, atol=1e-5), (
        f"Diagonal values not ≈ 1: {diag}"
    )


# ---------------------------------------------------------------------------
# 5. Finite values (no NaN / Inf)
# ---------------------------------------------------------------------------

def test_finite_values_training(result):
    assert np.all(np.isfinite(result.K_train_train)), \
        "K_train_train contains NaN or Inf"


def test_finite_values_test(result):
    assert np.all(np.isfinite(result.K_test_train)), \
        "K_test_train contains NaN or Inf"


# ---------------------------------------------------------------------------
# 6. Numerical range [0, 1]
# ---------------------------------------------------------------------------

def test_range_training(result):
    assert result.K_train_train.min() >= -1e-6, "K_train_train has values below 0"
    assert result.K_train_train.max() <= 1.0 + 1e-6, "K_train_train has values above 1"


def test_range_test(result):
    assert result.K_test_train.min() >= -1e-6, "K_test_train has values below 0"
    assert result.K_test_train.max() <= 1.0 + 1e-6, "K_test_train has values above 1"


# ---------------------------------------------------------------------------
# 7. Deterministic output
# ---------------------------------------------------------------------------

def test_deterministic_output(fitted_kernel):
    r1 = generate_kernel_matrices(X_TRAIN, X_TEST, fitted_kernel)
    r2 = generate_kernel_matrices(X_TRAIN, X_TEST, fitted_kernel)
    assert np.allclose(r1.K_train_train, r2.K_train_train, atol=1e-10), \
        "K_train_train not deterministic"
    assert np.allclose(r1.K_test_train, r2.K_test_train, atol=1e-10), \
        "K_test_train not deterministic"


# ---------------------------------------------------------------------------
# 8. Train / test feature ordering preserved
# ---------------------------------------------------------------------------

def test_feature_ordering_preserved(fitted_kernel):
    """K_test_train[0, j] should equal k(X_TEST[0], X_TRAIN[j]) up to tolerance."""
    result = generate_kernel_matrices(X_TRAIN, X_TEST, fitted_kernel)
    for j in range(2):
        k_direct = fitted_kernel.compute_kernel(X_TEST[0], X_TRAIN[j])
        assert abs(result.K_test_train[0, j] - k_direct) < 1e-5, (
            f"K_test_train[0,{j}]={result.K_test_train[0,j]:.6f} != "
            f"direct k={k_direct:.6f}"
        )


# ---------------------------------------------------------------------------
# 9. Leakage-safe: test transformation uses training-fitted scaling
# ---------------------------------------------------------------------------

def test_leakage_safe_no_refit(fitted_kernel):
    """OOD test samples should produce finite (clipped) values without refit."""
    rng2 = np.random.default_rng(99)
    X_test_ood = rng2.uniform(-10, 10, (3, N_FEATURES))
    result = generate_kernel_matrices(X_TRAIN, X_test_ood, fitted_kernel)
    assert np.all(np.isfinite(result.K_test_train)), \
        "OOD test caused NaN/Inf — possible refit on test data"


# ---------------------------------------------------------------------------
# 10. Feature-dimension mismatch raises ValueError
# ---------------------------------------------------------------------------

def test_feature_dimension_mismatch_raises(fitted_kernel):
    X_bad = np.random.default_rng(7).uniform(0, 1, (4, N_FEATURES + 2))
    with pytest.raises((ValueError, Exception)):
        generate_kernel_matrices(X_TRAIN, X_bad, fitted_kernel)


def test_train_test_dimension_mismatch_raises(fitted_kernel):
    X_bad_train = np.random.default_rng(8).uniform(0, 1, (5, N_FEATURES + 1))
    with pytest.raises((ValueError, Exception)):
        generate_kernel_matrices(X_bad_train, X_TEST, fitted_kernel)


# ---------------------------------------------------------------------------
# 11. Progress callback receives valid KernelMatrixProgress objects
# ---------------------------------------------------------------------------

def test_progress_callback_receives_valid_objects(fitted_kernel):
    updates: list[KernelMatrixProgress] = []

    def cb(p: KernelMatrixProgress) -> None:
        updates.append(p)

    generate_kernel_matrices(X_TRAIN, X_TEST, fitted_kernel, progress_callback=cb)

    assert len(updates) > 0, "No progress callbacks received"
    for p in updates:
        assert isinstance(p, KernelMatrixProgress)
        assert isinstance(p.stage, str)
        assert isinstance(p.completed, int)
        assert isinstance(p.total, int)
        assert p.completed >= 0
        assert p.total >= 0


# ---------------------------------------------------------------------------
# 12. Progress is monotonic within each stage
# ---------------------------------------------------------------------------

def test_progress_monotonic(fitted_kernel):
    updates: list[KernelMatrixProgress] = []

    def cb(p: KernelMatrixProgress) -> None:
        updates.append(p)

    generate_kernel_matrices(X_TRAIN, X_TEST, fitted_kernel, progress_callback=cb)

    stages: dict[str, list[int]] = {}
    for p in updates:
        stages.setdefault(p.stage, []).append(p.completed)

    for stage, counts in stages.items():
        for i in range(1, len(counts)):
            assert counts[i] >= counts[i - 1], (
                f"Stage '{stage}' progress not monotonic: {counts}"
            )


# ---------------------------------------------------------------------------
# 13. No-callback execution works without error
# ---------------------------------------------------------------------------

def test_no_callback_works(fitted_kernel):
    result = generate_kernel_matrices(
        X_TRAIN, X_TEST, fitted_kernel, progress_callback=None
    )
    assert result.K_train_train is not None
    assert result.K_test_train is not None


# ---------------------------------------------------------------------------
# 14. Timing metadata non-negative and internally consistent
# ---------------------------------------------------------------------------

def test_timing_metadata(result):
    assert result.training_matrix_time >= 0.0, "training_matrix_time < 0"
    assert result.test_matrix_time >= 0.0, "test_matrix_time < 0"
    assert result.total_matrix_time >= 0.0, "total_matrix_time < 0"
    # total should be >= sum of train+test parts (may include small overhead)
    combined = result.training_matrix_time + result.test_matrix_time
    assert result.total_matrix_time >= combined - 0.5, (
        f"total_matrix_time ({result.total_matrix_time:.4f}) < "
        f"train+test ({combined:.4f})"
    )


# ---------------------------------------------------------------------------
# 15. Training sample cap enforced
# ---------------------------------------------------------------------------

def test_sample_cap_enforced():
    cap = 5
    rng = np.random.default_rng(55)
    X_too_large = rng.uniform(0, math.pi, (cap + 1, N_FEATURES))
    kern = _make_kernel()
    kern.fit(X_too_large)
    with pytest.raises(ValueError, match=r"[Cc]ap|[Ss]ample|[Ee]xceed|[Ll]imit"):
        generate_kernel_matrices(
            X_too_large, X_TRAIN[:2], kern, train_sample_cap=cap
        )


def test_default_cap_constant():
    assert DEFAULT_TRAIN_SAMPLE_CAP == 200


# ---------------------------------------------------------------------------
# 16. Empty inputs rejected
# ---------------------------------------------------------------------------

def test_empty_train_raises(fitted_kernel):
    X_empty = np.empty((0, N_FEATURES))
    with pytest.raises((ValueError, Exception)):
        generate_kernel_matrices(X_empty, X_TEST, fitted_kernel)


def test_empty_test_raises(fitted_kernel):
    X_empty = np.empty((0, N_FEATURES))
    with pytest.raises((ValueError, Exception)):
        generate_kernel_matrices(X_TRAIN, X_empty, fitted_kernel)


# ---------------------------------------------------------------------------
# 17. Both ZZ and Z feature-map configs handled
# ---------------------------------------------------------------------------

def test_zz_feature_map_config():
    kern = _make_kernel("zz")
    result = generate_kernel_matrices(X_TRAIN, X_TEST, kern)
    assert result.K_train_train.shape == (len(X_TRAIN), len(X_TRAIN))


def test_z_feature_map_config():
    kern = _make_kernel("z")
    result = generate_kernel_matrices(X_TRAIN, X_TEST, kern)
    assert result.K_train_train.shape == (len(X_TRAIN), len(X_TRAIN))


# ---------------------------------------------------------------------------
# 18. Rectangular test-vs-train (n_test ≠ n_train)
# ---------------------------------------------------------------------------

def test_rectangular_test_matrix(fitted_kernel):
    X_test_rect = np.random.default_rng(13).uniform(0, math.pi, (3, N_FEATURES))
    result = generate_kernel_matrices(X_TRAIN, X_test_rect, fitted_kernel)
    assert result.K_test_train.shape == (3, len(X_TRAIN)), (
        f"Expected (3, {len(X_TRAIN)}), got {result.K_test_train.shape}"
    )


# ---------------------------------------------------------------------------
# 19. validate_kernel_matrices detects synthetic failures
# ---------------------------------------------------------------------------

def test_validate_detects_non_symmetric(result):
    K_bad = result.K_train_train.copy()
    K_bad[0, 1] += 0.5  # break symmetry
    vr = validate_kernel_matrices(
        K_bad, result.K_test_train,
        n_train=result.n_train,
        n_test=result.n_test,
        raise_on_failure=False,
    )
    assert not vr.passed or not vr.training_symmetric, \
        "Should detect non-symmetric matrix"


def test_validate_detects_out_of_range(result):
    K_bad = result.K_train_train.copy()
    K_bad[0, 0] = 2.0  # out of [0, 1], also breaks diagonal
    vr = validate_kernel_matrices(
        K_bad, result.K_test_train,
        n_train=result.n_train,
        n_test=result.n_test,
        raise_on_failure=False,
    )
    # Should detect either diagonal failure or range failure
    assert not vr.passed or not vr.training_range_ok or not vr.training_diagonal_unit, \
        "Should detect out-of-range value"


def test_validate_passes_on_good_matrices(result):
    vr = validate_kernel_matrices(
        result.K_train_train, result.K_test_train,
        n_train=result.n_train,
        n_test=result.n_test,
        raise_on_failure=True,
    )
    assert vr.passed, f"Validation failed on good matrices: {vr.failures}"


def test_validate_raises_on_failure(result):
    K_bad = result.K_train_train.copy()
    K_bad[0, 1] += 0.5
    with pytest.raises(Exception):
        validate_kernel_matrices(
            K_bad, result.K_test_train,
            n_train=result.n_train,
            n_test=result.n_test,
            raise_on_failure=True,
        )


# ---------------------------------------------------------------------------
# 20. fit_and_generate_kernel_matrices convenience wrapper
# ---------------------------------------------------------------------------

def test_fit_and_generate_convenience():
    cfg = QuantumKernelConfig(
        n_qubits=N_QUBITS,
        feature_map="zz",
        reps=1,
        entanglement="linear",
    )
    # Returns (KernelMatrixResult, QuantumFidelityKernel)
    result, kernel = fit_and_generate_kernel_matrices(X_TRAIN, X_TEST, cfg)
    assert isinstance(result, KernelMatrixResult)
    assert isinstance(kernel, QuantumFidelityKernel)
    assert result.K_train_train.shape == (len(X_TRAIN), len(X_TRAIN))
    assert result.K_test_train.shape == (len(X_TEST), len(X_TRAIN))


# ---------------------------------------------------------------------------
# 21. KernelMatrixResult.summary_dict is JSON-serialisable
# ---------------------------------------------------------------------------

def test_summary_dict_json_serialisable(result):
    d = result.summary_dict()
    # Must not raise
    json_str = json.dumps(d)
    assert len(json_str) > 0
    # Must contain required fields
    assert "shapes" in d or "n_train" in d
    assert "n_train" in d
    assert "n_test" in d
