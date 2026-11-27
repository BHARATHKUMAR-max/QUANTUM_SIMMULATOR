"""
tests/test_quantum_kernel.py
============================
Comprehensive test suite for Day 29 Quantum Fidelity Kernel.

Covers all 18 requirements from Day 29:
  1. Configuration validation (types, bounds, allowed strings).
  2. Supported qubit counts from 2 to 10.
  3. Invalid feature dimensions (rejects silent truncation/padding).
  4. ZZ feature-map construction.
  5. Linear entanglement topology.
  6. Circular entanglement topology.
  7. Single-pair kernel evaluation (adjoint circuit vs statevector).
  8. Kernel matrix dimensions (m x n and N x N).
  9. Symmetry of Gram matrix: K(X, X) == K(X, X).T.
  10. Self-kernel diagonal values: K(x_i, x_i) == 1.0.
  11. Finite numerical values (no NaN or Inf).
  12. Numerical range: 0.0 <= K(x_i, x_j) <= 1.0.
  13. Deterministic repeated evaluation.
  14. Cross-kernel transpose symmetry: K(X1, X2) == K(X2, X1).T.
  15. Positive semidefinite Gram matrix within numerical tolerance.
  16. Identical-input fidelity == 1.0.
  17. Different-input fidelity between 0 and 1.
  18. Device compatibility with 'default.qubit' (and DeviceConfig).
"""

import math
import numpy as np
import pandas as pd
import pennylane as qml
import pytest

from backend.data.schemas import MAX_QUBITS, MIN_QUBITS
from backend.quantum.quantum_kernel import (
    DEFAULT_FEATURE_MAP,
    DEFAULT_INTERACTION,
    VALID_ENTANGLEMENTS,
    VALID_FEATURE_MAPS,
    QuantumFidelityKernel,
    QuantumKernelConfig,
    build_z_feature_map,
    build_zz_feature_map,
    get_entanglement_pairs,
)


# =====================================================================
# Fixtures
# =====================================================================

@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def sample_2d_features(rng):
    """Small deterministic 4-qubit feature matrix."""
    return rng.uniform(-np.pi, np.pi, size=(5, 4))


# =====================================================================
# 1. Configuration Validation & Supported Qubits (Reqs 1, 2)
# =====================================================================

class TestQuantumKernelConfig:
    """Tests for QuantumKernelConfig validation."""

    def test_default_config_valid(self):
        cfg = QuantumKernelConfig()
        assert cfg.n_qubits == 4
        assert cfg.feature_map == "zz"
        assert cfg.entanglement == "linear"
        assert cfg.rotation_scaling == 2.0
        assert cfg.device_name == "default.qubit"

    def test_supported_qubit_bounds(self):
        """Supported qubits are strictly 2 to 10."""
        for n in range(MIN_QUBITS, MAX_QUBITS + 1):
            cfg = QuantumKernelConfig(n_qubits=n)
            assert cfg.n_qubits == n

        with pytest.raises(ValueError, match="outside supported range"):
            QuantumKernelConfig(n_qubits=1)

        with pytest.raises(ValueError, match="outside supported range"):
            QuantumKernelConfig(n_qubits=11)

    def test_invalid_qubit_type(self):
        with pytest.raises(TypeError, match="n_qubits must be an integer"):
            QuantumKernelConfig(n_qubits="4")  # type: ignore

        with pytest.raises(TypeError, match="n_qubits must be an integer"):
            QuantumKernelConfig(n_qubits=True)  # type: ignore

    def test_invalid_feature_map(self):
        with pytest.raises(ValueError, match="Unsupported feature_map"):
            QuantumKernelConfig(feature_map="xyz")

    def test_invalid_entanglement(self):
        with pytest.raises(ValueError, match="Unsupported entanglement"):
            QuantumKernelConfig(entanglement="all_to_all")

    def test_invalid_scaling_range(self):
        with pytest.raises(ValueError, match="s_min < s_max"):
            QuantumKernelConfig(scaling_range=(1.0, -1.0))

        with pytest.raises(TypeError, match="tuple of two numbers"):
            QuantumKernelConfig(scaling_range="invalid")  # type: ignore

    def test_serialization(self):
        cfg = QuantumKernelConfig(n_qubits=3, entanglement="circular", scaling_range=(-1.0, 1.0))
        d = cfg.to_dict()
        assert d["n_qubits"] == 3
        assert d["entanglement"] == "circular"
        assert d["scaling_range"] == (-1.0, 1.0)

        restored = QuantumKernelConfig.from_dict(d)
        assert restored == cfg


# =====================================================================
# 2. Entanglement Topology & Feature Map Construction (Reqs 4, 5, 6)
# =====================================================================

class TestFeatureMapAndEntanglement:
    """Tests for feature map construction and entanglement wiring."""

    def test_linear_entanglement_pairs(self):
        """Linear pairs: (0, 1), (1, 2), ..., (n-2, n-1)."""
        assert get_entanglement_pairs(2, "linear") == [(0, 1)]
        assert get_entanglement_pairs(3, "linear") == [(0, 1), (1, 2)]
        assert get_entanglement_pairs(4, "linear") == [(0, 1), (1, 2), (2, 3)]

    def test_circular_entanglement_pairs(self):
        """Circular pairs: adds (n-1, 0) for n >= 3, no duplicate for n=2."""
        assert get_entanglement_pairs(2, "circular") == [(0, 1)]
        assert get_entanglement_pairs(3, "circular") == [(0, 1), (1, 2), (2, 0)]
        assert get_entanglement_pairs(4, "circular") == [(0, 1), (1, 2), (2, 3), (3, 0)]

    def test_zz_feature_map_circuit_execution(self):
        """ZZ feature map produces valid normalized quantum state on device."""
        dev = qml.device("default.qubit", wires=3)

        @qml.qnode(dev)
        def circuit(x):
            build_zz_feature_map(x, n_qubits=3, entanglement="linear")
            return qml.state()

        x = np.array([0.5, -1.2, 0.8])
        state = circuit(x)
        assert len(state) == 8
        np.testing.assert_allclose(np.linalg.norm(state), 1.0, atol=1e-12)

    def test_z_feature_map_circuit_execution(self):
        """Z feature map produces valid normalized state on device."""
        dev = qml.device("default.qubit", wires=2)

        @qml.qnode(dev)
        def circuit(x):
            build_z_feature_map(x, n_qubits=2)
            return qml.state()

        x = np.array([0.1, 0.2])
        state = circuit(x)
        assert len(state) == 4
        np.testing.assert_allclose(np.linalg.norm(state), 1.0, atol=1e-12)


# =====================================================================
# 3. Input Dimension & Rejection (Req 3)
# =====================================================================

class TestDimensionValidation:
    """Tests that dimension mismatches and non-finite inputs are strictly rejected."""

    def test_mismatched_feature_vector_rejected(self):
        kernel = QuantumFidelityKernel(n_qubits=4)
        with pytest.raises(ValueError, match="Feature dimension mismatch"):
            kernel.compute_kernel([1.0, 2.0], [1.0, 2.0])  # only 2 features for 4 qubits

        with pytest.raises(ValueError, match="Feature dimension mismatch"):
            kernel.compute_kernel([1.0, 2.0, 3.0, 4.0, 5.0], [1.0, 2.0, 3.0, 4.0, 5.0])

    def test_mismatched_feature_matrix_rejected(self):
        kernel = QuantumFidelityKernel(n_qubits=3)
        X_bad = np.zeros((4, 5))
        with pytest.raises(ValueError, match="Feature dimension mismatch"):
            kernel.transform(X_bad)

        with pytest.raises(ValueError, match="Feature dimension mismatch"):
            kernel.fit(X_bad)

    def test_non_finite_inputs_rejected(self):
        kernel = QuantumFidelityKernel(n_qubits=2)
        with pytest.raises(ValueError, match="non-finite"):
            kernel.compute_kernel([np.nan, 1.0], [0.0, 1.0])

        with pytest.raises(ValueError, match="non-finite"):
            kernel.transform(np.array([[np.inf, 1.0], [0.0, 1.0]]))


# =====================================================================
# 4. Single-Pair Evaluation & Equivalence (Reqs 7, 16, 17)
# =====================================================================

class TestSinglePairEvaluation:
    """Tests individual fidelity computation."""

    def test_identical_input_fidelity_is_one(self):
        """K(x, x) == 1.0 for any feature vector."""
        kernel = QuantumFidelityKernel(n_qubits=3)
        x = np.array([0.5, -0.3, 1.1])
        fidelity = kernel.compute_kernel(x, x)
        assert math.isclose(fidelity, 1.0, abs_tol=1e-8)

    def test_different_input_fidelity_bounded(self):
        """Different inputs yield fidelity in [0.0, 1.0]."""
        kernel = QuantumFidelityKernel(n_qubits=3)
        x1 = np.array([0.1, 0.2, 0.3])
        x2 = np.array([2.5, -1.8, 0.7])
        fidelity = kernel.compute_kernel(x1, x2)
        assert 0.0 <= fidelity <= 1.0
        assert fidelity < 1.0  # distinct orthogonal-leaning states

    def test_adjoint_circuit_matches_statevector(self):
        """The adjoint transition probability matches statevector overlap to machine precision."""
        kernel = QuantumFidelityKernel(n_qubits=2)
        x1 = np.array([0.4, 0.9])
        x2 = np.array([-1.2, 0.3])

        val_sv = kernel.compute_kernel(x1, x2, method="statevector")
        val_adj = kernel.compute_kernel(x1, x2, method="adjoint")
        np.testing.assert_allclose(val_sv, val_adj, atol=1e-12)


# =====================================================================
# 5. Matrix Evaluation, Symmetry, Diagonal, PSD (Reqs 8, 9, 10, 11, 12, 14, 15)
# =====================================================================

class TestMatrixEvaluationAndProperties:
    """Tests Gram matrix and cross-kernel matrix mathematical invariants."""

    def test_gram_matrix_dimensions_and_diagonal(self, sample_2d_features):
        """Transform produces (N, N) matrix with exact unit diagonal."""
        kernel = QuantumFidelityKernel(n_qubits=4)
        K = kernel.transform(sample_2d_features)

        assert K.shape == (5, 5)
        np.testing.assert_allclose(np.diag(K), np.ones(5), atol=1e-12)

    def test_gram_matrix_symmetry(self, sample_2d_features):
        """K == K.T within numerical tolerance."""
        kernel = QuantumFidelityKernel(n_qubits=4, entanglement="circular")
        K = kernel.transform(sample_2d_features)

        symmetry_error = np.max(np.abs(K - K.T))
        assert symmetry_error < 1e-12
        np.testing.assert_allclose(K, K.T, atol=1e-12)

    def test_gram_matrix_numerical_range_and_finiteness(self, sample_2d_features):
        """All values finite and bounded in [0.0, 1.0]."""
        kernel = QuantumFidelityKernel(n_qubits=4)
        K = kernel.transform(sample_2d_features)

        assert np.all(np.isfinite(K))
        assert np.all((K >= 0.0) & (K <= 1.0))

    def test_gram_matrix_positive_semidefinite(self, sample_2d_features):
        """Gram matrix eigenvalues are non-negative (Schur Product Theorem)."""
        kernel = QuantumFidelityKernel(n_qubits=4)
        K = kernel.transform(sample_2d_features)

        eigvals = np.linalg.eigvalsh(K)
        # Small floating point tolerance: eigenvalues must be >= -1e-10
        min_eig = float(np.min(eigvals))
        assert min_eig >= -1e-10, f"Gram matrix is not PSD: min eigenvalue is {min_eig}."

    def test_cross_kernel_dimensions_and_transpose_symmetry(self, rng):
        """K(X1, X2) has shape (m, n) and equals K(X2, X1).T."""
        kernel = QuantumFidelityKernel(n_qubits=3)
        X1 = rng.uniform(-np.pi, np.pi, size=(4, 3))
        X2 = rng.uniform(-np.pi, np.pi, size=(6, 3))

        K12 = kernel.compute_matrix(X1, X2)
        K21 = kernel.compute_matrix(X2, X1)

        assert K12.shape == (4, 6)
        assert K21.shape == (6, 4)
        np.testing.assert_allclose(K12, K21.T, atol=1e-12)
        assert np.all((K12 >= 0.0) & (K12 <= 1.0))

    def test_empty_matrix_handled_gracefully(self):
        kernel = QuantumFidelityKernel(n_qubits=3)
        empty = np.empty((0, 3))
        assert kernel.transform(empty).shape == (0, 0)
        assert kernel.compute_matrix(empty, empty).shape == (0, 0)


# =====================================================================
# 6. Determinism & Device Compatibility (Reqs 13, 18)
# =====================================================================

class TestDeterminismAndDeviceCompatibility:
    """Tests determinism across repeated calls and PennyLane device integration."""

    def test_deterministic_repeated_evaluation(self, sample_2d_features):
        """Repeated calculations on identical inputs produce identical values."""
        kernel = QuantumFidelityKernel(n_qubits=4)
        K1 = kernel.transform(sample_2d_features)
        K2 = kernel.transform(sample_2d_features)
        np.testing.assert_array_equal(K1, K2)

    def test_device_compatibility_default_qubit(self):
        """Kernel runs seamlessly on default.qubit."""
        cfg = QuantumKernelConfig(n_qubits=2, device_name="default.qubit")
        kernel = QuantumFidelityKernel(config=cfg)
        assert kernel.device.name == "default.qubit"

        x1 = [0.1, 0.2]
        x2 = [0.1, 0.2]
        fidelity = kernel.compute_kernel(x1, x2)
        assert math.isclose(fidelity, 1.0, abs_tol=1e-8)

    def test_feature_scaling_fit_and_transform(self, rng):
        """Feature scaling range scales inputs properly during transform."""
        cfg = QuantumKernelConfig(n_qubits=3, scaling_range=(0.0, math.pi))
        kernel = QuantumFidelityKernel(config=cfg)

        X_train = rng.uniform(10.0, 50.0, size=(10, 3))
        kernel.fit(X_train)
        assert kernel.is_fitted_ is True
        assert kernel.x_min_ is not None

        K = kernel.transform(X_train)
        assert K.shape == (10, 10)
        np.testing.assert_allclose(np.diag(K), np.ones(10), atol=1e-12)
