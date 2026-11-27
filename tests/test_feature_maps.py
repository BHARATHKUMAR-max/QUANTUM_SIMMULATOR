"""
tests/test_feature_maps.py
==========================
Comprehensive test suite for Day 30 Reusable ZZ Feature Map Architecture.

Verifies:
  1. Default configuration parameters.
  2. Supported qubit bounds (2 to 10 qubits, strictly enforced).
  3. Repetition count validation (reps >= 1, integer).
  4. Interaction type validation ('havlicek', 'product').
  5. Linear entanglement topology pairs.
  6. Circular entanglement topology pairs (including no duplicate for 2 qubits).
  7. Explicit 1-to-1 feature-to-qubit mapping (Feature i -> Wire i).
  8. Feature dimension mismatch rejection (no silent padding or truncation).
  9. Non-finite input rejection (NaN, Inf).
  10. Pandas DataFrame feature name preservation in feature_names_.
  11. NumPy array input support.
  12. Deterministic quantum statevector generation.
  13. Repetition-dependent circuit depth and gate count scaling.
  14. Circuit execution on 'default.qubit' producing normalized statevectors.
  15. Training-only feature scaling behavior without test-set leakage.
  16. JSON-serializable get_config() dictionary.
  17. Exact numerical consistency with QuantumFidelityKernel.
  18. Circuit visualization generation (draw, draw_mpl, save_circuit_visualization).
"""

import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import pennylane as qml
import pytest

from backend.data.schemas import MAX_QUBITS, MIN_QUBITS
from backend.quantum.feature_maps import (
    DEFAULT_ENTANGLEMENT,
    DEFAULT_FEATURE_MAP,
    DEFAULT_INTERACTION,
    VALID_ENTANGLEMENTS,
    VALID_FEATURE_MAPS,
    VALID_INTERACTIONS,
    ZZFeatureMap,
    ZZFeatureMapConfig,
    build_z_feature_map,
    build_zz_feature_map,
    get_entanglement_pairs,
)
from backend.quantum.quantum_kernel import QuantumFidelityKernel, QuantumKernelConfig


# =====================================================================
# Fixtures
# =====================================================================

@pytest.fixture
def sample_4q_vector():
    """Standard 4-dimensional normalized feature vector."""
    return np.array([0.2, 0.4, 0.6, 0.8], dtype=float)


@pytest.fixture
def sample_4q_matrix():
    """Small batch of 4-dimensional feature vectors."""
    return np.array([
        [0.1, 0.2, 0.3, 0.4],
        [0.5, 0.6, 0.7, 0.8],
        [0.9, 0.1, 0.2, 0.3],
    ], dtype=float)


# =====================================================================
# 1. Configuration & Parameter Validation
# =====================================================================

class TestZZFeatureMapConfig:
    """Test suite for ZZFeatureMapConfig dataclass."""

    def test_default_config(self):
        """Confirm default configuration values."""
        cfg = ZZFeatureMapConfig()
        assert cfg.n_qubits == 4
        assert cfg.reps == 1
        assert cfg.entanglement == "linear"
        assert cfg.interaction_type == "havlicek"
        assert cfg.rotation_scaling == 2.0
        assert cfg.scaling_range is None
        assert cfg.feature_map == "zz"
        assert cfg.device_name == "default.qubit"
        assert cfg.seed is None

    def test_supported_qubit_bounds(self):
        """Confirm support for 2-10 qubits and rejection of out-of-bound values."""
        for n in range(MIN_QUBITS, MAX_QUBITS + 1):
            cfg = ZZFeatureMapConfig(n_qubits=n)
            assert cfg.n_qubits == n

        with pytest.raises(ValueError, match="n_qubits must be between"):
            ZZFeatureMapConfig(n_qubits=1)

        with pytest.raises(ValueError, match="n_qubits must be between"):
            ZZFeatureMapConfig(n_qubits=11)

    def test_invalid_qubit_type(self):
        """Confirm non-integer or boolean n_qubits is rejected."""
        with pytest.raises(TypeError, match="n_qubits must be an integer"):
            ZZFeatureMapConfig(n_qubits="4")  # type: ignore

        with pytest.raises(TypeError, match="n_qubits must be an integer"):
            ZZFeatureMapConfig(n_qubits=True)  # type: ignore

    def test_reps_validation(self):
        """Confirm repetition count validation."""
        cfg = ZZFeatureMapConfig(reps=3)
        assert cfg.reps == 3

        with pytest.raises(ValueError, match="reps must be >= 1"):
            ZZFeatureMapConfig(reps=0)

        with pytest.raises(ValueError, match="reps must be >= 1"):
            ZZFeatureMapConfig(reps=-2)

        with pytest.raises(TypeError, match="reps must be an integer"):
            ZZFeatureMapConfig(reps=True)  # type: ignore

        with pytest.raises(TypeError, match="reps must be an integer"):
            ZZFeatureMapConfig(reps=1.5)  # type: ignore

    def test_interaction_type_validation(self):
        """Confirm interaction_type validation."""
        cfg_h = ZZFeatureMapConfig(interaction_type="havlicek")
        assert cfg_h.interaction_type == "havlicek"

        cfg_p = ZZFeatureMapConfig(interaction_type="product")
        assert cfg_p.interaction_type == "product"

        with pytest.raises(ValueError, match="Unsupported interaction_type"):
            ZZFeatureMapConfig(interaction_type="invalid_type")

    def test_entanglement_validation(self):
        """Confirm entanglement connectivity validation."""
        cfg_l = ZZFeatureMapConfig(entanglement="linear")
        assert cfg_l.entanglement == "linear"

        cfg_c = ZZFeatureMapConfig(entanglement="circular")
        assert cfg_c.entanglement == "circular"

        with pytest.raises(ValueError, match="Unsupported entanglement"):
            ZZFeatureMapConfig(entanglement="full_mesh")

    def test_serialization(self):
        """Confirm to_dict and from_dict roundtrip."""
        cfg = ZZFeatureMapConfig(
            n_qubits=3,
            reps=2,
            entanglement="circular",
            interaction_type="product",
            rotation_scaling=1.5,
            scaling_range=(0.0, 1.0),
        )
        d = cfg.to_dict()
        assert isinstance(d, dict)
        restored = ZZFeatureMapConfig.from_dict(d)
        assert restored.n_qubits == 3
        assert restored.reps == 2
        assert restored.entanglement == "circular"
        assert restored.interaction_type == "product"
        assert restored.rotation_scaling == 1.5
        assert restored.scaling_range == (0.0, 1.0)


# =====================================================================
# 2. Entanglement Topology Helpers
# =====================================================================

class TestEntanglementTopology:
    """Test suite for get_entanglement_pairs."""

    def test_linear_entanglement_pairs(self):
        """Verify linear connectivity for different qubit counts."""
        assert get_entanglement_pairs(2, "linear") == [(0, 1)]
        assert get_entanglement_pairs(3, "linear") == [(0, 1), (1, 2)]
        assert get_entanglement_pairs(4, "linear") == [(0, 1), (1, 2), (2, 3)]
        assert get_entanglement_pairs(5, "linear") == [(0, 1), (1, 2), (2, 3), (3, 4)]

    def test_circular_entanglement_pairs(self):
        """Verify circular connectivity includes closing edge for n >= 3."""
        # Critical invariant: n=2 does NOT duplicate (0, 1)
        assert get_entanglement_pairs(2, "circular") == [(0, 1)]
        assert get_entanglement_pairs(3, "circular") == [(0, 1), (1, 2), (2, 0)]
        assert get_entanglement_pairs(4, "circular") == [(0, 1), (1, 2), (2, 3), (3, 0)]

    def test_single_or_zero_qubit_returns_empty(self):
        """Confirm empty pairs for n < 2."""
        assert get_entanglement_pairs(1, "linear") == []
        assert get_entanglement_pairs(0, "circular") == []


# =====================================================================
# 3. Input Validation & Dimension Safety
# =====================================================================

class TestInputValidation:
    """Test suite for dimension and numerical safety checks."""

    def test_mismatched_feature_vector_rejected(self):
        """Confirm rejection when 1D feature length != n_qubits."""
        fm = ZZFeatureMap(n_qubits=4)
        with pytest.raises(ValueError, match="expected 4 features"):
            fm.state(np.array([0.1, 0.2, 0.3]))

        with pytest.raises(ValueError, match="expected 4 features"):
            fm.state(np.array([0.1, 0.2, 0.3, 0.4, 0.5]))

    def test_mismatched_feature_matrix_rejected(self):
        """Confirm rejection when 2D feature matrix columns != n_qubits."""
        fm = ZZFeatureMap(n_qubits=3)
        X_bad = np.zeros((5, 4))
        with pytest.raises(ValueError, match="expected 3 columns"):
            fm.transform(X_bad)

    def test_non_finite_inputs_rejected(self):
        """Confirm rejection of NaN and Inf values."""
        fm = ZZFeatureMap(n_qubits=2)
        with pytest.raises(ValueError, match="contains non-finite values"):
            fm.state(np.array([0.5, np.nan]))

        with pytest.raises(ValueError, match="contains non-finite values"):
            fm.state(np.array([np.inf, 0.5]))

        with pytest.raises(ValueError, match="contains non-finite values"):
            fm.transform(np.array([[0.1, 0.2], [np.nan, 0.4]]))

    def test_dataframe_feature_names_preserved(self):
        """Confirm pandas DataFrame column names are stored in feature_names_."""
        fm = ZZFeatureMap(n_qubits=3)
        df = pd.DataFrame({
            "mean_radius": [0.1, 0.2],
            "mean_texture": [0.3, 0.4],
            "mean_perimeter": [0.5, 0.6],
        })
        fm.fit(df)
        assert fm.feature_names_ == ["mean_radius", "mean_texture", "mean_perimeter"]

    def test_numpy_array_feature_names_default(self):
        """Confirm numpy array inputs generate default feature names."""
        fm = ZZFeatureMap(n_qubits=3)
        X = np.ones((2, 3))
        fm.fit(X)
        assert fm.feature_names_ == ["feature_0", "feature_1", "feature_2"]


# =====================================================================
# 4. Quantum State Generation & Execution
# =====================================================================

class TestQuantumStateGeneration:
    """Test suite for statevector generation and execution properties."""

    def test_circuit_execution_default_qubit(self, sample_4q_vector):
        """Confirm execution on default.qubit returns normalized statevector."""
        fm = ZZFeatureMap(n_qubits=4)
        psi = fm.state(sample_4q_vector)

        # Output shape is 2^n = 16
        assert psi.shape == (16,)
        # Statevector is complex
        assert np.iscomplexobj(psi)
        # Normalization: sum |c_i|^2 == 1.0 within float tolerance
        norm_sq = np.sum(np.abs(psi) ** 2)
        assert pytest.approx(norm_sq, abs=1e-12) == 1.0

    def test_deterministic_state_generation(self, sample_4q_vector):
        """Confirm that identical inputs yield identical quantum states."""
        fm = ZZFeatureMap(n_qubits=4)
        psi1 = fm.state(sample_4q_vector)
        psi2 = fm.state(sample_4q_vector)
        np.testing.assert_allclose(psi1, psi2, atol=1e-14)

    def test_different_inputs_produce_different_states(self):
        """Confirm that distinct feature inputs yield distinct quantum states."""
        fm = ZZFeatureMap(n_qubits=3)
        x1 = np.array([0.1, 0.2, 0.3])
        x2 = np.array([0.7, 0.8, 0.9])
        psi1 = fm.state(x1)
        psi2 = fm.state(x2)
        overlap = np.abs(np.vdot(psi1, psi2)) ** 2
        assert 0.0 <= overlap < 0.99  # Distinct states have overlap < 1

    def test_reps_dependent_circuit_construction(self, sample_4q_vector):
        """Confirm repetition count scales gate operations proportionally."""
        dev = qml.device("default.qubit", wires=4)

        @qml.qnode(dev)
        def circuit_reps1(x):
            build_zz_feature_map(x, n_qubits=4, reps=1, entanglement="linear")
            return qml.state()

        @qml.qnode(dev)
        def circuit_reps2(x):
            build_zz_feature_map(x, n_qubits=4, reps=2, entanglement="linear")
            return qml.state()

        # Count gates by inspecting tape
        tape1 = qml.workflow.construct_tape(circuit_reps1)(sample_4q_vector)
        tape2 = qml.workflow.construct_tape(circuit_reps2)(sample_4q_vector)

        # 4 qubits linear has 3 pairs.
        # Per layer: 4 Hadamards + 4 RZ + 3 * (CNOT + RZ + CNOT) = 4 + 4 + 9 = 17 gates
        assert len(tape1.operations) == 17
        assert len(tape2.operations) == 34  # Exactly double for reps=2

    def test_circular_vs_linear_gate_count(self, sample_4q_vector):
        """Confirm circular entanglement has extra connection for n >= 3."""
        dev = qml.device("default.qubit", wires=4)

        @qml.qnode(dev)
        def circuit_lin(x):
            build_zz_feature_map(x, n_qubits=4, reps=1, entanglement="linear")
            return qml.state()

        @qml.qnode(dev)
        def circuit_circ(x):
            build_zz_feature_map(x, n_qubits=4, reps=1, entanglement="circular")
            return qml.state()

        tape_lin = qml.workflow.construct_tape(circuit_lin)(sample_4q_vector)
        tape_circ = qml.workflow.construct_tape(circuit_circ)(sample_4q_vector)

        # Circular has 1 extra pair (3, 0), each pair adds CNOT + RZ + CNOT (3 ops)
        assert len(tape_circ.operations) == len(tape_lin.operations) + 3

    def test_transform_batch_evaluation(self, sample_4q_matrix):
        """Confirm get_states produces batch of statevectors."""
        fm = ZZFeatureMap(n_qubits=4)
        states = fm.get_states(sample_4q_matrix)
        assert states.shape == (3, 16)
        for i in range(3):
            assert pytest.approx(np.sum(np.abs(states[i]) ** 2), abs=1e-12) == 1.0


# =====================================================================
# 5. Training-Only Feature Scaling
# =====================================================================

class TestFeatureScaling:
    """Test suite for leakage-safe feature scaling."""

    def test_training_only_scaling(self):
        """Verify scaling range is learned from train set and applied to test set."""
        cfg = ZZFeatureMapConfig(n_qubits=2, scaling_range=(0.0, math.pi))
        fm = ZZFeatureMap(config=cfg)

        X_train = np.array([[10.0, 100.0], [20.0, 200.0]])
        fm.fit(X_train)

        assert fm.is_fitted_ is True
        np.testing.assert_allclose(fm.x_min_, [10.0, 100.0])
        np.testing.assert_allclose(fm.x_max_, [20.0, 200.0])

        # Test set scaling uses training min/max
        X_test = np.array([[15.0, 150.0]])
        scaled_test = fm.transform(X_test)
        # Midpoint should be pi / 2
        np.testing.assert_allclose(scaled_test[0], [math.pi / 2, math.pi / 2], atol=1e-12)

    def test_unfitted_transform_with_scaling_raises(self):
        """Confirm that transforming with scaling before fitting raises RuntimeError."""
        cfg = ZZFeatureMapConfig(n_qubits=2, scaling_range=(0.0, 1.0))
        fm = ZZFeatureMap(config=cfg)
        with pytest.raises(RuntimeError, match="scaling_range is configured but fit.* has not been called"):
            fm.transform(np.array([[0.5, 0.5]]))

    def test_transform_without_scaling_does_not_require_fit(self):
        """Confirm that without scaling_range, transform works immediately."""
        fm = ZZFeatureMap(n_qubits=2)
        unscaled = fm.transform(np.array([[0.1, 0.2]]))
        np.testing.assert_allclose(unscaled, [[0.1, 0.2]])


# =====================================================================
# 6. Serialization & Compatibility with QuantumFidelityKernel
# =====================================================================

class TestKernelIntegrationAndSerialization:
    """Test suite for integration with QuantumFidelityKernel and serialization."""

    def test_get_config_serializable(self):
        """Confirm get_config() dictionary is strictly JSON serializable."""
        fm = ZZFeatureMap(n_qubits=3, reps=2, entanglement="circular", interaction_type="product")
        cfg_dict = fm.get_config()
        serialized = json.dumps(cfg_dict)
        deserialized = json.loads(serialized)
        assert deserialized["n_qubits"] == 3
        assert deserialized["reps"] == 2
        assert deserialized["entanglement"] == "circular"
        assert deserialized["interaction_type"] == "product"
        assert deserialized["backend"] == "PennyLane"

    def test_exact_numerical_consistency_with_fidelity_kernel(self):
        """
        Verify that states generated by ZZFeatureMap yield fidelity identical
        to QuantumFidelityKernel.compute_kernel(x1, x2).
        """
        x1 = np.array([0.1, 0.3, 0.5, 0.7])
        x2 = np.array([0.2, 0.4, 0.6, 0.8])

        # 1. Evaluate via QuantumFidelityKernel
        kernel = QuantumFidelityKernel(n_qubits=4, reps=2, entanglement="linear", interaction_type="havlicek")
        k_val = kernel.compute_kernel(x1, x2)

        # 2. Evaluate via ZZFeatureMap state overlap
        fm = ZZFeatureMap(n_qubits=4, reps=2, entanglement="linear", interaction_type="havlicek")
        psi1 = fm.state(x1)
        psi2 = fm.state(x2)
        overlap = np.abs(np.vdot(psi1, psi2)) ** 2

        assert pytest.approx(k_val, abs=1e-12) == overlap

    def test_kernel_property_exposes_zz_feature_map(self):
        """Verify that QuantumFidelityKernel exposes .feature_map property."""
        kernel = QuantumFidelityKernel(n_qubits=3, reps=1, entanglement="circular")
        assert kernel.feature_map is not None
        assert isinstance(kernel.feature_map, ZZFeatureMap)
        assert kernel.feature_map.config.n_qubits == 3
        assert kernel.feature_map.config.entanglement == "circular"


# =====================================================================
# 7. Circuit Visualization & Drawing
# =====================================================================

class TestCircuitVisualization:
    """Test suite for text and matplotlib drawing methods."""

    def test_draw_text(self, sample_4q_vector):
        """Confirm draw() returns valid text representation of the circuit."""
        fm = ZZFeatureMap(n_qubits=4, reps=1, entanglement="linear")
        circuit_text = fm.draw(sample_4q_vector)
        assert isinstance(circuit_text, str)
        assert len(circuit_text) > 0
        assert "0: ───H───RZ" in circuit_text or "H" in circuit_text

    def test_draw_mpl(self, sample_4q_vector):
        """Confirm draw_mpl() returns a matplotlib Figure."""
        fm = ZZFeatureMap(n_qubits=2, reps=1)
        fig, ax = fm.draw_mpl(sample_4q_vector[:2])
        # Verify it has axes and is a Figure
        assert fig is not None
        assert hasattr(fig, "savefig")

    def test_save_circuit_visualization(self, sample_4q_vector):
        """Confirm saving both png and txt circuit diagrams."""
        fm = ZZFeatureMap(n_qubits=3, reps=1, entanglement="linear")
        with tempfile.TemporaryDirectory() as tmpdir:
            png_path = os.path.join(tmpdir, "test_circuit.png")
            txt_path = os.path.join(tmpdir, "test_circuit.txt")

            res_png = fm.save_circuit_visualization(sample_4q_vector[:3], png_path, format="mpl")
            res_txt = fm.save_circuit_visualization(sample_4q_vector[:3], txt_path, format="text")

            assert os.path.exists(res_png)
            assert os.path.getsize(res_png) > 0
            assert os.path.exists(res_txt)
            assert os.path.getsize(res_txt) > 0
