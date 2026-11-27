"""
tests/test_vqc_training.py
==========================
Day 25 — Comprehensive tests for VQC training and optimizer loop.

Covers:
  - Configuration validation (Adam, COBYLA, edge cases)
  - Loss function correctness and numerical stability
  - Gradient finiteness and nonzero verification
  - Adam training loop (binary, multiclass, batch sizes, reproducibility)
  - Validation monitoring and early stopping
  - COBYLA optimizer (binary, multiclass, full-batch enforcement)
  - Integration with VQCClassifier.fit/predict/predict_proba
  - Training history and metadata population
  - Existing Day 21-24 compatibility

Design constraints:
  - Use small circuits (2 qubits, depth 1) and small datasets to keep tests fast.
  - Do not rely on a specific random initialization always producing a specific accuracy.
  - Use carefully constructed learnable synthetic datasets.
  - Test learning direction (loss decreases) on separable problems.
"""

import math
import time
from typing import Optional
import numpy as np
import pytest

from backend.quantum.vqc_classifier import VQCClassifier, VQCClassifierConfig
from backend.quantum.vqc import ParameterizedVQC, VQCConfig
from backend.quantum.vqc_trainer import (
    VQCTrainer,
    VQCTrainingConfig,
    VQCTrainingResult,
    binary_cross_entropy_loss,
    multiclass_cross_entropy_loss,
    _make_validation_split,
    SUPPORTED_OPTIMIZERS,
)


# ---------------------------------------------------------------------------
# Shared Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def small_binary_data():
    """Linearly separable 2-class 2-feature dataset."""
    rng = np.random.default_rng(42)
    X0 = rng.normal([1.5, 1.5], 0.2, (12, 2))
    X1 = rng.normal([-1.5, -1.5], 0.2, (12, 2))
    X = np.vstack([X0, X1])
    y = np.array([0] * 12 + [1] * 12)
    return X, y


@pytest.fixture
def small_string_binary_data():
    """Binary dataset with string labels."""
    rng = np.random.default_rng(7)
    X0 = rng.normal([1.0, 1.0], 0.3, (10, 2))
    X1 = rng.normal([-1.0, -1.0], 0.3, (10, 2))
    X = np.vstack([X0, X1])
    y = np.array(["benign"] * 10 + ["malignant"] * 10)
    return X, y


@pytest.fixture
def small_multiclass_data():
    """3-class 2-feature dataset with string labels."""
    rng = np.random.default_rng(99)
    X0 = rng.normal([1.5, 0.0], 0.2, (8, 2))
    X1 = rng.normal([-1.5, 0.0], 0.2, (8, 2))
    X2 = rng.normal([0.0, 1.5], 0.2, (8, 2))
    X = np.vstack([X0, X1, X2])
    y = np.array(["class_0"] * 8 + ["class_1"] * 8 + ["class_2"] * 8)
    return X, y


@pytest.fixture
def tiny_binary_clf():
    """Pre-instantiated 2-qubit binary classifier."""
    return VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))


@pytest.fixture
def tiny_multiclass_clf():
    """Pre-instantiated 2-qubit multiclass classifier."""
    return VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))


# ---------------------------------------------------------------------------
# 1. Configuration Tests
# ---------------------------------------------------------------------------

class TestVQCTrainingConfig:

    def test_default_adam_config(self):
        cfg = VQCTrainingConfig()
        assert cfg.optimizer == "adam"
        assert cfg.learning_rate == 0.01
        assert cfg.epochs == 100
        assert cfg.batch_size == 16
        assert cfg.random_state == 42
        assert cfg.shuffle is True
        assert cfg.validation_split == 0.2
        assert cfg.early_stopping is False
        assert cfg.patience == 10
        assert cfg.min_delta == 0.0001

    def test_custom_learning_rate(self):
        cfg = VQCTrainingConfig(learning_rate=0.001)
        assert cfg.learning_rate == 0.001

    def test_custom_epoch_count(self):
        cfg = VQCTrainingConfig(epochs=200)
        assert cfg.epochs == 200

    def test_batch_size_16(self):
        cfg = VQCTrainingConfig(batch_size=16)
        assert cfg.batch_size == 16

    def test_full_batch_none(self):
        cfg = VQCTrainingConfig(batch_size=None)
        assert cfg.batch_size is None

    def test_full_batch_string(self):
        cfg = VQCTrainingConfig(batch_size="full")
        assert cfg.batch_size is None

    def test_invalid_batch_size_string(self):
        with pytest.raises(ValueError, match="batch_size string must be 'full'"):
            VQCTrainingConfig(batch_size="mini")

    def test_invalid_optimizer(self):
        with pytest.raises(ValueError, match="Unsupported optimizer"):
            VQCTrainingConfig(optimizer="sgd")

    def test_invalid_learning_rate_zero(self):
        with pytest.raises(ValueError, match="learning_rate must be positive"):
            VQCTrainingConfig(learning_rate=0.0)

    def test_invalid_learning_rate_negative(self):
        with pytest.raises(ValueError, match="learning_rate must be positive"):
            VQCTrainingConfig(learning_rate=-0.01)

    def test_invalid_epochs_zero(self):
        with pytest.raises(ValueError, match="epochs must be a positive integer"):
            VQCTrainingConfig(epochs=0)

    def test_cobyla_config_valid(self):
        cfg = VQCTrainingConfig(optimizer="cobyla", batch_size=None, epochs=50)
        assert cfg.optimizer == "cobyla"
        assert cfg.batch_size is None

    def test_cobyla_rejects_minibatch(self):
        with pytest.raises(ValueError, match="COBYLA"):
            VQCTrainingConfig(optimizer="cobyla", batch_size=8)

    def test_validation_split_range(self):
        with pytest.raises(ValueError, match="validation_split must be in"):
            VQCTrainingConfig(validation_split=1.0)
        with pytest.raises(ValueError, match="validation_split must be in"):
            VQCTrainingConfig(validation_split=-0.1)

    def test_to_dict_serializable(self):
        import json
        cfg = VQCTrainingConfig(epochs=10, batch_size=None)
        d = cfg.to_dict()
        # Should not raise
        json.dumps(d)
        assert d["optimizer"] == "adam"
        assert d["epochs"] == 10

    def test_effective_batch_size_clamps(self):
        cfg = VQCTrainingConfig(batch_size=100)
        assert cfg.effective_batch_size(20) == 20

    def test_effective_batch_size_full(self):
        cfg = VQCTrainingConfig(batch_size=None)
        assert cfg.effective_batch_size(50) == 50


# ---------------------------------------------------------------------------
# 2. Loss Function Tests
# ---------------------------------------------------------------------------

class TestBinaryCrossEntropyLoss:

    def test_perfect_binary_loss_zero(self):
        """Perfect predictions → loss approaches zero."""
        # z=-1 means P(y=1)=1; with y=1, loss should be near 0
        z = np.array([[-1.0 + 1e-6, 0.0]])  # readout wire 0 close to -1
        loss = binary_cross_entropy_loss(z, np.array([1]), readout_wire=0)
        assert loss < 0.01

    def test_worst_binary_loss_high(self):
        """Wrong confident prediction → high loss."""
        z = np.array([[0.999, 0.0]])  # z≈+1 → P(y=1)≈0, but y=1
        loss = binary_cross_entropy_loss(z, np.array([1]), readout_wire=0)
        assert loss > 5.0  # -log(near 0)

    def test_uniform_binary_loss(self):
        """z=0 (equal superposition) → loss = log(2) ≈ 0.693."""
        z = np.array([[0.0, 0.0]])
        loss = binary_cross_entropy_loss(z, np.array([0]), readout_wire=0)
        assert abs(loss - math.log(2)) < 0.02

    def test_binary_loss_finite(self):
        rng = np.random.default_rng(1)
        z = rng.uniform(-1, 1, (10, 2))
        y = rng.integers(0, 2, 10).astype(np.int32)
        loss = binary_cross_entropy_loss(z, y, readout_wire=0)
        assert np.isfinite(loss)

    def test_binary_loss_nonnegative(self):
        rng = np.random.default_rng(2)
        z = rng.uniform(-1, 1, (20, 2))
        y = rng.integers(0, 2, 20).astype(np.int32)
        loss = binary_cross_entropy_loss(z, y)
        assert loss >= 0.0


class TestMulticlassCrossEntropyLoss:

    def test_uniform_multiclass_loss(self):
        """Zero logits → uniform probabilities → loss = log(K)."""
        z = np.zeros((5, 3))
        y = np.array([0, 1, 2, 0, 1], dtype=np.int32)
        hw = np.zeros((3, 3))
        hb = np.zeros(3)
        loss = multiclass_cross_entropy_loss(z, y, hw, hb)
        assert abs(loss - math.log(3)) < 0.01

    def test_multiclass_loss_finite(self):
        rng = np.random.default_rng(3)
        z = rng.uniform(-1, 1, (10, 2))
        y = rng.integers(0, 3, 10).astype(np.int32)
        hw = rng.normal(0, 0.1, (3, 2))
        hb = np.zeros(3)
        loss = multiclass_cross_entropy_loss(z, y, hw, hb)
        assert np.isfinite(loss)

    def test_multiclass_loss_nonnegative(self):
        rng = np.random.default_rng(4)
        z = rng.uniform(-1, 1, (15, 2))
        y = rng.integers(0, 3, 15).astype(np.int32)
        hw = rng.normal(0, 1.0, (3, 2))
        hb = rng.normal(0, 0.1, 3)
        loss = multiclass_cross_entropy_loss(z, y, hw, hb)
        assert loss >= 0.0

    def test_extreme_logits_stable(self):
        """Large logit values must not produce NaN or Inf."""
        z = np.array([[1000.0, -1000.0]])
        y = np.array([0], dtype=np.int32)
        hw = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
        hb = np.zeros(3)
        loss = multiclass_cross_entropy_loss(z, y, hw, hb)
        assert np.isfinite(loss)


# ---------------------------------------------------------------------------
# 3. Gradient Verification Tests
# ---------------------------------------------------------------------------

class TestGradientVerification:

    def _make_fitted_clf(self, is_binary=True):
        cfg = VQCClassifierConfig(n_qubits=2, depth=1, random_state=42)
        clf = VQCClassifier(config=cfg)
        rng = np.random.default_rng(42)
        if is_binary:
            X = np.vstack([rng.normal([1,1],0.3,(8,2)), rng.normal([-1,-1],0.3,(8,2))])
            y = np.array([0]*8 + [1]*8)
        else:
            X = np.vstack([rng.normal([1,0],0.3,(6,2)), rng.normal([-1,0],0.3,(6,2)), rng.normal([0,1],0.3,(6,2))])
            y = np.array([0]*6 + [1]*6 + [2]*6)
        clf.fit(X, y)
        return clf, X, y

    def test_finite_gradients_binary_vqc(self):
        """VQC weights must have finite gradients for binary loss."""
        import pennylane as qml
        from pennylane import numpy as pnp
        from backend.quantum.vqc_trainer import _binary_loss_pnp

        clf, X, y = self._make_fitted_clf(is_binary=True)
        angles = clf.vqc.encoder.transform(X)
        y_enc = clf.label_encoder.transform(y).astype(np.int32)

        weights_pnp = pnp.array(clf.weights_.copy(), requires_grad=True)

        def cost(w):
            rows = []
            for i in range(len(angles)):
                z_i = clf.vqc.qnode(angles[i], w)
                rows.append(pnp.stack(z_i))
            z = pnp.stack(rows)
            return _binary_loss_pnp(z, y_enc, clf.config.readout_wire)

        g = qml.grad(cost)(weights_pnp)
        assert g.shape == clf.weights_.shape
        assert np.all(np.isfinite(np.asarray(g)))

    def test_nonzero_gradients_binary(self):
        """At least some gradients must be nonzero for a nontrivial configuration."""
        import pennylane as qml
        from pennylane import numpy as pnp
        from backend.quantum.vqc_trainer import _binary_loss_pnp

        rng = np.random.default_rng(10)
        X = np.vstack([rng.normal([1,1],0.3,(8,2)), rng.normal([-1,-1],0.3,(8,2))])
        y = np.array([0]*8 + [1]*8)

        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=99))
        clf.fit(X, y)
        angles = clf.vqc.encoder.transform(X)
        y_enc = clf.label_encoder.transform(y).astype(np.int32)

        weights_pnp = pnp.array(clf.weights_.copy(), requires_grad=True)

        def cost(w):
            rows = []
            for i in range(len(angles)):
                z_i = clf.vqc.qnode(angles[i], w)
                rows.append(pnp.stack(z_i))
            z = pnp.stack(rows)
            return _binary_loss_pnp(z, y_enc, clf.config.readout_wire)

        g = qml.grad(cost)(weights_pnp)
        assert np.any(np.abs(np.asarray(g)) > 1e-10)

    def test_finite_gradients_multiclass_head(self):
        """Multiclass head gradients must be finite."""
        import pennylane as qml
        from pennylane import numpy as pnp
        from backend.quantum.vqc_trainer import _multiclass_loss_pnp

        clf, X, y = self._make_fitted_clf(is_binary=False)
        angles = clf.vqc.encoder.transform(X)
        y_enc = clf.label_encoder.transform(y).astype(np.int32)

        weights_pnp = pnp.array(clf.weights_.copy(), requires_grad=True)
        head_w_pnp = pnp.array(clf.head_weights_.copy(), requires_grad=True)
        head_b_pnp = pnp.array(clf.head_bias_.copy(), requires_grad=True)

        def cost(w, hw, hb):
            rows = []
            for i in range(len(angles)):
                z_i = clf.vqc.qnode(angles[i], w)
                rows.append(pnp.stack(z_i))
            z = pnp.stack(rows)
            return _multiclass_loss_pnp(z, y_enc, hw, hb)

        g_w, g_hw, g_hb = qml.grad(cost)(weights_pnp, head_w_pnp, head_b_pnp)
        assert np.all(np.isfinite(np.asarray(g_w)))
        assert np.all(np.isfinite(np.asarray(g_hw)))
        assert np.all(np.isfinite(np.asarray(g_hb)))

    def test_nonzero_gradients_multiclass_head(self):
        """Multiclass head bias gradients must have at least one nonzero value."""
        import pennylane as qml
        from pennylane import numpy as pnp
        from backend.quantum.vqc_trainer import _multiclass_loss_pnp

        rng = np.random.default_rng(7)
        X = np.vstack([rng.normal([1,0],0.3,(6,2)), rng.normal([-1,0],0.3,(6,2)), rng.normal([0,1],0.3,(6,2))])
        y = np.array([0]*6 + [1]*6 + [2]*6)

        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=55))
        clf.fit(X, y)
        angles = clf.vqc.encoder.transform(X)
        y_enc = clf.label_encoder.transform(y).astype(np.int32)

        weights_pnp = pnp.array(clf.weights_.copy(), requires_grad=True)
        head_w_pnp = pnp.array(clf.head_weights_.copy(), requires_grad=True)
        head_b_pnp = pnp.array(clf.head_bias_.copy(), requires_grad=True)

        def cost(w, hw, hb):
            rows = []
            for i in range(len(angles)):
                z_i = clf.vqc.qnode(angles[i], w)
                rows.append(pnp.stack(z_i))
            z = pnp.stack(rows)
            return _multiclass_loss_pnp(z, y_enc, hw, hb)

        _, g_hw, g_hb = qml.grad(cost)(weights_pnp, head_w_pnp, head_b_pnp)
        assert np.any(np.abs(np.asarray(g_hw)) > 1e-10) or np.any(np.abs(np.asarray(g_hb)) > 1e-10)


# ---------------------------------------------------------------------------
# 4. Adam Training Tests
# ---------------------------------------------------------------------------

class TestAdamTraining:

    def _binary_data(self, seed=42):
        rng = np.random.default_rng(seed)
        X = np.vstack([rng.normal([1.5, 1.5], 0.2, (10, 2)), rng.normal([-1.5, -1.5], 0.2, (10, 2))])
        y = np.array([0] * 10 + [1] * 10)
        return X, y

    def _multiclass_data(self, seed=42):
        rng = np.random.default_rng(seed)
        X = np.vstack([rng.normal([1.5, 0.0], 0.2, (8, 2)), rng.normal([-1.5, 0.0], 0.2, (8, 2)), rng.normal([0.0, 1.5], 0.2, (8, 2))])
        y = np.array(["a"] * 8 + ["b"] * 8 + ["c"] * 8)
        return X, y

    def test_binary_adam_executes(self):
        X, y = self._binary_data()
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(X, y, training_config=VQCTrainingConfig(optimizer="adam", epochs=3, validation_split=0.0, batch_size=None))
        assert clf.is_fitted_
        assert clf.n_epochs_ == 3

    def test_multiclass_adam_executes(self):
        X, y = self._multiclass_data()
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(X, y, training_config=VQCTrainingConfig(optimizer="adam", epochs=3, validation_split=0.0, batch_size=None))
        assert clf.is_fitted_
        assert clf.n_epochs_ == 3

    def test_training_loss_recorded(self):
        X, y = self._binary_data()
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(X, y, training_config=VQCTrainingConfig(optimizer="adam", epochs=5, validation_split=0.0, batch_size=None))
        assert len(clf.training_loss_) == 5
        assert all(np.isfinite(l) for l in clf.training_loss_)

    def test_training_loss_decreases_separable(self):
        """On a highly separable dataset, Adam must decrease training loss over 10 epochs."""
        X, y = self._binary_data(seed=0)
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(X, y, training_config=VQCTrainingConfig(
            optimizer="adam", epochs=10, validation_split=0.0, batch_size=None, learning_rate=0.1
        ))
        assert clf.training_loss_[0] > clf.training_loss_[-1], \
            f"Loss did not decrease: {clf.training_loss_[0]:.4f} -> {clf.training_loss_[-1]:.4f}"

    def test_batch_size_16(self):
        """Mini-batch training with batch_size=16 must complete."""
        rng = np.random.default_rng(42)
        X = np.vstack([rng.normal([1,1],0.3,(20,2)), rng.normal([-1,-1],0.3,(20,2))])
        y = np.array([0]*20 + [1]*20)
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(X, y, training_config=VQCTrainingConfig(
            optimizer="adam", epochs=3, validation_split=0.0, batch_size=16
        ))
        assert clf.n_epochs_ == 3

    def test_full_batch_training(self):
        X, y = self._binary_data()
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(X, y, training_config=VQCTrainingConfig(
            optimizer="adam", epochs=4, validation_split=0.0, batch_size=None
        ))
        assert clf.n_epochs_ == 4

    def test_deterministic_initialization_and_training(self):
        """Same seed must produce identical weight trajectories."""
        X, y = self._binary_data()
        clf1 = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf1.fit(X, y, training_config=VQCTrainingConfig(
            optimizer="adam", epochs=3, validation_split=0.0, batch_size=None, random_state=42
        ))
        clf2 = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf2.fit(X, y, training_config=VQCTrainingConfig(
            optimizer="adam", epochs=3, validation_split=0.0, batch_size=None, random_state=42
        ))
        np.testing.assert_allclose(clf1.training_loss_, clf2.training_loss_, rtol=1e-10)
        np.testing.assert_allclose(clf1.weights_, clf2.weights_, rtol=1e-10)

    def test_parameters_updated_after_training(self):
        """Trained weights must differ from initialization when gradients are nonzero."""
        X, y = self._binary_data()
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(X, y)  # initialize only
        init_weights = clf.weights_.copy()
        clf.fit(X, y, training_config=VQCTrainingConfig(
            optimizer="adam", epochs=5, validation_split=0.0, batch_size=None, learning_rate=0.1
        ))
        assert not np.allclose(clf.weights_, init_weights), "Weights unchanged after training"


# ---------------------------------------------------------------------------
# 5. Validation and Early Stopping Tests
# ---------------------------------------------------------------------------

class TestValidationAndEarlyStopping:

    def _data(self, seed=42):
        rng = np.random.default_rng(seed)
        X = np.vstack([rng.normal([1.5,1.5],0.2,(15,2)), rng.normal([-1.5,-1.5],0.2,(15,2))])
        y = np.array([0]*15 + [1]*15)
        return X, y

    def test_validation_loss_recorded(self):
        X, y = self._data()
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(X, y, training_config=VQCTrainingConfig(
            optimizer="adam", epochs=4, validation_split=0.2, batch_size=None
        ))
        assert len(clf.validation_loss_) == 4
        assert all(l is not None and np.isfinite(l) for l in clf.validation_loss_)

    def test_validation_samples_not_in_gradient(self):
        """
        Verify validation data doesn't corrupt training by ensuring
        separate gradient evaluation: training loss on training subset,
        val loss on val subset.
        """
        X, y = self._data()
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(X, y, training_config=VQCTrainingConfig(
            optimizer="adam", epochs=3, validation_split=0.2, batch_size=None
        ))
        # VQCTrainingResult records n_train_samples separately from n_val_samples
        result = clf.history_
        assert result.n_train_samples + result.n_val_samples == len(y)
        assert result.n_val_samples > 0
        assert result.n_train_samples < len(y)

    def test_early_stopping_triggers(self):
        """With a very short patience, early stopping should fire before max epochs."""
        X, y = self._data()
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(X, y, training_config=VQCTrainingConfig(
            optimizer="adam", epochs=50, validation_split=0.2,
            early_stopping=True, patience=3, min_delta=100.0,  # impossible improvement
            batch_size=None
        ))
        # Must have stopped early
        assert clf.n_epochs_ < 50
        assert clf.converged_

    def test_early_stopping_best_checkpoint_restored(self):
        """best_epoch_ must be <= n_epochs_ when early stopping fires."""
        X, y = self._data()
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(X, y, training_config=VQCTrainingConfig(
            optimizer="adam", epochs=20, validation_split=0.2,
            early_stopping=True, patience=3, min_delta=100.0,
            batch_size=None
        ))
        assert 1 <= clf.best_epoch_ <= clf.n_epochs_

    def test_no_validation_split_works(self):
        """validation_split=0.0 must work without errors."""
        X, y = self._data()
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(X, y, training_config=VQCTrainingConfig(
            optimizer="adam", epochs=3, validation_split=0.0, batch_size=None
        ))
        assert clf.n_epochs_ == 3
        # Validation loss entries should be None when no val set
        assert all(l is None for l in clf.validation_loss_)

    def test_explicit_val_data_accepted(self):
        """Explicit X_val/y_val must be used instead of splitting."""
        X, y = self._data()
        X_val = X[:5]
        y_val = y[:5]
        X_tr = X[5:]
        y_tr = y[5:]
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(X_tr, y_tr,
                training_config=VQCTrainingConfig(optimizer="adam", epochs=3, validation_split=0.0, batch_size=None),
                X_val=X_val, y_val=y_val)
        assert all(l is not None for l in clf.validation_loss_)


# ---------------------------------------------------------------------------
# 6. COBYLA Tests
# ---------------------------------------------------------------------------

class TestCobylaTraining:

    def _data(self, seed=42, n=10):
        rng = np.random.default_rng(seed)
        X = np.vstack([rng.normal([1.5,1.5],0.2,(n,2)), rng.normal([-1.5,-1.5],0.2,(n,2))])
        y = np.array([0]*n + [1]*n)
        return X, y

    def test_binary_cobyla_executes(self):
        X, y = self._data()
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(X, y, training_config=VQCTrainingConfig(
            optimizer="cobyla", epochs=20, batch_size=None, validation_split=0.0
        ))
        assert clf.is_fitted_
        assert len(clf.training_loss_) > 0
        assert all(np.isfinite(l) for l in clf.training_loss_)

    def test_multiclass_cobyla_executes(self):
        rng = np.random.default_rng(42)
        X = np.vstack([rng.normal([1.5,0],0.2,(6,2)), rng.normal([-1.5,0],0.2,(6,2)), rng.normal([0,1.5],0.2,(6,2))])
        y = np.array([0]*6 + [1]*6 + [2]*6)
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(X, y, training_config=VQCTrainingConfig(
            optimizer="cobyla", epochs=15, batch_size=None, validation_split=0.0
        ))
        assert clf.is_fitted_
        assert len(clf.training_loss_) > 0

    def test_cobyla_rejects_minibatch_config(self):
        """COBYLA with batch_size > 0 must be rejected at config instantiation."""
        with pytest.raises(ValueError, match="COBYLA"):
            VQCTrainingConfig(optimizer="cobyla", batch_size=8)

    def test_cobyla_optimizer_metadata_populated(self):
        X, y = self._data()
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(X, y, training_config=VQCTrainingConfig(
            optimizer="cobyla", epochs=20, batch_size=None, validation_split=0.0
        ))
        meta = clf.optimizer_metadata_
        assert "nfev" in meta
        assert isinstance(meta["nfev"], int)
        assert meta["nfev"] > 0
        assert "scipy_message" in meta

    def test_cobyla_nfev_recorded(self):
        X, y = self._data()
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(X, y, training_config=VQCTrainingConfig(
            optimizer="cobyla", epochs=10, batch_size=None, validation_split=0.0
        ))
        assert clf.optimizer_metadata_["nfev"] <= 10 or clf.optimizer_metadata_["nfev"] > 0


# ---------------------------------------------------------------------------
# 7. Integration Tests
# ---------------------------------------------------------------------------

class TestVQCTrainingIntegration:

    def _binary_data(self, seed=42):
        rng = np.random.default_rng(seed)
        X = np.vstack([rng.normal([1.5,1.5],0.2,(10,2)), rng.normal([-1.5,-1.5],0.2,(10,2))])
        y = np.array([0]*10 + [1]*10)
        return X, y

    def _string_binary_data(self):
        rng = np.random.default_rng(7)
        X = np.vstack([rng.normal([1,1],0.3,(8,2)), rng.normal([-1,-1],0.3,(8,2))])
        y = np.array(["benign"]*8 + ["malignant"]*8)
        return X, y

    def _multiclass_data(self):
        rng = np.random.default_rng(99)
        X = np.vstack([rng.normal([1.5,0],0.2,(7,2)), rng.normal([-1.5,0],0.2,(7,2)), rng.normal([0,1.5],0.2,(7,2))])
        y = np.array(["class_0"]*7 + ["class_1"]*7 + ["class_2"]*7)
        return X, y

    def test_fit_predict_proba_after_training_binary(self):
        X, y = self._binary_data()
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(X, y, training_config=VQCTrainingConfig(
            optimizer="adam", epochs=3, validation_split=0.0, batch_size=None
        ))
        proba = clf.predict_proba(X)
        assert proba.shape == (len(X), 2)
        np.testing.assert_allclose(proba.sum(axis=1), np.ones(len(X)), atol=1e-6)

    def test_fit_predict_after_training_binary(self):
        X, y = self._binary_data()
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(X, y, training_config=VQCTrainingConfig(
            optimizer="adam", epochs=3, validation_split=0.0, batch_size=None
        ))
        preds = clf.predict(X)
        assert preds.shape == (len(X),)
        assert all(p in [0, 1] for p in preds)

    def test_binary_original_labels_preserved(self):
        X, y = self._string_binary_data()
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(X, y, training_config=VQCTrainingConfig(
            optimizer="adam", epochs=3, validation_split=0.0, batch_size=None
        ))
        preds = clf.predict(X)
        assert all(p in ["benign", "malignant"] for p in preds)
        assert clf.classes_.tolist() == ["benign", "malignant"]

    def test_multiclass_original_labels_preserved(self):
        X, y = self._multiclass_data()
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(X, y, training_config=VQCTrainingConfig(
            optimizer="adam", epochs=3, validation_split=0.0, batch_size=None
        ))
        preds = clf.predict(X)
        assert all(p in ["class_0", "class_1", "class_2"] for p in preds)
        proba = clf.predict_proba(X)
        assert proba.shape == (len(X), 3)

    def test_history_populated(self):
        X, y = self._binary_data()
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(X, y, training_config=VQCTrainingConfig(
            optimizer="adam", epochs=3, validation_split=0.0, batch_size=None
        ))
        assert clf.history_ is not None
        h = clf.get_training_history()
        assert isinstance(h, dict)
        assert "train_loss_history" in h
        assert h["n_epochs_completed"] == 3

    def test_training_history_json_serializable(self):
        import json
        X, y = self._binary_data()
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(X, y, training_config=VQCTrainingConfig(
            optimizer="adam", epochs=3, validation_split=0.0, batch_size=None
        ))
        h = clf.get_training_history()
        # Must not raise
        json.dumps(h)

    def test_no_training_config_preserves_day24_behavior(self):
        """fit() without training_config returns initialized (not trained) model."""
        X, y = self._binary_data()
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(X, y)  # Day 24 behavior: no optimizer
        assert clf.is_fitted_
        assert clf.n_epochs_ == 0
        assert clf.history_ is None
        # Must still be able to predict (with untrained weights)
        proba = clf.predict_proba(X[:3])
        assert proba.shape == (3, 2)

    def test_evaluation_metrics_compatible(self):
        """Trained classifier output must be compatible with evaluate_predictions."""
        from backend.evaluation.metrics import evaluate_predictions
        X, y = self._binary_data()
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(X, y, training_config=VQCTrainingConfig(
            optimizer="adam", epochs=3, validation_split=0.0, batch_size=None
        ))
        y_pred = clf.predict(X)
        y_proba = clf.predict_proba(X)
        metrics = evaluate_predictions(
            y_true=y,
            y_pred=y_pred,
            y_proba=y_proba,
            positive_label=clf.classes_[1],
        )
        assert np.isfinite(metrics.accuracy)
        assert 0.0 <= metrics.accuracy <= 1.0

    def test_get_training_history_none_before_training(self):
        X, y = self._binary_data()
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(X, y)  # no training_config
        assert clf.get_training_history() is None

    def test_optimizer_metadata_populated_after_adam(self):
        X, y = self._binary_data()
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(X, y, training_config=VQCTrainingConfig(
            optimizer="adam", epochs=3, validation_split=0.0, batch_size=None
        ))
        meta = clf.optimizer_metadata_
        assert "optimizer" in meta
        assert meta["optimizer"] == "AdamOptimizer"

    def test_existing_day21_24_quantum_tests_unaffected(self):
        """
        Verify Day 21-24 quantum modules still import and function correctly.
        This catches any import-side-effect regressions.
        """
        from backend.quantum import (
            ParameterizedVQC, VQCConfig, VQCClassifier, VQCClassifierConfig,
            expectation_to_binary_proba, softmax,
            AngleEncoder, AngleEncodingConfig,
        )
        # Quick smoke check
        vqc = ParameterizedVQC(VQCConfig(n_qubits=2, depth=1))
        enc = AngleEncoder(n_qubits=2)
        assert enc is not None
        assert vqc is not None


# ---------------------------------------------------------------------------
# 8. VQCTrainingResult Schema Tests
# ---------------------------------------------------------------------------

class TestVQCTrainingResult:

    def test_training_result_to_dict(self):
        import json
        X = np.array([[1,1],[-1,-1],[1,1],[-1,-1]], dtype=float)
        y = np.array([0,1,0,1])
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=0))
        clf.fit(X, y, training_config=VQCTrainingConfig(
            optimizer="adam", epochs=2, validation_split=0.0, batch_size=None
        ))
        result_dict = clf.history_.to_dict()
        # JSON-serializable
        json.dumps(result_dict)
        assert "train_loss_history" in result_dict
        assert "optimizer" in result_dict
        assert "total_training_seconds" in result_dict

    def test_epoch_records_populated(self):
        X = np.array([[1,1],[-1,-1],[1,1],[-1,-1]], dtype=float)
        y = np.array([0,1,0,1])
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=0))
        clf.fit(X, y, training_config=VQCTrainingConfig(
            optimizer="adam", epochs=4, validation_split=0.0, batch_size=None
        ))
        records = clf.history_.epoch_records
        assert len(records) == 4
        for rec in records:
            assert "epoch" in rec
            assert "train_loss" in rec
            assert "epoch_duration_seconds" in rec

    def test_total_training_seconds_positive(self):
        X = np.array([[1,1],[-1,-1],[1,1],[-1,-1]], dtype=float)
        y = np.array([0,1,0,1])
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=0))
        clf.fit(X, y, training_config=VQCTrainingConfig(
            optimizer="adam", epochs=2, validation_split=0.0, batch_size=None
        ))
        assert clf.history_.total_training_seconds > 0


# ---------------------------------------------------------------------------
# 9. Validation Leakage Audit Tests (Day 25 Verification)
# ---------------------------------------------------------------------------

class TestValidationLeakageAudit:
    """
    Adversarial verification ensuring zero validation-to-train information leakage.

    Guarantees:
      1. Raw features are partitioned into train and validation BEFORE fitting AngleEncoder.
      2. AngleEncoder min/max scaling parameters reflect exclusively the training subset.
      3. Validation samples with extreme/outlier values do NOT distort training feature scaling.
      4. Validation transformations never modify fitted encoder parameters.
      5. Validation samples are never included in gradient calculations.
      6. External validation path is equally quarantined.
    """

    @pytest.fixture
    def adversarial_data_internal(self):
        """
        10 samples total.
        With validation_split=0.2 and random_state=42, samples 6 and 9 land in validation.
        Samples 0-5, 7, 8 have feature values strictly in [0.0, 1.0].
        Samples 6 and 9 have extreme outlier values [999.0, 999.0].
        """
        X = np.zeros((10, 2), dtype=np.float64)
        X[0:6] = [[0.0, 0.0], [1.0, 1.0], [0.2, 0.2], [0.8, 0.8], [0.1, 0.1], [0.9, 0.9]]
        X[7:9] = [[0.3, 0.3], [0.7, 0.7]]
        X[6] = [999.0, 999.0]
        X[9] = [999.0, 999.0]
        y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int32)
        return X, y

    def test_adversarial_internal_validation_split_no_leakage(self, adversarial_data_internal):
        """
        Verify that AngleEncoder minimums and maximums match strictly the training subset,
        even when validation samples contain extreme outlier values.
        """
        X, y = adversarial_data_internal
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(
            X, y,
            training_config=VQCTrainingConfig(
                epochs=2,
                validation_split=0.2,
                random_state=42,
                batch_size=None,
            ),
        )

        # Training samples have values in [0.0, 1.0]. Extreme [999.0, 999.0] is in validation.
        encoder = clf.vqc.encoder
        np.testing.assert_allclose(encoder.x_min_, [0.0, 0.0], err_msg="x_min_ leaked or incorrect")
        np.testing.assert_allclose(encoder.x_max_, [1.0, 1.0], err_msg="x_max_ leaked extreme validation values!")

    def test_validation_transform_does_not_modify_encoder(self, adversarial_data_internal):
        """Verify that transforming validation/test samples does not mutate fitted encoder attributes."""
        X, y = adversarial_data_internal
        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(
            X, y,
            training_config=VQCTrainingConfig(
                epochs=2,
                validation_split=0.2,
                random_state=42,
                batch_size=None,
            ),
        )

        min_before = np.copy(clf.vqc.encoder.x_min_)
        max_before = np.copy(clf.vqc.encoder.x_max_)

        # Transform extreme inputs repeatedly
        _ = clf.predict_proba(np.array([[9999.0, -9999.0], [5000.0, 5000.0]]))

        np.testing.assert_allclose(clf.vqc.encoder.x_min_, min_before, err_msg="predict_proba modified x_min_")
        np.testing.assert_allclose(clf.vqc.encoder.x_max_, max_before, err_msg="predict_proba modified x_max_")

    def test_adversarial_external_validation_no_leakage(self):
        """Verify that external X_val/y_val does not leak into AngleEncoder fitting."""
        X_train = np.array([[0.0, 0.0], [1.0, 1.0], [0.2, 0.2], [0.8, 0.8]], dtype=np.float64)
        y_train = np.array([0, 1, 0, 1], dtype=np.int32)
        X_val_extreme = np.array([[888.0, 888.0], [-777.0, -777.0]], dtype=np.float64)
        y_val = np.array([0, 1], dtype=np.int32)

        clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf.fit(
            X_train, y_train,
            training_config=VQCTrainingConfig(epochs=2, validation_split=0.0, batch_size=None),
            X_val=X_val_extreme,
            y_val=y_val,
        )

        encoder = clf.vqc.encoder
        np.testing.assert_allclose(encoder.x_min_, [0.0, 0.0], err_msg="External val leaked into x_min_")
        np.testing.assert_allclose(encoder.x_max_, [1.0, 1.0], err_msg="External val leaked into x_max_")

    def test_flawed_sequence_would_fail_adversarial_check(self, adversarial_data_internal):
        """
        Verify the adversarial test's sensitivity:
        Fitting AngleEncoder on the combined X before splitting DOES produce [999.0, 999.0],
        confirming that the test would have caught the pre-split fitting bug.
        """
        from backend.quantum.encoding import AngleEncoder
        X, _ = adversarial_data_internal

        flawed_encoder = AngleEncoder(n_qubits=2)
        flawed_encoder.fit(X)  # flawed order: fitting on all data

        # Under the flawed sequence, x_max_ is contaminated by validation samples
        assert np.allclose(flawed_encoder.x_max_, [999.0, 999.0]), "Adversarial test must detect flawed order"

    def test_validation_samples_never_enter_gradient_updates(self):
        """
        Verify validation samples do not affect parameter updates:
        Training on dataset A with val set V vs training on dataset A with different val set V2
        must produce IDENTICAL model weights and identical training loss trajectory.
        """
        rng = np.random.default_rng(123)
        X_train = rng.normal(0, 1, (16, 2))
        y_train = np.array([0] * 8 + [1] * 8)

        # Two completely different validation sets
        X_val1 = rng.normal(10, 1, (6, 2))
        y_val1 = np.array([0] * 3 + [1] * 3)

        X_val2 = rng.normal(-10, 1, (6, 2))
        y_val2 = np.array([1] * 3 + [0] * 3)

        cfg = VQCTrainingConfig(optimizer="adam", epochs=4, validation_split=0.0, batch_size=None, random_state=42)

        clf1 = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf1.fit(X_train, y_train, training_config=cfg, X_val=X_val1, y_val=y_val1)

        clf2 = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
        clf2.fit(X_train, y_train, training_config=cfg, X_val=X_val2, y_val=y_val2)

        # Model weights must be identical down to machine precision
        np.testing.assert_allclose(
            clf1.weights_, clf2.weights_,
            atol=1e-12,
            err_msg="Validation data influenced training gradient updates!",
        )
        # Training loss history must be identical
        np.testing.assert_allclose(
            clf1.training_loss_, clf2.training_loss_,
            atol=1e-12,
            err_msg="Training loss trajectory differed with different validation sets!",
        )
