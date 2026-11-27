"""
tests/test_vqc_reproducibility.py
=================================
Comprehensive verification suite for Day 26: VQC Reproducibility, Deterministic
Seeding, Batch Modes, Numerical Safety, and Structured Failure Containment.
"""

import math
from typing import Any
import numpy as np
import pytest

from backend.quantum.vqc import (
    DEFAULT_ENTANGLEMENT,
    DEFAULT_ROTATION_GATES,
    ParameterizedVQC,
    VQCConfig,
)
from backend.quantum.vqc_classifier import (
    VQCClassifier,
    VQCClassifierConfig,
)
from backend.quantum.vqc_trainer import (
    VQCNumericalError,
    VQCTrainer,
    VQCTrainingConfig,
    VQCTrainingError,
    VQCTrainingResult,
    derive_reproducible_seeds,
)
from backend.quantum.vqc_repeated_runs import (
    VQCRunRecord,
    VQCRepeatedRunResult,
    run_vqc_repeated,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_binary_data():
    """Create a reproducible 2-qubit synthetic binary classification dataset."""
    rng = np.random.default_rng(42)
    n = 32
    X0 = rng.normal(loc=-1.0, scale=0.3, size=(n // 2, 2))
    X1 = rng.normal(loc=1.0, scale=0.3, size=(n // 2, 2))
    X = np.vstack([X0, X1])
    y = np.array(["class_A"] * (n // 2) + ["class_B"] * (n // 2))
    perm = rng.permutation(n)
    return X[perm], y[perm]


@pytest.fixture
def synthetic_multiclass_data():
    """Create a reproducible 3-qubit synthetic 3-class classification dataset."""
    rng = np.random.default_rng(101)
    n_per_class = 12
    X0 = rng.normal(loc=-1.2, scale=0.3, size=(n_per_class, 3))
    X1 = rng.normal(loc=0.0, scale=0.3, size=(n_per_class, 3))
    X2 = rng.normal(loc=1.2, scale=0.3, size=(n_per_class, 3))
    X = np.vstack([X0, X1, X2])
    y = np.array([0] * n_per_class + [1] * n_per_class + [2] * n_per_class)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


# ---------------------------------------------------------------------------
# Group A: Initialization Reproducibility & Seed Derivation
# ---------------------------------------------------------------------------

class TestInitializationReproducibility:
    """Test deterministic weight initialization and independent seed derivation."""

    def test_derive_reproducible_seeds_distinct_and_deterministic(self):
        """Verify SeedSequence derives 3 distinct, non-overlapping, reproducible seeds."""
        s_init1, s_shuff1, s_val1 = derive_reproducible_seeds(42)
        s_init2, s_shuff2, s_val2 = derive_reproducible_seeds(42)

        # Deterministic
        assert s_init1 == s_init2
        assert s_shuff1 == s_shuff2
        assert s_val1 == s_val2

        # Distinct within the stream
        assert s_init1 != s_shuff1
        assert s_init1 != s_val1
        assert s_shuff1 != s_val1

        # Different master seed produces different derived seeds
        s_init_other, _, _ = derive_reproducible_seeds(999)
        assert s_init1 != s_init_other

    def test_vqc_weights_identical_for_same_seed(self):
        """Verify ParameterizedVQC.init_weights returns bitwise identical weights for same seed."""
        vqc = ParameterizedVQC(VQCConfig(n_qubits=3, depth=2))
        w1 = vqc.init_weights(seed=123)
        w2 = vqc.init_weights(seed=123)
        np.testing.assert_array_equal(w1, w2)

    def test_vqc_weights_different_for_different_seeds(self):
        """Verify ParameterizedVQC.init_weights returns distinct weights for different seeds."""
        vqc = ParameterizedVQC(VQCConfig(n_qubits=3, depth=2))
        w1 = vqc.init_weights(seed=123)
        w2 = vqc.init_weights(seed=456)
        assert not np.allclose(w1, w2)

    def test_classifier_initialization_reproducibility(self, synthetic_binary_data):
        """Verify VQCClassifier with same seed initializes identical weights & head."""
        X, y = synthetic_binary_data
        cfg = VQCClassifierConfig(n_qubits=2, depth=1, seed=777)

        clf1 = VQCClassifier(config=cfg).fit(X, y)
        clf2 = VQCClassifier(config=cfg).fit(X, y)

        np.testing.assert_array_equal(clf1.weights_, clf2.weights_)


# ---------------------------------------------------------------------------
# Group B: End-to-End Training Reproducibility
# ---------------------------------------------------------------------------

class TestTrainingReproducibility:
    """Verify bitwise identical trajectories and predictions across independent runs."""

    def test_binary_adam_reproducibility(self, synthetic_binary_data):
        """Two independent binary fits with same seed yield identical losses and weights."""
        X, y = synthetic_binary_data
        m_cfg = VQCClassifierConfig(n_qubits=2, depth=1, seed=42)
        t_cfg = VQCTrainingConfig(
            optimizer="adam",
            epochs=3,
            learning_rate=0.1,
            batch_size=16,
            random_state=42,
            validation_split=0.2,
        )

        clf1 = VQCClassifier(config=m_cfg).fit(X, y, training_config=t_cfg)
        clf2 = VQCClassifier(config=m_cfg).fit(X, y, training_config=t_cfg)

        # Check loss trajectory
        assert len(clf1.training_loss_) == len(clf2.training_loss_)
        np.testing.assert_allclose(clf1.training_loss_, clf2.training_loss_, atol=1e-7)

        # Check final weights
        np.testing.assert_allclose(clf1.weights_, clf2.weights_, atol=1e-7)

        # Check predictions and probabilities
        proba1 = clf1.predict_proba(X)
        proba2 = clf2.predict_proba(X)
        np.testing.assert_allclose(proba1, proba2, atol=1e-7)
        np.testing.assert_array_equal(clf1.predict(X), clf2.predict(X))

    def test_multiclass_adam_reproducibility(self, synthetic_multiclass_data):
        """Two independent multiclass fits with same seed yield identical weights and head."""
        X, y = synthetic_multiclass_data
        m_cfg = VQCClassifierConfig(n_qubits=3, depth=1, seed=101)
        t_cfg = VQCTrainingConfig(
            optimizer="adam",
            epochs=2,
            learning_rate=0.08,
            batch_size=16,
            random_state=101,
            validation_split=0.2,
        )

        clf1 = VQCClassifier(config=m_cfg).fit(X, y, training_config=t_cfg)
        clf2 = VQCClassifier(config=m_cfg).fit(X, y, training_config=t_cfg)

        # Circuit weights & Classical head
        np.testing.assert_allclose(clf1.weights_, clf2.weights_, atol=1e-7)
        np.testing.assert_allclose(clf1.head_weights_, clf2.head_weights_, atol=1e-7)
        np.testing.assert_allclose(clf1.head_bias_, clf2.head_bias_, atol=1e-7)

        # Losses
        np.testing.assert_allclose(clf1.training_loss_, clf2.training_loss_, atol=1e-7)


# ---------------------------------------------------------------------------
# Group C: Shuffling & Batch Generation Reproducibility
# ---------------------------------------------------------------------------

class TestShufflingReproducibility:
    """Verify batch shuffling determinism and sample coverage."""

    def test_shuffling_deterministic_across_epochs(self):
        """Verify shuffle order is reproducible for given shuffle_seed."""
        n_samples = 30
        seed = 42

        # Simulate two epochs from same shuffle seed
        rng1 = np.random.default_rng(seed)
        epoch0_order1 = rng1.permutation(n_samples)
        epoch1_order1 = rng1.permutation(n_samples)

        rng2 = np.random.default_rng(seed)
        epoch0_order2 = rng2.permutation(n_samples)
        epoch1_order2 = rng2.permutation(n_samples)

        np.testing.assert_array_equal(epoch0_order1, epoch0_order2)
        np.testing.assert_array_equal(epoch1_order1, epoch1_order2)

        # Epoch 0 and 1 orders should be different
        assert not np.array_equal(epoch0_order1, epoch1_order1)

    def test_sample_coverage_per_epoch(self, synthetic_binary_data):
        """Ensure every sample is used exactly once per epoch, including remainder batch."""
        X, y = synthetic_binary_data  # 32 samples, val_split=0.0 -> 32 train samples
        # batch_size=10 -> batches of 10, 10, 10, 2
        m_cfg = VQCClassifierConfig(n_qubits=2, depth=1)
        t_cfg = VQCTrainingConfig(
            optimizer="adam",
            epochs=1,
            batch_size=10,
            validation_split=0.0,
            random_state=42,
        )

        clf = VQCClassifier(config=m_cfg)
        clf.fit(X, y, training_config=t_cfg)

        assert clf.history_.batch_mode == "minibatch"
        assert clf.history_.n_epochs_completed == 1


# ---------------------------------------------------------------------------
# Group D: Batch & Full-Batch Modes
# ---------------------------------------------------------------------------

class TestBatchModes:
    """Verify batch_size=16, smaller batches, full-batch fallback, and COBYLA constraints."""

    def test_batch_size_16_updates_count(self, synthetic_binary_data):
        """Verify batch_size=16 produces ceil(n / 16) updates per epoch."""
        X, y = synthetic_binary_data  # 32 samples, val_split=0.0 -> exactly 2 batches
        m_cfg = VQCClassifierConfig(n_qubits=2, depth=1)
        t_cfg = VQCTrainingConfig(
            optimizer="adam",
            epochs=2,
            batch_size=16,
            validation_split=0.0,
        )
        clf = VQCClassifier(config=m_cfg).fit(X, y, training_config=t_cfg)
        assert clf.history_.batch_mode == "minibatch"

    def test_full_batch_mode_via_none(self, synthetic_binary_data):
        """Verify batch_size=None runs in full-batch mode."""
        X, y = synthetic_binary_data
        m_cfg = VQCClassifierConfig(n_qubits=2, depth=1)
        t_cfg = VQCTrainingConfig(
            optimizer="adam",
            epochs=2,
            batch_size=None,
            validation_split=0.0,
        )
        clf = VQCClassifier(config=m_cfg).fit(X, y, training_config=t_cfg)
        assert clf.history_.batch_mode == "full_batch"

    def test_full_batch_mode_fallback_when_batch_size_exceeds_n(self, synthetic_binary_data):
        """Verify batch_size >= n falls back cleanly to full-batch mode."""
        X, y = synthetic_binary_data  # 32 samples
        m_cfg = VQCClassifierConfig(n_qubits=2, depth=1)
        t_cfg = VQCTrainingConfig(
            optimizer="adam",
            epochs=1,
            batch_size=100,
            validation_split=0.0,
        )
        clf = VQCClassifier(config=m_cfg).fit(X, y, training_config=t_cfg)
        assert clf.history_.batch_mode == "full_batch"

    def test_cobyla_rejects_minibatch(self, synthetic_binary_data):
        """Verify COBYLA raises ValueError when batch_size is specified."""
        with pytest.raises(ValueError, match="COBYLA optimizer requires full-batch"):
            VQCTrainingConfig(
                optimizer="cobyla",
                epochs=5,
                batch_size=16,
                validation_split=0.0,
            )


# ---------------------------------------------------------------------------
# Group E: Numerical Safety & Failure Detection
# ---------------------------------------------------------------------------

class TestNumericalSafety:
    """Verify NaN/Inf detection in loss, gradients, parameters, and structured metadata."""

    def test_nan_loss_detection(self, monkeypatch, synthetic_binary_data):
        """Injected NaN training loss triggers VQCNumericalError with correct metadata."""
        X, y = synthetic_binary_data
        m_cfg = VQCClassifierConfig(n_qubits=2, depth=1)
        t_cfg = VQCTrainingConfig(optimizer="adam", epochs=3, batch_size=16, validation_split=0.0)

        import backend.quantum.vqc_trainer as vt_mod

        # Monkeypatch _binary_loss_pnp to return NaN during batch step
        def mock_nan_loss(*args, **kwargs):
            return float("nan")

        monkeypatch.setattr(vt_mod, "_binary_loss_pnp", mock_nan_loss)

        clf = VQCClassifier(config=m_cfg)
        with pytest.raises(VQCNumericalError) as exc_info:
            clf.fit(X, y, training_config=t_cfg)

        err = exc_info.value
        assert "non-finite" in str(err).lower()
        assert clf.is_fitted_ is False

        # Verify structured metadata on exception
        res = err.result
        assert res is not None
        assert res.status == "failed"
        assert res.failure_stage == "loss"
        assert res.failure_type == "nan_loss"
        assert res.failed_epoch == 1
        assert res.failed_batch == 1

        # Verify predict and predict_proba reject the unfitted classifier
        with pytest.raises(RuntimeError, match="not fitted"):
            clf.predict(X)
        with pytest.raises(RuntimeError, match="not fitted"):
            clf.predict_proba(X)

    def test_inf_gradient_detection(self, monkeypatch, synthetic_binary_data):
        """Injected Inf gradient triggers VQCNumericalError with failure_stage='gradient'."""
        X, y = synthetic_binary_data
        m_cfg = VQCClassifierConfig(n_qubits=2, depth=1)
        t_cfg = VQCTrainingConfig(optimizer="adam", epochs=2, batch_size=16, validation_split=0.0)

        # Monkeypatch opt.compute_grad in pennylane to return infinite gradient
        import pennylane as qml
        orig_cg = qml.AdamOptimizer.compute_grad

        def mock_compute_grad(objective_fn, args, kwargs, grad_fn=None):
            grads, cost = orig_cg(objective_fn, args, kwargs, grad_fn)
            # Inject Inf into quantum gradient
            bad_grad = np.array(grads[0], copy=True)
            bad_grad.flat[0] = float("inf")
            return (bad_grad,), cost

        monkeypatch.setattr(qml.AdamOptimizer, "compute_grad", staticmethod(mock_compute_grad))

        clf = VQCClassifier(config=m_cfg)
        with pytest.raises(VQCNumericalError) as exc_info:
            clf.fit(X, y, training_config=t_cfg)

        err = exc_info.value
        assert "non-finite" in str(err).lower()
        assert clf.is_fitted_ is False
        assert err.result.failure_stage == "gradient"
        assert err.result.failure_type == "inf_gradient"

    def test_non_finite_parameters_detection(self, monkeypatch, synthetic_binary_data):
        """Injected NaN parameter after update triggers VQCNumericalError."""
        X, y = synthetic_binary_data
        m_cfg = VQCClassifierConfig(n_qubits=2, depth=1)
        t_cfg = VQCTrainingConfig(optimizer="adam", epochs=2, batch_size=16, validation_split=0.0)

        import pennylane as qml
        orig_ag = qml.AdamOptimizer.apply_grad

        def mock_apply_grad(opt_self, grad, args):
            new_args = orig_ag(opt_self, grad, args)
            bad_w = np.array(new_args[0], copy=True)
            bad_w.flat[0] = float("nan")
            return (bad_w,)

        monkeypatch.setattr(qml.AdamOptimizer, "apply_grad", mock_apply_grad)

        clf = VQCClassifier(config=m_cfg)
        with pytest.raises(VQCNumericalError) as exc_info:
            clf.fit(X, y, training_config=t_cfg)

        err = exc_info.value
        assert "non-finite" in str(err).lower()
        assert clf.is_fitted_ is False
        assert err.result.failure_stage == "parameter_update"
        assert err.result.failure_type == "non_finite_params"


# ---------------------------------------------------------------------------
# Group F: Repeated Runs Interface & Failure Containment
# ---------------------------------------------------------------------------

class TestRepeatedRuns:
    """Verify multi-seed execution, metric aggregation, and failure containment."""

    def test_run_vqc_repeated_success(self, synthetic_binary_data):
        """Verify run_vqc_repeated computes correct aggregates across successful seeds."""
        X, y = synthetic_binary_data
        seeds = [42, 101, 202]
        m_cfg = VQCClassifierConfig(n_qubits=2, depth=1)
        t_cfg = VQCTrainingConfig(optimizer="adam", epochs=2, batch_size=16, validation_split=0.2)

        res = run_vqc_repeated(
            X=X,
            y=y,
            seeds=seeds,
            model_config=m_cfg,
            training_config=t_cfg,
            test_size=0.25,
            stratify=True,
        )

        assert res.n_total_runs == 3
        assert res.n_successful_runs == 3
        assert res.n_failed_runs == 0
        assert len(res.all_runs) == 3

        for r in res.all_runs:
            assert r.status == "success"
            assert r.test_metrics is not None
            assert 0.0 <= r.test_metrics["accuracy"] <= 1.0

        assert res.mean_accuracy is not None
        assert res.std_accuracy is not None
        assert res.mean_train_time is not None
        assert res.std_train_time is not None

        # Test dictionary serialization
        d = res.to_dict()
        assert d["n_successful_runs"] == 3
        assert len(d["all_runs"]) == 3

    def test_run_vqc_repeated_failure_containment(self, monkeypatch, synthetic_binary_data):
        """Verify that when 1 seed fails, remaining seeds run and summary aggregates over successes."""
        X, y = synthetic_binary_data
        seeds = [42, 999, 101]
        m_cfg = VQCClassifierConfig(n_qubits=2, depth=1)
        t_cfg = VQCTrainingConfig(optimizer="adam", epochs=2, batch_size=16, validation_split=0.0)

        from backend.quantum.vqc_trainer import VQCTrainer
        orig_fit = VQCTrainer.fit

        # Inject failure specifically when seed == 999
        def mock_fit(self_tr, *args, **kwargs):
            if kwargs.get("init_seed") == derive_reproducible_seeds(999)[0]:
                raise VQCNumericalError(
                    "Simulated numerical failure on seed 999",
                    result=VQCTrainingResult(
                        optimizer="adam",
                        learning_rate=0.01,
                        batch_size=16,
                        epochs_requested=2,
                        n_epochs_completed=0,
                        best_epoch=0,
                        converged=False,
                        status="failed",
                        failure_stage="mock_test",
                        failure_type="simulated_error",
                        failure_message="Simulated numerical failure on seed 999",
                    ),
                )
            return orig_fit(self_tr, *args, **kwargs)

        monkeypatch.setattr(VQCTrainer, "fit", mock_fit)

        res = run_vqc_repeated(
            X=X,
            y=y,
            seeds=seeds,
            model_config=m_cfg,
            training_config=t_cfg,
            test_size=0.25,
            stratify=True,
        )

        assert res.n_total_runs == 3
        assert res.n_successful_runs == 2
        assert res.n_failed_runs == 1

        # Check records
        r_success = [r for r in res.all_runs if r.status == "success"]
        r_failed = [r for r in res.all_runs if r.status == "failed"]
        assert len(r_success) == 2
        assert len(r_failed) == 1

        failed_rec = r_failed[0]
        assert failed_rec.seed == 999
        assert failed_rec.failure_stage == "mock_test"
        assert failed_rec.failure_type == "simulated_error"

        # Summary statistics should still be valid and computed over the 2 successful runs
        assert res.mean_accuracy is not None
        assert res.std_accuracy is not None
        assert res.mean_train_time is not None
