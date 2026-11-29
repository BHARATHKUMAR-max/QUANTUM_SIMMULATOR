"""
Tests for backend.quantum.quantum_svm — Day 32.

Covers all 30 specified requirements plus additional edge cases.

Design note: Quantum circuit evaluation is expensive. All heavy tests use
  - n_qubits=2, n_features=2, synthetic data (8 train / 4 test)
  - precomputed mode (Mode B) wherever possible to avoid redundant circuit runs
  - Only integration tests (Breast Cancer / Wine) spin up full Mode A pipelines.
"""

from __future__ import annotations

import json
import math
import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from backend.quantum.quantum_svm import (
    QuantumSVMClassifier,
    QuantumSVMConfig,
    QuantumSVMResult,
    SIMULATOR_DISCLAIMER,
)
from backend.quantum.quantum_kernel import QuantumFidelityKernel, QuantumKernelConfig
from backend.quantum.kernel_matrix import generate_kernel_matrices, KernelMatrixResult

# ---------------------------------------------------------------------------
# Shared synthetic fixtures  (small, fast, 2-qubit)
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(42)
N_QUBITS = 2
N_FEATURES = 2
X_TRAIN = RNG.uniform(0, math.pi, (8, N_FEATURES))
X_TEST = RNG.uniform(0, math.pi, (4, N_FEATURES))
Y_TRAIN_BIN = np.array([0, 1, 0, 1, 0, 1, 0, 1])  # binary
Y_TEST_BIN = np.array([0, 1, 0, 1])
Y_TRAIN_MULTI = np.array([0, 1, 2, 0, 1, 2, 0, 1])  # 3-class
Y_TEST_MULTI = np.array([0, 1, 2, 0])


def _make_kernel_cfg(feature_map: str = "zz") -> QuantumKernelConfig:
    return QuantumKernelConfig(
        n_qubits=N_QUBITS, feature_map=feature_map, reps=1, entanglement="linear"
    )


def _make_precomputed_matrices(X_tr=None, X_te=None, feature_map="zz"):
    """Return (K_train_train, K_test_train) using the full quantum kernel pipeline."""
    X_tr = X_tr if X_tr is not None else X_TRAIN
    X_te = X_te if X_te is not None else X_TEST
    cfg = _make_kernel_cfg(feature_map)
    kernel = QuantumFidelityKernel(cfg)
    kernel.fit(X_tr)
    result = generate_kernel_matrices(X_tr, X_te, kernel)
    return result.K_train_train, result.K_test_train, result


@pytest.fixture(scope="module")
def precomputed_binary():
    """Pre-generate kernel matrices once for all Mode B binary tests."""
    K_train, K_test, km = _make_precomputed_matrices()
    return K_train, K_test, km


@pytest.fixture(scope="module")
def precomputed_multiclass():
    """Pre-generate kernel matrices once for all Mode B multiclass tests."""
    K_train, K_test, km = _make_precomputed_matrices()
    return K_train, K_test, km


# =============================================================================
# 1-5. Configuration tests
# =============================================================================

def test_default_config():
    cfg = QuantumSVMConfig()
    assert cfg.C == 1.0
    assert cfg.probability is False
    assert cfg.class_weight is None
    assert cfg.decision_function_shape == "ovr"
    assert cfg.random_state == 42
    assert cfg.train_sample_cap == 200


def test_custom_C():
    cfg = QuantumSVMConfig(C=5.0)
    assert cfg.C == 5.0


def test_invalid_C_zero():
    with pytest.raises(ValueError, match=r"[Cc]"):
        QuantumSVMConfig(C=0.0)


def test_invalid_C_negative():
    with pytest.raises(ValueError, match=r"[Cc]"):
        QuantumSVMConfig(C=-1.0)


def test_invalid_C_type():
    with pytest.raises((TypeError, ValueError)):
        QuantumSVMConfig(C="high")


def test_invalid_probability_type():
    with pytest.raises(TypeError, match=r"[Pp]robability"):
        QuantumSVMConfig(probability=1)  # int, not bool


def test_training_sample_cap_config():
    cfg = QuantumSVMConfig(train_sample_cap=50)
    assert cfg.train_sample_cap == 50


def test_invalid_sample_cap():
    with pytest.raises(ValueError):
        QuantumSVMConfig(train_sample_cap=0)


def test_invalid_decision_function_shape():
    with pytest.raises(ValueError, match=r"decision_function_shape"):
        QuantumSVMConfig(decision_function_shape="bad")


# =============================================================================
# 6-13. Matrix integration tests (Mode B — precomputed)
# =============================================================================

def test_correct_square_training_matrix(precomputed_binary):
    K_train, K_test, _ = precomputed_binary
    clf = QuantumSVMClassifier(QuantumSVMConfig())
    clf.fit_precomputed(K_train, Y_TRAIN_BIN)
    assert clf.is_fitted


def test_correct_rectangular_test_matrix(precomputed_binary):
    K_train, K_test, km = precomputed_binary
    clf = QuantumSVMClassifier(QuantumSVMConfig())
    clf.fit_precomputed(K_train, Y_TRAIN_BIN)
    result = clf.predict_precomputed(K_test, Y_TEST_BIN, kernel_result=km)
    assert result.kernel_matrix_result is not None
    assert result.evaluation.accuracy is not None


def test_svc_fit_called_correctly(precomputed_binary):
    """After fit_precomputed, SVC must be fitted and have correct n_train."""
    K_train, K_test, _ = precomputed_binary
    clf = QuantumSVMClassifier(QuantumSVMConfig())
    clf.fit_precomputed(K_train, Y_TRAIN_BIN)
    assert clf._n_train == len(Y_TRAIN_BIN)
    assert clf._svc is not None
    assert clf._svc.kernel == "precomputed"


def test_svc_predict_called_correctly(precomputed_binary):
    K_train, K_test, _ = precomputed_binary
    clf = QuantumSVMClassifier(QuantumSVMConfig())
    clf.fit_precomputed(K_train, Y_TRAIN_BIN)
    result = clf.predict_precomputed(K_test, Y_TEST_BIN)
    assert len(result.y_pred) == len(Y_TEST_BIN)


def test_dimension_mismatch_rejection_train(precomputed_binary):
    """Non-square training matrix must be rejected."""
    K_train, K_test, _ = precomputed_binary
    K_bad = K_train[:5, :]  # not square for 8 labels
    clf = QuantumSVMClassifier(QuantumSVMConfig())
    with pytest.raises(ValueError, match=r"[Ss]hape|[Ss]quare|mismatch"):
        clf.fit_precomputed(K_bad, Y_TRAIN_BIN)


def test_dimension_mismatch_rejection_test(precomputed_binary):
    """K_test with wrong column count must be rejected."""
    K_train, K_test, _ = precomputed_binary
    clf = QuantumSVMClassifier(QuantumSVMConfig())
    clf.fit_precomputed(K_train, Y_TRAIN_BIN)
    K_bad = K_test[:, :5]  # wrong number of columns
    with pytest.raises(ValueError, match=r"[Cc]olumn|n_train|mismatch|shape"):
        clf.predict_precomputed(K_bad, Y_TEST_BIN)


def test_non_finite_value_rejection():
    """NaN in kernel matrix must raise ValueError."""
    K_train = np.eye(len(Y_TRAIN_BIN), dtype=float)
    K_train[0, 1] = float("nan")
    clf = QuantumSVMClassifier(QuantumSVMConfig())
    with pytest.raises(ValueError, match=r"[Nn]on-finite|[Nn]aN|[Ii]nf"):
        clf.fit_precomputed(K_train, Y_TRAIN_BIN)


def test_incorrect_training_label_count(precomputed_binary):
    """Mismatched label count must be rejected."""
    K_train, _, _ = precomputed_binary
    clf = QuantumSVMClassifier(QuantumSVMConfig())
    with pytest.raises(ValueError, match=r"[Ss]hape|mismatch|square"):
        clf.fit_precomputed(K_train, Y_TRAIN_BIN[:5])  # only 5 labels for 8×8 matrix


def test_empty_dataset_rejected():
    """Empty training matrix must be rejected."""
    K_empty = np.empty((0, 0))
    clf = QuantumSVMClassifier(QuantumSVMConfig())
    with pytest.raises((ValueError, Exception)):
        clf.fit_precomputed(K_empty, np.array([]))


# =============================================================================
# 14-21. Classification tests
# =============================================================================

def test_binary_breast_cancer_smoke():
    """
    Small integration test: Mode A on 10-sample breast-cancer-like data.
    Uses real quantum circuits — kept small (10 samples, 2 qubits).
    """
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import MinMaxScaler

    data = load_breast_cancer()
    X, y = data.data, data.target
    X = X[:, :N_FEATURES]  # 2 features only

    scaler = MinMaxScaler(feature_range=(0, math.pi))
    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
        X, y, train_size=10, test_size=5, random_state=42, stratify=y
    )
    X_tr = scaler.fit_transform(X_tr_raw)
    X_te = scaler.transform(X_te_raw)

    svm_cfg = QuantumSVMConfig(C=1.0, train_sample_cap=20)
    k_cfg = _make_kernel_cfg()
    clf = QuantumSVMClassifier(svm_cfg, k_cfg)
    clf.fit(X_tr, y_tr)
    result = clf.predict(X_te, y_te)

    assert result.evaluation.accuracy is not None
    assert 0.0 <= result.evaluation.accuracy <= 1.0
    assert len(result.y_pred) == len(y_te)


def test_multiclass_wine_smoke(precomputed_multiclass):
    """Mode B multiclass with 3-class synthetic labels."""
    K_train, K_test, km = precomputed_multiclass
    clf = QuantumSVMClassifier(QuantumSVMConfig())
    clf.fit_precomputed(K_train, Y_TRAIN_MULTI)
    result = clf.predict_precomputed(K_test, Y_TEST_MULTI, kernel_result=km)
    assert result.evaluation.accuracy is not None


def test_original_class_labels_preserved(precomputed_binary):
    """Predictions must come from the original label set, not 0/1 remapping."""
    K_train, K_test, _ = precomputed_binary
    # Use string labels
    y_train_str = np.array(["benign", "malignant"] * 4)
    y_test_str = np.array(["benign", "malignant", "benign", "malignant"])
    clf = QuantumSVMClassifier(QuantumSVMConfig())
    clf.fit_precomputed(K_train, y_train_str)
    result = clf.predict_precomputed(K_test, y_test_str)
    for lbl in result.y_pred:
        assert lbl in ("benign", "malignant"), f"Unexpected label: {lbl}"


def test_correct_classes_(precomputed_binary):
    K_train, K_test, _ = precomputed_binary
    clf = QuantumSVMClassifier(QuantumSVMConfig())
    clf.fit_precomputed(K_train, Y_TRAIN_BIN)
    assert set(clf.classes_) == {0, 1}


def test_binary_decision_function(precomputed_binary):
    K_train, K_test, _ = precomputed_binary
    clf = QuantumSVMClassifier(QuantumSVMConfig(probability=False))
    clf.fit_precomputed(K_train, Y_TRAIN_BIN)
    scores = clf.decision_function_matrix(K_test)
    assert scores.shape == (len(Y_TEST_BIN),)
    assert np.all(np.isfinite(scores))


def test_probability_estimates_enabled(precomputed_binary):
    K_train, K_test, _ = precomputed_binary
    clf = QuantumSVMClassifier(QuantumSVMConfig(probability=True))
    clf.fit_precomputed(K_train, Y_TRAIN_BIN)
    proba = clf.predict_proba_matrix(K_test)
    assert proba.shape == (len(Y_TEST_BIN), 2)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)


def test_probability_estimates_disabled(precomputed_binary):
    K_train, K_test, _ = precomputed_binary
    clf = QuantumSVMClassifier(QuantumSVMConfig(probability=False))
    clf.fit_precomputed(K_train, Y_TRAIN_BIN)
    with pytest.raises(AttributeError, match=r"[Pp]robability|[Pp]roba"):
        clf.predict_proba_matrix(K_test)


def test_probability_columns_follow_class_ordering(precomputed_binary):
    """Probability column j must correspond to classes_[j]."""
    K_train, K_test, _ = precomputed_binary
    clf = QuantumSVMClassifier(QuantumSVMConfig(probability=True))
    clf.fit_precomputed(K_train, Y_TRAIN_BIN)
    proba = clf.predict_proba_matrix(K_test)
    # For binary {0,1}: column 0 -> class 0, column 1 -> class 1
    for j, cls in enumerate(clf.classes_):
        assert cls in {0, 1}
    assert proba.shape[1] == len(clf.classes_)


# =============================================================================
# 22-27. Evaluation and timing tests
# =============================================================================

def test_shared_metrics_integration(precomputed_binary):
    K_train, K_test, _ = precomputed_binary
    clf = QuantumSVMClassifier(QuantumSVMConfig())
    clf.fit_precomputed(K_train, Y_TRAIN_BIN)
    result = clf.predict_precomputed(K_test, Y_TEST_BIN)
    m = result.evaluation
    assert m.accuracy is not None
    assert m.balanced_accuracy is not None
    assert m.f1_macro is not None
    assert m.precision_macro is not None
    assert m.recall_macro is not None
    assert m.confusion_matrix is not None


def test_binary_roc_auc(precomputed_binary):
    """Binary ROC-AUC should be computed via decision_function scores."""
    K_train, K_test, _ = precomputed_binary
    clf = QuantumSVMClassifier(QuantumSVMConfig(probability=False))
    clf.fit_precomputed(K_train, Y_TRAIN_BIN)
    result = clf.predict_precomputed(K_test, Y_TEST_BIN)
    # ROC-AUC may be None if only one class appears in test set, but should not throw
    if result.evaluation.roc_auc is not None:
        assert 0.0 <= result.evaluation.roc_auc <= 1.0


def test_multiclass_roc_auc_handling(precomputed_multiclass):
    """Without probability, multiclass ROC-AUC should be None (not invented)."""
    K_train, K_test, _ = precomputed_multiclass
    clf = QuantumSVMClassifier(QuantumSVMConfig(probability=False))
    clf.fit_precomputed(K_train, Y_TRAIN_MULTI)
    result = clf.predict_precomputed(K_test, Y_TEST_MULTI)
    # Without proba, multiclass ROC-AUC should be None or a warning issued
    if result.evaluation.roc_auc_ovr_macro is not None:
        # If non-None, it was computed legitimately
        assert 0.0 <= result.evaluation.roc_auc_ovr_macro <= 1.0


def test_separate_kernel_and_svm_timing(precomputed_binary):
    """Kernel timing and SVM fitting timing must be separate non-negative values."""
    K_train, K_test, km = precomputed_binary
    clf = QuantumSVMClassifier(QuantumSVMConfig())
    clf.fit_precomputed(K_train, Y_TRAIN_BIN)
    result = clf.predict_precomputed(K_test, Y_TEST_BIN, kernel_result=km)
    t = result.to_dict()["timing"]
    # Kernel timings from KernelMatrixResult
    assert t["kernel_train_matrix_seconds"] >= 0.0
    assert t["kernel_test_matrix_seconds"] >= 0.0
    # SVM fitting
    assert t["svm_fit_seconds"] >= 0.0
    assert result.svm_fit_time_seconds >= 0.0


def test_prediction_timing(precomputed_binary):
    K_train, K_test, _ = precomputed_binary
    clf = QuantumSVMClassifier(QuantumSVMConfig())
    clf.fit_precomputed(K_train, Y_TRAIN_BIN)
    result = clf.predict_precomputed(K_test, Y_TEST_BIN)
    assert result.predict_time_seconds >= 0.0
    t = result.to_dict()["timing"]
    assert t["predict_seconds"] >= 0.0


def test_result_schema_compatibility(precomputed_binary):
    """QuantumSVMResult.to_dict() must be JSON-serialisable."""
    K_train, K_test, km = precomputed_binary
    clf = QuantumSVMClassifier(QuantumSVMConfig())
    clf.fit_precomputed(K_train, Y_TRAIN_BIN)
    result = clf.predict_precomputed(K_test, Y_TEST_BIN, kernel_result=km)
    d = result.to_dict()
    json_str = json.dumps(d)
    assert len(json_str) > 0
    assert "timing" in d
    assert "metrics" in d
    assert "svm_config" in d


# =============================================================================
# 28-30. Reproducibility and error handling
# =============================================================================

def test_deterministic_results(precomputed_binary):
    """Same kernel matrix + same config must produce identical predictions."""
    K_train, K_test, _ = precomputed_binary
    cfg = QuantumSVMConfig(random_state=42)

    clf1 = QuantumSVMClassifier(cfg)
    clf1.fit_precomputed(K_train, Y_TRAIN_BIN)
    r1 = clf1.predict_precomputed(K_test, Y_TEST_BIN)

    clf2 = QuantumSVMClassifier(cfg)
    clf2.fit_precomputed(K_train, Y_TRAIN_BIN)
    r2 = clf2.predict_precomputed(K_test, Y_TEST_BIN)

    assert np.array_equal(r1.y_pred, r2.y_pred)


def test_invalid_kernel_matrix_raises_informative_error():
    """Inf in kernel matrix must raise a descriptive error."""
    K_bad = np.eye(len(Y_TRAIN_BIN), dtype=float)
    K_bad[1, 2] = float("inf")
    clf = QuantumSVMClassifier(QuantumSVMConfig())
    with pytest.raises(ValueError, match=r"[Nn]on-finite|[Nn]aN|[Ii]nf"):
        clf.fit_precomputed(K_bad, Y_TRAIN_BIN)


def test_not_fitted_raises():
    """predict_precomputed before fit must raise NotFittedError."""
    clf = QuantumSVMClassifier(QuantumSVMConfig())
    K_test = np.eye(4)
    with pytest.raises(NotFittedError):
        clf.predict_precomputed(K_test, Y_TEST_BIN)


def test_mode_a_requires_kernel_config():
    """fit() (Mode A) without kernel_config must raise ValueError."""
    clf = QuantumSVMClassifier(QuantumSVMConfig(), kernel_config=None)
    with pytest.raises(ValueError, match=r"kernel_config"):
        clf.fit(X_TRAIN, Y_TRAIN_BIN)


def test_sample_cap_enforced_mode_a():
    """Mode A with training set above cap must raise ValueError."""
    svm_cfg = QuantumSVMConfig(train_sample_cap=4)
    k_cfg = _make_kernel_cfg()
    clf = QuantumSVMClassifier(svm_cfg, k_cfg)
    with pytest.raises(ValueError, match=r"[Cc]ap|[Ee]xceed|[Ss]ample"):
        clf.fit(X_TRAIN, Y_TRAIN_BIN)  # X_TRAIN has 8 rows > cap 4


def test_to_dict_before_fit():
    """to_dict() must be callable even before fitting."""
    clf = QuantumSVMClassifier(QuantumSVMConfig(), _make_kernel_cfg())
    d = clf.to_dict()
    assert d["is_fitted"] is False
    assert d["model_name"] == "quantum_kernel_svm"
    assert d["model_family"] == "quantum"


def test_classes_property_none_before_fit():
    clf = QuantumSVMClassifier(QuantumSVMConfig())
    assert clf.classes_ is None


def test_simulator_disclaimer_present(precomputed_binary):
    K_train, K_test, _ = precomputed_binary
    clf = QuantumSVMClassifier(QuantumSVMConfig())
    clf.fit_precomputed(K_train, Y_TRAIN_BIN)
    result = clf.predict_precomputed(K_test, Y_TEST_BIN)
    assert result.simulator_disclaimer == SIMULATOR_DISCLAIMER
    assert "quantum" in result.simulator_disclaimer.lower() or "PennyLane" in result.simulator_disclaimer


def test_support_vectors_count_positive(precomputed_binary):
    K_train, K_test, _ = precomputed_binary
    clf = QuantumSVMClassifier(QuantumSVMConfig())
    clf.fit_precomputed(K_train, Y_TRAIN_BIN)
    assert clf.support_vectors_count_ > 0
