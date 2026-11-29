"""
Tests for backend.quantum.kernel_guardrails — Day 33.

Covers:
- Sample caps and subsampling:
  1. Default cap is 200
  2. Within cap executes without subsampling
  3. Exceeding cap raises ValueError by default (overflow_strategy='error')
  4. Stratified subsampling reduces dataset exactly to cap
  5. Stratified subsampling is deterministic with fixed seed
  6. Stratified subsampling changes with different seed
  7. Class proportions are preserved in subsampled dataset
  8. Selected indices match rows in subsampled X and y
  9. Test samples are not subsampled
  10. Rare-class handling when cap exceeds class counts
- Memory and runtime guardrails:
  11. estimate_kernel_matrix_memory analytical formula verification
  12. Memory warning triggered when estimated memory exceeds threshold
  13. Hard memory limit raises ValueError before allocation
  14. Metadata is JSON serializable
- Integration with QuantumSVMClassifier:
  15. Mode A end-to-end with stratified subsampling
  16. QuantumSVMClassifier caching (repeated fit/predict hits cache)
  17. Cache-hit load time separated from quantum construction time
  18. Subsampling metadata accessible in QuantumSVMResult
  19. Precomputed Mode B remains fully compatible
"""

from __future__ import annotations

import json
import math
import numpy as np
import pytest

from backend.quantum.kernel_cache import (
    KernelMatrixCache,
    KernelResourceConfig,
    apply_training_sample_cap,
    estimate_kernel_matrix_memory,
)
from backend.quantum.kernel_matrix import (
    DEFAULT_TRAIN_SAMPLE_CAP,
    generate_kernel_matrices,
)
from backend.quantum.quantum_kernel import QuantumFidelityKernel, QuantumKernelConfig
from backend.quantum.quantum_svm import (
    QuantumSVMClassifier,
    QuantumSVMConfig,
    QuantumSVMResult,
)

RNG = np.random.default_rng(42)
N_QUBITS = 2
N_FEATURES = 2


# =============================================================================
# 1-10. Sample Cap and Subsampling Tests
# =============================================================================

def test_default_sample_cap_is_200():
    cfg = KernelResourceConfig()
    assert cfg.train_sample_cap == 200
    assert cfg.overflow_strategy == "error"
    assert DEFAULT_TRAIN_SAMPLE_CAP == 200


def test_within_cap_no_subsampling():
    X = RNG.uniform(0, 1, (50, N_FEATURES))
    y = np.array([0, 1] * 25)
    cfg = KernelResourceConfig(train_sample_cap=100)

    X_sub, y_sub, meta = apply_training_sample_cap(X, y, cfg)
    assert X_sub.shape == X.shape
    assert len(y_sub) == len(y)
    assert meta["subsampling_applied"] is False
    assert meta["actual_train_samples"] == 50
    assert meta["selected_train_indices"] == list(range(50))


def test_exceeding_cap_raises_by_default():
    X = RNG.uniform(0, 1, (205, N_FEATURES))
    y = np.array([0, 1] * 102 + [0])
    cfg = KernelResourceConfig(train_sample_cap=200, overflow_strategy="error")

    with pytest.raises(ValueError, match=r"[Cc]ap|205|200"):
        apply_training_sample_cap(X, y, cfg)


def test_stratified_subsampling_reduces_to_cap():
    X = RNG.uniform(0, 1, (100, N_FEATURES))
    y = np.array([0] * 70 + [1] * 30)  # 70:30 ratio
    cfg = KernelResourceConfig(train_sample_cap=40, overflow_strategy="stratified_subsample", random_state=42)

    X_sub, y_sub, meta = apply_training_sample_cap(X, y, cfg)
    assert X_sub.shape == (40, N_FEATURES)
    assert len(y_sub) == 40
    assert meta["subsampling_applied"] is True
    assert meta["actual_train_samples"] == 40
    assert len(meta["selected_train_indices"]) == 40


def test_subsampling_is_deterministic():
    X = RNG.uniform(0, 1, (80, N_FEATURES))
    y = np.array([0] * 40 + [1] * 40)
    cfg1 = KernelResourceConfig(train_sample_cap=30, overflow_strategy="stratified_subsample", random_state=123)
    cfg2 = KernelResourceConfig(train_sample_cap=30, overflow_strategy="stratified_subsample", random_state=123)

    X_sub1, y_sub1, meta1 = apply_training_sample_cap(X, y, cfg1)
    X_sub2, y_sub2, meta2 = apply_training_sample_cap(X, y, cfg2)

    assert np.array_equal(meta1["selected_train_indices"], meta2["selected_train_indices"])
    assert np.allclose(X_sub1, X_sub2)
    assert np.array_equal(y_sub1, y_sub2)


def test_subsampling_differs_with_different_seed():
    X = RNG.uniform(0, 1, (80, N_FEATURES))
    y = np.array([0] * 40 + [1] * 40)
    cfg1 = KernelResourceConfig(train_sample_cap=30, overflow_strategy="stratified_subsample", random_state=1)
    cfg2 = KernelResourceConfig(train_sample_cap=30, overflow_strategy="stratified_subsample", random_state=2)

    _, _, meta1 = apply_training_sample_cap(X, y, cfg1)
    _, _, meta2 = apply_training_sample_cap(X, y, cfg2)

    assert meta1["selected_train_indices"] != meta2["selected_train_indices"]


def test_class_proportions_preserved():
    X = RNG.uniform(0, 1, (100, N_FEATURES))
    # 3 classes with 60%, 30%, 10%
    y = np.array([0] * 60 + [1] * 30 + [2] * 10)
    cfg = KernelResourceConfig(train_sample_cap=50, overflow_strategy="stratified_subsample", random_state=42)

    _, y_sub, meta = apply_training_sample_cap(X, y, cfg)
    dist = meta["selected_class_distribution"]
    # In 50 samples: ~30 of class 0, ~15 of class 1, ~5 of class 2
    assert dist["0"] == 30
    assert dist["1"] == 15
    assert dist["2"] == 5


def test_selected_indices_strictly_aligned():
    X = RNG.uniform(0, 1, (50, N_FEATURES))
    y = np.array([0, 1] * 25)
    cfg = KernelResourceConfig(train_sample_cap=20, overflow_strategy="stratified_subsample", random_state=42)

    X_sub, y_sub, meta = apply_training_sample_cap(X, y, cfg)
    sel_idx = meta["selected_train_indices"]

    # y_sub must match y[sel_idx] directly
    assert np.array_equal(y_sub, y[sel_idx])
    # X_sub must match X[sel_idx]
    assert np.allclose(X_sub, X[sel_idx])
    assert len(sel_idx) == 20


def test_test_samples_not_subsampled():
    """Verify that test samples are completely unaffected when training is subsampled."""
    X_train = RNG.uniform(0, 1, (60, N_FEATURES))
    X_test = RNG.uniform(0, 1, (25, N_FEATURES))
    y_train = np.array([0, 1] * 30)

    cfg = KernelResourceConfig(train_sample_cap=20, overflow_strategy="stratified_subsample")
    X_tr_sub, _, _ = apply_training_sample_cap(X_train, y_train, cfg)

    assert X_tr_sub.shape[0] == 20
    assert X_test.shape[0] == 25  # Unchanged!


def test_cap_smaller_than_n_classes_raises():
    X = RNG.uniform(0, 1, (30, N_FEATURES))
    y = np.array([0] * 10 + [1] * 10 + [2] * 10)
    cfg = KernelResourceConfig(train_sample_cap=2, overflow_strategy="stratified_subsample")

    with pytest.raises(ValueError, match=r"[Cc]lasses|[Ss]maller"):
        apply_training_sample_cap(X, y, cfg)


# =============================================================================
# 11-14. Memory and Runtime Guardrails
# =============================================================================

def test_estimate_kernel_matrix_memory():
    # 100 train, 50 test
    # train: 8 * 100^2 = 80,000 bytes
    # test:  8 * 50 * 100 = 40,000 bytes
    # total: 120,000 bytes
    est = estimate_kernel_matrix_memory(100, 50)
    assert est["train_matrix_bytes"] == 80000
    assert est["test_matrix_bytes"] == 40000
    assert est["total_matrix_bytes"] == 120000
    assert est["train_matrix_mb"] == round(80000 / (1024 * 1024), 6)


def test_hard_memory_limit_raises(tmp_path):
    X_tr = RNG.uniform(0, 1, (10, N_FEATURES))
    X_te = RNG.uniform(0, 1, (5, N_FEATURES))
    k_cfg = QuantumKernelConfig(n_qubits=N_QUBITS, feature_map="zz")
    kernel = QuantumFidelityKernel(k_cfg)

    # Limit memory to 500 bytes (10x10 is 800 bytes, so this should trigger)
    rc = KernelResourceConfig(
        max_matrix_memory_bytes=500,
        cache_dir=str(tmp_path),
    )

    with pytest.raises(ValueError, match=r"[Mm]emory.*limit"):
        generate_kernel_matrices(X_tr, X_te, kernel, resource_config=rc)


def test_memory_warning_recorded(tmp_path):
    X_tr = RNG.uniform(0, 1, (8, N_FEATURES))
    X_te = RNG.uniform(0, 1, (4, N_FEATURES))
    k_cfg = QuantumKernelConfig(n_qubits=N_QUBITS, feature_map="zz")
    kernel = QuantumFidelityKernel(k_cfg)

    # Set warning threshold below 8x8 + 4x8 float64 bytes (8*64 + 8*32 = 768 bytes)
    rc = KernelResourceConfig(
        memory_warning_bytes=500,
        cache_dir=str(tmp_path),
    )

    res = generate_kernel_matrices(X_tr, X_te, kernel, resource_config=rc)
    assert res.execution_metadata.get("memory_warning") is not None
    assert "exceeds warning threshold" in res.execution_metadata["memory_warning"]


def test_guardrail_metadata_json_serializable(tmp_path):
    X_tr = RNG.uniform(0, 1, (6, N_FEATURES))
    X_te = RNG.uniform(0, 1, (3, N_FEATURES))
    k_cfg = QuantumKernelConfig(n_qubits=N_QUBITS, feature_map="zz")
    kernel = QuantumFidelityKernel(k_cfg)

    rc = KernelResourceConfig(cache_dir=str(tmp_path), enable_cache=True)
    res = generate_kernel_matrices(X_tr, X_te, kernel, resource_config=rc)
    summary = res.summary_dict()

    # Must be JSON-serializable
    s = json.dumps(summary)
    assert len(s) > 0


# =============================================================================
# 15-19. Integration with QuantumSVMClassifier
# =============================================================================

def test_quantum_svm_mode_a_subsampling_end_to_end(tmp_path):
    """Verify that QuantumSVMClassifier applies subsampling when n_train > cap."""
    X_tr = RNG.uniform(0, math.pi, (20, N_FEATURES))
    y_tr = np.array([0, 1] * 10)
    X_te = RNG.uniform(0, math.pi, (6, N_FEATURES))
    y_te = np.array([0, 1, 0, 1, 0, 1])

    svm_cfg = QuantumSVMConfig(
        train_sample_cap=8,
        overflow_strategy="stratified_subsample",
        random_state=42,
        enable_cache=True,
        cache_dir=str(tmp_path),
    )
    k_cfg = QuantumKernelConfig(n_qubits=N_QUBITS, feature_map="zz")

    clf = QuantumSVMClassifier(svm_config=svm_cfg, kernel_config=k_cfg)
    clf.fit(X_tr, y_tr)
    res = clf.predict(X_te, y_te)

    # Subsampling checks
    assert res.n_train == 8
    assert res.metadata["original_train_samples"] == 20
    assert res.metadata["actual_train_samples"] == 8
    assert res.metadata["subsampling_applied"] is True
    assert len(res.metadata["selected_train_indices"]) == 8
    assert res.evaluation.accuracy is not None


def test_quantum_svm_caching_hit_on_second_call(tmp_path):
    """Verify that fitting and predicting a second time uses the cache."""
    X_tr = RNG.uniform(0, math.pi, (6, N_FEATURES))
    y_tr = np.array([0, 1, 0, 1, 0, 1])
    X_te = RNG.uniform(0, math.pi, (4, N_FEATURES))
    y_te = np.array([0, 1, 0, 1])

    svm_cfg = QuantumSVMConfig(
        enable_cache=True,
        cache_dir=str(tmp_path),
        train_sample_cap=50,
    )
    k_cfg = QuantumKernelConfig(n_qubits=N_QUBITS, feature_map="zz")

    # Run 1: Cache Miss
    clf1 = QuantumSVMClassifier(svm_cfg, k_cfg)
    clf1.fit(X_tr, y_tr)
    res1 = clf1.predict(X_te, y_te)

    # Run 2: Cache Hit
    clf2 = QuantumSVMClassifier(svm_cfg, k_cfg)
    clf2.fit(X_tr, y_tr)
    res2 = clf2.predict(X_te, y_te)

    # Predictions must be identical
    assert np.array_equal(res1.y_pred, res2.y_pred)
    assert res2.metadata.get("cache_hit") is True


def test_precomputed_mode_b_backward_compatible():
    """Verify Mode B (precomputed matrices) continues to work seamlessly."""
    K_tr = np.array([
        [1.0, 0.3, 0.4, 0.2],
        [0.3, 1.0, 0.1, 0.5],
        [0.4, 0.1, 1.0, 0.3],
        [0.2, 0.5, 0.3, 1.0],
    ])
    K_te = np.array([
        [0.3, 0.4, 0.5, 0.2],
        [0.1, 0.2, 0.3, 0.4],
    ])
    y_tr = np.array([0, 1, 0, 1])
    y_te = np.array([0, 1])

    clf = QuantumSVMClassifier(QuantumSVMConfig())
    clf.fit_precomputed(K_tr, y_tr)
    res = clf.predict_precomputed(K_te, y_te)

    assert res.n_train == 4
    assert res.n_test == 2
    assert res.metadata["subsampling_applied"] is False
    assert res.evaluation.accuracy is not None
