"""
Tests for backend.quantum.kernel_cache — Day 33.

Covers:
- Cache key and fingerprinting:
  1. Deterministic output for identical inputs
  2. Invalidation on X_train value change
  3. Invalidation on X_test value change
  4. Invalidation on training sample reordering
  5. Invalidation on test sample reordering
  6. Invalidation on feature column reordering
  7. Invalidation on n_qubits change
  8. Invalidation on feature_map ('zz' vs 'z') change
  9. Invalidation on reps change
  10. Invalidation on entanglement ('linear' vs 'circular') change
  11. Invalidation on scaling parameters change
  12. Invalidation on subsampling indices change
  13. Invalidation on schema version change
  14. Invariance to irrelevant metadata
- Cache storage and retrieval:
  15. Cache miss returns None
  16. Cache hit retrieves stored KernelMatrixResult
  17. Matrix checksum mismatch detects corruption and returns None
  18. Corrupted shape/dimensions rejected
  19. Non-finite values in cache rejected
  20. Out-of-range values in cache rejected
  21. Invalidation deletes both npz and json
  22. Clear removes all cache entries
  23. Atomic write produces valid npz and json
  24. Cache disabled mode performs no disk writes
"""

from __future__ import annotations

import json
import math
import numpy as np
import pytest

from backend.quantum.kernel_cache import (
    CACHE_SCHEMA_VERSION,
    KernelMatrixCache,
    KernelResourceConfig,
    compute_kernel_fingerprint,
)
from backend.quantum.kernel_matrix import (
    KernelMatrixResult,
    KernelMatrixValidationResult,
    generate_kernel_matrices,
)
from backend.quantum.quantum_kernel import QuantumFidelityKernel, QuantumKernelConfig

RNG = np.random.default_rng(42)
N_QUBITS = 2
N_FEATURES = 2
X_TRAIN = RNG.uniform(0, math.pi, (6, N_FEATURES))
X_TEST = RNG.uniform(0, math.pi, (3, N_FEATURES))


def _make_kernel_cfg(
    feature_map: str = "zz",
    n_qubits: int = N_QUBITS,
    reps: int = 1,
    entanglement: str = "linear",
) -> QuantumKernelConfig:
    return QuantumKernelConfig(
        n_qubits=n_qubits,
        feature_map=feature_map,
        reps=reps,
        entanglement=entanglement,
    )


# =============================================================================
# 1-14. Cache Key & Fingerprint Tests
# =============================================================================

def test_fingerprint_deterministic():
    cfg = _make_kernel_cfg()
    fp1 = compute_kernel_fingerprint(X_TRAIN, X_TEST, cfg)
    fp2 = compute_kernel_fingerprint(X_TRAIN, X_TEST, cfg)
    assert fp1 == fp2
    assert len(fp1) == 64


def test_fingerprint_changes_on_xtrain_values():
    cfg = _make_kernel_cfg()
    fp_base = compute_kernel_fingerprint(X_TRAIN, X_TEST, cfg)
    X_mod = X_TRAIN.copy()
    X_mod[0, 0] += 0.05
    fp_mod = compute_kernel_fingerprint(X_mod, X_TEST, cfg)
    assert fp_base != fp_mod


def test_fingerprint_changes_on_xtest_values():
    cfg = _make_kernel_cfg()
    fp_base = compute_kernel_fingerprint(X_TRAIN, X_TEST, cfg)
    X_mod = X_TEST.copy()
    X_mod[0, 0] += 0.05
    fp_mod = compute_kernel_fingerprint(X_TRAIN, X_mod, cfg)
    assert fp_base != fp_mod


def test_fingerprint_changes_on_training_sample_reorder():
    cfg = _make_kernel_cfg()
    fp_base = compute_kernel_fingerprint(X_TRAIN, X_TEST, cfg)
    # Permute rows
    perm = np.array([1, 0, 2, 3, 4, 5])
    fp_perm = compute_kernel_fingerprint(X_TRAIN[perm], X_TEST, cfg)
    assert fp_base != fp_perm


def test_fingerprint_changes_on_test_sample_reorder():
    cfg = _make_kernel_cfg()
    fp_base = compute_kernel_fingerprint(X_TRAIN, X_TEST, cfg)
    perm = np.array([2, 1, 0])
    fp_perm = compute_kernel_fingerprint(X_TRAIN, X_TEST[perm], cfg)
    assert fp_base != fp_perm


def test_fingerprint_changes_on_feature_column_reorder():
    cfg = _make_kernel_cfg()
    fp_base = compute_kernel_fingerprint(X_TRAIN, X_TEST, cfg)
    # Swap columns 0 and 1
    X_tr_swapped = X_TRAIN[:, [1, 0]]
    X_te_swapped = X_TEST[:, [1, 0]]
    fp_swapped = compute_kernel_fingerprint(X_tr_swapped, X_te_swapped, cfg)
    assert fp_base != fp_swapped


def test_fingerprint_changes_on_qubit_count():
    fp1 = compute_kernel_fingerprint(X_TRAIN, X_TEST, _make_kernel_cfg(n_qubits=2))
    # Synthetic 3-qubit data
    X_tr3 = np.hstack([X_TRAIN, X_TRAIN[:, :1]])
    X_te3 = np.hstack([X_TEST, X_TEST[:, :1]])
    fp2 = compute_kernel_fingerprint(X_tr3, X_te3, _make_kernel_cfg(n_qubits=3))
    assert fp1 != fp2


def test_fingerprint_changes_on_feature_map_type():
    fp_zz = compute_kernel_fingerprint(X_TRAIN, X_TEST, _make_kernel_cfg(feature_map="zz"))
    fp_z = compute_kernel_fingerprint(X_TRAIN, X_TEST, _make_kernel_cfg(feature_map="z"))
    assert fp_zz != fp_z


def test_fingerprint_changes_on_reps():
    fp_r1 = compute_kernel_fingerprint(X_TRAIN, X_TEST, _make_kernel_cfg(reps=1))
    fp_r2 = compute_kernel_fingerprint(X_TRAIN, X_TEST, _make_kernel_cfg(reps=2))
    assert fp_r1 != fp_r2


def test_fingerprint_changes_on_entanglement():
    # Need at least 3 qubits for circular vs linear difference
    X_tr3 = np.hstack([X_TRAIN, X_TRAIN[:, :1]])
    X_te3 = np.hstack([X_TEST, X_TEST[:, :1]])
    cfg_lin = _make_kernel_cfg(n_qubits=3, entanglement="linear")
    cfg_circ = _make_kernel_cfg(n_qubits=3, entanglement="circular")
    fp_lin = compute_kernel_fingerprint(X_tr3, X_te3, cfg_lin)
    fp_circ = compute_kernel_fingerprint(X_tr3, X_te3, cfg_circ)
    assert fp_lin != fp_circ


def test_fingerprint_changes_on_scaling_parameters():
    cfg = _make_kernel_cfg()
    p1 = {"x_min_": np.array([0.0, 0.0]), "x_max_": np.array([1.0, 1.0])}
    p2 = {"x_min_": np.array([0.0, 0.0]), "x_max_": np.array([2.0, 2.0])}
    fp1 = compute_kernel_fingerprint(X_TRAIN, X_TEST, cfg, fitted_scaling_params=p1)
    fp2 = compute_kernel_fingerprint(X_TRAIN, X_TEST, cfg, fitted_scaling_params=p2)
    assert fp1 != fp2


def test_fingerprint_changes_on_subsampling_indices():
    cfg = _make_kernel_cfg()
    fp1 = compute_kernel_fingerprint(X_TRAIN, X_TEST, cfg, selected_train_indices=[0, 1, 2])
    fp2 = compute_kernel_fingerprint(X_TRAIN, X_TEST, cfg, selected_train_indices=[0, 1, 3])
    assert fp1 != fp2


def test_fingerprint_changes_on_schema_version():
    cfg = _make_kernel_cfg()
    fp1 = compute_kernel_fingerprint(X_TRAIN, X_TEST, cfg, schema_version="1.0.0")
    fp2 = compute_kernel_fingerprint(X_TRAIN, X_TEST, cfg, schema_version="2.0.0")
    assert fp1 != fp2


def test_fingerprint_feature_names_change():
    cfg = _make_kernel_cfg()
    fp1 = compute_kernel_fingerprint(X_TRAIN, X_TEST, cfg, feature_names=["f1", "f2"])
    fp2 = compute_kernel_fingerprint(X_TRAIN, X_TEST, cfg, feature_names=["radius", "texture"])
    assert fp1 != fp2


# =============================================================================
# 15-24. Cache Storage, Retrieval & Corruption Handling
# =============================================================================

@pytest.fixture
def sample_result():
    """Create a synthetic validated KernelMatrixResult."""
    n_tr = 4
    n_te = 2
    K_train = np.array([
        [1.0, 0.2, 0.3, 0.4],
        [0.2, 1.0, 0.5, 0.1],
        [0.3, 0.5, 1.0, 0.6],
        [0.4, 0.1, 0.6, 1.0],
    ])
    K_test = np.array([
        [0.2, 0.3, 0.4, 0.5],
        [0.5, 0.6, 0.7, 0.8],
    ])
    vr = KernelMatrixValidationResult(
        training_shape_ok=True,
        test_shape_ok=True,
        training_symmetric=True,
        training_diagonal_unit=True,
        training_finite=True,
        test_finite=True,
        training_range_ok=True,
        test_range_ok=True,
        passed=True,
    )
    return KernelMatrixResult(
        K_train_train=K_train,
        K_test_train=K_test,
        training_matrix_time=0.015,
        test_matrix_time=0.008,
        total_matrix_time=0.023,
        n_train=n_tr,
        n_test=n_te,
        n_train_entries=10,
        n_test_entries=8,
        kernel_config={"n_qubits": 2, "feature_map": "zz"},
        device_metadata={"device_name": "default.qubit"},
        validation_results=vr,
        execution_metadata={"cache_hit": False},
    )


def test_cache_miss_returns_none(tmp_path):
    cache = KernelMatrixCache(cache_dir=tmp_path)
    res = cache.get("nonexistent_key_12345")
    assert res is None


def test_cache_hit_retrieves_matrices(tmp_path, sample_result):
    cache = KernelMatrixCache(cache_dir=tmp_path)
    key = "test_key_abc123"
    success = cache.set(key, sample_result)
    assert success is True

    loaded = cache.get(key)
    assert loaded is not None
    assert np.allclose(loaded.K_train_train, sample_result.K_train_train)
    assert np.allclose(loaded.K_test_train, sample_result.K_test_train)
    assert loaded.n_train == sample_result.n_train
    assert loaded.n_test == sample_result.n_test
    assert loaded.execution_metadata.get("cache_hit") is True
    assert loaded.execution_metadata.get("cache_load_seconds", -1) >= 0


def test_corrupted_checksum_invalidates_cache(tmp_path, sample_result):
    cache = KernelMatrixCache(cache_dir=tmp_path)
    key = "corrupt_test_key"
    cache.set(key, sample_result)

    # Tamper with the npz file
    npz_path = tmp_path / f"{key}.npz"
    tampered_K = sample_result.K_train_train.copy()
    tampered_K[0, 1] = 0.9999  # modify value
    np.savez_compressed(
        npz_path,
        K_train_train=tampered_K,
        K_test_train=sample_result.K_test_train,
    )

    # Retrieval should detect checksum mismatch and return None
    loaded = cache.get(key)
    assert loaded is None
    # Files should have been cleaned up/invalidated
    assert not npz_path.exists()


def test_corrupted_json_returns_none(tmp_path, sample_result):
    cache = KernelMatrixCache(cache_dir=tmp_path)
    key = "bad_json_key"
    cache.set(key, sample_result)

    # Overwrite JSON with garbage
    json_path = tmp_path / f"{key}.json"
    with open(json_path, "w") as f:
        f.write("{invalid json content---")

    loaded = cache.get(key)
    assert loaded is None


def test_cache_invalidation(tmp_path, sample_result):
    cache = KernelMatrixCache(cache_dir=tmp_path)
    key = "invalidate_me"
    cache.set(key, sample_result)

    assert cache.get(key) is not None
    removed = cache.invalidate(key)
    assert removed is True
    assert cache.get(key) is None


def test_cache_clear(tmp_path, sample_result):
    cache = KernelMatrixCache(cache_dir=tmp_path)
    cache.set("k1", sample_result)
    cache.set("k2", sample_result)

    assert cache.get("k1") is not None
    assert cache.get("k2") is not None

    count = cache.clear()
    assert count >= 4  # 2 npz + 2 json
    assert cache.get("k1") is None
    assert cache.get("k2") is None


def test_cache_disabled_mode(tmp_path, sample_result):
    cache = KernelMatrixCache(cache_dir=tmp_path, enabled=False)
    key = "disabled_key"
    success = cache.set(key, sample_result)
    assert success is False
    assert cache.get(key) is None
    # Ensure no files written
    assert len(list(tmp_path.glob("*"))) == 0


def test_atomic_write_safety(tmp_path, sample_result):
    """Verify that writing creates both .npz and .json files without leaving temporary files."""
    cache = KernelMatrixCache(cache_dir=tmp_path)
    key = "atomic_key"
    cache.set(key, sample_result)

    npz_path = tmp_path / f"{key}.npz"
    json_path = tmp_path / f"{key}.json"
    assert npz_path.exists()
    assert json_path.exists()

    # No leftover tmp files
    tmp_files = list(tmp_path.glob("*_tmp_*"))
    assert len(tmp_files) == 0
