"""
backend/quantum/kernel_matrix.py
=================================
Quantum Kernel Matrix Generation for QML Benchmark Studio.

Generates training Gram matrices K_train_train and test-versus-training matrices
K_test_train using the QuantumFidelityKernel from Day 29/30.

Mathematical Definitions:
-------------------------
Training Gram Matrix:
    K_train_train[i, j] = |<phi(x_i) | phi(x_j)>|^2
    Shape: (n_train, n_train)
    Properties: symmetric, diagonal = 1, entries in [0, 1], positive semidefinite

Test-versus-Training Matrix:
    K_test_train[i, j] = |<phi(x_i^test) | phi(x_j^train)>|^2
    Shape: (n_test, n_train)
    Properties: entries in [0, 1], NOT symmetric in general

Key Design Decisions:
---------------------
- Leakage-safe: feature-map scaling is fitted on training data only.
- Symmetry exploitation: Gram matrix computed via statevector inner products
  (O(N) circuit evaluations, then O(N^2) classical inner products), avoiding
  O(N^2) separate circuit calls.
- Sample cap: default 200 training samples enforced (raises error on excess).
- Progress reporting: monotonic structured callbacks during matrix construction.
- No parallel execution: sequential evaluation matching existing PennyLane device.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from backend.quantum.quantum_kernel import QuantumFidelityKernel, QuantumKernelConfig

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_TRAIN_SAMPLE_CAP: int = 200
"""Maximum allowed training samples for quantum kernel computation."""

DEFAULT_SYMMETRY_ATOL: float = 1e-6
"""Absolute tolerance for symmetric training Gram matrix check."""

DEFAULT_DIAGONAL_ATOL: float = 1e-6
"""Absolute tolerance for unit-diagonal check."""

DEFAULT_RANGE_ATOL: float = 1e-6
"""Tolerance beyond [0, 1] accepted before raising a validation error."""


# ---------------------------------------------------------------------------
# Progress Reporting
# ---------------------------------------------------------------------------

@dataclass
class KernelMatrixProgress:
    """
    Structured progress object delivered to the optional progress callback.

    Attributes:
        stage: One of 'training' or 'test'.
        completed: Number of rows completed in the current stage.
        total: Total number of rows in the current stage.
        percentage: Completion percentage (0.0 – 100.0).
        elapsed_seconds: Wall-clock seconds since the stage started.
    """
    stage: str
    completed: int
    total: int
    percentage: float
    elapsed_seconds: float


ProgressCallback = Callable[[KernelMatrixProgress], None]


# ---------------------------------------------------------------------------
# Validation Result
# ---------------------------------------------------------------------------

@dataclass
class KernelMatrixValidationResult:
    """
    Structured result of numerical validation checks on generated kernel matrices.

    Attributes:
        training_shape_ok: Training matrix shape matches (n_train, n_train).
        test_shape_ok: Test matrix shape matches (n_test, n_train).
        training_symmetric: Training matrix is symmetric within tolerance.
        training_diagonal_unit: Training diagonal values are approximately 1.
        training_finite: Training matrix contains no NaN or Inf.
        test_finite: Test matrix contains no NaN or Inf.
        training_range_ok: Training matrix entries lie in [0, 1] ± tolerance.
        test_range_ok: Test matrix entries lie in [0, 1] ± tolerance.
        max_symmetry_error: Maximum |K - K.T| entry in training matrix.
        max_diagonal_error: Maximum |diag - 1| in training matrix.
        training_min: Minimum value in training matrix.
        training_max: Maximum value in training matrix.
        test_min: Minimum value in test matrix.
        test_max: Maximum value in test matrix.
        passed: True if all checks passed.
        failures: List of human-readable failure messages.
        atol_symmetry: Tolerance used for symmetry check.
        atol_diagonal: Tolerance used for diagonal check.
        atol_range: Tolerance used for range check.
    """
    training_shape_ok: bool = False
    test_shape_ok: bool = False
    training_symmetric: bool = False
    training_diagonal_unit: bool = False
    training_finite: bool = False
    test_finite: bool = False
    training_range_ok: bool = False
    test_range_ok: bool = False
    max_symmetry_error: float = float("nan")
    max_diagonal_error: float = float("nan")
    training_min: float = float("nan")
    training_max: float = float("nan")
    test_min: float = float("nan")
    test_max: float = float("nan")
    passed: bool = False
    failures: List[str] = field(default_factory=list)
    atol_symmetry: float = DEFAULT_SYMMETRY_ATOL
    atol_diagonal: float = DEFAULT_DIAGONAL_ATOL
    atol_range: float = DEFAULT_RANGE_ATOL

    def to_dict(self) -> Dict[str, Any]:
        """Return JSON-serializable summary (without large arrays)."""
        return {
            "training_shape_ok": self.training_shape_ok,
            "test_shape_ok": self.test_shape_ok,
            "training_symmetric": self.training_symmetric,
            "training_diagonal_unit": self.training_diagonal_unit,
            "training_finite": self.training_finite,
            "test_finite": self.test_finite,
            "training_range_ok": self.training_range_ok,
            "test_range_ok": self.test_range_ok,
            "max_symmetry_error": float(self.max_symmetry_error) if np.isfinite(self.max_symmetry_error) else None,
            "max_diagonal_error": float(self.max_diagonal_error) if np.isfinite(self.max_diagonal_error) else None,
            "training_min": float(self.training_min) if np.isfinite(self.training_min) else None,
            "training_max": float(self.training_max) if np.isfinite(self.training_max) else None,
            "test_min": float(self.test_min) if np.isfinite(self.test_min) else None,
            "test_max": float(self.test_max) if np.isfinite(self.test_max) else None,
            "passed": self.passed,
            "failures": self.failures,
            "atol_symmetry": self.atol_symmetry,
            "atol_diagonal": self.atol_diagonal,
            "atol_range": self.atol_range,
        }


# ---------------------------------------------------------------------------
# Kernel Matrix Result
# ---------------------------------------------------------------------------

@dataclass
class KernelMatrixResult:
    """
    Container for generated kernel matrices and all associated metadata.

    Attributes:
        K_train_train: Training Gram matrix, shape (n_train, n_train).
        K_test_train: Test-versus-training matrix, shape (n_test, n_train).
        training_matrix_time: Wall-clock seconds for training matrix construction.
        test_matrix_time: Wall-clock seconds for test matrix construction.
        total_matrix_time: Total wall-clock seconds (training + test).
        n_train: Number of training samples used.
        n_test: Number of test samples used.
        n_train_entries: Number of unique entries computed for training matrix.
        n_test_entries: Total entries computed for test matrix (n_test * n_train).
        kernel_config: Serializable kernel configuration dictionary.
        device_metadata: Device and feature-map metadata.
        validation_results: Numerical validation checks.
        execution_metadata: Timing and execution summary.
    """
    K_train_train: np.ndarray
    K_test_train: np.ndarray
    training_matrix_time: float
    test_matrix_time: float
    total_matrix_time: float
    n_train: int
    n_test: int
    n_train_entries: int
    n_test_entries: int
    kernel_config: Dict[str, Any]
    device_metadata: Dict[str, Any]
    validation_results: KernelMatrixValidationResult
    execution_metadata: Dict[str, Any]

    def summary_dict(self) -> Dict[str, Any]:
        """
        Return a JSON-serializable summary dictionary.
        Does NOT include large NumPy matrices.
        """
        return {
            "shapes": {
                "K_train_train": list(self.K_train_train.shape),
                "K_test_train": list(self.K_test_train.shape),
            },
            "n_train": self.n_train,
            "n_test": self.n_test,
            "n_train_entries": self.n_train_entries,
            "n_test_entries": self.n_test_entries,
            "timing": {
                "training_matrix_time_seconds": round(self.training_matrix_time, 6),
                "test_matrix_time_seconds": round(self.test_matrix_time, 6),
                "total_matrix_time_seconds": round(self.total_matrix_time, 6),
            },
            "kernel_config": self.kernel_config,
            "device_metadata": self.device_metadata,
            "validation": self.validation_results.to_dict(),
            "execution_metadata": self.execution_metadata,
        }


# ---------------------------------------------------------------------------
# Input Validation Helpers
# ---------------------------------------------------------------------------

def _coerce_to_array(X: Any, name: str) -> np.ndarray:
    """Convert DataFrame or array-like to a 2D float64 numpy array."""
    if isinstance(X, pd.DataFrame):
        return X.to_numpy(dtype=float)
    elif isinstance(X, np.ndarray):
        return X.astype(float)
    elif isinstance(X, (list, tuple)):
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            raise ValueError(
                f"{name} must be a 2D feature matrix, got 1D array of length {len(arr)}."
            )
        return arr
    else:
        raise TypeError(
            f"{name} must be a numpy array, pandas DataFrame, or list of lists. "
            f"Got {type(X).__name__}."
        )


def _validate_inputs(
    X_train: np.ndarray,
    X_test: np.ndarray,
    n_qubits: int,
    train_sample_cap: int,
) -> None:
    """Validate input arrays for shape, finiteness, dimension, and sample cap."""
    if X_train.ndim != 2:
        raise ValueError(f"X_train must be 2D, got shape {X_train.shape}.")
    if X_test.ndim != 2:
        raise ValueError(f"X_test must be 2D, got shape {X_test.shape}.")

    n_train, n_features_train = X_train.shape
    n_test, n_features_test = X_test.shape

    if n_train == 0:
        raise ValueError("X_train is empty (0 samples). Cannot compute kernel matrix.")
    if n_test == 0:
        raise ValueError("X_test is empty (0 samples). Cannot compute kernel matrix.")

    if n_features_train != n_qubits:
        raise ValueError(
            f"X_train has {n_features_train} features, but kernel expects {n_qubits} "
            f"(one per qubit). Adjust feature selection or kernel configuration."
        )
    if n_features_test != n_qubits:
        raise ValueError(
            f"X_test has {n_features_test} features, but kernel expects {n_qubits} "
            f"(one per qubit). Feature count must match between train and test."
        )
    if n_features_train != n_features_test:
        raise ValueError(
            f"X_train has {n_features_train} features but X_test has {n_features_test}. "
            "Train and test must have identical feature counts."
        )

    if not np.all(np.isfinite(X_train)):
        raise ValueError("X_train contains non-finite values (NaN or Inf).")
    if not np.all(np.isfinite(X_test)):
        raise ValueError("X_test contains non-finite values (NaN or Inf).")

    if n_train > train_sample_cap:
        raise ValueError(
            f"X_train has {n_train} samples, which exceeds the kernel training sample cap "
            f"of {train_sample_cap}. Quantum kernel computation scales as O(N^2). "
            f"Use stratified subsampling before calling generate_kernel_matrices(), "
            f"or set train_sample_cap explicitly to override (document the choice)."
        )


# ---------------------------------------------------------------------------
# Numerical Validation
# ---------------------------------------------------------------------------

def validate_kernel_matrices(
    K_train_train: np.ndarray,
    K_test_train: np.ndarray,
    n_train: int,
    n_test: int,
    atol_symmetry: float = DEFAULT_SYMMETRY_ATOL,
    atol_diagonal: float = DEFAULT_DIAGONAL_ATOL,
    atol_range: float = DEFAULT_RANGE_ATOL,
    raise_on_failure: bool = False,
) -> KernelMatrixValidationResult:
    """
    Validate generated kernel matrices against expected numerical properties.

    Checks performed:
      - Training shape: (n_train, n_train)
      - Test shape: (n_test, n_train)
      - Training matrix symmetry: |K - K.T| < atol_symmetry
      - Training diagonal approximately 1
      - Finite values in both matrices
      - Entry ranges approximately in [0, 1]

    Args:
        K_train_train: Training Gram matrix.
        K_test_train: Test-versus-training matrix.
        n_train: Expected number of training samples.
        n_test: Expected number of test samples.
        atol_symmetry: Tolerance for symmetry check.
        atol_diagonal: Tolerance for diagonal = 1 check.
        atol_range: Tolerance for [0, 1] range check.
        raise_on_failure: If True, raise ValueError on any check failure.

    Returns:
        KernelMatrixValidationResult with all check outcomes.
    """
    result = KernelMatrixValidationResult(
        atol_symmetry=atol_symmetry,
        atol_diagonal=atol_diagonal,
        atol_range=atol_range,
    )
    failures: List[str] = []

    # --- Shape checks ---
    expected_train_shape = (n_train, n_train)
    if K_train_train.shape == expected_train_shape:
        result.training_shape_ok = True
    else:
        failures.append(
            f"Training matrix shape {K_train_train.shape} != expected {expected_train_shape}."
        )

    expected_test_shape = (n_test, n_train)
    if K_test_train.shape == expected_test_shape:
        result.test_shape_ok = True
    else:
        failures.append(
            f"Test matrix shape {K_test_train.shape} != expected {expected_test_shape}."
        )

    # --- Finite checks ---
    if np.all(np.isfinite(K_train_train)):
        result.training_finite = True
    else:
        n_bad = np.sum(~np.isfinite(K_train_train))
        failures.append(f"Training matrix contains {n_bad} non-finite values (NaN or Inf).")

    if np.all(np.isfinite(K_test_train)):
        result.test_finite = True
    else:
        n_bad = np.sum(~np.isfinite(K_test_train))
        failures.append(f"Test matrix contains {n_bad} non-finite values (NaN or Inf).")

    # Only run further checks if matrices are finite
    if result.training_finite:
        # --- Symmetry ---
        sym_error = float(np.max(np.abs(K_train_train - K_train_train.T)))
        result.max_symmetry_error = sym_error
        if sym_error <= atol_symmetry:
            result.training_symmetric = True
        else:
            failures.append(
                f"Training matrix not symmetric: max |K - K.T| = {sym_error:.2e} > {atol_symmetry:.2e}."
            )

        # --- Diagonal ---
        diag = np.diag(K_train_train)
        diag_error = float(np.max(np.abs(diag - 1.0)))
        result.max_diagonal_error = diag_error
        if diag_error <= atol_diagonal:
            result.training_diagonal_unit = True
        else:
            failures.append(
                f"Training diagonal not unit: max |diag - 1| = {diag_error:.2e} > {atol_diagonal:.2e}."
            )

        # --- Range ---
        result.training_min = float(np.min(K_train_train))
        result.training_max = float(np.max(K_train_train))
        if result.training_min >= -atol_range and result.training_max <= 1.0 + atol_range:
            result.training_range_ok = True
        else:
            failures.append(
                f"Training matrix values out of [0, 1]: "
                f"min={result.training_min:.6f}, max={result.training_max:.6f}."
            )

    if result.test_finite:
        result.test_min = float(np.min(K_test_train))
        result.test_max = float(np.max(K_test_train))
        if result.test_min >= -atol_range and result.test_max <= 1.0 + atol_range:
            result.test_range_ok = True
        else:
            failures.append(
                f"Test matrix values out of [0, 1]: "
                f"min={result.test_min:.6f}, max={result.test_max:.6f}."
            )

    result.failures = failures
    result.passed = len(failures) == 0

    if raise_on_failure and not result.passed:
        raise ValueError(
            f"Kernel matrix validation failed:\n" + "\n".join(f"  - {f}" for f in failures)
        )

    return result


# ---------------------------------------------------------------------------
# Core Generation Function
# ---------------------------------------------------------------------------

def generate_kernel_matrices(
    X_train: Union[np.ndarray, pd.DataFrame],
    X_test: Union[np.ndarray, pd.DataFrame],
    kernel: QuantumFidelityKernel,
    progress_callback: Optional[ProgressCallback] = None,
    train_sample_cap: int = DEFAULT_TRAIN_SAMPLE_CAP,
    validate: bool = True,
    atol_symmetry: float = DEFAULT_SYMMETRY_ATOL,
    atol_diagonal: float = DEFAULT_DIAGONAL_ATOL,
    atol_range: float = DEFAULT_RANGE_ATOL,
    resource_config: Optional[Any] = None,
    cache: Optional[Any] = None,
    y_train: Optional[Any] = None,
) -> KernelMatrixResult:
    """
    Generate training Gram matrix and test-versus-training kernel matrix.

    Leakage Safety:
        The kernel must already be fitted on training data before calling this
        function. If the kernel has scaling_range configured, fit() must have
        been called with training data first. This function NEVER re-fits
        the feature map or modifies kernel state.

    Symmetry Exploitation:
        The training Gram matrix is computed via statevector extraction:
            states[i] = U_phi(x_i)|0>  (n_train circuit evaluations)
            K[i,j] = |<states[i] | states[j]>|^2  (classical inner product)
        This requires O(n_train) quantum circuit evaluations for training,
        not O(n_train^2), making it maximally efficient.

    Sample Cap:
        If len(X_train) > train_sample_cap, raises ValueError. Never silently
        truncates the dataset.

    Progress Reporting:
        Calls progress_callback at each completed row during both construction
        stages. Callback receives a KernelMatrixProgress object.

    Args:
        X_train: Training feature matrix, shape (n_train, n_qubits).
        X_test: Test feature matrix, shape (n_test, n_qubits).
        kernel: Fitted QuantumFidelityKernel instance.
        progress_callback: Optional callable(KernelMatrixProgress) for progress updates.
        train_sample_cap: Maximum allowed training samples (default 200).
        validate: If True, run numerical validation checks after construction.
        atol_symmetry: Symmetry tolerance for validation.
        atol_diagonal: Diagonal tolerance for validation.
        atol_range: Range tolerance for validation.

    Returns:
        KernelMatrixResult with both matrices and all metadata.

    Raises:
        ValueError: On invalid inputs, dimension mismatches, or sample cap excess.
        TypeError: On incorrect input types.
        RuntimeError: If kernel is not fitted and scaling_range is configured.
    """
    t_total_start = time.perf_counter()

    # --- Coerce inputs ---
    arr_train = _coerce_to_array(X_train, name="X_train")
    arr_test = _coerce_to_array(X_test, name="X_test")

    effective_cap = resource_config.train_sample_cap if resource_config is not None else train_sample_cap

    # --- Subsampling & Guardrails via resource_config ---
    subsample_meta: Optional[Dict[str, Any]] = None
    if resource_config is not None:
        from backend.quantum.kernel_cache import (
            apply_training_sample_cap,
            estimate_kernel_matrix_memory,
        )
        # Check memory limit before allocation/execution
        mem_est_initial = estimate_kernel_matrix_memory(arr_train.shape[0], arr_test.shape[0])
        if resource_config.max_matrix_memory_bytes is not None:
            if mem_est_initial["total_matrix_bytes"] > resource_config.max_matrix_memory_bytes:
                raise ValueError(
                    f"Estimated kernel matrix memory ({mem_est_initial['total_matrix_mb']:.2f} MB) "
                    f"exceeds limit ({resource_config.max_matrix_memory_bytes / (1024*1024):.2f} MB)."
                )

        if arr_train.shape[0] > effective_cap:
            arr_train, _, subsample_meta = apply_training_sample_cap(
                arr_train, y_train, resource_config
            )

    n_qubits = kernel.n_qubits
    _validate_inputs(arr_train, arr_test, n_qubits, effective_cap)

    n_train = arr_train.shape[0]
    n_test = arr_test.shape[0]

    # Memory guardrail checks
    from backend.quantum.kernel_cache import (
        estimate_kernel_matrix_memory,
        compute_kernel_fingerprint,
        KernelMatrixCache,
    )
    mem_est = estimate_kernel_matrix_memory(n_train, n_test)
    mem_warning: Optional[str] = None
    if resource_config and resource_config.memory_warning_bytes is not None:
        if mem_est["total_matrix_bytes"] > resource_config.memory_warning_bytes:
            mem_warning = (
                f"Estimated matrix memory ({mem_est['total_matrix_mb']:.2f} MB) "
                f"exceeds warning threshold ({resource_config.memory_warning_bytes / (1024*1024):.2f} MB)."
            )

    # Cache lookup
    cache_inst = cache
    if cache_inst is None and resource_config and resource_config.enable_cache:
        cache_inst = KernelMatrixCache(cache_dir=resource_config.cache_dir, enabled=True)

    cache_key: Optional[str] = None
    if cache_inst is not None and getattr(cache_inst, "enabled", False):
        fitted_params = None
        if hasattr(kernel, "x_min_") and kernel.x_min_ is not None:
            fitted_params = {"x_min_": kernel.x_min_, "x_max_": kernel.x_max_}
        selected_idx = subsample_meta.get("selected_train_indices") if subsample_meta else None
        cache_key = compute_kernel_fingerprint(
            arr_train,
            arr_test,
            kernel.config,
            fitted_scaling_params=fitted_params,
            selected_train_indices=selected_idx,
        )
        cached_result = cache_inst.get(cache_key)
        if cached_result is not None:
            return cached_result

    # --- Apply scaling (uses already-fitted kernel parameters; never re-fits) ---
    if kernel.config.scaling_range is not None:
        if not kernel.is_fitted_:
            raise RuntimeError(
                "Kernel has scaling_range configured but has not been fitted. "
                "Call kernel.fit(X_train) before generate_kernel_matrices()."
            )
        arr_train_scaled = kernel._apply_scaling(arr_train)
        arr_test_scaled = kernel._apply_scaling(arr_test)
    else:
        arr_train_scaled = arr_train
        arr_test_scaled = arr_test

    # -------------------------------------------------------------------------
    # Stage 1: Training Gram Matrix  K_train_train  (n_train, n_train)
    # -------------------------------------------------------------------------
    # Strategy: compute one statevector per training sample (O(n_train) circuits),
    # then compute all pairwise inner products classically (O(n_train^2) ops).
    # This avoids O(n_train^2) separate circuit evaluations.
    # -------------------------------------------------------------------------

    t_train_start = time.perf_counter()

    # Compute statevectors for all training samples
    train_states = np.empty((n_train, 2 ** n_qubits), dtype=complex)
    for i in range(n_train):
        train_states[i] = kernel._state_qnode(arr_train_scaled[i])

        if progress_callback is not None:
            elapsed = time.perf_counter() - t_train_start
            progress_callback(KernelMatrixProgress(
                stage="training_states",
                completed=i + 1,
                total=n_train,
                percentage=100.0 * (i + 1) / n_train,
                elapsed_seconds=elapsed,
            ))

    # Compute K_train_train via inner products:  A[i,j] = <psi_i | psi_j>
    inner = train_states @ train_states.conj().T   # shape (n_train, n_train)
    K_train_train = np.abs(inner) ** 2            # fidelity = |<psi_i|psi_j>|^2

    # Symmetrize to remove floating-point asymmetry
    K_train_train = 0.5 * (K_train_train + K_train_train.T)
    # Enforce exact unit diagonal (self-fidelity is exactly 1)
    np.fill_diagonal(K_train_train, 1.0)
    # Clip to [0, 1] after symmetrization
    np.clip(K_train_train, 0.0, 1.0, out=K_train_train)

    training_matrix_time = time.perf_counter() - t_train_start
    # Number of unique entries computed (upper triangle + diagonal)
    n_train_entries = n_train * (n_train + 1) // 2

    if progress_callback is not None:
        progress_callback(KernelMatrixProgress(
            stage="training_complete",
            completed=n_train,
            total=n_train,
            percentage=100.0,
            elapsed_seconds=training_matrix_time,
        ))

    # -------------------------------------------------------------------------
    # Stage 2: Test-versus-Training Matrix  K_test_train  (n_test, n_train)
    # -------------------------------------------------------------------------
    # Strategy: compute one statevector per test sample (O(n_test) circuits),
    # then compute inner products against already-computed train_states.
    # -------------------------------------------------------------------------

    t_test_start = time.perf_counter()

    test_states = np.empty((n_test, 2 ** n_qubits), dtype=complex)
    for i in range(n_test):
        test_states[i] = kernel._state_qnode(arr_test_scaled[i])

        if progress_callback is not None:
            elapsed = time.perf_counter() - t_test_start
            progress_callback(KernelMatrixProgress(
                stage="test_states",
                completed=i + 1,
                total=n_test,
                percentage=100.0 * (i + 1) / n_test,
                elapsed_seconds=elapsed,
            ))

    # K_test_train[i, j] = |<phi(x_test_i) | phi(x_train_j)>|^2
    # test_states: (n_test, 2^n), train_states: (n_train, 2^n)
    # inner product: (n_test, 2^n) @ (2^n, n_train) = (n_test, n_train)
    cross_inner = test_states @ train_states.conj().T
    K_test_train = np.abs(cross_inner) ** 2
    np.clip(K_test_train, 0.0, 1.0, out=K_test_train)

    test_matrix_time = time.perf_counter() - t_test_start
    n_test_entries = n_test * n_train

    if progress_callback is not None:
        progress_callback(KernelMatrixProgress(
            stage="test_complete",
            completed=n_test,
            total=n_test,
            percentage=100.0,
            elapsed_seconds=test_matrix_time,
        ))

    total_matrix_time = time.perf_counter() - t_total_start

    # -------------------------------------------------------------------------
    # Validation
    # -------------------------------------------------------------------------
    if validate:
        validation_results = validate_kernel_matrices(
            K_train_train=K_train_train,
            K_test_train=K_test_train,
            n_train=n_train,
            n_test=n_test,
            atol_symmetry=atol_symmetry,
            atol_diagonal=atol_diagonal,
            atol_range=atol_range,
            raise_on_failure=False,
        )
    else:
        validation_results = KernelMatrixValidationResult(passed=True)

    # -------------------------------------------------------------------------
    # Metadata Assembly
    # -------------------------------------------------------------------------
    cfg = kernel.config
    kernel_config = kernel.get_config()

    device_metadata = {
        "device_name": cfg.device_name,
        "n_qubits": n_qubits,
        "feature_map": cfg.feature_map,
        "reps": cfg.reps,
        "entanglement": cfg.entanglement,
        "interaction_type": cfg.interaction_type,
        "rotation_scaling": cfg.rotation_scaling,
        "scaling_range": list(cfg.scaling_range) if cfg.scaling_range is not None else None,
        # Note: circuit evaluation counts are not independently tracked here.
        # Statevector evaluations: n_train + n_test total (one per sample).
        # PennyLane device execution counts (device_executions) are not separately
        # tallied in this workflow; use qml.Tracker on the kernel device if needed.
        "statevector_evaluations_training": n_train,
        "statevector_evaluations_test": n_test,
        "total_statevector_evaluations": n_train + n_test,
        "note_on_execution_counts": (
            "statevector_evaluations counts one forward pass per sample. "
            "PennyLane device_executions may differ; use qml.Tracker to measure precisely."
        ),
    }

    execution_metadata = {
        "n_train": n_train,
        "n_test": n_test,
        "n_qubits": n_qubits,
        "train_sample_cap": effective_cap,
        "training_matrix_time_seconds": round(training_matrix_time, 6),
        "test_matrix_time_seconds": round(test_matrix_time, 6),
        "total_matrix_time_seconds": round(total_matrix_time, 6),
        "K_train_train_shape": list(K_train_train.shape),
        "K_test_train_shape": list(K_test_train.shape),
        "n_train_entries": n_train_entries,
        "n_test_entries": n_test_entries,
        "validation_passed": validation_results.passed,
        "cache_enabled": cache_inst is not None and getattr(cache_inst, "enabled", False),
        "cache_hit": False,
        "cache_key": cache_key,
        "cache_load_seconds": 0.0,
        "kernel_construction_seconds": round(total_matrix_time, 6),
        "estimated_matrix_memory_bytes": mem_est["total_matrix_bytes"],
        "memory_warning": mem_warning,
        "subsampling_applied": subsample_meta.get("subsampling_applied", False) if subsample_meta else False,
        "subsample_metadata": subsample_meta,
    }

    result = KernelMatrixResult(
        K_train_train=K_train_train,
        K_test_train=K_test_train,
        training_matrix_time=training_matrix_time,
        test_matrix_time=test_matrix_time,
        total_matrix_time=total_matrix_time,
        n_train=n_train,
        n_test=n_test,
        n_train_entries=n_train_entries,
        n_test_entries=n_test_entries,
        kernel_config=kernel_config,
        device_metadata=device_metadata,
        validation_results=validation_results,
        execution_metadata=execution_metadata,
    )

    if cache_inst is not None and getattr(cache_inst, "enabled", False) and cache_key is not None:
        cache_inst.set(cache_key, result)

    return result


# ---------------------------------------------------------------------------
# Convenience Wrapper: fit-and-generate in one call
# ---------------------------------------------------------------------------

def fit_and_generate_kernel_matrices(
    X_train: Union[np.ndarray, pd.DataFrame],
    X_test: Union[np.ndarray, pd.DataFrame],
    kernel_config: Union[QuantumKernelConfig, Dict[str, Any], None] = None,
    progress_callback: Optional[ProgressCallback] = None,
    train_sample_cap: int = DEFAULT_TRAIN_SAMPLE_CAP,
    validate: bool = True,
    resource_config: Optional[Any] = None,
    cache: Optional[Any] = None,
    y_train: Optional[Any] = None,
    **kernel_kwargs: Any,
) -> Tuple[KernelMatrixResult, QuantumFidelityKernel]:
    """
    Convenience function: creates a kernel, fits on X_train, then generates matrices.

    Leakage safety is ensured: the kernel is fitted exclusively on X_train.
    """
    arr_train = _coerce_to_array(X_train, name="X_train")
    n_features = arr_train.shape[1]

    if kernel_config is None:
        # Infer n_qubits from feature count; use all provided kwargs
        if "n_qubits" not in kernel_kwargs:
            kernel_kwargs["n_qubits"] = n_features
        kernel = QuantumFidelityKernel(**kernel_kwargs)
    elif isinstance(kernel_config, dict):
        kernel = QuantumFidelityKernel(config=QuantumKernelConfig(**kernel_config))
    else:
        kernel = QuantumFidelityKernel(config=kernel_config)

    # Fit kernel on training data only (leakage-safe)
    kernel.fit(X_train)

    result = generate_kernel_matrices(
        X_train=X_train,
        X_test=X_test,
        kernel=kernel,
        progress_callback=progress_callback,
        train_sample_cap=train_sample_cap,
        validate=validate,
        resource_config=resource_config,
        cache=cache,
        y_train=y_train,
    )

    return result, kernel
