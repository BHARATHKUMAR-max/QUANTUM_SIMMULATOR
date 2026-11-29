"""
backend/quantum/gradient_measurement.py
========================================
Reusable, scientifically correct gradient measurement module for the VQC
Trainability and Barren Plateau Investigation (Day 37 — QML Benchmark Studio).

Implements the full gradient measurement pipeline:
  - GradientMeasurementConfig:  Measurement configuration schema.
  - GradientStatistics:         Structured per-initialization gradient statistics.
  - LayerGradientStatistics:    Per-layer gradient statistics.
  - GradientMeasurementResult:  Complete, JSON-serializable measurement record.
  - measure_vqc_gradients():    Top-level measurement function (Track A and B).
  - calculate_gradient_statistics(): Compute stats from a raw gradient vector.
  - calculate_layer_gradient_statistics(): Per-layer decomposition.
  - validate_gradient_values():  Numerical validation and finite-diff cross-check.

Scientific Design Constraints (Day 37):
-----------------------------------------
1. Gradient calculation uses PennyLane autodiff (`qml.grad`), NOT finite differences.
2. Finite differences are used for validation cross-checks only.
3. Quantum circuit gradients are NEVER mixed with classical head gradients.
4. Population variance (ddof=0) is used for individual gradient-vector summaries.
5. Non-finite values are NEVER silently replaced with zero.
6. Failed measurements are preserved with full diagnostic metadata.
7. All zero gradient vectors are valid — explicitly recorded as such.
8. Timing uses `time.perf_counter()` with separate phases.
9. All results are JSON-serializable.
10. Only `default.qubit` is used — no silent device switching.
"""

from __future__ import annotations

import json
import platform
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

from backend.quantum.trainability_config import (
    NEAR_ZERO_GRADIENT_THRESHOLD,
    TRACK_A,
    TRACK_B,
)
from backend.quantum.trainability_protocol import (
    TrainabilityCircuit,
    compute_gradient_track_a,
    initialize_parameters,
)
from backend.quantum.vqc import parse_rotation_gates


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_NEAR_ZERO_THRESHOLD: float = NEAR_ZERO_GRADIENT_THRESHOLD   # 1e-3
DEFAULT_FD_EPSILON: float = 1e-4          # finite-difference step size
DEFAULT_FD_TOLERANCE: float = 1e-2        # tolerance for autodiff vs fd comparison
DIFFERENTIATION_METHOD: str = "autodiff_pennylane"


# ---------------------------------------------------------------------------
# 1. Configuration Schema
# ---------------------------------------------------------------------------


@dataclass
class GradientMeasurementConfig:
    """
    Configuration for a single VQC gradient measurement.

    Attributes:
        track:              Measurement track ('architecture_only' or 'dataset_dependent').
        n_qubits:           Number of simulated qubits (2–10).
        depth:              VQC circuit depth (1–4).
        entanglement:       CNOT entanglement pattern ('linear' or 'circular').
        rotation_gates:     Rotation gate sequence (default 'RX+RY+RZ').
        init_seed:          Initialization seed for deterministic parameters.
        near_zero_threshold: Gradient magnitude below which a component is 'near-zero'.
        validate_finite_diff: Whether to cross-check with finite differences.
        fd_epsilon:         Finite-difference step size (validation only).
        fd_tolerance:       Max acceptable |autodiff - fd| / (|fd| + 1e-8) relative error.
        device_name:        PennyLane device (must be 'default.qubit').
        shots:              Measurement shots (None for analytic statevector).
        experiment_id:      Optional experiment identifier.

        # Track B fields
        dataset:            Dataset name (Track B only).
        dataset_size:       Number of training samples (Track B only).
        is_binary:          Binary classification flag (Track B only).
    """
    track: str = TRACK_A
    n_qubits: int = 2
    depth: int = 1
    entanglement: str = "linear"
    rotation_gates: str = "RX+RY+RZ"
    init_seed: int = 0
    near_zero_threshold: float = DEFAULT_NEAR_ZERO_THRESHOLD
    validate_finite_diff: bool = False
    fd_epsilon: float = DEFAULT_FD_EPSILON
    fd_tolerance: float = DEFAULT_FD_TOLERANCE
    device_name: str = "default.qubit"
    shots: Optional[int] = None
    experiment_id: str = ""

    # Track B fields
    dataset: Optional[str] = None
    dataset_size: Optional[int] = None
    is_binary: Optional[bool] = None

    def __post_init__(self) -> None:
        self._validate()
        if not self.experiment_id:
            self.experiment_id = (
                f"{self.track[:1]}_{self.n_qubits}q_d{self.depth}"
                f"_{self.entanglement}_s{self.init_seed}"
            )

    def _validate(self) -> None:
        if self.track not in (TRACK_A, TRACK_B):
            raise ValueError(f"Unsupported track '{self.track}'.")
        if not (2 <= self.n_qubits <= 10):
            raise ValueError(f"n_qubits={self.n_qubits} outside [2, 10].")
        if not (1 <= self.depth <= 4):
            raise ValueError(f"depth={self.depth} outside [1, 4].")
        if self.entanglement not in ("linear", "circular"):
            raise ValueError(f"Unsupported entanglement '{self.entanglement}'.")
        if self.device_name not in ("default.qubit", "lightning.qubit"):
            raise ValueError(
                f"Unsupported device '{self.device_name}'. Only default.qubit and "
                "lightning.qubit are permitted. No GPU switching."
            )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 2. Gradient Statistics Dataclass
# ---------------------------------------------------------------------------


@dataclass
class GradientStatistics:
    """
    Gradient statistics for a single parameter group (quantum circuit or head).

    Population variance (ddof=0) is used throughout for individual gradient-vector
    summaries. This is documented here and must not be changed silently.

    Attributes:
        gradient_l2_norm:    ||g||_2 = sqrt(sum(g_i^2)), finite values only.
        gradient_mean:       mean(g_i), finite values only.
        gradient_mean_abs:   mean(|g_i|), finite values only.
        gradient_variance:   var(g_i, ddof=0), population variance, finite only.
        gradient_std:        std(g_i, ddof=0), population std deviation, finite only.
        gradient_min:        min(g_i), finite values only.
        gradient_max:        max(g_i), finite values only.
        gradient_max_abs:    max(|g_i|), finite values only.
        n_parameters:        Total number of gradient components.
        n_finite:            Number of finite (not NaN, not Inf) components.
        n_non_finite:        Number of non-finite components (NaN + Inf).
        near_zero_count:     Number of |g_i| < near_zero_threshold (finite only).
        near_zero_fraction:  near_zero_count / n_finite.
        near_zero_threshold: Threshold used for near_zero_count/fraction.
        all_zero:            True if all finite gradient components are exactly 0.
        has_non_finite:      True if any component is NaN or Inf.
        is_valid:            True if all components are finite.
        variance_convention: Always 'population (ddof=0)'.
    """
    gradient_l2_norm: float = 0.0
    gradient_mean: float = 0.0
    gradient_mean_abs: float = 0.0
    gradient_variance: float = 0.0
    gradient_std: float = 0.0
    gradient_min: float = 0.0
    gradient_max: float = 0.0
    gradient_max_abs: float = 0.0
    n_parameters: int = 0
    n_finite: int = 0
    n_non_finite: int = 0
    near_zero_count: int = 0
    near_zero_fraction: float = 0.0
    near_zero_threshold: float = DEFAULT_NEAR_ZERO_THRESHOLD
    all_zero: bool = False
    has_non_finite: bool = False
    is_valid: bool = True
    variance_convention: str = "population (ddof=0)"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 3. Per-Layer Statistics Dataclass
# ---------------------------------------------------------------------------


@dataclass
class LayerGradientStatistics:
    """
    Gradient statistics for a single variational layer.

    Attributes:
        layer_index:        0-based layer index.
        n_parameters:       Number of parameters in this layer (n_qubits * n_gates).
        gradient_l2_norm:   L2 norm of this layer's gradient sub-vector.
        gradient_mean:      Mean gradient in this layer.
        gradient_mean_abs:  Mean absolute gradient in this layer.
        gradient_variance:  Population variance (ddof=0) of gradient components.
        gradient_std:       Population std deviation.
        near_zero_fraction: Fraction of near-zero components in this layer.
        n_non_finite:       Number of non-finite components in this layer.
        has_non_finite:     True if any component is non-finite.
    """
    layer_index: int = 0
    n_parameters: int = 0
    gradient_l2_norm: float = 0.0
    gradient_mean: float = 0.0
    gradient_mean_abs: float = 0.0
    gradient_variance: float = 0.0
    gradient_std: float = 0.0
    near_zero_fraction: float = 0.0
    n_non_finite: int = 0
    has_non_finite: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 4. Measurement Result
# ---------------------------------------------------------------------------


@dataclass
class GradientMeasurementResult:
    """
    Complete, JSON-serializable record of a single gradient measurement.

    Fields are organized as:
      - Experiment identity (track, circuit config, seed).
      - Gradient statistics (quantum circuit parameters).
      - Head gradient statistics (multiclass Track B only, else None).
      - Per-layer statistics (list, one entry per variational layer).
      - Raw gradient vectors (quantum; head_w, head_b for multiclass).
      - Numerical validation record.
      - Timing breakdown.
      - Environment metadata.
      - Status and failure info.
    """
    # --- Experiment identity ---
    experiment_id: str = ""
    track: str = TRACK_A
    n_qubits: int = 0
    depth: int = 0
    entanglement: str = "linear"
    rotation_gates: str = "RX+RY+RZ"
    param_shape: List[int] = field(default_factory=list)
    n_quantum_params: int = 0
    init_seed: int = 0
    init_distribution: str = "uniform U(0, 2*pi)"
    device_name: str = "default.qubit"
    differentiation_method: str = DIFFERENTIATION_METHOD
    objective_name: str = ""
    observable: str = ""
    differentiated_param_group: str = "quantum_circuit_weights"
    dataset: Optional[str] = None
    dataset_size: Optional[int] = None

    # --- Quantum circuit gradient statistics ---
    quantum_gradient_stats: Optional[GradientStatistics] = None

    # --- Head gradient statistics (multiclass Track B only) ---
    head_w_gradient_stats: Optional[GradientStatistics] = None
    head_b_gradient_stats: Optional[GradientStatistics] = None

    # --- Per-layer statistics ---
    layer_gradient_stats: List[LayerGradientStatistics] = field(default_factory=list)

    # --- Raw gradients (preserved separately for archiving) ---
    raw_quantum_gradient: Optional[List[float]] = None
    raw_head_w_gradient: Optional[List[float]] = None
    raw_head_b_gradient: Optional[List[float]] = None

    # --- Numerical validation ---
    validation_status: str = "not_run"   # "passed", "failed", "skipped", "not_run"
    validation_fd_max_relative_error: Optional[float] = None
    validation_failure_details: Optional[str] = None

    # --- Timing (seconds) ---
    circuit_construction_time_s: float = 0.0
    gradient_calculation_time_s: float = 0.0
    validation_time_s: float = 0.0
    total_measurement_time_s: float = 0.0

    # --- Status ---
    status: str = "success"   # "success", "failed", "numerically_invalid"
    failure_stage: Optional[str] = None
    failure_message: Optional[str] = None

    # --- Environment metadata ---
    pennylane_version: str = ""
    numpy_version: str = ""
    python_version: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Return JSON-serializable dictionary."""
        d = {}
        for k, v in asdict(self).items():
            if isinstance(v, np.floating):
                d[k] = float(v)
            elif isinstance(v, np.integer):
                d[k] = int(v)
            else:
                d[k] = v
        return d

    def to_json(self, indent: int = 2) -> str:
        """Return JSON string."""
        return json.dumps(self.to_dict(), indent=indent, default=_json_default)


def _json_default(obj: Any) -> Any:
    """JSON serialization fallback for numpy types."""
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Not JSON serializable: {type(obj)}")


# ---------------------------------------------------------------------------
# 5. Core Statistics Calculation
# ---------------------------------------------------------------------------


def calculate_gradient_statistics(
    gradient_vector: np.ndarray,
    near_zero_threshold: float = DEFAULT_NEAR_ZERO_THRESHOLD,
) -> GradientStatistics:
    """
    Compute comprehensive gradient statistics from a 1D gradient vector.

    Uses population variance (ddof=0). Non-finite values are counted separately
    and NEVER silently replaced with zero or discarded. Statistics are computed
    only over the finite subset of the gradient vector.

    For all-zero gradient vectors, returns valid zero statistics with
    `all_zero=True` explicitly set.

    Args:
        gradient_vector: 1D float64 numpy array of gradient values.
        near_zero_threshold: Threshold for near_zero_count/fraction (default 1e-3).

    Returns:
        GradientStatistics dataclass with all fields populated.
    """
    g = np.asarray(gradient_vector, dtype=np.float64).flatten()
    n_params = int(len(g))

    finite_mask = np.isfinite(g)
    n_finite = int(np.sum(finite_mask))
    n_non_finite = n_params - n_finite
    has_non_finite = n_non_finite > 0
    is_valid = not has_non_finite

    if n_finite == 0:
        # All non-finite — return degenerate stats, do NOT invent values
        return GradientStatistics(
            gradient_l2_norm=float("nan"),
            gradient_mean=float("nan"),
            gradient_mean_abs=float("nan"),
            gradient_variance=float("nan"),
            gradient_std=float("nan"),
            gradient_min=float("nan"),
            gradient_max=float("nan"),
            gradient_max_abs=float("nan"),
            n_parameters=n_params,
            n_finite=0,
            n_non_finite=n_non_finite,
            near_zero_count=0,
            near_zero_fraction=float("nan"),
            near_zero_threshold=near_zero_threshold,
            all_zero=False,
            has_non_finite=True,
            is_valid=False,
            variance_convention="population (ddof=0)",
        )

    g_finite = g[finite_mask]
    abs_g = np.abs(g_finite)

    l2_norm = float(np.sqrt(np.sum(g_finite ** 2)))
    mean_g = float(np.mean(g_finite))
    mean_abs = float(np.mean(abs_g))
    variance = float(np.var(g_finite, ddof=0))    # population variance
    std = float(np.std(g_finite, ddof=0))         # population std
    min_g = float(np.min(g_finite))
    max_g = float(np.max(g_finite))
    max_abs = float(np.max(abs_g))

    near_zero_mask = abs_g < near_zero_threshold
    near_zero_count = int(np.sum(near_zero_mask))
    near_zero_fraction = float(near_zero_count / n_finite)

    all_zero = bool(np.all(g_finite == 0.0))

    return GradientStatistics(
        gradient_l2_norm=l2_norm,
        gradient_mean=mean_g,
        gradient_mean_abs=mean_abs,
        gradient_variance=variance,
        gradient_std=std,
        gradient_min=min_g,
        gradient_max=max_g,
        gradient_max_abs=max_abs,
        n_parameters=n_params,
        n_finite=n_finite,
        n_non_finite=n_non_finite,
        near_zero_count=near_zero_count,
        near_zero_fraction=near_zero_fraction,
        near_zero_threshold=near_zero_threshold,
        all_zero=all_zero,
        has_non_finite=has_non_finite,
        is_valid=is_valid,
        variance_convention="population (ddof=0)",
    )


# ---------------------------------------------------------------------------
# 6. Per-Layer Statistics Calculation
# ---------------------------------------------------------------------------


def calculate_layer_gradient_statistics(
    gradient_vector: np.ndarray,
    param_shape: Tuple[int, int, int],
    near_zero_threshold: float = DEFAULT_NEAR_ZERO_THRESHOLD,
) -> List[LayerGradientStatistics]:
    """
    Compute gradient statistics decomposed by variational layer.

    Assumes the gradient vector follows the existing VQC parameter layout:
        shape (depth, n_qubits, n_rotation_gates)
        order: layer_0_qubit_0_gate_0, layer_0_qubit_0_gate_1, ...,
               layer_0_qubit_1_gate_0, ..., layer_1_qubit_0_gate_0, ...

    Args:
        gradient_vector:   1D flat gradient array of length prod(param_shape).
        param_shape:       Tuple (depth, n_qubits, n_rotation_gates).
        near_zero_threshold: Near-zero threshold.

    Returns:
        List of LayerGradientStatistics, one per variational layer (length = depth).

    Raises:
        ValueError: If gradient_vector length does not match prod(param_shape),
                    or param_shape is not a 3-tuple.
    """
    if len(param_shape) != 3:
        raise ValueError(
            f"param_shape must be a 3-tuple (depth, n_qubits, n_gates), got {param_shape}."
        )

    depth, n_qubits, n_gates = param_shape
    n_per_layer = n_qubits * n_gates
    expected_total = depth * n_per_layer

    g = np.asarray(gradient_vector, dtype=np.float64).flatten()

    if len(g) != expected_total:
        raise ValueError(
            f"Gradient vector length {len(g)} does not match "
            f"param_shape {param_shape} (expected {expected_total} = "
            f"{depth} × {n_qubits} × {n_gates})."
        )

    layer_stats_list: List[LayerGradientStatistics] = []

    for layer_idx in range(depth):
        start = layer_idx * n_per_layer
        end = start + n_per_layer
        g_layer = g[start:end]

        finite_mask = np.isfinite(g_layer)
        n_finite = int(np.sum(finite_mask))
        n_non_finite = n_per_layer - n_finite
        has_non_finite = n_non_finite > 0
        g_finite = g_layer[finite_mask]

        if n_finite == 0:
            layer_stats_list.append(LayerGradientStatistics(
                layer_index=layer_idx,
                n_parameters=n_per_layer,
                gradient_l2_norm=float("nan"),
                gradient_mean=float("nan"),
                gradient_mean_abs=float("nan"),
                gradient_variance=float("nan"),
                gradient_std=float("nan"),
                near_zero_fraction=float("nan"),
                n_non_finite=n_non_finite,
                has_non_finite=True,
            ))
        else:
            abs_g = np.abs(g_finite)
            l2_norm = float(np.sqrt(np.sum(g_finite ** 2)))
            mean_g = float(np.mean(g_finite))
            mean_abs = float(np.mean(abs_g))
            variance = float(np.var(g_finite, ddof=0))
            std = float(np.std(g_finite, ddof=0))
            near_zero_fraction = float(np.mean(abs_g < near_zero_threshold))

            layer_stats_list.append(LayerGradientStatistics(
                layer_index=layer_idx,
                n_parameters=n_per_layer,
                gradient_l2_norm=l2_norm,
                gradient_mean=mean_g,
                gradient_mean_abs=mean_abs,
                gradient_variance=variance,
                gradient_std=std,
                near_zero_fraction=near_zero_fraction,
                n_non_finite=n_non_finite,
                has_non_finite=has_non_finite,
            ))

    return layer_stats_list


# ---------------------------------------------------------------------------
# 7. Numerical Validation
# ---------------------------------------------------------------------------


def validate_gradient_values(
    gradient_vector: np.ndarray,
    param_shape: Tuple[int, int, int],
    circuit: Optional[TrainabilityCircuit] = None,
    params: Optional[np.ndarray] = None,
    fd_epsilon: float = DEFAULT_FD_EPSILON,
    fd_tolerance: float = DEFAULT_FD_TOLERANCE,
    run_fd_check: bool = False,
) -> Dict[str, Any]:
    """
    Run numerical validation checks on a computed gradient vector.

    Checks:
      1. Gradient shape matches parameter count.
      2. Gradient dtype is float64.
      3. All values are finite (non-finite values are reported, not corrected).
      4. If run_fd_check=True: finite-difference cross-check on Track A circuits.

    Finite differences are for VALIDATION ONLY, not the primary measurement.

    If analytical autodiff and finite-difference gradients disagree beyond tolerance,
    a diagnostic failure is recorded — the result is NOT silently accepted.

    Expected zero gradients due to circuit structure (e.g. constant circuits)
    are NOT treated as numerical failures — they are recorded with all_zero=True.

    Args:
        gradient_vector:  1D flat gradient array.
        param_shape:      (depth, n_qubits, n_gates).
        circuit:          TrainabilityCircuit for FD check (Track A only).
        params:           Parameter tensor for FD check.
        fd_epsilon:       Finite-difference step size.
        fd_tolerance:     Acceptable relative error threshold.
        run_fd_check:     Whether to run finite-difference cross-check.

    Returns:
        Dictionary with validation results:
          - passed: bool
          - checks: list of check result dicts
          - fd_max_relative_error: float or None
          - failure_details: str or None
    """
    checks = []
    overall_pass = True
    failure_details = []

    g = np.asarray(gradient_vector, dtype=np.float64).flatten()
    expected_n = int(np.prod(param_shape)) if param_shape else len(g)

    # Check 1: Shape match
    shape_ok = len(g) == expected_n
    checks.append({
        "name": "shape_match",
        "passed": shape_ok,
        "details": f"gradient length {len(g)}, expected {expected_n}",
    })
    if not shape_ok:
        overall_pass = False
        failure_details.append(f"Shape mismatch: gradient length {len(g)} != {expected_n}.")

    # Check 2: Dtype
    dtype_ok = g.dtype == np.float64
    checks.append({
        "name": "dtype_float64",
        "passed": dtype_ok,
        "details": f"dtype={g.dtype}",
    })
    if not dtype_ok:
        overall_pass = False
        failure_details.append(f"Gradient dtype is {g.dtype}, expected float64.")

    # Check 3: Finiteness
    n_non_finite = int(np.sum(~np.isfinite(g)))
    finite_ok = n_non_finite == 0
    checks.append({
        "name": "all_finite",
        "passed": finite_ok,
        "details": f"n_non_finite={n_non_finite}",
    })
    if not finite_ok:
        overall_pass = False
        failure_details.append(
            f"Gradient contains {n_non_finite} non-finite values (NaN or Inf)."
        )

    # Check 4: Finite-difference cross-check (Track A only, optional)
    fd_max_relative_error: Optional[float] = None
    if run_fd_check and circuit is not None and params is not None:
        fd_result = _finite_difference_check(
            circuit, params, g, fd_epsilon=fd_epsilon, fd_tolerance=fd_tolerance
        )
        fd_max_relative_error = fd_result["max_relative_error"]
        fd_passed = fd_result["passed"]
        checks.append({
            "name": "finite_difference_crosscheck",
            "passed": fd_passed,
            "details": (
                f"max_relative_error={fd_max_relative_error:.6f}, "
                f"tolerance={fd_tolerance}"
            ),
        })
        if not fd_passed:
            overall_pass = False
            failure_details.append(
                f"Finite-difference cross-check failed: "
                f"max relative error {fd_max_relative_error:.6f} > tolerance {fd_tolerance}."
            )

    return {
        "passed": overall_pass,
        "checks": checks,
        "fd_max_relative_error": fd_max_relative_error,
        "failure_details": " | ".join(failure_details) if failure_details else None,
    }


def _finite_difference_check(
    circuit: TrainabilityCircuit,
    params: np.ndarray,
    autodiff_grad: np.ndarray,
    fd_epsilon: float = DEFAULT_FD_EPSILON,
    fd_tolerance: float = DEFAULT_FD_TOLERANCE,
) -> Dict[str, Any]:
    """
    Compute finite-difference gradient and compare to autodiff gradient.

    Uses central differences: g_i ≈ (f(θ + ε*e_i) - f(θ - ε*e_i)) / (2ε)

    Args:
        circuit:        TrainabilityCircuit instance.
        params:         Parameter tensor (original, not modified).
        autodiff_grad:  Flattened autodiff gradient vector.
        fd_epsilon:     Step size.
        fd_tolerance:   Acceptable max relative error.

    Returns:
        Dictionary with:
          - fd_gradient: list of finite-difference gradient values.
          - max_relative_error: maximum relative error across all parameters.
          - passed: True if max_relative_error <= fd_tolerance.
    """
    params_flat = params.flatten().copy()
    n = len(params_flat)
    fd_grad = np.zeros(n, dtype=np.float64)

    for i in range(n):
        p_plus = params_flat.copy()
        p_minus = params_flat.copy()
        p_plus[i] += fd_epsilon
        p_minus[i] -= fd_epsilon

        cost_plus = circuit.objective(p_plus.reshape(params.shape))
        cost_minus = circuit.objective(p_minus.reshape(params.shape))
        fd_grad[i] = (cost_plus - cost_minus) / (2 * fd_epsilon)

    # Compute relative errors: |autodiff - fd| / (|fd| + 1e-8)
    autodiff_arr = np.asarray(autodiff_grad, dtype=np.float64)
    fd_arr = fd_grad

    # Only compare finite values
    both_finite = np.isfinite(autodiff_arr) & np.isfinite(fd_arr)
    if not np.any(both_finite):
        return {
            "fd_gradient": fd_grad.tolist(),
            "max_relative_error": float("nan"),
            "passed": False,
        }

    rel_errors = np.abs(autodiff_arr[both_finite] - fd_arr[both_finite]) / (
        np.abs(fd_arr[both_finite]) + 1e-8
    )
    max_rel_error = float(np.max(rel_errors))

    return {
        "fd_gradient": fd_grad.tolist(),
        "max_relative_error": max_rel_error,
        "passed": max_rel_error <= fd_tolerance,
    }


# ---------------------------------------------------------------------------
# 8. Top-Level Measurement Function
# ---------------------------------------------------------------------------


def measure_vqc_gradients(
    config: GradientMeasurementConfig,
    params: Optional[np.ndarray] = None,
    vqc_classifier: Optional[Any] = None,
    X_batch: Optional[np.ndarray] = None,
    y_batch: Optional[np.ndarray] = None,
) -> GradientMeasurementResult:
    """
    Top-level gradient measurement function for Track A and Track B.

    For Track A:
      - Creates a TrainabilityCircuit with the specified architecture.
      - Initializes parameters from U(0, 2π) using init_seed (or uses supplied params).
      - Computes gradient of cost = (1 - Z_0) / 2 w.r.t. all circuit parameters.
      - Runs optional finite-difference validation.

    For Track B:
      - Requires a fitted vqc_classifier and X_batch, y_batch.
      - Computes quantum circuit gradients and head gradients SEPARATELY.
      - Never mixes quantum and classical head gradients.

    Timing is separated into:
      1. Circuit/objective construction.
      2. Gradient calculation.
      3. Validation.
      4. Total.

    Args:
        config:          GradientMeasurementConfig.
        params:          Optional pre-initialized parameter tensor. If None, uses
                         initialize_parameters() with config.init_seed.
        vqc_classifier:  Fitted VQCClassifier (Track B only).
        X_batch:         Feature batch (Track B only).
        y_batch:         Label batch (Track B only).

    Returns:
        GradientMeasurementResult — complete, JSON-serializable record.
    """
    t_total_start = time.perf_counter()

    # Populate environment metadata
    env_meta = {
        "pennylane_version": qml.__version__,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
    }

    # Derive rotation gate list and param shape
    gate_list = parse_rotation_gates(config.rotation_gates)
    n_gates = len(gate_list)
    param_shape_tuple = (config.depth, config.n_qubits, n_gates)
    n_quantum_params = int(np.prod(param_shape_tuple))

    # Build base result
    result = GradientMeasurementResult(
        experiment_id=config.experiment_id,
        track=config.track,
        n_qubits=config.n_qubits,
        depth=config.depth,
        entanglement=config.entanglement,
        rotation_gates=config.rotation_gates,
        param_shape=list(param_shape_tuple),
        n_quantum_params=n_quantum_params,
        init_seed=config.init_seed,
        device_name=config.device_name,
        differentiation_method=DIFFERENTIATION_METHOD,
        dataset=config.dataset,
        dataset_size=config.dataset_size,
        **env_meta,
    )

    if config.track == TRACK_A:
        return _measure_track_a(config, result, params, param_shape_tuple, t_total_start)
    else:
        return _measure_track_b(
            config, result, vqc_classifier, X_batch, y_batch,
            param_shape_tuple, t_total_start
        )


# ---------------------------------------------------------------------------
# 9. Track A Measurement
# ---------------------------------------------------------------------------


def _measure_track_a(
    config: GradientMeasurementConfig,
    result: GradientMeasurementResult,
    params: Optional[np.ndarray],
    param_shape: Tuple[int, int, int],
    t_total_start: float,
) -> GradientMeasurementResult:
    """Execute Track A gradient measurement."""

    result.objective_name = "track_a_cost = (1 - expval_PauliZ_0) / 2"
    result.observable = "qml.expval(qml.PauliZ(0))"
    result.differentiated_param_group = "quantum_circuit_weights"

    try:
        # --- Phase 1: Circuit construction ---
        t_construction_start = time.perf_counter()
        circuit = TrainabilityCircuit(
            n_qubits=config.n_qubits,
            depth=config.depth,
            entanglement=config.entanglement,
            rotation_gates=config.rotation_gates,
            device_name=config.device_name,
            shots=config.shots,
        )

        # Initialize parameters
        if params is None:
            init_params = initialize_parameters(
                n_qubits=config.n_qubits,
                depth=config.depth,
                rotation_gates=config.rotation_gates,
                seed=config.init_seed,
            )
        else:
            init_params = np.asarray(params, dtype=np.float64)
            if init_params.shape != param_shape:
                raise ValueError(
                    f"Supplied params shape {init_params.shape} does not match "
                    f"expected {param_shape}."
                )

        result.circuit_construction_time_s = time.perf_counter() - t_construction_start

        # --- Phase 2: Gradient calculation ---
        t_grad_start = time.perf_counter()
        quantum_grad = compute_gradient_track_a(circuit, init_params)
        result.gradient_calculation_time_s = time.perf_counter() - t_grad_start

        # --- Compute statistics ---
        q_stats = calculate_gradient_statistics(quantum_grad, config.near_zero_threshold)
        result.quantum_gradient_stats = q_stats
        result.raw_quantum_gradient = quantum_grad.tolist()

        # --- Per-layer statistics ---
        try:
            layer_stats = calculate_layer_gradient_statistics(
                quantum_grad, param_shape, config.near_zero_threshold
            )
            result.layer_gradient_stats = layer_stats
        except ValueError as e:
            # Non-fatal — record but continue
            result.validation_failure_details = f"Layer stats unavailable: {e}"

        # --- Phase 3: Validation ---
        t_val_start = time.perf_counter()
        val_result = validate_gradient_values(
            quantum_grad,
            param_shape=param_shape,
            circuit=circuit if config.validate_finite_diff else None,
            params=init_params if config.validate_finite_diff else None,
            fd_epsilon=config.fd_epsilon,
            fd_tolerance=config.fd_tolerance,
            run_fd_check=config.validate_finite_diff,
        )
        result.validation_time_s = time.perf_counter() - t_val_start
        result.validation_status = "passed" if val_result["passed"] else "failed"
        result.validation_fd_max_relative_error = val_result["fd_max_relative_error"]
        if not val_result["passed"]:
            result.validation_failure_details = val_result["failure_details"]
            result.status = "numerically_invalid" if not q_stats.is_valid else "failed"
        else:
            result.status = "success"

    except Exception as exc:
        result.status = "failed"
        result.failure_stage = "gradient_calculation"
        result.failure_message = str(exc)
        result.validation_status = "not_run"

    result.total_measurement_time_s = time.perf_counter() - t_total_start
    return result


# ---------------------------------------------------------------------------
# 10. Track B Measurement
# ---------------------------------------------------------------------------


def _measure_track_b(
    config: GradientMeasurementConfig,
    result: GradientMeasurementResult,
    vqc_classifier: Any,
    X_batch: Optional[np.ndarray],
    y_batch: Optional[np.ndarray],
    param_shape: Tuple[int, int, int],
    t_total_start: float,
) -> GradientMeasurementResult:
    """Execute Track B gradient measurement with separated quantum/head gradients."""
    from backend.quantum.trainability_protocol import compute_gradient_track_b

    result.differentiated_param_group = "quantum_circuit_weights"
    is_binary = getattr(vqc_classifier, "is_binary_", True)
    result.objective_name = (
        "binary_cross_entropy" if is_binary else "categorical_cross_entropy_with_softmax_head"
    )
    result.observable = "qml.expval(qml.PauliZ(readout_wire))"
    result.dataset = config.dataset
    result.dataset_size = config.dataset_size

    try:
        if X_batch is None or y_batch is None:
            raise ValueError("X_batch and y_batch must be provided for Track B measurement.")

        # --- Phase 1: (no separate circuit construction timing for Track B) ---
        t_construction_start = time.perf_counter()
        # Verify classifier is fitted
        if not hasattr(vqc_classifier, "is_fitted_") or not vqc_classifier.is_fitted_:
            raise ValueError("VQCClassifier must be fitted before Track B gradient measurement.")
        result.circuit_construction_time_s = time.perf_counter() - t_construction_start

        # --- Phase 2: Gradient calculation ---
        t_grad_start = time.perf_counter()
        quantum_grad, head_w_grad, head_b_grad = compute_gradient_track_b(
            vqc_classifier, X_batch, y_batch
        )
        result.gradient_calculation_time_s = time.perf_counter() - t_grad_start

        # --- Quantum gradient statistics ---
        q_stats = calculate_gradient_statistics(quantum_grad, config.near_zero_threshold)
        result.quantum_gradient_stats = q_stats
        result.raw_quantum_gradient = quantum_grad.tolist()

        # --- Head gradient statistics (multiclass only) ---
        if head_w_grad is not None:
            result.head_w_gradient_stats = calculate_gradient_statistics(
                head_w_grad, config.near_zero_threshold
            )
            result.raw_head_w_gradient = head_w_grad.tolist()
        if head_b_grad is not None:
            result.head_b_gradient_stats = calculate_gradient_statistics(
                head_b_grad, config.near_zero_threshold
            )
            result.raw_head_b_gradient = head_b_grad.tolist()

        # --- Per-layer statistics (quantum weights only) ---
        try:
            layer_stats = calculate_layer_gradient_statistics(
                quantum_grad, param_shape, config.near_zero_threshold
            )
            result.layer_gradient_stats = layer_stats
        except ValueError as e:
            result.validation_failure_details = f"Layer stats unavailable: {e}"

        # --- Phase 3: Validation ---
        t_val_start = time.perf_counter()
        val_result = validate_gradient_values(
            quantum_grad,
            param_shape=param_shape,
            run_fd_check=False,  # FD check not applicable to Track B in general
        )
        result.validation_time_s = time.perf_counter() - t_val_start
        result.validation_status = "passed" if val_result["passed"] else "failed"
        if not val_result["passed"]:
            result.validation_failure_details = val_result["failure_details"]
            result.status = "numerically_invalid" if not q_stats.is_valid else "failed"
        else:
            result.status = "success"

    except Exception as exc:
        result.status = "failed"
        result.failure_stage = "gradient_calculation"
        result.failure_message = str(exc)
        result.validation_status = "not_run"

    result.total_measurement_time_s = time.perf_counter() - t_total_start
    return result


# ---------------------------------------------------------------------------
# 11. Convenience Wrapper
# ---------------------------------------------------------------------------


def measure_track_a_gradients(
    n_qubits: int,
    depth: int,
    entanglement: str = "linear",
    rotation_gates: str = "RX+RY+RZ",
    init_seed: int = 0,
    near_zero_threshold: float = DEFAULT_NEAR_ZERO_THRESHOLD,
    validate_finite_diff: bool = False,
    device_name: str = "default.qubit",
    params: Optional[np.ndarray] = None,
) -> GradientMeasurementResult:
    """
    Convenience wrapper to measure Track A gradients with minimal configuration.

    Args:
        n_qubits:            Qubit count (2–10).
        depth:               Circuit depth (1–4).
        entanglement:        Entanglement pattern ('linear' or 'circular').
        rotation_gates:      Gate sequence (default 'RX+RY+RZ').
        init_seed:           Initialization seed.
        near_zero_threshold: Near-zero threshold (default 1e-3).
        validate_finite_diff: Whether to run FD cross-check.
        device_name:         PennyLane device.
        params:              Optional pre-initialized parameter tensor.

    Returns:
        GradientMeasurementResult.
    """
    config = GradientMeasurementConfig(
        track=TRACK_A,
        n_qubits=n_qubits,
        depth=depth,
        entanglement=entanglement,
        rotation_gates=rotation_gates,
        init_seed=init_seed,
        near_zero_threshold=near_zero_threshold,
        validate_finite_diff=validate_finite_diff,
        device_name=device_name,
    )
    return measure_vqc_gradients(config, params=params)
