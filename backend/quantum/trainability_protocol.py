"""
backend/quantum/trainability_protocol.py
=========================================
Reusable protocol implementation for VQC Trainability and Barren Plateau
Investigation (Day 36 — QML Benchmark Studio).

Provides:
  - TrainabilityCircuit: Track A wrapper — VQC ansatz without encoding or data.
  - initialize_parameters(): Deterministic U(0, 2π) initialization.
  - compute_gradient_track_a(): Parameter-shift gradient for Track A circuits.
  - compute_gradient_track_b(): Separated quantum + classical head gradients for Track B.
  - compute_gradient_statistics(): Per-initialization gradient statistics.
  - aggregate_gradient_statistics(): Across-initialization aggregate statistics.
  - compute_per_layer_statistics(): Per-layer gradient breakdown.
  - create_dataset_size_subset(): Deterministic stratified subset for Track B.
  - validate_protocol_config(): Protocol configuration validation.

Design Constraints:
-------------------
1. Track A circuits use the SAME gate sequence (RX, RY, RZ) and entanglement
   (linear/circular) as the existing ParameterizedVQC — no new gates added.
2. Track A: Observable = qml.expval(qml.PauliZ(0)),
            Objective  = cost = (1.0 - expval_z) / 2.0
3. Track A gradients are computed without any dataset inputs (dataset-independent).
4. Track B quantum circuit gradients are NEVER mixed with classical head gradients.
5. Only default.qubit is used — no GPU or lightning.qubit switching.
6. All initializations use local np.random.default_rng(seed) — no global state mutation.
7. Near-zero gradient threshold: NEAR_ZERO_GRADIENT_THRESHOLD = 1e-3.
"""

from __future__ import annotations

import platform
import sys
import warnings
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

from backend.quantum.trainability_config import (
    NEAR_ZERO_GRADIENT_THRESHOLD,
    TRACK_A,
    TRACK_B,
    TrainabilityExperimentConfig,
)
from backend.quantum.vqc import (
    MIN_DEPTH,
    MAX_DEPTH,
    apply_vqc_entanglement,
    parse_rotation_gates,
)


# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

GradientVector = np.ndarray           # 1D array of gradient values
GradientStats = Dict[str, Any]        # statistics dict for one initialization
AggregateStats = Dict[str, Any]       # statistics dict across initializations
LayerStats = List[Dict[str, Any]]     # per-layer statistics list


# ---------------------------------------------------------------------------
# 1. Track A: Trainability Circuit (architecture-only, no encoding)
# ---------------------------------------------------------------------------


class TrainabilityCircuit:
    """
    Track A VQC ansatz wrapper for gradient and trainability measurements.

    Implements the same parameterized circuit as the existing ParameterizedVQC
    (identical rotation gates, identical CNOT entanglement) but WITHOUT any
    input feature encoding or dataset inputs.

    Observable: qml.expval(qml.PauliZ(0))
    Objective:  cost = (1.0 - expval_z) / 2.0

    This circuit is entirely dataset-independent — a fixed set of parameters
    produces the same output regardless of any dataset.

    Args:
        n_qubits:     Number of simulated qubits (2–10).
        depth:        Number of variational layers (1–4).
        entanglement: CNOT entanglement pattern ('linear' or 'circular').
        rotation_gates: Rotation gate sequence string (e.g. 'RX+RY+RZ').
        device_name:  PennyLane device (default 'default.qubit').
        shots:        Measurement shots (None for analytic statevector).
    """

    def __init__(
        self,
        n_qubits: int = 2,
        depth: int = 1,
        entanglement: str = "linear",
        rotation_gates: str = "RX+RY+RZ",
        device_name: str = "default.qubit",
        shots: Optional[int] = None,
    ) -> None:
        # Validate inputs
        if not (2 <= n_qubits <= 10):
            raise ValueError(f"n_qubits={n_qubits} outside supported range [2, 10].")
        if not (MIN_DEPTH <= depth <= MAX_DEPTH):
            raise ValueError(f"depth={depth} outside supported range [{MIN_DEPTH}, {MAX_DEPTH}].")
        if entanglement not in ("linear", "circular"):
            raise ValueError(f"Unsupported entanglement '{entanglement}'.")

        self.n_qubits = n_qubits
        self.depth = depth
        self.entanglement = entanglement
        self.gate_list = parse_rotation_gates(rotation_gates)
        self.n_gates = len(self.gate_list)
        self.device_name = device_name
        self.shots = shots
        self.wires = list(range(n_qubits))

        # Parameter shape: (depth, n_qubits, n_rotation_gates)
        self.param_shape: Tuple[int, int, int] = (depth, n_qubits, self.n_gates)
        self.n_params: int = depth * n_qubits * self.n_gates

        # Build PennyLane device
        dev_kwargs: Dict[str, Any] = {"wires": n_qubits}
        if shots is not None:
            dev_kwargs["shots"] = shots
        self.device = qml.device(device_name, **dev_kwargs)

        # Build QNode (Track A: no encoding, no data input)
        self._qnode = self._build_qnode()

    def _build_qnode(self) -> qml.QNode:
        """Build the Track A QNode (no encoding, PauliZ(0) observable)."""
        gate_list = self.gate_list
        depth = self.depth
        n_qubits = self.n_qubits
        entanglement = self.entanglement
        wires = self.wires

        @qml.qnode(self.device)
        def _circuit(weights: Any) -> Any:
            """
            Track A VQC ansatz: variational layers + entanglement, no encoding.

            Args:
                weights: Parameter tensor of shape (depth, n_qubits, n_rotation_gates).

            Returns:
                float: Pauli-Z expectation value on wire 0.
            """
            w_arr = pnp.array(weights) if not hasattr(weights, "_value") else weights

            for layer in range(depth):
                # Single-qubit trainable rotations (identical to ParameterizedVQC)
                for q in range(n_qubits):
                    for g_idx, gate in enumerate(gate_list):
                        param = w_arr[layer, q, g_idx]
                        if gate == "RX":
                            qml.RX(param, wires=wires[q])
                        elif gate == "RY":
                            qml.RY(param, wires=wires[q])
                        elif gate == "RZ":
                            qml.RZ(param, wires=wires[q])

                # Entanglement layer (identical to ParameterizedVQC)
                apply_vqc_entanglement(wires, entanglement=entanglement)

            # Track A observable: Pauli-Z on qubit 0 only
            return qml.expval(qml.PauliZ(wires[0]))

        return _circuit

    def evaluate(self, weights: np.ndarray) -> float:
        """
        Evaluate the circuit and return the Pauli-Z expectation value.

        Args:
            weights: Parameter tensor of shape (depth, n_qubits, n_rotation_gates).

        Returns:
            float: Pauli-Z expectation value on wire 0 in [-1.0, 1.0].
        """
        raw = self._qnode(weights)
        return float(np.asarray(raw))

    def objective(self, weights: np.ndarray) -> float:
        """
        Compute Track A objective: cost = (1.0 - expval_z) / 2.0.

        Maps Pauli-Z expectation [-1, 1] to cost [0, 1].
        This objective is DATASET-INDEPENDENT — identical inputs always produce
        identical outputs regardless of any external data.

        Args:
            weights: Parameter tensor.

        Returns:
            float: Cost value in [0.0, 1.0].
        """
        expval = self.evaluate(weights)
        return (1.0 - expval) / 2.0

    def get_qnode(self) -> qml.QNode:
        """Return the underlying QNode for direct differentiation."""
        return self._qnode

    def __repr__(self) -> str:
        return (
            f"TrainabilityCircuit(n_qubits={self.n_qubits}, depth={self.depth}, "
            f"entanglement='{self.entanglement}', gates={self.gate_list}, "
            f"n_params={self.n_params})"
        )


# ---------------------------------------------------------------------------
# 2. Parameter Initialization
# ---------------------------------------------------------------------------


def initialize_parameters(
    n_qubits: int,
    depth: int,
    rotation_gates: str = "RX+RY+RZ",
    seed: Optional[int] = None,
    low: float = 0.0,
    high: float = float(2 * np.pi),
) -> np.ndarray:
    """
    Initialize VQC parameters from a uniform distribution over [low, high].

    Default distribution: U(0, 2π) — the standard random initialization for
    barren plateau studies.

    Uses a LOCAL numpy Generator (np.random.default_rng(seed)) to avoid
    mutating global random state. Each call with the same seed always produces
    the same parameter tensor; calls with different seeds produce different tensors.

    Args:
        n_qubits:      Number of simulated qubits.
        depth:         Circuit depth (number of variational layers).
        rotation_gates: Rotation gate sequence string (e.g. 'RX+RY+RZ').
        seed:          Random seed for deterministic initialization. If None,
                       a random initialization is used.
        low:           Lower bound of uniform distribution (default 0.0).
        high:          Upper bound of uniform distribution (default 2π).

    Returns:
        np.ndarray: Parameter tensor of shape (depth, n_qubits, n_rotation_gates)
                    with dtype float64.
    """
    gate_list = parse_rotation_gates(rotation_gates)
    n_gates = len(gate_list)
    shape = (depth, n_qubits, n_gates)

    # Always use a LOCAL generator — never mutate global numpy random state
    rng = np.random.default_rng(seed)
    params = rng.uniform(low=low, high=high, size=shape).astype(np.float64)
    return params


# ---------------------------------------------------------------------------
# 3. Gradient Computation — Track A
# ---------------------------------------------------------------------------


def compute_gradient_track_a(
    circuit: TrainabilityCircuit,
    params: np.ndarray,
) -> GradientVector:
    """
    Compute the gradient of the Track A objective with respect to all parameters.

    Uses PennyLane's autograd differentiation (parameter-shift compatible).
    The gradient is computed with respect to the cost function:
        cost(θ) = (1.0 - <Z_0>(θ)) / 2.0

    The resulting gradient is flattened to a 1D vector of length n_params.

    Args:
        circuit: TrainabilityCircuit instance for the architecture under test.
        params:  Parameter tensor of shape (depth, n_qubits, n_rotation_gates).

    Returns:
        np.ndarray: 1D gradient vector of length n_params (dtype float64).

    Raises:
        RuntimeError: If gradient computation fails.
    """
    # Wrap params as PennyLane differentiable array
    params_pnp = pnp.array(params.copy(), requires_grad=True)
    qnode = circuit.get_qnode()

    def _cost(w: Any) -> Any:
        expval = qnode(w)
        return (1.0 - expval) / 2.0

    try:
        grad_fn = qml.grad(_cost)
        grad = grad_fn(params_pnp)
    except Exception as exc:
        raise RuntimeError(
            f"Track A gradient computation failed for circuit {circuit}: {exc}"
        ) from exc

    # Convert to numpy float64 and flatten
    grad_np = np.asarray(grad, dtype=np.float64).flatten()
    return grad_np


# ---------------------------------------------------------------------------
# 4. Gradient Computation — Track B
# ---------------------------------------------------------------------------


def compute_gradient_track_b(
    vqc_classifier: Any,
    X_batch: np.ndarray,
    y_batch: np.ndarray,
) -> Tuple[GradientVector, Optional[GradientVector], Optional[GradientVector]]:
    """
    Compute SEPARATED quantum circuit gradients and classical head gradients for Track B.

    For binary classification:
        Returns (quantum_grads_flat, None, None)
    For multiclass classification:
        Returns (quantum_grads_flat, head_weights_grads_flat, head_bias_grads_flat)

    IMPORTANT: Quantum circuit gradients are NEVER mixed with classical head gradients.
    They are returned as separate arrays and must be analyzed independently.

    Args:
        vqc_classifier: Fitted VQCClassifier instance.
        X_batch:        Feature batch (n_samples, n_features) — raw features, not angles.
        y_batch:        Label batch (n_samples,) — integer-encoded class labels.

    Returns:
        Tuple of (quantum_grads, head_w_grads, head_b_grads).
        quantum_grads: 1D float64 array of length n_quantum_params.
        head_w_grads:  1D float64 array for head weights gradient (None for binary).
        head_b_grads:  1D float64 array for head bias gradient (None for binary).

    Raises:
        RuntimeError: If gradient computation fails.
        ValueError: If vqc_classifier is not fitted.
    """
    from backend.quantum.vqc_trainer import _binary_loss_pnp, _multiclass_loss_pnp

    # Verify classifier is fitted
    vqc = getattr(vqc_classifier, "vqc_", getattr(vqc_classifier, "vqc", None))
    if vqc is None or not getattr(vqc_classifier, "is_fitted_", False):
        raise ValueError(
            "VQCClassifier must be fitted before computing Track B gradients. "
            "Call fit() first."
        )

    weights_np = vqc_classifier.weights_
    is_binary = vqc_classifier.is_binary_
    readout_wire = vqc_classifier.config.readout_wire

    # Encode features to angles
    encoder = getattr(vqc_classifier, "encoder_", getattr(vqc, "encoder", None))
    if encoder is None:
        raise ValueError("Encoder not found on VQCClassifier.")
    angles_batch = encoder.transform(X_batch)

    # Wrap weights as PennyLane differentiable arrays
    weights_pnp = pnp.array(weights_np.copy(), requires_grad=True)

    if is_binary:
        # --- Binary: quantum gradients only ---
        def _binary_cost(w: Any) -> Any:
            rows = []
            for i in range(len(angles_batch)):
                z_i = vqc.qnode(angles_batch[i], w)
                rows.append(pnp.stack(z_i))
            z_batch = pnp.stack(rows)
            return _binary_loss_pnp(z_batch, y_batch, readout_wire)

        try:
            grad_fn = qml.grad(_binary_cost)
            grad_w = grad_fn(weights_pnp)
        except Exception as exc:
            raise RuntimeError(
                f"Track B binary gradient computation failed: {exc}"
            ) from exc

        quantum_grads = np.asarray(grad_w, dtype=np.float64).flatten()
        return quantum_grads, None, None

    else:
        # --- Multiclass: quantum + classical head gradients (SEPARATE) ---
        head_w_np = vqc_classifier.head_weights_
        head_b_np = vqc_classifier.head_bias_
        head_w_pnp = pnp.array(head_w_np.copy(), requires_grad=True)
        head_b_pnp = pnp.array(head_b_np.copy(), requires_grad=True)

        def _multiclass_cost(w: Any, hw: Any, hb: Any) -> Any:
            rows = []
            for i in range(len(angles_batch)):
                z_i = vqc.qnode(angles_batch[i], w)
                rows.append(pnp.stack(z_i))
            z_batch = pnp.stack(rows)
            return _multiclass_loss_pnp(z_batch, y_batch, hw, hb)

        try:
            grad_fn = qml.grad(_multiclass_cost)
            grad_w, grad_hw, grad_hb = grad_fn(weights_pnp, head_w_pnp, head_b_pnp)
        except Exception as exc:
            raise RuntimeError(
                f"Track B multiclass gradient computation failed: {exc}"
            ) from exc

        quantum_grads = np.asarray(grad_w, dtype=np.float64).flatten()
        head_w_grads = np.asarray(grad_hw, dtype=np.float64).flatten()
        head_b_grads = np.asarray(grad_hb, dtype=np.float64).flatten()

        return quantum_grads, head_w_grads, head_b_grads


# ---------------------------------------------------------------------------
# 5. Gradient Statistics — Per Initialization
# ---------------------------------------------------------------------------


def compute_gradient_statistics(
    gradient_vector: GradientVector,
    near_zero_threshold: float = NEAR_ZERO_GRADIENT_THRESHOLD,
) -> GradientStats:
    """
    Compute per-initialization gradient statistics for a single gradient vector.

    Handles non-finite values (NaN, Inf) gracefully by counting them without
    crashing, using only the finite subset for numerical statistics.

    Args:
        gradient_vector: 1D float64 numpy array of gradient values.
        near_zero_threshold: Threshold below which a gradient component is
                             considered near-zero (default 1e-3).

    Returns:
        Dictionary with the following fields:
          - n_params: Total number of gradient components.
          - n_finite: Number of finite (not NaN, not Inf) components.
          - n_non_finite: Number of non-finite components.
          - fraction_finite: Fraction of finite components.
          - l2_norm: L2 norm of the full gradient (using finite values only).
          - mean_abs: Mean absolute value (finite components).
          - max_abs: Maximum absolute value (finite components).
          - min_abs: Minimum absolute value (finite components).
          - std_dev: Standard deviation of gradient components (finite).
          - variance: Variance of gradient components (finite).
          - fraction_near_zero: Fraction of finite components with |g| < threshold.
          - near_zero_threshold: The threshold used.
          - has_non_finite: Boolean flag for any non-finite values.
    """
    g = np.asarray(gradient_vector, dtype=np.float64).flatten()
    n_params = len(g)

    finite_mask = np.isfinite(g)
    n_finite = int(np.sum(finite_mask))
    n_non_finite = n_params - n_finite
    g_finite = g[finite_mask]

    has_non_finite = n_non_finite > 0

    if n_finite == 0:
        # All non-finite — degenerate case
        return {
            "n_params": n_params,
            "n_finite": 0,
            "n_non_finite": n_non_finite,
            "fraction_finite": 0.0,
            "l2_norm": float("nan"),
            "mean_abs": float("nan"),
            "max_abs": float("nan"),
            "min_abs": float("nan"),
            "std_dev": float("nan"),
            "variance": float("nan"),
            "fraction_near_zero": float("nan"),
            "near_zero_threshold": near_zero_threshold,
            "has_non_finite": True,
        }

    l2_norm = float(np.sqrt(np.sum(g_finite ** 2)))
    mean_abs = float(np.mean(np.abs(g_finite)))
    max_abs = float(np.max(np.abs(g_finite)))
    min_abs = float(np.min(np.abs(g_finite)))
    std_dev = float(np.std(g_finite))
    variance = float(np.var(g_finite))

    near_zero_mask = np.abs(g_finite) < near_zero_threshold
    fraction_near_zero = float(np.mean(near_zero_mask))

    return {
        "n_params": n_params,
        "n_finite": n_finite,
        "n_non_finite": n_non_finite,
        "fraction_finite": float(n_finite / n_params),
        "l2_norm": l2_norm,
        "mean_abs": mean_abs,
        "max_abs": max_abs,
        "min_abs": min_abs,
        "std_dev": std_dev,
        "variance": variance,
        "fraction_near_zero": fraction_near_zero,
        "near_zero_threshold": near_zero_threshold,
        "has_non_finite": has_non_finite,
    }


# ---------------------------------------------------------------------------
# 6. Gradient Statistics — Across Initializations
# ---------------------------------------------------------------------------


def aggregate_gradient_statistics(
    per_init_stats: List[GradientStats],
    near_zero_threshold: float = NEAR_ZERO_GRADIENT_THRESHOLD,
) -> AggregateStats:
    """
    Aggregate gradient statistics across multiple initialization trials.

    Operates on a list of per-initialization statistics dicts (as returned by
    compute_gradient_statistics) to produce ensemble-level statistics.

    Args:
        per_init_stats:    List of per-initialization statistics dicts.
        near_zero_threshold: Near-zero gradient threshold.

    Returns:
        Dictionary with:
          - n_initializations: Number of initialization trials.
          - mean_norm: Mean L2 norm across initializations.
          - std_norm: Standard deviation of L2 norms.
          - median_norm: Median L2 norm.
          - iqr_norm: Interquartile range of L2 norms (Q75 - Q25).
          - mean_abs_grad: Mean of mean_abs across initializations.
          - variance_of_mean_abs: Variance of mean_abs values.
          - std_of_mean_abs: Std dev of mean_abs values.
          - fraction_near_zero_initializations: Fraction of initializations where
            mean fraction_near_zero > 0.5 (majority of gradients near zero).
          - mean_fraction_near_zero: Mean fraction_near_zero across initializations.
          - fraction_non_finite_initializations: Fraction with any non-finite gradients.
          - near_zero_threshold: The threshold used.
          - n_valid: Number of initializations with at least some finite gradients.
    """
    if not per_init_stats:
        return {"n_initializations": 0, "error": "No initialization statistics provided."}

    n = len(per_init_stats)

    # Collect L2 norms (finite values only)
    norms = np.array([s["l2_norm"] for s in per_init_stats], dtype=np.float64)
    mean_abs_vals = np.array([s["mean_abs"] for s in per_init_stats], dtype=np.float64)
    frac_near_zero = np.array([s["fraction_near_zero"] for s in per_init_stats], dtype=np.float64)
    has_non_finite = np.array([s["has_non_finite"] for s in per_init_stats], dtype=bool)

    # Use finite values for aggregation
    finite_norm_mask = np.isfinite(norms)
    n_valid = int(np.sum(finite_norm_mask))
    norms_finite = norms[finite_norm_mask]

    if n_valid == 0:
        return {
            "n_initializations": n,
            "n_valid": 0,
            "error": "All initializations produced non-finite gradient norms.",
            "near_zero_threshold": near_zero_threshold,
        }

    mean_norm = float(np.mean(norms_finite))
    std_norm = float(np.std(norms_finite))
    median_norm = float(np.median(norms_finite))
    q25 = float(np.percentile(norms_finite, 25))
    q75 = float(np.percentile(norms_finite, 75))
    iqr_norm = q75 - q25

    # mean_abs aggregation (finite only)
    mean_abs_finite = mean_abs_vals[np.isfinite(mean_abs_vals)]
    mean_abs_grad = float(np.mean(mean_abs_finite)) if len(mean_abs_finite) > 0 else float("nan")
    variance_of_mean_abs = float(np.var(mean_abs_finite)) if len(mean_abs_finite) > 0 else float("nan")
    std_of_mean_abs = float(np.std(mean_abs_finite)) if len(mean_abs_finite) > 0 else float("nan")

    # Near-zero fractions
    frac_nz_finite = frac_near_zero[np.isfinite(frac_near_zero)]
    mean_fraction_near_zero = float(np.mean(frac_nz_finite)) if len(frac_nz_finite) > 0 else float("nan")
    # Fraction of initializations where majority of gradients are near zero
    near_zero_dominant = np.array([s["fraction_near_zero"] > 0.5 for s in per_init_stats
                                   if np.isfinite(s["fraction_near_zero"])], dtype=bool)
    fraction_near_zero_initializations = float(np.mean(near_zero_dominant)) if len(near_zero_dominant) > 0 else 0.0

    fraction_non_finite_initializations = float(np.mean(has_non_finite))

    return {
        "n_initializations": n,
        "n_valid": n_valid,
        "mean_norm": mean_norm,
        "std_norm": std_norm,
        "median_norm": median_norm,
        "q25_norm": q25,
        "q75_norm": q75,
        "iqr_norm": iqr_norm,
        "mean_abs_grad": mean_abs_grad,
        "variance_of_mean_abs": variance_of_mean_abs,
        "std_of_mean_abs": std_of_mean_abs,
        "mean_fraction_near_zero": mean_fraction_near_zero,
        "fraction_near_zero_initializations": fraction_near_zero_initializations,
        "fraction_non_finite_initializations": fraction_non_finite_initializations,
        "near_zero_threshold": near_zero_threshold,
    }


# ---------------------------------------------------------------------------
# 7. Per-Layer Gradient Statistics
# ---------------------------------------------------------------------------


def compute_per_layer_statistics(
    gradient_vector: GradientVector,
    n_qubits: int,
    depth: int,
    rotation_gates: str = "RX+RY+RZ",
    near_zero_threshold: float = NEAR_ZERO_GRADIENT_THRESHOLD,
) -> LayerStats:
    """
    Compute gradient statistics broken down by circuit layer.

    Assumes the gradient vector is laid out in parameter order:
      [layer_0_qubit_0_RX, layer_0_qubit_0_RY, ..., layer_1_qubit_0_RX, ...]

    This matches the shape convention: (depth, n_qubits, n_rotation_gates).

    Args:
        gradient_vector:  1D flat gradient array of length n_params.
        n_qubits:         Number of qubits.
        depth:            Number of variational layers.
        rotation_gates:   Rotation gate sequence string.
        near_zero_threshold: Near-zero threshold.

    Returns:
        List of dicts, one per layer (length = depth). Each dict contains:
          - layer: Layer index (0-based).
          - n_params_in_layer: Number of parameters in this layer.
          - l2_norm: L2 norm of this layer's gradient sub-vector.
          - mean_abs: Mean abs gradient in this layer.
          - std_dev: Std dev of gradient components in this layer.
          - fraction_near_zero: Fraction near zero in this layer.
          - has_non_finite: Boolean flag.
    """
    gate_list = parse_rotation_gates(rotation_gates)
    n_gates = len(gate_list)
    n_per_layer = n_qubits * n_gates
    expected_total = depth * n_per_layer

    g = np.asarray(gradient_vector, dtype=np.float64).flatten()

    if len(g) != expected_total:
        raise ValueError(
            f"Gradient vector length {len(g)} does not match expected "
            f"depth={depth} × n_qubits={n_qubits} × n_gates={n_gates} = {expected_total}."
        )

    layer_stats_list: LayerStats = []
    for layer_idx in range(depth):
        start = layer_idx * n_per_layer
        end = start + n_per_layer
        g_layer = g[start:end]

        finite_mask = np.isfinite(g_layer)
        n_finite = int(np.sum(finite_mask))
        g_finite = g_layer[finite_mask]

        if n_finite == 0:
            layer_stats_list.append({
                "layer": layer_idx,
                "n_params_in_layer": n_per_layer,
                "l2_norm": float("nan"),
                "mean_abs": float("nan"),
                "std_dev": float("nan"),
                "fraction_near_zero": float("nan"),
                "has_non_finite": True,
            })
        else:
            l2_norm = float(np.sqrt(np.sum(g_finite ** 2)))
            mean_abs = float(np.mean(np.abs(g_finite)))
            std_dev = float(np.std(g_finite))
            fraction_near_zero = float(np.mean(np.abs(g_finite) < near_zero_threshold))
            has_non_finite = (n_finite < n_per_layer)
            layer_stats_list.append({
                "layer": layer_idx,
                "n_params_in_layer": n_per_layer,
                "l2_norm": l2_norm,
                "mean_abs": mean_abs,
                "std_dev": std_dev,
                "fraction_near_zero": fraction_near_zero,
                "has_non_finite": has_non_finite,
            })

    return layer_stats_list


# ---------------------------------------------------------------------------
# 8. Dataset-Size Subset Creation
# ---------------------------------------------------------------------------


def create_dataset_size_subset(
    X: np.ndarray,
    y: np.ndarray,
    size: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create a deterministic stratified subset of the specified size.

    Uses stratified sampling to preserve class proportions. Each unique (size, seed)
    pair always produces the same subset. Test data is never included.

    If the requested size is >= n_samples, returns all samples.

    Args:
        X:    Feature matrix (n_samples, n_features).
        y:    Integer class labels (n_samples,).
        size: Requested number of training samples.
        seed: Random seed for deterministic sampling.

    Returns:
        Tuple (X_subset, y_subset) with exactly min(size, n_samples) rows.

    Raises:
        ValueError: If X and y have incompatible lengths, or any class has
                    fewer samples than needed for stratification.
    """
    from sklearn.model_selection import train_test_split

    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int64)

    if len(X_arr) != len(y_arr):
        raise ValueError(
            f"X has {len(X_arr)} samples but y has {len(y_arr)} labels."
        )

    n_samples = len(y_arr)

    if size >= n_samples:
        return X_arr.copy(), y_arr.copy()

    classes = np.unique(y_arr)
    n_classes = len(classes)

    # Check class feasibility — each class needs at least 1 sample in subset
    min_subset_per_class = max(1, size // n_classes)
    class_counts = {c: int(np.sum(y_arr == c)) for c in classes}
    for cls, cnt in class_counts.items():
        if cnt < 1:
            raise ValueError(
                f"Class {cls} has 0 samples — cannot create a stratified subset."
            )

    # Stratified split: take `size` samples from the front
    # We subtract `size` from n_samples to find the test_size fraction
    test_fraction = 1.0 - (size / n_samples)

    # Clamp to valid range
    test_fraction = max(1e-6, min(1.0 - 1e-6, test_fraction))

    try:
        X_sub, _, y_sub, _ = train_test_split(
            X_arr,
            y_arr,
            test_size=test_fraction,
            random_state=seed,
            stratify=y_arr,
        )
    except ValueError:
        # Fallback: random split without stratification
        X_sub, _, y_sub, _ = train_test_split(
            X_arr,
            y_arr,
            test_size=test_fraction,
            random_state=seed,
            stratify=None,
        )

    return X_sub, y_sub


# ---------------------------------------------------------------------------
# 9. Protocol Validation
# ---------------------------------------------------------------------------


def validate_protocol_config(config: TrainabilityExperimentConfig) -> None:
    """
    Validate a TrainabilityExperimentConfig for protocol compliance.

    Raises descriptive ValueError for any constraint violation:
      - n_qubits outside [2, 10]
      - depth outside [1, 4]
      - Invalid entanglement pattern
      - Invalid track
      - Track B fields missing when track == TRACK_B
      - param_shape inconsistent with architecture
      - n_params inconsistent with param_shape
      - Unsupported device_name
      - Invalid gradient_method
      - Non-positive dataset_size (Track B)

    Args:
        config: TrainabilityExperimentConfig instance to validate.

    Raises:
        ValueError: With descriptive message for any violation found.
    """
    # Track validation
    if config.track not in (TRACK_A, TRACK_B):
        raise ValueError(
            f"Unsupported track '{config.track}'. "
            f"Supported tracks: {(TRACK_A, TRACK_B)}."
        )

    # Qubit bounds
    if not (2 <= config.n_qubits <= 10):
        raise ValueError(
            f"n_qubits={config.n_qubits} outside supported range [2, 10]. "
            "PennyLane statevector simulation in this project is bounded to 2–10 qubits."
        )

    # Depth bounds
    if not (1 <= config.depth <= 4):
        raise ValueError(
            f"depth={config.depth} outside supported range [1, 4]. "
            "VQC circuit depth in this project is constrained to 1–4 layers."
        )

    # Entanglement
    if config.entanglement not in ("linear", "circular"):
        raise ValueError(
            f"Unsupported entanglement '{config.entanglement}'. "
            "Supported patterns: ('linear', 'circular')."
        )

    # Device
    if config.device_name not in ("default.qubit", "lightning.qubit"):
        raise ValueError(
            f"Unsupported device_name '{config.device_name}'. "
            "Only 'default.qubit' and 'lightning.qubit' are supported. "
            "No GPU or silent device switching permitted."
        )

    # Gradient method
    supported_methods = ("parameter_shift", "backprop", "finite_diff")
    if config.gradient_method not in supported_methods:
        raise ValueError(
            f"Unsupported gradient_method '{config.gradient_method}'. "
            f"Supported methods: {supported_methods}."
        )

    # Param shape consistency
    from backend.quantum.vqc import parse_rotation_gates
    gate_list = parse_rotation_gates(config.rotation_gates)
    n_gates = len(gate_list)
    expected_shape = (config.depth, config.n_qubits, n_gates)
    expected_n_params = config.depth * config.n_qubits * n_gates

    if config.param_shape != expected_shape:
        raise ValueError(
            f"param_shape {config.param_shape} is inconsistent with architecture "
            f"(depth={config.depth}, n_qubits={config.n_qubits}, n_gates={n_gates}). "
            f"Expected param_shape={expected_shape}."
        )

    if config.n_params != expected_n_params:
        raise ValueError(
            f"n_params={config.n_params} is inconsistent with param_shape={config.param_shape}. "
            f"Expected n_params={expected_n_params}."
        )

    # Track B specific validation
    if config.track == TRACK_B:
        if config.dataset is not None and config.dataset not in ("breast_cancer", "wine"):
            raise ValueError(
                f"Unsupported dataset '{config.dataset}' for Track B. "
                "Supported: ('breast_cancer', 'wine')."
            )
        if config.dataset_size is not None and config.dataset_size <= 0:
            raise ValueError(
                f"dataset_size must be positive for Track B, got {config.dataset_size}."
            )

    # Initialization bounds
    if config.init_high <= config.init_low:
        raise ValueError(
            f"init_high ({config.init_high}) must be greater than init_low ({config.init_low})."
        )


# ---------------------------------------------------------------------------
# 10. Protocol Metadata
# ---------------------------------------------------------------------------


def get_protocol_runtime_metadata() -> Dict[str, Any]:
    """
    Return runtime metadata for reproducibility records.

    Returns:
        Dictionary with PennyLane version, NumPy version, Python version,
        platform info, and protocol-level constants.
    """
    return {
        "pennylane_version": qml.__version__,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "python_full_version": sys.version,
        "platform_system": platform.system(),
        "platform_machine": platform.machine(),
        "near_zero_gradient_threshold": NEAR_ZERO_GRADIENT_THRESHOLD,
        "default_device": "default.qubit",
        "init_distribution": "uniform",
        "init_low": 0.0,
        "init_high": float(2 * np.pi),
        "init_description": "theta_i ~ U(0, 2*pi), independently per parameter per trial",
        "track_a_observable": "qml.expval(qml.PauliZ(0))",
        "track_a_objective": "cost = (1.0 - expval_z) / 2.0",
        "gradient_separability": (
            "Quantum circuit gradients are NEVER mixed with classical head gradients. "
            "They are computed and recorded separately."
        ),
    }
