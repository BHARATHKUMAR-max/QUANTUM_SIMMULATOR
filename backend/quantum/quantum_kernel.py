"""
backend/quantum/quantum_kernel.py
=================================
Quantum Fidelity Kernel and Quantum Feature Map module for QML Benchmark Studio.

Implements the quantum fidelity kernel for Quantum Kernel Support Vector Machines (QSVM):
    K(x_i, x_j) = |<phi(x_i) | phi(x_j)>|^2 = |<0| U_phi(x_i)^dagger U_phi(x_j) |0>|^2

Where:
    - x_i, x_j are classical feature vectors.
    - |phi(x)> = U_phi(x)|0> is the quantum state produced by the quantum feature map.
    - K(x_i, x_j) is the squared magnitude of the quantum state overlap (fidelity).

Key Mathematical Properties:
----------------------------
1. Symmetry: K(x_i, x_j) = K(x_j, x_i) for all x_i, x_j.
2. Self-Kernel / Normalization: K(x_i, x_i) = 1.0.
3. Bounded Numerical Range: 0.0 <= K(x_i, x_j) <= 1.0.
4. Positive Semidefinite (PSD): Gram matrix K(X, X) is positive semidefinite by the
   Schur Product Theorem (Hadamard product of the PSD state Gram matrix with its conjugate).

Architectural Invariants & Constraints:
---------------------------------------
- Supported Qubits: 2 to 10 (MIN_QUBITS=2, MAX_QUBITS=10), strictly enforced.
- Feature Dimensions: n_features must strictly equal n_qubits. Silent truncation or
  zero-padding is strictly rejected.
- Modular Design: Feature map construction is strictly decoupled from kernel evaluation.
- Hardware Reality: Evaluated via classical simulation on PennyLane 'default.qubit' or
  'lightning.qubit'. No quantum speedup or GPU acceleration is claimed.
"""

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import pennylane as qml

from backend.data.schemas import MAX_QUBITS, MIN_QUBITS
from backend.quantum.device import DEFAULT_DEVICE, SUPPORTED_DEVICES, DeviceConfig, create_quantum_device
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


# ---------------------------------------------------------------------------
# 1. Quantum Kernel Configuration
# ---------------------------------------------------------------------------

@dataclass
class QuantumKernelConfig:
    """
    Configuration specification for the Quantum Fidelity Kernel and Feature Map.

    Attributes:
        n_qubits: Number of qubits (wires), must be in [2, 10].
        feature_map: Type of quantum feature map ('zz' or 'z'). Default 'zz'.
        entanglement: Two-qubit entanglement pattern ('linear' or 'circular').
        scaling_range: Optional feature scaling range (s_min, s_max) applied during fit.
        rotation_scaling: Multiplier for single-qubit data rotations. Default 2.0.
        device_name: PennyLane device identifier ('default.qubit' or 'lightning.qubit').
        seed: Optional random seed for reproducible sampling (shots).
        reps: Number of feature map repetitions / layers (default 1).
        interaction_type: Two-qubit ZZ interaction phase formula ('havlicek' or 'product').
    """
    n_qubits: int = 4
    feature_map: str = DEFAULT_FEATURE_MAP
    entanglement: str = DEFAULT_ENTANGLEMENT
    scaling_range: Optional[Tuple[float, float]] = None
    rotation_scaling: float = 2.0
    device_name: str = DEFAULT_DEVICE
    seed: Optional[int] = None
    reps: int = 1
    interaction_type: str = DEFAULT_INTERACTION

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Strictly validate configuration parameters."""
        if isinstance(self.n_qubits, bool) or not isinstance(self.n_qubits, int):
            raise TypeError(f"n_qubits must be an integer, got {type(self.n_qubits).__name__}.")

        if not (MIN_QUBITS <= self.n_qubits <= MAX_QUBITS):
            raise ValueError(
                f"n_qubits={self.n_qubits} is outside supported range [{MIN_QUBITS}, {MAX_QUBITS}]. "
                "Quantum statevector simulation in this project is strictly bounded to 2–10 qubits."
            )

        if not isinstance(self.feature_map, str):
            raise TypeError(f"feature_map must be a string, got {type(self.feature_map).__name__}.")
        fm = self.feature_map.strip().lower()
        if fm not in VALID_FEATURE_MAPS:
            raise ValueError(f"Unsupported feature_map '{self.feature_map}'. Supported: {sorted(VALID_FEATURE_MAPS)}.")
        self.feature_map = fm

        if not isinstance(self.entanglement, str):
            raise TypeError(f"entanglement must be a string, got {type(self.entanglement).__name__}.")
        ent = self.entanglement.strip().lower()
        if ent not in VALID_ENTANGLEMENTS:
            raise ValueError(f"Unsupported entanglement '{self.entanglement}'. Supported: {sorted(VALID_ENTANGLEMENTS)}.")
        self.entanglement = ent

        if not isinstance(self.interaction_type, str):
            raise TypeError(f"interaction_type must be a string, got {type(self.interaction_type).__name__}.")
        it = self.interaction_type.strip().lower()
        if it not in VALID_INTERACTIONS:
            raise ValueError(f"Unsupported interaction_type '{self.interaction_type}'. Supported: {sorted(VALID_INTERACTIONS)}.")
        self.interaction_type = it

        if self.scaling_range is not None:
            if not (isinstance(self.scaling_range, (tuple, list)) and len(self.scaling_range) == 2):
                raise TypeError("scaling_range must be a tuple of two numbers (s_min, s_max).")
            s_min, s_max = float(self.scaling_range[0]), float(self.scaling_range[1])
            if s_min >= s_max:
                raise ValueError(f"scaling_range must have s_min < s_max, got ({s_min}, {s_max}).")
            self.scaling_range = (s_min, s_max)

        if isinstance(self.rotation_scaling, bool) or not isinstance(self.rotation_scaling, (int, float)):
            raise TypeError(f"rotation_scaling must be a float, got {type(self.rotation_scaling).__name__}.")
        if self.rotation_scaling <= 0:
            raise ValueError(f"rotation_scaling must be positive, got {self.rotation_scaling}.")
        self.rotation_scaling = float(self.rotation_scaling)

        if not isinstance(self.device_name, str):
            raise TypeError(f"device_name must be a string, got {type(self.device_name).__name__}.")
        dev_norm = self.device_name.strip().lower()
        if dev_norm not in SUPPORTED_DEVICES:
            raise ValueError(f"Unsupported device_name '{self.device_name}'. Supported: {sorted(SUPPORTED_DEVICES)}.")
        self.device_name = dev_norm

        if self.seed is not None:
            if isinstance(self.seed, bool) or not isinstance(self.seed, int):
                raise TypeError(f"seed must be an integer, got {type(self.seed).__name__}.")

        if isinstance(self.reps, bool) or not isinstance(self.reps, int):
            raise TypeError(f"reps must be an integer, got {type(self.reps).__name__}.")
        if self.reps < 1:
            raise ValueError(f"reps must be >= 1, got {self.reps}.")

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Optional[Union[Dict[str, Any], "QuantumKernelConfig"]]) -> "QuantumKernelConfig":
        """Construct QuantumKernelConfig from dict or instance."""
        if data is None:
            return cls()
        if isinstance(data, cls):
            data.validate()
            return data
        return cls(**dict(data))


# ---------------------------------------------------------------------------
# 2. Re-exported Feature Map Architecture (Day 30)
# ---------------------------------------------------------------------------
# The core feature map implementations (build_zz_feature_map, build_z_feature_map,
# get_entanglement_pairs, ZZFeatureMap, ZZFeatureMapConfig) are defined in
# backend.quantum.feature_maps and imported here for backward compatibility.


# ---------------------------------------------------------------------------
# 3. Quantum Fidelity Kernel Engine
# ---------------------------------------------------------------------------

class QuantumFidelityKernel:
    """
    Quantum Fidelity Kernel evaluator for Quantum Kernel Support Vector Machines.

    Computes:
        K(x_i, x_j) = |<phi(x_i) | phi(x_j)>|^2 = |<0| U_phi(x_i)^dagger U_phi(x_j) |0>|^2

    Supports both:
        1. Single-pair fidelity: compute_kernel(x1, x2)
        2. Symmetric Gram matrix: transform(X)
        3. Rectangular cross-kernel: compute_matrix(X1, X2)
    """

    def __init__(
        self,
        config: Optional[Union[QuantumKernelConfig, Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> None:
        if config is not None:
            self.config = QuantumKernelConfig.from_dict(config)
        else:
            self.config = QuantumKernelConfig(**kwargs)

        self.n_qubits = self.config.n_qubits
        self.device = create_quantum_device(
            device_name=self.config.device_name,
            wires=self.n_qubits,
            shots=None,  # Exact analytic statevector simulation
            seed=self.config.seed,
        )

        # Feature scaling fitted parameters
        self.is_fitted_ = False
        self.x_min_: Optional[np.ndarray] = None
        self.x_max_: Optional[np.ndarray] = None

        # Reusable feature map instance (Day 30 integration)
        if self.config.feature_map == "zz":
            self._feature_map_instance: Optional[ZZFeatureMap] = ZZFeatureMap(
                config=ZZFeatureMapConfig(
                    n_qubits=self.config.n_qubits,
                    reps=self.config.reps,
                    entanglement=self.config.entanglement,
                    interaction_type=self.config.interaction_type,
                    rotation_scaling=self.config.rotation_scaling,
                    scaling_range=self.config.scaling_range,
                    device_name=self.config.device_name,
                    seed=self.config.seed,
                )
            )
        else:
            self._feature_map_instance = None

        # Build QNodes
        self._build_qnodes()

    def _build_feature_map_ops(self, x: np.ndarray) -> None:
        """Emit feature map operations according to configuration."""
        if self.config.feature_map == "zz":
            build_zz_feature_map(
                x=x,
                n_qubits=self.n_qubits,
                entanglement=self.config.entanglement,
                rotation_scaling=self.config.rotation_scaling,
                reps=self.config.reps,
                interaction_type=self.config.interaction_type,
            )
        elif self.config.feature_map == "z":
            build_z_feature_map(
                x=x,
                n_qubits=self.n_qubits,
                rotation_scaling=self.config.rotation_scaling,
                reps=self.config.reps,
            )
        else:
            raise ValueError(f"Unknown feature map '{self.config.feature_map}'.")

    def _build_qnodes(self) -> None:
        """Construct PennyLane QNodes for state extraction and adjoint circuit evaluation."""
        # 1. Statevector QNode: produces |phi(x)>
        @qml.qnode(self.device, diff_method=None)
        def _state_qnode(x: np.ndarray):
            self._build_feature_map_ops(x)
            return qml.state()

        self._state_qnode = _state_qnode

        # 2. Adjoint Circuit QNode: evaluates |<0| U(x1)^dagger U(x2) |0>|^2 via P(|0...0>)
        @qml.qnode(self.device, diff_method=None)
        def _adjoint_qnode(x1: np.ndarray, x2: np.ndarray):
            self._build_feature_map_ops(x2)
            qml.adjoint(self._build_feature_map_ops)(x1)
            return qml.probs(wires=range(self.n_qubits))

        self._adjoint_qnode = _adjoint_qnode

    def _validate_input_vector(self, x: Any, name: str = "x") -> np.ndarray:
        """Validate a single feature vector."""
        if isinstance(x, pd.Series):
            arr = x.to_numpy(dtype=float)
        elif isinstance(x, (list, tuple)):
            arr = np.asarray(x, dtype=float)
        elif isinstance(x, np.ndarray):
            arr = x.astype(float)
        else:
            raise TypeError(f"{name} must be a numpy array, pandas Series, or sequence of floats.")

        if arr.ndim != 1:
            arr = arr.ravel()

        if len(arr) != self.n_qubits:
            raise ValueError(
                f"Feature dimension mismatch for {name}: expected {self.n_qubits} features "
                f"for {self.n_qubits} qubits, but received {len(arr)} features. "
                "Silent feature truncation or zero-padding is strictly forbidden."
            )

        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values (NaN or Inf).")

        return arr

    def _validate_input_matrix(self, X: Any, name: str = "X") -> np.ndarray:
        """Validate a 2D feature matrix."""
        if isinstance(X, pd.DataFrame):
            arr = X.to_numpy(dtype=float)
        elif isinstance(X, (list, tuple)):
            arr = np.asarray(X, dtype=float)
        elif isinstance(X, np.ndarray):
            arr = X.astype(float)
        else:
            raise TypeError(f"{name} must be a numpy 2D array, pandas DataFrame, or list of lists.")

        if arr.ndim != 2:
            raise ValueError(f"{name} must be a 2D matrix, got shape {arr.shape}.")

        if arr.shape[1] != self.n_qubits:
            raise ValueError(
                f"Feature dimension mismatch for {name}: expected {self.n_qubits} columns "
                f"for {self.n_qubits} qubits, but received {arr.shape[1]} columns. "
                "Silent feature truncation or zero-padding is strictly forbidden."
            )

        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values (NaN or Inf).")

        return arr

    def _apply_scaling(self, X: np.ndarray) -> np.ndarray:
        """Apply min-max scaling to configured scaling_range if enabled and fitted."""
        if self.config.scaling_range is None:
            return X

        if not self.is_fitted_ or self.x_min_ is None or self.x_max_ is None:
            return X

        s_min, s_max = self.config.scaling_range
        span = self.x_max_ - self.x_min_
        # Avoid division by zero for constant features
        span_safe = np.where(span > 1e-12, span, 1.0)
        norm = (X - self.x_min_) / span_safe
        scaled = s_min + norm * (s_max - s_min)
        # For constant features, assign midpoint
        const_mask = span <= 1e-12
        if np.any(const_mask):
            scaled[..., const_mask] = (s_min + s_max) / 2.0

        return np.clip(scaled, s_min, s_max)

    def fit(self, X: Union[np.ndarray, pd.DataFrame], y: Optional[Any] = None) -> "QuantumFidelityKernel":
        """
        Validate input dimensions and prepare feature-map scaling parameters.

        No supervised fitting is performed. If scaling_range is configured,
        min and max values per feature are recorded from X (zero leakage).

        Args:
            X: Training feature matrix (n_samples, n_qubits).
            y: Ignored (interface compatibility).

        Returns:
            self: The fitted kernel instance.
        """
        arr = self._validate_input_matrix(X, name="X_train")

        if self.config.scaling_range is not None:
            self.x_min_ = np.min(arr, axis=0)
            self.x_max_ = np.max(arr, axis=0)

        self.is_fitted_ = True
        return self

    def compute_kernel(
        self,
        x1: Union[np.ndarray, Sequence[float]],
        x2: Union[np.ndarray, Sequence[float]],
        method: str = "statevector",
    ) -> float:
        """
        Calculate individual quantum fidelity between two feature vectors:
            K(x1, x2) = |<phi(x1) | phi(x2)>|^2

        Args:
            x1: First feature vector (length n_qubits).
            x2: Second feature vector (length n_qubits).
            method: 'statevector' (fast state overlap) or 'circuit' / 'adjoint' (transition probability).

        Returns:
            float: Fidelity kernel value in [0.0, 1.0].
        """
        arr1 = self._validate_input_vector(x1, name="x1")
        arr2 = self._validate_input_vector(x2, name="x2")

        if self.config.scaling_range is not None and self.is_fitted_:
            arr1 = self._apply_scaling(arr1[np.newaxis, :])[0]
            arr2 = self._apply_scaling(arr2[np.newaxis, :])[0]

        if method in ("circuit", "adjoint"):
            probs = self._adjoint_qnode(arr1, arr2)
            val = float(probs[0])
        else:
            # Statevector overlap: |<psi1 | psi2>|^2
            s1 = self._state_qnode(arr1)
            s2 = self._state_qnode(arr2)
            val = float(np.abs(np.vdot(s1, s2)) ** 2)

        # Enforce valid range within floating-point tolerance
        val = max(0.0, min(1.0, val))
        return float(val)

    def transform(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """
        Compute the symmetric training-style Gram matrix K(X, X).

        Properties:
            - Output shape is (N, N).
            - Diagonal entries are exactly 1.0 (self-kernel).
            - Exactly symmetric: K = K.T.
            - Positive semidefinite (Schur Product Theorem).

        Args:
            X: Input feature matrix (n_samples, n_qubits).

        Returns:
            np.ndarray: Gram matrix of shape (n_samples, n_samples).
        """
        arr = self._validate_input_matrix(X, name="X")
        if self.config.scaling_range is not None and self.is_fitted_:
            arr = self._apply_scaling(arr)

        n_samples = len(arr)
        if n_samples == 0:
            return np.empty((0, 0), dtype=float)

        # Compute quantum statevector for each sample (O(N) circuit evaluations)
        states = np.array([self._state_qnode(arr[i]) for i in range(n_samples)])

        # Compute inner product matrix: A_ij = <psi_i | psi_j>
        # states is shape (N, 2^n)
        inner_products = states @ states.conj().T

        # Fidelity is squared magnitude: K_ij = |A_ij|^2
        gram = np.abs(inner_products) ** 2

        # Symmetrize to eliminate any 1e-16 floating-point asymmetry
        gram = 0.5 * (gram + gram.T)

        # Enforce exact unit diagonal
        np.fill_diagonal(gram, 1.0)

        # Ensure all entries are bounded in [0.0, 1.0]
        np.clip(gram, 0.0, 1.0, out=gram)

        return gram

    def compute_matrix(
        self,
        X1: Union[np.ndarray, pd.DataFrame],
        X2: Union[np.ndarray, pd.DataFrame],
    ) -> np.ndarray:
        """
        Compute rectangular cross-kernel matrix K(X1, X2).

        Properties:
            - Output shape is (m, n) where m = len(X1), n = len(X2).
            - Transpose symmetry: K(X1, X2) = K(X2, X1).T.
            - All entries in [0.0, 1.0].

        Args:
            X1: First feature matrix of shape (m, n_qubits).
            X2: Second feature matrix of shape (n, n_qubits).

        Returns:
            np.ndarray: Cross-kernel matrix of shape (m, n).
        """
        arr1 = self._validate_input_matrix(X1, name="X1")
        arr2 = self._validate_input_matrix(X2, name="X2")

        if self.config.scaling_range is not None and self.is_fitted_:
            arr1 = self._apply_scaling(arr1)
            arr2 = self._apply_scaling(arr2)

        m, n = len(arr1), len(arr2)
        if m == 0 or n == 0:
            return np.empty((m, n), dtype=float)

        # Extract statevectors for both sets
        states1 = np.array([self._state_qnode(arr1[i]) for i in range(m)])
        states2 = np.array([self._state_qnode(arr2[j]) for j in range(n)])

        # Cross inner product: (m, 2^n) @ (2^n, n) = (m, n)
        inner_products = states1 @ states2.conj().T
        cross_kernel = np.abs(inner_products) ** 2

        np.clip(cross_kernel, 0.0, 1.0, out=cross_kernel)
        return cross_kernel

    def get_config(self) -> Dict[str, Any]:
        """Return serializable dictionary of kernel configuration."""
        d = self.config.to_dict()
        d["fitted"] = self.is_fitted_
        d["backend"] = "PennyLane"
        return d

    @property
    def feature_map(self) -> Optional[ZZFeatureMap]:
        """Return the underlying ZZFeatureMap instance if using 'zz' feature map."""
        return getattr(self, "_feature_map_instance", None)


__all__ = [
    "QuantumKernelConfig",
    "QuantumFidelityKernel",
    "ZZFeatureMap",
    "ZZFeatureMapConfig",
    "build_zz_feature_map",
    "build_z_feature_map",
    "get_entanglement_pairs",
    "DEFAULT_FEATURE_MAP",
    "VALID_FEATURE_MAPS",
    "DEFAULT_ENTANGLEMENT",
    "VALID_ENTANGLEMENTS",
    "DEFAULT_INTERACTION",
    "VALID_INTERACTIONS",
]
