"""
backend/quantum/feature_maps.py
===============================
Reusable Quantum Feature Map Architecture for QML Benchmark Studio.

Implements modular, non-trainable quantum feature maps for Quantum Kernel
Support Vector Machines (QSVM) and quantum state preparation:
  1. ZZ Feature Map (second-order Pauli expansion with entangling interactions).
  2. Z Feature Map (first-order non-entangling Pauli-Z rotations).

Mathematical Formulation:
-------------------------
For the ZZ Feature Map with R repetitions (layers):
    U_total(x) = U_phi^{(R)}(x) ... U_phi^{(2)}(x) U_phi^{(1)}(x)

Where each layer r is defined as:
    U_phi(x) = [ prod_{(i,j) in E} exp(-i * phi_ij(x) * Z_i * Z_j) ] * [ prod_{i=0}^{n-1} R_Z(phi_i(x)) * H_i ]

Entanglement Connectivity E:
    - Linear:   E = {(0, 1), (1, 2), ..., (n-2, n-1)}
    - Circular: E = {(0, 1), (1, 2), ..., (n-2, n-1), (n-1, 0)}  (for n >= 3)
      For n=2, circular entanglement does NOT duplicate the single connection (0, 1).

Phase Functions:
    - Single-qubit phase:  phi_i(x) = rotation_scaling * x[i]  (default rotation_scaling = 2.0)
    - Two-qubit phase:
        * Havlíček (default): phi_ij(x) = 2.0 * (pi - x[i]) * (pi - x[j])  (Havlíček et al., Nature 2019)
        * Product:            phi_ij(x) = 2.0 * x[i] * x[j]

Architectural Invariants:
-------------------------
- Qubit Bounds: 2 to 10 qubits (MIN_QUBITS=2, MAX_QUBITS=10).
- Repetitions: Configurable positive integer reps >= 1.
- Feature-to-Qubit Mapping: Strictly 1-to-1 (Feature i maps to Qubit wire i).
- Non-Trainable: Pure data-encoding feature map, completely separate from VQC variational circuits.
- Leakage-Safe Scaling: Optional scaling is fitted strictly on training data.
- Visualization: Full text and Matplotlib diagram export via PennyLane.
"""

from dataclasses import asdict, dataclass, field
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import pennylane as qml

from backend.data.schemas import MAX_QUBITS, MIN_QUBITS
from backend.quantum.device import DEFAULT_DEVICE, SUPPORTED_DEVICES, create_quantum_device

VALID_FEATURE_MAPS = ("zz", "z")
DEFAULT_FEATURE_MAP = "zz"

VALID_ENTANGLEMENTS = ("linear", "circular")
DEFAULT_ENTANGLEMENT = "linear"

VALID_INTERACTIONS = ("havlicek", "product")
DEFAULT_INTERACTION = "havlicek"


# ---------------------------------------------------------------------------
# 1. Configuration Specification
# ---------------------------------------------------------------------------

@dataclass
class ZZFeatureMapConfig:
    """
    Configuration specification for the reusable ZZ Feature Map.

    Attributes:
        n_qubits: Number of qubits (wires), must be in [2, 10].
        reps: Number of feature map repetitions / layers (default 1).
        entanglement: Two-qubit entanglement pattern ('linear' or 'circular').
        interaction_type: Phase interaction formula ('havlicek' or 'product').
        rotation_scaling: Scale factor for single-qubit Z rotations (default 2.0).
        scaling_range: Optional feature scaling range (s_min, s_max) applied during fit.
        feature_map: Feature map identifier, fixed as 'zz' for this class.
        device_name: PennyLane device identifier ('default.qubit' or 'lightning.qubit').
        seed: Optional random seed for device configuration.
    """
    n_qubits: int = 4
    reps: int = 1
    entanglement: str = DEFAULT_ENTANGLEMENT
    interaction_type: str = DEFAULT_INTERACTION
    rotation_scaling: float = 2.0
    scaling_range: Optional[Tuple[float, float]] = None
    feature_map: str = "zz"
    device_name: str = DEFAULT_DEVICE
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Strictly validate configuration parameters."""
        if isinstance(self.n_qubits, bool) or not isinstance(self.n_qubits, int):
            raise TypeError(f"n_qubits must be an integer, got {type(self.n_qubits).__name__}.")

        if not (MIN_QUBITS <= self.n_qubits <= MAX_QUBITS):
            raise ValueError(
                f"n_qubits={self.n_qubits} is outside supported range [{MIN_QUBITS}, {MAX_QUBITS}]. "
                f"n_qubits must be between {MIN_QUBITS} and {MAX_QUBITS}."
            )

        if isinstance(self.reps, bool) or not isinstance(self.reps, int):
            raise TypeError(f"reps must be an integer, got {type(self.reps).__name__}.")
        if self.reps < 1:
            raise ValueError(f"reps must be >= 1, got {self.reps}.")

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

        if isinstance(self.rotation_scaling, bool) or not isinstance(self.rotation_scaling, (int, float)):
            raise TypeError(f"rotation_scaling must be a float, got {type(self.rotation_scaling).__name__}.")
        if self.rotation_scaling <= 0:
            raise ValueError(f"rotation_scaling must be positive, got {self.rotation_scaling}.")
        self.rotation_scaling = float(self.rotation_scaling)

        if self.scaling_range is not None:
            if not (isinstance(self.scaling_range, (tuple, list)) and len(self.scaling_range) == 2):
                raise TypeError("scaling_range must be a tuple of two numbers (s_min, s_max).")
            s_min, s_max = float(self.scaling_range[0]), float(self.scaling_range[1])
            if s_min >= s_max:
                raise ValueError(f"scaling_range must satisfy s_min < s_max, got ({s_min}, {s_max}).")
            self.scaling_range = (s_min, s_max)

        if not isinstance(self.feature_map, str):
            raise TypeError(f"feature_map must be a string, got {type(self.feature_map).__name__}.")
        fm = self.feature_map.strip().lower()
        if fm != "zz":
            raise ValueError(f"ZZFeatureMapConfig expects feature_map='zz', got '{self.feature_map}'.")
        self.feature_map = fm

        if not isinstance(self.device_name, str):
            raise TypeError(f"device_name must be a string, got {type(self.device_name).__name__}.")
        dev_norm = self.device_name.strip().lower()
        if dev_norm not in SUPPORTED_DEVICES:
            raise ValueError(f"Unsupported device_name '{self.device_name}'. Supported: {sorted(SUPPORTED_DEVICES)}.")
        self.device_name = dev_norm

        if self.seed is not None:
            if isinstance(self.seed, bool) or not isinstance(self.seed, int):
                raise TypeError(f"seed must be an integer, got {type(self.seed).__name__}.")

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Optional[Union[Dict[str, Any], "ZZFeatureMapConfig"]]) -> "ZZFeatureMapConfig":
        """Construct ZZFeatureMapConfig from dictionary or instance."""
        if data is None:
            return cls()
        if isinstance(data, cls):
            data.validate()
            return data
        return cls(**dict(data))


# ---------------------------------------------------------------------------
# 2. Entanglement Connectivity & Circuit Construction
# ---------------------------------------------------------------------------

def get_entanglement_pairs(n_qubits: int, entanglement: str = "linear") -> List[Tuple[int, int]]:
    """
    Compute pairwise qubit entanglement connectivity.

    Linear:
        (0, 1), (1, 2), ..., (n-2, n-1)
    Circular:
        Linear pairs plus (n-1, 0) for n_qubits >= 3.
        For n_qubits == 2, circular connectivity does NOT duplicate the single connection.

    Args:
        n_qubits: Number of qubits (2 to 10).
        entanglement: 'linear' or 'circular'.

    Returns:
        List of (control_wire, target_wire) tuples.
    """
    if n_qubits < 2:
        return []

    pairs = [(i, i + 1) for i in range(n_qubits - 1)]
    if entanglement == "circular" and n_qubits > 2:
        pairs.append((n_qubits - 1, 0))
    return pairs


def build_zz_feature_map(
    x: Union[np.ndarray, Sequence[float]],
    n_qubits: int,
    entanglement: str = "linear",
    rotation_scaling: float = 2.0,
    reps: int = 1,
    interaction_type: str = "havlicek",
) -> None:
    """
    Construct the ZZ feature map circuit operations in the active PennyLane context.

    Unitary Definition:
        U_total(x) = [ prod_{(i,j) in E} exp(-i * phi_ij(x) * Z_i * Z_j) * prod_i RZ(phi_i(x)) * H_i ]^reps

    Where:
        - phi_i(x) = rotation_scaling * x[i]
        - phi_ij(x) = 2.0 * (pi - x[i]) * (pi - x[j])  (Havlíček et al., Nature 2019)
          or 2.0 * x[i] * x[j]                          (product interaction)

    Args:
        x: Feature vector of length n_qubits.
        n_qubits: Number of qubits / features.
        entanglement: 'linear' or 'circular'.
        rotation_scaling: Scale factor for single-qubit rotations.
        reps: Repetitions of the feature map layer.
        interaction_type: 'havlicek' or 'product'.
    """
    pairs = get_entanglement_pairs(n_qubits, entanglement)

    for _ in range(reps):
        # 1. Superposition via Hadamard gates
        for i in range(n_qubits):
            qml.Hadamard(wires=i)

        # 2. Data-dependent single-qubit Z rotations
        for i in range(n_qubits):
            phi_i = float(rotation_scaling * x[i])
            qml.RZ(phi_i, wires=i)

        # 3. Data-dependent two-qubit ZZ interactions
        for i, j in pairs:
            if interaction_type == "havlicek":
                phi_ij = float(2.0 * (math.pi - x[i]) * (math.pi - x[j]))
            else:
                phi_ij = float(2.0 * x[i] * x[j])

            # Decompose ZZ interaction as CNOT -> RZ -> CNOT
            qml.CNOT(wires=[i, j])
            qml.RZ(phi_ij, wires=j)
            qml.CNOT(wires=[i, j])


def build_z_feature_map(
    x: Union[np.ndarray, Sequence[float]],
    n_qubits: int,
    rotation_scaling: float = 2.0,
    reps: int = 1,
    **kwargs: Any,
) -> None:
    """
    Construct the Z feature map (first-order, non-entangled) in the active PennyLane context.

    Unitary Definition:
        U_phi(x) = [ prod_i RZ(rotation_scaling * x[i]) * H_i ]^reps
    """
    for _ in range(reps):
        for i in range(n_qubits):
            qml.Hadamard(wires=i)
        for i in range(n_qubits):
            qml.RZ(float(rotation_scaling * x[i]), wires=i)


# ---------------------------------------------------------------------------
# 3. Reusable ZZFeatureMap Class
# ---------------------------------------------------------------------------

class ZZFeatureMap:
    """
    Reusable, modular ZZ entangling quantum feature map component.

    Provides:
        - 1-to-1 feature-to-qubit mapping with strict dimension validation.
        - Configurable repetitions (reps >= 1).
        - Linear and circular entanglement topologies.
        - Training-only min-max feature scaling (zero leakage).
        - Direct statevector generation via PennyLane statevector simulator.
        - Circuit visualization (text and Matplotlib diagram export).

    Example Usage:
        >>> config = ZZFeatureMapConfig(n_qubits=4, reps=2, entanglement="circular")
        >>> fm = ZZFeatureMap(config)
        >>> fm.fit(X_train)
        >>> state = fm.get_state(x_sample)
        >>> text_diagram = fm.draw()
    """

    def __init__(
        self,
        config: Optional[Union[ZZFeatureMapConfig, Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> None:
        if config is not None:
            self.config = ZZFeatureMapConfig.from_dict(config)
        else:
            self.config = ZZFeatureMapConfig(**kwargs)

        self.n_qubits = self.config.n_qubits
        self.device = create_quantum_device(
            device_name=self.config.device_name,
            wires=self.n_qubits,
            shots=None,
            seed=self.config.seed,
        )

        # Post-fit attributes
        self.is_fitted_ = False
        self.feature_names_: List[str] = [f"feature_{i}" for i in range(self.n_qubits)]
        self.x_min_: Optional[np.ndarray] = None
        self.x_max_: Optional[np.ndarray] = None

        # Build execution QNode
        self._build_qnodes()

    @property
    def entanglement_pairs_(self) -> List[Tuple[int, int]]:
        """Active entanglement pairs for this feature map."""
        return get_entanglement_pairs(self.n_qubits, self.config.entanglement)

    @property
    def n_qubits_(self) -> int:
        """Alias for number of qubits."""
        return self.n_qubits

    def _build_feature_map_ops(self, x: np.ndarray) -> None:
        """Emit feature map operations in active PennyLane context."""
        build_zz_feature_map(
            x=x,
            n_qubits=self.n_qubits,
            entanglement=self.config.entanglement,
            rotation_scaling=self.config.rotation_scaling,
            reps=self.config.reps,
            interaction_type=self.config.interaction_type,
        )

    def _build_qnodes(self) -> None:
        """Construct PennyLane QNodes for state extraction and visualization."""
        @qml.qnode(self.device, diff_method=None)
        def _state_qnode(x: np.ndarray):
            self._build_feature_map_ops(x)
            return qml.state()

        self._state_qnode = _state_qnode

    def _validate_input_vector(self, x: Any, name: str = "x") -> np.ndarray:
        """Validate single feature vector dimensions and finiteness."""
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
        """Validate 2D feature matrix dimensions and finiteness."""
        if isinstance(X, pd.DataFrame):
            self.feature_names_ = list(X.columns)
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

    def fit(self, X: Union[np.ndarray, pd.DataFrame], y: Optional[Any] = None) -> "ZZFeatureMap":
        """
        Validate input dimensions, record feature names, and fit optional scaling.

        No supervised fitting is performed. Scaling parameters (x_min, x_max)
        are fitted exclusively on X (zero leakage).

        Args:
            X: Training feature matrix (n_samples, n_qubits).
            y: Ignored (interface compatibility).

        Returns:
            self: The fitted feature map instance.
        """
        arr = self._validate_input_matrix(X, name="X_train")

        if self.config.scaling_range is not None:
            self.x_min_ = np.min(arr, axis=0)
            self.x_max_ = np.max(arr, axis=0)

        self.is_fitted_ = True
        return self

    def _apply_scaling(self, arr: np.ndarray) -> np.ndarray:
        """Apply min-max scaling to feature array using fitted parameters."""
        if self.config.scaling_range is None:
            return arr
        if not self.is_fitted_ or self.x_min_ is None or self.x_max_ is None:
            raise RuntimeError("scaling_range is configured but fit() has not been called on training data.")

        s_min, s_max = self.config.scaling_range
        span = self.x_max_ - self.x_min_
        span_safe = np.where(span > 1e-12, span, 1.0)
        norm = (arr - self.x_min_) / span_safe
        scaled = s_min + norm * (s_max - s_min)

        # Constant feature midpoint handling
        const_mask = span <= 1e-12
        if np.any(const_mask):
            scaled[..., const_mask] = (s_min + s_max) / 2.0

        return np.clip(scaled, s_min, s_max)

    def transform(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """
        Apply fitted feature scaling if configured, returning numerical array.

        Args:
            X: Feature matrix of shape (n_samples, n_qubits).

        Returns:
            np.ndarray: Scaled feature matrix of shape (n_samples, n_qubits).
        """
        arr = self._validate_input_matrix(X, name="X")
        return self._apply_scaling(arr)

    def build_circuit(self, x: Union[np.ndarray, Sequence[float]]) -> None:
        """
        Construct the PennyLane circuit operations for input vector x.

        Can be called directly inside any active PennyLane QNode context.
        """
        arr = self._validate_input_vector(x, name="x")
        if self.config.scaling_range is not None:
            arr = self._apply_scaling(arr[np.newaxis, :])[0]
        self._build_feature_map_ops(arr)

    def get_state(self, x: Union[np.ndarray, Sequence[float]]) -> np.ndarray:
        """
        Generate and return the exact statevector |phi(x)> = U_phi(x)|0>.

        Args:
            x: Feature vector of length n_qubits.

        Returns:
            np.ndarray: Complex statevector of length 2^n_qubits.
        """
        arr = self._validate_input_vector(x, name="x")
        if self.config.scaling_range is not None:
            arr = self._apply_scaling(arr[np.newaxis, :])[0]
        return self._state_qnode(arr)

    # Scikit-learn and API aliases
    state = get_state
    circuit = build_circuit

    def get_states(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """
        Generate statevectors for a batch of feature samples.

        Args:
            X: Feature matrix of shape (n_samples, n_qubits).

        Returns:
            np.ndarray: Complex state matrix of shape (n_samples, 2^n_qubits).
        """
        arr = self._validate_input_matrix(X, name="X")
        if self.config.scaling_range is not None:
            arr = self._apply_scaling(arr)
        return np.array([self._state_qnode(arr[i]) for i in range(len(arr))])

    states = get_states

    def draw(self, x: Optional[Union[np.ndarray, Sequence[float]]] = None, format: str = "text") -> str:
        """
        Generate ASCII/text circuit visualization of the feature map.

        Args:
            x: Optional sample input features (defaults to zeros).
            format: Visualization format (default 'text').

        Returns:
            str: Formatted ASCII circuit drawing.
        """
        if x is None:
            sample_x = np.zeros(self.n_qubits, dtype=float)
        else:
            sample_x = self._validate_input_vector(x, name="x")

        drawer = qml.draw(self._state_qnode)
        return drawer(sample_x)

    def draw_mpl(
        self,
        x: Optional[Union[np.ndarray, Sequence[float]]] = None,
        **kwargs: Any,
    ) -> Tuple[Any, Any]:
        """
        Generate Matplotlib figure visualization of the feature map circuit.

        Args:
            x: Optional sample input features (defaults to zeros).
            **kwargs: Extra parameters passed to qml.draw_mpl.

        Returns:
            Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
        """
        if x is None:
            sample_x = np.zeros(self.n_qubits, dtype=float)
        else:
            sample_x = self._validate_input_vector(x, name="x")

        drawer = qml.draw_mpl(self._state_qnode, **kwargs)
        fig, ax = drawer(sample_x)
        return fig, ax

    def save_circuit_visualization(
        self,
        filepath: Union[str, Path, np.ndarray, Sequence[float]],
        x: Optional[Union[np.ndarray, Sequence[float], str, Path]] = None,
        format: Optional[str] = None,
    ) -> str:
        """
        Save circuit visualization to disk as text (.txt) and/or Matplotlib (.png).

        Supports flexible argument ordering:
            save_circuit_visualization(filepath, x=x)
            save_circuit_visualization(x, filepath)

        Args:
            filepath: Target file path or sample feature vector.
            x: Sample feature vector or target file path.
            format: 'mpl'/'png' for graphic, 'text'/'txt' for text, or None for both.

        Returns:
            str: Path to saved primary visualization file.
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Handle reversed argument order if caller passed (x, filepath)
        if not isinstance(filepath, (str, Path)) and isinstance(x, (str, Path)):
            filepath, x = x, filepath

        target_path = Path(filepath)  # type: ignore
        target_path.parent.mkdir(parents=True, exist_ok=True)

        norm_format = (format or "").strip().lower()
        if not norm_format:
            if target_path.suffix.lower() in (".txt", ".text"):
                norm_format = "text"
            elif target_path.suffix.lower() in (".png", ".jpg", ".pdf"):
                norm_format = "mpl"

        primary_saved = ""

        # 1. Save text diagram if requested or format is unspecified
        if norm_format in ("text", "txt", ""):
            txt_path = target_path.with_suffix(".txt")
            text_diagram = self.draw(x=x, format="text")
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(text_diagram)
            primary_saved = str(txt_path)

        # 2. Save Matplotlib diagram if requested or format is unspecified
        if norm_format in ("mpl", "png", ""):
            png_path = target_path.with_suffix(".png")
            fig, ax = self.draw_mpl(x=x)
            ent_label = self.config.entanglement.capitalize()
            ax.set_title(
                f"ZZ Feature Map ({self.n_qubits} Qubits, {self.config.reps} Rep(s), {ent_label} Entanglement)",
                fontsize=11,
                pad=12,
            )
            fig.savefig(png_path, dpi=300, bbox_inches="tight")
            plt.close(fig)
            primary_saved = str(png_path)

        return primary_saved

    def get_config(self) -> Dict[str, Any]:
        """Return serializable metadata dictionary."""
        d = self.config.to_dict()
        d["fitted"] = self.is_fitted_
        d["feature_names"] = self.feature_names_
        d["entanglement_pairs"] = self.entanglement_pairs_
        d["backend"] = "PennyLane"
        return d
