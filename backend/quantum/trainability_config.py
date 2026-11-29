"""
backend/quantum/trainability_config.py
=======================================
Configuration schemas and experimental matrix for the VQC Trainability and
Barren Plateau Protocol (Day 36).

This module defines:
  - TrainabilityExperimentConfig: Full experiment configuration for a single trial.
  - ArchitectureSweepConfig: Architecture sweep parameters (40 configurations).
  - DatasetSizeExperimentConfig: Dataset-size sweep parameters.
  - generate_architecture_configurations(): Generate all 40 architecture configs.

Scientific Design Principles:
-------------------------------
- Track A (architecture-only): No dataset inputs, no encoding.
  Observable: qml.expval(qml.PauliZ(0))
  Objective: cost = (1.0 - expval_z) / 2.0
- Track B (dataset-dependent): Existing binary/multiclass objectives with
  existing angle encoding. Quantum circuit gradients are separated from
  classical head gradients.

Variable Classification:
-------------------------
- Independent variables: n_qubits, depth, entanglement, rotation_gates,
  init_seed, dataset_size (Track B), dataset (Track B).
- Controlled variables (fixed per sweep): n_initializations, objective,
  observable, encoding_rotation (Track B), device, gradient_method,
  feature_selection (Track B), preprocessing (Track B).
- Recorded metadata: PennyLane version, NumPy version, Python version,
  experiment timestamp, parameter shape, n_params.
- Dependent measurements: gradient_vector, gradient_norm, mean_abs_grad,
  variance, std_dev, median_norm, IQR, fraction_near_zero, per_layer_stats.

Parameter Count Formula:
  n_params = depth * n_qubits * len(rotation_gates)  (quantum weights only)
  Classical head gradients are separately tracked and never mixed.
"""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import asdict, dataclass, field
from itertools import product
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pennylane as qml

# ---------------------------------------------------------------------------
# Sweep Constants (match vqc.py constraints)
# ---------------------------------------------------------------------------

TRACK_A = "architecture_only"
TRACK_B = "dataset_dependent"

SUPPORTED_TRACKS = (TRACK_A, TRACK_B)

QUBIT_COUNTS: Tuple[int, ...] = (2, 4, 6, 8, 10)
DEPTHS: Tuple[int, ...] = (1, 2, 3, 4)
ENTANGLEMENT_PATTERNS: Tuple[str, ...] = ("linear", "circular")
DEFAULT_ROTATION_GATES = "RX+RY+RZ"
DEFAULT_N_INITIALIZATIONS = 30

# Architecture sweep: 5 qubit counts × 4 depths × 2 entanglement = 40 configs
N_ARCHITECTURE_CONFIGS = len(QUBIT_COUNTS) * len(DEPTHS) * len(ENTANGLEMENT_PATTERNS)

# Track B dataset sizes
DATASET_SIZES: Tuple[int, ...] = (16, 32, 64, 128)
SUPPORTED_DATASETS = ("breast_cancer", "wine")

# Observable and objective definitions
TRACK_A_OBSERVABLE = "PauliZ(0)"
TRACK_A_OBJECTIVE = "cost = (1.0 - expval_z) / 2.0"

# Gradient method
DEFAULT_GRADIENT_METHOD = "parameter_shift"

# Near-zero gradient threshold
NEAR_ZERO_GRADIENT_THRESHOLD = 1e-3


# ---------------------------------------------------------------------------
# 1. Single Experiment Configuration
# ---------------------------------------------------------------------------


@dataclass
class TrainabilityExperimentConfig:
    """
    Full configuration for a single trainability protocol trial.

    Encodes all information needed to reproduce a gradient measurement exactly,
    including architecture, initialization, objective, and environment metadata.

    Attributes:
        track:              Experiment track ('architecture_only' or 'dataset_dependent').
        n_qubits:           Number of simulated qubits (2–10).
        depth:              VQC circuit depth / number of variational layers (1–4).
        entanglement:       CNOT entanglement pattern ('linear' or 'circular').
        rotation_gates:     Rotation gate sequence string (e.g. 'RX+RY+RZ').
        init_seed:          Random seed used for this specific initialization trial.
        init_distribution:  Parameter initialization distribution description.
        init_low:           Lower bound of uniform initialization range (default 0.0).
        init_high:          Upper bound of uniform initialization range (default 2π).
        objective:          Human-readable objective function description.
        observable:         Human-readable observable description (Track A).
        gradient_method:    Gradient computation method (default 'parameter_shift').
        device_name:        PennyLane device name (default 'default.qubit').
        shots:              Measurement shots (None for analytic statevector).
        param_shape:        Parameter tensor shape (depth, n_qubits, n_rotation_gates).
        n_params:           Total number of trainable quantum parameters.

        # Track B fields (None for Track A)
        dataset:            Dataset name ('breast_cancer' or 'wine', Track B only).
        dataset_size:       Number of training samples (Track B only).
        encoding_rotation:  Angle encoding rotation gate (Track B only).
        is_binary:          Binary classification flag (Track B only).

        # Computed metadata
        pennylane_version:  PennyLane version string at experiment time.
        numpy_version:      NumPy version string at experiment time.
        python_version:     Python version string at experiment time.
        experiment_id:      Unique experiment identifier (n_qubits_depth_ent_seed).
    """
    # Required architecture fields
    track: str = TRACK_A
    n_qubits: int = 2
    depth: int = 1
    entanglement: str = "linear"
    rotation_gates: str = DEFAULT_ROTATION_GATES

    # Initialization
    init_seed: int = 0
    init_distribution: str = "uniform"
    init_low: float = 0.0
    init_high: float = float(2 * np.pi)

    # Objective and observable
    objective: str = TRACK_A_OBJECTIVE
    observable: str = TRACK_A_OBSERVABLE
    gradient_method: str = DEFAULT_GRADIENT_METHOD
    device_name: str = "default.qubit"
    shots: Optional[int] = None

    # Derived architecture fields (set by __post_init__)
    param_shape: Tuple[int, int, int] = field(default_factory=lambda: (1, 2, 3))
    n_params: int = 6

    # Track B fields (None for Track A)
    dataset: Optional[str] = None
    dataset_size: Optional[int] = None
    encoding_rotation: Optional[str] = None
    is_binary: Optional[bool] = None

    # Environment metadata (auto-populated)
    pennylane_version: str = ""
    numpy_version: str = ""
    python_version: str = ""
    experiment_id: str = ""

    def __post_init__(self) -> None:
        """Validate and compute derived fields."""
        self._validate()
        self._compute_derived()

    def _validate(self) -> None:
        """Validate all configuration fields."""
        if self.track not in SUPPORTED_TRACKS:
            raise ValueError(
                f"Unsupported track '{self.track}'. Supported: {SUPPORTED_TRACKS}."
            )
        if not (2 <= self.n_qubits <= 10):
            raise ValueError(
                f"n_qubits={self.n_qubits} is outside supported range [2, 10]."
            )
        if not (1 <= self.depth <= 4):
            raise ValueError(
                f"depth={self.depth} is outside supported range [1, 4]."
            )
        if self.entanglement not in ("linear", "circular"):
            raise ValueError(
                f"Unsupported entanglement '{self.entanglement}'. "
                "Supported: ('linear', 'circular')."
            )
        if self.track == TRACK_B:
            if self.dataset is not None and self.dataset not in SUPPORTED_DATASETS:
                raise ValueError(
                    f"Unsupported dataset '{self.dataset}'. "
                    f"Supported: {SUPPORTED_DATASETS}."
                )
            if self.dataset_size is not None and self.dataset_size <= 0:
                raise ValueError(
                    f"dataset_size must be positive, got {self.dataset_size}."
                )

    def _compute_derived(self) -> None:
        """Compute derived fields: param_shape, n_params, metadata."""
        from backend.quantum.vqc import parse_rotation_gates
        gates = parse_rotation_gates(self.rotation_gates)
        n_gates = len(gates)
        self.param_shape = (self.depth, self.n_qubits, n_gates)
        self.n_params = self.depth * self.n_qubits * n_gates

        # Populate environment metadata
        if not self.pennylane_version:
            self.pennylane_version = qml.__version__
        if not self.numpy_version:
            self.numpy_version = np.__version__
        if not self.python_version:
            self.python_version = platform.python_version()

        # Build experiment ID
        if not self.experiment_id:
            self.experiment_id = (
                f"q{self.n_qubits}_d{self.depth}_{self.entanglement}"
                f"_seed{self.init_seed}"
            )

    def get_rotation_gates_list(self) -> List[str]:
        """Return parsed list of rotation gate strings."""
        from backend.quantum.vqc import parse_rotation_gates
        return parse_rotation_gates(self.rotation_gates)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to JSON-compatible dictionary."""
        d = asdict(self)
        # param_shape is a tuple — convert for JSON
        d["param_shape"] = list(d["param_shape"])
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainabilityExperimentConfig":
        """Deserialize from dictionary."""
        d = dict(data)
        if "param_shape" in d and isinstance(d["param_shape"], list):
            d["param_shape"] = tuple(d["param_shape"])
        return cls(**d)

    def to_json(self) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_json(cls, json_str: str) -> "TrainabilityExperimentConfig":
        """Deserialize from JSON string."""
        return cls.from_dict(json.loads(json_str))


# ---------------------------------------------------------------------------
# 2. Architecture Sweep Configuration
# ---------------------------------------------------------------------------


@dataclass
class ArchitectureSweepConfig:
    """
    Parameters controlling the Track A architecture sweep.

    Total configurations: len(qubit_counts) × len(depths) × len(entanglement_patterns)
    = 5 × 4 × 2 = 40 architecture configurations.
    Total trials: 40 × n_initializations = 40 × 30 = 1,200 (DO NOT execute all).

    Attributes:
        qubit_counts:           List of qubit counts to sweep.
        depths:                 List of circuit depths to sweep.
        entanglement_patterns:  List of entanglement patterns to sweep.
        rotation_gates:         Fixed rotation gate sequence (controlled variable).
        n_initializations:      Number of random initializations per architecture.
        base_seed:              Master seed for deriving initialization seeds.
        near_zero_threshold:    Threshold below which a gradient is considered near-zero.
        gradient_method:        Gradient computation method.
        device_name:            PennyLane device (controlled variable).
        shots:                  Measurement shots (controlled variable).
    """
    qubit_counts: Tuple[int, ...] = QUBIT_COUNTS
    depths: Tuple[int, ...] = DEPTHS
    entanglement_patterns: Tuple[str, ...] = ENTANGLEMENT_PATTERNS
    rotation_gates: str = DEFAULT_ROTATION_GATES
    n_initializations: int = DEFAULT_N_INITIALIZATIONS
    base_seed: int = 42
    near_zero_threshold: float = NEAR_ZERO_GRADIENT_THRESHOLD
    gradient_method: str = DEFAULT_GRADIENT_METHOD
    device_name: str = "default.qubit"
    shots: Optional[int] = None

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        for q in self.qubit_counts:
            if not (2 <= q <= 10):
                raise ValueError(f"qubit_count {q} outside [2, 10].")
        for d in self.depths:
            if not (1 <= d <= 4):
                raise ValueError(f"depth {d} outside [1, 4].")
        for ent in self.entanglement_patterns:
            if ent not in ("linear", "circular"):
                raise ValueError(f"Unsupported entanglement '{ent}'.")
        if self.n_initializations <= 0:
            raise ValueError(f"n_initializations must be positive, got {self.n_initializations}.")

    @property
    def n_architecture_configs(self) -> int:
        """Total number of distinct architecture configurations."""
        return len(self.qubit_counts) * len(self.depths) * len(self.entanglement_patterns)

    @property
    def n_total_trials(self) -> int:
        """Total planned trials (n_architecture_configs × n_initializations)."""
        return self.n_architecture_configs * self.n_initializations

    def to_dict(self) -> Dict[str, Any]:
        return {
            "qubit_counts": list(self.qubit_counts),
            "depths": list(self.depths),
            "entanglement_patterns": list(self.entanglement_patterns),
            "rotation_gates": self.rotation_gates,
            "n_initializations": self.n_initializations,
            "base_seed": self.base_seed,
            "near_zero_threshold": self.near_zero_threshold,
            "gradient_method": self.gradient_method,
            "device_name": self.device_name,
            "shots": self.shots,
            "n_architecture_configs": self.n_architecture_configs,
            "n_total_trials": self.n_total_trials,
        }


# ---------------------------------------------------------------------------
# 3. Dataset-Size Experiment Configuration
# ---------------------------------------------------------------------------


@dataclass
class DatasetSizeExperimentConfig:
    """
    Parameters controlling the Track B dataset-size sweep.

    Fixed architecture (controlled): n_qubits, depth, entanglement, rotation_gates.
    Independent variable: dataset_size.
    Controlled: encoding, preprocessing, feature selection, objective, seed.

    Attributes:
        dataset_sizes:      Dataset sizes to evaluate.
        datasets:           Dataset names to use.
        fixed_n_qubits:     Fixed qubit count (architecture controlled variable).
        fixed_depth:        Fixed circuit depth (controlled variable).
        fixed_entanglement: Fixed entanglement pattern (controlled variable).
        fixed_rotation_gates: Fixed rotation gates (controlled variable).
        n_initializations:  Number of random initializations per (dataset, size) pair.
        base_seed:          Master seed for reproducibility.
        encoding_rotation:  Angle encoding gate (controlled variable).
        near_zero_threshold: Near-zero gradient threshold.
        gradient_method:    Gradient computation method.
        device_name:        PennyLane device (controlled variable).
        shots:              Measurement shots (controlled variable).
    """
    dataset_sizes: Tuple[int, ...] = DATASET_SIZES
    datasets: Tuple[str, ...] = SUPPORTED_DATASETS
    fixed_n_qubits: int = 4
    fixed_depth: int = 2
    fixed_entanglement: str = "linear"
    fixed_rotation_gates: str = DEFAULT_ROTATION_GATES
    n_initializations: int = DEFAULT_N_INITIALIZATIONS
    base_seed: int = 42
    encoding_rotation: str = "RY"
    near_zero_threshold: float = NEAR_ZERO_GRADIENT_THRESHOLD
    gradient_method: str = DEFAULT_GRADIENT_METHOD
    device_name: str = "default.qubit"
    shots: Optional[int] = None

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        for size in self.dataset_sizes:
            if size <= 0:
                raise ValueError(f"dataset_size {size} must be positive.")
        for ds in self.datasets:
            if ds not in SUPPORTED_DATASETS:
                raise ValueError(f"Unsupported dataset '{ds}'.")

    @property
    def n_total_conditions(self) -> int:
        """Total (dataset, size) combinations."""
        return len(self.datasets) * len(self.dataset_sizes)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset_sizes": list(self.dataset_sizes),
            "datasets": list(self.datasets),
            "fixed_n_qubits": self.fixed_n_qubits,
            "fixed_depth": self.fixed_depth,
            "fixed_entanglement": self.fixed_entanglement,
            "fixed_rotation_gates": self.fixed_rotation_gates,
            "n_initializations": self.n_initializations,
            "base_seed": self.base_seed,
            "encoding_rotation": self.encoding_rotation,
            "near_zero_threshold": self.near_zero_threshold,
            "gradient_method": self.gradient_method,
            "device_name": self.device_name,
            "shots": self.shots,
            "n_total_conditions": self.n_total_conditions,
        }


# ---------------------------------------------------------------------------
# 4. Architecture Configuration Generator
# ---------------------------------------------------------------------------


def generate_architecture_configurations(
    sweep_config: Optional[ArchitectureSweepConfig] = None,
    base_seed: int = 42,
) -> List[TrainabilityExperimentConfig]:
    """
    Generate all architecture configurations for the Track A sweep.

    Produces exactly 40 TrainabilityExperimentConfig instances:
      5 qubit counts × 4 depths × 2 entanglement patterns = 40 configs.

    Each config uses init_seed=0 as a placeholder; actual initialization seeds
    are derived per trial during execution using the base_seed and trial index.

    Args:
        sweep_config: Optional ArchitectureSweepConfig instance. Uses defaults if None.
        base_seed:    Base seed for experiment ID generation (not initialization seed).

    Returns:
        List of exactly 40 TrainabilityExperimentConfig instances.
    """
    if sweep_config is None:
        sweep_config = ArchitectureSweepConfig()

    configs: List[TrainabilityExperimentConfig] = []
    for q, d, ent in product(
        sweep_config.qubit_counts,
        sweep_config.depths,
        sweep_config.entanglement_patterns,
    ):
        cfg = TrainabilityExperimentConfig(
            track=TRACK_A,
            n_qubits=q,
            depth=d,
            entanglement=ent,
            rotation_gates=sweep_config.rotation_gates,
            init_seed=0,  # placeholder; overridden per trial
            objective=TRACK_A_OBJECTIVE,
            observable=TRACK_A_OBSERVABLE,
            gradient_method=sweep_config.gradient_method,
            device_name=sweep_config.device_name,
            shots=sweep_config.shots,
        )
        configs.append(cfg)

    return configs


def derive_trial_seeds(
    base_seed: int,
    n_trials: int,
) -> List[int]:
    """
    Derive a list of independent, deterministic 32-bit seeds for initialization trials.

    Uses NumPy SeedSequence to produce non-overlapping independent streams.

    Args:
        base_seed:  Master seed for the seed sequence.
        n_trials:   Number of independent trial seeds needed.

    Returns:
        List of n_trials unique integer seeds.
    """
    ss = np.random.SeedSequence(base_seed)
    children = ss.spawn(n_trials)
    return [int(child.generate_state(1)[0]) % (2**31) for child in children]


def get_protocol_metadata() -> Dict[str, Any]:
    """
    Return environment metadata for reproducibility records.

    Returns:
        Dictionary of version strings, OS info, and configuration constants.
    """
    return {
        "pennylane_version": qml.__version__,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "architecture_sweep": {
            "qubit_counts": list(QUBIT_COUNTS),
            "depths": list(DEPTHS),
            "entanglement_patterns": list(ENTANGLEMENT_PATTERNS),
            "n_architecture_configs": N_ARCHITECTURE_CONFIGS,
            "n_initializations_per_config": DEFAULT_N_INITIALIZATIONS,
            "n_total_trials_planned": N_ARCHITECTURE_CONFIGS * DEFAULT_N_INITIALIZATIONS,
        },
        "dataset_size_sweep": {
            "dataset_sizes": list(DATASET_SIZES),
            "datasets": list(SUPPORTED_DATASETS),
        },
        "protocol_constants": {
            "near_zero_gradient_threshold": NEAR_ZERO_GRADIENT_THRESHOLD,
            "default_gradient_method": DEFAULT_GRADIENT_METHOD,
            "default_device": "default.qubit",
            "init_distribution": "uniform",
            "init_low": 0.0,
            "init_high": float(2 * np.pi),
            "track_a_observable": TRACK_A_OBSERVABLE,
            "track_a_objective": TRACK_A_OBJECTIVE,
        },
    }
