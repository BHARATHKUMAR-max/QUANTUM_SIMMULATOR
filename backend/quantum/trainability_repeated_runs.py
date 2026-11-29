"""
backend/quantum/trainability_repeated_runs.py
=============================================
Repeated VQC Gradient Initialization Runner for QML Benchmark Studio (Day 38).

Measures VQC gradient distributions across multiple independent random
initializations to quantify trainability variance, barren plateau indicators,
and initialization stability without relying on a single circuit instantiation.

Engineering & Scientific Principles (Day 38):
----------------------------------------------
1. Multi-Trial Initialization:
   - Enforces a minimum of 10 independent initializations per configuration
     (supports 20, 30, and >= 10). Rejects < 10 unless diagnostic_mode is active.
2. Independent Deterministic Seeding:
   - Independent 32-bit seeds are derived from a single master seed using
     NumPy's SeedSequence. No global random state is ever mutated.
3. Fresh Parameter Tensors:
   - Every initialization derives fresh parameter values via initialize_parameters().
   - Never reuses mutable parameter objects from previous runs.
4. Failure Containment:
   - Failures (execution error or numerical invalidity) in one initialization
     do not terminate the entire repeated sweep.
   - Non-finite gradients (NaN/Inf) are marked numerically_invalid and never
     treated as zero gradients or silently dropped from reliability metrics.
5. Unbiased Aggregate Statistics:
   - Uses sample standard deviation (ddof=1) across independent initializations.
   - If fewer than two successful measurements exist, sample std is reported as None.
   - Explicitly distinguishes variance within a single gradient vector (ddof=0)
     from variation of metrics across independent initializations (ddof=1).
6. Layer-Level Aggregation:
   - Validates architectural uniformity before aggregating per-layer gradient
     statistics across initializations.
7. Structured Persistence:
   - Clean JSON serialization (save/load) supporting NumPy scalar and array types
     without unsafe pickle dependencies.
"""

from __future__ import annotations

import json
import os
import platform
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pennylane as qml

from backend.quantum.gradient_measurement import (
    GradientMeasurementConfig,
    GradientMeasurementResult,
    measure_vqc_gradients,
)
from backend.quantum.trainability_config import (
    NEAR_ZERO_GRADIENT_THRESHOLD,
    TRACK_A,
    TRACK_B,
    derive_trial_seeds,
)
from backend.quantum.trainability_protocol import (
    initialize_parameters,
)
from backend.quantum.vqc import parse_rotation_gates

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MIN_INITIALIZATIONS: int = 10
DEFAULT_N_INITIALIZATIONS: int = 10
SUPPORTED_TRACKS: Tuple[str, ...] = (TRACK_A, TRACK_B)


# ---------------------------------------------------------------------------
# 1. Seed Validation Utility
# ---------------------------------------------------------------------------


def validate_initialization_seeds(seeds: Sequence[int]) -> bool:
    """
    Validate that an iterable of initialization seeds is valid and unique.

    Args:
        seeds: Sequence of integer seeds.

    Returns:
        True if all seeds are integers and strictly unique.

    Raises:
        TypeError: If seeds is not a sequence or contains non-integer items.
        ValueError: If seeds is empty or contains duplicate elements.
    """
    if not isinstance(seeds, (list, tuple, np.ndarray)):
        raise TypeError(f"Seeds must be a sequence, got {type(seeds).__name__}.")

    if len(seeds) == 0:
        raise ValueError("Initialization seeds sequence cannot be empty.")

    for i, s in enumerate(seeds):
        if isinstance(s, bool) or not isinstance(s, (int, np.integer)):
            raise TypeError(
                f"Seed at index {i} must be an integer, got {type(s).__name__} ({s})."
            )

    unique_seeds = set(int(s) for s in seeds)
    if len(unique_seeds) != len(seeds):
        raise ValueError(
            f"Initialization seeds must be unique. Found {len(seeds)} seeds but only "
            f"{len(unique_seeds)} unique values."
        )

    return True


# ---------------------------------------------------------------------------
# 2. Configuration Schema
# ---------------------------------------------------------------------------


@dataclass
class RepeatedInitializationConfig:
    """
    Configuration specification for repeated VQC gradient initialization runs.

    Attributes:
        track:                'architecture_only' (Track A) or 'dataset_dependent' (Track B).
        n_qubits:             Number of simulated qubits (2 to 10).
        depth:                Circuit depth (1 to 4).
        entanglement:         'linear' or 'circular'.
        rotation_gates:       Rotation sequence string (default 'RX+RY+RZ').
        n_initializations:    Number of independent random initializations (minimum 10).
        master_seed:          Base seed from which initialization seeds are derived.
        near_zero_threshold:  Threshold below which a gradient component is 'near-zero'.
        diagnostic_mode:      If True, permits n_initializations < 10 for diagnostics/tests.
        allow_small_samples:  Alias for diagnostic_mode.
        device_name:          Simulator device (default 'default.qubit').
        shots:                Measurement shots (None for exact analytic statevector).
        validate_finite_diff: Whether to run finite-difference cross-check (Track A).
        dataset:              Dataset name (Track B only).
        dataset_size:         Number of training samples in batch (Track B only).
        is_binary:            Whether task is binary classification (Track B only).
        experiment_id:        Optional user-defined experiment identifier.
    """
    track: str = TRACK_A
    n_qubits: int = 2
    depth: int = 1
    entanglement: str = "linear"
    rotation_gates: str = "RX+RY+RZ"
    n_initializations: int = DEFAULT_N_INITIALIZATIONS
    master_seed: int = 42
    near_zero_threshold: float = NEAR_ZERO_GRADIENT_THRESHOLD
    diagnostic_mode: bool = False
    allow_small_samples: bool = False
    device_name: str = "default.qubit"
    shots: Optional[int] = None
    validate_finite_diff: bool = False

    # Track B fields
    dataset: Optional[str] = None
    dataset_size: Optional[int] = None
    is_binary: Optional[bool] = None
    experiment_id: str = ""

    def __post_init__(self) -> None:
        """Validate and harmonize configuration fields."""
        if self.allow_small_samples:
            self.diagnostic_mode = True

        self._validate()

        if not self.experiment_id:
            track_prefix = "a" if self.track == TRACK_A else "b"
            self.experiment_id = (
                f"rep_{track_prefix}_{self.n_qubits}q_d{self.depth}_{self.entanglement}"
                f"_n{self.n_initializations}_s{self.master_seed}"
            )

    def _validate(self) -> None:
        """Validate configuration parameters strictly."""
        if self.track not in SUPPORTED_TRACKS:
            raise ValueError(
                f"Unsupported track '{self.track}'. Supported: {SUPPORTED_TRACKS}."
            )

        if isinstance(self.n_qubits, bool) or not isinstance(self.n_qubits, int):
            raise TypeError("n_qubits must be an integer.")
        if not (2 <= self.n_qubits <= 10):
            raise ValueError(f"n_qubits={self.n_qubits} outside supported range [2, 10].")

        if isinstance(self.depth, bool) or not isinstance(self.depth, int):
            raise TypeError("depth must be an integer.")
        if not (1 <= self.depth <= 4):
            raise ValueError(f"depth={self.depth} outside supported range [1, 4].")

        if self.entanglement not in ("linear", "circular"):
            raise ValueError(
                f"Unsupported entanglement '{self.entanglement}'. "
                "Supported: ('linear', 'circular')."
            )

        if isinstance(self.n_initializations, bool) or not isinstance(self.n_initializations, int):
            raise TypeError("n_initializations must be an integer.")
        if self.n_initializations <= 0:
            raise ValueError(f"n_initializations must be positive, got {self.n_initializations}.")

        if not self.diagnostic_mode and self.n_initializations < MIN_INITIALIZATIONS:
            raise ValueError(
                f"Repeated initialization protocol requires at least {MIN_INITIALIZATIONS} "
                f"initializations (requested {self.n_initializations}). To allow smaller "
                f"diagnostic runs in unit tests, pass diagnostic_mode=True."
            )

        if self.device_name not in ("default.qubit", "lightning.qubit"):
            raise ValueError(
                f"Unsupported device '{self.device_name}'. Only default.qubit and "
                "lightning.qubit are supported."
            )

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RepeatedInitializationConfig":
        """Instantiate configuration from dictionary."""
        return cls(**data)

    def to_json(self, indent: int = 2) -> str:
        """Serialize configuration to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, json_str: str) -> "RepeatedInitializationConfig":
        """Deserialize configuration from JSON string."""
        return cls.from_dict(json.loads(json_str))


# ---------------------------------------------------------------------------
# 3. Individual Run Record
# ---------------------------------------------------------------------------


@dataclass
class InitializationRunResult:
    """
    Granular record of an individual gradient measurement within a repeated run.

    Preserves exact reproducibility seeds, per-run statistics, execution status,
    per-layer breakdown, raw gradient values, and failure diagnostics.
    """
    experiment_id: str
    configuration_id: str
    track: str
    n_qubits: int
    depth: int
    entanglement: str
    rotation_gates: str
    initialization_index: int
    initialization_seed: int
    param_shape: List[int]
    n_parameters: int
    initialization_distribution: str = "uniform U(0, 2*pi)"
    objective: str = ""
    observable: str = ""
    dataset: Optional[str] = None
    dataset_size: Optional[int] = None

    # Measurements (None if failed before calculation)
    gradient_l2_norm: Optional[float] = None
    gradient_mean: Optional[float] = None
    gradient_mean_abs: Optional[float] = None
    gradient_variance: Optional[float] = None
    gradient_std: Optional[float] = None
    near_zero_fraction: Optional[float] = None
    non_finite_count: int = 0
    per_layer_statistics: List[Dict[str, Any]] = field(default_factory=list)

    # Timing
    gradient_calculation_duration: float = 0.0

    # Status & Validation
    numerical_validation_status: str = "not_run"  # passed, failed, not_run
    run_status: str = "success"                   # success, failed, numerically_invalid
    failure_stage: Optional[str] = None
    failure_message: Optional[str] = None
    exception_type: Optional[str] = None

    # Raw gradients (preserved for archival / inspection)
    raw_quantum_gradient: Optional[List[float]] = None
    raw_head_w_gradient: Optional[List[float]] = None
    raw_head_b_gradient: Optional[List[float]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert record to JSON-compatible dictionary."""
        d: Dict[str, Any] = {}
        for k, v in asdict(self).items():
            if isinstance(v, (np.floating, float)):
                d[k] = float(v) if np.isfinite(v) else (None if np.isnan(v) else str(v))
            elif isinstance(v, (np.integer, int)):
                d[k] = int(v)
            elif isinstance(v, np.ndarray):
                d[k] = v.tolist()
            else:
                d[k] = v
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "InitializationRunResult":
        """Instantiate record from dictionary."""
        return cls(**data)


# ---------------------------------------------------------------------------
# 4. Repeated Initialization Result
# ---------------------------------------------------------------------------


@dataclass
class RepeatedInitializationResult:
    """
    Complete summary and granular output of a repeated gradient initialization sweep.

    Includes:
      - Full architecture configuration.
      - Master reproducibility seed.
      - Aggregate distributions of gradient L2 norm, mean abs, and variance.
      - Per-layer aggregated metrics.
      - Execution reliability counts (success, failure, numerical invalidity).
      - Individual run records.
    """
    configuration: Dict[str, Any]
    master_seed: int
    requested_initializations: int
    successful_initializations: int
    failed_initializations: int
    numerically_invalid_initializations: int
    success_rate: float
    failure_rate: float
    individual_runs: List[InitializationRunResult]
    aggregate_statistics: Dict[str, Any]
    per_layer_aggregates: List[Dict[str, Any]]
    reproducibility_metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to serializable dictionary."""
        return {
            "configuration": self.configuration,
            "master_seed": int(self.master_seed),
            "requested_initializations": int(self.requested_initializations),
            "successful_initializations": int(self.successful_initializations),
            "failed_initializations": int(self.failed_initializations),
            "numerically_invalid_initializations": int(self.numerically_invalid_initializations),
            "success_rate": float(self.success_rate),
            "failure_rate": float(self.failure_rate),
            "individual_runs": [run.to_dict() for run in self.individual_runs],
            "aggregate_statistics": _sanitize_for_json(self.aggregate_statistics),
            "per_layer_aggregates": _sanitize_for_json(self.per_layer_aggregates),
            "reproducibility_metadata": _sanitize_for_json(self.reproducibility_metadata),
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize result to JSON string."""
        return json.dumps(self.to_dict(), indent=indent, default=_json_fallback)

    def save(self, filepath: str) -> str:
        """
        Save result to disk as a structured JSON file.

        Args:
            filepath: Target file path.

        Returns:
            Canonical absolute path of saved file.
        """
        abs_path = os.path.abspath(filepath)
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)
        with open(abs_path, "w", encoding="utf-8") as f:
            f.write(self.to_json(indent=2))
        return abs_path

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RepeatedInitializationResult":
        """Reconstruct result object from dictionary."""
        d = dict(data)
        d["individual_runs"] = [
            InitializationRunResult.from_dict(r) if isinstance(r, dict) else r
            for r in d.get("individual_runs", [])
        ]
        return cls(**d)

    @classmethod
    def from_json(cls, json_str: str) -> "RepeatedInitializationResult":
        """Deserialize result from JSON string."""
        return cls.from_dict(json.loads(json_str))

    @classmethod
    def load(cls, filepath: str) -> "RepeatedInitializationResult":
        """
        Load and deserialize result from disk.

        Args:
            filepath: Path to saved JSON file.

        Returns:
            Instantiated RepeatedInitializationResult.
        """
        with open(filepath, "r", encoding="utf-8") as f:
            return cls.from_json(f.read())


def _json_fallback(obj: Any) -> Any:
    """JSON serialization fallback for NumPy types."""
    if isinstance(obj, (np.floating, float)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _sanitize_for_json(val: Any) -> Any:
    """Recursively clean dicts/lists for JSON compliance."""
    if isinstance(val, dict):
        return {k: _sanitize_for_json(v) for k, v in val.items()}
    elif isinstance(val, list):
        return [_sanitize_for_json(v) for v in val]
    elif isinstance(val, (np.floating, float)):
        return float(val) if np.isfinite(val) else None
    elif isinstance(val, (np.integer, int)):
        return int(val)
    elif isinstance(val, np.ndarray):
        return val.tolist()
    return val


# ---------------------------------------------------------------------------
# 5. Aggregate Statistics Calculation
# ---------------------------------------------------------------------------


def aggregate_gradient_measurements(
    runs: Sequence[InitializationRunResult],
    near_zero_threshold: float = NEAR_ZERO_GRADIENT_THRESHOLD,
) -> Dict[str, Any]:
    """
    Compute aggregate statistical summaries across multiple initialization runs.

    Uses sample standard deviation (ddof=1) across independent initializations.
    If fewer than 2 successful measurements are available, sample standard
    deviation is reported as None.

    Failed or numerically invalid measurements are never counted as zero gradients.

    Args:
        runs: Sequence of individual initialization run records.
        near_zero_threshold: Threshold defining near-zero gradients.

    Returns:
        Structured dictionary containing:
          - norm_distribution (mean, std, median, min, max, iqr)
          - magnitude_distribution (mean, std, median, variance across runs)
          - variance_distribution (mean, median, std of within-vector variances)
          - near_zero_behaviour (mean, median, fraction of near-zero initializations)
          - reliability (requested, successful, failed, invalid counts and rates)
    """
    n_requested = len(runs)
    if n_requested == 0:
        return {
            "requested_initializations": 0,
            "successful_initializations": 0,
            "failed_initializations": 0,
            "numerically_invalid_initializations": 0,
            "success_rate": 0.0,
            "failure_rate": 0.0,
            "norm_distribution": {},
            "magnitude_distribution": {},
            "variance_distribution": {},
            "near_zero_behaviour": {},
        }

    # Partition by status
    successful = [r for r in runs if r.run_status == "success"]
    failed = [r for r in runs if r.run_status == "failed"]
    numerically_invalid = [r for r in runs if r.run_status == "numerically_invalid"]

    n_success = len(successful)
    n_failed = len(failed)
    n_invalid = len(numerically_invalid)

    success_rate = float(n_success / n_requested)
    failure_rate = float((n_failed + n_invalid) / n_requested)

    reliability = {
        "requested_initializations": n_requested,
        "successful_initializations": n_success,
        "failed_initializations": n_failed,
        "numerically_invalid_initializations": n_invalid,
        "success_rate": success_rate,
        "failure_rate": failure_rate,
    }

    if n_success == 0:
        return {
            **reliability,
            "norm_distribution": {
                "mean_l2_norm": None,
                "std_l2_norm": None,
                "median_l2_norm": None,
                "min_l2_norm": None,
                "max_l2_norm": None,
                "iqr_l2_norm": None,
            },
            "magnitude_distribution": {
                "mean_of_mean_abs": None,
                "std_of_mean_abs": None,
                "median_mean_abs": None,
                "variance_of_mean_abs": None,
            },
            "variance_distribution": {
                "mean_gradient_variance": None,
                "median_gradient_variance": None,
                "std_gradient_variance": None,
            },
            "near_zero_behaviour": {
                "mean_near_zero_fraction": None,
                "median_near_zero_fraction": None,
                "near_zero_initialization_fraction": None,
            },
        }

    # Extract metrics from successful runs only (never impute zeros for failed runs)
    l2_norms = np.array([r.gradient_l2_norm for r in successful], dtype=np.float64)
    mean_abs_vals = np.array([r.gradient_mean_abs for r in successful], dtype=np.float64)
    variances = np.array([r.gradient_variance for r in successful], dtype=np.float64)
    nz_fractions = np.array([r.near_zero_fraction for r in successful], dtype=np.float64)

    # 1. Gradient Norm Distribution
    mean_norm = float(np.mean(l2_norms))
    median_norm = float(np.median(l2_norms))
    min_norm = float(np.min(l2_norms))
    max_norm = float(np.max(l2_norms))
    q25_norm = float(np.percentile(l2_norms, 25))
    q75_norm = float(np.percentile(l2_norms, 75))
    iqr_norm = float(q75_norm - q25_norm)

    std_norm = float(np.std(l2_norms, ddof=1)) if n_success >= 2 else None

    norm_distribution = {
        "mean_l2_norm": mean_norm,
        "std_l2_norm": std_norm,
        "median_l2_norm": median_norm,
        "min_l2_norm": min_norm,
        "max_l2_norm": max_norm,
        "iqr_l2_norm": iqr_norm,
    }

    # 2. Gradient Magnitude Distribution
    mean_mean_abs = float(np.mean(mean_abs_vals))
    median_mean_abs = float(np.median(mean_abs_vals))
    std_mean_abs = float(np.std(mean_abs_vals, ddof=1)) if n_success >= 2 else None
    var_mean_abs = float(np.var(mean_abs_vals, ddof=1)) if n_success >= 2 else None

    magnitude_distribution = {
        "mean_of_mean_abs": mean_mean_abs,
        "std_of_mean_abs": std_mean_abs,
        "median_mean_abs": median_mean_abs,
        "variance_of_mean_abs": var_mean_abs,
    }

    # 3. Gradient Variance Distribution (within-vector variances across runs)
    mean_var = float(np.mean(variances))
    median_var = float(np.median(variances))
    std_var = float(np.std(variances, ddof=1)) if n_success >= 2 else None

    variance_distribution = {
        "mean_gradient_variance": mean_var,
        "median_gradient_variance": median_var,
        "std_gradient_variance": std_var,
    }

    # 4. Near-Zero Behaviour
    mean_nz = float(np.mean(nz_fractions))
    median_nz = float(np.median(nz_fractions))
    # Fraction of initializations where majority (>50%) of gradients are near zero
    nz_dominant_count = int(np.sum(nz_fractions > 0.5))
    nz_init_fraction = float(nz_dominant_count / n_success)

    near_zero_behaviour = {
        "mean_near_zero_fraction": mean_nz,
        "median_near_zero_fraction": median_nz,
        "near_zero_initialization_fraction": nz_init_fraction,
        "near_zero_threshold": near_zero_threshold,
    }

    return {
        **reliability,
        "norm_distribution": norm_distribution,
        "magnitude_distribution": magnitude_distribution,
        "variance_distribution": variance_distribution,
        "near_zero_behaviour": near_zero_behaviour,
    }


# ---------------------------------------------------------------------------
# 6. Per-Layer Aggregation
# ---------------------------------------------------------------------------


def aggregate_per_layer_measurements(
    runs: Sequence[InitializationRunResult],
) -> List[Dict[str, Any]]:
    """
    Compute aggregate gradient statistics for each variational layer across initializations.

    Validates that all successful runs share the identical parameter shape and depth.
    If parameter shapes differ or no successful runs exist, returns an empty list
    or skips incompatible entries.

    Args:
        runs: Sequence of individual run records.

    Returns:
        List of dicts, one per variational layer.
    """
    successful = [r for r in runs if r.run_status == "success" and r.per_layer_statistics]
    if not successful:
        return []

    # Verify uniform depth across runs
    first_shape = tuple(successful[0].param_shape)
    first_n_layers = len(successful[0].per_layer_statistics)

    valid_runs = []
    for r in successful:
        if tuple(r.param_shape) == first_shape and len(r.per_layer_statistics) == first_n_layers:
            valid_runs.append(r)

    if not valid_runs:
        return []

    n_runs = len(valid_runs)
    layer_aggregates: List[Dict[str, Any]] = []

    for l_idx in range(first_n_layers):
        l2_norms = []
        means = []
        mean_abs_vals = []
        variances = []
        nz_fractions = []
        n_params = valid_runs[0].per_layer_statistics[l_idx].get("n_parameters", 0)

        for r in valid_runs:
            layer_record = r.per_layer_statistics[l_idx]
            norm_val = layer_record.get("gradient_l2_norm")
            if norm_val is not None and np.isfinite(norm_val):
                l2_norms.append(float(norm_val))
            mean_val = layer_record.get("gradient_mean")
            if mean_val is not None and np.isfinite(mean_val):
                means.append(float(mean_val))
            mean_abs_val = layer_record.get("gradient_mean_abs")
            if mean_abs_val is not None and np.isfinite(mean_abs_val):
                mean_abs_vals.append(float(mean_abs_val))
            var_val = layer_record.get("gradient_variance")
            if var_val is not None and np.isfinite(var_val):
                variances.append(float(var_val))
            nz_val = layer_record.get("near_zero_fraction")
            if nz_val is not None and np.isfinite(nz_val):
                nz_fractions.append(float(nz_val))

        if not l2_norms:
            layer_aggregates.append({
                "layer_index": l_idx,
                "n_parameters": n_params,
                "n_observations": 0,
            })
            continue

        l2_arr = np.array(l2_norms, dtype=np.float64)
        mean_l2 = float(np.mean(l2_arr))
        median_l2 = float(np.median(l2_arr))
        std_l2 = float(np.std(l2_arr, ddof=1)) if len(l2_arr) >= 2 else None

        mean_abs_arr = np.array(mean_abs_vals, dtype=np.float64) if mean_abs_vals else np.array([])
        mean_mean_abs = float(np.mean(mean_abs_arr)) if len(mean_abs_arr) > 0 else None

        var_arr = np.array(variances, dtype=np.float64) if variances else np.array([])
        mean_var = float(np.mean(var_arr)) if len(var_arr) > 0 else None

        nz_arr = np.array(nz_fractions, dtype=np.float64) if nz_fractions else np.array([])
        mean_nz = float(np.mean(nz_arr)) if len(nz_arr) > 0 else None

        layer_aggregates.append({
            "layer_index": l_idx,
            "n_parameters": n_params,
            "n_observations": len(l2_arr),
            "mean_l2_norm": mean_l2,
            "std_l2_norm": std_l2,
            "median_l2_norm": median_l2,
            "mean_mean_abs": mean_mean_abs,
            "mean_variance": mean_var,
            "mean_near_zero_fraction": mean_nz,
        })

    return layer_aggregates


# ---------------------------------------------------------------------------
# 7. Repeated Runner Execution
# ---------------------------------------------------------------------------


def run_repeated_gradient_measurements(
    config: RepeatedInitializationConfig,
    vqc_classifier: Optional[Any] = None,
    X_batch: Optional[np.ndarray] = None,
    y_batch: Optional[np.ndarray] = None,
) -> RepeatedInitializationResult:
    """
    Execute repeated VQC gradient measurements across independent random initializations.

    Guarantees:
      1. Derived seeds are strictly independent and deterministic from master_seed.
      2. Global NumPy random state is never mutated.
      3. A freshly initialized parameter tensor is generated for each run.
      4. Single-run exceptions are contained, recorded, and do not crash the sweep.
      5. Aggregate distributions and per-layer metrics are calculated over successful runs.

    Args:
        config: RepeatedInitializationConfig instance.
        vqc_classifier: Fitted VQCClassifier (Track B only).
        X_batch: Feature batch (Track B only).
        y_batch: Label batch (Track B only).

    Returns:
        RepeatedInitializationResult with all individual runs and aggregate statistics.
    """
    # Preserve global NumPy random state so 3rd party internal operations (e.g. PennyLane device init)
    # never mutate the caller's global random state.
    orig_rng_state = np.random.get_state()

    try:
        # 1. Derive independent seeds
        seeds = derive_trial_seeds(base_seed=config.master_seed, n_trials=config.n_initializations)
        validate_initialization_seeds(seeds)

        # 2. Derive parameter dimensions
        gate_list = parse_rotation_gates(config.rotation_gates)
        n_gates = len(gate_list)
        param_shape = [config.depth, config.n_qubits, n_gates]
        param_shape_tuple = (config.depth, config.n_qubits, n_gates)
        n_params = int(np.prod(param_shape))

        config_id = (
            f"{config.track[:1]}_{config.n_qubits}q_d{config.depth}_{config.entanglement}"
        )

        individual_runs: List[InitializationRunResult] = []

        # 3. Execute sweep across initializations
        for init_idx, s in enumerate(seeds):
            t_run_start = time.perf_counter()
            exp_id = f"{config_id}_idx{init_idx}_s{s}"

            try:
                # Generate fresh, isolated parameter tensor
                fresh_params = initialize_parameters(
                    n_qubits=config.n_qubits,
                    depth=config.depth,
                    rotation_gates=config.rotation_gates,
                    seed=s,
                )

                # Build single-measurement config
                meas_cfg = GradientMeasurementConfig(
                    track=config.track,
                    n_qubits=config.n_qubits,
                    depth=config.depth,
                    entanglement=config.entanglement,
                    rotation_gates=config.rotation_gates,
                    init_seed=s,
                    near_zero_threshold=config.near_zero_threshold,
                    validate_finite_diff=config.validate_finite_diff,
                    device_name=config.device_name,
                    shots=config.shots,
                    experiment_id=exp_id,
                    dataset=config.dataset,
                    dataset_size=config.dataset_size,
                    is_binary=config.is_binary,
                )

                # If Track B, update classifier weights with fresh_params copy
                if config.track == TRACK_B and vqc_classifier is not None:
                    if hasattr(vqc_classifier, "weights_"):
                        vqc_classifier.weights_ = np.copy(fresh_params)

                # Invoke Day 37 measurement module
                meas_res: GradientMeasurementResult = measure_vqc_gradients(
                    config=meas_cfg,
                    params=fresh_params,
                    vqc_classifier=vqc_classifier,
                    X_batch=X_batch,
                    y_batch=y_batch,
                )

                t_run_end = time.perf_counter()

                # Extract per-layer statistics as list of dicts
                layer_stats_dicts = [
                    ls.to_dict() if hasattr(ls, "to_dict") else dict(ls)
                    for ls in meas_res.layer_gradient_stats
                ]

                q_stats = meas_res.quantum_gradient_stats

                if meas_res.status == "success":
                    run_rec = InitializationRunResult(
                        experiment_id=exp_id,
                        configuration_id=config_id,
                        track=config.track,
                        n_qubits=config.n_qubits,
                        depth=config.depth,
                        entanglement=config.entanglement,
                        rotation_gates=config.rotation_gates,
                        initialization_index=init_idx,
                        initialization_seed=s,
                        param_shape=param_shape,
                        n_parameters=n_params,
                        objective=meas_res.objective_name,
                        observable=meas_res.observable,
                        dataset=config.dataset,
                        dataset_size=config.dataset_size,
                        gradient_l2_norm=q_stats.gradient_l2_norm if q_stats else None,
                        gradient_mean=q_stats.gradient_mean if q_stats else None,
                        gradient_mean_abs=q_stats.gradient_mean_abs if q_stats else None,
                        gradient_variance=q_stats.gradient_variance if q_stats else None,
                        gradient_std=q_stats.gradient_std if q_stats else None,
                        near_zero_fraction=q_stats.near_zero_fraction if q_stats else None,
                        non_finite_count=q_stats.n_non_finite if q_stats else 0,
                        per_layer_statistics=layer_stats_dicts,
                        gradient_calculation_duration=meas_res.gradient_calculation_time_s,
                        numerical_validation_status=meas_res.validation_status,
                        run_status="success",
                        raw_quantum_gradient=meas_res.raw_quantum_gradient,
                        raw_head_w_gradient=meas_res.raw_head_w_gradient,
                        raw_head_b_gradient=meas_res.raw_head_b_gradient,
                    )
                elif meas_res.status == "numerically_invalid":
                    run_rec = InitializationRunResult(
                        experiment_id=exp_id,
                        configuration_id=config_id,
                        track=config.track,
                        n_qubits=config.n_qubits,
                        depth=config.depth,
                        entanglement=config.entanglement,
                        rotation_gates=config.rotation_gates,
                        initialization_index=init_idx,
                        initialization_seed=s,
                        param_shape=param_shape,
                        n_parameters=n_params,
                        objective=meas_res.objective_name,
                        observable=meas_res.observable,
                        dataset=config.dataset,
                        dataset_size=config.dataset_size,
                        non_finite_count=q_stats.n_non_finite if q_stats else 1,
                        per_layer_statistics=layer_stats_dicts,
                        gradient_calculation_duration=meas_res.gradient_calculation_time_s,
                        numerical_validation_status=meas_res.validation_status,
                        run_status="numerically_invalid",
                        failure_stage="numerical_validation",
                        failure_message=meas_res.validation_failure_details or "Non-finite gradients detected",
                        raw_quantum_gradient=meas_res.raw_quantum_gradient,
                    )
                else:
                    run_rec = InitializationRunResult(
                        experiment_id=exp_id,
                        configuration_id=config_id,
                        track=config.track,
                        n_qubits=config.n_qubits,
                        depth=config.depth,
                        entanglement=config.entanglement,
                        rotation_gates=config.rotation_gates,
                        initialization_index=init_idx,
                        initialization_seed=s,
                        param_shape=param_shape,
                        n_parameters=n_params,
                        objective=meas_res.objective_name,
                        observable=meas_res.observable,
                        dataset=config.dataset,
                        dataset_size=config.dataset_size,
                        run_status="failed",
                        failure_stage=meas_res.failure_stage or "gradient_calculation",
                        failure_message=meas_res.failure_message or "Measurement failed",
                    )

            except Exception as exc:
                t_run_end = time.perf_counter()
                run_rec = InitializationRunResult(
                    experiment_id=exp_id,
                    configuration_id=config_id,
                    track=config.track,
                    n_qubits=config.n_qubits,
                    depth=config.depth,
                    entanglement=config.entanglement,
                    rotation_gates=config.rotation_gates,
                    initialization_index=init_idx,
                    initialization_seed=s,
                    param_shape=param_shape,
                    n_parameters=n_params,
                    gradient_calculation_duration=t_run_end - t_run_start,
                    run_status="failed",
                    failure_stage="execution_loop",
                    failure_message=str(exc),
                    exception_type=type(exc).__name__,
                )

            individual_runs.append(run_rec)

        # 4. Compute aggregate statistics across initializations
        agg_stats = aggregate_gradient_measurements(
            individual_runs, near_zero_threshold=config.near_zero_threshold
        )

        # 5. Compute per-layer aggregates
        per_layer_agg = aggregate_per_layer_measurements(individual_runs)

        # 6. Metadata
        metadata = {
            "pennylane_version": qml.__version__,
            "numpy_version": np.__version__,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "near_zero_threshold": config.near_zero_threshold,
            "sample_std_convention": "ddof=1 (sample standard deviation across initializations)",
        }

        return RepeatedInitializationResult(
            configuration=config.to_dict(),
            master_seed=config.master_seed,
            requested_initializations=config.n_initializations,
            successful_initializations=agg_stats["successful_initializations"],
            failed_initializations=agg_stats["failed_initializations"],
            numerically_invalid_initializations=agg_stats["numerically_invalid_initializations"],
            success_rate=agg_stats["success_rate"],
            failure_rate=agg_stats["failure_rate"],
            individual_runs=individual_runs,
            aggregate_statistics=agg_stats,
            per_layer_aggregates=per_layer_agg,
            reproducibility_metadata=metadata,
        )
    finally:
        np.random.set_state(orig_rng_state)
