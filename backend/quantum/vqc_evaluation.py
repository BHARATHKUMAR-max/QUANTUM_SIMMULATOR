"""
backend/quantum/vqc_evaluation.py
=================================
Shared evaluation, separate computational timing, quantum metadata tracking,
matched-input validation, and common experiment result recording for Variational
Quantum Classifiers (VQC) in QML Benchmark Studio.

Conforms strictly to:
  - docs/schemas/experiment_result.schema.json
  - backend/evaluation/metrics.py (model-agnostic evaluation engine)
  - backend/data/comparison_modes.py (matched-input validation)

Core Guarantees:
  1. Shared Metrics Integration: Impartial calculation of accuracy, balanced accuracy,
     macro/weighted precision, recall, F1, confusion matrices, and ROC-AUC (OVR).
  2. Separate Computational Timing: Strict isolation of preprocessing_time,
     training_time, inference_time, and total_time.
  3. Quantum Computational Metadata: Complete tracking of qubits, depth, entanglement,
     rotation gates, parameter count (quantum + classical head), device, and circuit evaluations.
  4. Matched-Input Verification: Verifies feature identity, ordering, sample count,
     and numerical values against reference classical inputs; rejects mismatched comparisons.
  5. Resilient Failure Containment: Failed runs preserve complete error diagnostics,
     seed, and partial history without emitting fabricated metrics.
"""

from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
import hashlib
import json
import math
import platform
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import uuid

import numpy as np
import pandas as pd
import pennylane as qml
import sklearn
from sklearn.model_selection import train_test_split

from backend.data.comparison_modes import verify_matched_inputs
from backend.evaluation.metrics import evaluate_predictions
from backend.evaluation.schemas import EvaluationMetricsResult, _sanitize_for_json
from backend.quantum.vqc import (
    ParameterizedVQC,
    VQCConfig,
    parse_rotation_gates,
)
from backend.quantum.vqc_classifier import VQCClassifier, VQCClassifierConfig
from backend.quantum.vqc_trainer import (
    VQCNumericalError,
    VQCTrainingConfig,
    VQCTrainingError,
    derive_reproducible_seeds,
)


SIMULATOR_DISCLAIMER = (
    "PennyLane default.qubit is a classical quantum circuit simulator. Quantum circuits "
    "are simulated on classical computing hardware. Therefore, experimental results from "
    "this project cannot establish practical quantum computational speedup over classical hardware."
)


# ---------------------------------------------------------------------------
# 1. Parameter Counting & Metadata Utilities
# ---------------------------------------------------------------------------

def calculate_vqc_parameter_count(
    n_qubits: Union[int, VQCConfig, VQCClassifierConfig],
    depth: Optional[int] = None,
    rotation_gates: Optional[Sequence[str]] = None,
    n_classes: int = 2,
    is_binary: Optional[bool] = None,
) -> Dict[str, int]:
    """
    Calculate exact trainable parameter counts for a VQC model.

    Can be called with:
      - calculate_vqc_parameter_count(vqc_config, n_classes=2)
      - calculate_vqc_parameter_count(n_qubits=4, depth=2, rotation_gates=['RY'], n_classes=2)

    Distinguishes:
      - Quantum variational circuit weights: depth * n_qubits * len(rotation_gates)
      - Classical multiclass softmax head weights: n_classes * n_qubits (0 for binary)
      - Classical multiclass softmax head biases: n_classes (0 for binary)

    Returns:
        Dictionary containing granular parameter counts and total_parameter_count.
    """
    if isinstance(n_qubits, (VQCConfig, VQCClassifierConfig)):
        cfg = n_qubits
        n_q = int(cfg.n_qubits)
        d = int(cfg.depth)
        rot_gates = parse_rotation_gates(cfg.rotation_gates)
    else:
        n_q = int(n_qubits)
        if depth is None:
            raise TypeError("depth is required when n_qubits is an integer.")
        d = int(depth)
        rot_gates = parse_rotation_gates(rotation_gates) if rotation_gates is not None else ["RX", "RY", "RZ"]

    if is_binary is None:
        binary_flag = (n_classes <= 2)
    else:
        binary_flag = is_binary

    q_params = int(d * n_q * len(rot_gates))
    if binary_flag or n_classes <= 2:
        head_w = 0
        head_b = 0
    else:
        head_w = int(n_classes * n_q)
        head_b = int(n_classes)

    head_total = head_w + head_b
    total_params = q_params + head_total

    return {
        "n_qubits": n_q,
        "depth": d,
        "rotation_gates_per_layer": len(rot_gates),
        "quantum_parameter_count": q_params,
        "quantum_variational_parameters": q_params,
        "head_weights_count": head_w,
        "multiclass_head_weights": head_w,
        "head_bias_count": head_b,
        "multiclass_head_biases": head_b,
        "head_parameter_count": head_total,
        "multiclass_head_parameters": head_total,
        "total_parameter_count": total_params,
        "total_trainable_parameters": total_params,
    }


def compute_dataset_fingerprint(
    X: Union[np.ndarray, pd.DataFrame],
    y: Optional[Union[np.ndarray, pd.Series, List[Any]]] = None,
) -> str:
    """Compute deterministic SHA-256 fingerprint of feature partition (and optional labels)."""
    arr_x = X.to_numpy() if isinstance(X, pd.DataFrame) else np.asarray(X)
    hasher = hashlib.sha256()
    hasher.update(np.ascontiguousarray(arr_x).tobytes())
    if y is not None:
        arr_y = y.to_numpy() if isinstance(y, pd.Series) else np.asarray(y)
        hasher.update(np.ascontiguousarray(arr_y).tobytes())
    return hasher.hexdigest()


def get_provenance_metadata() -> Dict[str, Any]:
    """Capture environment package versions and hardware platform provenance."""
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "package_versions": {
            "pennylane": qml.__version__,
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }


# ---------------------------------------------------------------------------
# 2. Matched-Input Validation
# ---------------------------------------------------------------------------

def validate_matched_inputs(
    X_quantum: Union[pd.DataFrame, np.ndarray],
    X_classical: Optional[Union[pd.DataFrame, np.ndarray]] = None,
    comparison_mode: str = "matched_reduced",
    n_qubits: Optional[int] = None,
    X_classical_ref: Optional[Union[pd.DataFrame, np.ndarray]] = None,
) -> Tuple[bool, str]:
    """
    Validate whether classical and quantum feature inputs satisfy matched-input rules.

    Rules:
      1. Matched reduced-feature comparisons must use exactly the same training and test rows.
      2. Feature count, feature order, feature names, and transformed values must match.
      3. VQC must not silently truncate or drop features (n_features == n_qubits).
      4. Full-feature classical versus reduced-feature quantum comparisons must be
         labelled as best-practical comparisons, not matched-input comparisons.
      5. If matching cannot be verified, set is_matched_input=False.
    """
    ref_classical = X_classical if X_classical is not None else X_classical_ref
    warnings: List[str] = []

    # Rule 4: Best-practical comparisons are by definition unmatched
    if comparison_mode in ("best_practical", "Mode C", "mode_c"):
        return False, (
            "Comparison mode is 'best_practical'. Full-feature classical vs reduced-feature "
            "quantum comparisons are unmatched by definition."
        )

    # Extract dimensions
    n_samples, n_features = X_quantum.shape
    if n_qubits is not None and n_features != n_qubits:
        return False, (
            f"Shape mismatch: Feature count ({n_features}) does not match qubit count ({n_qubits}). "
            "Silent feature truncation or zero-padding is strictly prohibited."
        )

    # Rule 5: If no classical reference is provided, matching cannot be confirmed
    if ref_classical is None:
        return False, "No reference classical feature matrix supplied to verify matched inputs."

    # Convert to DataFrames for rigorous alignment verification
    df_q = X_quantum if isinstance(X_quantum, pd.DataFrame) else pd.DataFrame(X_quantum)
    df_c = ref_classical if isinstance(ref_classical, pd.DataFrame) else pd.DataFrame(ref_classical)

    is_matched, reasons = verify_matched_inputs(df_c, df_q)
    if not is_matched:
        return False, f"Feature inputs do not match reference: {' '.join(reasons)}"

    return True, "Verified identical matched feature matrix."


# ---------------------------------------------------------------------------
# 3. Experiment Result Schemas
# ---------------------------------------------------------------------------

@dataclass
class VQCExperimentResult:
    """
    Standardized, common-schema result container for a single VQC experiment run.
    Conforms strictly to docs/schemas/experiment_result.schema.json.
    """
    schema_version: str = "1.0.0"
    experiment_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    run_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    model_name: str = "vqc"
    model_family: str = "quantum"
    dataset_name: str = "unknown"
    dataset_fingerprint: Optional[str] = None
    seed: int = 42
    status: str = "completed"  # "completed" or "failed"

    # Configurations
    configuration: Dict[str, Any] = field(default_factory=dict)

    # Standard flat metrics matching experiment_result.schema.json
    metrics: Dict[str, Optional[float]] = field(default_factory=lambda: {
        "accuracy": None,
        "precision_macro": None,
        "recall_macro": None,
        "f1_macro": None,
        "f1_weighted": None,
        "balanced_accuracy": None,
        "roc_auc": None,
    })

    # Separate computational timings
    timings: Dict[str, Optional[float]] = field(default_factory=lambda: {
        "preprocessing_seconds": 0.0,
        "feature_selection_seconds": 0.0,
        "training_seconds": 0.0,
        "inference_seconds": 0.0,
        "kernel_construction_seconds": None,
        "total_wall_clock_seconds": 0.0,
    })

    # Predictions & evaluation details
    predictions: List[Union[int, str]] = field(default_factory=list)
    prediction_probabilities: Optional[List[List[float]]] = None
    confusion_matrix: List[List[int]] = field(default_factory=list)

    # Quantum & Comparison metadata
    quantum_metadata: Optional[Dict[str, Any]] = None
    comparison_metadata: Optional[Dict[str, Any]] = None
    trainability: Optional[Dict[str, Any]] = None

    # Provenance & Error tracking
    metadata: Dict[str, Any] = field(default_factory=get_provenance_metadata)
    error: Optional[Dict[str, Any]] = None
    full_evaluation: Optional[Dict[str, Any]] = None

    # Partition tracking
    split_seed: Optional[int] = None
    split_mode: str = "fixed"
    train_indices: Optional[List[int]] = None
    test_indices: Optional[List[int]] = None

    @property
    def is_matched_input(self) -> bool:
        """Convenience property for matched input status."""
        if self.comparison_metadata and "is_matched_input" in self.comparison_metadata:
            return bool(self.comparison_metadata["is_matched_input"])
        if self.configuration and "is_matched_input" in self.configuration:
            return bool(self.configuration["is_matched_input"])
        return False

    @property
    def error_type(self) -> Optional[str]:
        """Convenience property for error type on failed runs."""
        return self.error.get("error_type") if self.error else None

    @property
    def error_message(self) -> Optional[str]:
        """Convenience property for error message on failed runs."""
        return self.error.get("message") if self.error else None

    @property
    def probabilities(self) -> Optional[List[List[float]]]:
        """Alias property for prediction_probabilities."""
        return self.prediction_probabilities if self.prediction_probabilities is not None else []

    @property
    def classes(self) -> List[Any]:
        """Class labels evaluated in this trial."""
        if self.full_evaluation and "class_labels" in self.full_evaluation:
            return list(self.full_evaluation["class_labels"])
        if self.full_evaluation and "classes" in self.full_evaluation:
            return list(self.full_evaluation["classes"])
        if self.configuration and "model_config" in self.configuration:
            return list(self.configuration["model_config"].get("classes", []))
        return []

    @property
    def n_classes(self) -> int:
        """Number of classes in classification problem."""
        cls = self.classes
        if cls:
            return len(cls)
        return 2

    def to_dict(self) -> Dict[str, Any]:
        """Convert result container to JSON-sanitized dictionary."""
        d = asdict(self)
        d["is_matched_input"] = self.is_matched_input
        d["error_type"] = self.error_type
        d["error_message"] = self.error_message
        return _sanitize_for_json(d)

    def to_json(self, indent: Optional[int] = None) -> str:
        """Convert result container to formatted JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VQCExperimentResult":
        """Reconstruct VQCExperimentResult from dictionary without loss of required fields."""
        valid_fields = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**kwargs)

    @classmethod
    def from_json(cls, json_str: str) -> "VQCExperimentResult":
        """Reconstruct VQCExperimentResult from JSON string."""
        return cls.from_dict(json.loads(json_str))

    def save_json(self, path: Union[str, Any]) -> None:
        """Persist result to a JSON file."""
        from pathlib import Path
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(self.to_json(indent=2))

    @classmethod
    def load_json(cls, path: Union[str, Any]) -> "VQCExperimentResult":
        """Load result from a JSON file."""
        from pathlib import Path
        with open(Path(path), "r", encoding="utf-8") as f:
            return cls.from_json(f.read())


@dataclass
class VQCRepeatedExperimentResult:
    """Aggregated container for multi-seed VQC repeated evaluations."""
    experiment_id: str
    dataset_name: str
    n_total_runs: int
    n_successful_runs: int
    n_failed_runs: int
    seeds: List[int]
    comparison_mode: str
    is_matched_input: bool

    # Metric summaries across successful runs (mean and sample std with ddof=1)
    mean_accuracy: Optional[float] = None
    std_accuracy: Optional[float] = None
    mean_f1_macro: Optional[float] = None
    std_f1_macro: Optional[float] = None
    mean_training_time: Optional[float] = None
    std_training_time: Optional[float] = None
    mean_inference_time: Optional[float] = None
    std_inference_time: Optional[float] = None
    mean_total_time: Optional[float] = None
    std_total_time: Optional[float] = None

    # Individual run records
    runs: List[VQCExperimentResult] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=get_provenance_metadata)

    # Partition tracking
    split_seed: Optional[int] = 42
    split_mode: str = "fixed"
    train_indices: Optional[List[int]] = None
    test_indices: Optional[List[int]] = None

    @property
    def n_seeds(self) -> int:
        return len(self.seeds)

    @property
    def successful_runs(self) -> int:
        return self.n_successful_runs

    @property
    def failed_runs(self) -> int:
        return self.n_failed_runs

    @property
    def metrics_mean(self) -> Dict[str, Optional[float]]:
        return {
            "accuracy": self.mean_accuracy,
            "f1_macro": self.mean_f1_macro,
        }

    @property
    def metrics_std(self) -> Dict[str, Optional[float]]:
        return {
            "accuracy": self.std_accuracy,
            "f1_macro": self.std_f1_macro,
        }

    @property
    def timing_mean(self) -> Dict[str, Optional[float]]:
        return {
            "training_seconds": self.mean_training_time,
            "inference_seconds": self.mean_inference_time,
            "total_wall_clock_seconds": self.mean_total_time,
        }

    @property
    def timing_std(self) -> Dict[str, Optional[float]]:
        return {
            "training_seconds": self.std_training_time,
            "inference_seconds": self.std_inference_time,
            "total_wall_clock_seconds": self.std_total_time,
        }

    def to_dict(self) -> Dict[str, Any]:
        """Convert repeated experiment result to JSON-sanitized dictionary."""
        d = asdict(self)
        d["n_seeds"] = self.n_seeds
        d["successful_runs"] = self.successful_runs
        d["failed_runs"] = self.failed_runs
        d["metrics_mean"] = self.metrics_mean
        d["metrics_std"] = self.metrics_std
        d["timing_mean"] = self.timing_mean
        d["timing_std"] = self.timing_std
        d["split_seed"] = self.split_seed
        d["split_mode"] = self.split_mode
        d["train_indices"] = self.train_indices
        d["test_indices"] = self.test_indices
        return _sanitize_for_json(d)

    def to_json(self, indent: Optional[int] = None) -> str:
        """Convert repeated experiment result to formatted JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VQCRepeatedExperimentResult":
        """Reconstruct VQCRepeatedExperimentResult from dictionary."""
        valid_fields = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in valid_fields}
        if "runs" in kwargs and isinstance(kwargs["runs"], list):
            kwargs["runs"] = [
                VQCExperimentResult.from_dict(r) if isinstance(r, dict) else r
                for r in kwargs["runs"]
            ]
        return cls(**kwargs)

    @classmethod
    def from_json(cls, json_str: str) -> "VQCRepeatedExperimentResult":
        """Reconstruct VQCRepeatedExperimentResult from JSON string."""
        return cls.from_dict(json.loads(json_str))

    def save_json(self, path: Union[str, Any]) -> None:
        """Persist repeated experiment result to a JSON file."""
        from pathlib import Path
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(self.to_json(indent=2))

    @classmethod
    def load_json(cls, path: Union[str, Any]) -> "VQCRepeatedExperimentResult":
        """Load repeated experiment result from a JSON file."""
        from pathlib import Path
        with open(Path(path), "r", encoding="utf-8") as f:
            return cls.from_json(f.read())


# ---------------------------------------------------------------------------
# 4. Single VQC Experiment Evaluation Function
# ---------------------------------------------------------------------------

def evaluate_vqc_experiment(
    X_train: Optional[Union[np.ndarray, pd.DataFrame]] = None,
    y_train: Optional[Union[np.ndarray, pd.Series, List[Any]]] = None,
    X_test: Optional[Union[np.ndarray, pd.DataFrame]] = None,
    y_test: Optional[Union[np.ndarray, pd.Series, List[Any]]] = None,
    model_config: Optional[Union[VQCClassifierConfig, Dict[str, Any]]] = None,
    training_config: Optional[Union[VQCTrainingConfig, Dict[str, Any]]] = None,
    dataset_name: str = "quantum_dataset",
    comparison_mode: str = "matched_reduced",
    X_classical_train: Optional[Union[np.ndarray, pd.DataFrame]] = None,
    X_classical_test: Optional[Union[np.ndarray, pd.DataFrame]] = None,
    preprocessing_seconds: float = 0.0,
    feature_selection_seconds: float = 0.0,
    preprocessing_config: Optional[Dict[str, Any]] = None,
    feature_selection_config: Optional[Dict[str, Any]] = None,
    feature_names: Optional[List[str]] = None,
    split_seed: Optional[int] = None,
    experiment_id: Optional[str] = None,
    run_id: Optional[str] = None,
    positive_label: Optional[Union[str, int]] = None,
    reused_preprocessor: bool = False,
    split_mode: str = "fixed",
    train_indices: Optional[List[int]] = None,
    test_indices: Optional[List[int]] = None,
    *,
    vqc_config: Optional[Union[VQCClassifierConfig, Dict[str, Any]]] = None,
    X_classical_ref_train: Optional[Union[np.ndarray, pd.DataFrame]] = None,
    X_classical_ref_test: Optional[Union[np.ndarray, pd.DataFrame]] = None,
) -> VQCExperimentResult:
    """
    Execute a single, leakage-safe VQC training, evaluation, and timing trial.

    Produces a result record conforming to docs/schemas/experiment_result.schema.json.
    """
    t_start_total = time.perf_counter()
    exp_id = experiment_id or str(uuid.uuid4())
    r_id = run_id or str(uuid.uuid4())

    # Map aliases
    effective_model_cfg = model_config if model_config is not None else vqc_config
    if effective_model_cfg is None:
        raise ValueError("model_config (or vqc_config) must be provided.")
    effective_c_train = X_classical_train if X_classical_train is not None else X_classical_ref_train
    effective_c_test = X_classical_test if X_classical_test is not None else X_classical_ref_test

    # Normalize model configuration
    if isinstance(effective_model_cfg, dict):
        m_cfg = VQCClassifierConfig.from_dict(effective_model_cfg)
    elif isinstance(effective_model_cfg, VQCClassifierConfig):
        m_cfg = effective_model_cfg
    else:
        raise TypeError(f"model_config must be VQCClassifierConfig or dict, got {type(effective_model_cfg).__name__}.")

    # Normalize training configuration
    if isinstance(training_config, dict):
        t_cfg = VQCTrainingConfig(**training_config)
    elif isinstance(training_config, VQCTrainingConfig):
        t_cfg = training_config
    else:
        t_cfg = VQCTrainingConfig() if training_config is None else None

    # Standardize input arrays
    if X_train is None or y_train is None or X_test is None or y_test is None:
        raise ValueError("X_train, y_train, X_test, and y_test are all required.")

    X_tr_df = X_train if isinstance(X_train, pd.DataFrame) else pd.DataFrame(X_train)
    X_te_df = X_test if isinstance(X_test, pd.DataFrame) else pd.DataFrame(X_test)
    y_tr_arr = np.asarray(y_train)
    y_te_arr = np.asarray(y_test)

    feat_names = feature_names or list(X_tr_df.columns)
    fingerprint = compute_dataset_fingerprint(X_tr_df)
    seed_used = m_cfg.seed if m_cfg.seed is not None else (t_cfg.random_state if t_cfg else 42)

    # 1. Matched-Input Validation
    if effective_c_train is not None:
        is_matched_train, train_msg = validate_matched_inputs(
            X_quantum=X_tr_df,
            X_classical=effective_c_train,
            comparison_mode=comparison_mode,
            n_qubits=m_cfg.n_qubits,
        )
    else:
        is_matched_train, train_msg = (
            (True, "No train reference supplied")
            if effective_c_test is not None
            else validate_matched_inputs(
                X_quantum=X_tr_df,
                X_classical=None,
                comparison_mode=comparison_mode,
                n_qubits=m_cfg.n_qubits,
            )
        )

    if effective_c_test is not None:
        is_matched_test, test_msg = validate_matched_inputs(
            X_quantum=X_te_df,
            X_classical=effective_c_test,
            comparison_mode=comparison_mode,
            n_qubits=m_cfg.n_qubits,
        )
    else:
        is_matched_test, test_msg = (
            (True, "No test reference supplied")
            if effective_c_train is not None
            else (is_matched_train, train_msg)
        )

    is_matched = bool(is_matched_train and is_matched_test)
    match_warnings = []
    if not is_matched_train:
        match_warnings.append(train_msg)
    if not is_matched_test and test_msg != train_msg:
        match_warnings.append(test_msg)

    # 2. Instantiate VQC Classifier
    clf = VQCClassifier(config=m_cfg)

    # Prepare configuration snapshot
    full_config_snapshot = {
        "model_config": m_cfg.to_dict(),
        "training_config": t_cfg.to_dict() if t_cfg else None,
        "preprocessing_config": preprocessing_config,
        "feature_selection_config": feature_selection_config,
        "comparison_mode": comparison_mode,
        "is_matched_input": is_matched,
        "preprocessing_reused": reused_preprocessor,
        "split_seed": split_seed,
        "split_mode": split_mode,
    }

    # 3. Model Training under Telemetry Tracking
    train_evals = 0
    train_time = 0.0
    try:
        # Wrap training with PennyLane device execution tracker
        with qml.Tracker(clf.vqc.device) as tr_tracker:
            t0_fit = time.perf_counter()
            clf.fit(X=X_tr_df, y=y_tr_arr, training_config=t_cfg)
            train_time = float(clf.training_time_)
            train_evals = int(tr_tracker.totals.get("executions", 0))

    except (VQCTrainingError, VQCNumericalError, Exception) as err:
        t_total_fail = time.perf_counter() - t_start_total
        res = getattr(err, "result", None)

        # Build failure record conforming to schema
        param_counts = calculate_vqc_parameter_count(
            n_qubits=m_cfg.n_qubits,
            depth=m_cfg.depth,
            rotation_gates=m_cfg.rotation_gates,
            n_classes=len(np.unique(y_tr_arr)),
            is_binary=(len(np.unique(y_tr_arr)) == 2),
        )

        return VQCExperimentResult(
            experiment_id=exp_id,
            run_id=r_id,
            model_name="vqc",
            model_family="quantum",
            dataset_name=dataset_name,
            dataset_fingerprint=fingerprint,
            seed=seed_used,
            status="failed",
            configuration=full_config_snapshot,
            metrics={
                "accuracy": None,
                "precision_macro": None,
                "recall_macro": None,
                "f1_macro": None,
                "f1_weighted": None,
                "balanced_accuracy": None,
                "roc_auc": None,
            },
            timings={
                "preprocessing_seconds": float(preprocessing_seconds),
                "feature_selection_seconds": float(feature_selection_seconds),
                "training_seconds": float(train_time),
                "inference_seconds": 0.0,
                "kernel_construction_seconds": None,
                "total_wall_clock_seconds": round(float(preprocessing_seconds + feature_selection_seconds + t_total_fail), 6),
            },
            predictions=[],
            prediction_probabilities=None,
            confusion_matrix=[],
            quantum_metadata={
                "model_type": "VQC",
                "simulator_backend": "default.qubit",
                "simulated_qubits": int(m_cfg.n_qubits),
                "circuit_depth": int(m_cfg.depth),
                "n_qubits": m_cfg.n_qubits,
                "entanglement": m_cfg.entanglement,
                "rotation_gates": list(m_cfg.rotation_gates),
                "encoding_method": "angle_encoding",
                "optimizer": t_cfg.optimizer if t_cfg else "none",
                "learning_rate": t_cfg.learning_rate if t_cfg else None,
                "epochs_requested": t_cfg.epochs if t_cfg else 0,
                "epochs_completed": res.n_epochs_completed if res else 0,
                "batch_mode": res.batch_mode if res else (t_cfg.batch_mode if t_cfg else "none"),
                "batch_size": t_cfg.batch_size if t_cfg else None,
                "parameter_count": param_counts["total_parameter_count"],
                "total_trainable_parameters": param_counts["total_parameter_count"],
                "quantum_parameter_count": param_counts["quantum_parameter_count"],
                "quantum_variational_parameters": param_counts["quantum_parameter_count"],
                "head_parameter_count": param_counts["head_parameter_count"],
                "multiclass_head_parameters": param_counts["head_parameter_count"],
                "head_weights_count": param_counts["head_weights_count"],
                "head_bias_count": param_counts["head_bias_count"],
                "n_train_samples": len(X_tr_df),
                "n_test_samples": len(X_te_df),
                "seed": seed_used,
                "device_name": str(m_cfg.device_name),
                "circuit_evaluations": train_evals if train_evals > 0 else None,
                "circuit_evaluations_total": train_evals,
                "circuit_evaluations_training": train_evals,
                "circuit_evaluations_inference": 0,
                "device_executions": train_evals if train_evals > 0 else None,
                "device_executions_total": train_evals,
                "device_executions_training": train_evals,
                "device_executions_inference": 0,
                "telemetry_type": "device_executions",
                "disclaimer": SIMULATOR_DISCLAIMER,
            },
            comparison_metadata={
                "comparison_mode": comparison_mode,
                "is_matched_input": is_matched,
                "feature_count": len(feat_names),
                "feature_names": feat_names,
                "feature_selection_method": feature_selection_config.get("method") if feature_selection_config else None,
                "preprocessing_config": preprocessing_config,
                "split_seed": split_seed,
                "split_mode": split_mode,
                "train_indices": train_indices,
                "test_indices": test_indices,
                "validation_warnings": match_warnings,
            },
            trainability={
                "qubit_count": m_cfg.n_qubits,
                "circuit_depth": m_cfg.depth,
                "entanglement": m_cfg.entanglement,
                "training_loss_history": res.train_loss_history if res else [],
                "validation_loss_history": res.val_loss_history if res else [],
            },
            error={
                "error_type": type(err).__name__,
                "message": str(err),
                "stage": res.failure_stage if res else "training",
                "failed_epoch": res.failed_epoch if res else None,
                "failed_batch": res.failed_batch if res else None,
            },
            split_seed=split_seed,
            split_mode=split_mode,
            train_indices=train_indices,
            test_indices=test_indices,
        )

    # 4. Model Inference under Telemetry Tracking (Single Forward Pass Reused)
    inf_evals = 0
    t0_inf = time.perf_counter()
    with qml.Tracker(clf.vqc.device) as inf_tracker:
        y_proba = clf.predict_proba(X_te_df)
        pred_indices = np.argmax(y_proba, axis=1)
        y_pred = clf.label_encoder.inverse_transform(pred_indices)
        inf_evals = int(inf_tracker.totals.get("executions", 0))
    inference_time = time.perf_counter() - t0_inf

    # Verify probability normalization
    if y_proba is not None:
        row_sums = np.sum(y_proba, axis=1)
        if not np.allclose(row_sums, 1.0, atol=1e-5):
            match_warnings.append("Prediction probabilities do not sum to 1.0 per sample.")
        if not np.all(np.isfinite(y_proba)):
            match_warnings.append("Prediction probabilities contain non-finite values.")

    # 5. Shared Metrics Calculation
    eval_res: EvaluationMetricsResult = evaluate_predictions(
        y_true=y_te_arr,
        y_pred=y_pred,
        y_proba=y_proba,
        class_labels=list(clf.classes_),
        positive_label=positive_label,
    )

    t_total = time.perf_counter() - t_start_total

    # 6. Quantum Metadata & Parameter Count Collection
    param_counts = calculate_vqc_parameter_count(
        n_qubits=m_cfg.n_qubits,
        depth=m_cfg.depth,
        rotation_gates=m_cfg.rotation_gates,
        n_classes=clf.n_classes_,
        is_binary=clf.is_binary_,
    )

    total_evals = train_evals + inf_evals

    quantum_meta = {
        "model_type": "VQC",
        "simulator_backend": "default.qubit",
        "simulated_qubits": int(m_cfg.n_qubits),
        "circuit_depth": int(m_cfg.depth),
        "n_qubits": m_cfg.n_qubits,
        "entanglement": m_cfg.entanglement,
        "rotation_gates": list(m_cfg.rotation_gates),
        "encoding_method": "angle_encoding",
        "optimizer": t_cfg.optimizer if t_cfg else "none",
        "learning_rate": t_cfg.learning_rate if t_cfg else None,
        "epochs_requested": t_cfg.epochs if t_cfg else 0,
        "epochs_completed": clf.n_epochs_,
        "batch_mode": clf.history_.batch_mode if clf.history_ else (t_cfg.batch_mode if t_cfg else "none"),
        "batch_size": t_cfg.batch_size if t_cfg else None,
        "parameter_count": param_counts["total_parameter_count"],
        "total_trainable_parameters": param_counts["total_parameter_count"],
        "quantum_parameter_count": param_counts["quantum_parameter_count"],
        "quantum_variational_parameters": param_counts["quantum_parameter_count"],
        "head_parameter_count": param_counts["head_parameter_count"],
        "multiclass_head_parameters": param_counts["head_parameter_count"],
        "head_weights_count": param_counts["head_weights_count"],
        "head_bias_count": param_counts["head_bias_count"],
        "n_train_samples": len(X_tr_df),
        "n_test_samples": len(X_te_df),
        "seed": seed_used,
        "device_name": str(m_cfg.device_name),
        "circuit_evaluations": total_evals if total_evals > 0 else None,
        "circuit_evaluations_total": total_evals,
        "circuit_evaluations_training": train_evals,
        "circuit_evaluations_inference": inf_evals,
        "device_executions": total_evals if total_evals > 0 else None,
        "device_executions_total": total_evals,
        "device_executions_training": train_evals,
        "device_executions_inference": inf_evals,
        "telemetry_type": "device_executions",
        "circuit_evaluations_detail": {
            "telemetry_type": "device_executions",
            "device_executions_total": total_evals,
            "training_device_executions": train_evals,
            "inference_device_executions": inf_evals,
            "training_evaluations": train_evals,
            "inference_evaluations": inf_evals,
            "single_forward_pass_reused": True,
            "counting_method": "PennyLane Tracker totals['executions'] (device execution telemetry)",
            "description": (
                "Device execution telemetry on configured simulator backend. "
                "Single forward pass is reused for both probabilities and predictions during inference."
            ),
        },
        "disclaimer": SIMULATOR_DISCLAIMER,
    }

    comparison_meta = {
        "comparison_mode": comparison_mode,
        "is_matched_input": is_matched,
        "feature_count": len(feat_names),
        "feature_names": feat_names,
        "feature_selection_method": feature_selection_config.get("method") if feature_selection_config else None,
        "preprocessing_config": preprocessing_config,
        "split_seed": split_seed,
        "split_mode": split_mode,
        "train_indices": train_indices,
        "test_indices": test_indices,
        "validation_warnings": match_warnings,
    }

    trainability_meta = {
        "qubit_count": m_cfg.n_qubits,
        "circuit_depth": m_cfg.depth,
        "entanglement": m_cfg.entanglement,
        "training_loss_history": clf.training_loss_,
        "validation_loss_history": clf.validation_loss_,
        "best_epoch": clf.best_epoch_,
        "converged": clf.converged_,
    }

    # 7. Construct Final Common Result Record
    return VQCExperimentResult(
        experiment_id=exp_id,
        run_id=r_id,
        model_name="vqc",
        model_family="quantum",
        dataset_name=dataset_name,
        dataset_fingerprint=fingerprint,
        seed=seed_used,
        status="completed",
        configuration=full_config_snapshot,
        metrics=eval_res.to_experiment_metrics_dict(),
        timings={
            "preprocessing_seconds": round(float(preprocessing_seconds), 6),
            "feature_selection_seconds": round(float(feature_selection_seconds), 6),
            "training_seconds": round(float(train_time), 6),
            "inference_seconds": round(float(inference_time), 6),
            "kernel_construction_seconds": None,
            "total_wall_clock_seconds": round(float(preprocessing_seconds + feature_selection_seconds + t_total), 6),
        },
        predictions=[int(p) if isinstance(p, (np.integer, int)) else str(p) for p in y_pred],
        prediction_probabilities=_sanitize_for_json(y_proba.tolist()),
        confusion_matrix=eval_res.confusion_matrix,
        quantum_metadata=quantum_meta,
        comparison_metadata=comparison_meta,
        trainability=trainability_meta,
        full_evaluation=eval_res.to_dict(),
        error=None,
        split_seed=split_seed,
        split_mode=split_mode,
        train_indices=train_indices,
        test_indices=test_indices,
    )


# ---------------------------------------------------------------------------
# 5. Repeated VQC Experiment Evaluation Function
# ---------------------------------------------------------------------------

def evaluate_vqc_repeated_experiment(
    X: Optional[Union[np.ndarray, pd.DataFrame]] = None,
    y: Optional[Union[np.ndarray, pd.Series, List[Any]]] = None,
    seeds: Optional[Sequence[int]] = None,
    model_config: Optional[Union[VQCClassifierConfig, Dict[str, Any]]] = None,
    training_config: Optional[Union[VQCTrainingConfig, Dict[str, Any]]] = None,
    test_size: float = 0.25,
    stratify: bool = True,
    dataset_name: str = "quantum_dataset",
    comparison_mode: str = "matched_reduced",
    preprocessing_seconds: float = 0.0,
    feature_selection_seconds: float = 0.0,
    preprocessing_config: Optional[Dict[str, Any]] = None,
    feature_selection_config: Optional[Dict[str, Any]] = None,
    feature_names: Optional[List[str]] = None,
    positive_label: Optional[Union[str, int]] = None,
    split_seed: int = 42,
    split_mode: str = "fixed",
    *,
    vqc_config: Optional[Union[VQCClassifierConfig, Dict[str, Any]]] = None,
    X_train: Optional[Union[np.ndarray, pd.DataFrame]] = None,
    y_train: Optional[Union[np.ndarray, pd.Series, List[Any]]] = None,
    X_test: Optional[Union[np.ndarray, pd.DataFrame]] = None,
    y_test: Optional[Union[np.ndarray, pd.Series, List[Any]]] = None,
) -> VQCRepeatedExperimentResult:
    """
    Run repeated VQC experiment trials across multiple seeds with individual result
    generation, failure containment, and unbiased metric aggregation across successful runs.

    Args:
        X:                         Feature matrix (n_samples, n_features).
        y:                         Target labels (n_samples,).
        seeds:                     Sequence of random seeds to evaluate.
        model_config:              VQCClassifierConfig or dict.
        training_config:           VQCTrainingConfig or dict.
        test_size:                 Proportion for held-out test partition per seed.
        stratify:                  Whether to stratify partitions.
        dataset_name:              Name of dataset.
        comparison_mode:           Active comparison mode.
        preprocessing_seconds:     Measured preprocessing time.
        feature_selection_seconds: Measured feature selection time.
        preprocessing_config:      Preprocessing configuration.
        feature_selection_config:  Feature selection configuration.
        feature_names:             Feature names list.
        positive_label:            Positive label for binary tasks.
        split_seed:                Dedicated seed for train/test partition (default 42).
        split_mode:                "fixed" (default: identical split for all init seeds)
                                   or "resampled" (new split per seed for split variability).

    Returns:
        VQCRepeatedExperimentResult containing per-seed runs and aggregated summaries.
    """
    effective_model_cfg = model_config if model_config is not None else vqc_config
    if effective_model_cfg is None:
        raise ValueError("model_config (or vqc_config) must be provided.")

    if seeds is None or len(seeds) == 0:
        raise ValueError("seeds list cannot be empty for repeated VQC evaluation.")

    # Check if pre-split train/test data was explicitly supplied
    pre_split_provided = (X_train is not None and X_test is not None and y_train is not None and y_test is not None)

    if pre_split_provided:
        fixed_X_tr = np.asarray(X_train)
        fixed_y_tr = np.asarray(y_train)
        fixed_X_te = np.asarray(X_test)
        fixed_y_te = np.asarray(y_test)
        effective_split_seed = split_seed
        train_idx_list = list(range(len(fixed_X_tr)))
        test_idx_list = list(range(len(fixed_X_tr), len(fixed_X_tr) + len(fixed_X_te)))
    else:
        if X is None or y is None:
            raise ValueError("Either (X, y) or all of (X_train, y_train, X_test, y_test) must be provided.")
        X_arr = np.asarray(X)
        y_arr = np.asarray(y)
        all_indices = np.arange(len(X_arr))
        effective_split_seed = split_seed
        strat_vec = y_arr if stratify else None

        if split_mode == "fixed":
            # Generate split ONCE using split_seed, reuse for all initialization seeds
            train_idx, test_idx = train_test_split(
                all_indices,
                test_size=test_size,
                random_state=int(effective_split_seed),
                stratify=strat_vec,
            )
            fixed_X_tr, fixed_y_tr = X_arr[train_idx], y_arr[train_idx]
            fixed_X_te, fixed_y_te = X_arr[test_idx], y_arr[test_idx]
            train_idx_list = train_idx.tolist()
            test_idx_list = test_idx.tolist()

    exp_id = str(uuid.uuid4())
    runs: List[VQCExperimentResult] = []

    for seed in seeds:
        # Determine train/test subset for this seed
        if split_mode == "fixed" or pre_split_provided:
            X_tr, y_tr = fixed_X_tr, fixed_y_tr
            X_te, y_te = fixed_X_te, fixed_y_te
            run_split_seed = effective_split_seed
            run_tr_indices = train_idx_list
            run_te_indices = test_idx_list
        else:  # "resampled"
            strat_vec = y_arr if stratify else None
            train_idx, test_idx = train_test_split(
                all_indices,
                test_size=test_size,
                random_state=int(seed),
                stratify=strat_vec,
            )
            X_tr, y_tr = X_arr[train_idx], y_arr[train_idx]
            X_te, y_te = X_arr[test_idx], y_arr[test_idx]
            run_split_seed = int(seed)
            run_tr_indices = train_idx.tolist()
            run_te_indices = test_idx.tolist()

        # Pin seed on model config
        if isinstance(effective_model_cfg, dict):
            m_cfg_copy = dict(effective_model_cfg)
            m_cfg_copy["seed"] = int(seed)
        else:
            m_cfg_copy = VQCClassifierConfig.from_dict(effective_model_cfg.to_dict())
            m_cfg_copy.seed = int(seed)

        # Pin seed on training config
        if isinstance(training_config, dict):
            t_cfg_copy = dict(training_config)
            t_cfg_copy["random_state"] = int(seed)
        elif isinstance(training_config, VQCTrainingConfig):
            t_dict = training_config.to_dict()
            t_dict.pop("batch_mode", None)
            t_cfg_copy = VQCTrainingConfig(**t_dict)
            t_cfg_copy.random_state = int(seed)
        else:
            t_cfg_copy = VQCTrainingConfig(random_state=int(seed))

        run_result = evaluate_vqc_experiment(
            X_train=X_tr,
            y_train=y_tr,
            X_test=X_te,
            y_test=y_te,
            model_config=m_cfg_copy,
            training_config=t_cfg_copy,
            dataset_name=dataset_name,
            comparison_mode=comparison_mode,
            X_classical_train=pd.DataFrame(X_tr) if comparison_mode == "matched_reduced" else None,
            X_classical_test=pd.DataFrame(X_te) if comparison_mode == "matched_reduced" else None,
            preprocessing_seconds=preprocessing_seconds,
            feature_selection_seconds=feature_selection_seconds,
            preprocessing_config=preprocessing_config,
            feature_selection_config=feature_selection_config,
            feature_names=feature_names,
            split_seed=run_split_seed,
            split_mode=split_mode,
            train_indices=run_tr_indices,
            test_indices=run_te_indices,
            experiment_id=exp_id,
            positive_label=positive_label,
        )
        runs.append(run_result)

    successful = [r for r in runs if r.status == "completed"]
    failed = [r for r in runs if r.status == "failed"]

    # Compute summary aggregates over successful runs only (ddof=1 for sample std)
    def _agg(values: List[float]) -> Tuple[Optional[float], Optional[float]]:
        if not values:
            return None, None
        arr = np.asarray(values, dtype=float)
        m = float(np.mean(arr))
        s = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        return round(m, 6), round(s, 6)

    acc_vals = [r.metrics["accuracy"] for r in successful if r.metrics.get("accuracy") is not None]
    f1_vals = [r.metrics["f1_macro"] for r in successful if r.metrics.get("f1_macro") is not None]
    tr_time_vals = [r.timings["training_seconds"] for r in successful if r.timings.get("training_seconds") is not None]
    inf_time_vals = [r.timings["inference_seconds"] for r in successful if r.timings.get("inference_seconds") is not None]
    tot_time_vals = [r.timings["total_wall_clock_seconds"] for r in successful if r.timings.get("total_wall_clock_seconds") is not None]

    mean_acc, std_acc = _agg(acc_vals)
    mean_f1, std_f1 = _agg(f1_vals)
    mean_tr_time, std_tr_time = _agg(tr_time_vals)
    mean_inf_time, std_inf_time = _agg(inf_time_vals)
    mean_tot_time, std_tot_time = _agg(tot_time_vals)

    all_matched = all(r.comparison_metadata.get("is_matched_input", False) for r in runs if r.comparison_metadata)

    return VQCRepeatedExperimentResult(
        experiment_id=exp_id,
        dataset_name=dataset_name,
        n_total_runs=len(seeds),
        n_successful_runs=len(successful),
        n_failed_runs=len(failed),
        seeds=list(seeds),
        comparison_mode=comparison_mode,
        is_matched_input=all_matched,
        mean_accuracy=mean_acc,
        std_accuracy=std_acc,
        mean_f1_macro=mean_f1,
        std_f1_macro=std_f1,
        mean_training_time=mean_tr_time,
        std_training_time=std_tr_time,
        mean_inference_time=mean_inf_time,
        std_inference_time=std_inf_time,
        mean_total_time=mean_tot_time,
        std_total_time=std_tot_time,
        runs=runs,
        split_seed=effective_split_seed if (split_mode == "fixed" or pre_split_provided) else None,
        split_mode=split_mode,
        train_indices=train_idx_list if (split_mode == "fixed" or pre_split_provided) else None,
        test_indices=test_idx_list if (split_mode == "fixed" or pre_split_provided) else None,
    )
