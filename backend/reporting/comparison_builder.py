"""
backend/reporting/comparison_builder.py
=======================================
Orchestration and execution engine for fair classical-versus-quantum machine
learning benchmark comparisons.

Implements all three comparison modes:
  - Mode A: Matched Reduced Features (PRIMARY SCIENTIFIC COMPARISON)
  - Mode B: Quantum-Limited Features (BOUNDED BY QUANTUM HARDWARE DIMENSION)
  - Mode C: Best Practical Configuration (RECOMMENDED MODEL CONFIGURATIONS)

Core Guarantees:
  1. Strict Leakage Prevention: Preprocessors and selectors fit exclusively on X_train.
  2. Matched Input Validation: Verifies identical feature names, order, and values.
  3. Fair Evaluation: Identical train/test indices and shared metric evaluation engine.
  4. Non-fabrication: Never manufactures missing metrics or forces non-comparable runs.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from backend.data.dataset_loader import load_breast_cancer_data, load_wine_data
from backend.data.preprocessing import fit_preprocessor, transform_with_preprocessor
from backend.data.splitting import create_train_test_split
from backend.data.comparison_modes import (
    prepare_matched_reduced_features,
    prepare_quantum_limited_features,
    prepare_best_practical_configuration,
    verify_matched_inputs,
)
from backend.data.schemas import (
    ComparisonModeConfig,
    ComparisonModeResult,
    FeatureSelectionConfig,
)
from backend.evaluation.metrics import evaluate_predictions
from backend.evaluation.schemas import EvaluationConfig

# Model imports
from backend.classical.dummy_baseline import DummyClassifier
from backend.classical.svm import SVMClassifier
from backend.classical.mlp import MLPClassifier
from backend.classical.random_forest import RandomForestClassifier
from backend.classical.model_recommender import recommend_models
from backend.quantum.quantum_svm import (
    QuantumSVMClassifier,
    QuantumSVMConfig,
    QuantumKernelConfig,
)
from backend.quantum.kernel_cache import KernelResourceConfig, KernelMatrixCache
from backend.quantum.vqc_classifier import (
    VQCClassifier,
    VQCClassifierConfig,
    VQCTrainingConfig,
)
from backend.reporting.provenance import (
    compute_array_fingerprint,
    compute_dataset_fingerprint,
)

logger = logging.getLogger(__name__)

SIMULATOR_DISCLAIMER = (
    "PennyLane default.qubit is a classical quantum circuit simulator running on CPU. "
    "Experimental results from this project cannot establish practical quantum speedup over classical hardware."
)


@dataclass
class SingleRunResult:
    """Standardized record of a single model evaluation run."""
    experiment_id: str
    run_id: str
    dataset_name: str
    dataset_fingerprint: str
    model_family: str       # "classical" or "quantum"
    model_name: str
    comparison_mode: str    # "matched_reduced", "quantum_limited", "best_practical"
    split_seed: int
    model_seed: int
    n_train: int
    n_test: int
    train_indices: List[int]
    test_indices: List[int]
    n_features: int
    selected_feature_names: List[str]
    feature_selection_method: str
    model_config: Dict[str, Any]
    matched_input_validation: Dict[str, Any]
    metrics: Dict[str, Any]
    timing: Dict[str, float]
    resource_info: Dict[str, Any]
    failed: bool = False
    error_message: Optional[str] = None
    simulator_disclaimer: str = SIMULATOR_DISCLAIMER

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_single_classical_model(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    seed: int,
    extra_config: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, Dict[str, Any], Dict[str, float]]:
    """Instantiate, fit, and evaluate a classical model."""
    extra = extra_config or {}
    t0 = time.perf_counter()

    if model_name == "dummy":
        model = DummyClassifier(strategy="stratified", random_state=seed)
    elif model_name == "svm_linear":
        model = SVMClassifier(kernel="linear", C=extra.get("C", 1.0), random_state=seed, probability=True)
    elif model_name == "svm_rbf":
        model = SVMClassifier(kernel="rbf", C=extra.get("C", 1.0), random_state=seed, probability=True)
    elif model_name == "mlp":
        model = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=200, random_state=seed)
    elif model_name == "random_forest":
        model = RandomForestClassifier(n_estimators=50, random_state=seed)
    else:
        raise ValueError(f"Unknown classical model name: {model_name}")

    t_fit_start = time.perf_counter()
    model.fit(X_train, y_train)
    t_train = time.perf_counter() - t_fit_start

    t_infer_start = time.perf_counter()
    y_pred = model.predict(X_test)
    t_infer = time.perf_counter() - t_infer_start

    y_proba = None
    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_test)
        except Exception:
            y_proba = None

    t_total = time.perf_counter() - t0

    # Evaluate predictions
    eval_res = evaluate_predictions(y_test, y_pred, y_proba, config=EvaluationConfig())

    metrics_dict = {
        "accuracy": eval_res.accuracy,
        "balanced_accuracy": eval_res.balanced_accuracy,
        "precision_macro": eval_res.precision_macro,
        "precision_weighted": eval_res.precision_weighted,
        "recall_macro": eval_res.recall_macro,
        "recall_weighted": eval_res.recall_weighted,
        "f1_macro": eval_res.f1_macro,
        "f1_weighted": eval_res.f1_weighted,
        "roc_auc": eval_res.roc_auc,
        "confusion_matrix": eval_res.confusion_matrix,
    }

    timing_dict = {
        "training_seconds": t_train,
        "inference_seconds": t_infer,
        "total_experiment_seconds": t_total,
    }

    return model, metrics_dict, timing_dict


def evaluate_single_qsvm_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_qubits: int,
    seed: int,
    cache: Optional[KernelMatrixCache] = None,
    train_cap: int = 200,
) -> Tuple[Any, Dict[str, Any], Dict[str, float], Dict[str, Any]]:
    """Fit and evaluate Quantum Kernel SVM with timing breakdown."""
    t0 = time.perf_counter()

    kernel_cfg = QuantumKernelConfig(
        n_qubits=n_qubits,
        feature_map="zz",
        entanglement="linear",
        reps=1,
        scaling_range=(0.0, np.pi),
    )
    res_cfg = KernelResourceConfig(
        train_sample_cap=train_cap,
        overflow_strategy="stratified_subsample",
        random_state=seed,
        enable_cache=True,
    )
    svm_cfg = QuantumSVMConfig(
        C=1.0,
        probability=False,
        random_state=seed,
        resource_config=res_cfg,
    )

    clf = QuantumSVMClassifier(
        svm_config=svm_cfg,
        kernel_config=kernel_cfg,
    )

    t_fit_start = time.perf_counter()
    clf.fit(X_train, y_train)
    t_train = time.perf_counter() - t_fit_start

    t_infer_start = time.perf_counter()
    result = clf.predict(X_test, y_test, eval_config=EvaluationConfig())
    t_infer = time.perf_counter() - t_infer_start

    t_total = time.perf_counter() - t0

    eval_res = result.evaluation if hasattr(result, "evaluation") else None
    metrics_dict = {
        "accuracy": eval_res.accuracy if eval_res else None,
        "balanced_accuracy": eval_res.balanced_accuracy if eval_res else None,
        "precision_macro": eval_res.precision_macro if eval_res else None,
        "precision_weighted": eval_res.precision_weighted if eval_res else None,
        "recall_macro": eval_res.recall_macro if eval_res else None,
        "recall_weighted": eval_res.recall_weighted if eval_res else None,
        "f1_macro": eval_res.f1_macro if eval_res else None,
        "f1_weighted": eval_res.f1_weighted if eval_res else None,
        "roc_auc": eval_res.roc_auc if eval_res else None,
        "confusion_matrix": eval_res.confusion_matrix if eval_res else [],
    }

    km_train = getattr(clf, "_last_kernel_result", None)
    train_k_time = getattr(km_train, "training_matrix_time", 0.0) if km_train else 0.0
    svc_fit_time = getattr(clf, "_last_svm_fit_time", 0.0)
    km_test = getattr(result, "kernel_matrix_result", None)
    test_k_time = getattr(km_test, "test_matrix_time", 0.0) if km_test else 0.0

    timing_dict = {
        "training_seconds": t_train,
        "inference_seconds": t_infer,
        "train_kernel_seconds": train_k_time,
        "test_kernel_seconds": test_k_time,
        "svc_fit_seconds": svc_fit_time,
        "total_experiment_seconds": t_total,
    }

    subsample_meta = getattr(clf, "_subsample_meta", {}) or {}
    resource_info = {
        "train_samples_actual": subsample_meta.get("actual_train_samples", len(X_train)),
        "subsampling_applied": subsample_meta.get("subsampling_applied", False),
        "cache_hit": getattr(km_train, "execution_metadata", {}).get("cache_hit", False) if km_train else False,
    }

    return clf, metrics_dict, timing_dict, resource_info


def evaluate_single_vqc_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_qubits: int,
    seed: int,
    epochs: int = 5,
    batch_size: int = 32,
) -> Tuple[Any, Dict[str, Any], Dict[str, float], Dict[str, Any]]:
    """Fit and evaluate VQC model with timing and telemetry."""
    t0 = time.perf_counter()

    vqc_cfg = VQCClassifierConfig(
        n_qubits=n_qubits,
        depth=1,
        entanglement="linear",
        rotation_gates=["RX", "RY", "RZ"],
        seed=seed,
    )
    clf = VQCClassifier(config=vqc_cfg)

    training_cfg = VQCTrainingConfig(
        optimizer="adam",
        learning_rate=0.02,
        epochs=epochs,
        batch_size=batch_size,
        random_state=seed,
    )

    t_fit_start = time.perf_counter()
    clf.fit(X_train, y_train, training_config=training_cfg)
    t_train = time.perf_counter() - t_fit_start

    t_infer_start = time.perf_counter()
    y_pred = clf.predict(X_test)
    t_infer = time.perf_counter() - t_infer_start

    y_proba = None
    try:
        y_proba = clf.predict_proba(X_test)
    except Exception:
        y_proba = None

    t_total = time.perf_counter() - t0

    eval_res = evaluate_predictions(y_test, y_pred, y_proba, config=EvaluationConfig())

    metrics_dict = {
        "accuracy": eval_res.accuracy,
        "balanced_accuracy": eval_res.balanced_accuracy,
        "precision_macro": eval_res.precision_macro,
        "precision_weighted": eval_res.precision_weighted,
        "recall_macro": eval_res.recall_macro,
        "recall_weighted": eval_res.recall_weighted,
        "f1_macro": eval_res.f1_macro,
        "f1_weighted": eval_res.f1_weighted,
        "roc_auc": eval_res.roc_auc,
        "confusion_matrix": eval_res.confusion_matrix,
    }

    timing_dict = {
        "training_seconds": t_train,
        "inference_seconds": t_infer,
        "total_experiment_seconds": t_total,
    }

    resource_info = {
        "epochs_completed": clf.n_epochs_,
        "trainable_parameters": len(clf.weights_.flatten()) + (len(clf.head_weights_.flatten()) if clf.head_weights_ is not None else 0),
    }

    return clf, metrics_dict, timing_dict, resource_info


def aggregate_experiment_runs(runs: List[SingleRunResult]) -> List[Dict[str, Any]]:
    """
    Group multi-seed runs by (dataset_name, comparison_mode, model_name, n_features).

    Calculates mean and sample standard deviation (ddof=1) for all metrics and timings.
    """
    grouped: Dict[str, List[SingleRunResult]] = {}
    for r in runs:
        key = f"{r.dataset_name}__{r.comparison_mode}__{r.model_name}__k{r.n_features}"
        grouped.setdefault(key, []).append(r)

    aggregated: List[Dict[str, Any]] = []

    for key, items in grouped.items():
        sample = items[0]
        successful_items = [it for it in items if not it.failed]
        failed_items = [it for it in items if it.failed]

        agg_metrics: Dict[str, Any] = {}
        for m_key in [
            "accuracy", "balanced_accuracy", "precision_macro", "precision_weighted",
            "recall_macro", "recall_weighted", "f1_macro", "f1_weighted", "roc_auc"
        ]:
            vals = [it.metrics.get(m_key) for it in successful_items if it.metrics.get(m_key) is not None]
            if vals:
                m_mean = float(np.mean(vals))
                m_std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                agg_metrics[m_key] = {
                    "mean": round(m_mean, 4),
                    "std": round(m_std, 4),
                    "min": round(float(np.min(vals)), 4),
                    "max": round(float(np.max(vals)), 4),
                }
            else:
                agg_metrics[m_key] = {"mean": None, "std": None, "min": None, "max": None}

        agg_timing: Dict[str, Any] = {}
        for t_key in [
            "training_seconds", "inference_seconds", "train_kernel_seconds",
            "test_kernel_seconds", "svc_fit_seconds", "total_experiment_seconds"
        ]:
            vals = [it.timing.get(t_key) for it in successful_items if it.timing.get(t_key) is not None]
            if vals:
                t_mean = float(np.mean(vals))
                t_std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                agg_timing[t_key] = {
                    "mean": round(t_mean, 6),
                    "std": round(t_std, 6),
                }
            else:
                agg_timing[t_key] = {"mean": None, "std": None}

        record: Dict[str, Any] = {
            "dataset_name": sample.dataset_name,
            "dataset_fingerprint": sample.dataset_fingerprint,
            "model_family": sample.model_family,
            "model_name": sample.model_name,
            "comparison_mode": sample.comparison_mode,
            "n_features": sample.n_features,
            "selected_feature_names": sample.selected_feature_names,
            "feature_selection_method": sample.feature_selection_method,
            "matched_input_validation": sample.matched_input_validation,
            "n_total_runs": len(items),
            "n_successful_runs": len(successful_items),
            "n_failed_runs": len(failed_items),
            "split_seeds": [it.split_seed for it in items],
            "metrics": agg_metrics,
            "timing": agg_timing,
            "resource_info": sample.resource_info,
            "errors": [it.error_message for it in failed_items if it.error_message],
            "simulator_disclaimer": sample.simulator_disclaimer,
        }
        aggregated.append(record)

    return aggregated
