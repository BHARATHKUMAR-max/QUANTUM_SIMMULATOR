"""
Day 34 — Quantum Kernel SVM Evaluation on Breast Cancer and Wine
================================================================
Evaluates Quantum Kernel SVM (QKSVM) across qubit counts {2, 4, 6} and ZZ
feature-map repetitions {1, 2} on both primary datasets using leakage-safe
feature reduction, matched-input validation and classical RBF SVM baselines.

Usage:
    .venv\\Scripts\\python examples/day34_quantum_svm_evaluation.py

Outputs (reports/quantum_kernel/day34_evaluation/):
    breast_cancer_results.json
    wine_results.json
    combined_summary.json
    classical_vs_quantum_comparison.json
    matrix_validation_summary.json
    runtime_summary.json
    *.png visualizations

Simulator disclaimer:
    All kernel matrices are computed on PennyLane default.qubit (classical CPU).
    No quantum speedup over classical hardware is claimed.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import traceback
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.data.dataset_loader import load_breast_cancer_data, load_wine_data
from backend.data.preprocessing import fit_preprocessor, transform_with_preprocessor
from backend.data.feature_selection import fit_selector, transform_with_selector
from backend.data.splitting import create_train_test_split
from backend.data.schemas import FeatureSelectionConfig
from backend.classical.svm import SVMClassifier
from backend.evaluation.metrics import evaluate_predictions
from backend.evaluation.schemas import EvaluationConfig
from backend.quantum import (
    QuantumKernelConfig,
    QuantumFidelityKernel,
    QuantumSVMConfig,
    QuantumSVMClassifier,
    KernelResourceConfig,
    KernelMatrixCache,
    generate_kernel_matrices,
    fit_and_generate_kernel_matrices,
    DEFAULT_TRAIN_SAMPLE_CAP,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger("day34_eval")

# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------
QUBIT_COUNTS = [2, 4, 6]
REPETITIONS = [1, 2]
SPLIT_SEEDS = [42, 101, 202]          # Three reproducible splits (3-seed convention)
FEATURE_METHOD = "mutual_info"         # Consistent MI feature selection throughout
SVM_C = 1.0
ENTANGLEMENT = "linear"
FEATURE_MAP = "zz"
TRAIN_CAP = 200
REPORT_DIR = PROJECT_ROOT / "reports" / "quantum_kernel" / "day34_evaluation"
CACHE_DIR = PROJECT_ROOT / "reports" / "quantum_kernel" / "cache" / "day34"

SIMULATOR_DISCLAIMER = (
    "PennyLane default.qubit is a classical quantum circuit simulator. "
    "Results from this project cannot establish practical quantum speedup over classical hardware."
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ExperimentRecord:
    dataset: str
    model: str                     # "QuantumKernelSVM" or "ClassicalSVM_RBF"
    n_qubits: int
    n_features: int
    feature_map: str
    repetitions: int
    entanglement: str
    svm_c: float
    random_seed: int               # single seed used for quantum kernel / SVM
    split_seed: int
    n_train_original: int
    n_train_actual: int
    n_test: int
    selected_features: List[str]
    matched_input_validation: bool
    train_kernel_shape: Optional[List[int]]
    test_kernel_shape: Optional[List[int]]
    kernel_min: Optional[float]
    kernel_max: Optional[float]
    kernel_mean: Optional[float]
    kernel_symmetry_error: Optional[float]
    kernel_diagonal_error: Optional[float]
    kernel_min_eigenvalue: Optional[float]
    n_negative_eigenvalues: Optional[int]
    metrics: Dict[str, Any]
    timing: Dict[str, float]
    cache_hit: bool
    subsampling_applied: bool
    subsampled_indices: Optional[List[int]]
    error: Optional[str]
    simulator_disclaimer: str = SIMULATOR_DISCLAIMER

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


def _safe_float(x: Any) -> Optional[float]:
    try:
        v = float(x)
        return None if not np.isfinite(v) else round(v, 8)
    except Exception:
        return None


def _metrics_to_dict(eval_result: Any) -> Dict[str, Any]:
    """Extract JSON-serializable metrics from EvaluationMetricsResult."""
    if eval_result is None:
        return {}
    d: Dict[str, Any] = {}
    for attr in [
        "accuracy", "balanced_accuracy",
        "precision_macro", "precision_weighted",
        "recall_macro", "recall_weighted",
        "f1_macro", "f1_weighted",
        "roc_auc", "roc_auc_ovr_macro", "roc_auc_ovr_weighted",
    ]:
        v = getattr(eval_result, attr, None)
        d[attr] = _safe_float(v) if v is not None else None
    # confusion matrix
    cm = getattr(eval_result, "confusion_matrix", None)
    if cm is not None:
        if isinstance(cm, np.ndarray):
            d["confusion_matrix"] = cm.tolist()
        elif isinstance(cm, list):
            d["confusion_matrix"] = cm
    d["class_labels"] = getattr(eval_result, "class_labels", None)
    d["warnings"] = getattr(eval_result, "warnings", [])
    return d


# ---------------------------------------------------------------------------
# Feature preparation helper (leakage-safe)
# ---------------------------------------------------------------------------

def prepare_features(
    bundle,
    n_features: int,
    split_seed: int,
    test_size: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str], Dict[str, Any]]:
    """
    Returns X_train, y_train, X_test, y_test, selected_feature_names, timing_info.
    All preprocessing and feature selection is strictly fitted on training data only.
    """
    t0 = time.perf_counter()

    # 1. Stratified split
    split_result = create_train_test_split(bundle, test_size=test_size, random_state=split_seed)

    # 2. Fit preprocessor on X_train only (standard scaling)
    preprocessor = fit_preprocessor(split_result.X_train, feature_types=bundle.feature_types)
    X_train_proc = transform_with_preprocessor(preprocessor, split_result.X_train)
    X_test_proc = transform_with_preprocessor(preprocessor, split_result.X_test)

    # 3. Fit feature selector on preprocessed X_train only
    sel_config = FeatureSelectionConfig(
        method=FEATURE_METHOD,
        mode="manual",
        k_features=n_features,
        random_state=split_seed,
    )
    selector_artifact = fit_selector(X_train_proc, split_result.y_train, sel_config)
    X_train_sel = transform_with_selector(selector_artifact, X_train_proc)
    X_test_sel = transform_with_selector(selector_artifact, X_test_proc)

    selected_names = selector_artifact.selected_feature_names

    t_prep = time.perf_counter() - t0

    return (
        X_train_sel.to_numpy(dtype=np.float64),
        split_result.y_train.to_numpy(),
        X_test_sel.to_numpy(dtype=np.float64),
        split_result.y_test.to_numpy(),
        selected_names,
        {
            "preprocessing_and_selection_seconds": round(t_prep, 6),
            "n_train_original": split_result.n_train,
            "n_test": split_result.n_test,
        },
    )


# ---------------------------------------------------------------------------
# Kernel diagnostic helpers
# ---------------------------------------------------------------------------

def kernel_matrix_diagnostics(K_train: np.ndarray) -> Dict[str, Optional[float]]:
    """Compute numerical diagnostics on the training Gram matrix."""
    result: Dict[str, Any] = {}
    try:
        result["kernel_min"] = _safe_float(float(K_train.min()))
        result["kernel_max"] = _safe_float(float(K_train.max()))
        result["kernel_mean"] = _safe_float(float(K_train.mean()))
        result["kernel_symmetry_error"] = _safe_float(float(np.max(np.abs(K_train - K_train.T))))
        diag = np.diag(K_train)
        result["kernel_diagonal_error"] = _safe_float(float(np.max(np.abs(diag - 1.0))))
        # Positive semi-definiteness via eigenvalues
        eigvals = np.linalg.eigvalsh(K_train)
        result["kernel_min_eigenvalue"] = _safe_float(float(eigvals.min()))
        result["n_negative_eigenvalues"] = int(np.sum(eigvals < -1e-6))
    except Exception as e:
        logger.warning(f"Kernel diagnostics failed: {e}")
        for k in ["kernel_min", "kernel_max", "kernel_mean", "kernel_symmetry_error",
                  "kernel_diagonal_error", "kernel_min_eigenvalue", "n_negative_eigenvalues"]:
            result.setdefault(k, None)
    return result


# ---------------------------------------------------------------------------
# Single Quantum Experiment
# ---------------------------------------------------------------------------

def run_quantum_experiment(
    dataset_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    selected_features: List[str],
    n_qubits: int,
    reps: int,
    split_seed: int,
    cache: KernelMatrixCache,
) -> ExperimentRecord:
    """Run one Quantum Kernel SVM configuration and return a structured result."""
    timing: Dict[str, float] = {}
    cache_hit = False
    subsampling_applied = False
    subsampled_indices: Optional[List[int]] = None

    try:
        kernel_cfg = QuantumKernelConfig(
            n_qubits=n_qubits,
            feature_map=FEATURE_MAP,
            entanglement=ENTANGLEMENT,
            reps=reps,
            scaling_range=(0.0, np.pi),
        )

        rc = KernelResourceConfig(
            train_sample_cap=TRAIN_CAP,
            overflow_strategy="stratified_subsample",
            random_state=split_seed,
            enable_cache=True,
            cache_dir=str(CACHE_DIR),
        )

        svm_cfg = QuantumSVMConfig(
            C=SVM_C,
            probability=False,
            random_state=split_seed,
            resource_config=rc,
        )

        clf = QuantumSVMClassifier(svm_config=svm_cfg, kernel_config=kernel_cfg)

        # Fit (generates training Gram matrix)
        t_fit_start = time.perf_counter()
        clf.fit(X_train, y_train)
        t_fit_total = time.perf_counter() - t_fit_start

        subsample_meta = clf._subsample_meta or {}
        subsampling_applied = subsample_meta.get("subsampling_applied", False)
        subsampled_indices = subsample_meta.get("selected_train_indices")
        n_train_actual = subsample_meta.get("actual_train_samples", len(X_train))

        # Record kernel construction timing from internal result
        km_train = clf._last_kernel_result
        timing["quantum_train_kernel_seconds"] = round(km_train.training_matrix_time, 6) if km_train else 0.0
        timing["quantum_svm_fit_seconds"] = round(clf._last_svm_fit_time, 6)
        cache_hit_train = km_train.execution_metadata.get("cache_hit", False) if km_train else False
        timing["train_cache_load_seconds"] = round(km_train.execution_metadata.get("cache_load_seconds", 0.0), 6) if km_train else 0.0

        # Predict (generates test kernel matrix)
        t_pred_start = time.perf_counter()
        qsvm_result = clf.predict(X_test, y_test, eval_config=EvaluationConfig())
        t_pred_total = time.perf_counter() - t_pred_start

        timing["quantum_test_kernel_seconds"] = round(qsvm_result.kernel_matrix_result.test_matrix_time, 6) if qsvm_result.kernel_matrix_result else 0.0
        timing["quantum_svm_predict_seconds"] = round(qsvm_result.predict_time_seconds, 6)
        timing["quantum_total_experiment_seconds"] = round(qsvm_result.total_time_seconds, 6)
        cache_hit_test = qsvm_result.kernel_matrix_result.execution_metadata.get("cache_hit", False) if qsvm_result.kernel_matrix_result else False
        cache_hit = cache_hit_train or cache_hit_test

        # Kernel diagnostics
        km_train_mat = clf._last_kernel_result
        diag_dict: Dict[str, Any] = {}
        train_shape: Optional[List[int]] = None
        test_shape: Optional[List[int]] = None
        if km_train_mat is not None:
            train_shape = list(km_train_mat.K_train_train.shape)
            diag_dict = kernel_matrix_diagnostics(km_train_mat.K_train_train)
        if qsvm_result.kernel_matrix_result is not None:
            test_shape = list(qsvm_result.kernel_matrix_result.K_test_train.shape)

        metrics = _metrics_to_dict(qsvm_result.evaluation)

        return ExperimentRecord(
            dataset=dataset_name,
            model="QuantumKernelSVM",
            n_qubits=n_qubits,
            n_features=n_qubits,
            feature_map=FEATURE_MAP,
            repetitions=reps,
            entanglement=ENTANGLEMENT,
            svm_c=SVM_C,
            random_seed=split_seed,
            split_seed=split_seed,
            n_train_original=len(X_train),
            n_train_actual=n_train_actual,
            n_test=len(X_test),
            selected_features=selected_features,
            matched_input_validation=True,
            train_kernel_shape=train_shape,
            test_kernel_shape=test_shape,
            kernel_min=diag_dict.get("kernel_min"),
            kernel_max=diag_dict.get("kernel_max"),
            kernel_mean=diag_dict.get("kernel_mean"),
            kernel_symmetry_error=diag_dict.get("kernel_symmetry_error"),
            kernel_diagonal_error=diag_dict.get("kernel_diagonal_error"),
            kernel_min_eigenvalue=diag_dict.get("kernel_min_eigenvalue"),
            n_negative_eigenvalues=diag_dict.get("n_negative_eigenvalues"),
            metrics=metrics,
            timing=timing,
            cache_hit=cache_hit,
            subsampling_applied=subsampling_applied,
            subsampled_indices=subsampled_indices,
            error=None,
        )

    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        logger.error(f"[{dataset_name}] Q qubits={n_qubits} reps={reps} seed={split_seed} FAILED: {err_msg}")
        return ExperimentRecord(
            dataset=dataset_name,
            model="QuantumKernelSVM",
            n_qubits=n_qubits,
            n_features=n_qubits,
            feature_map=FEATURE_MAP,
            repetitions=reps,
            entanglement=ENTANGLEMENT,
            svm_c=SVM_C,
            random_seed=split_seed,
            split_seed=split_seed,
            n_train_original=len(X_train),
            n_train_actual=0,
            n_test=len(X_test),
            selected_features=selected_features,
            matched_input_validation=True,
            train_kernel_shape=None,
            test_kernel_shape=None,
            kernel_min=None, kernel_max=None, kernel_mean=None,
            kernel_symmetry_error=None, kernel_diagonal_error=None,
            kernel_min_eigenvalue=None, n_negative_eigenvalues=None,
            metrics={},
            timing={},
            cache_hit=False,
            subsampling_applied=False,
            subsampled_indices=None,
            error=err_msg,
        )


# ---------------------------------------------------------------------------
# Single Classical SVM Experiment
# ---------------------------------------------------------------------------

def run_classical_experiment(
    dataset_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    selected_features: List[str],
    n_qubits: int,
    reps: int,
    split_seed: int,
) -> ExperimentRecord:
    """Run classical RBF SVM baseline on matched inputs."""
    timing: Dict[str, float] = {}
    try:
        clf = SVMClassifier(kernel="rbf", C=SVM_C, gamma="scale", probability=False, random_state=split_seed)

        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        timing["classical_svm_fit_seconds"] = round(time.perf_counter() - t0, 6)

        t1 = time.perf_counter()
        y_pred = clf.predict(X_test)
        timing["classical_svm_predict_seconds"] = round(time.perf_counter() - t1, 6)
        timing["classical_total_seconds"] = round(timing["classical_svm_fit_seconds"] + timing["classical_svm_predict_seconds"], 6)

        eval_cfg = EvaluationConfig()
        eval_result = evaluate_predictions(y_test, y_pred, config=eval_cfg)
        metrics = _metrics_to_dict(eval_result)

        return ExperimentRecord(
            dataset=dataset_name,
            model="ClassicalSVM_RBF",
            n_qubits=n_qubits,
            n_features=n_qubits,
            feature_map="rbf_kernel",
            repetitions=reps,
            entanglement="N/A",
            svm_c=SVM_C,
            random_seed=split_seed,
            split_seed=split_seed,
            n_train_original=len(X_train),
            n_train_actual=len(X_train),
            n_test=len(X_test),
            selected_features=selected_features,
            matched_input_validation=True,
            train_kernel_shape=None,
            test_kernel_shape=None,
            kernel_min=None, kernel_max=None, kernel_mean=None,
            kernel_symmetry_error=None, kernel_diagonal_error=None,
            kernel_min_eigenvalue=None, n_negative_eigenvalues=None,
            metrics=metrics,
            timing=timing,
            cache_hit=False,
            subsampling_applied=False,
            subsampled_indices=None,
            error=None,
        )

    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        logger.error(f"[{dataset_name}] C qubits={n_qubits} reps={reps} seed={split_seed} FAILED: {err_msg}")
        return ExperimentRecord(
            dataset=dataset_name,
            model="ClassicalSVM_RBF",
            n_qubits=n_qubits,
            n_features=n_qubits,
            feature_map="rbf_kernel",
            repetitions=reps,
            entanglement="N/A",
            svm_c=SVM_C,
            random_seed=split_seed,
            split_seed=split_seed,
            n_train_original=len(X_train),
            n_train_actual=0,
            n_test=len(X_test),
            selected_features=selected_features,
            matched_input_validation=True,
            train_kernel_shape=None,
            test_kernel_shape=None,
            kernel_min=None, kernel_max=None, kernel_mean=None,
            kernel_symmetry_error=None, kernel_diagonal_error=None,
            kernel_min_eigenvalue=None, n_negative_eigenvalues=None,
            metrics={},
            timing=timing,
            cache_hit=False,
            subsampling_applied=False,
            subsampled_indices=None,
            error=err_msg,
        )


# ---------------------------------------------------------------------------
# Dataset evaluation loop
# ---------------------------------------------------------------------------

def evaluate_dataset(
    bundle,
    dataset_name: str,
    cache: KernelMatrixCache,
) -> List[ExperimentRecord]:
    """Run the full qubit×reps×seed matrix for one dataset."""
    all_records: List[ExperimentRecord] = []
    total_configs = len(QUBIT_COUNTS) * len(REPETITIONS) * len(SPLIT_SEEDS)
    done = 0

    for n_q in QUBIT_COUNTS:
        for reps in REPETITIONS:
            for seed in SPLIT_SEEDS:
                done += 1
                logger.info(f"[{dataset_name}] ({done}/{total_configs}) qubits={n_q} reps={reps} seed={seed}")

                # Prepare matched features
                try:
                    X_tr, y_tr, X_te, y_te, feat_names, prep_timing = prepare_features(
                        bundle, n_features=n_q, split_seed=seed
                    )
                except Exception as exc:
                    logger.error(f"Feature prep failed: {exc}")
                    continue

                # Quantum experiment
                q_rec = run_quantum_experiment(
                    dataset_name, X_tr, y_tr, X_te, y_te,
                    feat_names, n_q, reps, seed, cache,
                )
                q_rec.timing["preprocessing_seconds"] = prep_timing["preprocessing_and_selection_seconds"]
                all_records.append(q_rec)

                # Classical baseline on SAME features
                c_rec = run_classical_experiment(
                    dataset_name, X_tr, y_tr, X_te, y_te,
                    feat_names, n_q, reps, seed,
                )
                c_rec.timing["preprocessing_seconds"] = prep_timing["preprocessing_and_selection_seconds"]
                all_records.append(c_rec)

    return all_records


# ---------------------------------------------------------------------------
# Visualization helpers (matplotlib)
# ---------------------------------------------------------------------------

def generate_visualizations(
    records: List[ExperimentRecord],
    dataset_name: str,
    out_dir: Path,
    bundle: Optional[Any] = None,
) -> None:
    """Generate and save matplotlib plots for one dataset."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
    except ImportError:
        logger.warning("matplotlib not available; skipping visualizations.")
        return

    q_recs = [r for r in records if r.dataset == dataset_name and r.model == "QuantumKernelSVM" and r.error is None]
    c_recs = [r for r in records if r.dataset == dataset_name and r.model == "ClassicalSVM_RBF" and r.error is None]

    if not q_recs:
        logger.warning(f"No valid quantum records for {dataset_name}; skipping visualizations.")
        return

    # ----- A: Accuracy vs qubit count -----
    fig, ax = plt.subplots(figsize=(8, 5))
    for reps in REPETITIONS:
        q_filtered = [r for r in q_recs if r.repetitions == reps]
        qubit_vals = sorted(set(r.n_qubits for r in q_filtered))
        q_accs = []
        for n_q in qubit_vals:
            vals = [r.metrics.get("accuracy") for r in q_filtered if r.n_qubits == n_q and r.metrics.get("accuracy") is not None]
            q_accs.append(float(np.mean(vals)) if vals else float("nan"))
        ax.plot(qubit_vals, q_accs, marker="o", label=f"Quantum reps={reps}")

    qubit_vals_c = sorted(set(r.n_qubits for r in c_recs))
    c_accs = []
    for n_q in qubit_vals_c:
        vals = [r.metrics.get("accuracy") for r in c_recs if r.n_qubits == n_q and r.metrics.get("accuracy") is not None]
        c_accs.append(float(np.mean(vals)) if vals else float("nan"))
    ax.plot(qubit_vals_c, c_accs, marker="s", linestyle="--", color="black", label="Classical RBF SVM")

    ax.set_xlabel("Number of Qubits / Features")
    ax.set_ylabel("Mean Accuracy (across seeds)")
    ax.set_title(f"{dataset_name.replace('_', ' ').title()}: Accuracy vs Qubit Count")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xticks(QUBIT_COUNTS)
    ax.set_ylim(0, 1.05)
    out_path = out_dir / f"{dataset_name}_accuracy_vs_qubits.png"
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {out_path.name}")

    # ----- B: Accuracy vs repetitions -----
    fig, ax = plt.subplots(figsize=(7, 5))
    for n_q in QUBIT_COUNTS:
        q_filtered = [r for r in q_recs if r.n_qubits == n_q]
        rep_vals = sorted(set(r.repetitions for r in q_filtered))
        accs = []
        for reps in rep_vals:
            vals = [r.metrics.get("accuracy") for r in q_filtered if r.repetitions == reps and r.metrics.get("accuracy") is not None]
            accs.append(float(np.mean(vals)) if vals else float("nan"))
        ax.plot(rep_vals, accs, marker="o", label=f"{n_q} qubits")

    ax.set_xlabel("ZZ Feature-Map Repetitions")
    ax.set_ylabel("Mean Accuracy (across seeds)")
    ax.set_title(f"{dataset_name.replace('_', ' ').title()}: Accuracy vs Repetitions")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xticks(REPETITIONS)
    ax.set_ylim(0, 1.05)
    out_path = out_dir / f"{dataset_name}_accuracy_vs_reps.png"
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {out_path.name}")

    # ----- C: Kernel construction time -----
    fig, ax = plt.subplots(figsize=(8, 5))
    q_all = [(r.n_qubits, r.repetitions, r.timing.get("quantum_train_kernel_seconds", 0)) for r in q_recs]
    for reps in REPETITIONS:
        qubit_vals = sorted(QUBIT_COUNTS)
        times = []
        for n_q in qubit_vals:
            vals = [t for (nq, rp, t) in q_all if nq == n_q and rp == reps]
            times.append(float(np.mean(vals)) if vals else float("nan"))
        ax.plot(qubit_vals, times, marker="o", label=f"reps={reps}")

    ax.set_xlabel("Number of Qubits")
    ax.set_ylabel("Mean Train Kernel Construction Time (s)")
    ax.set_title(f"{dataset_name.replace('_', ' ').title()}: Kernel Construction Time vs Qubits")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xticks(QUBIT_COUNTS)
    out_path = out_dir / f"{dataset_name}_kernel_construction_time.png"
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {out_path.name}")

    # ----- D: Kernel heatmap for one representative config -----
    # Pick seed=42, n_qubits=4, reps=1
    try:
        from backend.data.preprocessing import fit_preprocessor, transform_with_preprocessor
        from backend.data.feature_selection import fit_selector, transform_with_selector
        from backend.data.schemas import FeatureSelectionConfig

        if bundle is None:
            if dataset_name == "breast_cancer":
                bundle = load_breast_cancer_data()
            elif dataset_name == "wine":
                bundle = load_wine_data()

        split_result = create_train_test_split(bundle, test_size=0.25, random_state=42)
        preprocessor = fit_preprocessor(split_result.X_train, feature_types=bundle.feature_types)
        X_tr_proc = transform_with_preprocessor(preprocessor, split_result.X_train)
        X_te_proc = transform_with_preprocessor(preprocessor, split_result.X_test)
        sel_art = fit_selector(X_tr_proc, split_result.y_train, FeatureSelectionConfig(method=FEATURE_METHOD, mode="manual", k_features=4))
        X_tr_sel = transform_with_selector(sel_art, X_tr_proc).to_numpy(dtype=np.float64)

        kernel_cfg = QuantumKernelConfig(n_qubits=4, feature_map=FEATURE_MAP, entanglement=ENTANGLEMENT, reps=1, scaling_range=(0.0, np.pi))
        kernel = QuantumFidelityKernel(kernel_cfg)
        # Use only first 25 training samples for heatmap speed
        X_small = X_tr_sel[:25]
        kernel.fit(X_small)
        km = generate_kernel_matrices(X_small, X_small, kernel)

        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(km.K_train_train, cmap="viridis", vmin=0, vmax=1, aspect="auto")
        plt.colorbar(im, ax=ax, label="Kernel Value (Fidelity²)")
        ax.set_title(f"{dataset_name.replace('_', ' ').title()}: Quantum Kernel Heatmap\n(4 qubits, reps=1, first 25 train samples)")
        ax.set_xlabel("Sample Index")
        ax.set_ylabel("Sample Index")
        out_path = out_dir / f"{dataset_name}_kernel_heatmap.png"
        fig.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved: {out_path.name}")
    except Exception as e:
        logger.warning(f"Kernel heatmap generation failed: {e}")

    # ----- E: Runtime comparison bar chart -----
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = []
    q_times = []
    c_times = []
    for n_q in QUBIT_COUNTS:
        for rps in REPETITIONS:
            qt = [r.timing.get("quantum_total_experiment_seconds", 0) for r in q_recs if r.n_qubits == n_q and r.repetitions == rps]
            ct = [r.timing.get("classical_total_seconds", 0) for r in c_recs if r.n_qubits == n_q and r.repetitions == rps]
            labels.append(f"q={n_q}\nr={rps}")
            q_times.append(float(np.mean(qt)) if qt else float("nan"))
            c_times.append(float(np.mean(ct)) if ct else float("nan"))

    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w/2, q_times, w, label="Quantum KSVM", color="steelblue")
    ax.bar(x + w/2, c_times, w, label="Classical RBF SVM", color="coral")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_xlabel("Configuration (Qubits / Reps)")
    ax.set_ylabel("Mean Wall Time (s)")
    ax.set_title(f"{dataset_name.replace('_', ' ').title()}: Runtime Comparison")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    out_path = out_dir / f"{dataset_name}_runtime_comparison.png"
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {out_path.name}")


# ---------------------------------------------------------------------------
# Save helpers
# ---------------------------------------------------------------------------

def _to_serializable(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_serializable(i) for i in obj]
    return obj


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = _to_serializable(data)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, default=str)
    logger.info(f"Saved JSON: {path.name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 80)
    print(" DAY 34 — QUANTUM KERNEL SVM EVALUATION: Breast Cancer + Wine")
    print("=" * 80)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    cache = KernelMatrixCache(cache_dir=str(CACHE_DIR), enabled=True)

    t_global = time.perf_counter()

    # ---- Load datasets ----
    print("\n[1] Loading datasets...")
    t0 = time.perf_counter()
    bc_bundle = load_breast_cancer_data()
    wine_bundle = load_wine_data()
    t_load = time.perf_counter() - t0
    print(f"  Breast Cancer: {bc_bundle.X.shape[0]} samples, {bc_bundle.X.shape[1]} features, {len(bc_bundle.target_names)} classes")
    print(f"  Wine:          {wine_bundle.X.shape[0]} samples, {wine_bundle.X.shape[1]} features, {len(wine_bundle.target_names)} classes")
    print(f"  Load time: {t_load:.3f}s")

    # ---- Breast Cancer experiments ----
    print(f"\n[2] Running Breast Cancer experiments ({len(QUBIT_COUNTS)*len(REPETITIONS)*len(SPLIT_SEEDS)*2} total runs)...")
    bc_records = evaluate_dataset(bc_bundle, "breast_cancer", cache)

    # ---- Wine experiments ----
    print(f"\n[3] Running Wine experiments ({len(QUBIT_COUNTS)*len(REPETITIONS)*len(SPLIT_SEEDS)*2} total runs)...")
    wine_records = evaluate_dataset(wine_bundle, "wine", cache)

    all_records = bc_records + wine_records

    # ---- Save per-dataset JSONs ----
    bc_dicts = [r.to_dict() for r in bc_records]
    wine_dicts = [r.to_dict() for r in wine_records]
    all_dicts = [r.to_dict() for r in all_records]

    save_json(bc_dicts, REPORT_DIR / "breast_cancer_results.json")
    save_json(wine_dicts, REPORT_DIR / "wine_results.json")
    save_json(all_dicts, REPORT_DIR / "combined_summary.json")

    # ---- Classical vs Quantum comparison ----
    comparison = []
    for dataset_name in ["breast_cancer", "wine"]:
        for n_q in QUBIT_COUNTS:
            for rps in REPETITIONS:
                q_recs = [r for r in all_records if r.dataset == dataset_name and r.model == "QuantumKernelSVM" and r.n_qubits == n_q and r.repetitions == rps and r.error is None]
                c_recs = [r for r in all_records if r.dataset == dataset_name and r.model == "ClassicalSVM_RBF" and r.n_qubits == n_q and r.repetitions == rps and r.error is None]
                q_accs = [r.metrics.get("accuracy") for r in q_recs if r.metrics.get("accuracy") is not None]
                c_accs = [r.metrics.get("accuracy") for r in c_recs if r.metrics.get("accuracy") is not None]
                comparison.append({
                    "dataset": dataset_name,
                    "n_qubits": n_q,
                    "repetitions": rps,
                    "quantum_mean_accuracy": round(float(np.mean(q_accs)), 4) if q_accs else None,
                    "quantum_std_accuracy": round(float(np.std(q_accs, ddof=1)), 4) if len(q_accs) > 1 else None,
                    "classical_mean_accuracy": round(float(np.mean(c_accs)), 4) if c_accs else None,
                    "classical_std_accuracy": round(float(np.std(c_accs, ddof=1)), 4) if len(c_accs) > 1 else None,
                    "n_quantum_runs": len(q_accs),
                    "n_classical_runs": len(c_accs),
                })

    save_json(comparison, REPORT_DIR / "classical_vs_quantum_comparison.json")

    # ---- Matrix validation summary ----
    matrix_validation = []
    for r in all_records:
        if r.model != "QuantumKernelSVM":
            continue
        matrix_validation.append({
            "dataset": r.dataset,
            "n_qubits": r.n_qubits,
            "repetitions": r.repetitions,
            "split_seed": r.split_seed,
            "train_kernel_shape": r.train_kernel_shape,
            "test_kernel_shape": r.test_kernel_shape,
            "kernel_min": r.kernel_min,
            "kernel_max": r.kernel_max,
            "kernel_mean": r.kernel_mean,
            "kernel_symmetry_error": r.kernel_symmetry_error,
            "kernel_diagonal_error": r.kernel_diagonal_error,
            "kernel_min_eigenvalue": r.kernel_min_eigenvalue,
            "n_negative_eigenvalues": r.n_negative_eigenvalues,
            "range_valid": (r.kernel_min is not None and r.kernel_max is not None and r.kernel_min >= -1e-6 and r.kernel_max <= 1.0 + 1e-6),
            "symmetry_ok": (r.kernel_symmetry_error is not None and r.kernel_symmetry_error < 1e-6),
            "diagonal_ok": (r.kernel_diagonal_error is not None and r.kernel_diagonal_error < 1e-6),
            "psd_ok": (r.kernel_min_eigenvalue is not None and r.kernel_min_eigenvalue >= -1e-6),
            "error": r.error,
        })
    save_json(matrix_validation, REPORT_DIR / "matrix_validation_summary.json")

    # ---- Runtime summary ----
    runtime_summary = []
    for r in all_records:
        if r.error:
            continue
        entry = {
            "dataset": r.dataset,
            "model": r.model,
            "n_qubits": r.n_qubits,
            "repetitions": r.repetitions,
            "split_seed": r.split_seed,
        }
        entry.update(r.timing)
        entry["cache_hit"] = r.cache_hit
        runtime_summary.append(entry)
    save_json(runtime_summary, REPORT_DIR / "runtime_summary.json")

    # ---- Visualizations ----
    print("\n[4] Generating visualizations...")
    generate_visualizations(all_records, "breast_cancer", REPORT_DIR, bundle=bc_bundle)
    generate_visualizations(all_records, "wine", REPORT_DIR, bundle=wine_bundle)

    # ---- Print summary ----
    t_total = time.perf_counter() - t_global
    print(f"\n{'='*80}")
    print(f" EXPERIMENT SUMMARY")
    print(f"{'='*80}")
    print(f"  Total wall time: {t_total:.1f}s")
    print(f"  Total experiment records: {len(all_records)}")
    print(f"  Successful quantum runs: {sum(1 for r in all_records if r.model=='QuantumKernelSVM' and r.error is None)}")
    print(f"  Failed quantum runs: {sum(1 for r in all_records if r.model=='QuantumKernelSVM' and r.error is not None)}")
    print(f"\n  Classical vs Quantum Accuracy Comparison:")
    print(f"  {'Dataset':<20} {'Qubits':<8} {'Reps':<6} {'Q_Acc':>8} {'C_Acc':>8}")
    print(f"  {'-'*55}")
    for entry in comparison:
        q_acc = entry["quantum_mean_accuracy"]
        c_acc = entry["classical_mean_accuracy"]
        q_str = f"{q_acc:.3f}" if q_acc is not None else "  N/A"
        c_str = f"{c_acc:.3f}" if c_acc is not None else "  N/A"
        print(f"  {entry['dataset']:<20} {entry['n_qubits']:<8} {entry['repetitions']:<6} {q_str:>8} {c_str:>8}")

    print(f"\n  Reports saved to: {REPORT_DIR}")
    print(f"  {SIMULATOR_DISCLAIMER}")
    print("=" * 80)


if __name__ == "__main__":
    main()
