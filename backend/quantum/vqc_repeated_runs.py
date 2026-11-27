"""
backend/quantum/vqc_repeated_runs.py
====================================
Repeated experiment runner for Variational Quantum Classifiers (VQC) in
QML Benchmark Studio.

Executes VQC training across multiple independent random seeds to evaluate
initialization stability, convergence variability, and generalization metrics.

Key Engineering Invariants:
---------------------------
1. Strict Estimator Isolation: Each repetition instantiates a completely fresh
   VQCClassifier and fitted AngleEncoder. No state leaks across seeds.
2. Independent Deterministic Seeding: Each seed drives its own independent
   initialization, data shuffling, and validation splitting.
3. Transparent Failure Containment: If a single run encounters a numerical error
   (NaN/Inf loss, gradient, or parameter), the failure is caught, structured
   failure metadata is recorded, and subsequent seeds continue executing.
4. Unbiased Summary Aggregations: Summary statistics (mean, std) are computed
   strictly over successful runs.
5. Absolute Test Quarantine: If test evaluation is requested, test data is
   evaluated strictly after fit completion and never touches training/validation.
"""

import copy
from dataclasses import asdict, dataclass, field
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from backend.evaluation.metrics import evaluate_predictions
from backend.quantum.vqc_classifier import VQCClassifier, VQCClassifierConfig
from backend.quantum.vqc_trainer import (
    VQCTrainingConfig,
    VQCTrainingError,
    VQCNumericalError,
)


@dataclass
class VQCRunRecord:
    """Detailed record of a single VQC training run within a repeated experiment."""
    seed: int
    status: str  # "success" or "failed"
    batch_mode: str
    train_time: float
    train_loss_history: List[float] = field(default_factory=list)
    val_loss_history: List[Optional[float]] = field(default_factory=list)
    n_epochs_completed: int = 0
    best_epoch: int = 0
    converged: bool = False
    final_train_loss: Optional[float] = None
    final_val_loss: Optional[float] = None
    test_metrics: Optional[Dict[str, Any]] = None

    # Failure diagnostics (populated when status == "failed")
    failure_stage: Optional[str] = None
    failure_type: Optional[str] = None
    failure_message: Optional[str] = None
    failed_epoch: Optional[int] = None
    failed_batch: Optional[int] = None
    partial_history: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert record to JSON-serializable dictionary."""
        return {
            "seed": int(self.seed),
            "status": str(self.status),
            "batch_mode": str(self.batch_mode),
            "train_time": float(self.train_time),
            "train_loss_history": [float(x) for x in self.train_loss_history],
            "val_loss_history": [float(x) if x is not None else None for x in self.val_loss_history],
            "n_epochs_completed": int(self.n_epochs_completed),
            "best_epoch": int(self.best_epoch),
            "converged": bool(self.converged),
            "final_train_loss": float(self.final_train_loss) if self.final_train_loss is not None else None,
            "final_val_loss": float(self.final_val_loss) if self.final_val_loss is not None else None,
            "test_metrics": self.test_metrics,
            "failure_stage": self.failure_stage,
            "failure_type": self.failure_type,
            "failure_message": self.failure_message,
            "failed_epoch": self.failed_epoch,
            "failed_batch": self.failed_batch,
            "partial_history": self.partial_history,
        }


@dataclass
class VQCRepeatedRunResult:
    """Summary and granular results from a multi-seed VQC experiment."""
    n_total_runs: int
    n_successful_runs: int
    n_failed_runs: int
    seeds: List[int]
    mean_accuracy: Optional[float] = None
    std_accuracy: Optional[float] = None
    mean_f1: Optional[float] = None
    std_f1: Optional[float] = None
    mean_train_time: Optional[float] = None
    std_train_time: Optional[float] = None
    mean_final_loss: Optional[float] = None
    std_final_loss: Optional[float] = None
    all_runs: List[VQCRunRecord] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert aggregated results to JSON-serializable dictionary."""
        return {
            "n_total_runs": int(self.n_total_runs),
            "n_successful_runs": int(self.n_successful_runs),
            "n_failed_runs": int(self.n_failed_runs),
            "seeds": [int(s) for s in self.seeds],
            "mean_accuracy": float(self.mean_accuracy) if self.mean_accuracy is not None else None,
            "std_accuracy": float(self.std_accuracy) if self.std_accuracy is not None else None,
            "mean_f1": float(self.mean_f1) if self.mean_f1 is not None else None,
            "std_f1": float(self.std_f1) if self.std_f1 is not None else None,
            "mean_train_time": float(self.mean_train_time) if self.mean_train_time is not None else None,
            "std_train_time": float(self.std_train_time) if self.std_train_time is not None else None,
            "mean_final_loss": float(self.mean_final_loss) if self.mean_final_loss is not None else None,
            "std_final_loss": float(self.std_final_loss) if self.std_final_loss is not None else None,
            "all_runs": [r.to_dict() for r in self.all_runs],
        }


def _safe_mean_std(values: List[float]) -> Tuple[Optional[float], Optional[float]]:
    """Compute mean and sample standard deviation safely."""
    if not values:
        return None, None
    arr = np.asarray(values, dtype=np.float64)
    mean_val = float(np.mean(arr))
    if len(arr) > 1:
        std_val = float(np.std(arr, ddof=1))
    else:
        std_val = 0.0
    return mean_val, std_val


def run_vqc_repeated(
    X: Union[np.ndarray, pd.DataFrame],
    y: Union[np.ndarray, pd.Series, List[Any]],
    seeds: Sequence[int],
    model_config: Union[VQCClassifierConfig, Dict[str, Any]],
    training_config: Union[VQCTrainingConfig, Dict[str, Any]],
    X_val: Optional[Union[np.ndarray, pd.DataFrame]] = None,
    y_val: Optional[Union[np.ndarray, pd.Series, List[Any]]] = None,
    X_test: Optional[Union[np.ndarray, pd.DataFrame]] = None,
    y_test: Optional[Union[np.ndarray, pd.Series, List[Any]]] = None,
    test_size: float = 0.0,
    stratify: bool = True,
    positive_label: Optional[Union[str, int]] = None,
) -> VQCRepeatedRunResult:
    """
    Run repeated VQC training across multiple random seeds with failure containment.

    Args:
        X:               Input features (n_samples, n_features).
        y:               Target class labels (n_samples,).
        seeds:           Sequence of integer random seeds to run.
        model_config:    VQCClassifierConfig or dict specifying circuit architecture.
        training_config: VQCTrainingConfig or dict specifying optimizer & training loop.
        X_val:           Optional explicit validation features.
        y_val:           Optional explicit validation labels.
        X_test:          Optional explicit test features.
        y_test:          Optional explicit test labels.
        test_size:       If > 0 and X_test is None, generate a stratified train/test
                         split per seed with this test ratio.
        stratify:        Whether to stratify train/test partitions when test_size > 0.
        positive_label:  Optional explicit positive class for binary evaluation metrics.

    Returns:
        VQCRepeatedRunResult: Aggregated summary statistics and list of per-run records.

    Raises:
        ValueError: If seeds list is empty or configurations are invalid.
    """
    if not seeds:
        raise ValueError("seeds list cannot be empty for repeated runs.")

    # Normalize model config
    if isinstance(model_config, dict):
        base_model_cfg = VQCClassifierConfig.from_dict(model_config)
    elif isinstance(model_config, VQCClassifierConfig):
        base_model_cfg = copy.deepcopy(model_config)
    else:
        raise TypeError(f"model_config must be VQCClassifierConfig or dict, got {type(model_config).__name__}.")

    # Normalize training config
    if isinstance(training_config, dict):
        base_train_cfg = VQCTrainingConfig(**training_config)
    elif isinstance(training_config, VQCTrainingConfig):
        base_train_cfg = copy.deepcopy(training_config)
    else:
        raise TypeError(f"training_config must be VQCTrainingConfig or dict, got {type(training_config).__name__}.")

    # Pre-convert X, y to standard numpy/pandas arrays
    X_arr = np.asarray(X)
    y_arr = np.asarray(y)

    runs: List[VQCRunRecord] = []

    for seed in seeds:
        t_start = time.perf_counter()

        # Build seed-pinned configuration copies
        m_cfg = copy.deepcopy(base_model_cfg)
        m_cfg.seed = int(seed)

        t_cfg = copy.deepcopy(base_train_cfg)
        t_cfg.random_state = int(seed)

        # Expected batch mode
        n_samples_train = len(X_arr) if test_size <= 0.0 or X_test is not None else int(len(X_arr) * (1 - test_size))
        eff_bs = n_samples_train if t_cfg.batch_size is None else min(int(t_cfg.batch_size), n_samples_train)
        b_mode = "full-batch" if (t_cfg.batch_size is None or t_cfg.batch_size >= n_samples_train) else f"minibatch-{eff_bs}"

        # Partition data if test_size is requested and no external test set is supplied
        if test_size > 0.0 and X_test is None:
            strat_labels = y_arr if stratify else None
            X_tr, X_te, y_tr, y_te = train_test_split(
                X_arr, y_arr,
                test_size=test_size,
                random_state=int(seed),
                stratify=strat_labels,
            )
        else:
            X_tr, y_tr = X_arr, y_arr
            X_te, y_te = (np.asarray(X_test), np.asarray(y_test)) if (X_test is not None and y_test is not None) else (None, None)

        clf = VQCClassifier(config=m_cfg)

        try:
            clf.fit(
                X=X_tr,
                y=y_tr,
                training_config=t_cfg,
                X_val=X_val,
                y_val=y_val,
            )

            elapsed = time.perf_counter() - t_start

            # Evaluate test set if available
            test_metrics_dict = None
            if X_te is not None and y_te is not None:
                y_pred = clf.predict(X_te)
                y_proba = clf.predict_proba(X_te)
                eval_res = evaluate_predictions(
                    y_true=y_te,
                    y_pred=y_pred,
                    y_proba=y_proba,
                    class_labels=list(clf.classes_),
                    positive_label=positive_label,
                )
                test_metrics_dict = {
                    "accuracy": float(eval_res.accuracy),
                    "f1_macro": float(eval_res.f1_macro),
                    "f1_weighted": float(eval_res.f1_weighted),
                    "precision_macro": float(eval_res.precision_macro),
                    "recall_macro": float(eval_res.recall_macro),
                    "roc_auc": float(eval_res.roc_auc) if eval_res.roc_auc is not None else None,
                }

            final_tl = clf.training_loss_[-1] if clf.training_loss_ else None
            final_vl = clf.validation_loss_[-1] if (clf.validation_loss_ and clf.validation_loss_[-1] is not None) else None

            record = VQCRunRecord(
                seed=int(seed),
                status="success",
                batch_mode=clf.history_.batch_mode if clf.history_ else b_mode,
                train_time=float(elapsed),
                train_loss_history=[float(l) for l in clf.training_loss_],
                val_loss_history=clf.validation_loss_,
                n_epochs_completed=int(clf.n_epochs_),
                best_epoch=int(clf.best_epoch_),
                converged=bool(clf.converged_),
                final_train_loss=float(final_tl) if final_tl is not None else None,
                final_val_loss=float(final_vl) if final_vl is not None else None,
                test_metrics=test_metrics_dict,
            )
            runs.append(record)

        except (VQCTrainingError, VQCNumericalError) as err:
            elapsed = time.perf_counter() - t_start
            res = getattr(err, "result", None)

            if res and isinstance(res.partial_history, dict):
                t_hist = [float(l) for l in res.partial_history.get("train_loss", [])]
                v_hist = res.partial_history.get("val_loss", [])
            elif res and isinstance(res.partial_history, list):
                t_hist = [float(l) for l in res.partial_history]
                v_hist = []
            else:
                t_hist = []
                v_hist = []

            record = VQCRunRecord(
                seed=int(seed),
                status="failed",
                batch_mode=res.batch_mode if res else b_mode,
                train_time=float(elapsed),
                train_loss_history=t_hist,
                val_loss_history=v_hist,
                n_epochs_completed=res.n_epochs_completed if res else 0,
                best_epoch=res.best_epoch if res else 0,
                converged=False,
                failure_stage=res.failure_stage if res else "training",
                failure_type=res.failure_type if res else type(err).__name__,
                failure_message=res.failure_message if res else str(err),
                failed_epoch=res.failed_epoch if res else None,
                failed_batch=res.failed_batch if res else None,
                partial_history=res.partial_history if res else None,
            )
            runs.append(record)
        except Exception as ex:
            # Catch unexpected errors to ensure containment
            elapsed = time.perf_counter() - t_start
            record = VQCRunRecord(
                seed=int(seed),
                status="failed",
                batch_mode=b_mode,
                train_time=float(elapsed),
                failure_stage="unexpected",
                failure_type=type(ex).__name__,
                failure_message=str(ex),
            )
            runs.append(record)

    # Compute summary statistics over successful runs only
    successful = [r for r in runs if r.status == "success"]
    failed = [r for r in runs if r.status == "failed"]

    acc_vals = [r.test_metrics["accuracy"] for r in successful if r.test_metrics and "accuracy" in r.test_metrics]
    f1_vals = [r.test_metrics["f1_macro"] for r in successful if r.test_metrics and "f1_macro" in r.test_metrics]
    time_vals = [r.train_time for r in successful]
    loss_vals = [r.final_train_loss for r in successful if r.final_train_loss is not None]

    mean_acc, std_acc = _safe_mean_std(acc_vals)
    mean_f1, std_f1 = _safe_mean_std(f1_vals)
    mean_time, std_time = _safe_mean_std(time_vals)
    mean_loss, std_loss = _safe_mean_std(loss_vals)

    return VQCRepeatedRunResult(
        n_total_runs=len(seeds),
        n_successful_runs=len(successful),
        n_failed_runs=len(failed),
        seeds=list(seeds),
        mean_accuracy=mean_acc,
        std_accuracy=std_acc,
        mean_f1=mean_f1,
        std_f1=std_f1,
        mean_train_time=mean_time,
        std_train_time=std_time,
        mean_final_loss=mean_loss,
        std_final_loss=std_loss,
        all_runs=runs,
    )
