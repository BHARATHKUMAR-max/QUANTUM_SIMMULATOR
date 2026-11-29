"""
backend/quantum/quantum_svm.py
==============================
Quantum Kernel Support Vector Machine (QKSVM) for QML Benchmark Studio.

Connects the existing QuantumFidelityKernel + generate_kernel_matrices workflow
to scikit-learn's precomputed-kernel SVC.  Supports binary and multiclass
classification, configurable regularization, optional probability calibration,
and strict separation of kernel-construction vs SVM-fitting timings.

Key Invariants:
- Uses SVC(kernel="precomputed") — never re-implements an SVM.
- Kernel matrices are always generated from training data only (leakage-safe).
- Training matrix shape MUST be (n_train, n_train).
- Test  matrix shape MUST be (n_test,  n_train).
- SVM fitting time and kernel-construction time are measured independently.
- Sample cap default is 200; raises ValueError — no silent truncation.
- Never claims quantum speedup; runs on PennyLane default.qubit (classical sim).
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.exceptions import NotFittedError
from sklearn.svm import SVC

from backend.evaluation.metrics import evaluate_predictions
from backend.evaluation.schemas import EvaluationConfig, EvaluationMetricsResult
from backend.quantum.kernel_matrix import (
    DEFAULT_TRAIN_SAMPLE_CAP,
    KernelMatrixResult,
    generate_kernel_matrices,
    validate_kernel_matrices,
)
from backend.quantum.quantum_kernel import QuantumFidelityKernel, QuantumKernelConfig

SIMULATOR_DISCLAIMER = (
    "PennyLane default.qubit is a classical quantum circuit simulator. "
    "Results from this project cannot establish practical quantum speedup over classical hardware."
)


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class QuantumSVMConfig:
    """
    Validated configuration for the Quantum Kernel SVM.

    Attributes:
        C: SVM regularization parameter (must be > 0).
        probability: Enable Platt-scaling probability calibration (default False).
        class_weight: Class weighting (None, 'balanced', or dict).
        decision_function_shape: OVR or OVO multiclass strategy ('ovr' or 'ovo').
        random_state: Reproducibility seed.
        train_sample_cap: Maximum training samples (raises ValueError if exceeded).
    """
    C: float = 1.0
    probability: bool = False
    class_weight: Optional[Union[str, Dict[Any, float]]] = None
    decision_function_shape: str = "ovr"
    random_state: Optional[int] = 42
    train_sample_cap: int = DEFAULT_TRAIN_SAMPLE_CAP
    resource_config: Optional[Any] = None
    overflow_strategy: str = "error"
    enable_cache: bool = True
    cache_dir: str = "reports/quantum_kernel/cache"

    def __post_init__(self) -> None:
        if self.resource_config is None:
            from backend.quantum.kernel_cache import KernelResourceConfig
            self.resource_config = KernelResourceConfig(
                train_sample_cap=self.train_sample_cap,
                overflow_strategy=self.overflow_strategy,
                random_state=self.random_state if self.random_state is not None else 42,
                enable_cache=self.enable_cache,
                cache_dir=self.cache_dir,
            )
        else:
            self.train_sample_cap = self.resource_config.train_sample_cap
            self.overflow_strategy = self.resource_config.overflow_strategy
            self.enable_cache = self.resource_config.enable_cache
            self.cache_dir = self.resource_config.cache_dir
        self.validate()

    def validate(self) -> None:
        """Raise descriptive errors for invalid configuration."""
        if isinstance(self.C, bool) or not isinstance(self.C, (int, float)):
            raise TypeError(f"C must be a positive number, got {type(self.C).__name__}.")
        if self.C <= 0:
            raise ValueError(f"C must be positive, got {self.C}.")

        if not isinstance(self.probability, bool):
            raise TypeError(
                f"probability must be a bool, got {type(self.probability).__name__}."
            )

        if self.class_weight is not None and self.class_weight != "balanced":
            if not isinstance(self.class_weight, dict):
                raise ValueError(
                    "class_weight must be None, 'balanced', or a dict, "
                    f"got {type(self.class_weight).__name__}."
                )

        if self.decision_function_shape not in ("ovr", "ovo"):
            raise ValueError(
                f"decision_function_shape must be 'ovr' or 'ovo', "
                f"got '{self.decision_function_shape}'."
            )

        if self.random_state is not None and not isinstance(self.random_state, int):
            raise TypeError(
                f"random_state must be int or None, got {type(self.random_state).__name__}."
            )

        if isinstance(self.train_sample_cap, bool) or not isinstance(self.train_sample_cap, int):
            raise TypeError(
                f"train_sample_cap must be a positive int, "
                f"got {type(self.train_sample_cap).__name__}."
            )
        if self.train_sample_cap <= 0:
            raise ValueError(
                f"train_sample_cap must be positive, got {self.train_sample_cap}."
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "C": self.C,
            "probability": self.probability,
            "class_weight": self.class_weight,
            "decision_function_shape": self.decision_function_shape,
            "random_state": self.random_state,
            "train_sample_cap": self.train_sample_cap,
            "overflow_strategy": self.overflow_strategy,
            "enable_cache": self.enable_cache,
            "cache_dir": self.cache_dir,
            "resource_config": self.resource_config.to_dict() if self.resource_config else None,
        }


# =============================================================================
# Result container
# =============================================================================

@dataclass
class QuantumSVMResult:
    """
    Structured result for a completed QKSVM experiment.

    Attributes:
        experiment_id: Unique experiment identifier (UUID4).
        timestamp: ISO-8601 UTC timestamp.
        svm_config: QuantumSVMConfig used.
        kernel_config: QuantumKernelConfig used.
        evaluation: EvaluationMetricsResult from shared evaluator.
        y_pred: Predicted class labels (n_test,).
        classes: Ordered class labels seen during training.
        kernel_matrix_result: Full KernelMatrixResult from Day 31.
        svm_fit_time_seconds: SVC.fit() wall time.
        predict_time_seconds: SVC.predict() wall time.
        total_time_seconds: End-to-end wall time.
        n_train: Number of training samples.
        n_test: Number of test samples.
        n_qubits: Qubit count used.
        support_vectors_count: Total number of support vectors.
        matrix_source: 'generated' or 'precomputed'.
        simulator_disclaimer: Reminder that results come from classical simulation.
        warnings: Non-fatal diagnostic messages.
        metadata: Additional experiment metadata.
    """
    experiment_id: str
    timestamp: str
    svm_config: QuantumSVMConfig
    kernel_config: Optional[QuantumKernelConfig]
    evaluation: EvaluationMetricsResult
    y_pred: np.ndarray
    classes: List[Any]
    kernel_matrix_result: Optional[KernelMatrixResult]
    svm_fit_time_seconds: float
    predict_time_seconds: float
    total_time_seconds: float
    n_train: int
    n_test: int
    n_qubits: int
    support_vectors_count: int
    matrix_source: str
    simulator_disclaimer: str
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Return JSON-serialisable experiment summary (omits large matrices)."""
        km = self.kernel_matrix_result
        return {
            "experiment_id": self.experiment_id,
            "timestamp": self.timestamp,
            "svm_config": self.svm_config.to_dict(),
            "kernel_config": self.kernel_config.to_dict() if self.kernel_config else None,
            "metrics": self.evaluation.to_experiment_metrics_dict(),
            "metrics_full": self.evaluation.to_dict(),
            "classes": [
                int(c) if isinstance(c, (int, np.integer)) else str(c)
                for c in self.classes
            ],
            "n_train": self.n_train,
            "n_test": self.n_test,
            "n_qubits": self.n_qubits,
            "support_vectors_count": self.support_vectors_count,
            "matrix_source": self.matrix_source,
            "timing": {
                "kernel_train_matrix_seconds": (
                    round(km.training_matrix_time, 6) if km else None
                ),
                "kernel_test_matrix_seconds": (
                    round(km.test_matrix_time, 6) if km else None
                ),
                "total_kernel_seconds": (
                    round(km.total_matrix_time, 6) if km else None
                ),
                "svm_fit_seconds": round(self.svm_fit_time_seconds, 6),
                "predict_seconds": round(self.predict_time_seconds, 6),
                "svm_total_seconds": round(self.svm_fit_time_seconds + self.predict_time_seconds, 6),
                "total_experiment_seconds": round(self.total_time_seconds, 6),
                "total_seconds": round(self.total_time_seconds, 6),
            },
            "simulator_disclaimer": self.simulator_disclaimer,
            "warnings": self.warnings,
            "metadata": self.metadata,
        }


# =============================================================================
# Classifier
# =============================================================================

class QuantumSVMClassifier:
    """
    Quantum Kernel SVM using a precomputed quantum fidelity kernel matrix.

    Integrates Days 29-31:
      - QuantumFidelityKernel  (Day 29) — computes K(xi, xj)
      - generate_kernel_matrices (Day 31) — builds K_train_train and K_test_train
      - SVC(kernel="precomputed")        — fits and predicts

    Usage — Mode A (internal kernel generation):
        clf = QuantumSVMClassifier(svm_config, kernel_config)
        result = clf.fit(X_train, y_train)
        result = clf.predict(X_test, y_test)

    Usage — Mode B (precomputed matrices supplied by caller):
        clf = QuantumSVMClassifier(svm_config)
        result = clf.fit_precomputed(K_train_train, y_train)
        result = clf.predict_precomputed(K_test_train, y_test)
    """

    def __init__(
        self,
        svm_config: Optional[QuantumSVMConfig] = None,
        kernel_config: Optional[QuantumKernelConfig] = None,
    ) -> None:
        self.svm_config = svm_config or QuantumSVMConfig()
        self.kernel_config = kernel_config
        self._svc: Optional[SVC] = None
        self._kernel: Optional[QuantumFidelityKernel] = None
        self._is_fitted = False
        self._n_train: int = 0
        self._n_support_vectors: int = 0
        self._classes: Optional[np.ndarray] = None
        self._last_kernel_result: Optional[KernelMatrixResult] = None
        self._last_svm_fit_time: float = 0.0
        self._total_start_time: float = 0.0
        self._X_train: Optional[np.ndarray] = None   # retained for Mode A predict
        self._subsample_meta: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_svc(self) -> SVC:
        cfg = self.svm_config
        return SVC(
            kernel="precomputed",
            C=cfg.C,
            probability=cfg.probability,
            class_weight=cfg.class_weight,
            decision_function_shape=cfg.decision_function_shape,
            random_state=cfg.random_state,
        )

    @staticmethod
    def _coerce_array(X: Any, name: str) -> np.ndarray:
        try:
            import pandas as pd
            if isinstance(X, pd.DataFrame):
                return X.to_numpy(dtype=float)
        except ImportError:
            pass
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return arr

    @staticmethod
    def _coerce_labels(y: Any) -> np.ndarray:
        try:
            import pandas as pd
            if isinstance(y, pd.Series):
                return y.to_numpy()
        except ImportError:
            pass
        return np.asarray(y)

    def _validate_kernel_matrix(
        self,
        K: np.ndarray,
        expected_rows: int,
        expected_cols: int,
        name: str,
    ) -> None:
        """Raise ValueError for shape/finite/range issues before calling SVC."""
        if K.ndim != 2:
            raise ValueError(f"{name} must be 2-D, got shape {K.shape}.")
        if K.shape != (expected_rows, expected_cols):
            raise ValueError(
                f"{name} shape mismatch: expected ({expected_rows}, {expected_cols}), "
                f"got {K.shape}."
            )
        if not np.all(np.isfinite(K)):
            n_bad = int(np.sum(~np.isfinite(K)))
            raise ValueError(
                f"{name} contains {n_bad} non-finite values (NaN or Inf). "
                "Ensure the kernel is fitted and feature scaling is correct."
            )
        if K.min() < -1e-4 or K.max() > 1.0 + 1e-4:
            raise ValueError(
                f"{name} has values outside [0, 1]: "
                f"min={K.min():.6f}, max={K.max():.6f}. "
                "This may indicate incorrect feature scaling or kernel configuration."
            )

    # ------------------------------------------------------------------
    # Mode A — internal kernel generation
    # ------------------------------------------------------------------

    def fit(
        self,
        X_train: Any,
        y_train: Any,
    ) -> "QuantumSVMClassifier":
        """
        Fit the Quantum Kernel SVM using internally generated kernel matrices.

        Steps:
          1. Fit QuantumFidelityKernel on X_train (leakage-safe).
          2. Generate K_train_train via generate_kernel_matrices.
          3. Fit SVC(kernel="precomputed") on K_train_train.

        Args:
            X_train: Training features (n_train, n_features).
            y_train: Training labels (n_train,).

        Returns:
            self (for chaining).

        Raises:
            ValueError: If kernel_config is not provided, or inputs are invalid.
        """
        if self.kernel_config is None:
            raise ValueError(
                "kernel_config must be provided for internal kernel generation (Mode A). "
                "Supply a QuantumKernelConfig or use fit_precomputed() for Mode B."
            )

        self._total_start_time = time.perf_counter()

        X_arr = self._coerce_array(X_train, "X_train")
        y_arr = self._coerce_labels(y_train)

        if X_arr.shape[0] == 0:
            raise ValueError("X_train must not be empty.")
        if len(y_arr) != X_arr.shape[0]:
            raise ValueError(
                f"X_train has {X_arr.shape[0]} samples but y_train has {len(y_arr)} labels."
            )

        # Apply sample cap & subsampling via resource_config
        rc = self.svm_config.resource_config
        from backend.quantum.kernel_cache import apply_training_sample_cap, KernelMatrixCache

        X_train_sub, y_train_sub, subsample_meta = apply_training_sample_cap(
            X_arr, y_arr, rc
        )
        self._subsample_meta = subsample_meta
        n_train = X_train_sub.shape[0]

        # Build and fit quantum kernel on X_train_sub ONLY (leakage-safe)
        self._kernel = QuantumFidelityKernel(self.kernel_config)
        self._kernel.fit(X_train_sub)

        # Cache instance
        cache_inst = (
            KernelMatrixCache(cache_dir=rc.cache_dir, enabled=rc.enable_cache)
            if rc and rc.enable_cache
            else None
        )

        # Generate training Gram matrix (test matrix not needed at fit time)
        km_result = generate_kernel_matrices(
            X_train_sub, X_train_sub,
            self._kernel,
            train_sample_cap=rc.train_sample_cap if rc else self.svm_config.train_sample_cap,
            resource_config=rc,
            cache=cache_inst,
            y_train=y_train_sub,
        )
        K_train = km_result.K_train_train

        # Validate before fitting SVC
        self._validate_kernel_matrix(K_train, n_train, n_train, "K_train_train")

        # Fit SVC on subsampled y_train_sub
        self._svc = self._build_svc()
        t_fit = time.perf_counter()
        self._svc.fit(K_train, y_train_sub)
        self._last_svm_fit_time = time.perf_counter() - t_fit

        self._is_fitted = True
        self._n_train = n_train
        self._classes = self._svc.classes_
        # For kernel="precomputed", svc.support_vectors_ is shape (0, 0) in scikit-learn;
        # support_ contains the indices of support vectors.
        self._n_support_vectors = (
            int(len(self._svc.support_))
            if hasattr(self._svc, "support_") and self._svc.support_ is not None
            else int(np.sum(self._svc.n_support_))
        )
        self._last_kernel_result = km_result
        self._X_train = X_train_sub.copy()

        return self

    def predict(
        self,
        X_test: Any,
        y_test: Optional[Any] = None,
        eval_config: Optional[EvaluationConfig] = None,
    ) -> QuantumSVMResult:
        """
        Generate test kernel matrix and predict class labels (Mode A).

        Args:
            X_test: Test features (n_test, n_features).
            y_test: Optional ground-truth labels for metric evaluation.
            eval_config: Optional EvaluationConfig for metrics computation.

        Returns:
            QuantumSVMResult with predictions, evaluation metrics, and timings.
        """
        if not self._is_fitted or self._svc is None or self._kernel is None:
            raise NotFittedError(
                "Call fit() before predict(). "
                "QuantumSVMClassifier (Mode A) requires a fitted kernel."
            )

        X_arr = self._coerce_array(X_test, "X_test")
        if X_arr.shape[0] == 0:
            raise ValueError("X_test must not be empty.")

        rc = self.svm_config.resource_config
        from backend.quantum.kernel_cache import KernelMatrixCache
        cache_inst = (
            KernelMatrixCache(cache_dir=rc.cache_dir, enabled=rc.enable_cache)
            if rc and rc.enable_cache
            else None
        )

        # Generate K_test_train using the fitted kernel against the selected training set
        km_test = generate_kernel_matrices(
            self._X_train, X_arr,
            self._kernel,
            train_sample_cap=rc.train_sample_cap if rc else self.svm_config.train_sample_cap,
            resource_config=rc,
            cache=cache_inst,
        )
        K_test = km_test.K_test_train

        return self._predict_from_kernel(
            K_test=K_test,
            y_test=y_test,
            kernel_result=km_test,
            eval_config=eval_config,
        )

    # ------------------------------------------------------------------
    # Mode B — precomputed matrices
    # ------------------------------------------------------------------

    def fit_precomputed(
        self,
        K_train_train: np.ndarray,
        y_train: Any,
    ) -> "QuantumSVMClassifier":
        """
        Fit SVM from a caller-supplied precomputed training Gram matrix.

        Args:
            K_train_train: Square training kernel matrix (n_train, n_train).
            y_train: Training labels (n_train,).

        Returns:
            self.
        """
        self._total_start_time = time.perf_counter()

        y_arr = self._coerce_labels(y_train)
        n_train = len(y_arr)

        if K_train_train.ndim != 2:
            raise ValueError(
                f"K_train_train must be 2-D, got shape {K_train_train.shape}."
            )
        if K_train_train.shape[0] == 0 or n_train == 0:
            raise ValueError("K_train_train and y_train must not be empty.")
        if K_train_train.shape != (n_train, n_train):
            raise ValueError(
                f"K_train_train shape mismatch: expected ({n_train}, {n_train}), "
                f"got {K_train_train.shape}. The training Gram matrix must be square."
            )

        self._validate_kernel_matrix(K_train_train, n_train, n_train, "K_train_train")

        self._svc = self._build_svc()
        t_fit = time.perf_counter()
        self._svc.fit(K_train_train, y_arr)
        self._last_svm_fit_time = time.perf_counter() - t_fit

        self._is_fitted = True
        self._n_train = n_train
        self._classes = self._svc.classes_
        # For kernel="precomputed", svc.support_vectors_ is shape (0, 0) in scikit-learn;
        # support_ contains the indices of support vectors.
        self._n_support_vectors = (
            int(len(self._svc.support_))
            if hasattr(self._svc, "support_") and self._svc.support_ is not None
            else int(np.sum(self._svc.n_support_))
        )
        self._last_kernel_result = None
        self._X_train = None
        self._kernel = None

        return self

    def predict_precomputed(
        self,
        K_test_train: np.ndarray,
        y_test: Optional[Any] = None,
        kernel_result: Optional[KernelMatrixResult] = None,
        eval_config: Optional[EvaluationConfig] = None,
    ) -> QuantumSVMResult:
        """
        Predict from a caller-supplied precomputed test kernel matrix.

        Args:
            K_test_train: Test-vs-train kernel matrix (n_test, n_train).
            y_test: Optional ground truth for metric evaluation.
            kernel_result: Optional KernelMatrixResult for timing metadata.
            eval_config: Optional EvaluationConfig for metrics.

        Returns:
            QuantumSVMResult.
        """
        if not self._is_fitted or self._svc is None:
            raise NotFittedError("Call fit_precomputed() before predict_precomputed().")

        if K_test_train.ndim != 2 or K_test_train.shape[0] == 0:
            raise ValueError(
                f"K_test_train must be a non-empty 2-D matrix, got shape {K_test_train.shape}."
            )
        n_test, n_train_cols = K_test_train.shape
        if n_train_cols != self._n_train:
            raise ValueError(
                f"K_test_train columns ({n_train_cols}) != n_train ({self._n_train}). "
                "K_test_train must have shape (n_test, n_train)."
            )
        self._validate_kernel_matrix(
            K_test_train, n_test, self._n_train, "K_test_train"
        )

        return self._predict_from_kernel(
            K_test=K_test_train,
            y_test=y_test,
            kernel_result=kernel_result,
            eval_config=eval_config,
        )

    # ------------------------------------------------------------------
    # Shared prediction path
    # ------------------------------------------------------------------

    def _predict_from_kernel(
        self,
        K_test: np.ndarray,
        y_test: Optional[Any],
        kernel_result: Optional[KernelMatrixResult],
        eval_config: Optional[EvaluationConfig],
    ) -> QuantumSVMResult:
        """Core prediction + evaluation logic, shared by both modes."""
        n_test = K_test.shape[0]

        # Predict
        t_pred = time.perf_counter()
        y_pred = self._svc.predict(K_test)
        predict_time = time.perf_counter() - t_pred

        # Probabilities (optional)
        y_proba: Optional[np.ndarray] = None
        y_score: Optional[np.ndarray] = None
        warnings_list: List[str] = []

        if self.svm_config.probability:
            try:
                y_proba = self._svc.predict_proba(K_test)
            except Exception as e:
                warnings_list.append(
                    f"predict_proba failed: {e}. ROC-AUC via probabilities unavailable."
                )
        else:
            # decision_function for binary ROC-AUC
            try:
                y_score = self._svc.decision_function(K_test)
            except Exception as e:
                warnings_list.append(f"decision_function failed: {e}.")

        active_kernel_res = kernel_result if kernel_result else self._last_kernel_result
        kernel_time = (
            float(active_kernel_res.total_matrix_time)
            if active_kernel_res and hasattr(active_kernel_res, "total_matrix_time")
            else 0.0
        )
        classifier_time = time.perf_counter() - self._total_start_time

        # Ensure total experiment time includes kernel construction when available.
        # In Mode B (precomputed matrices), classifier_time only measures SVC fit + predict.
        # Adding kernel_time ensures total_time reflects the complete experiment.
        if self._X_train is None and kernel_time > 0:
            total_time = kernel_time + classifier_time
        else:
            total_time = max(classifier_time, kernel_time + self._last_svm_fit_time + predict_time)

        # Evaluation
        if y_test is not None:
            y_true_arr = self._coerce_labels(y_test)
            classes_list = [
                int(c) if isinstance(c, (int, np.integer)) else c
                for c in self._classes
            ]

            # For binary: pass decision scores; for multiclass: pass probabilities
            n_classes = len(classes_list)
            if n_classes == 2:
                # Use decision_function scores for binary ROC-AUC
                eval_y_proba = y_proba  # may be None
                eval_y_score = y_score  # 1-D decision scores
            else:
                eval_y_proba = y_proba  # may be None
                eval_y_score = None
                if y_proba is None:
                    warnings_list.append(
                        "Multiclass ROC-AUC requires probability=True. "
                        "Set probability=True in QuantumSVMConfig for ROC-AUC."
                    )

            eval_result = evaluate_predictions(
                y_true=y_true_arr,
                y_pred=y_pred,
                y_proba=eval_y_proba,
                class_labels=classes_list,
                config=eval_config,
                y_score=eval_y_score,
            )
        else:
            # No ground truth — return empty eval with correct class list
            from backend.evaluation.schemas import EvaluationMetricsResult, ConfusionMatrixData
            classes_list = [
                int(c) if isinstance(c, (int, np.integer)) else c
                for c in self._classes
            ]
            n_cls = len(classes_list)
            eval_result = EvaluationMetricsResult(
                accuracy=None,
                precision_macro=None, precision_weighted=None,
                precision_positive=None, precision_per_class={},
                recall_macro=None, recall_weighted=None,
                recall_positive=None, recall_per_class={},
                f1_macro=None, f1_weighted=None,
                f1_positive=None, f1_per_class={},
                balanced_accuracy=None,
                roc_auc=None, roc_auc_ovr_macro=None, roc_auc_ovr_weighted=None,
                roc_auc_per_class={},
                confusion_matrix=[[0] * n_cls for _ in range(n_cls)],
                class_labels=classes_list,
                sample_count=n_test,
                task_type="unknown",
                warnings=["y_test not provided; no metrics computed."],
            )

        return QuantumSVMResult(
            experiment_id=str(uuid.uuid4()),
            timestamp=datetime.now(timezone.utc).isoformat(),
            svm_config=self.svm_config,
            kernel_config=self.kernel_config,
            evaluation=eval_result,
            y_pred=y_pred,
            classes=list(self._classes),
            kernel_matrix_result=kernel_result if kernel_result else self._last_kernel_result,
            svm_fit_time_seconds=self._last_svm_fit_time,
            predict_time_seconds=predict_time,
            total_time_seconds=total_time,
            n_train=self._n_train,
            n_test=n_test,
            n_qubits=self.kernel_config.n_qubits if self.kernel_config else 0,
            support_vectors_count=self._n_support_vectors,
            matrix_source="generated" if self._X_train is not None else "precomputed",
            simulator_disclaimer=SIMULATOR_DISCLAIMER,
            warnings=warnings_list,
            metadata={
                "kernel_fitted": self._kernel is not None,
                "probability_enabled": self.svm_config.probability,
                "original_train_samples": (self._subsample_meta or {}).get("original_train_samples", self._n_train),
                "actual_train_samples": (self._subsample_meta or {}).get("actual_train_samples", self._n_train),
                "train_sample_cap": (self._subsample_meta or {}).get("train_sample_cap", self.svm_config.train_sample_cap),
                "subsampling_applied": (self._subsample_meta or {}).get("subsampling_applied", False),
                "subsampling_seed": (self._subsample_meta or {}).get("subsampling_seed", self.svm_config.random_state),
                "selected_train_indices": (self._subsample_meta or {}).get("selected_train_indices"),
                "original_class_distribution": (self._subsample_meta or {}).get("original_class_distribution"),
                "selected_class_distribution": (self._subsample_meta or {}).get("selected_class_distribution"),
                "overflow_strategy": getattr(self.svm_config, "overflow_strategy", "error"),
                "cache_enabled": getattr(self.svm_config.resource_config, "enable_cache", False) if self.svm_config.resource_config else False,
                "cache_hit": getattr(kernel_result if kernel_result else self._last_kernel_result, "execution_metadata", {}).get("cache_hit", False),
                "cache_key": getattr(kernel_result if kernel_result else self._last_kernel_result, "execution_metadata", {}).get("cache_key"),
                "cache_load_seconds": getattr(kernel_result if kernel_result else self._last_kernel_result, "execution_metadata", {}).get("cache_load_seconds", 0.0),
                "kernel_construction_seconds": getattr(kernel_result if kernel_result else self._last_kernel_result, "total_matrix_time", 0.0),
                "estimated_matrix_memory_bytes": 8 * (self._n_train**2 + n_test * self._n_train),
                "runtime_warning": None,
                "memory_warning": getattr(kernel_result if kernel_result else self._last_kernel_result, "execution_metadata", {}).get("memory_warning"),
            },
        )

    # ------------------------------------------------------------------
    # Convenience wrappers
    # ------------------------------------------------------------------

    def predict_proba_matrix(self, K_test_train: np.ndarray) -> np.ndarray:
        """
        Return class probability estimates from a precomputed kernel matrix.

        Requires probability=True in QuantumSVMConfig.

        Args:
            K_test_train: Test-vs-train kernel matrix (n_test, n_train).

        Returns:
            Probability array (n_test, n_classes), columns follow classes_ order.

        Raises:
            AttributeError: If probability=False.
            NotFittedError: If not fitted.
        """
        if not self.svm_config.probability:
            raise AttributeError(
                "predict_proba_matrix requires probability=True. "
                "Re-initialise QuantumSVMConfig with probability=True."
            )
        if not self._is_fitted or self._svc is None:
            raise NotFittedError("Call fit() or fit_precomputed() first.")
        return self._svc.predict_proba(K_test_train)

    def decision_function_matrix(self, K_test_train: np.ndarray) -> np.ndarray:
        """
        Compute decision function values from a precomputed kernel matrix.

        Returns signed distances to separating hyperplane.
        Binary: 1-D (n_test,); Multiclass: 2-D (n_test, n_classes).

        Args:
            K_test_train: Test-vs-train kernel matrix (n_test, n_train).

        Raises:
            NotFittedError: If not fitted.
        """
        if not self._is_fitted or self._svc is None:
            raise NotFittedError("Call fit() or fit_precomputed() first.")
        return self._svc.decision_function(K_test_train)

    @property
    def classes_(self) -> Optional[np.ndarray]:
        """Ordered class labels seen during training, or None if not fitted."""
        return self._classes

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def support_vectors_count_(self) -> int:
        return self._n_support_vectors

    def to_dict(self) -> Dict[str, Any]:
        """Return JSON-serialisable configuration and state summary."""
        return {
            "model_name": "quantum_kernel_svm",
            "model_family": "quantum",
            "is_fitted": self._is_fitted,
            "svm_config": self.svm_config.to_dict(),
            "kernel_config": (
                self.kernel_config.to_dict() if self.kernel_config else None
            ),
            "n_train": self._n_train,
            "n_qubits": (
                self.kernel_config.n_qubits if self.kernel_config else None
            ),
            "support_vectors_count": self._n_support_vectors,
            "classes": (
                [
                    int(c) if isinstance(c, (int, np.integer)) else str(c)
                    for c in self._classes
                ]
                if self._classes is not None
                else None
            ),
            "simulator_disclaimer": SIMULATOR_DISCLAIMER,
        }
