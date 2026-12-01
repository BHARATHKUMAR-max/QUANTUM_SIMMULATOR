"""Sequential Background Experiment Execution Manager for QML Benchmark Studio.

Orchestrates asynchronous experiment queuing, single-worker sequential execution,
thread-safe state tracking, cooperative cancellation, progress telemetry,
and immutable configuration snapshotting.
"""

from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import json
import logging
import platform
import queue
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import uuid

import numpy as np
import pandas as pd
import sklearn
from fastapi import HTTPException, status

from backend.api.dataset_manager import get_dataset_manager
from backend.api.schemas.experiment import (
    ExperimentCancellationResponse,
    ExperimentConfigSnapshotResponse,
    ExperimentErrorResponse,
    ExperimentProgressResponse,
    ExperimentResultResponse,
    ExperimentState,
    ExperimentStatusResponse,
    ExperimentSubmissionRequest,
    ExperimentSubmissionResponse,
)
from backend.classical.model_registry import create_model, validate_model_config
from backend.data.comparison_modes import prepare_comparison_mode
from backend.data.feature_selection import fit_selector, transform_with_selector
from backend.data.preprocessing import fit_preprocessor, transform_with_preprocessor
from backend.data.schemas import (
    ComparisonModeConfig,
    DatasetBundle,
    FeatureSelectionConfig,
    PreprocessingConfig,
    TrainTestSplitResult,
)
from backend.data.splitting import create_train_test_split
from backend.evaluation.metrics import evaluate_predictions
from backend.training.aggregation import TRACKED_METRICS, compute_aggregates
from backend.training.repeated_runs import (
    DEFAULT_SEEDS,
    _execute_single_run,
    generate_repeated_splits,
)
from backend.training.schemas import RepeatedExperimentResult, RepeatedRunResult
from backend.storage.experiment_repository import (
    ExperimentRepository,
    experiment_repository,
    get_experiment_repository,
)

logger = logging.getLogger("qml_benchmark_api.experiments")


def compute_dataset_fingerprint(managed_dataset: Any) -> str:
    """Compute deterministic SHA-256 fingerprint for dataset content."""
    try:
        if hasattr(managed_dataset, "file_path") and managed_dataset.file_path and Path(managed_dataset.file_path).exists():
            hasher = hashlib.sha256()
            with open(managed_dataset.file_path, "rb") as f:
                for chunk in iter(lambda: f.read(65536), b""):
                    hasher.update(chunk)
            if hasattr(managed_dataset, "selected_target") and managed_dataset.selected_target:
                hasher.update(str(managed_dataset.selected_target).encode("utf-8"))
            return hasher.hexdigest()

        name = getattr(managed_dataset, "name", "dataset")
        rows = getattr(managed_dataset, "row_count", 0)
        cols = getattr(managed_dataset, "column_count", 0)
        target = getattr(managed_dataset, "selected_target", "") or ""
        col_names = sorted(getattr(managed_dataset, "column_names", []))
        content = f"{name}:{rows}:{cols}:{target}:{','.join(col_names)}"
        return hashlib.sha256(content.encode("utf-8")).hexdigest()
    except Exception:
        return hashlib.sha256(str(getattr(managed_dataset, "name", "dataset")).encode("utf-8")).hexdigest()


def get_installed_pennylane_version() -> str:
    """Return runtime PennyLane version, or 'unknown' if not installed."""
    try:
        import pennylane as qml
        return qml.__version__
    except ImportError:
        return "unknown"


def get_provenance_metadata() -> Dict[str, str]:
    """Capture runtime package versions and hardware platform provenance."""
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "pennylane_version": get_installed_pennylane_version(),
        "api_version": "1.0.0",
    }


class ManagedExperiment:
    """Thread-safe container encapsulating a single experiment's lifecycle, state, and results."""

    def __init__(
        self,
        experiment_id: str,
        name: str,
        description: str,
        dataset_id: str,
        raw_config: Dict[str, Any],
        config_fingerprint: str,
        dataset_metadata: Dict[str, Any],
        models_total: int,
        repository: Optional[ExperimentRepository] = None,
        dataset_fingerprint: Optional[str] = None,
    ) -> None:
        self.experiment_id: str = experiment_id
        self.name: str = name
        self.description: str = description
        self.dataset_id: str = dataset_id
        self.raw_config: Dict[str, Any] = copy.deepcopy(raw_config)
        self.config_fingerprint: str = config_fingerprint
        self.dataset_metadata: Dict[str, Any] = copy.deepcopy(dataset_metadata)
        self.environment_provenance: Dict[str, str] = get_provenance_metadata()
        self.repository: Optional[ExperimentRepository] = repository
        self.dataset_fingerprint: Optional[str] = dataset_fingerprint

        now_iso = datetime.now(timezone.utc).isoformat()
        self.submitted_at: str = now_iso
        self.started_at: Optional[str] = None
        self.updated_at: str = now_iso
        self.completed_at: Optional[str] = None

        self._state: ExperimentState = ExperimentState.PENDING
        self._progress: float = 0.0
        self.stage: Optional[str] = "pending"
        self.current_model: Optional[str] = None
        self.current_seed: Optional[int] = None
        self.models_completed: int = 0
        self.models_total: int = models_total
        self.message: Optional[str] = "Experiment queued for execution."

        # Cooperative cancellation
        self.cancellation_token: threading.Event = threading.Event()
        self.cancellation_requested: bool = False
        self.cancellation_reason: Optional[str] = None
        self.cancellation_timestamp: Optional[str] = None

        # Diagnostics and results
        self.error_details: Optional[ExperimentErrorResponse] = None
        self.run_results: Dict[str, List[RepeatedRunResult]] = {}
        self.results: Optional[Dict[str, Any]] = None

        self._lock: threading.Lock = threading.Lock()

    @property
    def state(self) -> ExperimentState:
        with self._lock:
            return self._state

    @property
    def progress(self) -> float:
        with self._lock:
            return self._progress

    def set_state(
        self,
        new_state: ExperimentState,
        stage: Optional[str] = None,
        progress: Optional[float] = None,
        message: Optional[str] = None,
    ) -> None:
        """Apply state transition with strict terminal state protection and monotonic progress."""
        with self._lock:
            # Check terminal states
            if self._state in (
                ExperimentState.COMPLETED,
                ExperimentState.FAILED,
                ExperimentState.CANCELLED,
            ):
                logger.warning(
                    "Rejecting state transition from terminal state '%s' to '%s' for experiment '%s'",
                    self._state.value,
                    new_state.value,
                    self.experiment_id,
                )
                return

            self._state = new_state
            self.updated_at = datetime.now(timezone.utc).isoformat()

            if stage is not None:
                self.stage = stage

            if progress is not None:
                # Monotonic progression enforcement
                self._progress = max(self._progress, min(100.0, float(progress)))

            if message is not None:
                self.message = message

            if new_state == ExperimentState.RUNNING and self.started_at is None:
                self.started_at = datetime.now(timezone.utc).isoformat()
            elif new_state in (
                ExperimentState.COMPLETED,
                ExperimentState.FAILED,
                ExperimentState.CANCELLED,
            ):
                self.completed_at = datetime.now(timezone.utc).isoformat()
                if new_state == ExperimentState.COMPLETED:
                    self._progress = 100.0

        if self.repository is not None:
            err_code = self.error_details.error_code if self.error_details else None
            err_dict = self.error_details.model_dump() if self.error_details else None
            try:
                self.repository.update_experiment_status(
                    self.experiment_id,
                    status=new_state.value,
                    stage=self.stage,
                    progress=self._progress,
                    message=self.message,
                    started_at=self.started_at,
                    completed_at=self.completed_at,
                    error_code=err_code,
                    error_details=err_dict,
                    cancellation_requested=self.cancellation_requested,
                    cancellation_reason=self.cancellation_reason,
                )
            except Exception as exc:
                logger.warning("Failed to persist status for %s: %s", self.experiment_id, exc)

    def update_progress(
        self,
        progress: float,
        stage: Optional[str] = None,
        current_model: Optional[str] = None,
        current_seed: Optional[int] = None,
        models_completed: Optional[int] = None,
        message: Optional[str] = None,
    ) -> None:
        """Update ongoing execution telemetry."""
        with self._lock:
            if self._state in (
                ExperimentState.COMPLETED,
                ExperimentState.FAILED,
                ExperimentState.CANCELLED,
            ):
                return

            self._progress = max(self._progress, min(100.0, float(progress)))
            self.updated_at = datetime.now(timezone.utc).isoformat()
            if stage is not None:
                self.stage = stage
            if current_model is not None:
                self.current_model = current_model
            if current_seed is not None:
                self.current_seed = current_seed
            if models_completed is not None:
                self.models_completed = models_completed
            if message is not None:
                self.message = message

        if self.repository is not None:
            try:
                self.repository.update_experiment_progress(
                    self.experiment_id,
                    progress=self._progress,
                    stage=self.stage,
                    current_model=self.current_model,
                    current_seed=self.current_seed,
                    models_completed=self.models_completed,
                    message=self.message,
                )
            except Exception as exc:
                logger.warning("Failed to persist progress for %s: %s", self.experiment_id, exc)

    def to_status_response(self) -> ExperimentStatusResponse:
        """Serialize thread-safe status response."""
        with self._lock:
            return ExperimentStatusResponse(
                experiment_id=self.experiment_id,
                current_status=self._state,
                status=self._state,
                progress_percentage=round(self._progress, 1),
                current_stage=self.stage,
                current_model=self.current_model,
                models_completed=self.models_completed,
                models_total=self.models_total,
                submitted_at=self.submitted_at,
                started_at=self.started_at,
                start_timestamp=self.started_at,
                updated_at=self.updated_at,
                completed_at=self.completed_at,
                completion_timestamp=self.completed_at,
                cancellation_requested=self.cancellation_requested,
                message=self.message,
                error_details=self.error_details,
            )

    def to_config_snapshot_response(self) -> ExperimentConfigSnapshotResponse:
        """Return immutable, isolated configuration snapshot."""
        with self._lock:
            return ExperimentConfigSnapshotResponse(
                experiment_id=self.experiment_id,
                config_fingerprint=self.config_fingerprint,
                submitted_at=self.submitted_at,
                configuration=copy.deepcopy(self.raw_config),
                dataset_metadata=copy.deepcopy(self.dataset_metadata),
                environment_provenance=copy.deepcopy(self.environment_provenance),
            )


class ExperimentManager:
    """Central singleton managing sequential background execution of experiments."""

    def __init__(self, repository: Optional[ExperimentRepository] = None) -> None:
        self._experiments: Dict[str, ManagedExperiment] = {}
        self._registry_lock: threading.Lock = threading.Lock()
        self._queue: queue.Queue[str] = queue.Queue()
        self._shutdown_event: threading.Event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._is_running: bool = False
        self.repository: ExperimentRepository = repository or get_experiment_repository()

        try:
            self.repository.initialize_database()
            self.repository.recover_interrupted_experiments()
        except Exception as e:
            logger.warning("Repository initialization or recovery encountered error: %s", e)

    def start(self) -> None:
        """Start the single-worker background execution thread."""
        with self._registry_lock:
            if self._is_running and self._worker_thread and self._worker_thread.is_alive():
                return
            self._is_running = True
            self._shutdown_event.clear()
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                name="QMLExperimentWorker",
                daemon=True,
            )
            self._worker_thread.start()
            logger.info("ExperimentManager worker thread started.")

    def shutdown(self, timeout: float = 3.0) -> None:
        """Orderly shutdown of the background worker."""
        with self._registry_lock:
            if not self._is_running:
                return
            self._is_running = False
            self._shutdown_event.set()

        # Signal cancellation to all active experiments
        with self._registry_lock:
            for exp in self._experiments.values():
                if exp.state in (ExperimentState.PENDING, ExperimentState.RUNNING, ExperimentState.VALIDATING):
                    exp.cancellation_token.set()
                    exp.cancellation_requested = True

        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=timeout)
            logger.info("ExperimentManager worker thread stopped.")

    def reset(self, repository: Optional[ExperimentRepository] = None) -> None:
        """Reset internal queue and registry (used in test suites)."""
        self.shutdown(timeout=1.0)
        with self._registry_lock:
            self._experiments.clear()
            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
            if repository is not None:
                self.repository = repository
            else:
                self.repository = get_experiment_repository()
        try:
            self.repository.initialize_database()
        except Exception:
            pass
        self.start()

    def _reconstruct_managed_experiment(self, rec: Dict[str, Any]) -> ManagedExperiment:
        """Reconstruct a ManagedExperiment instance from a persistent database record."""
        raw_config = rec.get("config_snapshot") or {}
        exp = ManagedExperiment(
            experiment_id=rec["experiment_id"],
            name=rec["experiment_name"],
            description=rec.get("description") or "",
            dataset_id=rec["dataset_id"],
            raw_config=raw_config,
            config_fingerprint=rec["config_fingerprint"],
            dataset_metadata=rec.get("dataset_metadata") or {},
            models_total=rec.get("models_total", 0),
            repository=self.repository,
            dataset_fingerprint=rec.get("dataset_fingerprint"),
        )
        exp._state = ExperimentState.from_str(rec["status"])
        exp._progress = float(rec.get("progress_percentage", 0.0))
        exp.stage = rec.get("current_stage")
        exp.current_model = rec.get("current_model")
        exp.current_seed = rec.get("current_seed")
        exp.models_completed = rec.get("models_completed", 0)
        exp.message = rec.get("message")
        exp.submitted_at = rec.get("submitted_at") or exp.submitted_at
        exp.started_at = rec.get("started_at")
        exp.completed_at = rec.get("completed_at")
        exp.updated_at = rec.get("updated_at") or exp.updated_at
        exp.cancellation_requested = bool(rec.get("cancellation_requested", False))
        exp.cancellation_reason = rec.get("cancellation_reason")
        if rec.get("error_details"):
            try:
                exp.error_details = ExperimentErrorResponse(**rec["error_details"])
            except Exception:
                pass

        # Reconstruct results envelope if finished or has runs
        runs = self.repository.get_experiment_runs(rec["experiment_id"])
        aggregates = self.repository.get_experiment_aggregates(rec["experiment_id"])
        if runs or aggregates or rec["status"] in ("completed", "failed", "cancelled", "interrupted"):
            model_results: Dict[str, Any] = {}
            model_runs_map: Dict[str, List[Any]] = {}
            for r in runs:
                m_name = r["model_name"]
                model_runs_map.setdefault(m_name, []).append(r)

            agg_map = {a["model_name"]: a for a in aggregates}
            all_models = list(set(list(model_runs_map.keys()) + list(agg_map.keys())))

            for m in all_models:
                m_runs = model_runs_map.get(m, [])
                m_agg = agg_map.get(m, {})
                model_results[m] = {
                    "model_name": m,
                    "model_family": m_agg.get("model_family", "classical"),
                    "n_runs": m_agg.get("n_runs", len(m_runs)),
                    "aggregates": m_agg.get("metrics_aggregates", {}),
                    "runs": m_runs,
                }

            exp.results = {
                "experiment_id": rec["experiment_id"],
                "experiment_name": rec["experiment_name"],
                "dataset_id": rec["dataset_id"],
                "status": rec["status"],
                "models": all_models,
                "model_results": model_results,
                "summary": rec.get("summary_metrics") or {},
                "timings": {"total_pipeline_seconds": rec.get("total_execution_time")},
                "created_at": rec.get("submitted_at"),
                "completed_at": rec.get("completed_at"),
            }
        return exp

    def get_experiment(self, experiment_id: str) -> ManagedExperiment:
        """Retrieve managed experiment record from memory or persistent repository, or raise 404."""
        with self._registry_lock:
            if experiment_id in self._experiments:
                return self._experiments[experiment_id]

        if self.repository is not None:
            exp_rec = self.repository.get_experiment(experiment_id)
            if exp_rec:
                managed_exp = self._reconstruct_managed_experiment(exp_rec)
                with self._registry_lock:
                    self._experiments[experiment_id] = managed_exp
                return managed_exp

        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Experiment with ID '{experiment_id}' not found.",
        )

    def submit_experiment(self, request: ExperimentSubmissionRequest) -> ExperimentSubmissionResponse:
        """Validate submission, store immutable snapshot, queue for sequential execution, and return HTTP 202."""
        dataset_manager = get_dataset_manager()

        # 1. Confirm dataset ID exists
        try:
            managed_dataset = dataset_manager.get_dataset(request.dataset_id)
        except HTTPException:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Target dataset '{request.dataset_id}' not found in registry.",
            )

        # 2. Confirm dataset has a selected target (for uploaded datasets)
        if managed_dataset.source_type == "upload" and not managed_dataset.selected_target:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Target column must be designated for uploaded dataset '{request.dataset_id}' before running experiments.",
            )

        # 3. Model validation: at least one enabled
        enabled_classical = [m for m in request.classical_models if m.enabled]
        enabled_quantum = [m for m in request.quantum_models if m.enabled]
        total_enabled = len(enabled_classical) + len(enabled_quantum)
        if total_enabled == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="At least one classical or quantum model must be enabled in the experiment.",
            )

        # 4. Quantum validation guardrails (2 <= qubits <= 10, depth 1-4)
        for qm in enabled_quantum:
            if qm.n_qubits < 2:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid qubit count {qm.n_qubits}. Quantum circuits require at least 2 qubits for entanglement.",
                )
            if qm.n_qubits > 10:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Qubit count {qm.n_qubits} exceeds maximum simulator ceiling of 10 qubits.",
                )
            if qm.circuit_depth < 1 or qm.circuit_depth > 4:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Circuit depth {qm.circuit_depth} out of bounds. Must be between 1 and 4 layers.",
                )

        # 5. Resolve random seeds
        n_repeats = request.evaluation.n_runs or request.evaluation.n_seeds or 1
        if request.random_seeds:
            seeds = request.random_seeds
            if len(seeds) != n_repeats:
                seeds = (seeds * ((n_repeats // len(seeds)) + 1))[:n_repeats]
        else:
            seeds = DEFAULT_SEEDS[:n_repeats] if n_repeats <= len(DEFAULT_SEEDS) else [42 + i * 100 for i in range(n_repeats)]

        total_scheduled_tasks = total_enabled * len(seeds)

        # 6. Build immutable snapshot and compute SHA-256 fingerprint
        raw_config_dict = request.model_dump()
        canonical_json = json.dumps(raw_config_dict, sort_keys=True, default=str)
        config_fingerprint = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()

        # Extract safe dataset metadata
        dataset_meta = {
            "dataset_id": managed_dataset.dataset_id,
            "dataset_name": managed_dataset.name,
            "source_type": managed_dataset.source_type,
            "sample_count": managed_dataset.row_count,
            "feature_count": managed_dataset.column_count - 1 if managed_dataset.column_count > 0 else 0,
            "target_column": managed_dataset.selected_target or "target",
        }
        dataset_fingerprint = compute_dataset_fingerprint(managed_dataset)

        # 7. Generate Experiment UUID and register
        experiment_id = str(uuid.uuid4())
        now_iso = datetime.now(timezone.utc).isoformat()

        # Persist to SQLite BEFORE reporting successful acceptance
        if self.repository is not None:
            exp_db_record = {
                "experiment_id": experiment_id,
                "experiment_name": request.experiment_name,
                "description": request.description or "",
                "dataset_id": request.dataset_id,
                "dataset_fingerprint": dataset_fingerprint,
                "comparison_mode": request.comparison_mode,
                "preprocessing_config": raw_config_dict.get("preprocessing", {}),
                "classical_models_config": raw_config_dict.get("classical_models", []),
                "quantum_models_config": raw_config_dict.get("quantum_models", []),
                "evaluation_config": raw_config_dict.get("evaluation", {}),
                "config_snapshot": raw_config_dict,
                "config_fingerprint": config_fingerprint,
                "schema_version": "1.0.0",
                "python_version": sys.version.split()[0],
                "pennylane_version": get_installed_pennylane_version(),
                "scikit_learn_version": sklearn.__version__,
                "environment_provenance": get_provenance_metadata(),
                "dataset_metadata": dataset_meta,
                "random_seeds": seeds,
                "status": "pending",
                "progress_percentage": 0.0,
                "current_stage": "pending",
                "models_completed": 0,
                "models_total": total_scheduled_tasks,
                "message": "Experiment accepted and queued for sequential execution.",
                "submitted_at": now_iso,
                "updated_at": now_iso,
            }
            try:
                self.repository.save_experiment(exp_db_record)
            except Exception as exc:
                logger.exception("Failed to persist experiment %s to repository: %s", experiment_id, exc)
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Failed to persist experiment configuration to durable storage: {str(exc)}",
                )

        managed_exp = ManagedExperiment(
            experiment_id=experiment_id,
            name=request.experiment_name,
            description=request.description or "",
            dataset_id=request.dataset_id,
            raw_config=raw_config_dict,
            config_fingerprint=config_fingerprint,
            dataset_metadata=dataset_meta,
            models_total=total_scheduled_tasks,
            repository=self.repository,
            dataset_fingerprint=dataset_fingerprint,
        )

        with self._registry_lock:
            self._experiments[experiment_id] = managed_exp

        # 8. Enqueue for sequential execution
        self._queue.put(experiment_id)
        logger.info("Experiment '%s' (%s) enqueued.", request.experiment_name, experiment_id)

        # Ensure worker is alive if manager is running
        if self._is_running and (self._worker_thread is None or not self._worker_thread.is_alive()):
            self.start()

        return ExperimentSubmissionResponse(
            experiment_id=experiment_id,
            status=ExperimentState.PENDING,
            submitted_at=managed_exp.submitted_at,
            message="Experiment accepted and queued for sequential execution.",
            status_url=f"/api/v1/experiments/{experiment_id}/status",
        )

    def cancel_experiment(self, experiment_id: str, reason: str = "User requested cancellation") -> ExperimentCancellationResponse:
        """Request cooperative cancellation of a pending or running experiment."""
        managed_exp = self.get_experiment(experiment_id)
        current_state = managed_exp.state

        if current_state in (ExperimentState.COMPLETED, ExperimentState.FAILED, ExperimentState.CANCELLED):
            return ExperimentCancellationResponse(
                experiment_id=experiment_id,
                status=current_state,
                cancellation_requested=False,
                message=f"Experiment is already in terminal state '{current_state.value}'. Cannot be cancelled.",
                timestamp=datetime.now(timezone.utc).isoformat(),
            )

        now_iso = datetime.now(timezone.utc).isoformat()
        managed_exp.cancellation_requested = True
        managed_exp.cancellation_reason = reason
        managed_exp.cancellation_timestamp = now_iso
        managed_exp.cancellation_token.set()

        if current_state == ExperimentState.PENDING:
            # Safe immediate transition for pending experiments
            managed_exp.set_state(
                ExperimentState.CANCELLED,
                stage="cancelled",
                message=f"Experiment cancelled while queued: {reason}",
            )
            return ExperimentCancellationResponse(
                experiment_id=experiment_id,
                status=ExperimentState.CANCELLED,
                cancellation_requested=True,
                message=f"Experiment '{experiment_id}' successfully cancelled from queue.",
                timestamp=now_iso,
            )

        # Running or Validating
        return ExperimentCancellationResponse(
            experiment_id=experiment_id,
            status=current_state,
            cancellation_requested=True,
            message=f"Cancellation requested for experiment '{experiment_id}'. Execution will halt at the next safe boundary.",
            timestamp=now_iso,
        )

    def _worker_loop(self) -> None:
        """Internal sequential execution loop processing one experiment at a time."""
        while not self._shutdown_event.is_set():
            try:
                experiment_id = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            try:
                managed_exp = self.get_experiment(experiment_id)
            except HTTPException:
                self._queue.task_done()
                continue

            # Check if cancelled before execution started
            if managed_exp.cancellation_requested or managed_exp.state == ExperimentState.CANCELLED:
                managed_exp.set_state(
                    ExperimentState.CANCELLED,
                    stage="cancelled",
                    message="Experiment cancelled before worker processing.",
                )
                self._queue.task_done()
                continue

            try:
                self._execute_experiment_pipeline(managed_exp)
            except Exception as e:
                logger.exception("Unexpected error executing experiment %s: %s", experiment_id, e)
                managed_exp.set_state(
                    ExperimentState.FAILED,
                    stage="execution_error",
                    message=f"Experiment failed with error: {str(e)}",
                )
                managed_exp.error_details = ExperimentErrorResponse(
                    error_code="EXPERIMENT_EXECUTION_FAILED",
                    error_message=str(e),
                    stage=managed_exp.stage,
                    exception_type=type(e).__name__,
                    has_partial_results=bool(managed_exp.run_results),
                )
            finally:
                self._queue.task_done()

    def _execute_experiment_pipeline(self, exp: ManagedExperiment) -> None:
        """Execute the end-to-end multi-model experiment pipeline with progress and cancellation checks."""
        exp_start = time.monotonic()

        # ---------------------------------------------------------------------
        # 1. Validation & Dataset Resolution
        # ---------------------------------------------------------------------
        exp.set_state(
            ExperimentState.VALIDATING,
            stage="validating",
            progress=5.0,
            message="Validating configuration and loading dataset bundle.",
        )
        if exp.cancellation_token.is_set():
            exp.set_state(ExperimentState.CANCELLED, stage="cancelled", message="Cancelled during validation.")
            return

        dataset_manager = get_dataset_manager()
        managed_dataset = dataset_manager.get_dataset(exp.dataset_id)

        # Resolve bundle
        if managed_dataset.cached_bundle is not None:
            bundle = managed_dataset.cached_bundle
        else:
            if managed_dataset.source_type == "builtin":
                from backend.data.dataset_loader import load_dataset
                bundle = load_dataset(managed_dataset.dataset_id)
            else:
                from backend.data.dataset_loader import load_csv_dataset
                assert managed_dataset.file_path is not None
                bundle = load_csv_dataset(
                    file_path=managed_dataset.file_path,
                    target_column=managed_dataset.selected_target or "target",
                    dataset_name=managed_dataset.name,
                )
            managed_dataset.cached_bundle = bundle

        if exp.cancellation_token.is_set():
            exp.set_state(ExperimentState.CANCELLED, stage="cancelled", message="Cancelled before split generation.")
            return

        # ---------------------------------------------------------------------
        # 2. Dataset Partitioning (Shared Splits for Fair Comparison)
        # ---------------------------------------------------------------------
        exp.set_state(
            ExperimentState.RUNNING,
            stage="dataset_preparation",
            progress=10.0,
            message="Generating stratified train/test partitions.",
        )

        eval_cfg = exp.raw_config.get("evaluation", {})
        n_repeats = eval_cfg.get("n_runs") or eval_cfg.get("n_seeds") or 1
        test_size = eval_cfg.get("test_size", 0.2)
        stratify = eval_cfg.get("stratify", True)

        raw_seeds = exp.raw_config.get("random_seeds")
        if raw_seeds:
            effective_seeds = raw_seeds
            if len(effective_seeds) != n_repeats:
                effective_seeds = (effective_seeds * ((n_repeats // len(effective_seeds)) + 1))[:n_repeats]
        else:
            effective_seeds = DEFAULT_SEEDS[:n_repeats] if n_repeats <= len(DEFAULT_SEEDS) else [42 + i * 100 for i in range(n_repeats)]

        splits = generate_repeated_splits(
            dataset_bundle=bundle,
            seeds=effective_seeds,
            test_size=test_size,
            stratify=stratify,
        )

        if exp.cancellation_token.is_set():
            exp.set_state(ExperimentState.CANCELLED, stage="cancelled", message="Cancelled after split generation.")
            return

        # ---------------------------------------------------------------------
        # 3. Preprocessing & Comparison Mode Config
        # ---------------------------------------------------------------------
        exp.update_progress(
            progress=15.0,
            stage="preprocessing",
            message="Initializing preprocessing and comparison mode configurations.",
        )

        prep_raw = exp.raw_config.get("preprocessing", {})
        scaling_val = prep_raw.get("scaling", "standard")
        if scaling_val == "identity":
            scaling_val = "none"
        imputation_val = prep_raw.get("imputation", "mean")
        if imputation_val not in ("mean", "median"):
            imputation_val = "mean"

        prep_cfg = PreprocessingConfig(
            numerical_scaling=scaling_val,
            numerical_imputation=imputation_val,
        )

        comp_mode_str = exp.raw_config.get("comparison_mode", "matched_reduced")
        target_qubits = None
        enabled_quantum_cfgs = [m for m in exp.raw_config.get("quantum_models", []) if m.get("enabled", True)]
        if enabled_quantum_cfgs:
            target_qubits = int(enabled_quantum_cfgs[0].get("n_qubits", 4))
        elif comp_mode_str == "quantum_limited":
            target_qubits = 4

        comp_cfg = ComparisonModeConfig(
            mode=comp_mode_str,
            qubit_count=target_qubits if comp_mode_str == "quantum_limited" else None,
        )

        # ---------------------------------------------------------------------
        # 4. Model Execution Loop
        # ---------------------------------------------------------------------
        enabled_classical = [m for m in exp.raw_config.get("classical_models", []) if m.get("enabled", True)]
        enabled_quantum = [m for m in exp.raw_config.get("quantum_models", []) if m.get("enabled", True)]

        total_tasks = (len(enabled_classical) + len(enabled_quantum)) * len(splits)
        exp.models_total = total_tasks
        exp.models_completed = 0

        model_results: Dict[str, Any] = {}
        all_runs_map: Dict[str, List[RepeatedRunResult]] = {}

        # 4A. Classical Models
        for cm in enabled_classical:
            model_name = cm.get("model_name", "dummy")
            model_params = cm.get("hyperparameters", {})
            all_runs_map[model_name] = []

            for run_idx, split in enumerate(splits):
                if exp.cancellation_token.is_set():
                    exp.set_state(
                        ExperimentState.CANCELLED,
                        stage="cancelled",
                        message=f"Execution halted at safe checkpoint before model '{model_name}' seed {split.random_state}.",
                    )
                    self._preserve_partial_results(exp, model_results, all_runs_map, exp_start)
                    return

                exp.update_progress(
                    progress=15.0 + (75.0 * (exp.models_completed / max(1, total_tasks))),
                    stage=f"training_{model_name}",
                    current_model=model_name,
                    current_seed=split.random_state,
                    models_completed=exp.models_completed,
                    message=f"Training {model_name} on seed {split.random_state} (Run {run_idx + 1}/{len(splits)}).",
                )

                try:
                    run_res = _execute_single_run(
                        split=split,
                        run_number=run_idx,
                        experiment_id=exp.experiment_id,
                        model_name=model_name,
                        model_config=model_params,
                        preprocessing_config=prep_cfg,
                        feature_selection_config=None,
                        comparison_mode_config=comp_cfg,
                        mode="fixed",
                    )
                except Exception as exc:
                    logger.warning("Classical model %s run %d failed: %s", model_name, run_idx, exc)
                    run_res = RepeatedRunResult(
                        experiment_id=exp.experiment_id,
                        run_number=run_idx,
                        random_state=split.random_state,
                        train_indices=list(split.train_indices),
                        test_indices=list(split.test_indices),
                        n_train=split.n_train,
                        n_test=split.n_test,
                        train_class_distribution={str(k): int(v) for k, v in split.train_class_distribution.items()},
                        test_class_distribution={str(k): int(v) for k, v in split.test_class_distribution.items()},
                        model_name=model_name,
                        model_config=model_params,
                        train_time_seconds=0.0,
                        inference_time_seconds=0.0,
                        preprocessing_time_seconds=0.0,
                        total_time_seconds=0.0,
                        failed=True,
                        error_message=str(exc),
                    )

                all_runs_map[model_name].append(run_res)
                exp.models_completed += 1

                # Persist single run record immediately
                if self.repository is not None:
                    status_val = "failed" if getattr(run_res, "failed", False) or getattr(run_res, "status", None) == "failed" else "completed"
                    train_sec = getattr(run_res, "train_time_seconds", getattr(run_res, "train_time", 0.0))
                    inf_sec = getattr(run_res, "inference_time_seconds", getattr(run_res, "inference_time", 0.0))
                    prep_sec = getattr(run_res, "preprocessing_time_seconds", getattr(run_res, "prep_time", 0.0))
                    tot_sec = getattr(run_res, "total_time_seconds", getattr(run_res, "total_time", 0.0))

                    try:
                        self.repository.save_experiment_run({
                            "experiment_id": exp.experiment_id,
                            "run_number": run_idx,
                            "model_name": model_name,
                            "model_family": "classical",
                            "seed": split.random_state,
                            "status": status_val,
                            "split_metadata": {
                                "random_state": split.random_state,
                                "n_train": len(split.X_train),
                                "n_test": len(split.X_test),
                            },
                            "metrics": {
                                "accuracy": run_res.accuracy,
                                "balanced_accuracy": getattr(run_res, "balanced_accuracy", None),
                                "precision_macro": run_res.precision_macro,
                                "recall_macro": run_res.recall_macro,
                                "f1_macro": run_res.f1_macro,
                                "f1_weighted": run_res.f1_weighted,
                                "roc_auc": run_res.roc_auc,
                            },
                            "confusion_matrix": run_res.confusion_matrix,
                            "timings": {
                                "training_seconds": train_sec,
                                "inference_seconds": inf_sec,
                                "preprocessing_seconds": prep_sec,
                                "total_seconds": tot_sec,
                            },
                            "error_details": {"error_message": run_res.error_message} if run_res.error_message else None,
                        })
                    except Exception as exc:
                        logger.warning("Failed to persist run for %s (%s): %s", exp.experiment_id, model_name, exc)

            # Aggregate classical model metrics
            agg = compute_aggregates(all_runs_map[model_name], model_name=model_name)
            model_results[model_name] = {
                "model_name": model_name,
                "model_family": "classical",
                "n_runs": len(all_runs_map[model_name]),
                "aggregates": {k: v.to_dict() for k, v in agg.items()} if agg else {},
                "runs": [r.to_dict() for r in all_runs_map[model_name]],
            }
            if self.repository is not None:
                successful_cnt = sum(1 for r in all_runs_map[model_name] if not getattr(r, "failed", False) and getattr(r, "status", "completed") != "failed")
                failed_cnt = len(all_runs_map[model_name]) - successful_cnt
                try:
                    self.repository.save_experiment_aggregate({
                        "experiment_id": exp.experiment_id,
                        "model_name": model_name,
                        "model_family": "classical",
                        "n_runs": len(all_runs_map[model_name]),
                        "successful_runs": successful_cnt,
                        "failed_runs": failed_cnt,
                        "metrics_aggregates": {k: v.to_dict() for k, v in agg.items()} if agg else {},
                        "aggregate_confusion_matrix": all_runs_map[model_name][0].confusion_matrix if all_runs_map[model_name] else None,
                        "aggregate_timings": {
                            "mean_train_time": agg.get("train_time", {}).to_dict().get("mean") if agg and "train_time" in agg else None,
                        },
                    })
                except Exception as exc:
                    logger.warning("Failed to persist classical aggregate for %s (%s): %s", exp.experiment_id, model_name, exc)

        # 4B. Quantum Models
        for qm in enabled_quantum:
            q_model_id = qm.get("model_id", "vqc")
            model_name = q_model_id
            all_runs_map[model_name] = []

            for run_idx, split in enumerate(splits):
                if exp.cancellation_token.is_set():
                    exp.set_state(
                        ExperimentState.CANCELLED,
                        stage="cancelled",
                        message=f"Execution halted at safe checkpoint before quantum model '{model_name}' seed {split.random_state}.",
                    )
                    self._preserve_partial_results(exp, model_results, all_runs_map, exp_start)
                    return

                exp.update_progress(
                    progress=15.0 + (75.0 * (exp.models_completed / max(1, total_tasks))),
                    stage=f"training_{model_name}",
                    current_model=model_name,
                    current_seed=split.random_state,
                    models_completed=exp.models_completed,
                    message=f"Training quantum {model_name} on seed {split.random_state} (Run {run_idx + 1}/{len(splits)}).",
                )

                q_run_res = self._execute_single_quantum_run(
                    split=split,
                    run_number=run_idx,
                    experiment_id=exp.experiment_id,
                    quantum_config=qm,
                    preprocessing_config=prep_cfg,
                    comparison_mode_config=comp_cfg,
                )
                all_runs_map[model_name].append(q_run_res)
                exp.models_completed += 1

                if self.repository is not None:
                    q_status_val = "failed" if getattr(q_run_res, "failed", False) or getattr(q_run_res, "status", None) == "failed" else "completed"
                    q_train_sec = getattr(q_run_res, "train_time_seconds", getattr(q_run_res, "train_time", 0.0))
                    q_inf_sec = getattr(q_run_res, "inference_time_seconds", getattr(q_run_res, "inference_time", 0.0))
                    q_prep_sec = getattr(q_run_res, "preprocessing_time_seconds", getattr(q_run_res, "prep_time", 0.0))
                    q_tot_sec = getattr(q_run_res, "total_time_seconds", getattr(q_run_res, "total_time", 0.0))

                    try:
                        self.repository.save_experiment_run({
                            "experiment_id": exp.experiment_id,
                            "run_number": run_idx,
                            "model_name": model_name,
                            "model_family": "quantum",
                            "seed": split.random_state,
                            "status": q_status_val,
                            "split_metadata": {
                                "random_state": split.random_state,
                                "n_train": len(split.X_train),
                                "n_test": len(split.X_test),
                            },
                            "metrics": {
                                "accuracy": q_run_res.accuracy,
                                "balanced_accuracy": getattr(q_run_res, "balanced_accuracy", None),
                                "precision_macro": q_run_res.precision_macro,
                                "recall_macro": q_run_res.recall_macro,
                                "f1_macro": q_run_res.f1_macro,
                                "f1_weighted": q_run_res.f1_weighted,
                                "roc_auc": q_run_res.roc_auc,
                            },
                            "confusion_matrix": q_run_res.confusion_matrix,
                            "timings": {
                                "training_seconds": q_train_sec,
                                "inference_seconds": q_inf_sec,
                                "preprocessing_seconds": q_prep_sec,
                                "total_seconds": q_tot_sec,
                            },
                            "quantum_metadata": {
                                "simulator_backend": "default.qubit",
                                "simulated_qubits": qm.get("n_qubits", 4),
                                "circuit_depth": qm.get("circuit_depth", 2),
                                "disclaimer": "PennyLane default.qubit is a classical quantum circuit simulator. Quantum circuits are simulated on classical computing hardware. Therefore, experimental results from this project cannot establish practical quantum computational speedup over classical hardware.",
                            },
                            "trainability_metadata": {
                                "qubit_count": qm.get("n_qubits", 4),
                                "circuit_depth": qm.get("circuit_depth", 2),
                                "entanglement": qm.get("entanglement", "linear"),
                            },
                            "error_details": {"error_message": q_run_res.error_message} if q_run_res.error_message else None,
                        })
                    except Exception as exc:
                        logger.warning("Failed to persist quantum run for %s (%s): %s", exp.experiment_id, model_name, exc)

            # Aggregate quantum model metrics
            q_metrics = list(TRACKED_METRICS) + (["kernel_matrix_time_seconds"] if model_name == "qksvm" else [])
            agg = compute_aggregates(all_runs_map[model_name], model_name=model_name, custom_metrics=q_metrics)
            model_results[model_name] = {
                "model_name": model_name,
                "model_family": "quantum",
                "n_runs": len(all_runs_map[model_name]),
                "aggregates": {k: v.to_dict() for k, v in agg.items()} if agg else {},
                "runs": [r.to_dict() for r in all_runs_map[model_name]],
            }
            if self.repository is not None:
                q_success_cnt = sum(1 for r in all_runs_map[model_name] if not getattr(r, "failed", False) and getattr(r, "status", "completed") != "failed")
                q_failed_cnt = len(all_runs_map[model_name]) - q_success_cnt
                try:
                    self.repository.save_experiment_aggregate({
                        "experiment_id": exp.experiment_id,
                        "model_name": model_name,
                        "model_family": "quantum",
                        "n_runs": len(all_runs_map[model_name]),
                        "successful_runs": q_success_cnt,
                        "failed_runs": q_failed_cnt,
                        "metrics_aggregates": {k: v.to_dict() for k, v in agg.items()} if agg else {},
                        "aggregate_confusion_matrix": all_runs_map[model_name][0].confusion_matrix if all_runs_map[model_name] else None,
                        "aggregate_timings": {
                            "mean_train_time": (
                                agg.get("train_time_seconds").to_dict().get("mean")
                                if agg and "train_time_seconds" in agg and agg.get("train_time_seconds")
                                else agg.get("train_time").to_dict().get("mean")
                                if agg and "train_time" in agg and agg.get("train_time")
                                else None
                            ),
                        },
                    })
                except Exception as exc:
                    logger.warning("Failed to persist quantum aggregate for %s (%s): %s", exp.experiment_id, model_name, exc)

        # ---------------------------------------------------------------------
        # 5. Result Aggregation & Persistence
        # ---------------------------------------------------------------------
        exp.update_progress(
            progress=95.0,
            stage="result_aggregation",
            message="Aggregating metrics across repetitions.",
        )

        total_duration = time.monotonic() - exp_start
        exp.run_results = all_runs_map

        summary_metrics: Dict[str, Any] = {}
        for m_name, m_res in model_results.items():
            aggs = m_res.get("aggregates", {})
            summary_metrics[m_name] = {
                "mean_accuracy": aggs.get("accuracy", {}).get("mean"),
                "std_accuracy": aggs.get("accuracy", {}).get("std"),
                "mean_f1_macro": aggs.get("f1_macro", {}).get("mean"),
                "mean_train_time": (
                    aggs.get("train_time_seconds", {}).get("mean")
                    if "train_time_seconds" in aggs
                    else aggs.get("train_time", {}).get("mean")
                ),
            }

        final_result = {
            "experiment_id": exp.experiment_id,
            "experiment_name": exp.name,
            "dataset_id": exp.dataset_id,
            "status": "completed",
            "models": list(model_results.keys()),
            "model_results": model_results,
            "summary": summary_metrics,
            "timings": {"total_pipeline_seconds": round(total_duration, 3)},
            "created_at": exp.submitted_at,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
        exp.results = final_result

        # Update persistent repository with final summary metrics and execution time
        if self.repository is not None:
            try:
                self.repository.update_experiment_status(
                    exp.experiment_id,
                    status="completed",
                    stage="completion",
                    progress=100.0,
                    total_execution_time=round(total_duration, 3),
                    summary_metrics=summary_metrics,
                )
            except Exception as exc:
                logger.warning("Failed to persist final experiment completion: %s", exc)

        # ---------------------------------------------------------------------
        # 6. Completion Transition
        # ---------------------------------------------------------------------
        exp.set_state(
            ExperimentState.COMPLETED,
            stage="completion",
            progress=100.0,
            message="Experiment completed successfully.",
        )
        logger.info("Experiment %s completed in %.2fs.", exp.experiment_id, total_duration)

    def _execute_single_quantum_run(
        self,
        split: TrainTestSplitResult,
        run_number: int,
        experiment_id: str,
        quantum_config: Dict[str, Any],
        preprocessing_config: PreprocessingConfig,
        comparison_mode_config: ComparisonModeConfig,
    ) -> RepeatedRunResult:
        """Execute a single quantum model (VQC or QKSVM) run with leakage-free feature scaling and reduction."""
        run_start = time.monotonic()
        model_id = quantum_config.get("model_id", "vqc")
        n_qubits = quantum_config.get("n_qubits", 4)

        try:
            # 1. Preprocessing
            prep_artifact = fit_preprocessor(split.X_train, config=preprocessing_config)
            X_train_proc = transform_with_preprocessor(prep_artifact, split.X_train)
            X_test_proc = transform_with_preprocessor(prep_artifact, split.X_test)

            # 2. Dimensionality reduction to match qubit count via PCA
            from backend.data.dimensionality_reduction import fit_pca, transform_with_pca
            from backend.data.schemas import PCAConfig
            pca_artifact = fit_pca(X_train_proc, PCAConfig(n_components=n_qubits))
            X_train_q = transform_with_pca(pca_artifact, X_train_proc)
            X_test_q = transform_with_pca(pca_artifact, X_test_proc)

            y_train = np.asarray(split.y_train)
            y_test = np.asarray(split.y_test)

            # 3. Model instantiation and training
            fit_start = time.monotonic()
            if model_id == "qksvm":
                from backend.quantum.quantum_svm import QuantumSVMClassifier, QuantumSVMConfig
                from backend.quantum.quantum_kernel import QuantumKernelConfig
                fmap = "zz" if str(quantum_config.get("feature_encoding", "angle")).lower() in ("zz", "zz_feature_map") else "z"
                k_cfg = QuantumKernelConfig(
                    n_qubits=n_qubits,
                    feature_map=fmap,
                    device_name=quantum_config.get("device_name", "default.qubit"),
                )
                s_cfg = QuantumSVMConfig(
                    C=float(quantum_config.get("regularization_c", 1.0)),
                    train_sample_cap=int(quantum_config.get("max_samples", 200)),
                    overflow_strategy="stratified_subsample",
                    random_state=split.random_state,
                )
                clf = QuantumSVMClassifier(svm_config=s_cfg, kernel_config=k_cfg)
                clf.fit(X_train_q, y_train)
            else:
                from backend.quantum.vqc_classifier import VQCClassifier
                from backend.quantum.vqc_trainer import VQCTrainingConfig
                clf = VQCClassifier(
                    n_qubits=n_qubits,
                    depth=int(quantum_config.get("circuit_depth", 2)),
                    entanglement=quantum_config.get("entanglement", "linear"),
                    rotation_gates=quantum_config.get("rotation_gates", "RX+RY+RZ"),
                    device_name=quantum_config.get("device_name", "default.qubit"),
                    seed=split.random_state,
                )
                clf.fit(
                    X_train_q,
                    y_train,
                    training_config=VQCTrainingConfig(
                        optimizer=quantum_config.get("optimizer", "adam"),
                        learning_rate=float(quantum_config.get("learning_rate", 0.05)),
                        epochs=min(int(quantum_config.get("epochs", 15)), 15),  # safe ceiling for API trials
                        random_state=split.random_state,
                    ),
                )
            train_time = time.monotonic() - fit_start

            # 4. Evaluation
            eval_start = time.monotonic()
            kernel_matrix_time = 0.0
            if model_id == "qksvm":
                pred_out = clf.predict(X_test_q, y_test)
                y_pred = pred_out.y_pred
                km = getattr(pred_out, "kernel_matrix_result", None) or getattr(clf, "_last_kernel_result", None)
                if km is not None:
                    kernel_matrix_time = float(getattr(km, "total_matrix_time", 0.0))
                if kernel_matrix_time <= 0.0:
                    kernel_matrix_time = train_time + inference_time
            else:
                y_pred = clf.predict(X_test_q)
            inference_time = time.monotonic() - eval_start

            y_proba = None
            if hasattr(clf, "predict_proba"):
                try:
                    y_proba = clf.predict_proba(X_test_q)
                except Exception:
                    y_proba = None

            eval_metrics = evaluate_predictions(
                y_true=y_test,
                y_pred=y_pred,
                y_proba=y_proba,
            )

            roc_auc_val: Optional[float] = None
            if eval_metrics.roc_auc is not None:
                if isinstance(eval_metrics.roc_auc, dict):
                    roc_auc_val = eval_metrics.roc_auc.get("value")
                else:
                    roc_auc_val = float(eval_metrics.roc_auc)

            metrics_payload = eval_metrics.to_experiment_metrics_dict() if hasattr(eval_metrics, "to_experiment_metrics_dict") else {}
            if kernel_matrix_time > 0:
                metrics_payload["kernel_matrix_time_seconds"] = kernel_matrix_time

            return RepeatedRunResult(
                experiment_id=experiment_id,
                run_number=run_number,
                random_state=split.random_state,
                train_indices=list(split.train_indices),
                test_indices=list(split.test_indices),
                n_train=split.n_train,
                n_test=split.n_test,
                train_class_distribution={str(k): int(v) for k, v in split.train_class_distribution.items()},
                test_class_distribution={str(k): int(v) for k, v in split.test_class_distribution.items()},
                model_name=model_id,
                model_config=quantum_config,
                accuracy=eval_metrics.accuracy,
                balanced_accuracy=eval_metrics.balanced_accuracy,
                precision_macro=eval_metrics.precision_macro,
                precision_weighted=eval_metrics.precision_weighted,
                recall_macro=eval_metrics.recall_macro,
                recall_weighted=eval_metrics.recall_weighted,
                f1_macro=eval_metrics.f1_macro,
                f1_weighted=eval_metrics.f1_weighted,
                roc_auc=roc_auc_val,
                confusion_matrix=eval_metrics.confusion_matrix,
                train_time_seconds=train_time,
                inference_time_seconds=inference_time,
                preprocessing_time_seconds=0.0,
                total_time_seconds=time.monotonic() - run_start,
                failed=False,
                metrics=metrics_payload,
            )
        except Exception as exc:
            logger.warning("Quantum model %s run %d failed: %s", model_id, run_number, exc)
            return RepeatedRunResult(
                experiment_id=experiment_id,
                run_number=run_number,
                random_state=split.random_state,
                train_indices=list(split.train_indices),
                test_indices=list(split.test_indices),
                n_train=split.n_train,
                n_test=split.n_test,
                train_class_distribution={str(k): int(v) for k, v in split.train_class_distribution.items()},
                test_class_distribution={str(k): int(v) for k, v in split.test_class_distribution.items()},
                model_name=model_id,
                model_config=quantum_config,
                train_time_seconds=0.0,
                inference_time_seconds=0.0,
                preprocessing_time_seconds=0.0,
                total_time_seconds=0.0,
                failed=True,
                error_message=str(exc),
            )

    def _preserve_partial_results(
        self,
        exp: ManagedExperiment,
        model_results: Dict[str, Any],
        all_runs_map: Dict[str, List[RepeatedRunResult]],
        exp_start: float,
    ) -> None:
        """Preserve any completed model runs when cancellation occurs."""
        exp.run_results = all_runs_map
        total_duration = time.monotonic() - exp_start
        exp.results = {
            "experiment_id": exp.experiment_id,
            "experiment_name": exp.name,
            "dataset_id": exp.dataset_id,
            "status": "cancelled",
            "models": list(model_results.keys()),
            "model_results": model_results,
            "summary": {"cancellation_reason": exp.cancellation_reason},
            "timings": {"elapsed_seconds": round(total_duration, 3)},
            "created_at": exp.submitted_at,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }

        if self.repository is not None:
            try:
                self.repository.update_experiment_status(
                    exp.experiment_id,
                    status="cancelled",
                    stage="cancelled",
                    total_execution_time=round(total_duration, 3),
                    cancellation_requested=True,
                    cancellation_reason=exp.cancellation_reason,
                    summary_metrics={"cancellation_reason": exp.cancellation_reason},
                )
            except Exception as exc:
                logger.warning("Failed to persist cancellation details: %s", exc)


# Global ExperimentManager singleton
experiment_manager = ExperimentManager()


def get_experiment_manager() -> ExperimentManager:
    """Retrieve global ExperimentManager singleton."""
    return experiment_manager


def reset_experiment_manager() -> ExperimentManager:
    """Reset the global ExperimentManager instance (used in testing)."""
    experiment_manager.reset()
    return experiment_manager
