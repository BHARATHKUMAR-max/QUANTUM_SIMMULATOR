"""Experiments API Router for QML Benchmark Studio.

Provides experiment configuration validation, asynchronous background submission,
real-time status polling, immutable configuration snapshots, and cooperative cancellation.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel, Field

from backend.api.experiment_manager import get_experiment_manager
from backend.api.schemas.datasets import DatasetSourceRequest
from backend.api.schemas.evaluation import EvaluationConfigRequest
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
    FullExperimentConfigRequest,
)
from backend.api.schemas.history import (
    ExperimentAggregateItemResponse,
    ExperimentDetailResponse,
    ExperimentEventItemResponse,
    ExperimentHistoryItem,
    ExperimentHistoryResponse,
    ExperimentRunItemResponse,
)
from backend.api.schemas.models import ClassicalModelItem
from backend.api.schemas.preprocessing import PreprocessingConfigRequest
from backend.api.schemas.quantum import QuantumConfigRequest

router = APIRouter(prefix="/experiments", tags=["Experiments"])


class ConfigValidationResponse(BaseModel):
    """Response returned upon validating an experiment configuration."""
    valid: bool
    experiment_name: str
    comparison_mode: str
    dataset_name: str
    models_configured: int
    classical_count: int
    quantum_count: int
    message: str


@router.post(
    "/validate-config",
    response_model=ConfigValidationResponse,
    summary="Validate Experiment Configuration",
    description="Validates a proposed experiment configuration against all domain rules and computational bounds.",
)
async def validate_experiment_config(config: ExperimentSubmissionRequest) -> ConfigValidationResponse:
    """Validate full configuration without triggering execution."""
    classical_count = sum(1 for m in config.classical_models if m.enabled)
    quantum_count = sum(1 for m in config.quantum_models if m.enabled)
    total_models = classical_count + quantum_count

    if total_models == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one classical or quantum model must be enabled in the experiment.",
        )

    # Validate quantum limits (2-10 qubits, depth 1-4)
    for qm in config.quantum_models:
        if qm.enabled:
            if qm.n_qubits < 2:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid qubit count {qm.n_qubits}. At least 2 qubits required.",
                )
            if qm.n_qubits > 10:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Qubit count {qm.n_qubits} exceeds maximum simulator ceiling of 10 qubits.",
                )
            if qm.circuit_depth < 1 or qm.circuit_depth > 4:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Circuit depth {qm.circuit_depth} out of bounds (must be 1-4).",
                )

    dataset_name = config.dataset_id or (config.dataset.dataset_name if config.dataset else "unknown")

    return ConfigValidationResponse(
        valid=True,
        experiment_name=config.experiment_name,
        comparison_mode=config.comparison_mode,
        dataset_name=dataset_name,
        models_configured=total_models,
        classical_count=classical_count,
        quantum_count=quantum_count,
        message="Configuration successfully validated. All parameters within supported bounds.",
    )


@router.post(
    "/run",
    response_model=ExperimentSubmissionResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit Experiment for Execution",
    description="Submits a validated experiment configuration for asynchronous background sequential execution.",
)
async def run_experiment(config: ExperimentSubmissionRequest) -> ExperimentSubmissionResponse:
    """Submit experiment configuration to background sequential worker."""
    experiment_manager = get_experiment_manager()
    return experiment_manager.submit_experiment(config)


@router.get(
    "/history",
    response_model=ExperimentHistoryResponse,
    summary="List Persistent Experiment History",
    description="Paginated, filterable history catalog of all submitted experiments across server sessions.",
)
async def list_experiment_history(
    page: int = Query(1, ge=1, description="Page index (1-based)"),
    page_size: int = Query(20, ge=1, le=100, description="Items per page"),
    status: Optional[str] = Query(None, description="Filter by experiment state (e.g., 'completed', 'failed')"),
    dataset_id: Optional[str] = Query(None, description="Filter by registered dataset ID"),
    model_type: Optional[str] = Query(None, description="Filter by configured model name (e.g., 'svm', 'vqc')"),
    created_after: Optional[str] = Query(None, description="Earliest ISO 8601 submission timestamp"),
    created_before: Optional[str] = Query(None, description="Latest ISO 8601 submission timestamp"),
    sort_by: str = Query("submitted_at", description="Sort field ('submitted_at', 'experiment_name', etc.)"),
    sort_order: str = Query("desc", description="'asc' or 'desc'"),
) -> ExperimentHistoryResponse:
    """Retrieve paginated experiment records from persistent SQLite repository."""
    experiment_manager = get_experiment_manager()
    records, total_count = experiment_manager.repository.list_experiments(
        page=page,
        page_size=page_size,
        status=status,
        dataset_id=dataset_id,
        model_type=model_type,
        created_after=created_after,
        created_before=created_before,
        sort_by=sort_by,
        sort_order=sort_order,
    )

    items: List[ExperimentHistoryItem] = []
    for r in records:
        # Extract model list
        models: List[str] = []
        for m in r.get("classical_models_config") or []:
            if isinstance(m, dict) and m.get("enabled", True):
                models.append(m.get("model_name", m.get("model_id", "classical")))
        for q in r.get("quantum_models_config") or []:
            if isinstance(q, dict) and q.get("enabled", True):
                models.append(q.get("model_id", "vqc"))

        items.append(
            ExperimentHistoryItem(
                experiment_id=r["experiment_id"],
                experiment_name=r["experiment_name"],
                name=r["experiment_name"],
                dataset_id=r["dataset_id"],
                dataset_fingerprint=r.get("dataset_fingerprint"),
                comparison_mode=r.get("comparison_mode", "matched_reduced"),
                status=ExperimentState.from_str(r["status"]),
                current_status=ExperimentState.from_str(r["status"]),
                progress_percentage=float(r.get("progress_percentage", 0.0)),
                progress_pct=float(r.get("progress_percentage", 0.0)),
                current_stage=r.get("current_stage"),
                current_model=r.get("current_model"),
                models_completed=int(r.get("models_completed", 0)),
                models_total=int(r.get("models_total", 0)),
                submitted_at=r["submitted_at"],
                started_at=r.get("started_at"),
                completed_at=r.get("completed_at"),
                total_execution_time=r.get("total_execution_time"),
                config_fingerprint=r["config_fingerprint"],
                fingerprint=r["config_fingerprint"],
                error_code=r.get("error_code"),
                models=models,
            )
        )

    total_pages = math.ceil(total_count / page_size) if total_count > 0 else 0
    return ExperimentHistoryResponse(
        items=items,
        total=total_count,
        total_count=total_count,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


@router.get(
    "/{experiment_id}",
    response_model=ExperimentDetailResponse,
    summary="Get Detailed Experiment Record",
    description="Retrieve comprehensive experiment record including configuration, status, and provenance.",
)
async def get_experiment_detail(experiment_id: str) -> ExperimentDetailResponse:
    """Retrieve full persistent experiment record."""
    experiment_manager = get_experiment_manager()
    managed_exp = experiment_manager.get_experiment(experiment_id)
    raw = managed_exp.raw_config
    return ExperimentDetailResponse(
        experiment_id=managed_exp.experiment_id,
        experiment_name=managed_exp.name,
        name=managed_exp.name,
        description=managed_exp.description,
        dataset_id=managed_exp.dataset_id,
        dataset_fingerprint=managed_exp.dataset_fingerprint,
        comparison_mode=raw.get("comparison_mode", "matched_reduced"),
        status=managed_exp.state,
        progress_percentage=managed_exp.progress,
        current_stage=managed_exp.stage,
        current_model=managed_exp.current_model,
        current_seed=managed_exp.current_seed,
        models_completed=managed_exp.models_completed,
        models_total=managed_exp.models_total,
        submitted_at=managed_exp.submitted_at,
        started_at=managed_exp.started_at,
        completed_at=managed_exp.completed_at,
        total_execution_time=managed_exp.results.get("timings", {}).get("total_pipeline_seconds") if managed_exp.results else None,
        config_fingerprint=managed_exp.config_fingerprint,
        configuration=raw,
        dataset_metadata=managed_exp.dataset_metadata,
        environment_provenance=managed_exp.environment_provenance,
        random_seeds=raw.get("random_seeds") or [],
        message=managed_exp.message,
        cancellation_requested=managed_exp.cancellation_requested,
        cancellation_reason=managed_exp.cancellation_reason,
        error_code=managed_exp.error_details.error_code if managed_exp.error_details else None,
        error_details=managed_exp.error_details,
        summary_metrics=managed_exp.results.get("summary") if managed_exp.results else None,
    )


@router.get(
    "/{experiment_id}/runs",
    response_model=List[ExperimentRunItemResponse],
    summary="Get Individual Model Runs",
    description="Retrieve individual model run repetitions evaluated in this experiment.",
)
async def get_experiment_runs(
    experiment_id: str,
    model_name: Optional[str] = Query(None, description="Optional filter by model identifier"),
) -> List[ExperimentRunItemResponse]:
    """Retrieve individual seed evaluation records for an experiment."""
    experiment_manager = get_experiment_manager()
    # Confirm experiment exists or raise 404
    experiment_manager.get_experiment(experiment_id)
    runs = experiment_manager.repository.get_experiment_runs(experiment_id, model_name=model_name)
    return [
        ExperimentRunItemResponse(
            run_id=r["run_id"],
            experiment_id=r["experiment_id"],
            run_number=r["run_number"],
            model_name=r["model_name"],
            model_family=r.get("model_family", "classical"),
            seed=r["seed"],
            status=r["status"],
            metrics=r.get("metrics") or {},
            confusion_matrix=r.get("confusion_matrix"),
            timings=r.get("timings") or {},
            quantum_metadata=r.get("quantum_metadata"),
            trainability_metadata=r.get("trainability_metadata"),
            error_details=r.get("error_details"),
            created_at=r["created_at"],
        )
        for r in runs
    ]


@router.get(
    "/{experiment_id}/aggregates",
    response_model=List[ExperimentAggregateItemResponse],
    summary="Get Experiment Aggregates",
    description="Retrieve statistical aggregate metrics computed across model repetitions.",
)
async def get_experiment_aggregates(experiment_id: str) -> List[ExperimentAggregateItemResponse]:
    """Retrieve persisted aggregate metrics across runs for an experiment."""
    experiment_manager = get_experiment_manager()
    # Confirm experiment exists or raise 404
    experiment_manager.get_experiment(experiment_id)
    aggs = experiment_manager.repository.get_experiment_aggregates(experiment_id)
    return [
        ExperimentAggregateItemResponse(
            aggregate_id=a["aggregate_id"],
            experiment_id=a["experiment_id"],
            model_name=a["model_name"],
            model_family=a.get("model_family", "classical"),
            n_runs=a["n_runs"],
            successful_runs=a["successful_runs"],
            failed_runs=a["failed_runs"],
            metrics_aggregates=a["metrics_aggregates"],
            aggregate_confusion_matrix=a.get("aggregate_confusion_matrix"),
            aggregate_timings=a.get("aggregate_timings"),
            metadata=a.get("metadata"),
            created_at=a["created_at"],
        )
        for a in aggs
    ]


@router.get(
    "/{experiment_id}/status",
    response_model=ExperimentStatusResponse,
    summary="Get Experiment Status",
    description="Poll real-time execution status and progress telemetry for an experiment.",
)
async def get_experiment_status(experiment_id: str) -> ExperimentStatusResponse:
    """Retrieve status, active stage, and completion progress for an experiment."""
    experiment_manager = get_experiment_manager()
    managed_exp = experiment_manager.get_experiment(experiment_id)
    return managed_exp.to_status_response()


@router.get(
    "/{experiment_id}/config",
    response_model=ExperimentConfigSnapshotResponse,
    summary="Get Immutable Experiment Configuration Snapshot",
    description="Retrieve deep-copied immutable configuration snapshot and SHA-256 fingerprint.",
)
async def get_experiment_config(experiment_id: str) -> ExperimentConfigSnapshotResponse:
    """Retrieve frozen submission snapshot and cryptographic fingerprint."""
    experiment_manager = get_experiment_manager()
    managed_exp = experiment_manager.get_experiment(experiment_id)
    return managed_exp.to_config_snapshot_response()


@router.post(
    "/{experiment_id}/cancel",
    response_model=ExperimentCancellationResponse,
    summary="Cancel Experiment Execution",
    description="Request safe cooperative cancellation of a queued or actively running experiment.",
)
async def cancel_experiment(experiment_id: str) -> ExperimentCancellationResponse:
    """Request cooperative cancellation at next safe execution checkpoint."""
    experiment_manager = get_experiment_manager()
    return experiment_manager.cancel_experiment(experiment_id)


@router.get(
    "/{experiment_id}/events",
    response_model=List[ExperimentEventItemResponse],
    summary="Get Experiment Lifecycle Events",
    description="Retrieve chronological execution lifecycle events for an experiment.",
)
async def get_experiment_events(experiment_id: str) -> List[ExperimentEventItemResponse]:
    """Retrieve persisted execution lifecycle events."""
    experiment_manager = get_experiment_manager()
    experiment_manager.get_experiment(experiment_id)
    events = experiment_manager.repository.get_experiment_events(experiment_id)
    return [
        ExperimentEventItemResponse(
            event_id=e["event_id"],
            experiment_id=e["experiment_id"],
            event_type=e["event_type"],
            stage=e.get("stage"),
            message=e.get("message") or "",
            details=e.get("details"),
            timestamp=e["timestamp"],
        )
        for e in events
    ]

