"""Results API Router for QML Benchmark Studio.

Provides retrieval of experiment evaluation metrics, confusion matrices, and comparisons.
"""

from __future__ import annotations

from typing import Any, Dict, Optional
from fastapi import APIRouter, HTTPException, status

from backend.api.experiment_manager import get_experiment_manager
from backend.api.schemas.evaluation import ConfusionMatrixResponse, EvaluationMetricsResponse
from backend.api.schemas.experiment import ExperimentResultResponse, ExperimentState

router = APIRouter(prefix="/results", tags=["Results & Metrics"])


@router.get(
    "/{experiment_id}",
    response_model=ExperimentResultResponse,
    summary="Get Experiment Results",
    description="Retrieve comprehensive results envelope for a completed or terminated experiment.",
)
async def get_experiment_results(experiment_id: str) -> ExperimentResultResponse:
    """Retrieve full results container for a finished experiment."""
    experiment_manager = get_experiment_manager()
    managed_exp = experiment_manager.get_experiment(experiment_id)

    if managed_exp.state in (ExperimentState.PENDING, ExperimentState.VALIDATING, ExperimentState.RUNNING):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Results not yet ready. Experiment '{experiment_id}' is currently in state '{managed_exp.state.value}'.",
        )

    if managed_exp.state == ExperimentState.FAILED and managed_exp.results is None:
        err_msg = (
            managed_exp.error_details.error_message
            if managed_exp.error_details
            else (managed_exp.message or "Unknown failure")
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Experiment '{experiment_id}' failed: {err_msg}",
        )

    if managed_exp.results is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No results available for experiment '{experiment_id}'.",
        )

    res = managed_exp.results
    return ExperimentResultResponse(
        experiment_id=res.get("experiment_id", experiment_id),
        experiment_name=res.get("experiment_name", managed_exp.name),
        dataset_id=res.get("dataset_id", managed_exp.dataset_id),
        status=managed_exp.state,
        models=res.get("models", []),
        model_results=res.get("model_results", {}),
        summary=res.get("summary"),
        timings=res.get("timings"),
        created_at=res.get("created_at", managed_exp.submitted_at),
        completed_at=res.get("completed_at", managed_exp.completed_at),
    )


@router.get(
    "/{experiment_id}/metrics",
    summary="Get Evaluation Metrics Summary",
    description="Retrieve standardized classification metrics (accuracy, F1, precision, recall) across models.",
)
async def get_evaluation_metrics(experiment_id: str) -> Dict[str, Any]:
    """Retrieve model metrics summary from completed experiment."""
    experiment_manager = get_experiment_manager()
    managed_exp = experiment_manager.get_experiment(experiment_id)

    if managed_exp.state in (ExperimentState.PENDING, ExperimentState.VALIDATING, ExperimentState.RUNNING):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Metrics not yet ready. Experiment '{experiment_id}' is currently in state '{managed_exp.state.value}'.",
        )

    if managed_exp.results is None or not managed_exp.results.get("summary"):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No metrics summary found for experiment '{experiment_id}'.",
        )

    metrics_dict = {
        m: data.get("aggregates", {})
        for m, data in managed_exp.results.get("model_results", {}).items()
    }
    return {
        "experiment_id": experiment_id,
        "status": managed_exp.state.value,
        "summary": managed_exp.results.get("summary", {}),
        "model_results": metrics_dict,
        "metrics": metrics_dict,
    }


@router.get(
    "/{experiment_id}/confusion-matrix",
    summary="Get Confusion Matrix",
    description="Retrieve preserved confusion matrices for models in a completed experiment.",
)
async def get_confusion_matrix(experiment_id: str) -> Dict[str, Any]:
    """Retrieve confusion matrices for models in completed experiment."""
    experiment_manager = get_experiment_manager()
    managed_exp = experiment_manager.get_experiment(experiment_id)

    if managed_exp.state in (ExperimentState.PENDING, ExperimentState.VALIDATING, ExperimentState.RUNNING):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Confusion matrices not yet ready. Experiment '{experiment_id}' is currently in state '{managed_exp.state.value}'.",
        )

    if managed_exp.results is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No results found for experiment '{experiment_id}'.",
        )

    matrices = {}
    for m, data in managed_exp.results.get("model_results", {}).items():
        runs = data.get("runs", [])
        if runs and "confusion_matrix" in runs[0]:
            matrices[m] = runs[0]["confusion_matrix"]

    return {
        "experiment_id": experiment_id,
        "confusion_matrices": matrices,
    }
