"""Pydantic Schemas for Experiment Lifecycle, Submission, Progress, and State Tracking.

Conforms to docs/schemas/experiment_state.schema.json, docs/schemas/experiment_config.schema.json,
docs/schemas/experiment_result.schema.json, and Day 45 requirements.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, model_validator

from backend.api.schemas.datasets import DatasetSourceRequest
from backend.api.schemas.evaluation import EvaluationConfigRequest
from backend.api.schemas.models import ClassicalModelItem
from backend.api.schemas.preprocessing import PreprocessingConfigRequest
from backend.api.schemas.quantum import QuantumConfigRequest


class ExperimentState(str, Enum):
    """Lifecycle states matching state machine specification."""
    PENDING = "pending"
    VALIDATING = "validating"
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @classmethod
    def from_str(cls, value: str) -> "ExperimentState":
        val = value.strip().lower()
        if val in ("created", "pending"):
            return cls.PENDING
        for item in cls:
            if item.value == val:
                return item
        raise ValueError(
            f"Invalid experiment state '{value}'. Valid states are: {[s.value for s in cls]}"
        )


class ExperimentErrorResponse(BaseModel):
    """Detailed error record when an experiment fails."""
    error_code: str = Field(..., description="Machine-readable error category")
    error_message: str = Field(..., description="Detailed diagnostic error message")
    stage: Optional[str] = Field(None, description="Pipeline stage where failure occurred")
    model_identifier: Optional[str] = Field(None, description="Model identifier where failure occurred")
    exception_type: Optional[str] = Field(None, description="Underlying exception class name")
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO 8601 error timestamp",
    )
    has_partial_results: bool = Field(False, description="Whether partial results exist prior to failure")
    details: Optional[Dict[str, Any]] = Field(None, description="Additional diagnostic context")


# Alias for ExperimentErrorResponse as referenced in Day 45 specification
ExperimentExecutionError = ExperimentErrorResponse


class ExperimentProgressResponse(BaseModel):
    """Real-time progress telemetry for a running experiment."""
    experiment_id: str = Field(..., description="Unique experiment execution UUID")
    current_status: ExperimentState = Field(..., description="Active lifecycle state")
    progress_percentage: float = Field(..., ge=0.0, le=100.0, description="Overall completion progress (0-100%)")
    current_stage: Optional[str] = Field(None, description="Active pipeline phase")
    current_model: Optional[str] = Field(None, description="Identifier of model currently evaluating")
    current_seed: Optional[int] = Field(None, description="Active seed currently running")
    models_completed: int = Field(0, ge=0, description="Completed model-seed evaluations")
    models_total: int = Field(0, ge=0, description="Total scheduled model-seed evaluations")
    message: Optional[str] = Field(None, description="Human-readable status summary")


class ExperimentStatusResponse(BaseModel):
    """Experiment lifecycle status summary."""
    experiment_id: str = Field(..., description="Unique experiment execution UUID")
    current_status: ExperimentState = Field(..., description="Current state in state machine")
    status: Optional[ExperimentState] = Field(None, description="Alias for current_status")
    progress_percentage: float = Field(..., ge=0.0, le=100.0, description="Overall progress percentage")
    progress_pct: Optional[float] = Field(None, ge=0.0, le=100.0, description="Alias for progress_percentage")
    current_stage: Optional[str] = Field(None, description="Active pipeline stage")
    current_model: Optional[str] = Field(None, description="Identifier of model currently running")
    models_completed: int = Field(0, ge=0, description="Count of completed model evaluations")
    models_total: int = Field(0, ge=0, description="Total count of scheduled model evaluations")
    submitted_at: Optional[str] = Field(None, description="ISO 8601 submission timestamp")
    started_at: Optional[str] = Field(None, description="ISO 8601 start timestamp")
    start_timestamp: Optional[str] = Field(None, description="Alias for started_at")
    updated_at: Optional[str] = Field(None, description="ISO 8601 last update timestamp")
    completed_at: Optional[str] = Field(None, description="ISO 8601 completion timestamp")
    completion_timestamp: Optional[str] = Field(None, description="Alias for completed_at")
    cancellation_requested: bool = Field(False, description="Whether cancellation has been requested")
    message: Optional[str] = Field(None, description="Status summary message")
    error_details: Optional[ExperimentErrorResponse] = Field(None, description="Error details if failed")

    @model_validator(mode="after")
    def populate_aliases(self) -> "ExperimentStatusResponse":
        if self.status is None:
            self.status = self.current_status
        if self.progress_pct is None:
            self.progress_pct = self.progress_percentage
        if self.start_timestamp is None and self.started_at:
            self.start_timestamp = self.started_at
        elif self.started_at is None and self.start_timestamp:
            self.started_at = self.start_timestamp
        if self.completion_timestamp is None and self.completed_at:
            self.completion_timestamp = self.completed_at
        elif self.completed_at is None and self.completion_timestamp:
            self.completed_at = self.completion_timestamp
        return self


class ExperimentSubmissionRequest(BaseModel):
    """Payload to submit an experiment for background asynchronous execution."""
    experiment_name: Optional[str] = Field(None, min_length=1, max_length=128, description="Human-readable experiment title")
    name: Optional[str] = Field(None, min_length=1, max_length=128, description="Alias for experiment_name")
    description: Optional[str] = Field("", max_length=1024, description="Optional experiment notes")
    dataset_id: Optional[str] = Field(None, description="Registered dataset ID ('breast_cancer', 'wine', or upload UUID)")
    comparison_mode: str = Field("matched_reduced", description="'matched_reduced', 'original', 'quantum_limited'")
    preprocessing: PreprocessingConfigRequest = Field(default_factory=PreprocessingConfigRequest)
    classical_models: List[ClassicalModelItem] = Field(default_factory=list)
    quantum_models: List[QuantumConfigRequest] = Field(default_factory=list)
    evaluation: EvaluationConfigRequest = Field(default_factory=EvaluationConfigRequest)
    random_seeds: Optional[List[int]] = Field(None, description="Explicit seed overrides")
    dataset: Optional[Any] = Field(None, description="Legacy or flexible dataset source wrapper")

    @model_validator(mode="before")
    @classmethod
    def resolve_aliases_and_names(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "name" in data and "experiment_name" not in data:
                data["experiment_name"] = data["name"]
            elif "experiment_name" in data and "name" not in data:
                data["name"] = data["experiment_name"]
            if not data.get("dataset_id") and isinstance(data.get("dataset"), dict):
                data["dataset_id"] = data["dataset"].get("dataset_id") or data["dataset"].get("dataset_name")
        return data

    @model_validator(mode="after")
    def resolve_dataset_reference(self) -> "ExperimentSubmissionRequest":
        if not self.experiment_name and not self.name:
            raise ValueError("experiment_name must be provided.")
        if not self.experiment_name:
            self.experiment_name = self.name
        if not self.name:
            self.name = self.experiment_name
        if not self.dataset_id:
            if isinstance(self.dataset, DatasetSourceRequest) and self.dataset.dataset_name:
                self.dataset_id = self.dataset.dataset_name
            elif isinstance(self.dataset, dict) and (self.dataset.get("dataset_id") or self.dataset.get("dataset_name")):
                self.dataset_id = self.dataset.get("dataset_id") or self.dataset.get("dataset_name")
            else:
                raise ValueError("dataset_id must be provided.")
        return self


# Backward compatibility alias
FullExperimentConfigRequest = ExperimentSubmissionRequest


class ExperimentSubmissionResponse(BaseModel):
    """Response returned upon accepting an experiment submission for background execution."""
    experiment_id: str = Field(..., description="Generated unique UUID for this experiment")
    status: ExperimentState = Field(ExperimentState.PENDING, description="Initial state (pending)")
    submitted_at: str = Field(..., description="ISO 8601 submission timestamp")
    message: str = Field(..., description="Confirmation message")
    status_url: str = Field(..., description="Polling endpoint for execution status")


class ExperimentConfigSnapshotResponse(BaseModel):
    """Immutable snapshot of submitted configuration and system provenance."""
    experiment_id: str = Field(..., description="Experiment UUID")
    config_fingerprint: str = Field(..., description="SHA-256 hash of canonical configuration")
    fingerprint: Optional[str] = Field(None, description="Alias for config_fingerprint")
    submitted_at: str = Field(..., description="ISO 8601 submission timestamp")
    configuration: Dict[str, Any] = Field(..., description="Immutable deep-copy of configuration")
    config_snapshot: Optional[Dict[str, Any]] = Field(None, description="Alias for configuration")
    dataset_metadata: Dict[str, Any] = Field(default_factory=dict, description="Metadata of dataset at submission time")
    environment_provenance: Dict[str, str] = Field(default_factory=dict, description="System and library versions")

    @model_validator(mode="after")
    def populate_aliases(self) -> "ExperimentConfigSnapshotResponse":
        if self.fingerprint is None:
            self.fingerprint = self.config_fingerprint
        if self.config_snapshot is None:
            self.config_snapshot = self.configuration
        return self


class ExperimentCancellationResponse(BaseModel):
    """Response returned upon requesting experiment cancellation."""
    experiment_id: str = Field(..., description="Target experiment UUID")
    status: ExperimentState = Field(..., description="Current status after cancellation request")
    cancellation_requested: bool = Field(..., description="True if cooperative cancellation signaled")
    message: str = Field(..., description="Informative status message")
    timestamp: str = Field(..., description="ISO 8601 cancellation timestamp")


class ExperimentResultResponse(BaseModel):
    """Comprehensive result envelope for a completed or partially-completed experiment."""
    experiment_id: str = Field(..., description="Experiment execution UUID")
    experiment_name: str = Field(..., description="Experiment title")
    dataset_id: str = Field(..., description="Dataset identifier")
    status: ExperimentState = Field(..., description="Execution status ('completed', 'failed', 'cancelled')")
    models: List[str] = Field(default_factory=list, description="Models evaluated in this experiment")
    model_results: Dict[str, Any] = Field(default_factory=dict, description="Per-model detailed metrics and runs")
    results: Optional[Dict[str, Any]] = Field(None, description="Alias for model_results")
    summary: Optional[Dict[str, Any]] = Field(None, description="Aggregate comparison summary across models")

    @model_validator(mode="after")
    def populate_results_alias(self) -> "ExperimentResultResponse":
        if self.results is None:
            self.results = self.model_results
        return self
    timings: Optional[Dict[str, float]] = Field(None, description="Timing breakdown (data prep, training, eval)")
    created_at: str = Field(..., description="ISO 8601 creation timestamp")
    completed_at: Optional[str] = Field(None, description="ISO 8601 completion timestamp")
