"""Pydantic Schemas for Experiment History, Persistent Retrieval, and Runs/Aggregates.

Conforms to Day 46 Persistent Experiment Storage specification.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, model_validator

from backend.api.schemas.experiment import ExperimentErrorResponse, ExperimentState


class ExperimentHistoryItem(BaseModel):
    """Lightweight summary of an experiment in the persistent history catalog."""
    experiment_id: str = Field(..., description="Unique experiment execution UUID")
    experiment_name: str = Field(..., description="Experiment human-readable title")
    name: Optional[str] = Field(None, description="Alias for experiment_name")
    dataset_id: str = Field(..., description="Registered dataset identifier")
    dataset_fingerprint: Optional[str] = Field(None, description="Stable SHA-256 fingerprint of dataset content")
    comparison_mode: Optional[str] = Field("matched_reduced", description="Comparison mode")
    status: ExperimentState = Field(..., description="Lifecycle status")
    current_status: Optional[ExperimentState] = Field(None, description="Alias for status")
    progress_percentage: float = Field(..., ge=0.0, le=100.0, description="Completion progress (0-100%)")
    progress_pct: Optional[float] = Field(None, ge=0.0, le=100.0, description="Alias for progress_percentage")
    current_stage: Optional[str] = Field(None, description="Active or final execution stage")
    current_model: Optional[str] = Field(None, description="Active model identifier if running")
    models_completed: int = Field(0, ge=0, description="Count of completed model-seed evaluations")
    models_total: int = Field(0, ge=0, description="Total count of scheduled model-seed evaluations")
    submitted_at: str = Field(..., description="ISO 8601 submission timestamp")
    started_at: Optional[str] = Field(None, description="ISO 8601 execution start timestamp")
    completed_at: Optional[str] = Field(None, description="ISO 8601 completion timestamp")
    total_execution_time: Optional[float] = Field(None, description="Total execution wall-clock time in seconds")
    config_fingerprint: str = Field(..., description="SHA-256 hash of configuration snapshot")
    fingerprint: Optional[str] = Field(None, description="Alias for config_fingerprint")
    error_code: Optional[str] = Field(None, description="Error code if experiment failed")
    models: List[str] = Field(default_factory=list, description="List of configured model names")

    @model_validator(mode="after")
    def populate_aliases(self) -> "ExperimentHistoryItem":
        if self.name is None:
            self.name = self.experiment_name
        if self.current_status is None:
            self.current_status = self.status
        if self.progress_pct is None:
            self.progress_pct = self.progress_percentage
        if self.fingerprint is None:
            self.fingerprint = self.config_fingerprint
        return self


class ExperimentHistoryResponse(BaseModel):
    """Paginated list of experiment history records."""
    items: List[ExperimentHistoryItem] = Field(..., description="List of experiment history summaries")
    total: int = Field(..., ge=0, description="Total count of matching experiments")
    total_count: Optional[int] = Field(None, ge=0, description="Alias for total")
    page: int = Field(..., ge=1, description="Current page number (1-based)")
    page_size: int = Field(..., ge=1, le=100, description="Maximum items per page")
    total_pages: int = Field(..., ge=0, description="Total number of pages")

    @model_validator(mode="after")
    def populate_total_alias(self) -> "ExperimentHistoryResponse":
        if self.total_count is None:
            self.total_count = self.total
        return self


class ExperimentRunItemResponse(BaseModel):
    """Detailed record of a single model/seed run repetition."""
    run_id: str = Field(..., description="Unique run UUID")
    experiment_id: str = Field(..., description="Parent experiment UUID")
    run_number: int = Field(..., ge=0, description="Zero-based run repetition index")
    model_name: str = Field(..., description="Model identifier")
    model_family: str = Field("classical", description="'classical' or 'quantum'")
    seed: int = Field(..., description="Random seed used for this partition split")
    status: str = Field("completed", description="'completed', 'failed', or 'cancelled'")
    metrics: Dict[str, Any] = Field(default_factory=dict, description="Calculated classification metrics")
    confusion_matrix: Optional[List[List[int]]] = Field(None, description="Confusion matrix 2D array")
    timings: Dict[str, Any] = Field(default_factory=dict, description="Timings in seconds")
    quantum_metadata: Optional[Dict[str, Any]] = Field(None, description="Quantum simulation metadata")
    trainability_metadata: Optional[Dict[str, Any]] = Field(None, description="Trainability and gradient statistics")
    error_details: Optional[Dict[str, Any]] = Field(None, description="Diagnostic error details if failed")
    created_at: str = Field(..., description="ISO 8601 run creation timestamp")


class ExperimentAggregateItemResponse(BaseModel):
    """Stored aggregate metrics across repetitions for a specific model."""
    aggregate_id: str = Field(..., description="Unique aggregate record UUID")
    experiment_id: str = Field(..., description="Parent experiment UUID")
    model_name: str = Field(..., description="Model identifier")
    model_family: str = Field("classical", description="'classical' or 'quantum'")
    n_runs: int = Field(..., ge=0, description="Total scheduled repetitions")
    successful_runs: int = Field(..., ge=0, description="Successfully evaluated runs")
    failed_runs: int = Field(0, ge=0, description="Failed runs")
    metrics_aggregates: Dict[str, Any] = Field(..., description="Mean, std, min, max per metric")
    aggregate_confusion_matrix: Optional[List[List[int]]] = Field(None, description="Confusion matrix representation")
    aggregate_timings: Optional[Dict[str, Any]] = Field(None, description="Aggregate timings")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional aggregation provenance")
    created_at: str = Field(..., description="ISO 8601 aggregate creation timestamp")


class ExperimentDetailResponse(BaseModel):
    """Complete experiment details combining lifecycle status, configuration snapshot, and metadata."""
    experiment_id: str = Field(..., description="Unique experiment UUID")
    experiment_name: str = Field(..., description="Experiment human-readable title")
    name: Optional[str] = Field(None, description="Alias for experiment_name")
    description: Optional[str] = Field("", description="Experiment notes")
    dataset_id: str = Field(..., description="Dataset identifier")
    dataset_fingerprint: Optional[str] = Field(None, description="Dataset content fingerprint")
    comparison_mode: Optional[str] = Field("matched_reduced", description="Comparison mode")
    status: ExperimentState = Field(..., description="Current lifecycle state")
    current_status: Optional[ExperimentState] = Field(None, description="Alias for status")
    progress_percentage: float = Field(..., ge=0.0, le=100.0, description="Progress (0-100%)")
    progress_pct: Optional[float] = Field(None, ge=0.0, le=100.0, description="Alias for progress_percentage")
    current_stage: Optional[str] = Field(None, description="Active execution stage")
    current_model: Optional[str] = Field(None, description="Active evaluating model")
    current_seed: Optional[int] = Field(None, description="Active seed")
    models_completed: int = Field(0, ge=0, description="Completed evaluations")
    models_total: int = Field(0, ge=0, description="Total evaluations scheduled")
    submitted_at: str = Field(..., description="ISO 8601 submission timestamp")
    started_at: Optional[str] = Field(None, description="ISO 8601 start timestamp")
    completed_at: Optional[str] = Field(None, description="ISO 8601 completion timestamp")
    total_execution_time: Optional[float] = Field(None, description="Total execution time in seconds")
    config_fingerprint: str = Field(..., description="SHA-256 fingerprint")
    fingerprint: Optional[str] = Field(None, description="Alias for config_fingerprint")
    configuration: Dict[str, Any] = Field(..., description="Immutable configuration snapshot")
    config_snapshot: Optional[Dict[str, Any]] = Field(None, description="Alias for configuration")
    dataset_metadata: Dict[str, Any] = Field(default_factory=dict, description="Dataset metadata")
    environment_provenance: Dict[str, str] = Field(default_factory=dict, description="System runtime versions")
    random_seeds: List[int] = Field(default_factory=list, description="Random seeds evaluated")
    message: Optional[str] = Field(None, description="Status summary message")
    cancellation_requested: bool = Field(False, description="Whether cancellation was requested")
    cancellation_reason: Optional[str] = Field(None, description="Reason for cancellation")
    error_code: Optional[str] = Field(None, description="Error code if failed")
    error_details: Optional[ExperimentErrorResponse] = Field(None, description="Structured error details")
    summary_metrics: Optional[Dict[str, Any]] = Field(None, description="Summary metrics cross-model")

    @model_validator(mode="after")
    def populate_aliases(self) -> "ExperimentDetailResponse":
        if self.name is None:
            self.name = self.experiment_name
        if self.current_status is None:
            self.current_status = self.status
        if self.progress_pct is None:
            self.progress_pct = self.progress_percentage
        if self.fingerprint is None:
            self.fingerprint = self.config_fingerprint
        if self.config_snapshot is None:
            self.config_snapshot = self.configuration
        return self


class ExperimentEventItemResponse(BaseModel):
    """Execution lifecycle event record from persistent SQLite log."""
    event_id: str = Field(..., description="Unique event UUID")
    experiment_id: str = Field(..., description="Parent experiment UUID")
    event_type: str = Field(..., description="Event type ('submission', 'status_change', 'interrupted', etc.)")
    stage: Optional[str] = Field(None, description="Execution stage when event occurred")
    message: str = Field(..., description="Descriptive event message")
    details: Optional[Dict[str, Any]] = Field(None, description="Structured event payload or context")
    timestamp: str = Field(..., description="ISO 8601 UTC event timestamp")

