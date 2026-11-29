"""Pydantic Schemas for Model Evaluation and Benchmark Metrics.

Conforms to backend/evaluation/schemas.py and common evaluation protocols.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field, field_validator


class EvaluationConfigRequest(BaseModel):
    """Configuration options for evaluation, splitting, and repeated seeds."""
    test_size: float = Field(
        0.2, ge=0.1, le=0.5, description="Held-out test partition ratio (0.1 to 0.5)"
    )
    stratified: bool = Field(
        True, description="Whether to preserve class balance across train/test splits"
    )
    random_seed: int = Field(
        42, ge=0, description="Base master seed for partitioning reproducibility"
    )
    n_seeds: int = Field(
        5, ge=1, le=10, description="Number of repeated runs for stability evaluation"
    )
    n_runs: Optional[int] = Field(
        None, description="Alias for n_seeds"
    )
    cv_folds: Optional[int] = Field(
        None, ge=2, le=10, description="Number of k-fold cross-validation folds (if CV enabled)"
    )

    @field_validator("n_runs")
    @classmethod
    def validate_n_runs_alias(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and (v < 1 or v > 10):
            raise ValueError(f"n_runs must be between 1 and 10, got {v}.")
        return v
    metrics: List[str] = Field(
        default_factory=lambda: [
            "accuracy",
            "balanced_accuracy",
            "f1_macro",
            "f1_weighted",
            "precision_macro",
            "recall_macro",
            "roc_auc",
        ],
        description="List of performance metrics to compute",
    )

    @field_validator("cv_folds")
    @classmethod
    def validate_cv_folds(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and (v < 2 or v > 10):
            raise ValueError(f"cv_folds must be between 2 and 10, got {v}.")
        return v


class ConfusionMatrixResponse(BaseModel):
    """Confusion matrix with explicit class label ordering."""
    matrix: List[List[int]] = Field(..., description="2D contingency matrix of integer counts")
    labels: List[Union[str, int]] = Field(..., description="Ordered class labels corresponding to axes")
    num_classes: int = Field(..., ge=2, description="Dimension of confusion matrix")


class TimingMetricsResponse(BaseModel):
    """Execution timing profile for a model run."""
    training_time_s: float = Field(..., ge=0.0, description="Training duration in seconds")
    inference_time_s: float = Field(..., ge=0.0, description="Inference latency in seconds")
    total_time_s: float = Field(..., ge=0.0, description="Total pipeline execution time in seconds")


class EvaluationMetricsResponse(BaseModel):
    """Standardized classification metrics envelope."""
    accuracy: Optional[float] = Field(None, ge=0.0, le=1.0)
    balanced_accuracy: Optional[float] = Field(None, ge=0.0, le=1.0)
    precision_macro: Optional[float] = Field(None, ge=0.0, le=1.0)
    precision_weighted: Optional[float] = Field(None, ge=0.0, le=1.0)
    recall_macro: Optional[float] = Field(None, ge=0.0, le=1.0)
    recall_weighted: Optional[float] = Field(None, ge=0.0, le=1.0)
    f1_macro: Optional[float] = Field(None, ge=0.0, le=1.0)
    f1_weighted: Optional[float] = Field(None, ge=0.0, le=1.0)
    roc_auc: Optional[float] = Field(None, ge=0.0, le=1.0)
    confusion_matrix: Optional[ConfusionMatrixResponse] = None
    timings: Optional[TimingMetricsResponse] = None
    sample_count: Optional[int] = Field(None, ge=1)
    task_type: Optional[str] = Field(None, description="'binary' or 'multiclass'")
