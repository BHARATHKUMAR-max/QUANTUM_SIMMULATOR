"""Pydantic Schemas for Dataset Ingestion, Metadata, Validation, and Profiling.

Conforms to docs/CSV_VALIDATION_RULES.md, backend/data/schemas.py, and Day 44 API contract.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, model_validator


class BuiltinDatasetResponse(BaseModel):
    """Metadata summary specifically for built-in benchmark datasets."""
    dataset_id: str = Field(..., description="Canonical identifier: 'breast_cancer' or 'wine'")
    display_name: str = Field(..., description="Human-readable title")
    dataset_name: Optional[str] = Field(None, description="Alias for display_name")
    description: str = Field(..., description="Dataset provenance and domain summary")
    sample_count: int = Field(..., ge=1, description="Number of instances")
    feature_count: int = Field(..., ge=1, description="Number of predictor features")
    class_count: int = Field(..., ge=2, description="Number of distinct classes")
    target_name: str = Field(..., description="Target column label")
    target_column: Optional[str] = Field(None, description="Alias for target_name")
    target_classes: List[str] = Field(..., description="Target class names")
    feature_names: List[str] = Field(..., description="Names of all predictor columns")
    feature_types: Dict[str, str] = Field(..., description="Mapping of feature names to semantic types")
    source_type: Literal["builtin"] = Field("builtin", description="Fixed as 'builtin'")
    status: str = Field("available", description="Operational availability status")

    @model_validator(mode="after")
    def populate_aliases(self) -> "BuiltinDatasetResponse":
        if self.dataset_name is None:
            self.dataset_name = self.display_name
        if self.target_column is None:
            self.target_column = self.target_name
        return self


class DatasetSourceRequest(BaseModel):
    """Request payload to select or load a dataset."""
    source_type: Literal["builtin", "upload"] = Field(
        ..., description="Dataset origin: 'builtin' (Breast Cancer, Wine) or 'upload' (CSV)"
    )
    dataset_name: str = Field(
        ..., description="Dataset canonical name: 'breast_cancer', 'wine', or custom identifier"
    )
    file_path: Optional[str] = Field(
        None, description="Safe relative filename or identifier for uploaded datasets"
    )
    target_column: Optional[str] = Field(
        None, description="Explicit target column name (required for uploaded CSVs)"
    )

    @model_validator(mode="after")
    def validate_source_and_target(self) -> "DatasetSourceRequest":
        if self.source_type == "builtin":
            valid_builtin = ("breast_cancer", "wine")
            if self.dataset_name not in valid_builtin:
                raise ValueError(
                    f"Invalid builtin dataset '{self.dataset_name}'. Supported builtins are: {valid_builtin}"
                )
        elif self.source_type == "upload":
            if not self.target_column or not self.target_column.strip():
                raise ValueError("target_column must be specified for uploaded CSV datasets.")
            if self.file_path:
                if ".." in self.file_path or self.file_path.startswith("/") or re.match(r"^[a-zA-Z]:", self.file_path):
                    raise ValueError("Arbitrary filesystem paths and path traversal are rejected.")
        return self


class DatasetMetadata(BaseModel):
    """Standardized metadata summary for a loaded or registered dataset."""
    dataset_id: str = Field(..., description="Unique dataset identifier")
    dataset_name: str = Field(..., description="Dataset display or canonical name")
    source_type: str = Field(..., description="'builtin' or 'upload'")
    sample_count: int = Field(..., ge=1, description="Total number of instances")
    feature_count: int = Field(..., ge=1, description="Number of feature columns (excluding target)")
    class_count: Optional[int] = Field(None, description="Number of distinct target classes")
    feature_names: List[str] = Field(..., description="Names of feature columns")
    class_labels: Optional[List[str]] = Field(None, description="Names of target classes")
    target_column: Optional[str] = Field(None, description="Name of the selected target column")
    target_distribution: Optional[Dict[str, int]] = Field(None, description="Distribution of samples per class")
    is_valid: bool = Field(True, description="Whether the dataset is structurally valid")


class DatasetUploadResponse(BaseModel):
    """Response returned upon uploading a CSV dataset."""
    upload_id: str = Field(..., description="Unique dataset UUID for future operations")
    dataset_id: str = Field(..., description="Alias identifier matching upload_id")
    filename: str = Field(..., description="Sanitized original filename")
    row_count: int = Field(..., ge=0, description="Total rows detected")
    column_count: int = Field(..., ge=0, description="Total columns detected")
    column_names: List[str] = Field(default_factory=list, description="All detected column headers")
    column_types: Dict[str, str] = Field(default_factory=dict, description="Inferred column data types")
    preview_rows: int = Field(0, description="Number of preview records included")
    preview_data: List[Dict[str, Any]] = Field(default_factory=list, description="Top preview rows")
    candidate_targets: List[str] = Field(
        default_factory=list, description="Columns eligible to serve as classification target"
    )
    validation_status: str = Field(..., description="'VALID', 'VALID_WITH_WARNINGS', 'INVALID'")
    message: str = Field(..., description="Status summary or guidance")


class TargetSelectionRequest(BaseModel):
    """Request payload to designate target column for a dataset."""
    dataset_id: str = Field(..., description="Dataset identifier")
    target_column: str = Field(..., min_length=1, description="Chosen target column name")


class TargetSelectionResponse(BaseModel):
    """Response returned upon successfully setting the target column."""
    dataset_id: str = Field(..., description="Dataset identifier")
    target_column: str = Field(..., description="Configured target column name")
    class_labels: List[str] = Field(..., description="Discovered target class labels")
    class_counts: Dict[str, int] = Field(..., description="Sample count per target class")
    sample_count: int = Field(..., ge=1, description="Total sample rows")
    feature_count: int = Field(..., ge=1, description="Total predictor features (excluding target)")
    feature_names: List[str] = Field(..., description="List of predictor feature names")
    message: str = Field(..., description="Confirmation message")
    class_count: Optional[int] = Field(None, description="Number of target classes")
    target_classes: Optional[List[str]] = Field(None, description="Alias for class_labels")
    target_distribution: Optional[Dict[str, int]] = Field(None, description="Alias for class_counts")

    @model_validator(mode="after")
    def populate_target_aliases(self) -> "TargetSelectionResponse":
        if self.class_count is None:
            self.class_count = len(self.class_labels)
        if self.target_classes is None:
            self.target_classes = self.class_labels
        if self.target_distribution is None:
            self.target_distribution = self.class_counts
        return self


class ValidationIssueItem(BaseModel):
    """Itemized error or warning diagnostic."""
    code: str = Field(..., description="Standardized error code (e.g. TARGET_NOT_SPECIFIED)")
    severity: str = Field(..., description="'ERROR' or 'WARNING'")
    message: str = Field(..., description="Human-readable description")
    affected_column: Optional[str] = Field(None, description="Impacted column if applicable")
    suggested_action: str = Field("", description="Remediation guidance")


class DatasetValidationRequest(BaseModel):
    """Request payload to trigger dataset validation."""
    dataset_id: str = Field(..., description="Dataset identifier")
    target_column: Optional[str] = Field(None, description="Optional target column override")


class DatasetValidationResponse(BaseModel):
    """Comprehensive validation outcome conforming to docs/CSV_VALIDATION_RULES.md."""
    dataset_id: str = Field(..., description="Dataset identifier")
    validation_status: str = Field(..., description="'VALID', 'VALID_WITH_WARNINGS', 'INVALID'")
    is_valid: bool = Field(..., description="True if status is VALID or VALID_WITH_WARNINGS")
    row_count: int = Field(..., ge=0)
    column_count: int = Field(..., ge=0)
    selected_target: Optional[str] = Field(None)
    feature_columns: List[str] = Field(default_factory=list)
    numerical_columns: List[str] = Field(default_factory=list)
    categorical_columns: List[str] = Field(default_factory=list)
    target_class_distribution: Dict[str, Any] = Field(default_factory=dict)
    missing_value_summary: Dict[str, Any] = Field(default_factory=dict)
    duplicate_summary: Dict[str, Any] = Field(default_factory=dict)
    constant_feature_summary: Dict[str, Any] = Field(default_factory=dict)
    errors: List[ValidationIssueItem] = Field(default_factory=list)
    warnings: List[ValidationIssueItem] = Field(default_factory=list)
    feature_count: Optional[int] = Field(None, description="Number of feature columns")

    @model_validator(mode="after")
    def populate_feature_count(self) -> "DatasetValidationResponse":
        if self.feature_count is None:
            self.feature_count = len(self.feature_columns)
        return self


class DatasetProfileRequest(BaseModel):
    """Request payload to compute statistical profile."""
    dataset_id: Optional[str] = Field(None, description="Dataset identifier to profile")
    source_type: Optional[str] = Field(None, description="Legacy source origin: 'builtin' or 'upload'")
    dataset_name: Optional[str] = Field(None, description="Legacy dataset name: 'breast_cancer' or 'wine'")
    correlation_threshold: Optional[float] = Field(
        0.95, ge=0.5, le=0.99, description="Pearson collinearity threshold"
    )

    @model_validator(mode="after")
    def resolve_dataset_id(self) -> "DatasetProfileRequest":
        if not self.dataset_id:
            if self.dataset_name:
                self.dataset_id = self.dataset_name
            else:
                raise ValueError("Either dataset_id or dataset_name must be provided.")
        return self


class DatasetProfileResponse(BaseModel):
    """Full statistical profile response for a dataset."""
    dataset_id: str = Field(..., description="Dataset identifier")
    dataset_name: str = Field(..., description="Canonical dataset identifier")
    sample_count: int = Field(..., ge=1)
    feature_count: int = Field(..., ge=1)
    class_count: int = Field(..., ge=2)
    feature_names: List[str] = Field(...)
    class_labels: List[str] = Field(...)
    target_column: str = Field(...)
    class_distribution: Dict[str, Any] = Field(default_factory=dict)
    missing_values: Dict[str, Any] = Field(default_factory=dict)
    numerical_features: List[str] = Field(default_factory=list)
    categorical_features: List[str] = Field(default_factory=list)
    descriptive_statistics: Optional[Dict[str, Any]] = Field(None)
    numerical_statistics: Optional[Dict[str, Any]] = Field(None)
    correlation: Optional[Dict[str, Any]] = Field(None)
    correlation_matrix: Optional[Any] = Field(None)
    validation_status: str = Field("VALID")

    @model_validator(mode="after")
    def populate_profile_aliases(self) -> "DatasetProfileResponse":
        if self.numerical_statistics is None and self.descriptive_statistics:
            self.numerical_statistics = self.descriptive_statistics.get("features", {})
        if self.correlation_matrix is None and self.correlation:
            self.correlation_matrix = self.correlation
        return self


class DatasetDeleteResponse(BaseModel):
    """Response returned upon deleting a managed dataset."""
    dataset_id: str = Field(..., description="Deleted dataset identifier")
    success: bool = Field(True, description="Deletion success indicator")
    deleted: Optional[bool] = Field(None, description="Alias for success")
    message: str = Field(..., description="Confirmation message")

    @model_validator(mode="after")
    def populate_deleted(self) -> "DatasetDeleteResponse":
        if self.deleted is None:
            self.deleted = self.success
        return self
