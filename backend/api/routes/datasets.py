"""Datasets API Router for QML Benchmark Studio.

Provides production-quality endpoints for discovering built-in benchmarks,
streaming CSV uploads with security checks, validating datasets, selecting targets,
generating statistical profiles, and managing dataset lifecycles.
"""

from __future__ import annotations

from typing import List, Optional
from fastapi import APIRouter, File, HTTPException, UploadFile, status

from backend.api.dataset_manager import dataset_manager
from backend.api.schemas.datasets import (
    BuiltinDatasetResponse,
    DatasetDeleteResponse,
    DatasetMetadata,
    DatasetProfileRequest,
    DatasetProfileResponse,
    DatasetUploadResponse,
    DatasetValidationRequest,
    DatasetValidationResponse,
    TargetSelectionRequest,
    TargetSelectionResponse,
    ValidationIssueItem,
)
from backend.data.dataset_loader import load_dataset

router = APIRouter(prefix="/datasets", tags=["Datasets"])


@router.get(
    "/builtin",
    response_model=List[BuiltinDatasetResponse],
    summary="List Built-in Benchmark Datasets",
    description="Retrieve comprehensive metadata summaries for built-in benchmarks (Breast Cancer, Wine).",
)
async def list_builtin_datasets() -> List[BuiltinDatasetResponse]:
    """Return catalog of built-in datasets with dynamically loaded metadata."""
    datasets = []
    # 1. Breast Cancer Wisconsin Diagnostic
    bc_bundle = load_dataset("breast_cancer")
    datasets.append(
        BuiltinDatasetResponse(
            dataset_id="breast_cancer",
            display_name="Breast Cancer Wisconsin (Diagnostic)",
            description=(
                "Binary classification benchmark predicting malignant vs. benign tissue "
                "from 30 computed nuclear features (WDBC, Wolberg et al. 1995)."
            ),
            sample_count=len(bc_bundle.X),
            feature_count=len(bc_bundle.feature_names),
            class_count=len(bc_bundle.target_classes),
            target_name=bc_bundle.target_name,
            target_classes=[str(c) for c in bc_bundle.target_classes],
            feature_names=bc_bundle.feature_names,
            feature_types=bc_bundle.feature_types,
            source_type="builtin",
            status="available",
        )
    )
    # 2. Wine Recognition
    wine_bundle = load_dataset("wine")
    datasets.append(
        BuiltinDatasetResponse(
            dataset_id="wine",
            display_name="Wine Recognition Dataset",
            description=(
                "Multiclass classification benchmark determining the cultivar origin of wines "
                "from 13 continuous chemical and spectroscopic attributes (Forina et al. 1991)."
            ),
            sample_count=len(wine_bundle.X),
            feature_count=len(wine_bundle.feature_names),
            class_count=len(wine_bundle.target_classes),
            target_name=wine_bundle.target_name,
            target_classes=[str(c) for c in wine_bundle.target_classes],
            feature_names=wine_bundle.feature_names,
            feature_types=wine_bundle.feature_types,
            source_type="builtin",
            status="available",
        )
    )
    return datasets


@router.post(
    "/upload",
    response_model=DatasetUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload CSV Dataset",
    description="Stream and validate an uploaded CSV file with size enforcement, UTF-8 parsing, and security controls.",
)
async def upload_csv_dataset(
    file: UploadFile = File(..., description="CSV file to upload"),
) -> DatasetUploadResponse:
    """Stream and register a user-uploaded CSV dataset."""
    managed = await dataset_manager.save_uploaded_csv(file)
    val_res = dataset_manager.validate_dataset(managed.dataset_id, target_column=None)

    return DatasetUploadResponse(
        upload_id=managed.dataset_id,
        dataset_id=managed.dataset_id,
        filename=managed.original_filename or file.filename or "upload.csv",
        row_count=managed.row_count,
        column_count=managed.column_count,
        column_names=managed.column_names,
        column_types=managed.column_types,
        preview_rows=len(managed.preview_data),
        preview_data=managed.preview_data,
        candidate_targets=managed.candidate_targets,
        validation_status=val_res.validation_status,
        message=(
            f"Successfully uploaded '{managed.name}' ({managed.row_count} rows, "
            f"{managed.column_count} columns). Please designate the target column via POST /select-target."
        ),
    )


@router.post(
    "/validate",
    response_model=DatasetValidationResponse,
    summary="Validate Dataset Health",
    description="Audit a registered dataset against file, target, feature, and collinearity rules.",
)
async def validate_dataset(request: DatasetValidationRequest) -> DatasetValidationResponse:
    """Perform comprehensive data health audit."""
    result = dataset_manager.validate_dataset(
        request.dataset_id, target_column=request.target_column
    )

    errors = [
        ValidationIssueItem(
            code=e.code,
            severity=e.severity,
            message=e.message,
            affected_column=e.affected_column,
            suggested_action=e.suggested_action,
        )
        for e in result.errors
    ]
    warnings = [
        ValidationIssueItem(
            code=w.code,
            severity=w.severity,
            message=w.message,
            affected_column=w.affected_column,
            suggested_action=w.suggested_action,
        )
        for w in result.warnings
    ]

    return DatasetValidationResponse(
        dataset_id=request.dataset_id,
        validation_status=result.validation_status,
        is_valid=result.is_valid,
        row_count=result.row_count,
        column_count=result.column_count,
        selected_target=result.selected_target,
        feature_columns=result.feature_columns,
        numerical_columns=result.numerical_columns,
        categorical_columns=result.categorical_columns,
        target_class_distribution=result.target_class_distribution,
        missing_value_summary=result.missing_value_summary,
        duplicate_summary=result.duplicate_summary,
        constant_feature_summary=result.constant_feature_summary,
        errors=errors,
        warnings=warnings,
    )


@router.post(
    "/select-target",
    response_model=TargetSelectionResponse,
    summary="Designate Target Column",
    description="Select the classification target column, validate class distribution, and exclude target from predictors.",
)
async def select_target(request: TargetSelectionRequest) -> TargetSelectionResponse:
    """Configure ground-truth target column on an uploaded dataset."""
    result = dataset_manager.select_target(request.dataset_id, request.target_column)
    return TargetSelectionResponse(
        dataset_id=result["dataset_id"],
        target_column=result["target_column"],
        class_labels=result["class_labels"],
        class_counts=result["class_counts"],
        sample_count=result["sample_count"],
        feature_count=result["feature_count"],
        feature_names=result["feature_names"],
        message=result["message"],
    )


@router.post(
    "/profile",
    response_model=DatasetProfileResponse,
    summary="Generate Dataset Profile",
    description="Execute full exploratory profiling (distributions, missing values, duplicates, and correlations).",
)
async def get_dataset_profile(request: DatasetProfileRequest) -> DatasetProfileResponse:
    """Generate statistical profile for a registered dataset."""
    threshold = request.correlation_threshold if request.correlation_threshold is not None else 0.95
    profile_dict = dataset_manager.profile_dataset(
        request.dataset_id, correlation_threshold=threshold
    )

    return DatasetProfileResponse(
        dataset_id=request.dataset_id,
        dataset_name=profile_dict.get("dataset_name", request.dataset_id),
        sample_count=profile_dict.get("n_samples", 0),
        feature_count=profile_dict.get("n_features", 0),
        class_count=profile_dict.get("n_classes", 0),
        feature_names=profile_dict.get("feature_names", []),
        class_labels=profile_dict.get("target_names", []),
        target_column=profile_dict.get("target_column", "target"),
        class_distribution=profile_dict.get("class_distribution", {}).get("counts", {}),
        missing_values=profile_dict.get("missing_values", {}).get("per_column_counts", {}),
        numerical_features=[
            k for k, v in profile_dict.get("dtypes", {}).items() if "float" in v or "int" in v
        ],
        categorical_features=[
            k for k, v in profile_dict.get("dtypes", {}).items() if "object" in v or "bool" in v or "category" in v
        ],
        descriptive_statistics=profile_dict.get("descriptive_statistics"),
        correlation=profile_dict.get("correlation"),
        validation_status="VALID",
    )


@router.get(
    "/{dataset_id}",
    response_model=DatasetMetadata,
    summary="Retrieve Dataset Metadata",
    description="Retrieve structural metadata, sample counts, and feature dimensions for a dataset.",
)
async def get_dataset_metadata(dataset_id: str) -> DatasetMetadata:
    """Retrieve metadata for a specific dataset ID."""
    managed = dataset_manager.get_dataset(dataset_id)
    if managed.source_type == "builtin":
        bundle = load_dataset(dataset_id)
        return DatasetMetadata(
            dataset_id=dataset_id,
            dataset_name=bundle.dataset_name,
            source_type="builtin",
            sample_count=len(bundle.X),
            feature_count=len(bundle.feature_names),
            class_count=len(bundle.target_classes),
            feature_names=bundle.feature_names,
            class_labels=[str(c) for c in bundle.target_classes],
            target_column=bundle.target_name,
            target_distribution={str(k): int(v) for k, v in bundle.y.value_counts().items()},
            is_valid=True,
        )

    # For uploaded dataset
    val = dataset_manager.validate_dataset(dataset_id)
    feature_cols = (
        managed.cached_bundle.feature_names
        if managed.cached_bundle is not None
        else [c for c in managed.column_names if c != managed.selected_target]
    )
    class_labels = (
        [str(c) for c in managed.cached_bundle.target_classes]
        if managed.cached_bundle is not None
        else None
    )
    target_dist = None
    if managed.cached_bundle is not None:
        target_dist = {str(k): int(v) for k, v in managed.cached_bundle.y.value_counts().items()}

    return DatasetMetadata(
        dataset_id=dataset_id,
        dataset_name=managed.name,
        source_type="upload",
        sample_count=managed.row_count,
        feature_count=len(feature_cols),
        class_count=len(class_labels) if class_labels else None,
        feature_names=feature_cols,
        class_labels=class_labels,
        target_column=managed.selected_target,
        target_distribution=target_dist,
        is_valid=val.is_valid,
    )


@router.delete(
    "/{dataset_id}",
    response_model=DatasetDeleteResponse,
    summary="Delete Managed Dataset",
    description="Remove an uploaded dataset from registry and permanently delete its physical file.",
)
async def delete_dataset(dataset_id: str) -> DatasetDeleteResponse:
    """Delete a managed uploaded dataset."""
    dataset_manager.delete_dataset(dataset_id)
    return DatasetDeleteResponse(
        dataset_id=dataset_id,
        success=True,
        message=f"Dataset '{dataset_id}' and all associated storage files were successfully deleted.",
    )
