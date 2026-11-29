"""Dataset Lifecycle, Registry, and Storage Management for QML Benchmark Studio.

Manages built-in benchmark datasets and uploaded user CSV datasets with
strict security, validation, lifecycle tracking, and local filesystem retention.
"""

from __future__ import annotations

import io
import logging
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, Union
import uuid

import numpy as np
import pandas as pd
from fastapi import HTTPException, UploadFile, status

from backend.api.config import settings
from backend.data.csv_validator import validate_csv_dataset
from backend.data.dataset_loader import load_csv_dataset, load_dataset
from backend.data.dataset_profiler import profile_dataset
from backend.data.schemas import CSVValidationResult, DatasetBundle, DatasetProfile

logger = logging.getLogger(__name__)


class ManagedDataset:
    """Internal container for a registered dataset's state and artifacts."""

    def __init__(
        self,
        dataset_id: str,
        name: str,
        source_type: str,
        file_path: Optional[Path] = None,
        original_filename: Optional[str] = None,
        file_size_bytes: int = 0,
        selected_target: Optional[str] = None,
        column_names: Optional[List[str]] = None,
        row_count: int = 0,
        column_count: int = 0,
        candidate_targets: Optional[List[str]] = None,
        column_types: Optional[Dict[str, str]] = None,
        preview_data: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self.dataset_id: str = dataset_id
        self.name: str = name
        self.source_type: str = source_type  # 'builtin' or 'upload'
        self.file_path: Optional[Path] = file_path
        self.original_filename: Optional[str] = original_filename
        self.file_size_bytes: int = file_size_bytes
        self.selected_target: Optional[str] = selected_target
        self.column_names: List[str] = column_names or []
        self.row_count: int = row_count
        self.column_count: int = column_count
        self.candidate_targets: List[str] = candidate_targets or []
        self.column_types: Dict[str, str] = column_types or {}
        self.preview_data: List[Dict[str, Any]] = preview_data or []
        self.created_at: str = datetime.now(timezone.utc).isoformat()
        self.cached_bundle: Optional[DatasetBundle] = None
        self.cached_profile: Optional[DatasetProfile] = None


class DatasetManager:
    """Central manager for dataset discovery, streaming uploads, validation, and lifecycle."""

    def __init__(self, upload_dir: Optional[Union[str, Path]] = None) -> None:
        self.upload_dir: Path = Path(upload_dir or settings.UPLOAD_DIR)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self._registry: Dict[str, ManagedDataset] = {}
        self._init_builtins()

    def _init_builtins(self) -> None:
        """Register built-in datasets into the catalog."""
        # 1. Breast Cancer
        self._registry["breast_cancer"] = ManagedDataset(
            dataset_id="breast_cancer",
            name="Breast Cancer Wisconsin (Diagnostic)",
            source_type="builtin",
            selected_target="target",
            row_count=569,
            column_count=31,  # 30 features + target
        )
        # 2. Wine
        self._registry["wine"] = ManagedDataset(
            dataset_id="wine",
            name="Wine Recognition",
            source_type="builtin",
            selected_target="target",
            row_count=178,
            column_count=14,  # 13 features + target
        )

    def get_dataset(self, dataset_id: str) -> ManagedDataset:
        """Retrieve dataset record or raise 404."""
        if dataset_id not in self._registry:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Dataset with ID '{dataset_id}' not found in registry.",
            )
        return self._registry[dataset_id]

    def list_datasets(self) -> List[ManagedDataset]:
        """Return all registered datasets."""
        return list(self._registry.values())

    async def save_uploaded_csv(self, file: UploadFile) -> ManagedDataset:
        """Stream and validate an uploaded CSV file with security and size safeguards."""
        # 1. Extension and filename sanity check
        raw_filename = file.filename or "upload.csv"
        # Prevent path traversal in raw filename
        safe_filename = Path(raw_filename).name
        # Reject non-csv extensions
        if not safe_filename.lower().endswith(".csv"):
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=f"Unsupported file format '{safe_filename}'. Only standard .csv files are accepted.",
            )

        # 2. Generate secure server-side UUID storage path
        dataset_id = str(uuid.uuid4())
        dest_path = self.upload_dir / f"{dataset_id}.csv"

        # 3. Stream file while enforcing maximum upload size
        max_bytes = settings.MAX_UPLOAD_SIZE_BYTES
        total_read = 0
        chunk_size = 64 * 1024  # 64 KB

        try:
            with open(dest_path, "wb") as f_out:
                while chunk := await file.read(chunk_size):
                    total_read += len(chunk)
                    if total_read > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"File exceeds maximum upload size of {max_bytes // (1024 * 1024)} MB.",
                        )
                    f_out.write(chunk)
        except HTTPException:
            if dest_path.exists():
                dest_path.unlink()
            raise
        except Exception as e:
            if dest_path.exists():
                dest_path.unlink()
            logger.error("Failed to stream upload file: %s", e)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="An internal error occurred while streaming the uploaded file.",
            )

        # 4. Content Inspection: empty check & encoding check
        if total_read == 0:
            if dest_path.exists():
                dest_path.unlink()
            raise HTTPException(
                status_code=422,
                detail="The uploaded file is empty. Please select a CSV file containing data.",
            )

        try:
            with open(dest_path, "rb") as f_in:
                raw_bytes = f_in.read()
            content_text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            if dest_path.exists():
                dest_path.unlink()
            raise HTTPException(
                status_code=422,
                detail="Unable to read file text encoding. Please ensure the CSV is saved using standard UTF-8 or UTF-8 BOM.",
            )

        if not content_text.strip():
            if dest_path.exists():
                dest_path.unlink()
            raise HTTPException(
                status_code=422,
                detail="The uploaded CSV file contains only whitespace and no valid records.",
            )

        # 5. Parse structure with pandas to verify validity and extract headers
        try:
            df_sample = pd.read_csv(io.StringIO(content_text), nrows=5)
            column_names = [str(c).strip() for c in df_sample.columns]
            if len(column_names) < 2:
                raise HTTPException(
                    status_code=422,
                    detail=f"CSV must contain at least 2 columns (1 feature + 1 target), found {len(column_names)}.",
                )
        except pd.errors.ParserError as pe:
            if dest_path.exists():
                dest_path.unlink()
            raise HTTPException(
                status_code=422,
                detail=f"Malformed CSV structure detected: {str(pe)}",
            )
        except HTTPException:
            if dest_path.exists():
                dest_path.unlink()
            raise
        except Exception as ex:
            if dest_path.exists():
                dest_path.unlink()
            raise HTTPException(
                status_code=422,
                detail=f"Unable to parse CSV structure: {str(ex)}",
            )

        # Compute full row count
        full_df = pd.read_csv(dest_path, encoding="utf-8-sig")
        row_count = len(full_df)
        if row_count == 0:
            if dest_path.exists():
                dest_path.unlink()
            raise HTTPException(
                status_code=422,
                detail="The uploaded CSV contains a header but no data rows.",
            )
        column_count = len(column_names)

        # Candidate targets: columns eligible to serve as target (typically not all-null and reasonable cardinality)
        candidate_targets = []
        for col in column_names:
            series = full_df[col]
            n_unique = series.nunique(dropna=True)
            # Classification target requires at least 2 distinct classes and not all unique
            if 2 <= n_unique < row_count and not series.isna().all():
                candidate_targets.append(col)

        # Clean sanitized dataset name
        sanitized_name = re.sub(r"[^a-zA-Z0-9_\-]", "_", Path(safe_filename).stem.strip())

        # Extract column types and preview rows
        column_types = {col: str(full_df[col].dtype) for col in column_names}
        preview_data = full_df.head(5).to_dict(orient="records")

        # 6. Create managed record and register
        managed = ManagedDataset(
            dataset_id=dataset_id,
            name=sanitized_name,
            source_type="upload",
            file_path=dest_path,
            original_filename=safe_filename,
            file_size_bytes=total_read,
            column_names=column_names,
            row_count=row_count,
            column_count=column_count,
            candidate_targets=candidate_targets,
            column_types=column_types,
            preview_data=preview_data,
        )
        self._registry[dataset_id] = managed
        return managed

    def select_target(self, dataset_id: str, target_column: str) -> Dict[str, Any]:
        """Designate target column and validate classification eligibility."""
        managed = self.get_dataset(dataset_id)
        if managed.source_type == "builtin":
            # Built-in datasets already have canonical target
            bundle = load_dataset(managed.dataset_id)
            return {
                "dataset_id": dataset_id,
                "target_column": bundle.target_name,
                "class_labels": [str(c) for c in bundle.target_classes],
                "class_counts": {str(k): int(v) for k, v in bundle.y.value_counts().items()},
                "sample_count": len(bundle.X),
                "feature_count": len(bundle.feature_names),
                "feature_names": bundle.feature_names,
                "message": f"Built-in dataset '{dataset_id}' uses canonical target '{bundle.target_name}'.",
            }

        # For uploaded dataset
        if not target_column or not str(target_column).strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Target column name cannot be empty.",
            )

        target_col = str(target_column).strip()
        if target_col not in managed.column_names:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Target column '{target_col}' not found in dataset columns: {managed.column_names}",
            )

        # Run validation engine with target
        assert managed.file_path is not None
        df = pd.read_csv(managed.file_path, encoding="utf-8-sig")
        target_series = df[target_col]

        # Check for missing values in target
        null_count = int(target_series.isna().sum())
        if null_count > 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Target column '{target_col}' contains {null_count} missing values. Ground-truth target must be complete.",
            )

        unique_vals = target_series.unique().tolist()
        n_classes = len(unique_vals)
        if n_classes < 2:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Target column '{target_col}' contains only {n_classes} distinct class ({unique_vals}). Classification requires at least 2 distinct classes.",
            )

        if n_classes == len(df):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Target column '{target_col}' has unique values for every row ({n_classes} classes). It appears to be an identifier rather than a category.",
            )

        # Load bundle to verify integrity
        try:
            bundle = load_csv_dataset(
                file_path=managed.file_path,
                target_column=target_col,
                dataset_name=managed.name,
            )
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Failed to load dataset with target '{target_col}': {str(e)}",
            )

        # Update managed dataset
        managed.selected_target = target_col
        managed.cached_bundle = bundle
        managed.cached_profile = None  # Invalidate cached profile on target change

        class_counts = {str(k): int(v) for k, v in target_series.value_counts().items()}
        class_labels = [str(c) for c in bundle.target_classes]

        return {
            "dataset_id": dataset_id,
            "target_column": target_col,
            "class_labels": class_labels,
            "class_counts": class_counts,
            "sample_count": len(bundle.X),
            "feature_count": len(bundle.feature_names),
            "feature_names": bundle.feature_names,
            "message": f"Target column '{target_col}' successfully configured ({n_classes} classes).",
        }

    def validate_dataset(
        self, dataset_id: str, target_column: Optional[str] = None
    ) -> CSVValidationResult:
        """Run CSV health audit on a registered dataset."""
        managed = self.get_dataset(dataset_id)
        if managed.source_type == "builtin":
            # Builtins are pre-validated
            bundle = load_dataset(managed.dataset_id)
            return CSVValidationResult(
                validation_status="VALID",
                filename=f"{managed.dataset_id}.csv",
                row_count=len(bundle.X),
                column_count=len(bundle.feature_names) + 1,
                selected_target=bundle.target_name,
                feature_columns=bundle.feature_names,
                numerical_columns=[k for k, v in bundle.feature_types.items() if v == "numerical"],
                categorical_columns=[k for k, v in bundle.feature_types.items() if v == "categorical"],
                target_class_distribution={str(k): int(v) for k, v in bundle.y.value_counts().items()},
                missing_value_summary={"total_missing_values": 0, "columns_with_missing": []},
                duplicate_summary={"duplicate_row_count": 0, "duplicate_feature_groups": []},
                constant_feature_summary={"zero_variance_features": [], "low_variance_features": []},
                warnings=[],
                errors=[],
                file_size_bytes=managed.file_size_bytes,
            )

        assert managed.file_path is not None
        target = target_column or managed.selected_target
        result = validate_csv_dataset(managed.file_path, target_column=target)
        return result

    def profile_dataset(
        self, dataset_id: str, correlation_threshold: float = 0.95
    ) -> Dict[str, Any]:
        """Compute full statistical profile for a registered dataset."""
        managed = self.get_dataset(dataset_id)
        if managed.source_type == "builtin":
            bundle = load_dataset(managed.dataset_id)
        else:
            if not managed.selected_target:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Target column must be selected before profiling uploaded dataset '{dataset_id}'. "
                           "Call POST /api/v1/datasets/select-target first.",
                )
            if managed.cached_bundle is not None:
                bundle = managed.cached_bundle
            else:
                assert managed.file_path is not None
                bundle = load_csv_dataset(
                    file_path=managed.file_path,
                    target_column=managed.selected_target,
                    dataset_name=managed.name,
                )
                managed.cached_bundle = bundle

        profile = profile_dataset(bundle, correlation_threshold=correlation_threshold)
        profile_dict = profile.to_dict()
        profile_dict["dataset_id"] = dataset_id
        profile_dict["target_column"] = managed.selected_target or getattr(bundle, "target_name", "target")
        profile_dict["validation_status"] = "VALID"
        return profile_dict

    def delete_dataset(self, dataset_id: str) -> bool:
        """Remove a managed dataset and delete its local storage file."""
        managed = self.get_dataset(dataset_id)
        if managed.source_type == "builtin":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Built-in benchmark dataset '{dataset_id}' cannot be deleted.",
            )

        # Delete physical file
        if managed.file_path and managed.file_path.exists():
            try:
                managed.file_path.unlink()
            except Exception as e:
                logger.warning("Could not delete file %s: %s", managed.file_path, e)

        # Remove from registry
        del self._registry[dataset_id]
        return True

    def cleanup_all_uploads(self) -> None:
        """Utility for test suites to purge all uploaded files and reset registry."""
        to_delete = [
            did for did, m in self._registry.items() if m.source_type == "upload"
        ]
        for did in to_delete:
            self.delete_dataset(did)

    def reset(self) -> None:
        """Reset internal catalog to pristine initial state (used in testing)."""
        self.cleanup_all_uploads()
        self._registry.clear()
        self._init_builtins()


# Global singleton dataset manager
dataset_manager = DatasetManager()


def get_dataset_manager() -> DatasetManager:
    """Retrieve the global DatasetManager singleton."""
    return dataset_manager


def reset_dataset_manager() -> DatasetManager:
    """Reset the global DatasetManager singleton, purging uploaded files."""
    dataset_manager.reset()
    return dataset_manager

