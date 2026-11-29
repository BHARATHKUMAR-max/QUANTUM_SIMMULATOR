"""Comprehensive tests for Dataset API endpoints.

Tests:
- Built-in dataset discovery and metadata
- CSV dataset upload (valid numerical, mixed, UTF-8 BOM, empty, malformed, non-UTF8, oversized, unsupported extension, path traversal)
- Target column selection (binary, multiclass, invalid column, single-class, ID-like column, missing values)
- Dataset validation (built-in, uploaded with/without target, error reporting)
- Dataset profiling (built-in, uploaded with/without target, statistical fields)
- Dataset lifecycle (metadata retrieval, deletion and file cleanup, non-existent 404s)
"""

import codecs
import io
import os
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from backend.api.main import app
from backend.api.dataset_manager import get_dataset_manager, reset_dataset_manager


@pytest.fixture(autouse=True)
def clean_dataset_manager():
    """Ensure a clean DatasetManager instance before each test."""
    reset_dataset_manager()
    yield
    reset_dataset_manager()


@pytest.fixture
def client():
    return TestClient(app)


def generate_csv_content(n_rows: int = 20, n_features: int = 3, n_classes: int = 2) -> str:
    """Generate reproducible CSV text with sufficient rows (>= 15 required by validation engine)."""
    header = [f"f{i+1}" for i in range(n_features)] + ["label"]
    rows = [",".join(header)]
    for i in range(n_rows):
        feat_vals = [f"{(i + 1) * 0.1 * (j + 1):.2f}" for j in range(n_features)]
        label_val = f"class_{i % n_classes}"
        rows.append(",".join(feat_vals + [label_val]))
    return "\n".join(rows) + "\n"


# ==============================================================================
# 1. Built-in Datasets Tests
# ==============================================================================

class TestBuiltinDatasets:
    """Tests for discovering and retrieving built-in benchmark datasets."""

    def test_list_builtin_datasets(self, client: TestClient):
        res = client.get("/api/v1/datasets/builtin")
        assert res.status_code == 200
        datasets = res.json()
        assert len(datasets) == 2

        bc = next(d for d in datasets if d["dataset_id"] == "breast_cancer")
        assert bc["display_name"] == "Breast Cancer Wisconsin (Diagnostic)"
        assert bc["sample_count"] == 569
        assert bc["feature_count"] == 30
        assert bc["class_count"] == 2
        assert bc["target_name"] == "target"
        assert set(bc["target_classes"]) == {"malignant", "benign"}

        wine = next(d for d in datasets if d["dataset_id"] == "wine")
        assert wine["display_name"] == "Wine Recognition Dataset"
        assert wine["sample_count"] == 178
        assert wine["feature_count"] == 13
        assert wine["class_count"] == 3
        assert wine["target_name"] == "target"

    def test_get_builtin_metadata(self, client: TestClient):
        res = client.get("/api/v1/datasets/breast_cancer")
        assert res.status_code == 200
        data = res.json()
        assert data["dataset_id"] == "breast_cancer"
        assert data["source_type"] == "builtin"
        assert data["sample_count"] == 569
        assert data["feature_count"] == 30
        assert len(data["feature_names"]) == 30
        assert data["target_column"] == "target"
        assert data["class_count"] == 2
        assert "target_distribution" in data
        assert data["target_distribution"]["0"] == 212
        assert data["target_distribution"]["1"] == 357

    def test_get_builtin_wine_metadata(self, client: TestClient):
        res = client.get("/api/v1/datasets/wine")
        assert res.status_code == 200
        data = res.json()
        assert data["dataset_id"] == "wine"
        assert data["class_count"] == 3
        assert len(data["feature_names"]) == 13

    def test_builtin_cannot_be_deleted(self, client: TestClient):
        res = client.delete("/api/v1/datasets/breast_cancer")
        assert res.status_code == 400
        assert res.json()["error_code"] == "BAD_REQUEST"
        assert "cannot be deleted" in res.json()["message"]


# ==============================================================================
# 2. Upload Tests
# ==============================================================================

class TestDatasetUpload:
    """Tests for CSV dataset upload and security enforcement."""

    def test_upload_valid_numerical_csv(self, client: TestClient):
        csv_content = generate_csv_content(n_rows=20, n_features=3)
        res = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("experiment_data.csv", csv_content.encode("utf-8"), "text/csv")},
        )
        assert res.status_code == 201
        data = res.json()
        assert data["filename"] == "experiment_data.csv"
        assert data["row_count"] == 20
        assert data["column_count"] == 4
        assert data["column_names"] == ["f1", "f2", "f3", "label"]
        assert data["preview_rows"] == 5
        assert len(data["preview_data"]) == 5
        assert "dataset_id" in data

    def test_upload_mixed_types_csv(self, client: TestClient):
        lines = ["age,category,score,label"]
        for i in range(20):
            lines.append(f"{20 + i},{'A' if i % 2 == 0 else 'B'},{70.0 + i},{'pass' if i % 2 == 0 else 'fail'}")
        csv_content = "\n".join(lines) + "\n"

        res = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("mixed.csv", csv_content.encode("utf-8"), "text/csv")},
        )
        assert res.status_code == 201
        data = res.json()
        assert data["row_count"] == 20
        assert data["column_count"] == 4
        assert "int" in data["column_types"]["age"]
        assert data["column_types"]["category"] in ("str", "object", "string")

    def test_upload_utf8_bom_csv(self, client: TestClient):
        csv_text = generate_csv_content(n_rows=20)
        bom_bytes = codecs.BOM_UTF8 + csv_text.encode("utf-8")
        res = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("bom.csv", bom_bytes, "text/csv")},
        )
        assert res.status_code == 201
        data = res.json()
        assert "f1" in data["column_names"]
        assert data["row_count"] == 20

    def test_upload_empty_csv(self, client: TestClient):
        res = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("empty.csv", b"", "text/csv")},
        )
        assert res.status_code == 422
        assert res.json()["error_code"] == "UNPROCESSABLE_ENTITY"
        assert "empty" in res.json()["message"].lower()

    def test_upload_whitespace_only_csv(self, client: TestClient):
        res = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("spaces.csv", b"   \n\n  \t  \n", "text/csv")},
        )
        assert res.status_code == 422
        assert res.json()["error_code"] == "UNPROCESSABLE_ENTITY"

    def test_upload_malformed_csv(self, client: TestClient):
        # Header only, no data rows
        res = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("header_only.csv", b"col1,col2,col3\n", "text/csv")},
        )
        assert res.status_code == 422
        assert "no data rows" in res.json()["message"].lower()

    def test_upload_invalid_encoding(self, client: TestClient):
        # Non UTF-8 bytes
        invalid_bytes = b"\x80\x81\x82\xff\xfe random non-utf8 binary"
        res = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("bad_encoding.csv", invalid_bytes, "text/csv")},
        )
        assert res.status_code == 422
        assert "utf-8" in res.json()["message"].lower()

    def test_upload_unsupported_extensions(self, client: TestClient):
        for ext in [".txt", ".json", ".xlsx", ".exe", ".tsv"]:
            res = client.post(
                "/api/v1/datasets/upload",
                files={"file": (f"data{ext}", b"a,b,c\n1,2,3\n", "text/plain")},
            )
            assert res.status_code == 415
            assert res.json()["error_code"] == "UNSUPPORTED_MEDIA_TYPE"

    def test_upload_oversized_file(self, client: TestClient):
        with patch("backend.api.dataset_manager.settings.MAX_UPLOAD_SIZE_BYTES", 100):
            large_content = b"a,b,c\n" + (b"1,2,3\n" * 50)
            res = client.post(
                "/api/v1/datasets/upload",
                files={"file": ("large.csv", large_content, "text/csv")},
            )
            assert res.status_code == 413
            assert res.json()["error_code"] == "PAYLOAD_TOO_LARGE"

    def test_upload_path_traversal_filename(self, client: TestClient):
        csv_content = generate_csv_content(n_rows=20).encode("utf-8")
        res = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("../../../../etc/passwd.csv", csv_content, "text/csv")},
        )
        assert res.status_code == 201
        data = res.json()
        # Filename should be sanitized to basename
        assert data["filename"] == "passwd.csv"
        # Verify physical file is safely inside backend/storage/uploads
        manager = get_dataset_manager()
        meta = manager.get_dataset(data["dataset_id"])
        assert meta is not None
        file_path = Path(meta.file_path)
        assert ".." not in str(file_path)
        assert file_path.parent.resolve() == Path("backend/storage/uploads").resolve()


# ==============================================================================
# 3. Target Selection Tests
# ==============================================================================

class TestTargetSelection:
    """Tests for validating and selecting target columns on uploaded datasets."""

    @pytest.fixture
    def uploaded_dataset_id(self, client: TestClient):
        lines = ["id,feat1,feat2,label,single_val"]
        for i in range(20):
            label = "class_a" if i % 2 == 0 else "class_b"
            lines.append(f"{i+1},{10.0 + i},{20.0 + i},{label},constant_val")
        csv_content = "\n".join(lines) + "\n"

        res = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("test_targets.csv", csv_content.encode("utf-8"), "text/csv")},
        )
        assert res.status_code == 201
        return res.json()["dataset_id"]

    def test_select_valid_binary_target(self, client: TestClient, uploaded_dataset_id: str):
        payload = {"dataset_id": uploaded_dataset_id, "target_column": "label"}
        res = client.post("/api/v1/datasets/select-target", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert data["dataset_id"] == uploaded_dataset_id
        assert data["target_column"] == "label"
        assert data["class_count"] == 2
        assert set(data["target_classes"]) == {"class_a", "class_b"}
        assert data["target_distribution"]["class_a"] == 10
        assert data["target_distribution"]["class_b"] == 10
        assert data["feature_count"] == 4
        assert "label" not in data["feature_names"]

    def test_select_nonexistent_column(self, client: TestClient, uploaded_dataset_id: str):
        payload = {"dataset_id": uploaded_dataset_id, "target_column": "non_existent_column"}
        res = client.post("/api/v1/datasets/select-target", json=payload)
        assert res.status_code == 400
        assert res.json()["error_code"] == "BAD_REQUEST"
        assert "not found" in res.json()["message"].lower()

    def test_select_single_class_column(self, client: TestClient, uploaded_dataset_id: str):
        payload = {"dataset_id": uploaded_dataset_id, "target_column": "single_val"}
        res = client.post("/api/v1/datasets/select-target", json=payload)
        assert res.status_code == 400
        assert res.json()["error_code"] == "BAD_REQUEST"
        assert "at least 2" in res.json()["message"].lower()

    def test_select_id_column_as_target(self, client: TestClient, uploaded_dataset_id: str):
        payload = {"dataset_id": uploaded_dataset_id, "target_column": "id"}
        res = client.post("/api/v1/datasets/select-target", json=payload)
        assert res.status_code == 400
        assert res.json()["error_code"] == "BAD_REQUEST"
        assert "identifier" in res.json()["message"].lower() or "unique" in res.json()["message"].lower()

    def test_select_target_with_missing_values(self, client: TestClient):
        lines = ["f1,f2,target"]
        for i in range(20):
            target_val = "" if i == 5 else ("A" if i % 2 == 0 else "B")
            lines.append(f"{i*0.1:.1f},{i*0.2:.1f},{target_val}")
        csv_content = "\n".join(lines) + "\n"

        res = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("missing_target.csv", csv_content.encode("utf-8"), "text/csv")},
        )
        dataset_id = res.json()["dataset_id"]

        sel_res = client.post(
            "/api/v1/datasets/select-target",
            json={"dataset_id": dataset_id, "target_column": "target"},
        )
        assert sel_res.status_code == 400
        assert "missing" in sel_res.json()["message"].lower()

    def test_select_target_nonexistent_dataset(self, client: TestClient):
        payload = {"dataset_id": "non-existent-uuid", "target_column": "target"}
        res = client.post("/api/v1/datasets/select-target", json=payload)
        assert res.status_code == 404
        assert res.json()["error_code"] == "NOT_FOUND"


# ==============================================================================
# 4. Dataset Validation Tests
# ==============================================================================

class TestDatasetValidation:
    """Tests for validating datasets via csv_validator integration."""

    def test_validate_builtin_dataset(self, client: TestClient):
        payload = {"dataset_id": "breast_cancer"}
        res = client.post("/api/v1/datasets/validate", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert data["dataset_id"] == "breast_cancer"
        assert data["validation_status"] == "VALID"
        assert data["is_valid"] is True
        assert data["row_count"] == 569
        assert data["feature_count"] == 30
        assert len(data["errors"]) == 0

    def test_validate_uploaded_dataset_with_target(self, client: TestClient):
        csv_content = generate_csv_content(n_rows=20, n_features=2)
        res = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("valid.csv", csv_content.encode("utf-8"), "text/csv")},
        )
        dataset_id = res.json()["dataset_id"]

        val_res = client.post(
            "/api/v1/datasets/validate",
            json={"dataset_id": dataset_id, "target_column": "label"},
        )
        assert val_res.status_code == 200
        val_data = val_res.json()
        assert val_data["validation_status"] in ("VALID", "VALID_WITH_WARNINGS")
        assert val_data["is_valid"] is True
        assert val_data["row_count"] == 20
        assert val_data["feature_count"] == 2

    def test_validate_uploaded_without_target(self, client: TestClient):
        csv_content = generate_csv_content(n_rows=20, n_features=2)
        res = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("no_target.csv", csv_content.encode("utf-8"), "text/csv")},
        )
        dataset_id = res.json()["dataset_id"]

        # Validate without target_column
        val_res = client.post(
            "/api/v1/datasets/validate",
            json={"dataset_id": dataset_id},
        )
        assert val_res.status_code == 200
        val_data = val_res.json()
        assert val_data["validation_status"] == "INVALID"
        assert val_data["is_valid"] is False
        assert any(e["code"] == "TARGET_NOT_SPECIFIED" for e in val_data["errors"])

    def test_validate_nonexistent_dataset(self, client: TestClient):
        res = client.post(
            "/api/v1/datasets/validate",
            json={"dataset_id": "non-existent-uuid"},
        )
        assert res.status_code == 404


# ==============================================================================
# 5. Dataset Profiling Tests
# ==============================================================================

class TestDatasetProfiling:
    """Tests for dataset profiling endpoint."""

    def test_profile_builtin_breast_cancer(self, client: TestClient):
        payload = {"dataset_id": "breast_cancer"}
        res = client.post("/api/v1/datasets/profile", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert data["dataset_id"] == "breast_cancer"
        assert data["sample_count"] == 569
        assert data["validation_status"] == "VALID"
        assert len(data["feature_names"]) == 30
        assert "mean radius" in data["numerical_statistics"]
        stats = data["numerical_statistics"]["mean radius"]
        assert "mean" in stats and "std" in stats and "min" in stats and "max" in stats
        assert "highly_correlated_pairs" in data["correlation_matrix"]

    def test_profile_builtin_backward_compat(self, client: TestClient):
        # Support legacy source_type + dataset_name
        payload = {"source_type": "builtin", "dataset_name": "wine"}
        res = client.post("/api/v1/datasets/profile", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert data["dataset_id"] == "wine"
        assert data["sample_count"] == 178
        assert len(data["feature_names"]) == 13

    def test_profile_uploaded_with_target_selected(self, client: TestClient):
        csv_content = generate_csv_content(n_rows=20, n_features=3, n_classes=2)
        res = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("profile_me.csv", csv_content.encode("utf-8"), "text/csv")},
        )
        dataset_id = res.json()["dataset_id"]

        # Select target first
        client.post(
            "/api/v1/datasets/select-target",
            json={"dataset_id": dataset_id, "target_column": "label"},
        )

        # Profile
        prof_res = client.post(
            "/api/v1/datasets/profile",
            json={"dataset_id": dataset_id},
        )
        assert prof_res.status_code == 200
        prof_data = prof_res.json()
        assert prof_data["dataset_id"] == dataset_id
        assert prof_data["sample_count"] == 20
        assert prof_data["feature_names"] == ["f1", "f2", "f3"]
        assert "f1" in prof_data["numerical_statistics"]
        assert prof_data["class_distribution"]["class_0"] == 10
        assert prof_data["class_distribution"]["class_1"] == 10

    def test_profile_uploaded_without_target_fails(self, client: TestClient):
        csv_content = generate_csv_content(n_rows=20)
        res = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("no_target_profile.csv", csv_content.encode("utf-8"), "text/csv")},
        )
        dataset_id = res.json()["dataset_id"]

        # Profile before selecting target -> 400
        prof_res = client.post(
            "/api/v1/datasets/profile",
            json={"dataset_id": dataset_id},
        )
        assert prof_res.status_code == 400
        assert "target column must be selected" in prof_res.json()["message"].lower()

    def test_profile_nonexistent_dataset(self, client: TestClient):
        res = client.post(
            "/api/v1/datasets/profile",
            json={"dataset_id": "non-existent-uuid"},
        )
        assert res.status_code == 404


# ==============================================================================
# 6. Dataset Lifecycle & File Management Tests
# ==============================================================================

class TestDatasetLifecycle:
    """Tests for dataset metadata retrieval and file deletion."""

    def test_lifecycle_upload_inspect_delete(self, client: TestClient):
        csv_content = generate_csv_content(n_rows=20)
        res = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("lifecycle.csv", csv_content.encode("utf-8"), "text/csv")},
        )
        assert res.status_code == 201
        dataset_id = res.json()["dataset_id"]

        # Inspect metadata
        get_res = client.get(f"/api/v1/datasets/{dataset_id}")
        assert get_res.status_code == 200
        meta = get_res.json()
        assert meta["dataset_id"] == dataset_id
        assert meta["dataset_name"] is not None
        assert meta["sample_count"] == 20

        # Check physical file exists
        manager = get_dataset_manager()
        record = manager.get_dataset(dataset_id)
        assert record is not None
        disk_path = Path(record.file_path)
        assert disk_path.exists()

        # Delete dataset
        del_res = client.delete(f"/api/v1/datasets/{dataset_id}")
        assert del_res.status_code == 200
        del_data = del_res.json()
        assert del_data["deleted"] is True
        assert del_data["dataset_id"] == dataset_id

        # Physical file should be gone
        assert not disk_path.exists()

        # Subsequent GET should return 404
        assert client.get(f"/api/v1/datasets/{dataset_id}").status_code == 404

        # Subsequent DELETE should return 404
        assert client.delete(f"/api/v1/datasets/{dataset_id}").status_code == 404

    def test_get_nonexistent_dataset(self, client: TestClient):
        res = client.get("/api/v1/datasets/unknown-dataset-id")
        assert res.status_code == 404
        assert res.json()["error_code"] == "NOT_FOUND"

    def test_delete_nonexistent_dataset(self, client: TestClient):
        res = client.delete("/api/v1/datasets/unknown-dataset-id")
        assert res.status_code == 404
        assert res.json()["error_code"] == "NOT_FOUND"
