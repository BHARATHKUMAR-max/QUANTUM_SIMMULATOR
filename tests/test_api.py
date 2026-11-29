"""Integration and Smoke Tests for FastAPI Backend Application.

Tests application startup, root metadata, health checks, CORS policies,
router registrations, error handling, and placeholder endpoints.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.api.config import settings
from backend.api.main import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Create reusable FastAPI TestClient."""
    return TestClient(app)


class TestAppBasicsAndMetadata:
    """Smoke tests for application initialization and metadata endpoints."""

    def test_app_title_and_version(self):
        assert app.title == "QML Benchmark Studio API"
        assert app.version == "1.0.0"

    def test_root_endpoint(self, client: TestClient):
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["title"] == "QML Benchmark Studio API"
        assert data["version"] == "1.0.0"
        assert "/docs" in data["docs_url"]
        assert "/health" in data["health_url"]
        assert "timestamp" in data

    def test_health_endpoint_root(self, client: TestClient):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["app_name"] == "QML Benchmark Studio API"
        assert data["version"] == "1.0.0"
        assert "capabilities" in data
        assert data["capabilities"]["pennylane_installed"] is True
        assert data["capabilities"]["max_simulated_qubits"] == 10

    def test_versioned_health_endpoint(self, client: TestClient):
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["version"] == "1.0.0"

    def test_openapi_docs_accessible(self, client: TestClient):
        docs_res = client.get("/docs")
        assert docs_res.status_code == 200
        openapi_res = client.get("/openapi.json")
        assert openapi_res.status_code == 200
        spec = openapi_res.json()
        assert spec["info"]["title"] == "QML Benchmark Studio API"


class TestCORSPolicies:
    """Tests verifying CORS headers for Vite frontend and unauthorized origins."""

    def test_cors_vite_localhost_allowed(self, client: TestClient):
        headers = {
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        }
        res = client.options("/health", headers=headers)
        assert res.headers.get("access-control-allow-origin") == "http://localhost:5173"
        assert "GET" in res.headers.get("access-control-allow-methods", "")

    def test_cors_vite_ip_allowed(self, client: TestClient):
        headers = {
            "Origin": "http://127.0.0.1:5173",
            "Access-Control-Request-Method": "POST",
        }
        res = client.options("/api/v1/experiments/validate-config", headers=headers)
        assert res.headers.get("access-control-allow-origin") == "http://127.0.0.1:5173"

    def test_cors_unauthorized_origin_rejected(self, client: TestClient):
        headers = {
            "Origin": "http://malicious-external-site.com",
            "Access-Control-Request-Method": "GET",
        }
        res = client.options("/health", headers=headers)
        # Unauthorized origin must not receive Access-Control-Allow-Origin matching its header
        assert res.headers.get("access-control-allow-origin") != "http://malicious-external-site.com"


class TestDatasetEndpoints:
    """Tests for dataset discovery and profiling endpoints."""

    def test_list_builtin_datasets(self, client: TestClient):
        res = client.get("/api/v1/datasets/builtin")
        assert res.status_code == 200
        datasets = res.json()
        assert len(datasets) == 2
        names = {d["dataset_id"] for d in datasets}
        assert names == {"breast_cancer", "wine"}

        # Verify Breast Cancer metadata
        bc = next(d for d in datasets if d["dataset_id"] == "breast_cancer")
        assert bc["sample_count"] == 569
        assert bc["feature_count"] == 30
        assert bc["class_count"] == 2

        # Verify Wine metadata
        wine = next(d for d in datasets if d["dataset_id"] == "wine")
        assert wine["sample_count"] == 178
        assert wine["feature_count"] == 13
        assert wine["class_count"] == 3

    def test_profile_builtin_dataset(self, client: TestClient):
        payload = {"source_type": "builtin", "dataset_name": "breast_cancer"}
        res = client.post("/api/v1/datasets/profile", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert data["dataset_id"] == "breast_cancer"
        assert data["sample_count"] == 569
        assert data["validation_status"] == "VALID"
        assert len(data["feature_names"]) == 30

    def test_dataset_upload_and_select_target(self, client: TestClient):
        rows = ["feature1,feature2,label"] + [f"{i * 0.1:.2f},{i * 0.2:.2f},{i % 2}" for i in range(20)]
        csv_content = "\n".join(rows) + "\n"
        res = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("test_smoke.csv", csv_content.encode("utf-8"), "text/csv")},
        )
        assert res.status_code == 201
        data = res.json()
        assert "dataset_id" in data
        assert data["filename"] == "test_smoke.csv"
        assert data["row_count"] == 20
        assert data["column_count"] == 3
        dataset_id = data["dataset_id"]

        # Select target
        sel_res = client.post(
            "/api/v1/datasets/select-target",
            json={"dataset_id": dataset_id, "target_column": "label"},
        )
        assert sel_res.status_code == 200
        sel_data = sel_res.json()
        assert sel_data["target_column"] == "label"
        assert sel_data["class_count"] == 2
        assert sel_data["feature_count"] == 2


class TestExperimentEndpoints:
    """Tests for experiment validation and execution endpoints."""

    def test_validate_valid_experiment_config(self, client: TestClient):
        payload = {
            "experiment_name": "VQC vs Classical Benchmark",
            "description": "Benchmark testing 4 qubits against SVM",
            "comparison_mode": "matched_reduced",
            "dataset": {
                "source_type": "builtin",
                "dataset_name": "breast_cancer",
            },
            "preprocessing": {
                "scaling": "standard",
                "imputation": "mean",
                "feature_selection_method": "mutual_info",
                "k_features": 4,
            },
            "classical_models": [
                {
                    "model_id": "svm",
                    "enabled": True,
                    "hyperparameters": {"kernel": "rbf", "C": 1.0},
                }
            ],
            "quantum_models": [
                {
                    "model_id": "vqc",
                    "enabled": True,
                    "n_qubits": 4,
                    "circuit_depth": 2,
                    "entanglement": "linear",
                    "optimizer": "adam",
                    "learning_rate": 0.01,
                    "epochs": 20,
                }
            ],
            "evaluation": {
                "test_size": 0.2,
                "stratified": True,
                "n_seeds": 3,
            },
        }
        res = client.post("/api/v1/experiments/validate-config", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert data["valid"] is True
        assert data["models_configured"] == 2
        assert data["classical_count"] == 1
        assert data["quantum_count"] == 1

    def test_validate_config_rejects_empty_models(self, client: TestClient):
        payload = {
            "experiment_name": "No Models Config",
            "dataset": {"source_type": "builtin", "dataset_name": "wine"},
            "preprocessing": {"scaling": "standard", "imputation": "mean"},
            "classical_models": [],
            "quantum_models": [],
        }
        res = client.post("/api/v1/experiments/validate-config", json=payload)
        assert res.status_code == 400
        assert "at least one" in res.json()["message"].lower()

    def test_experiment_run_and_status(self, client: TestClient):
        payload = {
            "experiment_name": "Run Test",
            "dataset": {"source_type": "builtin", "dataset_name": "wine"},
            "preprocessing": {"scaling": "standard", "imputation": "mean"},
            "classical_models": [{"model_id": "dummy", "enabled": True}],
        }
        res = client.post("/api/v1/experiments/run", json=payload)
        assert res.status_code == 202
        data = res.json()
        assert "experiment_id" in data
        assert data["status"] == "pending"
        exp_id = data["experiment_id"]

        status_res = client.get(f"/api/v1/experiments/{exp_id}/status")
        assert status_res.status_code == 200
        status_data = status_res.json()
        assert status_data["experiment_id"] == exp_id
        assert status_data["current_status"] in ("pending", "validating", "running", "completed")


class TestTrainabilityAndExportEndpoints:
    """Tests for trainability inspection and export placeholders."""

    def test_trainability_visualizations_manifest(self, client: TestClient):
        res = client.get("/api/v1/trainability/visualizations")
        # If manifest exists on disk, returns 200 and chart count
        assert res.status_code in (200, 404)
        if res.status_code == 200:
            manifest = res.json()
            assert "charts" in manifest
            assert len(manifest["charts"]) == 6

    def test_qubit_scaling_summary_endpoint(self, client: TestClient):
        res = client.get("/api/v1/trainability/qubit-scaling-summary")
        assert res.status_code in (200, 404)
        if res.status_code == 200:
            data = res.json()
            assert "per_qubit_comparison" in data

    def test_depth_entanglement_summary_endpoint(self, client: TestClient):
        res = client.get("/api/v1/trainability/depth-entanglement-summary")
        assert res.status_code in (200, 404)
        if res.status_code == 200:
            data = res.json()
            assert "matched_comparisons_by_depth" in data

    def test_trainability_sweep_placeholder(self, client: TestClient):
        res = client.post("/api/v1/trainability/sweep")
        assert res.status_code == 501

    def test_export_report_placeholder(self, client: TestClient):
        res = client.post("/api/v1/exports/report")
        assert res.status_code == 501

    def test_results_endpoint_nonexistent(self, client: TestClient):
        res = client.get("/api/v1/results/exp-12345")
        assert res.status_code == 404
