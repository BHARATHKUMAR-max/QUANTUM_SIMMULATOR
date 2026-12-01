"""Tests for Trainability API Endpoints (Day 51).

Verifies the HTTP contracts for:
- Available experiment groups (/api/v1/trainability/experiments)
- Filtered gradient trial records (/api/v1/trainability/gradients)
- Qubit-scaling causal cone audit (/api/v1/trainability/qubit-scaling)
- Depth and entanglement matched-parameter audit (/api/v1/trainability/depth-entanglement)
- Repeated initialization distributions (/api/v1/trainability/initializations)
- VQC loss convergence histories (/api/v1/trainability/convergence)
- Interactive visualizations manifest (/api/v1/trainability/visualizations)
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.api.main import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


class TestTrainabilityRoutes:
    """Suite verifying trainability API endpoints."""

    def test_get_trainability_experiments(self, client: TestClient):
        response = client.get("/api/v1/trainability/experiments")
        assert response.status_code == 200
        data = response.json()
        assert "total_groups" in data
        assert data["total_groups"] >= 4
        group_ids = [g["group_id"] for g in data["groups"]]
        assert "qubit_scaling" in group_ids
        assert "depth_entanglement" in group_ids
        assert "initialization" in group_ids
        assert "vqc_convergence" in group_ids

    def test_get_gradient_trials_unfiltered(self, client: TestClient):
        response = client.get("/api/v1/trainability/gradients")
        assert response.status_code == 200
        data = response.json()
        assert "total_matching" in data
        assert data["total_matching"] == 390  # 150 (Day 39) + 240 (Day 40)
        assert len(data["trials"]) == 390
        first_trial = data["trials"][0]
        assert "gradient_l2_norm" in first_trial
        assert "gradient_variance" in first_trial
        assert "causally_active_count" in first_trial

    def test_get_gradient_trials_filtered_qubits(self, client: TestClient):
        response = client.get("/api/v1/trainability/gradients?n_qubits=4")
        assert response.status_code == 200
        data = response.json()
        assert data["total_matching"] == 30
        for trial in data["trials"]:
            assert trial["n_qubits"] == 4
            assert trial["causally_active_count"] == 8

    def test_get_gradient_trials_filtered_depth_and_entanglement(self, client: TestClient):
        response = client.get("/api/v1/trainability/gradients?depth=3&entanglement=circular")
        assert response.status_code == 200
        data = response.json()
        assert data["total_matching"] == 30
        for trial in data["trials"]:
            assert trial["depth"] == 3
            assert trial["entanglement"] == "circular"

    def test_get_qubit_scaling(self, client: TestClient):
        response = client.get("/api/v1/trainability/qubit-scaling")
        assert response.status_code == 200
        data = response.json()
        assert "audit_metadata" in data
        assert "per_qubit_comparison" in data
        comparison = data["per_qubit_comparison"]
        for q in ("2", "4", "6", "8", "10"):
            assert q in comparison
            assert comparison[q]["causally_active_parameters"] == 8
            assert comparison[q]["total_parameters"] == 3 * int(q) * 2  # 3 * n * depth(2)

    def test_get_depth_entanglement(self, client: TestClient):
        response = client.get("/api/v1/trainability/depth-entanglement")
        assert response.status_code == 200
        data = response.json()
        assert "matched_comparisons_by_depth" in data
        assert "configurations" in data
        matched = data["matched_comparisons_by_depth"]
        assert "2" in matched
        assert "3" in matched
        assert "4" in matched
        assert matched["2"]["common_active_count"] == 6

    def test_get_initializations(self, client: TestClient):
        response = client.get("/api/v1/trainability/initializations")
        assert response.status_code == 200
        data = response.json()
        assert "total_configurations" in data
        assert "configurations" in data
        assert data["total_initializations"] == 390
        assert len(data["configurations"]) >= 10

    def test_get_vqc_convergence(self, client: TestClient):
        response = client.get("/api/v1/trainability/convergence")
        assert response.status_code == 200
        data = response.json()
        assert "runs" in data
        assert len(data["runs"]) == 6  # 3 seeds breast_cancer + 3 seeds wine
        for r in data["runs"]:
            assert len(r["train_loss_history"]) == 30
            assert len(r["val_loss_history"]) == 30
            assert r["optimizer"] == "adam"

    def test_get_visualizations_manifest(self, client: TestClient):
        response = client.get("/api/v1/trainability/visualizations")
        assert response.status_code == 200
        data = response.json()
        assert "charts" in data
        assert len(data["charts"]) == 6

    def test_run_sweep_not_implemented(self, client: TestClient):
        response = client.post("/api/v1/trainability/sweep")
        assert response.status_code == 501
