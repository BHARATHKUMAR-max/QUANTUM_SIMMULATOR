"""Tests for Experiment History and Persistent Retrieval APIs.

Validates /api/v1/experiments/history pagination, filtering, sorting,
and /runs, /aggregates, and /{id} detail endpoints.
"""

from pathlib import Path
import tempfile
import time
from typing import Generator
import pytest
from fastapi.testclient import TestClient

from backend.api.experiment_manager import get_experiment_manager
from backend.api.main import app
from backend.storage.experiment_repository import ExperimentRepository


@pytest.fixture
def test_client_with_db() -> Generator[TestClient, None, None]:
    """Provide TestClient wired to an isolated temporary SQLite database."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "test_api_history.db"
        repo = ExperimentRepository(db_path=db_path)
        repo.initialize_database()

        manager = get_experiment_manager()
        manager.reset(repository=repo)

        with TestClient(app) as client:
            yield client

        manager.shutdown(timeout=1.0)
        manager.reset(repository=None)


class TestExperimentHistoryAPI:
    """Test listing, pagination, filtering, and detail endpoints for experiment history."""

    def _submit_dummy_experiment(self, client: TestClient, name: str, dataset_id: str = "breast_cancer") -> str:
        payload = {
            "experiment_name": name,
            "dataset_id": dataset_id,
            "classical_models": [{"model_name": "dummy", "enabled": True, "hyperparameters": {"strategy": "most_frequent"}}],
            "quantum_models": [],
            "evaluation": {"n_runs": 1},
        }
        resp = client.post("/api/v1/experiments/run", json=payload)
        assert resp.status_code == 202
        return resp.json()["experiment_id"]

    def _wait_for_completion(self, client: TestClient, exp_id: str, max_wait: float = 10.0) -> None:
        start = time.time()
        while time.time() - start < max_wait:
            resp = client.get(f"/api/v1/experiments/{exp_id}/status")
            if resp.status_code == 200:
                data = resp.json()
                if data["status"] in ("completed", "failed", "cancelled"):
                    return
            time.sleep(0.05)
        pytest.fail(f"Experiment {exp_id} did not finish within {max_wait}s")

    def test_empty_history(self, test_client_with_db: TestClient):
        """Verify empty database returns empty items list and total 0."""
        resp = test_client_with_db.get("/api/v1/experiments/history")
        assert resp.status_code == 200
        data = resp.json()
        assert data["items"] == []
        assert data["total"] == 0
        assert data["page"] == 1
        assert data["total_pages"] == 0

    def test_submission_and_history_appearance(self, test_client_with_db: TestClient):
        """Verify submitted experiment immediately appears in history."""
        exp_id = self._submit_dummy_experiment(test_client_with_db, "History Visibility Exp")
        self._wait_for_completion(test_client_with_db, exp_id)

        resp = test_client_with_db.get("/api/v1/experiments/history")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1
        item = data["items"][0]
        assert item["experiment_id"] == exp_id
        assert item["experiment_name"] == "History Visibility Exp"
        assert item["dataset_id"] == "breast_cancer"
        assert item["status"] == "completed"
        assert "dummy" in item["models"]

    def test_pagination(self, test_client_with_db: TestClient):
        """Verify page and page_size behavior across multiple experiments."""
        for i in range(5):
            exp_id = self._submit_dummy_experiment(test_client_with_db, f"Pagination Exp {i}")
            self._wait_for_completion(test_client_with_db, exp_id)

        # Page 1 with size 2
        resp = test_client_with_db.get("/api/v1/experiments/history?page=1&page_size=2")
        assert resp.status_code == 200
        d1 = resp.json()
        assert len(d1["items"]) == 2
        assert d1["total"] == 5
        assert d1["total_pages"] == 3

        # Page 3 with size 2 (1 remaining item)
        resp3 = test_client_with_db.get("/api/v1/experiments/history?page=3&page_size=2")
        assert resp3.status_code == 200
        d3 = resp3.json()
        assert len(d3["items"]) == 1

    def test_filtering_by_status_and_dataset(self, test_client_with_db: TestClient):
        """Verify filtering by status and dataset_id."""
        exp1 = self._submit_dummy_experiment(test_client_with_db, "Exp BC", dataset_id="breast_cancer")
        self._wait_for_completion(test_client_with_db, exp1)

        exp2 = self._submit_dummy_experiment(test_client_with_db, "Exp Wine", dataset_id="wine")
        self._wait_for_completion(test_client_with_db, exp2)

        # Filter by dataset breast_cancer
        resp_bc = test_client_with_db.get("/api/v1/experiments/history?dataset_id=breast_cancer")
        assert resp_bc.status_code == 200
        items_bc = resp_bc.json()["items"]
        assert len(items_bc) == 1
        assert items_bc[0]["experiment_id"] == exp1

        # Filter by dataset wine
        resp_wine = test_client_with_db.get("/api/v1/experiments/history?dataset_id=wine")
        assert resp_wine.status_code == 200
        items_wine = resp_wine.json()["items"]
        assert len(items_wine) == 1
        assert items_wine[0]["experiment_id"] == exp2

        # Filter by status completed
        resp_comp = test_client_with_db.get("/api/v1/experiments/history?status=completed")
        assert resp_comp.status_code == 200
        assert resp_comp.json()["total"] == 2

        # Filter by nonexistent status
        resp_failed = test_client_with_db.get("/api/v1/experiments/history?status=failed")
        assert resp_failed.status_code == 200
        assert resp_failed.json()["total"] == 0

    def test_experiment_detail_endpoint(self, test_client_with_db: TestClient):
        """Verify GET /api/v1/experiments/{id} returns comprehensive detail."""
        exp_id = self._submit_dummy_experiment(test_client_with_db, "Detail Test Exp")
        self._wait_for_completion(test_client_with_db, exp_id)

        resp = test_client_with_db.get(f"/api/v1/experiments/{exp_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["experiment_id"] == exp_id
        assert data["experiment_name"] == "Detail Test Exp"
        assert data["status"] == "completed"
        assert len(data["config_fingerprint"]) == 64
        assert data["configuration"]["classical_models"][0]["model_name"] == "dummy"

    def test_experiment_runs_and_aggregates_endpoints(self, test_client_with_db: TestClient):
        """Verify GET /runs and GET /aggregates return saved execution metrics."""
        exp_id = self._submit_dummy_experiment(test_client_with_db, "Runs API Test Exp")
        self._wait_for_completion(test_client_with_db, exp_id)

        # Fetch runs
        runs_resp = test_client_with_db.get(f"/api/v1/experiments/{exp_id}/runs")
        assert runs_resp.status_code == 200
        runs_data = runs_resp.json()
        assert len(runs_data) == 1
        assert runs_data[0]["model_name"] == "dummy"
        assert "accuracy" in runs_data[0]["metrics"]
        assert runs_data[0]["status"] == "completed"

        # Fetch aggregates
        aggs_resp = test_client_with_db.get(f"/api/v1/experiments/{exp_id}/aggregates")
        assert aggs_resp.status_code == 200
        aggs_data = aggs_resp.json()
        assert len(aggs_data) == 1
        assert aggs_data[0]["model_name"] == "dummy"
        assert "accuracy" in aggs_data[0]["metrics_aggregates"]
        assert aggs_data[0]["successful_runs"] == 1

    def test_nonexistent_experiment_endpoints_return_404(self, test_client_with_db: TestClient):
        """Verify unknown experiment UUIDs return 404 on all endpoints."""
        fake_id = "00000000-0000-0000-0000-000000000000"
        assert test_client_with_db.get(f"/api/v1/experiments/{fake_id}").status_code == 404
        assert test_client_with_db.get(f"/api/v1/experiments/{fake_id}/runs").status_code == 404
        assert test_client_with_db.get(f"/api/v1/experiments/{fake_id}/aggregates").status_code == 404

    def test_experiment_survives_in_memory_reset(self, test_client_with_db: TestClient):
        """Verify that clearing in-memory registry does not lose completed experiment history."""
        exp_id = self._submit_dummy_experiment(test_client_with_db, "Survival Test Exp")
        self._wait_for_completion(test_client_with_db, exp_id)

        manager = get_experiment_manager()
        # Wipe in-memory dictionary directly to simulate server restart with same SQLite DB
        with manager._registry_lock:
            manager._experiments.clear()

        # Query detail - must reconstruct seamlessly from SQLite
        resp = test_client_with_db.get(f"/api/v1/experiments/{exp_id}")
        assert resp.status_code == 200
        assert resp.json()["experiment_id"] == exp_id
        assert resp.json()["status"] == "completed"

        # Query history - must list it from SQLite
        hist_resp = test_client_with_db.get("/api/v1/experiments/history")
        assert hist_resp.status_code == 200
        assert hist_resp.json()["total"] == 1
