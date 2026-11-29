"""Tests for Experiment JSON and CSV Exports APIs.

Validates /api/v1/exports/{id}/json and /api/v1/exports/{id}/csv,
including response headers, tabular formatting, formula injection mitigation,
and persistence survival.
"""

import csv
import io
import json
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
def export_client() -> Generator[TestClient, None, None]:
    """Provide TestClient wired to an isolated temporary SQLite database."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "test_api_exports.db"
        repo = ExperimentRepository(db_path=db_path)
        repo.initialize_database()

        manager = get_experiment_manager()
        manager.reset(repository=repo)

        with TestClient(app) as client:
            yield client

        manager.shutdown(timeout=1.0)
        manager.reset(repository=None)


class TestExportAPIs:
    """Test JSON and CSV exports for completed experiments."""

    def _submit_and_complete(self, client: TestClient, name: str) -> str:
        payload = {
            "experiment_name": name,
            "description": "Export verification test",
            "dataset_id": "breast_cancer",
            "classical_models": [{"model_name": "dummy", "enabled": True, "hyperparameters": {"strategy": "most_frequent"}}],
            "quantum_models": [],
            "evaluation": {"n_runs": 1},
        }
        resp = client.post("/api/v1/experiments/run", json=payload)
        assert resp.status_code == 202
        exp_id = resp.json()["experiment_id"]

        start = time.time()
        while time.time() - start < 10.0:
            status_resp = client.get(f"/api/v1/experiments/{exp_id}/status")
            if status_resp.status_code == 200 and status_resp.json()["status"] in ("completed", "failed", "cancelled"):
                return exp_id
            time.sleep(0.05)
        pytest.fail(f"Experiment {exp_id} did not complete in time")

    def test_json_export_structure_and_headers(self, export_client: TestClient):
        """Verify JSON export contains all required sections and headers."""
        exp_id = self._submit_and_complete(export_client, "JSON Export Test")

        resp = export_client.get(f"/api/v1/exports/{exp_id}/json")
        assert resp.status_code == 200
        assert "application/json" in resp.headers["content-type"]
        assert f'filename="experiment_{exp_id}.json"' in resp.headers["content-disposition"]
        assert resp.headers.get("x-experiment-id") == exp_id

        data = resp.json()
        assert data["export_schema_version"] == "1.0.0"
        assert "exported_at" in data
        assert data["experiment"]["experiment_id"] == exp_id
        assert data["experiment"]["status"] == "completed"
        assert len(data["config_fingerprint"]) == 64
        assert "classical_models" in data["config_snapshot"]
        assert len(data["runs"]) == 1
        assert len(data["aggregates"]) == 1
        assert len(data["events"]) >= 1

    def test_csv_export_structure_and_headers(self, export_client: TestClient):
        """Verify CSV export contains correct headers and tabular row values."""
        exp_id = self._submit_and_complete(export_client, "CSV Export Test")

        resp = export_client.get(f"/api/v1/exports/{exp_id}/csv")
        assert resp.status_code == 200
        assert "text/csv" in resp.headers["content-type"]
        assert f'filename="experiment_{exp_id}_runs.csv"' in resp.headers["content-disposition"]

        reader = csv.reader(io.StringIO(resp.text))
        rows = list(reader)
        assert len(rows) >= 2  # header + 1 run row

        header = rows[0]
        assert "experiment_id" in header
        assert "model_name" in header
        assert "accuracy" in header
        assert "training_seconds" in header

        run_row = rows[1]
        exp_id_idx = header.index("experiment_id")
        model_idx = header.index("model_name")
        acc_idx = header.index("accuracy")

        assert run_row[exp_id_idx] == exp_id
        assert run_row[model_idx] == "dummy"
        assert float(run_row[acc_idx]) > 0.0

    def test_csv_formula_injection_mitigation(self, export_client: TestClient):
        """Verify user-controlled inputs with spreadsheet formula prefixes (=, +, -, @) are sanitized."""
        # Submit experiment with formula in name
        malicious_name = "=SUM(1+1)*cmd|' /C calc'!A0"
        exp_id = self._submit_and_complete(export_client, malicious_name)

        resp = export_client.get(f"/api/v1/exports/{exp_id}/csv")
        assert resp.status_code == 200

        reader = csv.reader(io.StringIO(resp.text))
        rows = list(reader)
        header = rows[0]
        name_idx = header.index("experiment_name")

        exported_name = rows[1][name_idx]
        # Must be prefixed with a single quote "'"
        assert exported_name.startswith("'=")

    def test_exports_nonexistent_experiment_return_404(self, export_client: TestClient):
        """Verify non-existent experiment IDs return 404 for both exports."""
        fake_id = "00000000-0000-0000-0000-000000000000"
        assert export_client.get(f"/api/v1/exports/{fake_id}/json").status_code == 404
        assert export_client.get(f"/api/v1/exports/{fake_id}/csv").status_code == 404

    def test_exports_survive_manager_reset(self, export_client: TestClient):
        """Verify exports work seamlessly when reconstructed directly from SQLite."""
        exp_id = self._submit_and_complete(export_client, "Export Survival Test")

        manager = get_experiment_manager()
        # Wipe in-memory dictionary
        with manager._registry_lock:
            manager._experiments.clear()

        # JSON export directly from SQLite
        json_resp = export_client.get(f"/api/v1/exports/{exp_id}/json")
        assert json_resp.status_code == 200
        assert json_resp.json()["experiment"]["experiment_id"] == exp_id

        # CSV export directly from SQLite
        csv_resp = export_client.get(f"/api/v1/exports/{exp_id}/csv")
        assert csv_resp.status_code == 200
        assert exp_id in csv_resp.text
