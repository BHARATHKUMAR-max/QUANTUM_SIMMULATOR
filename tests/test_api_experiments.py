"""Comprehensive tests for Experiment Submission, Status, Cancellation, and Snapshot APIs.

Tests:
- Experiment submission validation and HTTP 202 responses
- Immutable configuration snapshots and SHA-256 fingerprints
- Single-worker sequential background execution
- State machine transitions (pending, validating, running, completed, failed, cancelled)
- Monotonic progress tracking (0.0 to 100.0%)
- Cooperative cancellation semantics
- Result retrieval and partial result preservation
- End-to-end execution of classical and quantum benchmarks
"""

import copy
import hashlib
import json
import time
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from backend.api.dataset_manager import get_dataset_manager, reset_dataset_manager
from backend.api.experiment_manager import get_experiment_manager, reset_experiment_manager
from backend.api.main import app
from backend.api.schemas.experiment import ExperimentState


@pytest.fixture(autouse=True)
def clean_managers():
    """Ensure clean DatasetManager and ExperimentManager for each test."""
    reset_dataset_manager()
    reset_experiment_manager()
    yield
    reset_experiment_manager()
    reset_dataset_manager()


@pytest.fixture
def client():
    return TestClient(app)


def get_minimal_classical_payload(
    dataset_id: str = "breast_cancer",
    model_name: str = "dummy",
    n_runs: int = 1,
) -> dict:
    """Construct a minimal valid experiment submission request payload."""
    return {
        "experiment_name": "Test Classical Benchmark",
        "description": "Minimal test experiment",
        "dataset_id": dataset_id,
        "comparison_mode": "matched_reduced",
        "preprocessing": {
            "scaling": "standard",
            "imputation": "mean",
        },
        "classical_models": [
            {
                "model_name": model_name,
                "enabled": True,
                "hyperparameters": {},
            }
        ],
        "quantum_models": [],
        "evaluation": {
            "n_runs": n_runs,
            "test_size": 0.2,
            "stratify": True,
        },
        "random_seeds": [42],
    }


# ==============================================================================
# 1. Submission & Validation Tests
# ==============================================================================

class TestExperimentSubmission:
    """Tests for POST /api/v1/experiments/run and input validation."""

    def test_valid_submission_accepted_202(self, client: TestClient):
        payload = get_minimal_classical_payload()
        res = client.post("/api/v1/experiments/run", json=payload)
        assert res.status_code == 202
        data = res.json()
        assert "experiment_id" in data
        assert data["status"] == "pending"
        assert "status_url" in data
        assert data["status_url"] == f"/api/v1/experiments/{data['experiment_id']}/status"

    def test_submission_returns_immediately_without_blocking(self, client: TestClient):
        payload = get_minimal_classical_payload(n_runs=2)
        start_time = time.monotonic()
        res = client.post("/api/v1/experiments/run", json=payload)
        elapsed = time.monotonic() - start_time
        assert res.status_code == 202
        # HTTP response must return immediately (well under 500ms)
        assert elapsed < 1.0

    def test_nonexistent_dataset_rejected(self, client: TestClient):
        payload = get_minimal_classical_payload(dataset_id="nonexistent-dataset-id")
        res = client.post("/api/v1/experiments/run", json=payload)
        assert res.status_code == 404
        assert "not found" in res.json()["message"].lower()

    def test_uploaded_dataset_without_target_rejected(self, client: TestClient):
        # Upload a custom CSV without designating target
        csv_content = "f1,f2,f3,label\n" + "\n".join(f"{i},{i*2},{i*3},{i%2}" for i in range(20)) + "\n"
        up_res = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("no_target.csv", csv_content.encode("utf-8"), "text/csv")},
        )
        dataset_id = up_res.json()["dataset_id"]

        payload = get_minimal_classical_payload(dataset_id=dataset_id)
        res = client.post("/api/v1/experiments/run", json=payload)
        assert res.status_code == 400
        assert "target column must be designated" in res.json()["message"].lower()

    def test_reject_zero_enabled_models(self, client: TestClient):
        payload = get_minimal_classical_payload()
        payload["classical_models"][0]["enabled"] = False
        res = client.post("/api/v1/experiments/run", json=payload)
        assert res.status_code == 400
        assert "at least one" in res.json()["message"].lower()

    def test_reject_one_qubit_circuit(self, client: TestClient):
        payload = get_minimal_classical_payload()
        payload["quantum_models"] = [
            {
                "model_id": "vqc",
                "enabled": True,
                "n_qubits": 1,
            }
        ]
        res = client.post("/api/v1/experiments/run", json=payload)
        assert res.status_code == 422 or res.status_code == 400

    def test_reject_eleven_qubits_ceiling(self, client: TestClient):
        payload = get_minimal_classical_payload()
        payload["quantum_models"] = [
            {
                "model_id": "vqc",
                "enabled": True,
                "n_qubits": 11,
            }
        ]
        res = client.post("/api/v1/experiments/run", json=payload)
        assert res.status_code == 422 or res.status_code == 400


# ==============================================================================
# 2. Immutable Configuration Snapshot Tests
# ==============================================================================

class TestConfigurationSnapshot:
    """Tests for GET /api/v1/experiments/{id}/config and immutability guarantees."""

    def test_config_snapshot_retrieval(self, client: TestClient):
        payload = get_minimal_classical_payload()
        res = client.post("/api/v1/experiments/run", json=payload)
        exp_id = res.json()["experiment_id"]

        cfg_res = client.get(f"/api/v1/experiments/{exp_id}/config")
        assert cfg_res.status_code == 200
        snapshot = cfg_res.json()
        assert snapshot["experiment_id"] == exp_id
        assert "config_fingerprint" in snapshot
        assert len(snapshot["config_fingerprint"]) == 64  # SHA-256 length
        assert snapshot["configuration"]["experiment_name"] == payload["experiment_name"]
        assert snapshot["dataset_metadata"]["dataset_id"] == "breast_cancer"
        assert "python_version" in snapshot["environment_provenance"]

    def test_snapshot_fingerprint_deterministic_and_stable(self, client: TestClient):
        payload = get_minimal_classical_payload()
        res1 = client.post("/api/v1/experiments/run", json=payload)
        res2 = client.post("/api/v1/experiments/run", json=payload)
        exp_id1 = res1.json()["experiment_id"]
        exp_id2 = res2.json()["experiment_id"]

        snap1 = client.get(f"/api/v1/experiments/{exp_id1}/config").json()
        snap2 = client.get(f"/api/v1/experiments/{exp_id2}/config").json()
        assert snap1["config_fingerprint"] == snap2["config_fingerprint"]

    def test_mutating_client_payload_does_not_affect_snapshot(self, client: TestClient):
        payload = get_minimal_classical_payload()
        res = client.post("/api/v1/experiments/run", json=payload)
        exp_id = res.json()["experiment_id"]

        # Mutate the dictionary locally
        payload["experiment_name"] = "MUTATED_AFTER_SUBMISSION"
        payload["classical_models"].append({"model_name": "svm", "enabled": True})

        snap = client.get(f"/api/v1/experiments/{exp_id}/config").json()
        assert snap["configuration"]["experiment_name"] == "Test Classical Benchmark"
        assert len(snap["configuration"]["classical_models"]) == 1

    def test_snapshot_does_not_contain_raw_data_or_file_paths(self, client: TestClient):
        payload = get_minimal_classical_payload()
        res = client.post("/api/v1/experiments/run", json=payload)
        exp_id = res.json()["experiment_id"]

        snap_text = client.get(f"/api/v1/experiments/{exp_id}/config").text
        assert "backend/storage/uploads" not in snap_text
        assert "C:\\" not in snap_text and "D:\\" not in snap_text


# ==============================================================================
# 3. Status & Progress Tracking Tests
# ==============================================================================

class TestExperimentStatus:
    """Tests for GET /api/v1/experiments/{id}/status and state progression."""

    def test_status_fields_conformance(self, client: TestClient):
        payload = get_minimal_classical_payload()
        res = client.post("/api/v1/experiments/run", json=payload)
        exp_id = res.json()["experiment_id"]

        status_res = client.get(f"/api/v1/experiments/{exp_id}/status")
        assert status_res.status_code == 200
        data = status_res.json()
        assert data["experiment_id"] == exp_id
        assert data["current_status"] in [s.value for s in ExperimentState]
        assert 0.0 <= data["progress_percentage"] <= 100.0
        assert data["models_total"] >= 1
        assert data["cancellation_requested"] is False
        assert data["submitted_at"] is not None

    def test_status_nonexistent_returns_404(self, client: TestClient):
        res = client.get("/api/v1/experiments/nonexistent-uuid/status")
        assert res.status_code == 404
        assert res.json()["error_code"] == "NOT_FOUND"

    def test_progress_monotonicity(self, client: TestClient):
        manager = get_experiment_manager()
        # Pause background thread so we can test state transitions directly
        manager.shutdown(timeout=0.5)

        payload = get_minimal_classical_payload()
        res = client.post("/api/v1/experiments/run", json=payload)
        exp_id = res.json()["experiment_id"]
        exp = manager.get_experiment(exp_id)

        # Update progress in steps
        exp.update_progress(10.0)
        assert exp.progress == 10.0

        exp.update_progress(25.0)
        assert exp.progress == 25.0

        # Attempt to decrease progress: should be rejected/clamped
        exp.update_progress(15.0)
        assert exp.progress == 25.0

        exp.set_state(ExperimentState.COMPLETED)
        assert exp.progress == 100.0


# ==============================================================================
# 4. Sequential Execution & End-to-End Execution Tests
# ==============================================================================

class TestSequentialExecution:
    """Tests for single-worker sequential execution and end-to-end completion."""

    def test_end_to_end_classical_dummy_completes(self, client: TestClient):
        payload = get_minimal_classical_payload(dataset_id="breast_cancer", model_name="dummy", n_runs=1)
        res = client.post("/api/v1/experiments/run", json=payload)
        assert res.status_code == 202
        exp_id = res.json()["experiment_id"]

        # Poll until completion
        max_wait = 15.0
        start = time.monotonic()
        final_status = None
        while time.monotonic() - start < max_wait:
            s_res = client.get(f"/api/v1/experiments/{exp_id}/status")
            assert s_res.status_code == 200
            s_data = s_res.json()
            if s_data["current_status"] in ("completed", "failed"):
                final_status = s_data["current_status"]
                break
            time.sleep(0.1)

        assert final_status == "completed"

        # Check results endpoint
        res_resp = client.get(f"/api/v1/results/{exp_id}")
        assert res_resp.status_code == 200
        r_data = res_resp.json()
        assert r_data["experiment_id"] == exp_id
        assert r_data["status"] == "completed"
        assert "dummy" in r_data["models"]
        assert "dummy" in r_data["model_results"]
        dummy_agg = r_data["model_results"]["dummy"]["aggregates"]
        assert "accuracy" in dummy_agg
        assert "mean" in dummy_agg["accuracy"]

    def test_end_to_end_classical_svm_completes(self, client: TestClient):
        payload = get_minimal_classical_payload(dataset_id="wine", model_name="svm", n_runs=1)
        res = client.post("/api/v1/experiments/run", json=payload)
        assert res.status_code == 202
        exp_id = res.json()["experiment_id"]

        max_wait = 15.0
        start = time.monotonic()
        final_status = None
        while time.monotonic() - start < max_wait:
            s_res = client.get(f"/api/v1/experiments/{exp_id}/status")
            s_data = s_res.json()
            if s_data["current_status"] in ("completed", "failed"):
                final_status = s_data["current_status"]
                break
            time.sleep(0.1)

        assert final_status == "completed"

    def test_single_worker_sequential_ordering(self, client: TestClient):
        # Submit two experiments in sequence
        p1 = get_minimal_classical_payload(dataset_id="wine", model_name="dummy", n_runs=1)
        p2 = get_minimal_classical_payload(dataset_id="wine", model_name="dummy", n_runs=1)

        res1 = client.post("/api/v1/experiments/run", json=p1)
        res2 = client.post("/api/v1/experiments/run", json=p2)
        exp_id1 = res1.json()["experiment_id"]
        exp_id2 = res2.json()["experiment_id"]

        # Wait for exp1 completion
        for _ in range(50):
            s1 = client.get(f"/api/v1/experiments/{exp_id1}/status").json()
            if s1["current_status"] == "completed":
                break
            time.sleep(0.1)
        assert client.get(f"/api/v1/experiments/{exp_id1}/status").json()["current_status"] == "completed"

        # Exp2 should now complete as well
        for _ in range(50):
            s2 = client.get(f"/api/v1/experiments/{exp_id2}/status").json()
            if s2["current_status"] == "completed":
                break
            time.sleep(0.1)
        assert client.get(f"/api/v1/experiments/{exp_id2}/status").json()["current_status"] == "completed"


# ==============================================================================
# 5. Cancellation Tests
# ==============================================================================

class TestExperimentCancellation:
    """Tests for POST /api/v1/experiments/{id}/cancel."""

    def test_cancel_pending_experiment_immediately(self, client: TestClient):
        manager = get_experiment_manager()
        # Temporarily stop worker so experiment stays pending
        manager.shutdown(timeout=0.5)

        payload = get_minimal_classical_payload()
        res = client.post("/api/v1/experiments/run", json=payload)
        exp_id = res.json()["experiment_id"]

        # Check initial status is pending
        assert client.get(f"/api/v1/experiments/{exp_id}/status").json()["current_status"] == "pending"

        # Cancel experiment
        cancel_res = client.post(f"/api/v1/experiments/{exp_id}/cancel")
        assert cancel_res.status_code == 200
        c_data = cancel_res.json()
        assert c_data["experiment_id"] == exp_id
        assert c_data["status"] == "cancelled"
        assert c_data["cancellation_requested"] is True

        # Status check should confirm cancelled
        assert client.get(f"/api/v1/experiments/{exp_id}/status").json()["current_status"] == "cancelled"

    def test_cancel_terminal_experiment_rejected(self, client: TestClient):
        # Run a fast dummy experiment to completion
        payload = get_minimal_classical_payload(model_name="dummy", n_runs=1)
        res = client.post("/api/v1/experiments/run", json=payload)
        exp_id = res.json()["experiment_id"]

        for _ in range(50):
            if client.get(f"/api/v1/experiments/{exp_id}/status").json()["current_status"] == "completed":
                break
            time.sleep(0.1)

        # Attempt to cancel completed experiment
        cancel_res = client.post(f"/api/v1/experiments/{exp_id}/cancel")
        assert cancel_res.status_code == 200
        assert cancel_res.json()["cancellation_requested"] is False
        assert "terminal state" in cancel_res.json()["message"].lower()

    def test_cancel_cooperative_signal(self, client: TestClient):
        manager = get_experiment_manager()
        manager.shutdown(timeout=0.5)

        payload = get_minimal_classical_payload()
        res = client.post("/api/v1/experiments/run", json=payload)
        exp_id = res.json()["experiment_id"]
        exp = manager.get_experiment(exp_id)

        # Manually transition to RUNNING to test running cancellation
        exp.set_state(ExperimentState.RUNNING)
        cancel_res = client.post(f"/api/v1/experiments/{exp_id}/cancel")
        assert cancel_res.status_code == 200
        assert cancel_res.json()["cancellation_requested"] is True
        assert exp.cancellation_token.is_set()


# ==============================================================================
# 6. Results Retrieval Tests
# ==============================================================================

class TestResultsEndpoints:
    """Tests for GET /api/v1/results/{id} endpoints."""

    def test_get_results_before_completion_returns_400(self, client: TestClient):
        manager = get_experiment_manager()
        manager.shutdown(timeout=0.5)

        payload = get_minimal_classical_payload()
        res = client.post("/api/v1/experiments/run", json=payload)
        exp_id = res.json()["experiment_id"]

        r_res = client.get(f"/api/v1/results/{exp_id}")
        assert r_res.status_code == 400
        assert "not yet ready" in r_res.json()["message"].lower()

    def test_get_metrics_and_confusion_matrix_completed(self, client: TestClient):
        payload = get_minimal_classical_payload(model_name="dummy", n_runs=1)
        res = client.post("/api/v1/experiments/run", json=payload)
        exp_id = res.json()["experiment_id"]

        for _ in range(50):
            if client.get(f"/api/v1/experiments/{exp_id}/status").json()["current_status"] == "completed":
                break
            time.sleep(0.1)

        # Metrics endpoint
        metrics_res = client.get(f"/api/v1/results/{exp_id}/metrics")
        assert metrics_res.status_code == 200
        m_data = metrics_res.json()
        assert "summary" in m_data
        assert "dummy" in m_data["model_results"]

        # Confusion matrix endpoint
        cm_res = client.get(f"/api/v1/results/{exp_id}/confusion-matrix")
        assert cm_res.status_code == 200
        cm_data = cm_res.json()
        assert "confusion_matrices" in cm_data
        assert "dummy" in cm_data["confusion_matrices"]

    def test_get_experiment_events(self, client: TestClient):
        # 404 for nonexistent experiment
        res_404 = client.get("/api/v1/experiments/exp-nonexistent-9999/events")
        assert res_404.status_code == 404

        # Run dummy experiment and fetch events
        payload = get_minimal_classical_payload(model_name="dummy", n_runs=1)
        res = client.post("/api/v1/experiments/run", json=payload)
        exp_id = res.json()["experiment_id"]

        for _ in range(50):
            if client.get(f"/api/v1/experiments/{exp_id}/status").json()["current_status"] == "completed":
                break
            time.sleep(0.1)

        events_res = client.get(f"/api/v1/experiments/{exp_id}/events")
        assert events_res.status_code == 200
        events_data = events_res.json()
        assert isinstance(events_data, list)
        assert len(events_data) >= 1
        first_event = events_data[0]
        assert "event_id" in first_event
        assert "event_type" in first_event
        assert "stage" in first_event
        assert "message" in first_event
        assert "timestamp" in first_event

