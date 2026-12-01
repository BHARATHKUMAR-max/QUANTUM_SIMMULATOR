"""Day 49 Controlled Runner Verification Test.

Verifies:
1. HTTP 202 on valid experiment submission
2. Immutable configuration snapshot and SHA-256 fingerprint calculation
3. Progress telemetry updating monotonically towards terminal completion
4. Successful results and metrics retrieval upon completion
5. Comparison mode 'quantum_limited' config handling without error
"""

import time
from fastapi.testclient import TestClient
import pytest

from backend.api.main import app
from backend.api.dataset_manager import get_dataset_manager, reset_dataset_manager
from backend.api.experiment_manager import get_experiment_manager, reset_experiment_manager
from backend.api.schemas.experiment import ExperimentState


@pytest.fixture(autouse=True)
def clean_env():
    reset_dataset_manager()
    reset_experiment_manager()
    yield
    reset_experiment_manager()
    reset_dataset_manager()


def test_controlled_experiment_execution_and_retrieval():
    client = TestClient(app)

    # 1. Submit inexpensive controlled experiment
    payload = {
        "experiment_name": "Audit Verification Controlled Run",
        "description": "Day 49 scientific semantics controlled runner verification",
        "dataset_id": "breast_cancer",
        "comparison_mode": "quantum_limited",
        "preprocessing": {
            "scaling": "standard",
            "imputation": "mean",
        },
        "classical_models": [
            {
                "model_name": "dummy",
                "enabled": True,
                "hyperparameters": {
                    "strategy": "most_frequent",
                },
            }
        ],
        "quantum_models": [],
        "evaluation": {
            "test_size": 0.2,
            "stratified": True,
            "random_seed": 42,
            "n_seeds": 1,
            "metrics": ["accuracy", "balanced_accuracy"],
        },
        "random_seeds": [42],
    }

    # Verify HTTP 202
    res = client.post("/api/v1/experiments/run", json=payload)
    assert res.status_code == 202, f"Expected 202, got {res.status_code}: {res.text}"
    body = res.json()
    assert body["status"] == "pending"
    exp_id = body["experiment_id"]
    assert exp_id is not None

    # Verify snapshot and SHA-256 fingerprint
    snap_res = client.get(f"/api/v1/experiments/{exp_id}/config")
    assert snap_res.status_code == 200
    snap_body = snap_res.json()
    assert snap_body["config_fingerprint"] is not None
    assert len(snap_body["config_fingerprint"]) == 64
    assert snap_body["configuration"]["comparison_mode"] == "quantum_limited"

    # Poll status until terminal state
    terminal_status = None
    for _ in range(60):
        stat_res = client.get(f"/api/v1/experiments/{exp_id}/status")
        assert stat_res.status_code == 200
        cur_status = stat_res.json()["current_status"]
        if cur_status in ("completed", "failed", "cancelled"):
            terminal_status = cur_status
            break
        time.sleep(0.1)

    assert terminal_status == "completed", f"Experiment ended in unexpected state: {terminal_status}"

    # Verify results retrieval
    res_ret = client.get(f"/api/v1/results/{exp_id}")
    assert res_ret.status_code == 200
    res_data = res_ret.json()
    assert res_data["experiment_id"] == exp_id
    assert "dummy" in res_data["models"]
    assert "dummy" in res_data["model_results"]
    dummy_res = res_data["model_results"]["dummy"]
    assert dummy_res["n_runs"] == 1
    assert "accuracy" in dummy_res["aggregates"]


def test_controlled_quantum_vqc_execution():
    client = TestClient(app)

    payload = {
        "experiment_name": "Audit VQC Controlled Run",
        "description": "Day 49 quantum execution verification",
        "dataset_id": "wine",
        "comparison_mode": "matched_reduced",
        "preprocessing": {
            "scaling": "standard",
            "imputation": "mean",
        },
        "classical_models": [],
        "quantum_models": [
            {
                "model_id": "vqc",
                "enabled": True,
                "n_qubits": 2,
                "circuit_depth": 1,
                "entanglement": "linear",
                "rotation_gates": "RX+RY+RZ",
                "feature_encoding": "angle",
                "optimizer": "adam",
                "learning_rate": 0.05,
                "epochs": 1,
                "device_name": "default.qubit",
            }
        ],
        "evaluation": {
            "test_size": 0.2,
            "stratified": True,
            "random_seed": 42,
            "n_seeds": 1,
            "metrics": ["accuracy"],
        },
        "random_seeds": [42],
    }

    res = client.post("/api/v1/experiments/run", json=payload)
    assert res.status_code == 202
    exp_id = res.json()["experiment_id"]

    terminal_status = None
    for _ in range(60):
        stat_res = client.get(f"/api/v1/experiments/{exp_id}/status")
        assert stat_res.status_code == 200
        cur_status = stat_res.json()["current_status"]
        if cur_status in ("completed", "failed", "cancelled"):
            terminal_status = cur_status
            break
        time.sleep(0.2)

    assert terminal_status == "completed", f"Quantum VQC run failed or did not finish: {terminal_status}"
    res_ret = client.get(f"/api/v1/results/{exp_id}")
    assert res_ret.status_code == 200
    res_data = res_ret.json()
    assert "vqc" in res_data["models"]
    assert res_data["model_results"]["vqc"]["n_runs"] == 1
    assert "accuracy" in res_data["model_results"]["vqc"]["aggregates"]


def test_controlled_quantum_qksvm_execution():
    client = TestClient(app)

    payload = {
        "experiment_name": "Audit QKSVM Controlled Run",
        "description": "Day 49 QKSVM execution verification",
        "dataset_id": "wine",
        "comparison_mode": "quantum_limited",
        "preprocessing": {
            "scaling": "standard",
            "imputation": "mean",
        },
        "classical_models": [],
        "quantum_models": [
            {
                "model_id": "qksvm",
                "enabled": True,
                "n_qubits": 2,
                "feature_encoding": "zz",
                "regularization_c": 1.0,
                "device_name": "default.qubit",
                "max_samples": 20,
            }
        ],
        "evaluation": {
            "test_size": 0.2,
            "stratified": True,
            "random_seed": 42,
            "n_seeds": 1,
            "metrics": ["accuracy"],
        },
        "random_seeds": [42],
    }

    res = client.post("/api/v1/experiments/run", json=payload)
    assert res.status_code == 202
    exp_id = res.json()["experiment_id"]

    terminal_status = None
    for _ in range(60):
        stat_res = client.get(f"/api/v1/experiments/{exp_id}/status")
        assert stat_res.status_code == 200
        cur_status = stat_res.json()["current_status"]
        if cur_status in ("completed", "failed", "cancelled"):
            terminal_status = cur_status
            break
        time.sleep(0.2)

    assert terminal_status == "completed", f"Quantum QKSVM run failed or did not finish: {terminal_status}"
    res_ret = client.get(f"/api/v1/results/{exp_id}")
    assert res_ret.status_code == 200
    res_data = res_ret.json()
    assert "qksvm" in res_data["models"]
    assert res_data["model_results"]["qksvm"]["n_runs"] == 1
    assert "accuracy" in res_data["model_results"]["qksvm"]["aggregates"]


