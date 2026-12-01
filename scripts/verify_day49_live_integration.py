"""Live End-to-End HTTP Integration Verification for Day 49.

Exercises the complete lifecycle from Experiment Configuration:
1. Discovering datasets via API.
2. Validating full configuration via POST /api/v1/experiments/validate-config.
3. Submitting experiment via POST /api/v1/experiments/run.
4. Monitoring progress telemetry and status.
5. Verifying configuration snapshot and SHA-256 fingerprint.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient
from backend.api.main import app

def run_live_day49_verification():
    print("=" * 70)
    print("STARTING DAY 49 LIVE EXPERIMENT CONFIGURATION VERIFICATION")
    print("=" * 70)

    with TestClient(app) as client:
        # Step 1: Discover Datasets
        print("\n[Step 1] Verifying Dataset Discovery (/api/v1/datasets/builtin)...")
        res_datasets = client.get("/api/v1/datasets/builtin")
        assert res_datasets.status_code == 200, f"Failed: {res_datasets.text}"
        datasets = res_datasets.json()
        assert len(datasets) >= 2
        print(f"  -> Discovered {len(datasets)} built-in datasets:")
        for d in datasets:
            print(f"     * {d['display_name']} ({d['dataset_id']}) - {d['sample_count']} samples, {d['feature_count']} features")

        # Step 2: Validate Full Experiment Configuration (Pre-flight validation)
        print("\n[Step 2] Verifying Server-Side Pre-Flight Validation (/api/v1/experiments/validate-config)...")
        valid_payload = {
            "experiment_name": "Day 49 Live Integration Benchmark",
            "name": "Day 49 Live Integration Benchmark",
            "description": "Integration test validating frontend-backend payload contract",
            "dataset_id": "breast_cancer",
            "comparison_mode": "matched_reduced",
            "preprocessing": {
                "scaling": "standard",
                "imputation": "mean",
                "feature_selection_method": "none"
            },
            "classical_models": [
                {
                    "model_id": "dummy",
                    "model_name": "dummy",
                    "enabled": True,
                    "hyperparameters": {"strategy": "most_frequent", "random_state": 42}
                },
                {
                    "model_id": "svm",
                    "model_name": "svm",
                    "enabled": True,
                    "hyperparameters": {"kernel": "rbf", "C": 1.0, "gamma": "scale", "probability": False, "random_state": 42}
                }
            ],
            "quantum_models": [
                {
                    "model_id": "vqc",
                    "enabled": True,
                    "n_qubits": 4,
                    "circuit_depth": 2,
                    "entanglement": "linear",
                    "rotation_gates": "RX+RY+RZ",
                    "feature_encoding": "angle",
                    "optimizer": "adam",
                    "learning_rate": 0.01,
                    "epochs": 10,
                    "batch_size": 16,
                    "random_seed": 42,
                    "device_name": "default.qubit",
                    "regularization_c": 1.0
                }
            ],
            "evaluation": {
                "test_size": 0.2,
                "stratified": True,
                "random_seed": 42,
                "n_seeds": 2,
                "cv_folds": None,
                "metrics": ["accuracy", "balanced_accuracy", "f1_macro"]
            },
            "random_seeds": [42, 101]
        }

        val_res = client.post("/api/v1/experiments/validate-config", json=valid_payload)
        assert val_res.status_code == 200, f"Validation failed: {val_res.status_code} {val_res.text}"
        val_data = val_res.json()
        assert val_data["valid"] is True
        print(f"  -> Validation Passed: {val_data['message']}")
        print(f"  -> Configured Models: {val_data['models_configured']} (Classical: {val_data['classical_count']}, Quantum: {val_data['quantum_count']})")

        # Step 3: Verify Server-Side Rejection of Invalid Constraints
        print("\n[Step 3] Verifying Guardrail Rejections (1 qubit, 12 qubits, 5 layers)...")
        # 1 qubit
        invalid_1q = dict(valid_payload)
        invalid_1q["quantum_models"] = [{"model_id": "vqc", "enabled": True, "n_qubits": 1, "circuit_depth": 2}]
        res_1q = client.post("/api/v1/experiments/validate-config", json=invalid_1q)
        assert res_1q.status_code in (400, 422), f"Expected rejection, got {res_1q.status_code}"
        print(f"  -> 1 Qubit Rejected: HTTP {res_1q.status_code}")

        # 12 qubits
        invalid_12q = dict(valid_payload)
        invalid_12q["quantum_models"] = [{"model_id": "vqc", "enabled": True, "n_qubits": 12, "circuit_depth": 2}]
        res_12q = client.post("/api/v1/experiments/validate-config", json=invalid_12q)
        assert res_12q.status_code in (400, 422)
        print(f"  -> 12 Qubits Rejected: HTTP {res_12q.status_code}")

        # Depth 5
        invalid_depth = dict(valid_payload)
        invalid_depth["quantum_models"] = [{"model_id": "vqc", "enabled": True, "n_qubits": 4, "circuit_depth": 5}]
        res_depth = client.post("/api/v1/experiments/validate-config", json=invalid_depth)
        assert res_depth.status_code in (400, 422)
        print(f"  -> Depth 5 Rejected: HTTP {res_depth.status_code}")

        # Step 4: Submit Valid Experiment Asynchronously
        print("\n[Step 4] Submitting Valid Experiment to Background Sequential Worker (/api/v1/experiments/run)...")
        run_res = client.post("/api/v1/experiments/run", json=valid_payload)
        assert run_res.status_code == 202, f"Submission failed: {run_res.status_code} {run_res.text}"
        sub_data = run_res.json()
        exp_id = sub_data["experiment_id"]
        print(f"  -> Accepted (HTTP 202): ID {exp_id}")
        print(f"  -> Initial Status: {sub_data['status']}")
        print(f"  -> Status URL: {sub_data['status_url']}")

        # Step 5: Poll Status & Telemetry
        print("\n[Step 5] Polling Status & Telemetry (/api/v1/experiments/{id}/status)...")
        status_res = client.get(f"/api/v1/experiments/{exp_id}/status")
        assert status_res.status_code == 200
        st = status_res.json()
        print(f"  -> Active Status: {st['current_status']}")
        print(f"  -> Progress: {st['progress_percentage']}%")

        # Step 6: Verify Immutable Snapshot & Provenance
        print("\n[Step 6] Verifying Snapshot & Provenance (/api/v1/experiments/{id}/config)...")
        snap_res = client.get(f"/api/v1/experiments/{exp_id}/config")
        assert snap_res.status_code == 200
        snap = snap_res.json()
        assert snap["config_fingerprint"] is not None
        assert len(snap["config_fingerprint"]) == 64
        print(f"  -> SHA-256 Fingerprint: {snap['config_fingerprint'][:16]}...")
        print(f"  -> Dataset Metadata: {snap['dataset_metadata']}")
        print(f"  -> Runtime Provenance: {snap['environment_provenance']}")
        assert snap["environment_provenance"]["pennylane_version"] == "0.45.1"
        assert snap["environment_provenance"]["scikit_learn_version"] == "1.9.1"

    print("\n" + "=" * 70)
    print("ALL DAY 49 LIVE CONFIGURATION & SUBMISSION FLOWS VERIFIED SUCCESSFULLY")
    print("=" * 70)

if __name__ == "__main__":
    run_live_day49_verification()
