"""
scripts/smoke_test_experiment_api.py
Live HTTP smoke test for Day 45 Experiment Submission, Status, Cancellation and Results APIs.
Spins up Uvicorn in a background thread or process and executes real HTTP requests.
"""

import sys
import os
import time
import threading

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import uvicorn
import httpx

from backend.api.main import app

def run_smoke_test():
    host = "127.0.0.1"
    port = 8765
    base_url = f"http://{host}:{port}"
    
    server_config = uvicorn.Config(app=app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(server_config)
    
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    
    # Wait for server to come online
    client = httpx.Client(base_url=base_url, timeout=30.0)
    server_online = False
    for _ in range(50):
        try:
            resp = client.get("/health")
            if resp.status_code == 200:
                server_online = True
                break
        except Exception:
            time.sleep(0.1)
            
    if not server_online:
        print("ERROR: Uvicorn server failed to come online.")
        sys.exit(1)
        
    print("[PASS] Uvicorn server online at", base_url)
    
    try:
        # 1. Health check
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200, f"Health check failed: {resp.text}"
        data = resp.json()
        assert data.get("status") == "healthy"
        print("[PASS] Health check verified.")

        # 2. Submit experiment (dummy classifier)
        payload = {
            "name": "Live Smoke Test Experiment",
            "description": "Validation of Day 45 live API endpoints",
            "dataset": {
                "dataset_name": "breast_cancer",
                "test_size": 0.2,
                "random_state": 42
            },
            "preprocessing": {
                "scaling": "standard",
                "imputation": "mean"
            },
            "classical_models": [
                {
                    "model_id": "dummy",
                    "enabled": True,
                    "hyperparameters": {"strategy": "most_frequent"}
                }
            ],
            "quantum_models": [],
            "evaluation": {
                "metrics": ["accuracy", "f1"],
                "cv_folds": 2,
                "n_runs": 1
            }
        }
        
        t0 = time.time()
        submit_resp = client.post("/api/v1/experiments/run", json=payload)
        submit_elapsed = time.time() - t0
        
        assert submit_resp.status_code == 202, f"Expected 202, got {submit_resp.status_code}: {submit_resp.text}"
        submit_data = submit_resp.json()
        exp_id = submit_data["experiment_id"]
        assert exp_id is not None
        assert submit_data["status"] in ("pending", "running")
        print(f"[PASS] Experiment submitted immediately ({submit_elapsed*1000:.1f}ms): {exp_id}")

        # 3. Poll status until complete
        max_wait = 15.0
        start_wait = time.time()
        final_status = None
        while time.time() - start_wait < max_wait:
            st_resp = client.get(f"/api/v1/experiments/{exp_id}/status")
            assert st_resp.status_code == 200
            st_data = st_resp.json()
            if st_data["status"] in ("completed", "failed", "cancelled"):
                final_status = st_data
                break
            time.sleep(0.1)

        assert final_status is not None, "Experiment timed out"
        assert final_status["status"] == "completed", f"Experiment ended in {final_status['status']}: {final_status.get('error')}"
        assert final_status["progress_pct"] == 100.0
        print(f"[PASS] Experiment completed successfully. Progress: {final_status['progress_pct']}%")

        # 4. Check configuration snapshot
        cfg_resp = client.get(f"/api/v1/experiments/{exp_id}/config")
        assert cfg_resp.status_code == 200
        cfg_data = cfg_resp.json()
        assert cfg_data["experiment_id"] == exp_id
        assert len(cfg_data["fingerprint"]) == 64
        assert cfg_data["config_snapshot"]["name"] == "Live Smoke Test Experiment"
        print(f"[PASS] Config snapshot verified (SHA-256: {cfg_data['fingerprint'][:16]}...)")

        # 5. Check results endpoints
        res_resp = client.get(f"/api/v1/results/{exp_id}")
        assert res_resp.status_code == 200
        res_data = res_resp.json()
        assert res_data["experiment_id"] == exp_id
        assert "dummy" in res_data["results"]
        print(f"[PASS] Result endpoint returned {len(res_data['results'])} model results.")

        metrics_resp = client.get(f"/api/v1/results/{exp_id}/metrics")
        assert metrics_resp.status_code == 200
        metrics_data = metrics_resp.json()
        assert "dummy" in metrics_data["metrics"]
        print(f"[PASS] Metrics endpoint verified: {metrics_data['metrics']['dummy']}")

        cm_resp = client.get(f"/api/v1/results/{exp_id}/confusion-matrix")
        assert cm_resp.status_code == 200
        cm_data = cm_resp.json()
        assert "dummy" in cm_data["confusion_matrices"]
        print("[PASS] Confusion matrix endpoint verified.")

        # 6. Check history and detail endpoints
        hist_resp = client.get("/api/v1/experiments/history?page=1&page_size=10")
        assert hist_resp.status_code == 200
        hist_data = hist_resp.json()
        assert hist_data["total"] >= 1
        print(f"[PASS] History endpoint verified (Total experiments: {hist_data['total']}).")

        detail_resp = client.get(f"/api/v1/experiments/{exp_id}")
        assert detail_resp.status_code == 200
        assert detail_resp.json()["experiment_id"] == exp_id
        print(f"[PASS] Experiment detail endpoint verified.")

        runs_resp = client.get(f"/api/v1/experiments/{exp_id}/runs")
        assert runs_resp.status_code == 200
        assert len(runs_resp.json()) >= 1
        print(f"[PASS] Experiment runs endpoint verified ({len(runs_resp.json())} runs).")

        aggs_resp = client.get(f"/api/v1/experiments/{exp_id}/aggregates")
        assert aggs_resp.status_code == 200
        assert len(aggs_resp.json()) >= 1
        print(f"[PASS] Experiment aggregates endpoint verified.")

        # 7. Check JSON and CSV export endpoints
        json_exp_resp = client.get(f"/api/v1/exports/{exp_id}/json")
        assert json_exp_resp.status_code == 200
        json_exp_data = json_exp_resp.json()
        assert json_exp_data["export_schema_version"] == "1.0.0"
        assert json_exp_data["experiment"]["experiment_id"] == exp_id
        print(f"[PASS] JSON export verified (schema {json_exp_data['export_schema_version']}).")

        csv_exp_resp = client.get(f"/api/v1/exports/{exp_id}/csv")
        assert csv_exp_resp.status_code == 200
        assert "text/csv" in csv_exp_resp.headers["content-type"]
        assert "experiment_id" in csv_exp_resp.text
        assert "dummy" in csv_exp_resp.text
        print(f"[PASS] CSV export verified ({len(csv_exp_resp.text.splitlines())} lines).")

        # 8. Cancellation test
        payload_cancel = dict(payload)
        payload_cancel["name"] = "To Be Cancelled"
        payload_cancel["evaluation"] = {"metrics": ["accuracy"], "n_runs": 10}
        
        cancel_sub = client.post("/api/v1/experiments/run", json=payload_cancel)
        assert cancel_sub.status_code == 202
        cancel_id = cancel_sub.json()["experiment_id"]

        cancel_resp = client.post(f"/api/v1/experiments/{cancel_id}/cancel")
        assert cancel_resp.status_code == 200
        cancel_data = cancel_resp.json()
        assert cancel_data["experiment_id"] == cancel_id
        assert cancel_data["cancellation_requested"] is True
        print(f"[PASS] Cancellation requested successfully: status={cancel_data['status']}, cancellation_requested={cancel_data['cancellation_requested']}")

        # Verify it transitions to cancelled
        halted = False
        for _ in range(30):
            c_st = client.get(f"/api/v1/experiments/{cancel_id}/status").json()
            if c_st["status"] in ("cancelled", "completed"):
                halted = True
                print(f"[PASS] Experiment reached terminal state: {c_st['status']}")
                break
            time.sleep(0.1)
        assert halted, "Experiment did not halt after cancellation request"

        print("\nAll live HTTP API smoke tests PASSED successfully!")
    finally:
        server.should_exit = True
        client.close()

if __name__ == "__main__":
    run_smoke_test()
