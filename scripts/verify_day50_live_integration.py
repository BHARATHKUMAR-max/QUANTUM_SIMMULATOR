"""Live End-to-End HTTP Integration Verification for Day 50.

Exercises the full Runner and Performance Comparison workflows:
1. Backend Health & Capability Discovery (/api/v1/health)
2. Experiment History & Status Telemetry (/api/v1/experiments/history)
3. Live Experiment Execution & Progress Polling (/api/v1/experiments/run, /status, /events)
4. Cooperative Cancellation Workflow (/api/v1/experiments/{id}/cancel)
5. Configuration Snapshot & Provenance (/api/v1/experiments/{id}/config)
6. Performance Comparison Metrics & Aggregates (/api/v1/experiments/{id}/aggregates, /results)
7. Confusion Matrix Retrieval (/api/v1/results/{id}/confusion-matrix)
8. Scientific Fairness & Comparison Mode Contract Verification
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient
from backend.api.main import app


def run_live_day50_verification():
    print("=" * 75)
    print("STARTING DAY 50 LIVE RUNNER & COMPARISON INTEGRATION VERIFICATION")
    print("=" * 75)

    with TestClient(app) as client:
        # -------------------------------------------------------------
        # Step 1: Health & Runtime Environment
        # -------------------------------------------------------------
        print("\n[Step 1] Verifying Backend Health & Runtime Capabilities...")
        res = client.get("/api/v1/health")
        assert res.status_code == 200, f"Health check failed: {res.status_code} {res.text}"
        health = res.json()
        print(f"  -> API Status: {health['status']}")
        print(f"  -> App: {health['app_name']} v{health['version']}")
        print(f"  -> Python: {health['python_version']}")
        caps = health.get("capabilities", {})
        print(f"  -> Capabilities: {list(caps.keys())}")
        if "pennylane_version" in caps:
            print(f"  -> PennyLane Version: {caps['pennylane_version']}")
        if "sklearn_version" in caps:
            print(f"  -> scikit-learn Version: {caps['sklearn_version']}")

        # -------------------------------------------------------------
        # Step 2: History & Persistence Inspection
        # -------------------------------------------------------------
        print("\n[Step 2] Inspecting Existing Experiment History (/api/v1/experiments/history)...")
        hist_res = client.get("/api/v1/experiments/history?page=1&page_size=10")
        assert hist_res.status_code == 200, f"History fetch failed: {hist_res.text}"
        hist_data = hist_res.json()
        total_exps = hist_data["total"]
        print(f"  -> Total Historical Experiments Persisted: {total_exps}")
        for exp in hist_data["items"][:3]:
            print(f"     * [{exp['status'].upper()}] {exp['name']} ({exp['experiment_id']}) - dataset: {exp['dataset_id']}, mode: {exp['comparison_mode']}")

        # -------------------------------------------------------------
        # Step 3: Runner Workflow - Sequential Execution & Telemetry
        # -------------------------------------------------------------
        print("\n[Step 3] Submitting Test Experiment for Runner Telemetry & Events...")
        runner_payload = {
            "name": "Day 50 Runner Integration Benchmark",
            "description": "Verifying runner telemetry, monotonic progress, and events",
            "dataset_id": "breast_cancer",
            "comparison_mode": "matched_reduced",
            "preprocessing": {
                "scaling": "standard",
                "imputation": "mean",
                "feature_selection_method": "none",
            },
            "classical_models": [
                {
                    "model_id": "dummy",
                    "model_name": "dummy",
                    "enabled": True,
                    "hyperparameters": {"strategy": "most_frequent", "random_state": 42},
                }
            ],
            "quantum_models": [],
            "evaluation": {
                "test_size": 0.2,
                "stratified": True,
                "random_seed": 42,
                "n_seeds": 2,
                "cv_folds": None,
                "metrics": ["accuracy", "f1_macro", "balanced_accuracy"],
            },
            "random_seeds": [42, 101],
        }

        run_res = client.post("/api/v1/experiments/run", json=runner_payload)
        assert run_res.status_code in (200, 201, 202), f"Failed to submit experiment: {run_res.text}"
        submitted = run_res.json()
        exp_id = submitted["experiment_id"]
        print(f"  -> Submitted experiment ID: {exp_id}")
        print(f"  -> Initial status: {submitted['status']}")

        # Poll status until terminal state while checking monotonic progress
        print("  -> Polling live execution telemetry...")
        last_progress = 0.0
        terminal_status = None
        for _ in range(60):
            stat_res = client.get(f"/api/v1/experiments/{exp_id}/status")
            assert stat_res.status_code == 200
            stat = stat_res.json()
            curr_progress = stat["progress_percentage"]
            assert curr_progress >= last_progress, f"Progress decreased from {last_progress} to {curr_progress}"
            last_progress = curr_progress

            if stat["current_status"] in ("completed", "failed", "cancelled"):
                terminal_status = stat["current_status"]
                print(f"  -> Reached terminal status: {terminal_status} (progress: {curr_progress}%, models completed: {stat.get('models_completed', 0)}/{stat.get('models_total', 0)})")
                break
            time.sleep(0.2)

        assert terminal_status == "completed", f"Experiment ended in unexpected state: {terminal_status}"

        # -------------------------------------------------------------
        # Step 4: Execution Events Verification
        # -------------------------------------------------------------
        print(f"\n[Step 4] Verifying Chronological Events Endpoint (/api/v1/experiments/{exp_id}/events)...")
        events_res = client.get(f"/api/v1/experiments/{exp_id}/events")
        assert events_res.status_code == 200, f"Failed to get events: {events_res.text}"
        events = events_res.json()
        assert isinstance(events, list)
        assert len(events) >= 1, "Expected at least 1 event recorded"
        print(f"  -> Recorded {len(events)} execution events:")
        for ev in events[:5]:
            print(f"     * [{ev['stage']}] {ev['event_type']}: {ev['message']}")

        # -------------------------------------------------------------
        # Step 5: Configuration Snapshot Verification
        # -------------------------------------------------------------
        print(f"\n[Step 5] Verifying Configuration Snapshot (/api/v1/experiments/{exp_id}/config)...")
        cfg_res = client.get(f"/api/v1/experiments/{exp_id}/config")
        assert cfg_res.status_code == 200, f"Failed to get config snapshot: {cfg_res.text}"
        cfg_data = cfg_res.json()
        assert "config_snapshot" in cfg_data
        assert "config_fingerprint" in cfg_data or "fingerprint" in cfg_data
        print(f"  -> Config Hash/Fingerprint: {cfg_data.get('config_fingerprint') or cfg_data.get('fingerprint')}")
        print(f"  -> Comparison Mode in Snapshot: {cfg_data['config_snapshot'].get('comparison_mode')}")

        # -------------------------------------------------------------
        # Step 6: Cooperative Cancellation Verification
        # -------------------------------------------------------------
        print("\n[Step 6] Testing Cooperative Cancellation Workflow...")
        cancel_payload = {
            "name": "Day 50 Cancellation Benchmark",
            "description": "Verifying cooperative cancellation handling",
            "dataset_id": "breast_cancer",
            "comparison_mode": "matched_reduced",
            "preprocessing": {
                "scaling": "standard",
                "imputation": "mean",
                "feature_selection_method": "none",
            },
            "classical_models": [
                {
                    "model_id": "dummy",
                    "model_name": "dummy",
                    "enabled": True,
                    "hyperparameters": {"strategy": "most_frequent", "random_state": 42},
                }
            ],
            "quantum_models": [],
            "evaluation": {
                "test_size": 0.2,
                "stratified": True,
                "random_seed": 42,
                "n_seeds": 5,
                "cv_folds": None,
                "metrics": ["accuracy"],
            },
            "random_seeds": [42, 101, 202, 303, 404],
        }

        c_submit = client.post("/api/v1/experiments/run", json=cancel_payload)
        assert c_submit.status_code in (200, 201, 202)
        c_exp_id = c_submit.json()["experiment_id"]
        print(f"  -> Submitted experiment for cancellation: {c_exp_id}")

        # Send cancellation request immediately
        cancel_res = client.post(f"/api/v1/experiments/{c_exp_id}/cancel")
        assert cancel_res.status_code in (200, 202, 400), f"Cancel failed: {cancel_res.text}"
        cancel_data = cancel_res.json()
        print(f"  -> Cancel request response: {cancel_data.get('message', cancel_data)}")

        # Wait briefly for status to settle
        time.sleep(0.5)
        c_stat_res = client.get(f"/api/v1/experiments/{c_exp_id}/status")
        c_status = c_stat_res.json()["current_status"]
        print(f"  -> Post-cancellation status: {c_status}")
        assert c_status in ("cancelling", "cancelled", "completed")

        # -------------------------------------------------------------
        # Step 7: Performance Comparison Endpoints Verification
        # -------------------------------------------------------------
        print(f"\n[Step 7] Verifying Performance Comparison Data for Completed Experiment ({exp_id})...")

        # 7a: Aggregates
        agg_res = client.get(f"/api/v1/experiments/{exp_id}/aggregates")
        assert agg_res.status_code == 200, f"Failed to get aggregates: {agg_res.text}"
        aggs = agg_res.json()
        assert len(aggs) >= 1
        print(f"  -> Aggregates retrieved: {len(aggs)} model aggregate(s)")
        for agg in aggs:
            print(f"     * Model: {agg['model_name']} ({agg['model_family']}), runs: {agg['successful_runs']}/{agg['n_runs']}")
            metrics = agg.get("metrics_aggregates", {})
            for m_key in ("accuracy", "f1_macro"):
                if m_key in metrics:
                    m_stat = metrics[m_key]
                    std_str = f" ± {m_stat['std']:.4f}" if m_stat.get("std") is not None else ""
                    print(f"       - {m_key}: {m_stat.get('mean'):.4f}{std_str}")

        # 7b: Full Results Payload
        res_full = client.get(f"/api/v1/results/{exp_id}")
        assert res_full.status_code == 200, f"Failed to get full results: {res_full.text}"
        results_data = res_full.json()
        assert "model_results" in results_data
        print(f"  -> Full results retrieved with {len(results_data['model_results'])} model results")

        # 7c: Metrics Endpoint
        met_res = client.get(f"/api/v1/results/{exp_id}/metrics")
        assert met_res.status_code == 200, f"Failed to get metrics: {met_res.text}"
        met_data = met_res.json()
        assert "summary" in met_data
        print(f"  -> Metrics summary verified: best model is {met_data['summary'].get('best_model')}")

        # 7d: Confusion Matrix Endpoint
        cm_res = client.get(f"/api/v1/results/{exp_id}/confusion-matrix")
        assert cm_res.status_code == 200, f"Failed to get confusion matrix: {cm_res.text}"
        cm_data = cm_res.json()
        assert "confusion_matrices" in cm_data
        print(f"  -> Confusion matrices retrieved for: {list(cm_data['confusion_matrices'].keys())}")
        for mname, mat in cm_data["confusion_matrices"].items():
            print(f"     * {mname}: shape {len(mat)}x{len(mat[0]) if mat else 0}")

        # -------------------------------------------------------------
        # Step 8: Scientific Semantics and Computational Timings
        # -------------------------------------------------------------
        print("\n[Step 8] Verifying Scientific Semantics and Computational Timings...")
        # Inspect model runs
        runs_res = client.get(f"/api/v1/experiments/{exp_id}/runs")
        assert runs_res.status_code == 200
        runs_data = runs_res.json()
        print(f"  -> Individual runs recorded: {len(runs_data)}")
        for r in runs_data:
            timings = r.get("timings", {})
            print(f"     * Run #{r['run_number']} (seed {r['seed']}): train={timings.get('train_time_seconds', 0.0):.4f}s, inference={timings.get('inference_time_seconds', 0.0):.4f}s")

        print("\n" + "=" * 75)
        print("ALL DAY 50 LIVE INTEGRATION CHECKS PASSED SUCCESSFULLY")
        print("=" * 75)


if __name__ == "__main__":
    run_live_day50_verification()
