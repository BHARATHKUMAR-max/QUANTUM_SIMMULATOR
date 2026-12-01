"""Live End-to-End HTTP Integration Verification for Day 51.

Verifies the complete Trainability Lab and Reports / History contracts:
1. Backend Health & Runtime Capabilities (/api/v1/health)
2. Trainability Experiment Groups (/api/v1/trainability/experiments)
3. Day 37 Gradient Measurement & Protocol Artifacts
4. Day 38 Repeated Initialization Distributions (/api/v1/trainability/initializations)
5. Day 39 Qubit-Scaling Causal Cone Audit (/api/v1/trainability/qubit-scaling)
6. Day 40 Depth & Entanglement Topology Audit (/api/v1/trainability/depth-entanglement)
7. Day 41 Interactive Visualization Manifest (/api/v1/trainability/visualizations)
8. Day 42 Scientific Synthesis & Report Artifacts
9. VQC Multi-Epoch Loss Convergence Trajectories (/api/v1/trainability/convergence)
10. Multi-Dimensional Gradient Trial Filtering (/api/v1/trainability/gradients)
11. Structural Zero vs. Active Gradient Causal-Cone Verification
12. Reports / History Retrieval & Filtering (/api/v1/experiments/history)
13. Experiment Configuration Snapshot & Provenance Retrieval (/api/v1/experiments/{id})
14. Complete JSON Export Verification (/api/v1/exports/{id}/json)
15. Sanitized Tabular CSV Export Verification (/api/v1/exports/{id}/csv)
"""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient
from backend.api.main import app


def run_live_day51_verification():
    print("=" * 80)
    print("STARTING DAY 51 LIVE TRAINABILITY LAB & REPORTS / HISTORY VERIFICATION")
    print("=" * 80)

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
        print(f"  -> PennyLane Installed: {caps.get('pennylane_installed')}")
        print(f"  -> PennyLane Version: {caps.get('pennylane_version')}")
        print(f"  -> scikit-learn Version: {caps.get('scikit_learn_version')}")

        # -------------------------------------------------------------
        # Step 2: Available Trainability Experiment Groups
        # -------------------------------------------------------------
        print("\n[Step 2] Verifying Available Trainability Experiment Groups...")
        res_exp = client.get("/api/v1/trainability/experiments")
        assert res_exp.status_code == 200, f"Failed: {res_exp.text}"
        exp_data = res_exp.json()
        assert exp_data["total_groups"] >= 4
        print(f"  -> Retrieved {exp_data['total_groups']} experiment groups ({exp_data['total_trials']} total trials):")
        for g in exp_data["groups"]:
            print(f"     * [{g['milestone']}] {g['title']} ({g['trials_count']} trials)")
            print(f"       - Qubits: {g['qubit_counts']}, Depths: {g['circuit_depths']}, Topologies: {g['entanglement_types']}")
            print(f"       - Objective: {g['objective']}")

        # -------------------------------------------------------------
        # Step 3: Day 37 Gradient Measurement Artifacts
        # -------------------------------------------------------------
        print("\n[Step 3] Verifying Day 37 Gradient Measurement Artifacts...")
        day37_doc = Path("docs/GRADIENT_MEASUREMENT.md")
        assert day37_doc.exists(), "Day 37 documentation not found."
        print(f"  -> Day 37 Documentation verified: {day37_doc}")

        # -------------------------------------------------------------
        # Step 4: Day 38 Repeated Initialization Analysis
        # -------------------------------------------------------------
        print("\n[Step 4] Verifying Day 38 Repeated Initialization Distributions...")
        res_inits = client.get("/api/v1/trainability/initializations")
        assert res_inits.status_code == 200, f"Failed: {res_inits.text}"
        inits_data = res_inits.json()
        assert inits_data["total_initializations"] == 390
        print(f"  -> Total initializations recorded: {inits_data['total_initializations']}")
        print(f"  -> Configurations analyzed: {inits_data['total_configurations']}")
        for cfg in inits_data["configurations"][:3]:
            print(f"     * {cfg['config_id']}: n={cfg['n_trials']}, mean_l2={cfg['mean_l2_norm']:.4f}, mean_var={cfg['mean_variance']:.5f}")

        # -------------------------------------------------------------
        # Step 5: Day 39 Qubit-Scaling Causal Cone Audit
        # -------------------------------------------------------------
        print("\n[Step 5] Verifying Day 39 Qubit-Scaling Causal Cone Audit...")
        res_qs = client.get("/api/v1/trainability/qubit-scaling")
        assert res_qs.status_code == 200, f"Failed: {res_qs.text}"
        qs_data = res_qs.json()
        assert "per_qubit_comparison" in qs_data
        comparison = qs_data["per_qubit_comparison"]
        print("  -> Causal-cone parameter counts and variances across register widths:")
        for q_str, q_info in comparison.items():
            active_p = q_info["causally_active_parameters"]
            total_p = q_info["total_parameters"]
            sz_p = q_info["structural_zero_parameters"]
            sz_pct = q_info["structural_zero_fraction"] * 100
            full_var = q_info["full_gradient_metrics"]["mean_variance_across_initializations"]
            act_var = q_info["causally_active_metrics"]["mean_variance_across_initializations"]
            print(f"     * {q_str} Qubits: {total_p} params (Active: {active_p}, Structural Zeros: {sz_p} [{sz_pct:.1f}%])")
            print(f"       - Full Var: {full_var:.5f} | Active Var: {act_var:.5f}")
            assert active_p == 8, f"Expected 8 active parameters for {q_str}q, got {active_p}"

        # -------------------------------------------------------------
        # Step 6: Day 40 Depth & Entanglement Topology Audit
        # -------------------------------------------------------------
        print("\n[Step 6] Verifying Day 40 Depth & Entanglement Topology Audit...")
        res_de = client.get("/api/v1/trainability/depth-entanglement")
        assert res_de.status_code == 200, f"Failed: {res_de.text}"
        de_data = res_de.json()
        matched = de_data["matched_comparisons_by_depth"]
        print("  -> Parameter-matched comparison (Linear vs. Circular on 6 Qubits):")
        for d_str, d_info in matched.items():
            common = d_info["common_active_count"]
            ratio = d_info.get("variance_ratio_linear_to_circular")
            ratio_str = f"{ratio:.2f}x lower in Circular" if ratio else "No overlap"
            print(f"     * Depth {d_str}: {common} common active params | Ratio: {ratio_str}")

        # -------------------------------------------------------------
        # Step 7: Day 41 Interactive Visualization Manifest
        # -------------------------------------------------------------
        print("\n[Step 7] Verifying Day 41 Plotly Visualization Manifest...")
        res_viz = client.get("/api/v1/trainability/visualizations")
        assert res_viz.status_code == 200, f"Failed: {res_viz.text}"
        viz_data = res_viz.json()
        assert len(viz_data["charts"]) == 6
        print(f"  -> Discovered {len(viz_data['charts'])} interactive Plotly HTML charts:")
        for ch in viz_data["charts"]:
            print(f"     * {ch['filename']}: {ch['description']} ({ch['size_bytes']} bytes)")

        # -------------------------------------------------------------
        # Step 8: Day 42 Scientific Synthesis & Report Artifacts
        # -------------------------------------------------------------
        print("\n[Step 8] Verifying Day 42 Scientific Synthesis & Report Artifacts...")
        day42_report = Path("reports/trainability/TRAINABILITY_FINDINGS_REPORT.md")
        day42_doc = Path("docs/TRAINABILITY_FINDINGS.md")
        assert day42_report.exists(), "Day 42 report file not found."
        assert day42_doc.exists(), "Day 42 documentation file not found."
        print(f"  -> Day 42 Full Report verified: {day42_report} ({day42_report.stat().st_size} bytes)")
        print(f"  -> Day 42 Documentation verified: {day42_doc} ({day42_doc.stat().st_size} bytes)")

        # -------------------------------------------------------------
        # Step 9: VQC Training & Loss Convergence Trajectories
        # -------------------------------------------------------------
        print("\n[Step 9] Verifying VQC Multi-Epoch Loss Convergence...")
        res_vqc = client.get("/api/v1/trainability/convergence")
        assert res_vqc.status_code == 200, f"Failed: {res_vqc.text}"
        vqc_data = res_vqc.json()
        assert vqc_data["total_runs"] == 6
        print(f"  -> Retrieved {vqc_data['total_runs']} VQC training trajectories across {vqc_data['datasets']}:")
        for r in vqc_data["runs"]:
            print(f"     * {r['dataset_name']} (seed {r['seed']}): {r['epochs']} epochs, final train loss={r['final_train_loss']:.4f}, final val loss={r['final_val_loss']:.4f}")
            assert len(r["train_loss_history"]) == 30
            assert len(r["val_loss_history"]) == 30

        # -------------------------------------------------------------
        # Step 10: Multi-Dimensional Gradient Trial Filtering
        # -------------------------------------------------------------
        print("\n[Step 10] Verifying Multi-Dimensional Gradient Trial Filtering...")
        # 10a: All trials
        all_trials_res = client.get("/api/v1/trainability/gradients")
        assert all_trials_res.status_code == 200
        assert all_trials_res.json()["total_matching"] == 390
        print("  -> Unfiltered: 390 / 390 trials")

        # 10b: 4 qubits filter
        q4_res = client.get("/api/v1/trainability/gradients?n_qubits=4")
        assert q4_res.status_code == 200
        assert q4_res.json()["total_matching"] == 30
        print("  -> 4 Qubits filter: 30 / 30 trials")

        # 10c: Depth 3 Circular filter
        d3_circ_res = client.get("/api/v1/trainability/gradients?depth=3&entanglement=circular")
        assert d3_circ_res.status_code == 200
        assert d3_circ_res.json()["total_matching"] == 30
        print("  -> Depth 3 Circular filter: 30 / 30 trials")

        # -------------------------------------------------------------
        # Step 11: Structural Zero vs. Active Gradient Causal Cone
        # -------------------------------------------------------------
        print("\n[Step 11] Verifying Structural Zero Dilution vs. Active Gradient Invariance...")
        for q in [2, 4, 6, 8, 10]:
            trials = client.get(f"/api/v1/trainability/gradients?group=qubit_scaling&n_qubits={q}&depth=2").json()["trials"]
            assert len(trials) == 30
            for t in trials:
                assert t["causally_active_count"] == 8
                expected_sz = t["n_parameters"] - 8
                assert t["structural_zero_count"] == expected_sz
        print("  -> Confirmed: Analytical causal-cone active parameters strictly equal 8 across all n in {2, 4, 6, 8, 10}.")

        # -------------------------------------------------------------
        # Step 12: Reports / History Retrieval & Filtering
        # -------------------------------------------------------------
        print("\n[Step 12] Verifying Reports / History Retrieval & Filtering...")
        hist_res = client.get("/api/v1/experiments/history?page=1&page_size=10")
        assert hist_res.status_code == 200, f"History fetch failed: {hist_res.text}"
        hist_data = hist_res.json()
        assert hist_data["total"] >= 1
        print(f"  -> Total Historical Experiments in SQLite: {hist_data['total']}")
        first_exp = hist_data["items"][0]
        exp_id = first_exp["experiment_id"]
        print(f"  -> First Experiment: {first_exp['experiment_name']} ({exp_id})")

        # -------------------------------------------------------------
        # Step 13: Experiment Configuration Snapshot & Provenance
        # -------------------------------------------------------------
        print(f"\n[Step 13] Verifying Experiment Details & Cryptographic Provenance ({exp_id})...")
        detail_res = client.get(f"/api/v1/experiments/{exp_id}")
        assert detail_res.status_code == 200, f"Detail failed: {detail_res.text}"
        detail = detail_res.json()
        print(f"  -> Dataset: {detail['dataset_id']}")
        print(f"  -> Comparison Mode: {detail['comparison_mode']}")
        print(f"  -> Status: {detail['status']}")
        prov = detail.get("environment_provenance", {})
        print(f"  -> Persisted Python Version: {prov.get('python_version')}")
        print(f"  -> Persisted PennyLane Version: {prov.get('pennylane_version')}")
        print(f"  -> Persisted scikit-learn Version: {prov.get('sklearn_version') or prov.get('scikit-learn_version')}")
        print(f"  -> Config Fingerprint: {detail.get('config_fingerprint')}")

        # -------------------------------------------------------------
        # Step 14: Complete JSON Export Verification
        # -------------------------------------------------------------
        print(f"\n[Step 14] Verifying JSON Export (/api/v1/exports/{exp_id}/json)...")
        json_export_res = client.get(f"/api/v1/exports/{exp_id}/json")
        assert json_export_res.status_code == 200, f"JSON export failed: {json_export_res.text}"
        assert "application/json" in json_export_res.headers.get("content-type", "")
        assert f"experiment_{exp_id}.json" in json_export_res.headers.get("content-disposition", "")
        export_bundle = json_export_res.json()
        assert "export_schema_version" in export_bundle
        assert "experiment" in export_bundle
        assert "runs" in export_bundle
        assert "environment_provenance" in export_bundle
        print(f"  -> Valid JSON Export Bundle downloaded ({len(json_export_res.content)} bytes)")
        print(f"  -> Included {len(export_bundle.get('runs', []))} run records and {len(export_bundle.get('aggregates', []))} aggregate summaries")

        # -------------------------------------------------------------
        # Step 15: Sanitized Tabular CSV Export Verification
        # -------------------------------------------------------------
        print(f"\n[Step 15] Verifying CSV Export (/api/v1/exports/{exp_id}/csv)...")
        csv_export_res = client.get(f"/api/v1/exports/{exp_id}/csv?include_aggregates=true")
        assert csv_export_res.status_code == 200, f"CSV export failed: {csv_export_res.text}"
        assert "text/csv" in csv_export_res.headers.get("content-type", "")
        assert f"experiment_{exp_id}_runs.csv" in csv_export_res.headers.get("content-disposition", "")
        csv_text = csv_export_res.text
        reader = list(csv.reader(io.StringIO(csv_text)))
        assert len(reader) >= 1  # Has at least header
        header = reader[0]
        print(f"  -> Valid CSV Export downloaded ({len(csv_text)} bytes, {len(reader)} rows)")
        print(f"  -> Header Columns: {header[:6]}...")

        print("\n" + "=" * 80)
        print("ALL 15 DAY 51 LIVE INTEGRATION CHECKS PASSED SUCCESSFULLY")
        print("=" * 80)


if __name__ == "__main__":
    run_live_day51_verification()
