"""Live End-to-End HTTP Integration Verification for Day 48.

Spawns the real FastAPI application in-process via httpx/TestClient or live daemon,
and exercises the exact request flows triggered by the Overview and DatasetStudio pages.
"""

import sys
import os
import io
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient
from backend.api.main import app

def run_live_verification():
    print("=" * 70)
    print("STARTING DAY 48 LIVE ENDPOINT INTEGRATION VERIFICATION")
    print("=" * 70)

    client = TestClient(app)

    # 1. Health Endpoint
    print("\n[Step 1] Verifying Backend Health (/api/v1/health)...")
    res = client.get("/api/v1/health")
    assert res.status_code == 200, f"Health check failed: {res.status_code} {res.text}"
    health_data = res.json()
    print(f"  -> Status: {health_data['status']}")
    print(f"  -> App Name: {health_data['app_name']} v{health_data['version']}")
    print(f"  -> Capabilities: {list(health_data['capabilities'].keys())}")

    # 2. Overview: Experiment History Counts
    print("\n[Step 2] Verifying Overview Summary Counts (/api/v1/experiments/history)...")
    res_all = client.get("/api/v1/experiments/history?page=1&page_size=1")
    assert res_all.status_code == 200
    total_count = res_all.json()["total"]
    print(f"  -> Global Total Experiments: {total_count}")

    res_comp = client.get("/api/v1/experiments/history?page=1&page_size=1&status=completed")
    assert res_comp.status_code == 200
    comp_count = res_comp.json()["total"]
    print(f"  -> Completed Experiments: {comp_count}")

    res_run = client.get("/api/v1/experiments/history?page=1&page_size=1&status=running")
    assert res_run.status_code == 200
    run_count = res_run.json()["total"]
    print(f"  -> Running Experiments: {run_count}")

    res_fail = client.get("/api/v1/experiments/history?page=1&page_size=1&status=failed")
    assert res_fail.status_code == 200
    fail_count = res_fail.json()["total"]
    print(f"  -> Failed Experiments: {fail_count}")

    # 3. Overview: Recent Experiments Table
    print("\n[Step 3] Verifying Recent Experiments Query...")
    res_recent = client.get("/api/v1/experiments/history?page=1&page_size=5&sort_by=submitted_at&sort_order=desc")
    assert res_recent.status_code == 200
    recent_items = res_recent.json()["items"]
    print(f"  -> Retrieved {len(recent_items)} recent records on page 1")

    # 4. Dataset Studio: Built-in Discovery
    print("\n[Step 4] Verifying Built-in Datasets Discovery (/api/v1/datasets/builtin)...")
    res_builtins = client.get("/api/v1/datasets/builtin")
    assert res_builtins.status_code == 200
    builtins = res_builtins.json()
    assert len(builtins) >= 2
    for b in builtins:
        print(f"  -> Discovered: {b['display_name']} ({b['dataset_id']}) - {b['sample_count']} samples, {b['feature_count']} features, {b['class_count']} classes")

    # 5. Dataset Studio: Breast Cancer Metadata, Validation & Profile
    print("\n[Step 5] Verifying Breast Cancer Details, Validation, & Profile...")
    res_bc_meta = client.get("/api/v1/datasets/breast_cancer")
    assert res_bc_meta.status_code == 200
    print(f"  -> Metadata: {res_bc_meta.json()['dataset_name']} ({res_bc_meta.json()['sample_count']} samples)")

    res_bc_val = client.post("/api/v1/datasets/validate", json={"dataset_id": "breast_cancer"})
    assert res_bc_val.status_code == 200
    assert res_bc_val.json()["validation_status"] == "VALID"
    print(f"  -> Validation Status: {res_bc_val.json()['validation_status']}")

    res_bc_prof = client.post("/api/v1/datasets/profile", json={"dataset_id": "breast_cancer"})
    assert res_bc_prof.status_code == 200
    bc_prof = res_bc_prof.json()
    print(f"  -> Profile: {bc_prof['sample_count']} samples, Class Distribution: {bc_prof['class_distribution']}")
    assert len(bc_prof["class_distribution"]) == 2

    # 6. Dataset Studio: Wine Profile Switching
    print("\n[Step 6] Verifying Wine Profile Switching...")
    res_wine_prof = client.post("/api/v1/datasets/profile", json={"dataset_id": "wine"})
    assert res_wine_prof.status_code == 200
    wine_prof = res_wine_prof.json()
    print(f"  -> Wine Profile: {wine_prof['sample_count']} samples, Class Distribution: {wine_prof['class_distribution']}")
    assert len(wine_prof["class_distribution"]) == 3

    # 7. Dataset Studio: Custom CSV Upload Workflow
    print("\n[Step 7] Verifying Custom CSV Upload, Target Selection, & Deletion...")
    rows = ["feature_a,feature_b,feature_c,diagnosis"]
    for i in range(20):
        diag = "benign" if i % 2 == 0 else "malignant"
        rows.append(f"{1.0 + i * 0.1},{2.0 + i * 0.1},{3.0 + i * 0.1},{diag}")
    csv_content = "\n".join(rows) + "\n"
    file_payload = {"file": ("test_custom_benchmark.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    res_upload = client.post("/api/v1/datasets/upload", files=file_payload)
    assert res_upload.status_code == 201, f"Upload failed: {res_upload.text}"
    upload_res = res_upload.json()
    uploaded_id = upload_res["dataset_id"]
    print(f"  -> Uploaded successfully. Dataset ID: {uploaded_id}")
    print(f"  -> Detected columns: {upload_res['column_names']}")
    print(f"  -> Candidate targets: {upload_res['candidate_targets']}")

    # Select target
    print("\n[Step 8] Designating target column 'diagnosis'...")
    res_target = client.post("/api/v1/datasets/select-target", json={"dataset_id": uploaded_id, "target_column": "diagnosis"})
    assert res_target.status_code == 200, f"Target selection failed: {res_target.text}"
    print(f"  -> Target response: {res_target.json()['message']}")
    print(f"  -> Discovered classes: {res_target.json()['class_labels']}")

    # Validate uploaded dataset
    res_up_val = client.post("/api/v1/datasets/validate", json={"dataset_id": uploaded_id})
    assert res_up_val.status_code == 200
    print(f"  -> Uploaded validation status: {res_up_val.json()['validation_status']}")

    # Profile uploaded dataset
    res_up_prof = client.post("/api/v1/datasets/profile", json={"dataset_id": uploaded_id})
    assert res_up_prof.status_code == 200
    print(f"  -> Uploaded profile class distribution: {res_up_prof.json()['class_distribution']}")

    # Clean up uploaded dataset
    print(f"\n[Step 9] Deleting custom dataset '{uploaded_id}'...")
    res_del = client.delete(f"/api/v1/datasets/{uploaded_id}")
    assert res_del.status_code == 200
    print(f"  -> Delete response: {res_del.json()['message']}")

    print("\n" + "=" * 70)
    print("ALL LIVE ENDPOINT FLOWS VERIFIED SUCCESSFULLY WITH 100% SUCCESS")
    print("=" * 70)

if __name__ == "__main__":
    run_live_verification()
