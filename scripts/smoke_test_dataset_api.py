"""Live Uvicorn HTTP Smoke Test for Dataset API Endpoints.

Spins up a lightweight background server, makes real HTTP requests via urllib,
and verifies every endpoint before graceful shutdown.
"""

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


def run_smoke_test(port: int = 8011) -> None:
    host = "127.0.0.1"
    base_url = f"http://{host}:{port}"
    print(f"[*] Starting live Uvicorn server on {base_url}...")

    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "backend.api.main:app",
        "--host",
        host,
        "--port",
        str(port),
        "--log-level",
        "warning",
    ]

    server_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    try:
        # Wait for server to become responsive
        max_retries = 30
        for i in range(max_retries):
            try:
                with urllib.request.urlopen(f"{base_url}/health", timeout=1) as resp:
                    if resp.status == 200:
                        print(f"[*] Server ready after {i * 0.2:.1f}s.")
                        break
            except Exception:
                time.sleep(0.2)
        else:
            raise RuntimeError("Uvicorn server failed to start within timeout.")

        # 1. Test GET /api/v1/datasets/builtin
        print("[*] 1. Testing GET /api/v1/datasets/builtin...")
        with urllib.request.urlopen(f"{base_url}/api/v1/datasets/builtin") as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode())
            assert len(data) == 2
            print(f"    -> Found built-ins: {[d['dataset_id'] for d in data]}")

        # 2. Test POST /api/v1/datasets/upload (multipart form)
        print("[*] 2. Testing POST /api/v1/datasets/upload...")
        boundary = "----WebKitFormBoundary7MA4YWxkTrZu0gW"
        rows = ["x1,x2,x3,label"] + [f"{i*0.5:.2f},{i*1.2:.2f},{i*2.1:.2f},class_{i%2}" for i in range(20)]
        csv_text = "\n".join(rows) + "\n"

        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="smoke_test.csv"\r\n'
            f"Content-Type: text/csv\r\n\r\n"
            f"{csv_text}\r\n"
            f"--{boundary}--\r\n"
        ).encode("utf-8")

        req = urllib.request.Request(
            f"{base_url}/api/v1/datasets/upload",
            data=body,
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Content-Length": str(len(body)),
            },
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 201
            upload_data = json.loads(resp.read().decode())
            dataset_id = upload_data["dataset_id"]
            print(f"    -> Uploaded dataset_id={dataset_id}, row_count={upload_data['row_count']}")

        # 3. Test POST /api/v1/datasets/select-target
        print("[*] 3. Testing POST /api/v1/datasets/select-target...")
        sel_payload = json.dumps({"dataset_id": dataset_id, "target_column": "label"}).encode("utf-8")
        sel_req = urllib.request.Request(
            f"{base_url}/api/v1/datasets/select-target",
            data=sel_payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(sel_req) as resp:
            assert resp.status == 200
            sel_data = json.loads(resp.read().decode())
            print(f"    -> Target selected: classes={sel_data['class_labels']}, features={sel_data['feature_count']}")

        # 4. Test POST /api/v1/datasets/validate
        print("[*] 4. Testing POST /api/v1/datasets/validate...")
        val_payload = json.dumps({"dataset_id": dataset_id}).encode("utf-8")
        val_req = urllib.request.Request(
            f"{base_url}/api/v1/datasets/validate",
            data=val_payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(val_req) as resp:
            assert resp.status == 200
            val_data = json.loads(resp.read().decode())
            print(f"    -> Validation status: {val_data['validation_status']}, is_valid={val_data['is_valid']}")

        # 5. Test POST /api/v1/datasets/profile
        print("[*] 5. Testing POST /api/v1/datasets/profile...")
        prof_payload = json.dumps({"dataset_id": dataset_id}).encode("utf-8")
        prof_req = urllib.request.Request(
            f"{base_url}/api/v1/datasets/profile",
            data=prof_payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(prof_req) as resp:
            assert resp.status == 200
            prof_data = json.loads(resp.read().decode())
            print(f"    -> Profiling complete: {prof_data['sample_count']} samples, {prof_data['feature_count']} features")

        # 6. Test GET /api/v1/datasets/{dataset_id}
        print(f"[*] 6. Testing GET /api/v1/datasets/{dataset_id}...")
        with urllib.request.urlopen(f"{base_url}/api/v1/datasets/{dataset_id}") as resp:
            assert resp.status == 200
            meta_data = json.loads(resp.read().decode())
            print(f"    -> Metadata retrieved: name={meta_data['dataset_name']}, valid={meta_data['is_valid']}")

        # 7. Test DELETE /api/v1/datasets/{dataset_id}
        print(f"[*] 7. Testing DELETE /api/v1/datasets/{dataset_id}...")
        del_req = urllib.request.Request(
            f"{base_url}/api/v1/datasets/{dataset_id}",
            method="DELETE",
        )
        with urllib.request.urlopen(del_req) as resp:
            assert resp.status == 200
            del_data = json.loads(resp.read().decode())
            print(f"    -> Deleted: {del_data['message']}")

        # 8. Verify GET returns 404 after deletion
        print(f"[*] 8. Verifying 404 after deletion...")
        try:
            with urllib.request.urlopen(f"{base_url}/api/v1/datasets/{dataset_id}"):
                assert False, "Should have returned 404"
        except urllib.error.HTTPError as e:
            assert e.code == 404
            print(f"    -> Confirmed 404 Not Found after deletion.")

        print("\n[SUCCESS] Live Uvicorn HTTP Smoke Test completed successfully with 100% assertions verified!")

    finally:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            server_proc.kill()


if __name__ == "__main__":
    run_smoke_test()
