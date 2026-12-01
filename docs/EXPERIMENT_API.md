# QML Benchmark Studio — Experiment Execution API Specification

**Project:** QML Benchmark Studio  
**Workspace:** `D:\QUANTUM_PROJECT\`  
**Milestone:** Day 45 — Asynchronous Experiment Submission, Execution and Monitoring  
**Component:** `backend/api/experiment_manager.py`, `backend/api/routes/experiments.py`, `backend/api/routes/results.py`  
**Test Suite:** `tests/test_api_experiments.py`  

---

## 1. Executive Summary & Purpose

The Experiment Execution API bridges the user-facing web dashboard (React + TypeScript) with the underlying Python quantum/classical ML pipelines. It provides:
1. **Non-blocking asynchronous submission:** HTTP submission returns immediately with status `202 Accepted` and a unique UUID without blocking the client or server request thread.
2. **Deterministic single-worker sequential execution:** Quantum simulations and classical training run sequentially on a dedicated background daemon worker (`max_workers=1`), avoiding thread thrashing, memory contention, and simulation race conditions.
3. **Real-time telemetry & progress monitoring:** Monotonic progress tracking from 0% to 100%, reporting active stage, currently evaluating model, seed, and elapsed execution timings.
4. **Configuration immutability & cryptographic provenance:** Immutable deep-copy snapshots of submitted parameters accompanied by deterministic 64-character SHA-256 fingerprints and system runtime versions.
5. **Safe cooperative cancellation:** Clean, non-destructive cancellation signals checked at safe pipeline boundaries (e.g., between model evaluations and seeds) without thread killing.
6. **Robust error containment & partial results preservation:** Exceptions are captured in structured error records (`ExperimentErrorResponse`) while preserving completed model runs.

---

## 2. Architecture & State Machine

### 2.1 Component Interaction

```
[ Frontend Client ]
        │
        │ POST /api/v1/experiments/run (HTTP 202)
        ▼
[ FastAPI Route Handler ]
        │
        │ Submit to ExperimentManager
        ▼
[ In-Memory Registry ] ◄── FIFO Queue ── [ Single-Worker Daemon Thread ]
  • Immutable Config Snapshot                     │
  • SHA-256 Fingerprint                           │ Sequential Execution
  • Atomic State Machine                          │ (Data Splitting -> Preprocessing ->
  • Monotonic Progress Telemetry                  │  Classical Runs -> Quantum Runs ->
  • Cooperative Cancellation Token                │  Aggregation & Enveloping)
        ▲                                         ▼
        │ GET /experiments/{id}/status         [ Final Results Container ]
        │ GET /results/{id}
```

### 2.2 Lifecycle State Machine

```
              ┌───────────────┐
              │    PENDING    │ (Queued in FIFO buffer)
              └───────┬───────┘
                      │ Worker picks up task
                      ▼
              ┌───────────────┐
              │  VALIDATING   │ (Checking dataset, guardrails & params)
              └───────┬───────┘
                      │
                      ▼
              ┌───────────────┐
       ┌─────►│    RUNNING    │◄─────┐
       │      └───────┬───────┘      │
       │              │              │
       │ Model/Seed   │ Success      │ Next Model/Seed
       │ Loop         ▼              │
       │      ┌───────────────┐      │
       └──────┤   COMPLETED   │──────┘
              └───────────────┘
                      ▲
                      │ Error / Failure
                      ▼
              ┌───────────────┐
              │    FAILED     │ (Structured error record, partial results saved)
              └───────────────┘
                      ▲
                      │ Cooperative Cancel
                      ▼
              ┌───────────────┐
              │   CANCELLED   │ (Halted cleanly at checkpoint)
              └───────────────┘
```

Valid state transitions:
- `PENDING` -> `VALIDATING`, `CANCELLED`
- `VALIDATING` -> `RUNNING`, `FAILED`, `CANCELLED`
- `RUNNING` -> `RUNNING` (progress update), `COMPLETED`, `FAILED`, `CANCELLED`
- `COMPLETED`, `FAILED`, `CANCELLED` are immutable terminal states.

---

## 3. Endpoints & API Contract

### 3.1 Submit Experiment
- **Method & Route:** `POST /api/v1/experiments/run`
- **Status Code:** `202 Accepted`
- **Request Body (`ExperimentSubmissionRequest`):**
  ```json
  {
    "experiment_name": "Qubit Scaling vs Classical SVM",
    "description": "Benchmark comparison on breast cancer dataset",
    "dataset_id": "breast_cancer",
    "comparison_mode": "matched_reduced",
    "preprocessing": {
      "numerical_scaling": "standard",
      "numerical_imputation": "mean"
    },
    "classical_models": [
      {
        "model_id": "svm",
        "enabled": true,
        "hyperparameters": { "C": 1.0, "kernel": "rbf" }
      }
    ],
    "quantum_models": [
      {
        "model_type": "vqc",
        "n_qubits": 4,
        "n_layers": 2,
        "ansatz_type": "hardware_efficient",
        "entanglement": "linear",
        "optimizer": "adam",
        "learning_rate": 0.05,
        "max_iterations": 25,
        "device": "default.qubit"
      }
    ],
    "evaluation": {
      "metrics": ["accuracy", "f1", "roc_auc"],
      "cv_folds": 2,
      "n_runs": 3
    }
  }
  ```
- **Response (`ExperimentSubmissionResponse`):**
  ```json
  {
    "experiment_id": "550e8400-e29b-41d4-a716-446655440000",
    "status": "pending",
    "submitted_at": "2026-11-29T09:20:00.000000+00:00",
    "message": "Experiment 'Qubit Scaling vs Classical SVM' queued for execution.",
    "status_url": "/api/v1/experiments/550e8400-e29b-41d4-a716-446655440000/status"
  }
  ```

### 3.2 Poll Experiment Status
- **Method & Route:** `GET /api/v1/experiments/{experiment_id}/status`
- **Status Code:** `200 OK` (or `404 Not Found`)
- **Response (`ExperimentStatusResponse`):**
  ```json
  {
    "experiment_id": "550e8400-e29b-41d4-a716-446655440000",
    "current_status": "running",
    "status": "running",
    "progress_percentage": 50.0,
    "progress_pct": 50.0,
    "current_stage": "evaluating_models",
    "current_model": "vqc",
    "models_completed": 1,
    "models_total": 2,
    "submitted_at": "2026-11-29T09:20:00.000000+00:00",
    "started_at": "2026-11-29T09:20:01.000000+00:00",
    "cancellation_requested": false,
    "message": "Model 'vqc' seed 1/3 in progress."
  }
  ```

### 3.3 Get Configuration Snapshot
- **Method & Route:** `GET /api/v1/experiments/{experiment_id}/config`
- **Status Code:** `200 OK` (or `404 Not Found`)
- **Response (`ExperimentConfigSnapshotResponse`):**
  ```json
  {
    "experiment_id": "550e8400-e29b-41d4-a716-446655440000",
    "config_fingerprint": "a1b2c3d4...64-hex-chars...",
    "fingerprint": "a1b2c3d4...64-hex-chars...",
    "submitted_at": "2026-11-29T09:20:00.000000+00:00",
    "configuration": { ... },
    "dataset_metadata": { "name": "breast_cancer", "samples": 569, "features": 30 },
    "environment_provenance": {
      "python_version": "3.13.1",
      "pennylane_version": "0.45.1",
      "scikit_learn_version": "1.9.1"
    }
  }
  ```

  > [!NOTE]
  > **Environment Provenance & Historical Record Integrity:**
  > Newly submitted experiments query runtime package versions dynamically (`qml.__version__` and `sklearn.__version__`). In earlier prototype iterations (prior to Day 48 provenance correction), PennyLane provenance was recorded with a hardcoded `"0.40.0"` fallback. To maintain strict scientific audit standards and immutable database record integrity, historical database records have **not** been retroactively altered or bulk-updated.

### 3.4 Cancel Running or Queued Experiment
- **Method & Route:** `POST /api/v1/experiments/{experiment_id}/cancel`
- **Status Code:** `200 OK` (or `400 Bad Request` if already terminal)
- **Response (`ExperimentCancellationResponse`):**
  ```json
  {
    "experiment_id": "550e8400-e29b-41d4-a716-446655440000",
    "status": "running",
    "cancellation_requested": true,
    "message": "Cancellation requested for experiment '...'. Execution will halt at the next safe boundary.",
    "timestamp": "2026-11-29T09:20:05.000000+00:00"
  }
  ```

### 3.5 Results Endpoints
- `GET /api/v1/results/{experiment_id}`: Comprehensive results envelope with per-model statistics, timing, and cross-model summary. (Returns `400` if experiment is still running or pending).
- `GET /api/v1/results/{experiment_id}/metrics`: Standardized metric means and aggregate tables.
- `GET /api/v1/results/{experiment_id}/confusion-matrix`: Confusion matrices for evaluated models.

### 3.6 History and Detail Endpoints (Day 46)
- `GET /api/v1/experiments/history`: Paginated list of persisted experiments with sorting (`desc`/`asc`), filtering by `status` and `dataset_name`, and pagination metadata (`page`, `page_size`, `total_items`, `total_pages`).
- `GET /api/v1/experiments/{experiment_id}`: Complete metadata detail, lifecycle timestamps, progress, and immutable configuration snapshot.
- `GET /api/v1/experiments/{experiment_id}/runs`: List of all individual evaluation runs/splits (classical models, quantum models, baseline, trainability runs) with fold indices, seeds, timings, metrics, and parameters.
- `GET /api/v1/experiments/{experiment_id}/aggregates`: Summary metrics per evaluated model, including mean, standard deviation, and sample counts.

### 3.7 Export Endpoints (Day 46)
- `GET /api/v1/exports/{experiment_id}/json`: Complete export bundle containing experiment metadata, immutable configuration snapshot, individual runs, aggregate summaries, and audit events wrapped in schema version `1.0.0`.
- `GET /api/v1/exports/{experiment_id}/csv`: Streaming CSV file containing all runs and metrics. Cells beginning with formula injection characters (`=`, `+`, `-`, `@`, `\t`, `\r`) are automatically escaped with single quotes (`'`) for safe spreadsheet viewing.

See [Experiment Persistence Specification](file:///d:/QUANTUM_PROJECT/docs/EXPERIMENT_PERSISTENCE.md) for full SQLite schema, migrations, indexing, and recovery documentation.

---

## 4. Guardrails & Server-Side Validation

The API enforces strict validation rules before accepting any job:
1. **Model Selection:** At least one model (classical or quantum) must be enabled (`enabled=True`). Submissions with zero active models return `422 Unprocessable Entity`.
2. **Qubit Range:** Quantum circuits strictly accept $2 \le \text{n\_qubits} \le 10$. Circuits with 1 qubit or $\ge 11$ qubits are rejected.
3. **Circuit Depth:** $1 \le \text{n\_layers} \le 4$.
4. **Dataset Guardrails:** Must reference a valid registered dataset (`breast_cancer`, `wine`, or an uploaded dataset with a valid confirmed target column).
5. **No Test Leakage in Quantum Reduction:** When feature dimension exceeds `n_qubits`, dimensionality reduction (PCA) is fitted exclusively on training splits and applied to validation/test sets without leakage.

---

## 5. Verification & Testing Summary

The implementation was validated through:
- **Unit & Integration Suite (`tests/test_api_experiments.py`):** 22 test cases covering submission, non-blocking execution, snapshot immutability, fingerprint determinism, monotonic progress tracking, sequential queue ordering, and cooperative cancellation.
- **Combined API Suite:** 108 tests passing in 24 seconds across `test_api.py`, `test_api_schemas.py`, `test_api_datasets.py`, and `test_api_experiments.py`.
- **Live HTTP Smoke Test (`scripts/smoke_test_experiment_api.py`):** Running live Uvicorn daemon, submitting requests via HTTP, polling status, fetching snapshots and metrics, and executing cooperative cancellation.
