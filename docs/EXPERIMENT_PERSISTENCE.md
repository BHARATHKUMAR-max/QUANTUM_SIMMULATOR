# QML Benchmark Studio — SQLite Persistence & Export Architecture

**Project:** QML Benchmark Studio  
**Workspace:** `D:\QUANTUM_PROJECT\`  
**Milestone:** Day 46 — Persistent Experiment History, Results Storage and CSV/JSON Exports  
**Modules:** `backend/storage/`, `backend/api/experiment_manager.py`, `backend/api/routes/experiments.py`, `backend/api/routes/exports.py`  
**Test Suites:** `tests/test_storage_database.py`, `tests/test_experiment_repository.py`, `tests/test_api_history.py`, `tests/test_api_exports.py`  

---

## 1. Architectural Overview & Purpose

The persistence layer bridges the Day 45 in-memory asynchronous execution engine with a durable, zero-dependency SQLite database. Prior to Day 46, experiment executions, configurations, metrics, and progress logs resided solely in RAM and were lost upon process shutdown.

Day 46 introduces a thread-safe, WAL-enabled relational storage layer that ensures:
1. **Durability:** Experiment records, immutable configuration snapshots, individual run repetitions, confusion matrices, and aggregate metrics survive server restarts.
2. **Crash & Restart Recovery:** Unfinished experiments (`pending`, `validating`, `running`) from terminated sessions are safely marked as interrupted/failed with preserved partial runs without corrupting memory or silently rerunning expensive workloads.
3. **Auditability & Provenance:** Chronological event logs, stable dataset SHA-256 content fingerprints, 64-character configuration fingerprints, and system environment versions (`python_version`, `pennylane_version`, `scikit_learn_version`) are permanently recorded.
4. **Historical Querying & Filtering:** A paginated history endpoint supporting multi-attribute filtering (status, dataset, model type, date range) and deterministic sorting.
5. **Standardized Exports:** Full self-contained JSON bundles conforming to `docs/schemas/experiment_result.schema.json` and tabular CSV exports protected against spreadsheet formula injection.

---

## 2. SQLite Database Architecture

- **Default Location:** `backend/storage/qml_benchmark_studio.db`
- **Environment Overrides:** Overridable via `QML_DATABASE_PATH` or `DATABASE_PATH`.
- **Database Driver:** Built-in Python `sqlite3` standard library with `detect_types=sqlite3.PARSE_DECLTYPES` and `sqlite3.Row` dictionary mapping.
- **Connection Management:** Connection factories (`create_connection`, `get_connection`, `transaction`) yield distinct per-operation connection handles. Threads never share open SQLite connection pointers, eliminating multi-threaded race conditions.
- **SQLite Pragmas Enforced on Every Connection:**
  - `PRAGMA foreign_keys = ON;` — Guarantees relational integrity; cascades deletions from parent experiments to runs, aggregates, and events.
  - `PRAGMA journal_mode = WAL;` — Write-Ahead Logging allows concurrent readers alongside active background writer operations without read locks blocking writes.
  - `PRAGMA synchronous = NORMAL;` — Optimal balance between durability and low disk I/O overhead in WAL mode.
  - `PRAGMA busy_timeout = 5000;` — Automatic 5-second lock wait queue before raising busy errors under heavy transaction loads.

---

## 3. Database Schema & Relational Design

The schema is provisioned and versioned via `backend/storage/migrations.py` (`schema_migrations` table):

```
┌────────────────────────────────────────────────────────┐
│                   schema_migrations                    │
├────────────────────────────────────────────────────────┤
│ version (PK) : INTEGER                                 │
│ description   : TEXT                                   │
│ applied_at    : TEXT (ISO 8601)                        │
└────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────┐
│                      experiments                       │
├────────────────────────────────────────────────────────┤
│ experiment_id (PK)         : TEXT (UUID)               │
│ experiment_name            : TEXT                      │
│ description                : TEXT                      │
│ dataset_id                 : TEXT                      │
│ dataset_fingerprint        : TEXT (SHA-256)            │
│ comparison_mode            : TEXT                      │
│ preprocessing_config       : TEXT (JSON)               │
│ classical_models_config    : TEXT (JSON)               │
│ quantum_models_config      : TEXT (JSON)               │
│ evaluation_config          : TEXT (JSON)               │
│ config_snapshot            : TEXT (JSON, Immutable)   │
│ config_fingerprint         : TEXT (SHA-256, Immutable) │
│ schema_version             : TEXT ('1.0.0')            │
│ python_version             : TEXT                      │
│ pennylane_version          : TEXT                      │
│ scikit_learn_version       : TEXT                      │
│ environment_provenance     : TEXT (JSON)               │
│ dataset_metadata           : TEXT (JSON)               │
│ random_seeds               : TEXT (JSON Array)         │
│ status                     : TEXT                      │
│ progress_percentage        : REAL                      │
│ current_stage              : TEXT                      │
│ current_model              : TEXT                      │
│ current_seed               : INTEGER                   │
│ models_completed           : INTEGER                   │
│ models_total               : INTEGER                   │
│ message                    : TEXT                      │
│ cancellation_requested     : INTEGER (0 or 1)          │
│ cancellation_reason        : TEXT                      │
│ submitted_at               : TEXT (ISO 8601)           │
│ started_at                 : TEXT (ISO 8601)           │
│ completed_at               : TEXT (ISO 8601)           │
│ updated_at                 : TEXT (ISO 8601)           │
│ total_execution_time       : REAL                      │
│ error_code                 : TEXT                      │
│ error_details              : TEXT (JSON)               │
│ summary_metrics            : TEXT (JSON)               │
└───────────────┬────────────────────────┬───────────────┘
                │                        │
       1:N      ▼               1:N      ▼               1:N
┌───────────────────────┐┌───────────────────────┐┌───────────────────────┐
│    experiment_runs    ││ experiment_aggregates ││   experiment_events   │
├───────────────────────┤├───────────────────────┤├───────────────────────┤
│ run_id (PK) : UUID    ││ aggregate_id (PK):UUID││ event_id (PK) : UUID  │
│ experiment_id (FK)    ││ experiment_id (FK)    ││ experiment_id (FK)    │
│ run_number  : INTEGER ││ model_name    : TEXT  ││ event_type    : TEXT  │
│ model_name  : TEXT    ││ model_family  : TEXT  ││ stage         : TEXT  │
│ model_family: TEXT    ││ n_runs        : INT   ││ message       : TEXT  │
│ seed        : INTEGER ││ successful_runs: INT  ││ details       : JSON  │
│ status      : TEXT    ││ failed_runs   : INT   ││ timestamp     : TEXT  │
│ split_meta  : JSON    ││ metrics_aggregates:JSON└───────────────────────┘
│ metrics     : JSON    ││ aggregate_confusion:JSON                       
│ confusion_mat: JSON   ││ aggregate_timings: JSON                        
│ timings     : JSON    ││ metadata      : JSON                           
│ quantum_meta: JSON    ││ created_at    : TEXT                           
│ trainability_meta:JSON│└───────────────────────┘                        
│ error_details: JSON   │                                                 
│ created_at  : TEXT    │                                                 
└───────────────────────┘                                                 
```

---

## 4. Lifecycle Persistence & Startup Recovery

### 4.1 Persistence Flow
1. **On Submission:** Request is validated, UUID generated, configuration snapshot frozen, SHA-256 configuration fingerprint computed, and dataset fingerprint derived. The record is written to SQLite with status `pending` *before* returning HTTP `202 Accepted`.
2. **During Execution:** State transitions (`validating`, `running`, `completed`, `failed`, `cancelled`) and monotonic progress increments (enforced via `progress_percentage = MAX(progress_percentage, ?)`) are immediately synchronized to disk.
3. **Immediate Run Persistence:** As each split finishes training and evaluation, `save_experiment_run` writes the individual run record, timing metrics, and confusion matrix immediately rather than waiting for the entire experiment to complete.
4. **Aggregate Metric Persistence:** Upon completing all repetitions for a model, `compute_aggregates` calculates sample means, sample standard deviations ($ddof=1$), minimums, and maximums, saving them into `experiment_aggregates`.
5. **Cancellation & Error Containment:** Cooperative cancellation signals or unexpected exceptions record structured diagnostic JSON envelopes (`error_code`, `stage`, `error_message`) while preserving all previously completed run records.

### 4.2 Startup Interruption Recovery
If the backend process terminates unexpectedly (e.g., hardware restart, process kill, power interruption):
- Upon startup, `recover_interrupted_experiments()` scans for jobs with mutable non-terminal statuses (`pending`, `validating`, `running`).
- Interrupted jobs are safely transitioned to `failed` with `error_code = 'SERVER_INTERRUPTED'`.
- All completed run records and timings accumulated prior to the crash remain intact in `experiment_runs`.
- Expensive quantum circuits are not silently or unexpectedly re-executed without user consent.

---

## 5. API Endpoints

### 5.1 History & Detail Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/api/v1/experiments/history` | `GET` | Paginated catalog with filters (`status`, `dataset_id`, `model_type`, `created_after`, `created_before`) and sorting (`submitted_at`, `experiment_name`, `asc`/`desc`). |
| `/api/v1/experiments/{id}` | `GET` | Full experiment detail combining state, immutable configuration, dataset provenance, and execution timings. |
| `/api/v1/experiments/{id}/status` | `GET` | Real-time status and monotonic progress telemetry (retrieved from memory or persisted DB). |
| `/api/v1/experiments/{id}/config` | `GET` | Frozen immutable configuration snapshot and SHA-256 fingerprint. |
| `/api/v1/experiments/{id}/runs` | `GET` | Individual seed evaluation records with run-level metrics, timings, and confusion matrices. |
| `/api/v1/experiments/{id}/aggregates` | `GET` | Multi-seed statistical aggregates (mean, std, min, max) per model. |

### 5.2 Export Endpoints

#### Complete JSON Export
- **Route:** `GET /api/v1/exports/{experiment_id}/json`
- **Content-Type:** `application/json`
- **Header:** `Content-Disposition: attachment; filename="experiment_{experiment_id}.json"`
- **Payload:** Fully self-contained export envelope containing top-level experiment metadata, frozen configuration snapshot, SHA-256 fingerprints, environment versions, individual run records, aggregates, and audit event stream.

#### Tabular CSV Export
- **Route:** `GET /api/v1/exports/{experiment_id}/csv?include_aggregates=false`
- **Content-Type:** `text/csv; charset=utf-8`
- **Header:** `Content-Disposition: attachment; filename="experiment_{experiment_id}_runs.csv"`
- **Columns:**
  - `experiment_id`, `experiment_name`, `dataset_id`, `dataset_fingerprint`
  - `model_name`, `model_family`, `seed`, `run_number`, `status`
  - Metrics: `accuracy`, `balanced_accuracy`, `precision_macro`, `recall_macro`, `f1_macro`, `f1_weighted`, `roc_auc`
  - Timings: `training_seconds`, `inference_seconds`, `preprocessing_seconds`, `total_seconds`
  - Quantum & Hardware: `n_qubits`, `circuit_depth`, `optimizer`, `device`
  - Error: `error_message`
- **Formula Injection Safeguard:** Any cell beginning with `=`, `+`, `-`, `@`, `\t`, or `\r` is automatically prefixed with a single quote (`'`), neutralizing macro execution in Microsoft Excel, Google Sheets, and LibreOffice Calc while preserving visual text.

---

## 6. Verification & Test Suite Summary

- **`tests/test_storage_database.py` (7 tests):** Database initialization, foreign key constraint enforcement, atomic transaction rollback, concurrent thread read/write safety under WAL mode, NumPy JSON serialization, binary rejection, and formula injection sanitization.
- **`tests/test_experiment_repository.py` (5 tests):** Experiment CRUD, monotonic progress updates, run/aggregate persistence, startup recovery of interrupted jobs, and cascade deletions.
- **`tests/test_api_history.py` (8 tests):** History listing, pagination envelopes, status/dataset filtering, deterministic sorting, run/aggregate retrieval, 404 responses, and manager reconstruction from SQLite.
- **`tests/test_api_exports.py` (5 tests):** Complete JSON schema conformance, CSV headers and values, formula injection mitigation, 404 validation, and persistence survival across manager resets.
- **Targeted Suite:** 25 passed in 17.24s.
- **Full Regression Baseline:** 1,525 passed, 93 warnings, zero regressions.
