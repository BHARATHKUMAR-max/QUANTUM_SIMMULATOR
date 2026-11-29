# QML Benchmark Studio — REST API Architecture & Design Specification

**Project:** QML Benchmark Studio  
**Workspace:** `D:\QUANTUM_PROJECT\`  
**Milestone:** Day 43 — Backend API Foundation & Pydantic Contract  
**Entry Point:** `backend/api/main.py`  
**Configuration:** `backend/api/config.py`  
**Schemas:** `backend/api/schemas/`  
**Routes:** `backend/api/routes/`  
**Test Suite:** `tests/test_api.py`, `tests/test_api_schemas.py`  

---

## 1. Architectural Overview

The **QML Benchmark Studio REST API** is built using **FastAPI** to serve as the unified, high-performance communication bridge between the Python quantum ML research backend and the modern **React + TypeScript** web dashboard.

```
┌─────────────────────────────────────────────────────────────────┐
│                 React + TypeScript Web Frontend                 │
│              (Vite Dev Server @ http://localhost:5173)          │
└────────────────────────────────┬────────────────────────────────┘
                                 │ HTTP / JSON
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│                    FastAPI Backend Gateway                      │
│                  (Uvicorn @ http://127.0.0.1:8000)              │
│                                                                 │
│  - CORS Middleware (Vite origin whitelist, credentials safe)    │
│  - Standardized JSON Exception Handlers (422, 400, 404, 500)    │
│  - Automatic OpenAPI / Swagger Documentation (/docs, /redoc)    │
└────────────────────────────────┬────────────────────────────────┘
                                 │
         ┌───────────────────────┼───────────────────────┐
         ▼                       ▼                       ▼
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│ Dataset Routes  │     │ Experiment Rts  │     │ Trainability    │
│ /api/v1/datasets│     │ /api/v1/experim │     │ /api/v1/trainab │
└────────┬────────┘     └────────┬────────┘     └────────┬────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Core Research Engines                       │
│  - Data Pipelines (CSV validator, loader, profiler, scaler)     │
│  - Classical ML (Dummy, SVM, MLP, Random Forest)                │
│  - Quantum ML (PennyLane VQC, Angle/ZZ maps, Quantum Kernel SVM)│
│  - Model Evaluation (Accuracy, F1, ROC-AUC, Confusion Matrix)   │
│  - Trainability Suite (Causal cones, gradient variances, plots) │
└─────────────────────────────────────────────────────────────────┘
```

---

## 2. API Entry Point & Application Lifecycle

The main entry point is `backend/api/main.py`:
- **FastAPI Instance:** Instantiated with title `"QML Benchmark Studio API"`, version `"1.0.0"`, and research platform description.
- **Root Endpoint (`GET /`):** Returns high-level API metadata, semantic version, and documentation links.
- **Root Health Alias (`GET /health`):** Provides instant, non-invasive health status, Python runtime version, and safely detected backend capabilities without executing circuits.
- **Versioned Router Prefix:** All business endpoints are mounted under the `/api/v1` namespace.

---

## 3. Route Organization & Catalog

All versioned endpoints reside in `backend/api/routes/`:

| Router Module | Mount Prefix | Endpoints | Status / Purpose |
|---|---|---|---|
| `health.py` | `/` and `/api/v1` | `GET /health`<br>`GET /api/v1/health` | **Implemented.** Operational diagnostics and non-invasive capability detection. |
| `datasets.py` | `/api/v1/datasets` | `GET /builtin`<br>`POST /upload`<br>`POST /select-target`<br>`POST /validate`<br>`POST /profile`<br>`GET /{dataset_id}`<br>`DELETE /{dataset_id}` | **Implemented (Day 44).** Full lifecycle: built-in discovery, secure chunked upload (10 MB limit), target column selection, validation engine integration, statistical profiling, and file cleanup. See `docs/DATASET_API.md`. |
| `experiments.py` | `/api/v1/experiments` | `POST /validate-config`<br>`POST /run`<br>`GET /history`<br>`GET /{id}`<br>`GET /{id}/status`<br>`GET /{id}/config`<br>`GET /{id}/runs`<br>`GET /{id}/aggregates`<br>`POST /{id}/cancel` | **Implemented (Days 45–46).** Asynchronous non-blocking submission (HTTP 202), single-worker FIFO sequential execution daemon, monotonic progress telemetry, immutable snapshot and SHA-256 fingerprint, cooperative cancellation, SQLite durable persistence, and paginated history filtering. See `docs/EXPERIMENT_API.md` and `docs/EXPERIMENT_PERSISTENCE.md`. |
| `results.py` | `/api/v1/results` | `GET /{id}`<br>`GET /{id}/metrics`<br>`GET /{id}/confusion-matrix` | **Implemented (Days 45–46).** Retrieves completed benchmark metrics envelopes, confusion matrices, and model comparison summaries from SQLite durable storage or live worker state. |
| `trainability.py` | `/api/v1/trainability` | `GET /visualizations`<br>`GET /qubit-scaling-summary`<br>`GET /depth-entanglement-summary`<br>`POST /sweep` | **Implemented.** Returns interactive Plotly visualization manifests (Day 41) and audited causal cone metrics (Days 39–40). |
| `exports.py` | `/api/v1/exports` | `GET /{id}/json`<br>`GET /{id}/csv`<br>`POST /report`<br>`GET /{id}` | **Implemented (Day 46).** Full self-contained JSON bundle export conforming to experiment result schema and flat tabular CSV export protected against spreadsheet formula injection. Bundle report archive (501). |

---

## 4. Pydantic Schemas & Data Contract

All request payloads and response envelopes are strictly typed using Pydantic v2 in `backend/api/schemas/`:

### 4.1 Dataset Schemas (`schemas/datasets.py`)
- `DatasetSourceRequest`: Validates source origin (`builtin` vs. `upload`). Disallows directory traversal (`..`) or absolute filesystem paths.
- `DatasetMetadata`: Reports instance count, feature count, class labels, and target column.
- `DatasetProfileResponse`: Transmits statistical summaries, missing value counts, and feature type classifications.
- `DatasetUploadResponse`: Informs frontend of detected columns and target candidates.

### 4.2 Preprocessing Schemas (`schemas/preprocessing.py`)
- `PreprocessingConfigRequest`:
  - Scaling: `"standard"`, `"minmax"`, `"none"`, `"identity"`.
  - Imputation: `"mean"`, `"median"`, `"most_frequent"`, `"none"`.
  - Feature selection: `"none"`, `"mutual_info"`, `"anova_f"`, `"correlation"`, `"pca"`.
  - Validates that `k_features` is provided when MI or ANOVA is selected, and enforces bounds $2 \le k \le 30$.
  - Enforces Pearson correlation threshold bounds $0.5 \le \text{threshold} \le 0.99$.

### 4.3 Classical Model Schemas (`schemas/models.py`)
- `ClassicalModelItem`: Maps canonical identifier (`dummy`, `svm`, `mlp`, `random_forest`) with typed hyperparameter models:
  - `DummyHyperparameters`: Strategy selection (`most_frequent`, `prior`, `stratified`, `uniform`, `constant`).
  - `SVMHyperparameters`: Kernel (`linear`, `rbf`), $C > 0$, gamma (`scale`, `auto`, or positive float), Platt probability flag.
  - `MLPHyperparameters`: Layer architectures (e.g. `[100]` or `[50, 25]`), activation (`relu`, `tanh`, `logistic`), solver (`adam`, `sgd`, `lbfgs`), $\text{max\_iter} \ge 10$.
  - `RandomForestHyperparameters`: $\text{n\_estimators} \ge 1$, split criterion (`gini`, `entropy`, `log_loss`), tree depth.

### 4.4 Quantum Model Schemas (`schemas/quantum.py`)
- `QuantumConfigRequest`:
  - **CRITICAL SERVER-SIDE VALIDATION:**
    - Minimum qubits: **2**
    - Maximum qubits: **10**
    - **1 qubit is strictly rejected.**
    - **11 or more qubits are strictly rejected** due to exponential statevector memory constraints ($2^n$).
  - Circuit depth: Strictly bounded $1 \le D \le 4$.
  - Entanglement: `"linear"` or `"circular"`.
  - Rotation gates: Verified against Pauli generators (`RX`, `RY`, `RZ`).
  - Device: Restricted to PennyLane simulators (`"default.qubit"`, `"lightning.qubit"`).
  - Optimizer: Restricted to `"adam"` and `"cobyla"`.
  - Learning rate: Strictly bounded $0.0 < \eta \le 1.0$.

### 4.5 Evaluation & Status Schemas (`schemas/evaluation.py`, `schemas/experiment.py`)
- `EvaluationConfigRequest`: Test partition split ($0.1 \le \text{test\_size} \le 0.5$), stratification flag, random seeds ($1 \le N \le 10$), cross-validation folds ($2 \le k \le 10$).
- `EvaluationMetricsResponse`: Accuracy, balanced accuracy, macro/weighted precision, macro/weighted recall, macro/weighted F1, ROC-AUC.
- `ConfusionMatrixResponse`: 2D integer matrix with explicit class label ordering.
- `ExperimentStatusResponse` / `ExperimentProgressResponse`: Real-time lifecycle tracking matching `docs/schemas/experiment_state.schema.json` (`pending`, `validating`, `queued`, `running`, `completed`, `failed`, `cancelled`).

---

## 5. Security & CORS Configuration

Cross-Origin Resource Sharing (CORS) is configured in `backend/api/main.py` via `CORSMiddleware`:
- **Allowed Origins:** Defaults to `["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:3000"]`, fully configurable through the `CORS_ALLOWED_ORIGINS` environment variable.
- **Credentials:** `allow_credentials=True` enabled with explicit origins (wildcard `*` is strictly avoided).
- **HTTP Methods:** Restricted to `["GET", "POST", "PUT", "DELETE", "OPTIONS"]`.

---

## 6. Standardized Error Handling

All API errors return consistent JSON envelopes matching the `ErrorResponse` schema:

```json
{
  "error_code": "VALIDATION_ERROR",
  "message": "Request payload failed schema validation constraints.",
  "status_code": 422,
  "details": [
    {
      "field": "quantum_models -> 0 -> n_qubits",
      "message": "Value error, n_qubits must be between 2 and 10 (got 12). Simulations with 1 qubit are degenerate, and >10 qubits are restricted due to classical statevector memory limits (2^n).",
      "error_type": "value_error"
    }
  ],
  "timestamp": "2026-11-29T08:18:22.929905+00:00"
}
```

- **400 Bad Request:** Missing requirements or logical conflicts.
- **404 Not Found:** Requested resource or file not found.
- **422 Unprocessable Entity:** Pydantic schema validation failures with precise field paths.
- **500 Internal Server Error:** Generic error envelope masking internal tracebacks.
- **501 Not Implemented:** Documented placeholders for future milestones.

---

## 7. How to Run the Server

### Development Server:
```powershell
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Run Uvicorn development server with hot-reload
.\.venv\Scripts\python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000 --reload
```

### Accessing Documentation:
- **Interactive Swagger UI:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **ReDoc Documentation:** [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)
- **OpenAPI JSON Specification:** [http://127.0.0.1:8000/openapi.json](http://127.0.0.1:8000/openapi.json)

---

## 8. Frontend Integration Strategy (React + TypeScript)

The upcoming React frontend (Day 44+) will consume this API using an Axios or Fetch client layer:
1. **API Client:** Base URL configured to `http://127.0.0.1:8000/api/v1`.
2. **TypeScript Contracts:** Generated directly from the OpenAPI schema (`/openapi.json`) or mirroring `backend/api/schemas/`.
3. **Configuration Validation:** The frontend calls `POST /api/v1/experiments/validate-config` before scheduling runs, providing instantaneous feedback on qubit and depth constraints.
4. **Trainability Dashboard:** The frontend embeds interactive Plotly charts using metadata retrieved from `GET /api/v1/trainability/visualizations`.
