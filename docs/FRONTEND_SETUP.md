# QML Benchmark Studio — Frontend Setup & Architecture Guide

**Project:** QML Benchmark Studio  
**Workspace:** `D:\QUANTUM_PROJECT\`  
**Milestone:** Day 47 — React/TypeScript Frontend Foundation  
**Location:** `frontend/`  

---

## 1. Prerequisites & Environment Requirements

- **Node.js:** `>= v20.x` (Tested and verified on Node.js `v24.19.0`)
- **npm:** `>= v10.x` (Tested and verified on npm `11.17.0`)
- **Python Backend:** Python `>= 3.10` with dependencies in `.venv` (PennyLane, FastAPI, Scikit-learn, SQLite3)

---

## 2. Directory Structure

```text
frontend/
├── public/
│   └── favicon.svg                  # Quantum orbital SVG brand icon
├── src/
│   ├── components/
│   │   ├── common/                  # Reusable UI states & components
│   │   │   ├── EmptyState.tsx       # Standardized empty data container
│   │   │   ├── ErrorState.tsx       # Standardized error presentation & retry
│   │   │   ├── LoadingSpinner.tsx   # Bootstrap animated spinner
│   │   │   ├── PageHeader.tsx       # Consistent page header & breadcrumbs
│   │   │   └── StatusBadge.tsx      # Lifecycle state badges (pending to completed)
│   │   ├── layout/                  # Shell architecture
│   │   │   ├── AppLayout.tsx        # Outer grid + Framer Motion route animations
│   │   │   ├── Sidebar.tsx          # Collapsible research sidebar navigation
│   │   │   └── Topbar.tsx           # Health pulse indicator & quick actions
│   │   └── visualization/
│   │       └── PlotlyChart.tsx      # Lazy-loaded Plotly scientific chart container
│   ├── context/
│   │   └── AppContext.tsx           # Application-wide state & health provider
│   ├── hooks/
│   │   └── useBackendHealth.ts      # Polling hook with manual retry & capability detection
│   ├── pages/                       # 7 primary research dashboard routes
│   │   ├── Overview.tsx             # Studio overview, live health & recent runs
│   │   ├── DatasetStudio.tsx        # Built-in datasets & CSV upload foundation
│   │   ├── ExperimentConfiguration.tsx # VQC/Classical configuration studio
│   │   ├── ExperimentRunner.tsx     # Real-time execution telemetry & cancellation
│   │   ├── PerformanceComparison.tsx# Side-by-side empirical metrics & timing
│   │   ├── TrainabilityLab.tsx      # Barren plateau & gradient variance lab
│   │   ├── ReportsHistory.tsx       # SQLite persistent history & CSV/JSON exports
│   │   └── NotFound.tsx             # 404 handler with return navigation
│   ├── services/                    # Typed API client & endpoint modules
│   │   ├── apiClient.ts             # Axios instance, base URL, error parsing & downloads
│   │   ├── datasetService.ts        # Built-in, upload, profiling, target selection
│   │   ├── experimentService.ts     # Validation, submission, status, runs, aggregates
│   │   ├── exportService.ts         # Direct JSON & formula-safe CSV downloads
│   │   ├── healthService.ts         # Operational health & capability detection
│   │   ├── resultService.ts         # Full results envelope, metrics, confusion matrix
│   │   └── index.ts
│   ├── styles/                      # Research laboratory theme system
│   │   ├── global.css               # Global layout, resets, badges, cards
│   │   └── theme.css                # Color variables, shadows, fonts
│   ├── test/                        # Vitest & Testing Library suites
│   │   ├── apiClient.test.ts        # Error normalization & network handling
│   │   ├── App.test.tsx             # Shell rendering & 7-route resolution
│   │   ├── components.test.tsx      # Loading, Empty, Error, StatusBadge, Header
│   │   ├── setup.ts                 # Jest-DOM matchers
│   │   └── useBackendHealth.test.tsx# Health polling & state transitions
│   ├── types/                       # TypeScript interfaces mirroring Pydantic models
│   │   ├── common.ts                # HealthCheckResponse, ErrorResponse, APIInfo
│   │   ├── dataset.ts               # Metadata, profiles, upload, target selection
│   │   ├── experiment.ts            # Submission, state machine, progress, telemetry
│   │   ├── history.ts               # Persisted history, runs, aggregates
│   │   ├── results.ts               # Model results, confusion matrix, timing
│   │   └── index.ts
│   ├── App.tsx                      # Route declarations
│   └── main.tsx                     # React 19 entry point with Bootstrap imports
├── .env.example                     # Environment configuration template
├── index.html                       # HTML5 entry with metadata
├── package.json                     # Pinned dependencies & scripts
├── tsconfig.app.json                # TypeScript client configuration
├── tsconfig.json                    # Root project reference
└── vite.config.ts                   # Vite + Vitest + Proxy configuration
```

---

## 3. Installation & Getting Started

### 3.1 Install Dependencies
From the repository root or `frontend/` directory:

```powershell
cd D:\QUANTUM_PROJECT\frontend
npm install
```

### 3.2 Environment Configuration
Copy the template configuration:

```powershell
cp .env.example .env
```

Default settings in `.env.example`:
```env
# In development with Vite proxy, leave empty so requests route through localhost:5173 -> localhost:8000
VITE_API_BASE_URL=
```

---

## 4. Development & Runtime Commands

### 4.1 Start Development Server
```powershell
cd D:\QUANTUM_PROJECT\frontend
npm run dev
```
The frontend starts at: `http://localhost:5173`

### 4.2 Start Backend Server
In a separate terminal:
```powershell
cd D:\QUANTUM_PROJECT
.\.venv\Scripts\python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000 --reload
```
The FastAPI backend runs at: `http://127.0.0.1:8000` (Swagger UI at `http://127.0.0.1:8000/docs`).

### 4.3 Run Frontend Tests
```powershell
cd D:\QUANTUM_PROJECT\frontend
npm test
```
Executes all 29 automated tests across 4 test suites using Vitest and React Testing Library.

### 4.4 Production Build
```powershell
cd D:\QUANTUM_PROJECT\frontend
npm run build
```
Executes TypeScript typechecking (`tsc -b`) and Vite production bundling into `frontend/dist/`.

---

## 5. Vite Proxy & CORS Architecture

In development, Vite proxies all API calls to the FastAPI backend to avoid cross-origin overhead:

```typescript
// vite.config.ts
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
      '/health': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
});
```

The FastAPI backend concurrently maintains full CORS middleware in `backend/api/main.py`:
- `allow_origins`: `["http://localhost:5173", "http://127.0.0.1:5173"]`
- `allow_credentials`: `True`
- `allow_methods`: `["GET", "POST", "PUT", "DELETE", "OPTIONS"]`
- `allow_headers`: `["*"]`
- `expose_headers`: `["Content-Type", "Content-Disposition"]`

---

## 6. Route Registry

| Path | Page Name | Primary Capability |
|---|---|---|
| `/` | Overview | Dashboard metrics, backend health pulse, capability detection, recent experiments table |
| `/datasets` | Dataset Studio | Built-in Breast Cancer/Wine baselines, CSV upload, profiling, target selection |
| `/experiments/configure` | Experiment Configuration | Classical vs Quantum parameter selection, comparison modes, validation |
| `/experiments/runner` | Experiment Runner | Live sequential execution monitoring, monotonic progress, safe cancellation |
| `/comparison` | Performance Comparison | Side-by-side accuracy, F1, ROC-AUC, training time, and inference cost |
| `/trainability` | Trainability Lab | Barren plateau analysis, qubit scaling variance decay, causal cone audits |
| `/history` | Reports & History | SQLite experiment catalog, run breakdowns, streaming JSON/CSV exports |
| `*` | Not Found (404) | Fallback route with return navigation |

---

## 7. Overview & Dataset Studio Architecture (Day 48)

### 7.1 Overview Dashboard Integration
- **Summary Cards:** Global experiment totals are retrieved using pagination query `page=1, page_size=1` with status filters (`total`, `completed`, `running`, `failed`), ensuring counts accurately reflect the entire SQLite persistence layer rather than a single page slice.
- **Recent Experiments:** Fetches the top 5 most recent records sorted by `submitted_at desc` with status badges, progress bars, and model tags.
- **Built-in Datasets:** Dynamically rendered from `/api/v1/datasets/builtin` displaying sample counts, feature dimensions, and class targets.
- **Backend Health:** Reuses the centralized `useBackendHealth` hook with live connection pulse and one-click retry.

### 7.2 Dataset Studio Workflow
- **Dataset Selection:** Dual-tier catalog supporting built-in baselines (Breast Cancer, Wine) and custom uploaded datasets. Switching datasets employs an asynchronous request sequence token to prevent race conditions from overwriting active profiles.
- **CSV Upload:** Drag-and-drop file upload stream connected to `POST /api/v1/datasets/upload` (`multipart/form-data`) with client-side progress tracking and size safeguards.
- **Target Selection:** For uploaded CSVs, candidate target columns are listed in an interactive selector. Submitting designates the target via `POST /api/v1/datasets/select-target`, excluding the column from predictor features and re-evaluating class distributions.
- **Validation Audit:** Conforms to `docs/CSV_VALIDATION_RULES.md` and renders statuses `VALID`, `VALID_WITH_WARNINGS`, or `INVALID` with diagnostic items (affected columns, error codes, and suggested remediation).
- **Statistical Profiling:** Computes full exploratory distributions via `POST /api/v1/datasets/profile`, rendering interactive Plotly bar charts for class distribution, clean missingness summaries, and per-feature descriptive statistics (mean, std, min, median, max).
- **Dataset Deletion:** Custom datasets can be deleted via `DELETE /api/v1/datasets/{id}` with modal confirmation, purging both filesystem files and registry entries. Built-in datasets are protected against deletion.

---

## 8. Experiment Configuration Architecture (Day 49)

### 8.1 Workflow & State Management
- **Canonical State:** `ExperimentFormState` encapsulates the complete experiment definition in a single typed object. Switching between **Simple Mode** and **Advanced Mode** preserves 100% of state without resetting or discarding user inputs.
- **Dynamic Dependencies:** Controls and hyperparameter cards are conditionally rendered according to active model selections (Dummy, SVM, MLP, Random Forest, VQC, QKSVM) and feature selection methods (`none`, `mutual_info`, `anova_f`, `correlation`, `pca`). Deselecting a model hides its panel but retains its configured parameters.
- **Rule-Based Recommendations:** A one-click *"Apply Recommended Baselines"* action configures balanced defaults (Dummy Stratified, SVM RBF, Random Forest, VQC with 4 qubits and 2 layers) aligned with the transparent heuristics in `backend/classical/model_recommender.py`.
- **Client-Side Validation Engine (`experimentValidation.ts`):** Validates all inputs against computational bounds: 2–10 qubits, 1–4 circuit depth layers, positive regularization, valid feature reduction ranges, and non-empty selections. Disables submission and displays itemized feedback when blocking errors exist.
- **Backend Serialization Adapter (`experimentAdapter.ts`):** Transforms the canonical state into the exact Pydantic `ExperimentSubmissionRequest` schema expected by `POST /api/v1/experiments/run`.
- **Pre-Flight Verification:** Allows on-demand verification against `POST /api/v1/experiments/validate-config` before initiating execution.
- **Submission & Transition:** Upon successful submission (`HTTP 202 Accepted`), sets `activeExperimentId` in `AppContext` and navigates to `/experiments/runner?id={experiment_id}` for live execution telemetry.


