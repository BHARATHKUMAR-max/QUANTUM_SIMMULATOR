# QML Benchmark Studio

A research-oriented platform for benchmarking **Quantum Machine Learning (QML)** against **Classical Machine Learning** models. Built as a 6th-semester academic research project.

---

## Project Description

QML Benchmark Studio provides a reproducible experimental environment to train, evaluate, and compare quantum-enhanced and classical machine learning pipelines on structured datasets. Results are visualised through an interactive web dashboard, enabling side-by-side analysis of predictive performance, computational cost, and training behaviour.

> **Note:** Quantum circuits are simulated using PennyLane's `default.qubit` simulator and therefore execute on **classical hardware**. No quantum speedup is claimed or expected.

---

## Research Objectives

1. **Performance comparison** — Evaluate and compare the predictive accuracy, precision, recall, and F1-score of QML models against classical ML baselines (e.g., SVM, Random Forest, Logistic Regression) on the same datasets.
2. **Computational cost analysis** — Measure and compare training time, inference latency, and resource usage between quantum-circuit-based and classical models.
3. **Trainability investigation** — Study the trainability of parameterised quantum circuits, including the detection and characterisation of *barren plateau* behaviour in gradient landscapes.

---

## Technology Stack

| Layer | Technology |
|---|---|
| Quantum ML | [PennyLane](https://pennylane.ai/) |
| Classical ML | [Scikit-learn](https://scikit-learn.org/) |
| Numerical computing | [NumPy](https://numpy.org/), [Pandas](https://pandas.pydata.org/) |
| Backend API | [FastAPI](https://fastapi.tiangolo.com/) + [Uvicorn](https://www.uvicorn.org/) |
| Frontend framework | [React](https://react.dev/) + [TypeScript](https://www.typescriptlang.org/) |
| UI components | [Bootstrap](https://getbootstrap.com/) |
| Animations | [Framer Motion](https://www.framer.com/motion/) |
| Data visualisation | [Plotly.js](https://plotly.com/javascript/) |
| Testing | [pytest](https://pytest.org/) (1544 backend tests) + [Vitest](https://vitest.dev/) (85 frontend tests across 13 suites) |

---

## Project Structure

```text
QUANTUM_SIMMULATOR/
│
├── frontend/               # React + TypeScript web dashboard
│   ├── public/
│   └── src/
│       ├── components/     # Reusable UI components
│       ├── pages/          # Route-level page components
│       ├── layouts/        # Page layout wrappers
│       ├── animations/     # Framer Motion animation definitions
│       ├── services/       # API client and service functions
│       ├── hooks/          # Custom React hooks
│       ├── context/        # React context providers
│       └── styles/         # Global and module CSS/SCSS
│
├── backend/                # Python backend
│   ├── api/
│   │   └── routes/         # FastAPI route handlers
│   ├── data/               # Ingestion, schemas, validation, splitting, and preprocessing
│   │   ├── csv_validator.py
│   │   ├── dataset_loader.py
│   │   ├── dataset_profiler.py
│   │   ├── preprocessing.py
│   │   ├── schemas.py
│   │   └── splitting.py
│   ├── classical/          # Classical ML model implementations
│   ├── quantum/            # PennyLane quantum circuit implementations
│   ├── training/           # Training loop orchestration
│   ├── evaluation/         # Metrics and evaluation utilities
│   └── storage/            # Result persistence helpers
│
├── configs/                # Experiment configuration files (YAML/JSON)
├── docs/                   # Formal scope, backlog, architecture, schemas, and rules
│   ├── ARCHITECTURE.md
│   ├── CSV_VALIDATION_RULES.md
│   ├── DATA_FLOW.md
│   ├── MVP_SCOPE.md
│   ├── DEVELOPMENT_BACKLOG.md
│   ├── MVP_ACCEPTANCE_CHECKLIST.md
│   └── schemas/
│       ├── experiment_config.schema.json
│       ├── experiment_result.schema.json
│       └── experiment_state.schema.json
├── tests/                  # Pytest test suite (1525 automated tests)
├── reports/                # Generated dataset profiles, tables, and figures
│   └── dataset_profiles/
│       ├── breast_cancer/
│       └── wine/
│
├── requirements.txt        # Python dependencies (pinned versions)
├── README.md
└── .gitignore
```

---

## Project Documentation

Detailed project planning, technical architecture, and acceptance criteria are maintained in `docs/`:

- [Architecture Specification](docs/ARCHITECTURE.md) — 8-layer architecture, module responsibilities, SQLite schema, and engineering rules.
- [Data Flow Specification](docs/DATA_FLOW.md) — 11-step experiment lifecycle, state machine, model dispatching, and reproducibility.
- [CSV Validation Rules](docs/CSV_VALIDATION_RULES.md) — Specification for CSV file health checks, target selection, error catalogue, and response schema.
- [Data Splitting & Preprocessing](docs/DATA_SPLITTING_AND_PREPROCESSING.md) — Leakage-safe partitioning, ColumnTransformer pipelines, CV fold isolation, and usage patterns.
- [Feature Selection Specification](docs/FEATURE_SELECTION.md) — Supervised feature selection with Mutual Information and ANOVA F-value ranking.
- [Correlation Filtering & PCA](docs/CORRELATION_AND_PCA.md) — Unsupervised Pearson collinearity filtering and PCA dimensional reduction.
- [Comparison Modes Specification](docs/COMPARISON_MODES.md) — Three comparison modes (Mode A: Matched, Mode B: Quantum-Limited, Mode C: Best Practical) and qubit constraints.
- [Data Pipeline Integration Guide](docs/DATA_PIPELINE_INTEGRATION.md) — Unified 8-stage data pipeline invariants, leakage audits, and end-to-end integration tests.
- [Classical Baseline & Common Evaluation Metrics](docs/CLASSICAL_BASELINE_AND_METRICS.md) — Model-agnostic evaluation engine, `DummyBaseline` implementation, confusion matrix preservation, and One-vs-Rest ROC-AUC conventions.
- [Classical Support Vector Classification](docs/CLASSICAL_SVM.md) — Configurable Linear and RBF SVM models, decision functions, Platt scaling probability overhead, and CPU hardware execution.
- [Classical Multi-Layer Perceptron](docs/CLASSICAL_MLP.md) — Feed-forward neural network classifier, configurable hidden layers, activation functions, convergence diagnostics, and CPU execution.
- [Classical Random Forest Classifier](docs/CLASSICAL_RANDOM_FOREST.md) — Bagged decision tree ensemble classifier, configurable tree depth/estimators, Gini impurity feature importances, and multi-core CPU execution.
- [Model Configuration & Recommendations](docs/MODEL_CONFIGURATION_AND_RECOMMENDATIONS.md) — Typed model configuration schemas, validation rules, model registry, and transparent rule-based recommendation engine.
- [Cross-Validation & Hyperparameter Tuning](docs/CROSS_VALIDATION_AND_TUNING.md) — Strictly leakage-safe stratified k-fold cross-validation, custom deterministic grid search, fold-local preprocessing, and held-out test evaluation.
- [Repeated Runs & Statistical Aggregation](docs/REPEATED_RUNS_AND_AGGREGATION.md) — Five-run reproducible protocol (seeds 42, 101, 202, 303, 404), fair multi-model shared partitions, sample standard deviation (ddof=1), and honest reporting.
- [Classical Benchmark Report](reports/classical_benchmark/CLASSICAL_BENCHMARK_REPORT.md) — Comprehensive empirical reference baselines on Breast Cancer and Wine datasets, 5-run stability tables, confusion matrices, runtime, and MLP convergence analysis.
- [Quantum Simulator Setup](docs/QUANTUM_SIMULATOR_SETUP.md) — PennyLane quantum development environment, simulator backends (default.qubit & lightning.qubit), parameterized circuits, autodiff gradients, determinism, and classical simulation bounds.
- [Quantum Angle Encoding](docs/QUANTUM_ANGLE_ENCODING.md) — Reusable feature-to-qubit angle encoding module, linear scaling to [-π, π], strict training-only fitting, out-of-range clipping, and 1-to-1 sequential wire mapping.
- [Parameterized VQC Circuit](docs/QUANTUM_VQC_CIRCUIT.md) — Reusable parameterized Variational Quantum Circuit, trainable rotation sequences (RX, RY, RZ), linear and circular CNOT entanglement, multi-qubit Pauli-Z expectations, autodiff gradients, and circuit visualizations.
- [VQC Classification Interface](docs/QUANTUM_VQC_CLASSIFICATION.md) — Binary and multiclass VQC prediction interface, single-wire expectation probability mapping, multiclass linear head + softmax, label preservation, and evaluation framework integration.
- [VQC Training](docs/QUANTUM_VQC_TRAINING.md) — Cross-entropy objectives, Adam and COBYLA optimizer loops, joint parameter training, validation monitoring, early stopping, training history, and classical simulation cost limitations.
- [VQC Reproducibility & Numerical Safety](docs/QUANTUM_VQC_REPRODUCIBILITY.md) — Deterministic seeding with NumPy SeedSequence, minibatch and full-batch training, active NaN/Inf loss and gradient guardrails, and repeated runs failure containment.
- [VQC Evaluation & Timing](docs/VQC_EVALUATION_AND_TIMING.md) — Shared metrics integration, separate computational timing, quantum metadata, PennyLane tracker telemetry, matched-input verification, and common experiment result schema conformance.
- [VQC Dataset Validation](docs/VQC_DATASET_VALIDATION.md) — End-to-end VQC validation across Breast Cancer Wisconsin Diagnostic and Wine datasets, convergence trajectories, and execution timing benchmarks.
- [Quantum Fidelity Kernel](docs/QUANTUM_FIDELITY_KERNEL.md) — Reusable PennyLane quantum state fidelity kernel, second-order Pauli expansion, Gram matrix positive semi-definiteness, and adjoint circuit evaluation.
- [ZZ Feature Map Architecture](docs/ZZ_FEATURE_MAP.md) — Reusable ZZ entangling quantum feature map, configurable repetitions, linear and circular entanglement, Havlíček/product phase formulas, and publication-quality circuit visualization.
- [Quantum Kernel Matrices](docs/QUANTUM_KERNEL_MATRICES.md) — Gram matrix generation, O(N) statevector evaluations, symmetry and diagonal checks, and progress callbacks.
- [Quantum Kernel SVM](docs/QUANTUM_KERNEL_SVM.md) — Precomputed quantum fidelity kernel integration with scikit-learn SVC, binary and multiclass classification, and separate timings.
- [Quantum Kernel Resource Management](docs/QUANTUM_KERNEL_RESOURCE_MANAGEMENT.md) — Quantum Gram matrix caching, deterministic SHA-256 fingerprinting, stratified subsampling, sample caps, and memory guardrails.
- [Quantum Kernel SVM Evaluation](docs/QUANTUM_KERNEL_SVM_EVALUATION.md) — Day 34 structured evaluation on Breast Cancer and Wine, qubit/repetition matrix, matched classical baselines, kernel diagnostics, and scalability analysis.
- [Fair Classical-Quantum Comparison](docs/FAIR_CLASSICAL_QUANTUM_COMPARISON.md) — Day 35 integrated benchmark comparison across Mode A (Matched Reduced Features), Mode B (Quantum-Limited Features), and Mode C (Best Practical Configuration).
- [Trainability Visualizations](docs/TRAINABILITY_VISUALIZATIONS.md) — Day 41 interactive Plotly visualization suite for qubit-scaling, depth-entanglement, norm distributions, per-layer statistics, and VQC convergence curves.
- [VQC Trainability Findings](docs/TRAINABILITY_FINDINGS.md) — Day 42 research synthesis and findings summary across the Days 36–41 trainability campaign.
- [Trainability Comprehensive Report](reports/trainability/TRAINABILITY_FINDINGS_REPORT.md) — Formal 13-section research report on VQC gradient landscapes, causal cone dynamics, and barren plateau analysis.
- [REST API Architecture & Design](docs/API_DESIGN.md) — Day 43 FastAPI application architecture, Pydantic schemas, server-side validation guardrails, and CORS configuration.
- [Experiment Execution API](docs/EXPERIMENT_API.md) — Day 45 asynchronous experiment submission, worker execution, progress telemetry, and cancellation.
- [Experiment Persistence & Exports](docs/EXPERIMENT_PERSISTENCE.md) — Day 46 durable SQLite storage, migrations, history API, and CSV/JSON exports with formula injection safeguards.
- [Frontend Setup & Architecture](docs/FRONTEND_SETUP.md) — Day 47 React, TypeScript, Vite, Bootstrap, Framer Motion, Plotly.js, and FastAPI integration foundation.
- [JSON Schemas](docs/schemas/) — Formal Draft 2020-12 validation schemas for configuration, results, and execution state.
- [MVP Scope](docs/MVP_SCOPE.md) — Formal specifications for datasets, models, trainability analysis, fair comparison modes, and documented research limitations.
- [Development Backlog](docs/DEVELOPMENT_BACKLOG.md) — Actionable 12-epic development task backlog prioritized across the 8-week schedule.
- [MVP Acceptance Checklist](docs/MVP_ACCEPTANCE_CHECKLIST.md) — Independent verification criteria for final MVP completion.
- [Final Demonstration Script](reports/FINAL_DEMO_SCRIPT.md) — Step-by-step 12–15 minute live demonstration walkthrough with fallback plans.
- [Final Research Summary](reports/FINAL_RESEARCH_SUMMARY.md) — Complete scientific synthesis across Days 1–52, mathematical invariants, and empirical comparisons.
- [Final MVP Audit Report](reports/FINAL_MVP_AUDIT.md) — End-to-end integration and release-readiness assessment covering all 7 pages and workflows.

---

## Getting Started

### Prerequisites

- Python 3.11+ (project developed on Python 3.13)
- Git

### 1. Clone the repository

```bash
git clone https://github.com/BHARATHKUMAR-max/QUANTUM_SIMMULATOR.git
cd QUANTUM_SIMMULATOR
```

### 2. Create the virtual environment

```bash
# Windows
python -m venv .venv

# macOS / Linux
python3 -m venv .venv
```

### 3. Activate the virtual environment

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Windows (Command Prompt)
.venv\Scripts\activate.bat

# macOS / Linux
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the test suite

```bash
python -m pytest tests/ -v
```

### 6. Run the FastAPI Development Server

```bash
# Start backend API on http://127.0.0.1:8000
python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000 --reload
```

- **Interactive Swagger UI:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **ReDoc Documentation:** [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)
- **Health Endpoint:** [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
- **Dataset API (Day 44):** Full RESTful dataset operations (`/builtin`, `/upload`, `/select-target`, `/validate`, `/profile`, `/{id}`, `DELETE /{id}`). See [docs/DATASET_API.md](docs/DATASET_API.md).

### 7. Run the React + TypeScript Frontend

```bash
# In a new terminal, navigate to frontend directory
cd frontend

# Install Node dependencies (first time only)
npm install

# Start development server on http://localhost:5173
npm run dev

# Run frontend tests
npm test

# Production build
npm run build
```

See [Frontend Setup Guide](docs/FRONTEND_SETUP.md) for architecture, proxy configuration, and component usage.

---

## Dataset Loading, Validation & Profiling

QML Benchmark Studio provides a unified, reusable dataset ingestion pipeline that supports:
1. **Built-in Breast Cancer Wisconsin (Diagnostic)** benchmark (binary classification, 569 instances, 30 features).
2. **Built-in Wine Recognition** benchmark (multiclass classification, 178 instances, 13 features, 3 cultivars).
3. **User-provided CSV datasets** (binary and multiclass, UTF-8 / UTF-8 BOM, numerical and categorical features).

All datasets are encapsulated inside a standardized `DatasetBundle` container with strict target isolation ($X$ contains no target leakage) and semantic feature type identification.

### Python API Usage Examples

#### 1. Loading Built-in Benchmarks

```python
from backend.data import load_dataset, load_breast_cancer_data, load_wine_data

# Load Breast Cancer Wisconsin
bc_bundle = load_dataset("breast_cancer")
print(bc_bundle.X.shape)       # (569, 30)
print(bc_bundle.target_names)  # ['malignant', 'benign']

# Load Wine Recognition
wine_bundle = load_dataset("wine")
print(wine_bundle.X.shape)       # (178, 13)
print(wine_bundle.target_names)  # ['class_0', 'class_1', 'class_2']
```

#### 2. Validating a User-Provided CSV Dataset

Before loading a custom CSV, audit its structural integrity and data health using `validate_csv_dataset`:

```python
from backend.data import validate_csv_dataset

result = validate_csv_dataset(
    file_path="data/my_customer_churn.csv",
    target_column="churn",  # Mandatory explicit target selection
    min_rows=15            # Minimum 15 rows required for train/test splitting
)

print("Status:", result.validation_status)  # 'VALID', 'VALID_WITH_WARNINGS', or 'INVALID'
print("Rows:", result.row_count, "Columns:", result.column_count)
print("Numerical Features:", result.numerical_columns)
print("Categorical Features:", result.categorical_columns)

if not result.is_valid:
    for error in result.errors:
        print(f"[{error.code}] {error.message} -> Action: {error.suggested_action}")
```

#### 3. Loading a Validated User CSV Dataset

Load the CSV into a standardized `DatasetBundle` with original labels and feature types preserved:

```python
from backend.data import load_csv_dataset, load_dataset

# Direct loader
bundle = load_csv_dataset(
    file_path="data/my_customer_churn.csv",
    target_column="churn",
    dataset_name="customer_churn"  # Optional, defaults to file stem
)

# Or via the unified dispatch interface
bundle = load_dataset(
    dataset_name="csv",
    file_path="data/my_customer_churn.csv",
    target_column="churn"
)

print(bundle.dataset_name)     # 'customer_churn'
print(bundle.feature_types)    # {'tenure': 'numerical', 'contract': 'categorical', ...}
print(bundle.target_classes)   # Original labels preserved: ['No', 'Yes']
```

#### 4. Generating and Exporting Dataset Profiles

Compute comprehensive descriptive statistics, class distributions, missingness audits, variance analysis, and Pearson correlation matrices:

```python
from backend.data import profile_dataset, export_profile

# Compute profile
profile = profile_dataset(bundle)

# Export complete report suite (profile.json, CSV summaries, findings.md, 5 PNG plots)
artifacts = export_profile(
    profile=profile,
    bundle=bundle,
    output_dir="reports/dataset_profiles/customer_churn"
)

for filename, filepath in artifacts.items():
    print(f"Generated: {filename} -> {filepath}")
```

#### 5. Leakage-Safe Splitting & Preprocessing (Day 7 & 8)

Perform reproducible stratified train/test partitioning and feature transformation with strict training-only estimator fitting. All preprocessing strategies are configurable via `PreprocessingConfig`:

```python
from backend.data import (
    load_dataset,
    prepare_split_and_preprocessed_data,
    create_stratified_cv_splits,
    prepare_cv_fold_data,
)
from backend.data.schemas import PreprocessingConfig

# 1. Load dataset
bundle = load_dataset("breast_cancer")

# 2. Configure preprocessing strategies (all options below are the defaults)
cfg = PreprocessingConfig(
    numerical_imputation="median",   # or "mean"
    numerical_scaling="standard",    # or "minmax", "none"
    categorical_encoding="onehot",   # or "ordinal"
    preserve_empty_features=True,    # keep all-NaN training columns in output
)

# 3. Split and preprocess in a single leakage-safe step
result = prepare_split_and_preprocessed_data(
    dataset_bundle=bundle,
    test_size=0.2,
    random_state=42,
    stratify=True,
    preprocessor_config=cfg,
)

print("X_train shape:", result.X_train_processed.shape)  # (455, 30)
print("X_test shape:", result.X_test_processed.shape)    # (114, 30)

# 4. Stratified cross-validation inside training set only
folds = create_stratified_cv_splits(result.split.X_train, result.split.y_train, n_splits=3)
for fold in folds:
    fold_prep, x_tr_proc, x_val_proc, y_tr, y_val = prepare_cv_fold_data(
        result.split.X_train, result.split.y_train, fold, config=cfg
    )
    # Train classical/quantum models on x_tr_proc; evaluate on x_val_proc
```

#### 6. Supervised Feature Selection (Day 9)

Apply leakage-safe Mutual Information or ANOVA F-test feature selection after preprocessing:

```python
from backend.data.feature_selection import fit_selector, transform_with_selector, build_selection_preview
from backend.data.schemas import FeatureSelectionConfig

# Configure selection (auto, manual, or proportion-based)
sel_cfg = FeatureSelectionConfig(
    method="anova",      # or "mutual_info"
    mode="manual",       # or "auto"
    k_features=15,       # manual: exact count; auto: upper bound
    random_state=42,     # used by mutual_info for reproducibility
)

# Fit selector on preprocessed training data ONLY
selector = fit_selector(X_train_proc, split.y_train, sel_cfg)

# Apply selection (transform-only on test — no leakage)
X_train_sel = transform_with_selector(selector, X_train_proc)  # (n_train, 15)
X_test_sel  = transform_with_selector(selector, X_test_proc)   # (n_test,  15)

# Get JSON-serializable preview for API/frontend
preview = build_selection_preview(selector)
# preview.features: [{name, score, rank, selected, pvalue}, ...]
```

See [docs/FEATURE_SELECTION.md](docs/FEATURE_SELECTION.md) for full specification.

#### 7. Correlation Filtering & PCA (Day 10)

Remove collinear features or project onto principal components:

```python
from backend.data.correlation_filter import fit_correlation_filter, transform_with_filter
from backend.data.dimensionality_reduction import fit_pca, transform_with_pca
from backend.data.schemas import CorrelationFilterConfig, PCAConfig

# Correlation filter (removes |r| >= 0.95 features deterministically)
filter_art = fit_correlation_filter(X_train_proc, CorrelationFilterConfig(threshold=0.95))
X_train_filt = transform_with_filter(filter_art, X_train_proc)

# PCA dimensionality reduction (Mode A: n_components=4, or Mode B: variance_target=0.95)
pca_art = fit_pca(X_train_filt, PCAConfig(n_components=4))
X_train_pca = transform_with_pca(pca_art, X_train_filt)  # Output columns: PC1..PC4
```

See [docs/CORRELATION_AND_PCA.md](docs/CORRELATION_AND_PCA.md) for full specification.

#### 8. Comparison Modes & Qubit Compatibility (Day 11)

Partition and validate datasets under three formal comparison modes:

```python
from backend.data.comparison_modes import prepare_comparison_mode
from backend.data.schemas import ComparisonModeConfig, PCAConfig

# Mode A: Matched Reduced Features (PRIMARY SCIENTIFIC MODE)
cfg_a = ComparisonModeConfig(
    mode="matched_reduced",
    reduction_method="pca",
    pca_config=PCAConfig(n_components=4),
    qubit_count=4,
)
res_a = prepare_comparison_mode(X_train_proc, split.y_train, X_test_proc, split.y_test, config=cfg_a)
print("Matched inputs:", res_a.is_matched_input)  # True

# Mode B: Quantum-Limited Features (Qubit count determines reduction)
cfg_b = ComparisonModeConfig(mode="quantum_limited", qubit_count=4, reduction_method="anova")
res_b = prepare_comparison_mode(X_train_proc, split.y_train, X_test_proc, split.y_test, config=cfg_b)

# Mode C: Best Practical Configuration (Practical comparison, unmatched representations)
cfg_c = ComparisonModeConfig(mode="best_practical", classical_reduction_method="none", quantum_reduction_method="pca", qubit_count=4)
res_c = prepare_comparison_mode(X_train_proc, split.y_train, X_test_proc, split.y_test, config=cfg_c)
print("Matched inputs:", res_c.is_matched_input)  # False (Practical comparison)
```

See [docs/COMPARISON_MODES.md](docs/COMPARISON_MODES.md) for full specification.

### 9. Classical Baseline & Model-Independent Evaluation

Train the zero-knowledge `DummyBaseline` and compute comprehensive, JSON-serializable evaluation metrics across classical and quantum models:

```python
from backend.classical import DummyBaseline
from backend.evaluation import evaluate_predictions

# Fit the classical dummy baseline strictly on training data
baseline = DummyBaseline()
baseline.fit(X_train_proc, split.y_train)

# Predict class labels and probabilities on held-out test data
y_pred = baseline.predict(X_test_proc)
y_proba = baseline.predict_proba(X_test_proc)

# Compute standardized metrics (Accuracy, Macro/Weighted F1, OvR ROC-AUC, Confusion Matrix)
results = evaluate_predictions(
    y_true=split.y_test,
    y_pred=y_pred,
    y_proba=y_proba,
    class_labels=bundle.target_classes,
)

print("Accuracy:", results.accuracy)
print("ROC-AUC:", results.roc_auc)
print("Experiment Schema Output:", results.to_experiment_metrics_dict())
```

See [docs/CLASSICAL_BASELINE_AND_METRICS.md](docs/CLASSICAL_BASELINE_AND_METRICS.md) for full specification.

### Exported Artifacts

Reports and analytical summaries are exported to `reports/dataset_profiles/<dataset_name>/`:
- `profile.json` — Comprehensive, JSON-serializable dataset metadata and metrics.
- `descriptive_statistics.csv` — Feature-by-feature numerical summaries (mean, std, min, quantiles, max, variance, range).
- `categorical_statistics.csv` — Categorical summaries (counts, unique categories, mode, frequency) when non-numeric columns exist.
- `class_distribution.csv` — Sample counts and proportions across target classes.
- `correlation_matrix.csv` — Pairwise Pearson correlation coefficients on numerical features.
- `findings.md` — Human-readable markdown research brief detailing key distributions, collinearity, and non-leakage guidance.
- Visualization figures (`.png`):
  1. `class_distribution.png` — Target class distribution bar chart with percentages.
  2. `feature_distributions.png` — Class-conditioned histograms across representative features.
  3. `correlation_heatmap.png` — Pearson correlation coefficient heatmap.
  4. `feature_boxplots.png` — Standardized (z-scored) distribution boxplots.
  5. `feature_variance.png` — Logarithmic feature variance comparisons.

---

## System Architecture

```mermaid
graph TD
    subgraph Frontend["React 19 + TypeScript Frontend (Vite)"]
        UI1["Overview & Health Dashboard"]
        UI2["Dataset Studio (Built-ins & Upload)"]
        UI3["Experiment Configuration & Guardrails"]
        UI4["Experiment Runner (Live Telemetry)"]
        UI5["Performance Comparison (Metrics & Timing)"]
        UI6["Trainability Lab (Causal Cone & Scaling)"]
        UI7["Reports & History (SQLite & Export)"]
    end

    subgraph API["FastAPI 0.165.0 REST Layer"]
        R1["/health & /provenance"]
        R2["/datasets (upload, validate, profile)"]
        R3["/experiments (validate-config, run, status)"]
        R4["/trainability (qubit-scaling, topologies, runs)"]
        R5["/exports (sanitized CSV, durable JSON)"]
    end

    subgraph CoreEngine["Scientific Execution Core"]
        M1["Data Pipeline (Leakage-Safe Partitioning, PCA, Selection)"]
        M2["Classical ML (Dummy, SVM, Random Forest, MLP)"]
        M3["Quantum ML (PennyLane VQC, Parameter-Shift Gradients)"]
        M4["Quantum Kernel (ZZ/Z Feature Maps, Gram Matrices, QKSVM)"]
        M5["Metrics Evaluator & Statistical Aggregator (ddof=1)"]
    end

    subgraph Storage["Persistence & Artifacts"]
        DB[("SQLite Database: qml_benchmark_studio.db")]
        CACHE["Quantum Kernel Gram Matrix Cache"]
        REPORTS["JSON / CSV / Markdown Research Artifacts"]
    end

    Frontend -->|HTTP / JSON REST| API
    API --> CoreEngine
    CoreEngine --> Storage
```

---

## Web Dashboard Suite (7 Pages)

QML Benchmark Studio features a full-featured research dashboard:

1. **Overview Dashboard (`/`):** System health, dynamic runtime detection (PennyLane, scikit-learn), aggregate experiment stats, and prominent scientific disclaimer.
2. **Dataset Studio (`/datasets`):** Catalog of built-in datasets (Breast Cancer, Wine) with feature distributions, correlation heatmaps, class balances, and streaming CSV upload with UTF-8 security controls.
3. **Experiment Configuration (`/experiments/configure`):** Interactive builder enforcing **Matched Reduced Features (Fair Comparison)**, classical baseline selection, quantum parameterization, and boundary guardrails (2–10 qubits, depth 1–4).
4. **Experiment Runner (`/experiments/runner/:id`):** Real-time execution telemetry, stage-by-stage progress bar, structured event logs, and cancellation support.
5. **Performance Comparison (`/experiments/comparison`):** Cross-model tabular metrics (Mean ± Std, $ddof=1$), multi-class confusion matrices, and separated computational timings (preprocessing, training, inference, quantum kernel construction).
6. **Trainability Lab (`/trainability`):** Deep empirical analysis of 396 campaign executions, qubit scaling, the Day 39 Causal Cone invariant ($\operatorname{Var}_{active} \approx 0.0226 \pm 0.0011$, 8 active parameters), initialization strategies, and topology spreading.
7. **Reports & History (`/reports`):** Searchable historical run table backed by SQLite, per-experiment configuration inspection, sanitized CSV export (formula injection safe), and durable JSON bundles.

---

## Troubleshooting Guide

| Symptom | Root Cause | Solution |
|---|---|---|
| **Frontend displays "Backend Disconnected"** | FastAPI server is stopped or port 8000 is occupied | Verify `.\.venv\Scripts\python -m uvicorn backend.api.main:app --port 8000` is running in powershell. |
| **Qubit count or depth inputs disabled/red** | Selected values outside safe bounds (2–10 qubits, depth 1–4) | Stay within 2–10 qubits and depths 1–4. Larger configurations trigger memory exhaustion ($2^n$ statevectors) or barren plateaus. |
| **CSV upload returns HTTP 415 or 422** | Uploaded file is non-CSV, empty, or non-UTF-8 | Ensure file ends in `.csv`, contains $\ge 2$ columns and rows, and is saved with standard UTF-8 encoding. |
| **Quantum model takes long to train** | Statevector simulation on CPU scales as $O(2^n)$ | Reduce qubit count to 4, depth to 1 or 2, and epochs to 5 for interactive testing. |

---

## Simulator Note

All quantum circuits in this project use PennyLane's **`default.qubit`** simulator. This is a pure-state statevector simulator that runs entirely on classical CPU/GPU hardware. It is chosen for its simplicity, reproducibility, and suitability for small-scale academic benchmarking. No access to real quantum hardware is required.

---

## Development Roadmap

| Week | Milestone |
|---|---|
| 1 | Environment setup and project scaffolding (completed) |
| 2 | Dataset pipeline, CSV validation, and profiling (completed) |
| 3 | Classical ML baseline models |
| 4 | Quantum circuit design and QML models |
| 5 | Training orchestration and benchmarking |
| 6 | Evaluation metrics and barren plateau analysis |
| 7 | FastAPI backend and React dashboard |
| 8 | Final report, documentation, and polish |

---

## License

Academic research project — 6th Semester, 2026.
