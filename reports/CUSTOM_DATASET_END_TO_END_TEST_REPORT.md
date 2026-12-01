# QML Benchmark Studio — Complete Application Test Report Using Custom Synthetic Dataset

**Workspace:** `D:\QUANTUM_PROJECT\`  
**Date:** 30 November 2026  
**Auditor:** Antigravity Autonomous Agent  
**Dataset Under Test:** `data/test_fixtures/qml_demo_multiclass_dataset.csv`  
**Final Assessment:** **FULL END-TO-END TEST PASSED**

---

## 1. Executive Summary

A comprehensive, end-to-end integration and research validation of **QML Benchmark Studio** was executed using an external custom synthetic multiclass dataset (`qml_demo_multiclass_dataset.csv`).

Every primary workflow of the platform was exercised in a true live environment consisting of the FastAPI backend (`http://127.0.0.1:8000`), the React + TypeScript frontend (`http://localhost:5173`), and local headless browser automation:
1. **Dataset Ingestion & Studio:** CSV upload, candidate target designation, schema validation, and statistical profiling.
2. **Preprocessing Pipeline:** Leakage-free 80/20 train/test split, stratified class partitioning, StandardScaler fitting on training subspace.
3. **Multi-Model Benchmark Execution:** Side-by-side training and evaluation of 5 distinct models under identical split seeds ($S=42$):
   - **Classical Baselines:** DummyClassifier, RBF Support Vector Classifier (SVM), and Random Forest.
   - **Quantum Baselines:** Variational Quantum Classifier (VQC) with 6 qubits, and Quantum Kernel SVM (QKSVM) with 6-qubit ZZ feature map.
4. **Lifecycle & Persistence:** Real-time state transitions, progress tracking to 100%, SHA-256 configuration fingerprinting, and SQLite storage.
5. **Analytics & Performance Comparison:** 3×3 multiclass confusion matrices, computational timing breakdown, and provenance telemetry.
6. **Exports & Governance:** JSON bundle download, tabular CSV download, and history catalog filtering.
7. **Negative & Adversarial Testing:** 7 distinct boundary validation probes tested against API guardrails.
8. **Multi-Viewport Browser Verification:** All 7 application pages visually verified across Desktop (1440×900), Tablet (768×1024), and Mobile (390×844) viewports.

---

## 2. Dataset Specifications & Independent Verification

### 2.1 File & Provenance Attributes
- **File Location:** `data/test_fixtures/qml_demo_multiclass_dataset.csv`
- **File Integrity SHA-256:** `39c3278b31580ad1334bd2c1bd8fd763d3359f9cf6435e90daa26256e9fa042c`
- **Total Instance Count:** 180 rows
- **Total Column Count:** 7 columns (6 predictor attributes + 1 ground-truth target)
- **Missing Value Count:** 0 (clean dataset)
- **Duplicate Row Count:** 0

### 2.2 Feature & Target Breakdown
| Column Name | Inferred Dtype | Role | Cardinality / Range | Distribution |
|---|---|---|---|---|
| `feature_alpha` | `float64` | Predictor | Continuous $[-4.13, 4.60]$ | $\mu = 0.27, \sigma = 1.83$ |
| `feature_beta` | `float64` | Predictor | Continuous $[-2.54, 3.09]$ | $\mu = 0.29, \sigma = 1.48$ |
| `feature_gamma` | `float64` | Predictor | Continuous $[-2.46, 3.08]$ | $\mu = 0.24, \sigma = 1.34$ |
| `feature_delta` | `float64` | Predictor | Continuous $[-1.84, 2.68]$ | $\mu = 0.28, \sigma = 0.94$ |
| `feature_epsilon` | `float64` | Predictor | Continuous $[-2.91, 3.31]$ | $\mu = -0.15, \sigma = 1.39$ |
| `feature_zeta` | `float64` | Predictor | Continuous $[-2.08, 2.65]$ | $\mu = 0.13, \sigma = 0.99$ |
| `target` | `string` | Classification Target | 3 unique classes | `class_A`: 60, `class_B`: 60, `class_C`: 60 |

---

## 3. Test 1 — CSV Upload and Dataset Studio

The dataset was uploaded via `POST /api/v1/datasets/upload` and configured in Dataset Studio:
- **Assigned Dataset ID:** `7817af7f-1fcb-47ca-95a1-c0cca3d44734`
- **Dataset Fingerprint (Normalized Data SHA-256):** `f420ab49e2f853c8329141639b7415cd8e0b81d7c042c5ecbc44e21b57892765`
- **Target Selection:** Designated `target` via `POST /api/v1/datasets/select-target`. Excluded from predictor list.
- **Validation Audit:** `POST /api/v1/datasets/validate` returned status `VALID` (`is_valid: true`), 0 errors, 0 warnings.
- **Statistical Profiling:** `POST /api/v1/datasets/profile` computed descriptive statistics, class balance ratio ($1.0$), and feature correlation matrices.

---

## 4. Test 2 — Preprocessing & Partitioning Audit

- **Evaluation Protocol:** 80% Train / 20% Test, Stratified, Random Seed $S=42$.
- **Training Partition Size:** **144 samples** (48 `class_A`, 48 `class_B`, 48 `class_C`).
- **Test Partition Size:** **36 samples** (12 `class_A`, 12 `class_B`, 12 `class_C`).
- **Leakage Prevention:** `StandardScaler` was fitted strictly on `X_train` (144 instances) and applied to transform `X_test` (36 instances). Zero test statistics contaminated scaler parameters.
- **Dimensionality Reduction:** None applied (original 6 features mapped directly 1:1 to 6 qubits for quantum circuits).

---

## 5. Tests 3, 4 & 5 — Multi-Model Benchmark Execution Results

All five benchmark models were submitted under a single coordinated experiment:
- **Experiment ID:** `eefabc20-b5f4-4149-b8cb-24a592f5ad5b`
- **Configuration Fingerprint:** `f365e20aecb676e47edf1de2e9808a125743bd6d78384e2523fc7594f441279c`
- **Simulator Backend:** PennyLane `default.qubit` (Classical CPU simulation)

### 5.1 Quantitative Performance Summary Table

| Model Name | Model Family | Accuracy | Macro-F1 | Precision | Recall | Training Time | Inference Time | Total Wall Time |
|---|---|---|---|---|---|---|---|---|
| **DummyClassifier** | Classical (Baseline) | $33.33\%$ | $0.1667$ | $0.1111$ | $0.3333$ | $0.001\text{ s}$ | $0.001\text{ s}$ | $0.086\text{ s}$ |
| **Support Vector Classifier (RBF)** | Classical | $\mathbf{91.67\%}$ | $\mathbf{0.9182}$ | $\mathbf{0.9333}$ | $\mathbf{0.9167}$ | $0.005\text{ s}$ | $0.001\text{ s}$ | $0.082\text{ s}$ |
| **Random Forest** | Classical | $\mathbf{91.67\%}$ | $0.9163$ | $0.9246$ | $\mathbf{0.9167}$ | $0.259\text{ s}$ | $0.047\text{ s}$ | $0.423\text{ s}$ |
| **Variational Quantum Classifier (VQC)** | Quantum ($6\text{Q}, D=1$) | $75.00\%$ | $0.7443$ | $0.7519$ | $0.7500$ | $111.927\text{ s}$ | $0.325\text{ s}$ | $112.679\text{ s}$ |
| **Quantum Kernel SVM (QKSVM)** | Quantum ($6\text{Q}, \text{ZZ}$) | $55.56\%$ | $0.4813$ | $0.4960$ | $0.5556$ | $0.052\text{ s}$ | $0.079\text{ s}$ | $0.200\text{ s}$ |

*(Note: Total wall time includes dataset ingestion, preprocessing, and database persistence overhead).*

### 5.2 3×3 Multiclass Confusion Matrices ($N_{test} = 36$)

#### DummyClassifier (Empirical Chance Baseline)
```
                Pred A   Pred B   Pred C
True Class A: [   12,       0,       0 ]
True Class B: [   12,       0,       0 ]
True Class C: [   12,       0,       0 ]
```
*Diagnosis: Predicts majority class exclusively; demonstrates random baseline behavior.*

#### Support Vector Classifier (RBF)
```
                Pred A   Pred B   Pred C
True Class A: [   12,       0,       0 ]
True Class B: [    1,      11,       0 ]
True Class C: [    2,       0,      10 ]
```
*Diagnosis: High diagonal fidelity (33/36 correct). Exceptional separation on synthetic features.*

#### Random Forest
```
                Pred A   Pred B   Pred C
True Class A: [   12,       0,       0 ]
True Class B: [    1,      11,       0 ]
True Class C: [    1,       1,      10 ]
```
*Diagnosis: 33/36 correct predictions, matching classical SVM.*

#### Variational Quantum Classifier (VQC)
```
                Pred A   Pred B   Pred C
True Class A: [    9,       1,       2 ]
True Class B: [    1,      11,       0 ]
True Class C: [    3,       2,       7 ]
```
*Diagnosis: 27/36 correct predictions ($75.0\%$ accuracy). Substantial non-trivial classification learning achieved in 5 epochs with Adam optimizer ($LR=0.02$).*

#### Quantum Kernel SVM (QKSVM)
```
                Pred A   Pred B   Pred C
True Class A: [   12,       0,       0 ]
True Class B: [    3,       7,       2 ]
True Class C: [    6,       5,       1 ]
```
*Diagnosis: 20/36 correct predictions ($55.56\%$ accuracy). Outperformed dummy chance ($33.3\%$), with sample cap constraint well above the 144 training sample size.*

---

## 6. Test 6 — Performance Comparison Verification

Navigated to `/comparison?id=eefabc20-b5f4-4149-b8cb-24a592f5ad5b`:
- **Parity Verification:** Confirmed all 5 models reference identical dataset fingerprint `f420ab49...` and identical split seed $S=42$.
- **Computational Cost Analysis:** Verified wall-clock breakdown strictly separating preprocessing, solver fitting, inference, and quantum circuit evaluation.
- **Fairness Disclosure:** Preprocessing mode `matched_reduced` clearly displayed alongside hardware simulation notices.

---

## 7. Test 7 & 8 — Lifecycle, History & Export Verification

### 7.1 Experiment Lifecycle
- Status progressed sequentially: `pending` $\rightarrow$ `validating` $\rightarrow$ `training_dummy` $\rightarrow$ `training_svm` $\rightarrow$ `training_random_forest` $\rightarrow$ `training_vqc` $\rightarrow$ `training_qksvm` $\rightarrow$ `result_aggregation` $\rightarrow$ `completed` ($100\%$).
- 5 execution lifecycle events recorded in SQLite audit ledger.

### 7.2 Durable Exports
- **JSON Bundle (`GET /api/v1/exports/{id}/json`):** HTTP 200 OK. Contains complete configuration snapshot, provenance metadata, 5 model run dictionaries, 5 aggregate summaries, and event timestamps.
- **Tabular CSV (`GET /api/v1/exports/{id}/csv`):** HTTP 200 OK. 6 rows total (1 header + 5 run rows). Formula injection sanitization verified.
- **History Catalog (`GET /api/v1/experiments/history`):** Experiment `eefabc20...` successfully listed with 5 models, `Completed` state, and 100% progress.

---

## 8. Test 9 — Negative & Boundary Validation Suite

7 adversarial cases were submitted to verify backend error handling and HTTP status compliance:

| # | Negative Test Scenario | Input Description | Expected HTTP | Actual HTTP | Result |
|---|---|---|---|---|---|
| 1 | **Missing Target Selection** | Requesting invalid column name `non_existent_column_xyz` | 400 / 404 / 422 | **400 Bad Request** | **PASS** |
| 2 | **Malicious Extension Rejection** | Uploading binary executable `virus.exe` | 400 / 415 / 422 | **415 Unsupported Media Type** | **PASS** |
| 3 | **Empty File Rejection** | Uploading zero-byte `empty.csv` | 400 / 422 | **422 Unprocessable Entity** | **PASS** |
| 4 | **Sub-minimum Qubits** | VQC configuration specifying `n_qubits = 1` ($< 2$) | 400 / 422 | **422 Unprocessable Entity** | **PASS** |
| 5 | **Exceeded Circuit Depth** | VQC configuration specifying `circuit_depth = 10` ($> 4$) | 400 / 422 | **422 Unprocessable Entity** | **PASS** |
| 6 | **Zero Models Enabled** | Experiment payload with empty classical and quantum arrays | 400 / 422 | **400 Bad Request** | **PASS** |
| 7 | **Unknown UUID Lookup** | Requesting `GET /api/v1/experiments/unknown-uuid-00000000` | 404 | **404 Not Found** | **PASS** |

---

## 9. Test 10 — Multi-Viewport Browser Verification Evidence

Automated Playwright Chromium tests and an independent live browser subagent session (`58a91e2a-c1e0-4cb1-a8b5-d1552242b7c5`) verified all 7 application pages across 3 device viewports. All checks returned HTTP 200 with zero unhandled client-side crashes:

| Page / Route | Desktop (1440×900) | Tablet (768×1024) | Mobile (390×844) | Verification Evidence |
|---|---|---|---|---|
| **Overview** (`/`) | PASS (2.95s) | PASS (3.52s) | PASS (3.00s) | Verified `Connected (1.0.0)`, 359 experiments, `Custom Dataset Multi-Model Benchmark` in Recent table. |
| **Dataset Studio** (`/datasets`) | PASS (4.93s) | PASS (2.77s) | PASS (2.84s) | Verified Dataset Catalog, custom dropzone, Plotly distribution chart, class counts. |
| **Configuration** (`/experiments/configure`) | PASS (2.70s) | PASS (2.80s) | PASS (2.95s) | All 4 sections rendered, valid summary card. (Non-fatal React key warning logged). |
| **Runner** (`/experiments/runner?id=...`) | PASS (3.31s) | PASS (3.45s) | PASS (3.58s) | Loaded experiment `eefabc20...`, 100% progress, 5/5 models, 5 lifecycle log events. |
| **Comparison** (`/comparison?id=...`) | PASS (4.56s) | PASS (4.84s) | PASS (4.70s) | Verified 5-model table, 3×3 confusion matrix heatmap (VQC: 27/36 diagonal), cost table. |
| **Trainability Lab** (`/trainability`) | PASS (4.79s) | PASS (2.74s) | PASS (4.66s) | Loaded 390 trials, Qubit Scaling (Tab 1), Depth & Entanglement (Tab 2). |
| **History & Reports** (`/history`) | PASS (3.27s) | PASS (2.77s) | PASS (3.26s) | `Custom Dataset Multi-Model Benchmark` top row; JSON & CSV download actions verified. |

- **Local Screenshot Evidence Directory:** [reports/browser_evidence_day52/](file:///D:/QUANTUM_PROJECT/reports/browser_evidence_day52/) (21 viewport captures).
- **Subagent Final Screenshot:** `browser_evidence/58a91e2a-c1e0-4cb1-a8b5-d1552242b7c5/final_step_37.png` (verified by BROWSER_HOST_FACTS).

---

## 10. Defects Found & Corrected During Testing

### Defect DEF-52-CUSTOM-01: VQC Target Vector Dtype Coercion
- **Symptom:** During initial VQC training on the custom dataset, VQC raised `TypeError: Expected target vector y, got StringArray.`
- **Root Cause:** In `backend/api/experiment_manager.py:1200`, `split.y_train.values` was used. In pandas 2.0+ with string labels (`class_A`, `class_B`, `class_C`), `.values` returns a pandas `StringArray` extension object rather than a standard `numpy.ndarray`. `VQCClassifier.fit()` strictly expected an `np.ndarray` or `pd.Series`.
- **Resolution:** Updated `experiment_manager.py:1200-1201` to use `np.asarray(split.y_train)` and `np.asarray(split.y_test)`, guaranteeing clean conversion to 1D `numpy.ndarray` across all label dtypes.
- **Verification:** VQC trained to completion in 111.9s, achieving 75.0% accuracy on the custom 3-class dataset.

---

## 11. Final Verification Checklist

- [x] Custom CSV preserved without modification (`qml_demo_multiclass_dataset.csv`).
- [x] 180 rows, 6 numerical features, and 3 classes (60 each) independently verified.
- [x] Dataset Studio upload, target designation, validation, and profiling successful.
- [x] Preprocessing verified (144 train / 36 test, 12 per class, zero leakage).
- [x] DummyClassifier executed and evaluated (33.3% accuracy, 3×3 matrix).
- [x] Classical SVM (RBF) executed and evaluated (91.67% accuracy, 3×3 matrix).
- [x] Random Forest executed and evaluated (91.67% accuracy, 3×3 matrix).
- [x] VQC executed on 6 qubits with Adam optimizer (75.0% accuracy, 3×3 matrix).
- [x] QKSVM executed on 6 qubits with ZZ feature map (55.56% accuracy, 3×3 matrix).
- [x] All 5 models compared side-by-side with identical split seed $S=42$.
- [x] Experiment lifecycle tracked to 100% with immutable SHA-256 fingerprint.
- [x] JSON and CSV exports verified with real stored metrics.
- [x] 7 negative and boundary validation probes verified.
- [x] Multi-viewport browser verification executed across all 7 pages with 21 screenshots.
- [x] Historical databases and artifacts protected without corruption.

---

## 12. Final Certification Assessment

### **`FULL END-TO-END TEST PASSED`**

The demonstration confirms that a user can upload a completely new, custom multi-class dataset, configure preprocessing, execute classical baselines alongside 6-qubit quantum circuits (VQC and QKSVM), compare performance metrics, inspect confusion matrices, and export compliant research packages with zero dependency on the built-in Breast Cancer and Wine benchmarks.
