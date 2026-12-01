# QML Benchmark Studio — Final MVP Demonstration Script

**Document ID:** `FINAL_DEMO_SCRIPT.md`  
**Milestone:** Day 52 — Final MVP Integration, Validation & Release Readiness  
**Target Duration:** 12–15 Minutes  
**Target Audience:** Scientific Reviewers, Quantum ML Researchers, and Engineering Evaluators  
**System Version:** QML Benchmark Studio v1.0.0 (FastAPI 0.165.0, React 19, PennyLane 0.45.1, scikit-learn 1.9.1)

---

## 1. Executive Summary & Scientific Disclaimer

QML Benchmark Studio is an empirical, reproducible benchmarking suite that rigorously compares Classical Machine Learning (Dummy Baseline, Support Vector Classifiers, Random Forests, Multi-Layer Perceptrons) and Quantum Machine Learning models (Variational Quantum Classifiers, Quantum Kernel SVMs) under **strictly leakage-free, matched-dimensional protocols**.

> [!IMPORTANT]
> **SIMULATOR DISCLAIMER & QUANTUM SPEEDUP CLARIFICATION:**
> All quantum circuits in this platform are simulated using PennyLane's `default.qubit` statevector simulator on classical CPU/x86 hardware. Experimental execution times reflect classical matrix-vector multiplication overhead, **not physical quantum runtime**. Consequently, this platform explicitly rejects and disproves any claims of practical quantum speedup on these tabular datasets.

---

## 2. Pre-Flight Demonstration Checklist

Before commencing the live demo, verify the environment:

1. **Backend Server Active:**
   ```powershell
   # Terminal 1 (from D:\QUANTUM_PROJECT)
   .\.venv\Scripts\uvicorn backend.api.main:app --host 127.0.0.1 --port 8000 --reload
   ```
   *Health Check:* Open `http://127.0.0.1:8000/api/v1/health` in a browser — verify `{"status": "healthy", "pennylane_version": "0.45.1"}`.

2. **Frontend Dev Server Active:**
   ```powershell
   # Terminal 2 (from D:\QUANTUM_PROJECT\frontend)
   npm run dev
   ```
   *UI Entry:* Navigate to `http://localhost:5173/`.

3. **Fallback Assets Ready:**
   - Pre-loaded SQLite database (`backend/storage/qml_benchmark_studio.db`) contains 320+ historical benchmark records and 396 trainability campaign executions.
   - If live model training is constrained by time, historical runs can be opened immediately via **Reports / History**.

---

## 3. Step-by-Step Demonstration Walkthrough

```mermaid
flowchart LR
    A["1. Overview & Health"] --> B["2. Dataset Studio"]
    B --> C["3. Experiment Config"]
    C --> D["4. Runner & Monitoring"]
    D --> E["5. Performance Comparison"]
    E --> F["6. Trainability Lab"]
    F --> G["7. History & Export"]
```

### Stage 1: Overview Dashboard & Architectural Transparency (2 Minutes)
- **Navigation:** Open `http://localhost:5173/` (or click **Overview** in sidebar).
- **Visuals:**
  - System status banner shows green: `Backend: Connected (v1.0.0, PennyLane 0.45.1, scikit-learn 1.9.1)`.
  - Metric cards showing Total Persisted Experiments, Built-in Datasets (2), and Models Available (6: 4 classical, 2 quantum).
  - Prominent Scientific Disclaimer box outlining classical statevector simulation constraints.
- **Talking Points:**
  - *"Welcome to QML Benchmark Studio. Our design philosophy prioritizes rigorous scientific integrity over quantum hype."*
  - *"Notice the top header displays the dynamically detected PennyLane runtime version (0.45.1), preventing hardcoded metadata fallacies."*
  - *"The simulator disclaimer reminds every researcher that circuits run on classical hardware via PennyLane `default.qubit`."*

---

### Stage 2: Dataset Studio & Statistical Profiling (2 Minutes)
- **Navigation:** Click **Dataset Studio** (`/datasets`).
- **Actions:**
  1. Inspect the **Built-in Datasets** tab.
  2. Select **Breast Cancer Wisconsin (Diagnostic)** (569 samples, 30 features, binary).
  3. Click **Profile Dataset** to view class distributions (62.7% Benign, 37.3% Malignant) and feature correlation matrix.
  4. Switch to **Wine Recognition Dataset** (178 samples, 13 features, 3 classes). Point out multiclass distribution.
  5. Demonstrate CSV Upload Guardrails:
     - Drag a dummy `.csv` file into the upload zone or show the 50 MB / UTF-8 security checks.
     - Note that `.exe`, `.bin`, or malformed non-UTF8 files are strictly blocked with HTTP 415/422.
- **Talking Points:**
  - *"Fair benchmarking begins with data integrity. Preprocessing parameters and feature selectors are fitted exclusively on training splits to prevent data leakage."*
  - *"Multiclass targets like Wine test our multiclass VQC and Quantum SVM OvR strategies without dimension mismatch."*

---

### Stage 3: Fair Comparison Protocol & Experiment Configuration (3 Minutes)
- **Navigation:** Click **Configure Experiment** (`/experiments/configure`).
- **Actions:**
  1. Set Experiment Name: `Demo_BreastCancer_MatchedBenchmark`.
  2. Dataset: Select **Breast Cancer**.
  3. **Comparison Mode Selection (Critical):**
     - Select **Matched Reduced Features (Fair Comparison)**.
     - Highlight the dynamic warning callout explaining why dimension matching is scientifically mandatory.
  4. Preprocessing: Standard Scaler, Mean Imputation, PCA reduction to 4 components.
  5. Models:
     - Enable Classical: **Dummy Classifier** (baseline), **SVM** (RBF kernel, C=1.0).
     - Enable Quantum: **VQC** (4 qubits, depth 2, linear entanglement, Adam, 5 epochs), **QKSVM** (4 qubits, ZZ feature map, C=1.0).
  6. Evaluation: 5-seed repetition baseline (`[42, 101, 202, 303, 404]`), 80/20 stratified split.
  7. Show Boundary Guardrails:
     - Try setting qubits to 1 or 12 -> immediate validation warning (<2 or >10 blocked).
     - Try setting depth to 5 -> immediate validation warning (>4 barren plateau ceiling).
  8. Click **Submit Experiment**.
- **Talking Points:**
  - *"Comparing a 30-feature classical Random Forest against a 4-qubit quantum model receiving 4 PCA features is an apples-to-oranges fallacy. Our system enforces three formal comparison modes, guaranteeing that classical and quantum models are evaluated on identical information content."*
  - *"We constrain simulated circuits to 2–10 qubits and depths 1–4 to prevent classical RAM exhaustion and barren plateau collapse."*

---

### Stage 4: Experiment Runner & Live Execution (2 Minutes)
- **Navigation:** The app auto-redirects to **Experiment Runner** (`/experiments/runner/:id`).
- **Actions:**
  1. Observe the live status badge transition from `queued` to `running`.
  2. Note real-time progress bar, active stage (`data_splitting`, `model_training: dummy`, `model_training: svm`, `quantum_circuit_simulation: vqc`, `result_aggregation`).
  3. Open the **Execution Logs / Events** panel to inspect structured timing events.
  4. Once progress reaches 100%, click **View in Performance Comparison**.
- **Fallback Plan:**
  - *If live quantum simulation takes longer than desired during an interactive presentation, navigate directly to **Reports / History** and click on an existing completed Breast Cancer benchmark (`completed` status).*

---

### Stage 5: Multi-Model Performance Comparison & Timing Separation (2 Minutes)
- **Navigation:** **Performance Comparison** (`/experiments/comparison`).
- **Actions:**
  1. Select the completed experiment from the dropdown.
  2. Review the **Model Metrics Summary Table**:
     - Point out Mean Accuracy ± Standard Deviation ($ddof=1$).
     - Observe classical SVM ($\approx 97.4\% \pm 0.8\%$) vs VQC ($\approx 91.2\% \pm 1.4\%$) vs Dummy baseline ($\approx 62.7\%$).
  3. Inspect **Confusion Matrices** for both binary and multiclass models.
  4. **Inspect Computational Timings (Key Scientific Point):**
     - Show the breakdown: Preprocessing Time, Training Time, Inference Time, and Quantum Kernel Construction Time.
     - Note that Classical SVM trains in **< 10 milliseconds**, whereas QKSVM kernel computation requires **hundreds of milliseconds to seconds** on CPU.
- **Talking Points:**
  - *"Our metrics table reports unbiased sample standard deviations across random seeds."*
  - *"Crucially, look at the timing breakdown. Quantum Kernel SVM requires explicit $O(N^2)$ statevector inner products. In our benchmark, classical SVM achieves superior accuracy with over $100\times$ faster training time."*

---

### Stage 6: Trainability Lab & Mathematical Invariant Demonstration (3 Minutes)
- **Navigation:** Click **Trainability Lab** (`/trainability`).
- **Actions:**
  1. View the **Empirical Campaign Overview**:
     - Point out the 396 total unique campaign executions (390 gradient trials across 13 configurations + 6 VQC optimization traces).
  2. Tab 1: **Gradient Variance & Qubit Scaling**:
     - View the gradient variance plot across $n \in \{2, 4, 6, 8, 10\}$ qubits.
     - Highlight the mathematical insight: with a single-qubit observable $Z_0$ and linear 1D CNOT entanglement, causal cone locality limits active parameters to exactly **8 active parameters** across all depths $L \ge 2$.
     - Review the variance reconciliation:
       $$\operatorname{Var}_{active} \approx 0.0226 \pm 0.0011 \quad \text{(Invariant across qubit counts)}$$
       $$\operatorname{Var}_{full} = \operatorname{Var}_{active} \cdot \frac{8}{3nL} \propto \frac{1}{n}$$
  3. Tab 2: **Initialization Strategies**:
     - Compare Standard Random $[0, 2\pi)$ vs Gaussian Small vs Zero-centered vs Identity. Show that small initializations preserve larger gradient norms initially.
  4. Tab 3: **Entanglement Topologies**:
     - Compare Linear vs Circular vs All-to-All. Show how dense entanglement accelerates gradient decay toward the Haar-random barren plateau limit.
- **Talking Points:**
  - *"The Trainability Lab bridges empirical ML benchmarking with theoretical quantum circuit analysis."*
  - *"Notice that all data shown here originates from real persisted experiments in SQLite and JSON repositories — zero synthetic fabrication."*

---

### Stage 7: History, Provenance & Export Pipeline (1 Minute)
- **Navigation:** Click **Reports / History** (`/reports`).
- **Actions:**
  1. Show search and filter by dataset, comparison mode, and status.
  2. Click **View Details** on an experiment to inspect full configuration snapshot, seeds, and PennyLane provenance.
  3. Click **Export JSON** — show the complete nested payload containing environment metadata, per-run metrics, and confusion matrices.
  4. Click **Export CSV** — show the sanitized tabular summary ready for pandas, R, or LaTeX inclusion.
- **Closing Statement:**
  - *"In summary, QML Benchmark Studio provides an honest, rigorous, and reproducible foundation for quantum machine learning research, ensuring that quantum algorithms are held to the same empirical standards as modern classical ML."*

---

## 4. Troubleshooting & Fallback Matrix

| Issue | Root Cause | Fallback Action |
|---|---|---|
| Frontend shows "Backend Disconnected" | FastAPI server not running on port 8000 | Run `.\.venv\Scripts\uvicorn backend.api.main:app --port 8000` in powershell. |
| Quantum run takes >45s in live demo | CPU resource contention or high epoch count | Navigate to **Reports / History** and select a pre-computed completed run. |
| CSV upload rejected | Non-CSV file or missing target column | Select target column in dropdown or use built-in Breast Cancer/Wine datasets. |
| Qubit count selector disabled | Boundary guardrail active (2–10) | Demonstrate that guardrail is intentional to prevent classical memory crashes. |
