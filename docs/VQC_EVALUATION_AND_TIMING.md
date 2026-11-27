# VQC Evaluation, Separate Timing, and Common Result Recording

**Module:** `backend.quantum.vqc_evaluation`  
**Schema Conformance:** `docs/schemas/experiment_result.schema.json`  
**Shared Metrics Engine:** `backend.evaluation.metrics`  
**Comparison Modes:** `backend.data.comparison_modes`  

---

## 1. Architectural Overview

The **VQC Evaluation and Timing** subsystem connects the variational quantum classifier training pipeline (Days 21–26) with the project's model-agnostic evaluation framework and common experiment result schema.

Before Day 27, VQC models produced local training loss trajectories and basic predictions, but lacked integration with the shared metrics pipeline, granular computational timing separation, exact parameter counting breakdowns, hardware circuit evaluation telemetry, matched-input verification, and JSON-schema-compliant experiment records.

```
                          ┌──────────────────────────────────────┐
                          │         Upstream Data Pipeline       │
                          │   (Preprocessing / Reduction / PCA)   │
                          └──────────────────┬───────────────────┘
                                             │
                       ┌─────────────────────┴─────────────────────┐
                       │                                           │
         X_quantum (Reduced Features)             X_classical (Reference Baseline)
                       │                                           │
                       ▼                                           ▼
          ┌─────────────────────────┐               ┌─────────────────────────┐
          │ validate_matched_inputs │◄──────────────┤ verify_matched_inputs   │
          │ (Identity, Order, Norm) │               │ (DataFrame Alignment)   │
          └────────────┬────────────┘               └─────────────────────────┘
                       │
       ┌───────────────┴───────────────┐
       │                               │
       ▼                               ▼
┌─────────────────────────┐   ┌────────────────────────────────┐
│ VQC Training (Timed)    │   │ VQC Inference (Timed)          │
│ - qml.Tracker Telemetry │   │ - qml.Tracker Telemetry        │
│ - Gradient Optimizers   │   │ - Prediction Probabilities     │
│ - Loss Histories        │   │ - Class Label Preservation     │
└──────────────┬──────────┘   └──────────────┬─────────────────┘
               │                             │
               └──────────────┬──────────────┘
                              │
                              ▼
               ┌─────────────────────────────┐
               │    evaluate_predictions     │
               │ (Shared Metrics Engine)     │
               └──────────────┬──────────────┘
                              │
                              ▼
               ┌─────────────────────────────┐
               │    VQCExperimentResult      │
               │ (Conforms to JSON Schema)   │
               └─────────────────────────────┘
```

---

## 2. Shared Metrics Integration

All VQC predictions are evaluated using the identical, model-agnostic metric computation engine (`evaluate_predictions` from `backend.evaluation.metrics`) used by classical baselines (Dummy, SVM, MLP, Random Forest).

### 2.1 Supported Metrics
- **Accuracy**: Overall fraction of correct test predictions.
- **Balanced Accuracy**: Mean of recall scores across all classes, protecting against class imbalance.
- **Macro Precision / Recall / F1**: Unweighted arithmetic average of per-class precision, recall, and F1 scores.
- **Weighted F1**: Average of per-class F1 scores weighted by class support.
- **ROC-AUC**:
  - **Binary classification**: Computed directly from continuous positive-class probabilities.
  - **Multiclass classification**: One-vs-Rest (OVR) macro-averaged ROC-AUC, preserving identical evaluation protocols to classical models.
- **Confusion Matrix**: Full 2D integer array preserved for error analysis.

### 2.2 Output Shapes & Conventions
- **Binary Classification**:
  - Readout Pauli-Z expectation value $\langle \sigma_z^0 \rangle \in [-1, 1]$ mapped to probability via $P(y=1) = \frac{\langle \sigma_z^0 \rangle + 1}{2} \in [0, 1]$.
  - Probability output shape: `(n_samples, 2)`, where row sums strictly equal $1.0$.
- **Multiclass Classification**:
  - All $n_{\text{qubits}}$ expectation values pass through a trainable linear head:
    $$\mathbf{z} = \mathbf{W} \langle \boldsymbol{\sigma}_z \rangle + \mathbf{b}, \quad \mathbf{W} \in \mathbb{R}^{C \times n_{\text{qubits}}}, \; \mathbf{b} \in \mathbb{R}^C$$
  - Normalized class probabilities computed via numerically stabilized softmax:
    $$P(y = c) = \frac{e^{z_c}}{\sum_{j=1}^C e^{z_j}}$$
  - Probability output shape: `(n_samples, n_classes)`, where $\sum_{c=1}^C P(y=c) = 1.0$.
  - Original class labels (numeric or strings such as `"cultivar_A"`) are strictly preserved.

---

## 3. Separate Computational Timing Measurement

To ensure honest, auditable benchmarking between classical algorithms and quantum circuits, timings are strictly partitioned:

| Timing Metric | Field in Result Schema | Included Operations | Excluded Operations |
|---|---|---|---|
| **Preprocessing Time** | `preprocessing_seconds` | Upstream feature scaling, feature selection, PCA dimensional reduction. | Quantum circuit execution, model training, model inference. |
| **Feature Selection Time** | `feature_selection_seconds` | Time spent exclusively in feature selection algorithms (MI, ANOVA). | Preprocessing scaling, model training. |
| **Training Time** | `training_seconds` | Parameter initialization, forward circuit executions, gradient backpropagation, optimizer steps, validation loss checks. | Upstream preprocessing, test set inference. |
| **Inference Time** | `inference_seconds` | Test feature encoding, forward quantum circuit evaluations, probability normalization, class argmax prediction. | Model training, preprocessing fitting, metric computation. |
| **Total Wall-Clock Time** | `total_wall_clock_seconds` | End-to-end execution of the trial from input ingestion to final result record construction. | External benchmark orchestration. |

### Timing Guarantees
1. `training_seconds` does **not** include preprocessing or inference.
2. `inference_seconds` explicitly records the number of test samples evaluated (`n_test_samples`).
3. If an upstream preprocessor was fitted once and reused across folds/runs, `preprocessing_reused` is explicitly recorded as `True`.

---

## 4. Quantum Computational Metadata

Every experiment record captures detailed quantum architectural parameters:

### 4.1 Exact Parameter Counting Formula
A common pitfall in hybrid QML benchmarks is conflating quantum circuit parameters with classical linear layers. The `calculate_vqc_parameter_count()` utility decomposes parameters:

$$\begin{aligned}
N_{\text{quantum}} &= \text{depth} \times n_{\text{qubits}} \times |\text{rotation\_gates}| \\
N_{\text{head\_weights}} &= \begin{cases} 0 & \text{if binary} \\ C \times n_{\text{qubits}} & \text{if multiclass} \end{cases} \\
N_{\text{head\_biases}} &= \begin{cases} 0 & \text{if binary} \\ C & \text{if multiclass} \end{cases} \\
N_{\text{total}} &= N_{\text{quantum}} + N_{\text{head\_weights}} + N_{\text{head\_biases}}
\end{aligned}$$

For example, a 4-qubit, depth-2 multiclass VQC with `["RY", "RZ"]` gates on 3 classes has:
- $N_{\text{quantum}} = 2 \times 4 \times 2 = 16$
- $N_{\text{head}} = (3 \times 4) + 3 = 15$
- $N_{\text{total}} = 31$ trainable parameters.

### 4.2 Circuit Evaluations Telemetry
Circuit evaluations are tracked using PennyLane's execution telemetry:
```python
with qml.Tracker(dev) as tracker:
    # Model execution
    executions = tracker.totals.get("executions", 0)
```
- **Training Evaluations**: Forward circuit passes during epoch batches and gradient backpropagation steps (or finite difference shifts).
- **Inference Evaluations**: Forward circuit passes over test set samples for prediction and probability estimation.
- **Methodology & Limitations**: Telemetry measures exact simulated circuit executions on `default.qubit`. In classical simulation, each execution simulates statevector matrix-vector multiplications.

---

## 5. Matched-Input Verification

Fair benchmarking requires verifying that quantum circuits and classical baselines receive the exact same data representation.

`validate_matched_inputs()` enforces:
1. **Sample Alignment**: Training and test row indices must match the reference classical partitions.
2. **Feature Identity & Order**: Column names, column ordering, and number of features must match ($n_{\text{features}} = n_{\text{qubits}}$).
3. **No Silent Truncation**: Truncating features like `X[:, :4]` or zero-padding is strictly forbidden.
4. **Best-Practical Comparison**: Any comparison involving full-feature classical models versus reduced-feature quantum models must be labeled as `best_practical`, and `is_matched_input` is strictly set to `False`.

---

## 6. Common Experiment Result Schema Conformance

`VQCExperimentResult` strictly adheres to `docs/schemas/experiment_result.schema.json`.

```json
{
  "schema_version": "1.0.0",
  "experiment_id": "c317dc5a-59d7-4819-ae8e-a87dfaa1012e",
  "run_id": "f4ec7bef-dcfe-4631-b812-81261a7d0860",
  "model_name": "vqc",
  "model_family": "quantum",
  "dataset_name": "breast_cancer",
  "dataset_fingerprint": "0a115f84b93b6bfdee0a6d35d5b98e348ce2422120f3d15b528215ec3c3578ec",
  "seed": 42,
  "status": "completed",
  "configuration": { ... },
  "metrics": {
    "accuracy": 0.875,
    "precision_macro": 0.875,
    "recall_macro": 0.900,
    "f1_macro": 0.873016,
    "f1_weighted": 0.876984,
    "balanced_accuracy": 0.900,
    "roc_auc": 1.000
  },
  "timings": {
    "preprocessing_seconds": 0.015,
    "feature_selection_seconds": 0.0,
    "training_seconds": 8.349719,
    "inference_seconds": 0.091385,
    "kernel_construction_seconds": null,
    "total_wall_clock_seconds": 8.496873
  },
  "predictions": ["benign", "malignant", ...],
  "prediction_probabilities": [[0.82, 0.18], ...],
  "confusion_matrix": [[4, 1], [0, 3]],
  "quantum_metadata": {
    "n_qubits": 4,
    "circuit_depth": 1,
    "entanglement": "linear",
    "total_trainable_parameters": 4,
    "circuit_evaluations_total": 424,
    "circuit_evaluations_training": 400,
    "circuit_evaluations_inference": 24,
    "device_name": "default.qubit",
    "disclaimer": "PennyLane default.qubit is a classical quantum circuit simulator..."
  },
  "metadata": {
    "timestamp_utc": "2026-11-27T04:37:26.153457+00:00",
    "python_version": "3.13.1",
    "package_versions": {
      "pennylane": "0.40.0",
      "scikit_learn": "1.6.1",
      "numpy": "2.1.2",
      "pandas": "2.2.3"
    }
  },
  "error": null
}
```

### 6.1 Failed Experiment Diagnostics
When training fails due to numerical divergence (`VQCNumericalError`) or optimizer failure (`VQCTrainingError`):
- `status` is set to `"failed"`.
- `error` records `error_type`, `message`, `stage`, `failed_epoch`, and `failed_batch`.
- `metrics` are recorded as `None` (never fabricated numbers).
- `predictions` and `prediction_probabilities` are recorded as empty lists `[]`.

---

## 7. Multi-Seed Repeated VQC Evaluation

`evaluate_vqc_repeated_experiment()` runs evaluations across multiple deterministic seeds:
- Each seed trial creates an independent, reproducible train/test partition.
- Aggregated metrics (`mean_accuracy`, `std_accuracy`, etc.) are computed with unbiased sample standard deviation (`ddof=1`):
  $$s = \sqrt{\frac{1}{N-1} \sum_{i=1}^N (x_i - \bar{x})^2}$$
- **Failure Containment**: If seed 2 fails while seeds 1 and 3 succeed:
  - The failed trial is stored in `runs` with its full diagnostic error payload.
  - Aggregated summary statistics are computed exclusively over the successful runs.
  - The entire repeated experiment is preserved without throwing an uncaught exception.

---

## 8. PennyLane Simulator Disclaimer

> **[IMPORTANT] Simulation Hardware Notice**  
> PennyLane `default.qubit` is a classical quantum circuit simulator. Quantum circuits are simulated via statevector operations on classical CPU hardware. Experimental runtimes and performance results from this project reflect classical simulation overhead, and **cannot establish practical quantum computational speedup or quantum advantage** over classical algorithms.


---

## 7. Day 27 Audit — Findings and Corrections

This section documents findings from the Day 27 reproducibility and telemetry audit and the corresponding implementation decisions.

### 7.1 Split Consistency (`split_mode`)

**Problem (pre-audit):** `evaluate_vqc_repeated_experiment` used `random_state=int(seed)` for each train/test split, so each initialization seed also changed the data partition. This confounds initialization variability with data variability — you cannot tell whether different accuracy values across seeds come from different initial parameters or from seeing different training data.

**Fix:** A dedicated `split_seed` parameter controls only the train/test partition. The `split_mode` parameter controls whether the same partition is reused across seeds.

| `split_mode` | Behavior | Use when |
|---|---|---|
| `"fixed"` (default) | One partition from `split_seed`; every init seed sees identical train/test data | Measuring initialization variability in isolation |
| `"resampled"` | New partition per init seed (seed used for split) | Measuring combined data + initialization variability |

```python
# Fixed split — all 5 seeds see the same 75/25 partition
result = evaluate_vqc_repeated_experiment(
    X=X, y=y,
    seeds=[42, 43, 44, 45, 46],
    vqc_config=cfg,
    split_seed=0,       # controls the partition
    split_mode="fixed", # default
)
# result.train_indices / result.test_indices are the shared partition indices

# Resampled split — each seed gets an independently drawn partition
result = evaluate_vqc_repeated_experiment(
    X=X, y=y,
    seeds=[42, 43, 44],
    vqc_config=cfg,
    split_mode="resampled",
)
# result.train_indices is None — no single fixed partition
```

**Every run record** carries `split_seed`, `split_mode`, `train_indices`, and `test_indices` so the exact data partition used for every trial is auditable.

---

### 7.2 PennyLane Execution Telemetry (`telemetry_type`)

**Finding:** `qml.Tracker(device).totals["executions"]` on `default.qubit` counts **device-level forward pass invocations** (classical simulation steps), not individual quantum gate shots. It is not equivalent to "circuit evaluations" in the hardware sense.

**Decisions:**

- The primary label is `"telemetry_type": "device_executions"`.
- Both `device_executions_*` and `circuit_evaluations_*` key families are present for backward compatibility.
- Do **not** use the word "circuit evaluations" in assertions about hardware-equivalent computation cost.

```json
"quantum_metadata": {
  "telemetry_type": "device_executions",
  "device_executions_total": 432,
  "device_executions_training": 400,
  "device_executions_inference": 32,
  "circuit_evaluations_total": 432,
  "circuit_evaluations_training": 400,
  "circuit_evaluations_inference": 32,
  "circuit_evaluations_detail": {
    "single_forward_pass_reused": true,
    "counting_method": "PennyLane Tracker totals['executions'] (device execution telemetry)"
  }
}
```

---

### 7.3 Single Forward Pass for Inference

**Finding:** The original code called `clf.predict(X_test)` and then `clf.predict_proba(X_test)` separately during inference. Because `predict()` calls `predict_proba()` internally (see `vqc_classifier.py`), this executes the quantum circuit **twice** per inference call, doubling `device_executions_inference`.

**Fix:** Inference now calls only `predict_proba()` once and derives class labels via:

```python
y_proba = clf.predict_proba(X_te_df)                      # single forward pass
pred_indices = np.argmax(y_proba, axis=1)
y_pred = clf.label_encoder.inverse_transform(pred_indices) # labels without second circuit call
```

The `circuit_evaluations_detail.single_forward_pass_reused` flag is set to `True` in the result to document this choice.

---

### 7.4 Schema Compliance (`simulator_backend`, `simulated_qubits`)

The JSON schema requires these fields in `quantum_metadata`:

```json
"simulator_backend": { "type": "string", "const": "default.qubit" },
"simulated_qubits":  { "type": "integer", "minimum": 2, "maximum": 10 }
```

Both fields are now populated on **success and failure** result records.

---

### 7.5 Timing Accounting

`total_wall_clock_seconds` is computed as:

```
total_wall_clock_seconds = preprocessing_seconds + feature_selection_seconds + t_total
```

where `t_total` is the wall clock measured **inside** `evaluate_vqc_experiment` (covering matched-input validation, training, and inference). The externally-supplied preprocessing time is added to give the full pipeline total. This is the intended interpretation.

The invariant checked by tests:
```
total >= preprocessing + training + inference
```

Preprocessing does **not** appear twice because `t_total` does not re-measure it; `t_total` starts after preprocessing has already completed upstream.

---

### 7.6 New Tests Added (Day 27 Audit)

| Test | Class | Covers |
|---|---|---|
| `test_fixed_split_all_seeds_see_same_data` | `TestDay27AuditRequirements` | Fixed split indices identical across seeds |
| `test_resampled_split_seeds_see_different_data` | `TestDay27AuditRequirements` | Resampled mode produces different partitions |
| `test_single_forward_pass_reduces_inference_evals` | `TestDay27AuditRequirements` | Single predict_proba call, not double |
| `test_telemetry_labeled_as_device_executions` | `TestDay27AuditRequirements` | `telemetry_type="device_executions"`, both key families |
| `test_total_wall_clock_no_double_count` | `TestDay27AuditRequirements` | Preprocessing not double-counted |
| `test_failed_result_has_all_schema_required_fields` | `TestDay27AuditRequirements` | Failed result passes schema-required field check |
| `test_quantum_metadata_has_simulator_backend_and_simulated_qubits` | `TestDay27AuditRequirements` | Schema fields on success + failure |
| `test_split_indices_recorded_in_experiment_result` | `TestDay27AuditRequirements` | Split indices in result + comparison_metadata |
| `test_split_seed_recorded_in_repeated_result` | `TestDay27AuditRequirements` | split_seed in aggregate + every run record |
