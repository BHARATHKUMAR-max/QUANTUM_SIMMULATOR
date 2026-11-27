# Day 28: End-to-End VQC Integration Testing on Breast Cancer and Wine Datasets

**Module:** `backend/quantum/vqc_evaluation.py`, `backend/quantum/vqc_classifier.py`  
**Integration Tests:** `tests/test_vqc_integration.py`  
**Demonstration Script:** `examples/day28_vqc_dataset_validation.py`  
**Generated Reports:** `reports/vqc_dataset_validation/`  
**Hardware Reality:** Classical CPU Simulation via PennyLane `default.qubit` (Classical Quantum Circuit Simulator)

---

## 1. Overview & Simulation Disclaimer

> [!IMPORTANT]
> **Classical Quantum Circuit Simulation Notice:**  
> PennyLane's `default.qubit` device is a statevector simulator running on classical CPU hardware. All matrix multiplications, tensor products, and autograd gradient computations are executed on classical processors. Therefore, experimental runtimes, device execution counts, and convergence trajectories recorded in this project cannot and do not demonstrate quantum speedup over classical hardware.

Day 28 validates the entire Variational Quantum Classifier (VQC) subsystem developed across Days 21–27 by executing full end-to-end trials on two established benchmark datasets:
1. **Breast Cancer Wisconsin Diagnostic** (Binary classification: 2 classes, 4 qubits).
2. **Wine Recognition** (Multiclass classification: 3 classes, 3 qubits, joint quantum + classical softmax head).

---

## 2. Dataset Configurations & Reduced-Feature Methodology

### 2.1 Preprocessing and Feature Selection Pipeline

To ensure **zero data leakage**:
1. The raw dataset is split into training and test partitions using `StratifiedShuffleSplit`.
2. A `StandardScaler` preprocessor is **fitted strictly on the training partition (`X_train`)**.
3. Test samples (`X_test`) are transformed using the fitted preprocessor without updating its means or variances.
4. Supervised feature selection (`SelectKBest` with `mutual_info_classif`) is **fitted strictly on the preprocessed training features and training targets (`X_train_pre`, `y_train`)**.
5. Test samples are transformed using the fitted feature selector.
6. The resulting reduced feature matrices are verified via `validate_matched_inputs()` before passing to the quantum circuit.

### 2.2 Feature Specifications

| Parameter | Experiment A: Breast Cancer | Experiment B: Wine |
|---|---|---|
| **Task Type** | Binary Classification | Multiclass Classification (3 classes) |
| **Output Classes** | `['malignant', 'benign']` (2) | `['class_0', 'class_1', 'class_2']` (3) |
| **Raw Dimension** | 569 samples × 30 features | 178 samples × 13 features |
| **Evaluated Subset** | 120 samples (stratified, 75 train / 25 test) | 120 samples (stratified, 75 train / 25 test) |
| **Selected Features (k)** | 4 features (`'worst radius'`, `'worst perimeter'`, `'worst area'`, `'worst concave points'`) | 3 features (`'flavanoids'`, `'color_intensity'`, `'od280/od315_of_diluted_wines'`) |
| **Feature Selection Method** | Mutual Information (`mutual_info_classif`) | Mutual Information (`mutual_info_classif`) |
| **Selected Feature Names** | `num__worst radius`, `num__worst perimeter`, `num__worst area`, `num__worst concave points` | `num__flavanoids`, `num__color_intensity`, `num__od280/od315_of_diluted_wines` |

*Subsampling Note:* Modest stratified subsets (120 samples: 90 train, 30 test) were employed to maintain fast, deterministic simulator execution times (approx. 30–60 seconds per seed) while maintaining class balance and realistic feature distributions.

---

## 3. Quantum Architecture & Parameter Counting

```
[Input Angles x] -> [AngleEncoding (RY)] -> [Rotations (RX+RY+RZ)] -> [Entanglement (CNOT linear)] -> [Expectation <Z_i>]
                                                                                                            │
                      ┌─────────────────────────────────────────────────────────────────────────────────────┘
                      ▼
Binary Task:          Direct Readout <Z_0> -> Sigmoid -> Binary Probabilities [P(0), P(1)]
Multiclass Task:      Vector [<Z_0>, ..., <Z_{n-1}>] -> Classical Linear Head (W, b) -> Softmax -> Probabilities
```

### Parameter Count Breakdown

| Parameter Component | Breast Cancer (4 Qubits) | Wine (3 Qubits, 3 Classes) |
|---|---|---|
| **Qubits ($n$)** | 4 | 3 |
| **Circuit Depth ($d$)** | 1 | 1 |
| **Rotation Gates per Layer** | 3 (`RX`, `RY`, `RZ`) | 3 (`RX`, `RY`, `RZ`) |
| **Quantum Variational Weights** | $d \times n \times 3 = 1 \times 4 \times 3 = 12$ | $d \times n \times 3 = 1 \times 3 \times 3 = 9$ |
| **Classical Head Weights** | 0 (direct parity readout) | $C \times n = 3 \times 3 = 9$ |
| **Classical Head Biases** | 0 | $C = 3$ |
| **Classical Head Total** | 0 | 12 |
| **Total Trainable Parameters** | **12** | **21** |

---

## 4. Training and Optimization Methodology

Both experiments were configured with the following training parameters:

| Hyperparameter | Configuration |
|---|---|
| **Optimizer** | Adam (`autograd.numpy` implementation) |
| **Learning Rate** | 0.01 |
| **Epochs** | 30 |
| **Batch Size** | 16 (minibatch training, shuffle=True per epoch) |
| **Internal Validation Split** | 0.20 (applied inside `VQCClassifier.fit()` strictly to training data) |
| **Validation Loss Check** | Evaluated after each epoch without parameter updates |
| **Early Stopping** | Disabled initially |
| **Initialization Seeds** | `[42, 101, 202]` |
| **Partition Mode** | `split_mode="fixed"` (shared `split_seed=42`) |

---

## 5. Empirical Results Summary

Measured from `reports/vqc_dataset_validation/combined_summary.json`:

| Metric / Attribute | Breast Cancer (Binary) | Wine (3-Class) |
|---|---|---|
| **Successful Runs** | 3 / 3 (100%) | 3 / 3 (100%) |
| **Mean Accuracy** | **0.7556 ± 0.1018** | **0.7778 ± 0.0839** |
| **Mean F1 Macro** | **0.7414 ± 0.0918** | **0.7348 ± 0.1614** |
| **Mean Training Time** | 59.59s ± 16.98s | 35.47s ± 3.03s |
| **Mean Inference Time** | 0.116s ± 0.079s | 0.089s ± 0.030s |
| **Device Executions (Training)** | 4,860 per seed | 4,860 per seed |
| **Device Executions (Inference)** | 30 per seed (1 per test sample) | 30 per seed (1 per test sample) |
| **Single Forward Pass Reused** | `True` | `True` |

---

## 6. Multi-Seed Reproducibility & Fixed Split Protocol

Under `split_mode="fixed"`:
1. `StratifiedShuffleSplit(random_state=split_seed=42)` creates the exact train/test partition once.
2. In all three seeds (`42`, `101`, `202`), the exact same test sample indices (`test_indices`) are evaluated.
3. Model weights and training sample minibatches are seeded independently per run.
4. Aggregated statistics report the sample standard deviation with Bessel's correction (`ddof=1`).
5. Repeating an identical seed reproduces the exact training loss history and predictions bit-for-bit.

---

## 7. Result Persistence & Reload Protocol

All experiment records conform strictly to `docs/schemas/experiment_result.schema.json`.

### Python API

```python
from backend.quantum.vqc_evaluation import VQCRepeatedExperimentResult

# Save full repeated experiment to JSON
result.save_json("reports/vqc_dataset_validation/wine_results.json")

# Reload without loss of fields, structure, or history
reloaded = VQCRepeatedExperimentResult.load_json("reports/vqc_dataset_validation/wine_results.json")
assert reloaded.experiment_id == result.experiment_id
assert len(reloaded.runs) == 3
```

All required fields—including loss curves, parameter counts, quantum metadata, split indices, and execution telemetry—are fully reconstructed upon deserialization.

---

## 8. Known Limitations

1. **Statevector Simulation Cost:** Running full-dataset (569 samples) VQC training on classical statevector simulators scales linearly with dataset size and epochs. Subsampling to 120 samples ensures quick execution while maintaining statistical significance.
2. **Gradient-Based Optimization on Simulators:** Adam updates on PennyLane `default.qubit` require evaluating quantum gradients via autograd. Parameter-shift rules or autograd on classical hardware require $2 \times P$ circuit passes per gradient step, which accounts for the training runtime.
3. **Model Complexity:** A depth-1 VQC with 12–21 parameters demonstrates proof-of-concept trainability. For production-scale classification, quantum kernel methods (e.g., Quantum Kernel SVM) or deeper ansatz architectures may be investigated.
