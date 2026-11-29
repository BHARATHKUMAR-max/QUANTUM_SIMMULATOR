# Quantum Kernel Support Vector Machine (QKSVM) — Day 32

> **Module:** `backend/quantum/quantum_svm.py`  
> **Status:** Production-ready (Day 32)  
> **Prerequisites:** [Quantum Fidelity Kernel](QUANTUM_FIDELITY_KERNEL.md) · [ZZ Feature Map](ZZ_FEATURE_MAP.md) · [Quantum Kernel Matrices](QUANTUM_KERNEL_MATRICES.md)

---

## 1. Overview

The **Quantum Kernel Support Vector Machine (QKSVM)** integrates quantum statevector fidelity kernels with scikit-learn's `SVC(kernel="precomputed")`.

Instead of evaluating kernel functions within scikit-learn, the quantum circuits generate explicit Gram and cross-kernel matrices using PennyLane, which are then passed to standard C-SVM optimization:

```
[ Classical Features X ]
           │
           ▼
[ Feature Map φ(x) ]  (ZZFeatureMap, ZFeatureMap)
           │
           ▼
[ Fidelity Kernel K(xi, xj) = |⟨φ(xi)|φ(xj)⟩|² ]
           │
           ▼
[ Kernel Matrices ]
   ├── K_train_train (n_train × n_train)  ──►  SVC.fit(K_train_train, y_train)
   └── K_test_train  (n_test  × n_train)  ──►  SVC.predict(K_test_train)
```

---

## 2. Precomputed Kernel Mathematics & Dimensions

Scikit-learn's `SVC(kernel="precomputed")` requires specific matrix shapes:

### Training Phase: Gram Matrix $K_{\text{train,train}}$

$$
K_{\text{train,train}}[i, j] = |\langle\phi(x_i^{\text{train}})|\phi(x_j^{\text{train}})\rangle|^2
$$

- **Shape:** $(n_{\text{train}}, n_{\text{train}})$ — strictly square.
- **Properties:** Symmetric ($K = K^T$), unit diagonal ($K_{ii} = 1.0$), all entries in $[0, 1]$.
- **Usage:** `svc.fit(K_train_train, y_train)`

### Test / Inference Phase: Cross Matrix $K_{\text{test,train}}$

$$
K_{\text{test,train}}[i, j] = |\langle\phi(x_i^{\text{test}})|\phi(x_j^{\text{train}})\rangle|^2
$$

- **Shape:** $(n_{\text{test}}, n_{\text{train}})$ — rectangular in general.
- **Rows:** Represent test samples.
- **Columns:** Represent training samples (support vector reference space).
- **Usage:** `svc.predict(K_test_train)`

> [!WARNING]
> Never pass $(n_{\text{test}}, n_{\text{test}})$ to `predict()`. The column dimension of the test kernel matrix must always equal the number of training samples $n_{\text{train}}$.

---

## 3. Two Operating Modes

### Mode A: End-to-End Internal Kernel Generation

The classifier handles scaling, kernel evaluation, and SVM fitting automatically:

```python
from backend.quantum import QuantumSVMClassifier, QuantumSVMConfig, QuantumKernelConfig

svm_cfg = QuantumSVMConfig(C=1.0, probability=False)
kernel_cfg = QuantumKernelConfig(n_qubits=4, feature_map="zz", reps=1)

clf = QuantumSVMClassifier(svm_config=svm_cfg, kernel_config=kernel_cfg)
clf.fit(X_train, y_train)
result = clf.predict(X_test, y_test)

print("Accuracy:", result.evaluation.accuracy)
```

### Mode B: Precomputed Matrices

For workflows where kernel matrices are computed once and reused across hyperparameter tuning:

```python
from backend.quantum import QuantumSVMClassifier, QuantumSVMConfig

clf = QuantumSVMClassifier(QuantumSVMConfig(C=1.0))
clf.fit_precomputed(K_train_train, y_train)
result = clf.predict_precomputed(K_test_train, y_test, kernel_result=km_result)
```

---

## 4. API Reference

### `QuantumSVMConfig`

| Field | Type | Default | Description |
|---|---|---|---|
| `C` | `float` | `1.0` | Regularization parameter ($C > 0$). |
| `probability` | `bool` | `False` | Platt-scaling calibration for probabilities. |
| `class_weight` | `str \| dict \| None` | `None` | Class weighting (`None`, `'balanced'`, or dictionary). |
| `decision_function_shape` | `str` | `'ovr'` | Multiclass strategy (`'ovr'` or `'ovo'`). |
| `random_state` | `int \| None` | `42` | Seed for reproducibility. |
| `train_sample_cap` | `int` | `200` | Safety threshold to avoid runaway classical simulation. |

### `QuantumSVMClassifier`

| Method | Mode | Description |
|---|---|---|
| `fit(X_train, y_train)` | A | Fits kernel on $X_{\text{train}}$, generates $K_{\text{train,train}}$, fits SVC. |
| `predict(X_test, y_test=None)` | A | Generates $K_{\text{test,train}}$, predicts labels, evaluates metrics. |
| `fit_precomputed(K_train_train, y_train)` | B | Fits SVC directly from precomputed Gram matrix. |
| `predict_precomputed(K_test_train, y_test=None)` | B | Predicts directly from precomputed cross-matrix. |
| `predict_proba_matrix(K_test_train)` | B | Returns class probability estimates (requires `probability=True`). |
| `decision_function_matrix(K_test_train)` | B | Returns signed distances to the decision hyperplane. |
| `to_dict()` | Both | Model configuration and state dictionary. |

---

## 5. Timing Separation

Timing is explicitly partitioned to distinguish quantum kernel construction overhead from classical SVM solver time:

| Timing Field | Description |
|---|---|
| `kernel_train_matrix_seconds` | Time spent computing quantum states and Gram matrix for training. |
| `kernel_test_matrix_seconds` | Time spent computing quantum states and cross-kernel matrix for testing. |
| `total_kernel_seconds` | Combined quantum simulation time. |
| `svm_fit_seconds` | Classical `SVC.fit()` optimization time only. |
| `predict_seconds` | Classical `SVC.predict()` evaluation time only. |
| `total_seconds` | End-to-end execution time. |

---

## 6. Binary vs. Multiclass Handling

- **Binary (e.g. Breast Cancer):**
  - Decision function returns a 1D score vector: signed distance to the margin.
  - Used directly for binary ROC-AUC evaluation without requiring probability calibration.
- **Multiclass (e.g. Wine — 3 classes):**
  - Uses scikit-learn's native One-vs-Rest (OvR) or One-vs-One (OvO) implementation.
  - Multiclass ROC-AUC requires `probability=True` in `QuantumSVMConfig`.
  - When `probability=False`, ROC-AUC is cleanly marked unavailable rather than fabricated.

---

## 7. Limitations & Simulation Disclaimer

> [!NOTE]
> All quantum statevector simulations in this module execute on PennyLane's `default.qubit` device running on classical CPU hardware. Experimental runtimes and metrics reflect classical emulation of quantum state fidelity and do not demonstrate practical quantum speedup.
