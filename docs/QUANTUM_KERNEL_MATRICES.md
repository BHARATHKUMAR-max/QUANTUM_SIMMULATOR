# Quantum Kernel Matrices — Day 31

> **Module:** `backend/quantum/kernel_matrix.py`  
> **Status:** Production-ready (Day 31)  
> **Prerequisite:** [Quantum Fidelity Kernel](QUANTUM_FIDELITY_KERNEL.md) · [ZZ Feature Map](ZZ_FEATURE_MAP.md)

---

## Overview

This module implements **quantum Gram matrix generation** for the Quantum Kernel SVM pipeline.  
Given a fitted quantum kernel, it generates:

| Matrix | Symbol | Shape |
|---|---|---|
| Training Gram matrix | $K_{\text{train,train}}$ | $(n_\text{train},\, n_\text{train})$ |
| Test-vs-training kernel matrix | $K_{\text{test,train}}$ | $(n_\text{test},\, n_\text{train})$ |

These matrices feed directly into **Day 32 — Quantum Kernel SVM**.

---

## Mathematical Definitions

### Training Gram Matrix

$$
K_{\text{train,train}}[i,\,j]
= \bigl|\langle\phi(x_i^{\text{train}})|\phi(x_j^{\text{train}})\rangle\bigr|^2
\qquad i,j \in \{1,\ldots,n_\text{train}\}
$$

Properties:
- **Square:** $(n_\text{train}, n_\text{train})$
- **Symmetric:** $K[i,j] = K[j,i]$
- **Unit diagonal:** $K[i,i] = 1$ (a state has perfect overlap with itself)
- **Range:** $K[i,j] \in [0, 1]$

### Test-vs-Training Kernel Matrix

$$
K_{\text{test,train}}[i,\,j]
= \bigl|\langle\phi(x_i^{\text{test}})|\phi(x_j^{\text{train}})\rangle\bigr|^2
\qquad i \in \{1,\ldots,n_\text{test}\},\; j \in \{1,\ldots,n_\text{train}\}
$$

Properties:
- **Rectangular:** $(n_\text{test}, n_\text{train})$
- **Not necessarily symmetric**
- **Range:** $K[i,j] \in [0, 1]$

---

## Difference: Training vs Test Kernel Matrix

| Aspect | $K_{\text{train,train}}$ | $K_{\text{test,train}}$ |
|---|---|---|
| Shape | $(n_\text{train}, n_\text{train})$ | $(n_\text{test}, n_\text{train})$ |
| Symmetric | ✅ Always | ❌ Not in general |
| Diagonal = 1 | ✅ Enforced | ❌ Off-diagonal |
| Used by QSVM | Fit phase (`.fit(K_train, y)`) | Predict phase (`.predict(K_test)`) |
| Row samples | Training points | Test points |
| Column samples | Training points | Training points |

---

## Leakage-Safe Feature-Map Fitting

> [!IMPORTANT]
> The quantum kernel's feature map **must be fitted on training data only** before generating kernel matrices.

Workflow:

```
1. kernel.fit(X_train)      ← locked to training statistics
2. generate_kernel_matrices(X_train, X_test, kernel)
     ├── K_train: uses kernel._apply_scaling(X_train)
     └── K_test:  uses kernel._apply_scaling(X_test) with SAME parameters as step 1
```

The test transformation **never calls `fit()` again** on test data.  
Calling `fit()` a second time (even with the same data) would constitute data leakage if test samples were included.

---

## API Reference

### `generate_kernel_matrices`

```python
generate_kernel_matrices(
    X_train: array_like,
    X_test: array_like,
    kernel: QuantumFidelityKernel,
    progress_callback: ProgressCallback | None = None,
    train_sample_cap: int = DEFAULT_TRAIN_SAMPLE_CAP,
) -> KernelMatrixResult
```

**Parameters:**

| Name | Type | Description |
|---|---|---|
| `X_train` | `(n_train, n_features)` | Training feature vectors (already scaled) |
| `X_test` | `(n_test, n_features)` | Test feature vectors (scaled with training params) |
| `kernel` | `QuantumFidelityKernel` | Fitted kernel (must call `.fit(X_train)` first) |
| `progress_callback` | `Callable[[KernelMatrixProgress], None]` | Optional progress hook |
| `train_sample_cap` | `int` | Max training samples (default 200). Raises `ValueError` if exceeded |

**Returns:** `KernelMatrixResult`

---

### `fit_and_generate_kernel_matrices`

```python
fit_and_generate_kernel_matrices(
    X_train: array_like,
    X_test: array_like,
    config: QuantumKernelConfig,
    progress_callback: ProgressCallback | None = None,
    train_sample_cap: int = DEFAULT_TRAIN_SAMPLE_CAP,
) -> KernelMatrixResult
```

Convenience wrapper: creates kernel from config, fits on X_train, generates both matrices.

---

### `validate_kernel_matrices`

```python
validate_kernel_matrices(
    K_train: np.ndarray,
    K_test: np.ndarray,
    atol_symmetry: float = 1e-6,
    atol_diagonal: float = 1e-6,
    atol_range: float = 1e-6,
    raise_on_failure: bool = False,
) -> KernelMatrixValidationResult
```

Validates both matrices and returns a structured result.

---

## Data Classes

### `KernelMatrixResult`

| Field | Type | Description |
|---|---|---|
| `K_train` | `np.ndarray` | Training Gram matrix $(n_\text{train}, n_\text{train})$ |
| `K_test` | `np.ndarray` | Test kernel matrix $(n_\text{test}, n_\text{train})$ |
| `train_time_seconds` | `float` | Time to compute $K_\text{train}$ |
| `test_time_seconds` | `float` | Time to compute $K_\text{test}$ |
| `total_time_seconds` | `float` | Total wall time (including overhead) |
| `n_train_entries` | `int` | Unique entries computed: $n_\text{train}(n_\text{train}+1)/2$ |
| `n_test_entries` | `int` | Entries computed: $n_\text{test} \times n_\text{train}$ |

**Method:** `.summary_dict()` → JSON-serialisable `dict`

---

### `KernelMatrixValidationResult`

| Field | Type | Description |
|---|---|---|
| `is_valid` | `bool` | True if all checks pass |
| `symmetry_ok` | `bool` | $\|K - K^T\|_\infty < \text{atol}$ |
| `diagonal_ok` | `bool` | $\|\text{diag}(K) - \mathbf{1}\|_\infty < \text{atol}$ |
| `finite_ok` | `bool` | No NaN or Inf entries |
| `range_ok` | `bool` | All entries in $[-\text{atol}, 1+\text{atol}]$ |
| `messages` | `list[str]` | Human-readable failure descriptions |

---

### `KernelMatrixProgress`

| Field | Type | Description |
|---|---|---|
| `stage` | `str` | `"training_states"`, `"training_complete"`, `"test_states"`, `"test_complete"` |
| `completed` | `int` | Samples evaluated so far in this stage |
| `total` | `int` | Total samples in this stage |
| `elapsed_seconds` | `float` | Elapsed seconds in this stage |

---

## Validation Checks

| Check | Condition | Tolerance |
|---|---|---|
| Finite values | No NaN or Inf in $K_\text{train}$, $K_\text{test}$ | Exact |
| Symmetry | $\max_{i,j}\|K[i,j]-K[j,i]\| < \text{atol}$ | `atol_symmetry=1e-6` |
| Unit diagonal | $\max_i \|K[i,i]-1\| < \text{atol}$ | `atol_diagonal=1e-6` |
| Range | $K[i,j] \in [-\text{atol},\, 1+\text{atol}]$ | `atol_range=1e-6` |

---

## Timing Definitions

| Metric | What is included |
|---|---|
| `train_time_seconds` | Statevector evaluation loop for $n_\text{train}$ training samples + classical Gram matrix computation |
| `test_time_seconds` | Statevector evaluation loop for $n_\text{test}$ test samples + classical inner products |
| `total_time_seconds` | Full function wall time including validation, clipping and dataclass construction |

> [!NOTE]
> Timing counts **statevector evaluations** (one per sample), not individual gate executions.  
> Use `qml.Tracker` on the underlying device if gate-level execution counts are needed.

---

## Computational Complexity

| Phase | Quantum circuits | Classical ops |
|---|---|---|
| Training statevectors | $O(n_\text{train})$ | — |
| $K_\text{train}$ assembly | 0 | $O(n_\text{train}^2)$ inner products |
| Test statevectors | $O(n_\text{test})$ | — |
| $K_\text{test}$ assembly | 0 | $O(n_\text{test} \cdot n_\text{train})$ inner products |

**Key insight:** By computing all statevectors first (O(N) quantum circuits), the kernel matrix assembly becomes entirely classical matrix multiplication — far more efficient than the naive O(N²) independent circuit evaluations.

> [!TIP]
> This O(N)-circuits approach is why all kernel values in $K_\text{train}$ are computed without duplicate quantum circuits, exploiting the fact that $|\psi_i\rangle$ and $|\psi_j\rangle$ are each computed exactly once.

---

## Sample Cap

```python
DEFAULT_TRAIN_SAMPLE_CAP = 200
```

| Behaviour | Detail |
|---|---|
| Default cap | 200 training samples |
| Exceeding cap | Raises `ValueError` immediately — **no silent truncation** |
| Override | Pass `train_sample_cap=N` explicitly |
| Justification | On `default.qubit` (classical simulation), 200 samples × 200 entries = 40,000 kernel evaluations can take several minutes; a cap prevents accidental runaway computation |

---

## Progress Reporting

```python
def on_progress(p: KernelMatrixProgress) -> None:
    pct = p.completed / p.total * 100
    print(f"[{p.stage}] {p.completed}/{p.total} ({pct:.1f}%) — {p.elapsed_seconds:.2f}s")

result = generate_kernel_matrices(X_train, X_test, kernel, progress_callback=on_progress)
```

Stage sequence:

```
training_states  →  (n_train events, one per sample)
training_complete
test_states      →  (n_test events, one per sample)
test_complete
```

---

## Usage Example

```python
import numpy as np
from backend.quantum.quantum_kernel import QuantumFidelityKernel, QuantumKernelConfig
from backend.quantum.kernel_matrix import generate_kernel_matrices, validate_kernel_matrices

# 1. Prepare data (already scaled to [0, π])
X_train = np.random.default_rng(42).uniform(0, np.pi, (40, 4))
X_test  = np.random.default_rng(99).uniform(0, np.pi, (10, 4))

# 2. Build and fit kernel on training data only
cfg = QuantumKernelConfig(n_qubits=4, feature_map="zz", reps=1)
kernel = QuantumFidelityKernel(cfg)
kernel.fit(X_train)   # <— locks scaling to X_train

# 3. Generate both matrices
result = generate_kernel_matrices(X_train, X_test, kernel)

print(result.K_train.shape)   # (40, 40)
print(result.K_test.shape)    # (10, 40)
print(result.train_time_seconds)

# 4. Validate
vr = validate_kernel_matrices(result.K_train, result.K_test)
assert vr.is_valid

# 5. Feed into Day 32 QSVM
# svm = QuantumKernelSVM()
# svm.fit(result.K_train, y_train)
# y_pred = svm.predict(result.K_test)
```

---

## Integration with Day 32 QSVM

The kernel matrices produced here are the **primary inputs** to the Quantum Kernel SVM:

```
Day 29: QuantumFidelityKernel      ←— defines K(xi, xj)
Day 30: ZZFeatureMap               ←— feature-map φ(x)
Day 31: kernel_matrix.py           ←— K_train, K_test  ← YOU ARE HERE
Day 32: QuantumKernelSVM           ←— SVM.fit(K_train) + SVM.predict(K_test)
```

Pass `K_train` to `sklearn.svm.SVC(kernel="precomputed").fit(K_train, y_train)` and  
`K_test` to `.predict(K_test)`.

---

## Limitations

| Limitation | Detail |
|---|---|
| Sequential only | No parallel quantum circuit execution (Day 32+ scope) |
| Simulation only | Runs on PennyLane `default.qubit` — not real quantum hardware |
| No claimed speedup | Classical simulation; quantum advantage requires real hardware |
| Sample cap | Default 200; override explicitly if needed |
| No sparse output | Full dense matrices are always returned |
