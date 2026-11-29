# Quantum Kernel Resource Management: Caps, Caching, and Runtime Guardrails — Day 33

> **Module:** `backend/quantum/kernel_cache.py`  
> **Status:** Production-ready (Day 33)  
> **Prerequisites:** [Quantum Fidelity Kernel](QUANTUM_FIDELITY_KERNEL.md) · [ZZ Feature Map](ZZ_FEATURE_MAP.md) · [Quantum Kernel Matrices](QUANTUM_KERNEL_MATRICES.md) · [Quantum Kernel SVM](QUANTUM_KERNEL_SVM.md)

---

## 1. Overview and Motivation

Computing quantum kernel matrices requires pairwise state fidelity evaluations:

$$
K[i,j] = \bigl|\langle\phi(x_i)|\phi(x_j)\rangle\bigr|^2
$$

While our statevector caching architecture computes $O(N_\text{train} + N_\text{test})$ statevectors rather than $O(N^2)$ full circuit simulations, classical simulation on `default.qubit` incurs exponential statevector memory $O(2^n)$ and quadratic pairwise inner product operations $O(N_\text{train}^2 + N_\text{test} \cdot N_\text{train})$.

Without strict runtime guardrails, repeated experiments or large datasets risk:
1. **Unbounded execution times** on classical CPUs.
2. **Excessive RAM consumption** for large Gram matrices.
3. **Redundant quantum recomputation** when running repeated iterations or tuning SVM hyperparameter $C$.

Day 33 introduces a robust resource management layer that enforces:
- **Default 200-sample training cap** with strict `ValueError` overflow protection.
- **Opt-in deterministic stratified subsampling** preserving class balance.
- **Deterministic SHA-256 fingerprinting** for dataset and kernel configuration tracking.
- **Atomic, checksum-verified on-disk matrix caching** with complete timing isolation.
- **Analytical memory estimation and runtime guardrails**.

---

## 2. Architecture and Data Flow

```mermaid
flowchart TD
    In[Raw Training & Test Data] --> CapCheck{N_train > Cap?}
    
    CapCheck -- No --> MemCheck[Memory Estimation & Guardrails]
    CapCheck -- Yes (error strategy) --> RaiseErr[Raise ValueError with Guidance]
    CapCheck -- Yes (stratified strategy) --> Subsample[Stratified Subsampling & Index Tracking]
    
    Subsample --> MemCheck
    
    MemCheck --> Fingerprint[Compute SHA-256 Fingerprint]
    Fingerprint --> CacheLookup{Cache Enabled & Hit?}
    
    CacheLookup -- Yes --> LoadCache[Atomic Read & Numerical Validation]
    LoadCache --> ReturnCached[Return KernelMatrixResult<br/>cache_hit=True, cache_load_sec]
    
    CacheLookup -- No --> SimKernel[Execute Quantum Fidelity Circuits]
    SimKernel --> ComputeGram[Compute Gram Matrices & Validate]
    ComputeGram --> SaveCache[Atomic Write .npz + .json Cache]
    SaveCache --> ReturnFresh[Return KernelMatrixResult<br/>cache_hit=False, sim_time_sec]
```

---

## 3. Training Sample Cap and Subsampling

### 3.1 Default Cap Enforcement
By default, `DEFAULT_TRAIN_SAMPLE_CAP = 200` is enforced across all quantum kernel workflows.
If an input training set exceeds 200 samples, an explicit `ValueError` is raised:

```python
from backend.quantum import KernelResourceConfig, apply_training_sample_cap

# Default strategy is 'error'
cfg = KernelResourceConfig(train_sample_cap=200, overflow_strategy="error")
X_sub, y_sub, meta = apply_training_sample_cap(X_train, y_train, cfg)
# Raises ValueError: Training dataset contains 250 samples, exceeding the configured cap of 200.
```

### 3.2 Deterministic Stratified Subsampling
When subsampling is explicitly enabled via `overflow_strategy="stratified_subsample"`:
- The training set is subsampled to exactly `train_sample_cap`.
- Original class proportions are preserved using stratified partitioning.
- Subsampling is deterministic via `random_state`.
- Selected row indices are preserved and sorted: `meta["selected_train_indices"]`.
- Test sets are **strictly NEVER subsampled**, preserving evaluation fidelity.

```python
cfg = KernelResourceConfig(
    train_sample_cap=100,
    overflow_strategy="stratified_subsample",
    random_state=42,
)
X_sub, y_sub, meta = apply_training_sample_cap(X_train, y_train, cfg)
print(meta["selected_train_indices"])  # Exact indices extracted from original X_train
```

---

## 4. Deterministic SHA-256 Fingerprinting

To reliably match or invalidate cache entries, `compute_kernel_fingerprint(...)` builds a cryptographic digest incorporating:

| Component | Invalidation Trigger |
|---|---|
| **Data Arrays** | Raw float bytes, shapes, dtypes, and sample order of $X_\text{train}$ and $X_\text{test}$. |
| **Feature Order** | Permuting column indices changes the fingerprint. |
| **Subsampling** | Different random seeds or selected index subsets yield unique fingerprints. |
| **Kernel Configuration** | Qubit count, feature map type (`zz` vs `z`), repetitions (`reps`), entanglement topology (`linear` vs `circular`), scaling range. |
| **Fitted Parameters** | Minimum and maximum feature scaling bounds ($\min_j x_{ij}, \max_j x_{ij}$). |
| **Schema Version** | Cache format upgrades automatically invalidate older cache files (`v1.0.0`). |

---

## 5. High-Performance On-Disk Caching

### 5.1 Storage Layout
Cache files are stored in `reports/quantum_kernel/cache/` (gitignored):
```
reports/quantum_kernel/cache/
  ├── <fingerprint>.npz    # Compressed NumPy arrays (K_train_train, K_test_train)
  └── <fingerprint>.json   # Metadata, validation results, SHA-256 array hashes
```

### 5.2 Atomic Write Safety
Disk writes use temporary files (`<file>.tmp.<pid>.<time>`) and atomic `os.replace` operations. If a process terminates mid-write or runs in parallel, cache files are never corrupted.

### 5.3 Cache Validation on Read
When a cache hit occurs, `KernelMatrixCache.get()` verifies:
1. Both `.npz` and `.json` files exist.
2. SHA-256 hashes of the deserialized arrays match the recorded checksums.
3. Shapes match $(N_\text{train}, N_\text{train})$ and $(N_\text{test}, N_\text{train})$.
4. Numerical properties hold (finite numbers, range $[0, 1]$, symmetry, unit diagonal).
5. If corrupted, the cache entry is safely invalidated and removed.

---

## 6. Analytical Memory Estimation & Guardrails

Dense double-precision floating-point ($8$ bytes per float) kernel matrices scale as:

$$
M_\text{total} = 8 \cdot \bigl(N_\text{train}^2 + N_\text{test} \cdot N_\text{train}\bigr) \quad \text{bytes}
$$

| $N_\text{train}$ | $N_\text{test}$ | $K_\text{train,train}$ | $K_\text{test,train}$ | Total Memory |
|---|---|---|---|---|
| 50 | 10 | 0.019 MB | 0.004 MB | **0.023 MB** |
| 200 (Default Cap) | 40 | 0.305 MB | 0.061 MB | **0.366 MB** |
| 500 | 100 | 1.907 MB | 0.381 MB | **2.289 MB** |
| 2,000 | 500 | 30.518 MB | 7.629 MB | **38.147 MB** |

Guardrails provide:
- `max_matrix_memory_bytes`: Hard ceiling that raises `ValueError` before simulation begins.
- `memory_warning_bytes`: Soft threshold that logs diagnostic warnings.
- `max_estimated_kernel_seconds`: Runtime threshold checking estimated wall time.

---

## 7. Quantum Kernel SVM Integration

The `QuantumSVMClassifier` integrates resource management seamlessly in both execution modes:

### Mode A (Internal Generation with Subsampling & Cache)
```python
from backend.quantum import QuantumSVMClassifier, QuantumSVMConfig, QuantumKernelConfig

kernel_cfg = QuantumKernelConfig(n_qubits=4, feature_map="zz", reps=1)
svm_cfg = QuantumSVMConfig(
    C=1.0,
    train_sample_cap=100,
    overflow_strategy="stratified_subsample",
    enable_cache=True,
    random_state=42,
)

clf = QuantumSVMClassifier(svm_config=svm_cfg, kernel_config=kernel_cfg)
clf.fit(X_train, y_train)          # Automatically subsamples if N > 100, caches matrices
result = clf.predict(X_test, y_test) # Uses cached test kernel, evaluates metrics
```

### Timing Isolation
Execution metrics strictly isolate quantum simulation from caching overhead:
- `total_matrix_time`: Measures PennyLane quantum circuit simulation.
- `cache_load_seconds`: Measures disk I/O when reading from cache.
- `cache_hit`: Boolean flag indicating whether computation was bypassed.
- `svm_fit_time_seconds`: Measures classical `sklearn.svm.SVC.fit()`.

---

## 8. Verification and Test Coverage

The resource management suite provides 41 comprehensive tests:
- `tests/test_kernel_cache.py`: 22 tests covering fingerprint determinism, invalidation triggers (data, parameters, schema, ordering), cache hits/misses, corruption handling, and atomic writes.
- `tests/test_kernel_guardrails.py`: 19 tests covering sample caps, stratified vs random subsampling, class balance preservation, test set isolation, analytical memory limits, and end-to-end `QuantumSVMClassifier` integration.

```powershell
.venv\Scripts\python -m pytest tests/test_kernel_cache.py tests/test_kernel_guardrails.py -v
```

---

## 9. Classical Simulator Disclaimer

All kernel matrices and support vector classifications are computed on PennyLane's `default.qubit` statevector simulator on classical CPU hardware. Caching and resource caps manage classical simulation complexity and do not represent quantum hardware speedup.
