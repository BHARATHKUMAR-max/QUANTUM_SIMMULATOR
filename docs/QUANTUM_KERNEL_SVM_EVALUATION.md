# Quantum Kernel SVM Evaluation — Day 34

> **Module Coverage:** `backend/quantum/quantum_svm.py` · `backend/quantum/kernel_matrix.py` · `backend/quantum/kernel_cache.py`  
> **Status:** Evaluation Complete (Day 34)  
> **Prerequisites:** [Quantum Fidelity Kernel](QUANTUM_FIDELITY_KERNEL.md) · [ZZ Feature Map](ZZ_FEATURE_MAP.md) · [Quantum Kernel Matrices](QUANTUM_KERNEL_MATRICES.md) · [Quantum Kernel SVM](QUANTUM_KERNEL_SVM.md) · [Quantum Kernel Resource Management](QUANTUM_KERNEL_RESOURCE_MANAGEMENT.md)

---

## 1. Experimental Objectives

This document evaluates the Quantum Kernel SVM (QKSVM) architecture on two benchmark datasets:

| Dataset | Type | Samples | Original Features | Classes |
|---|---|---|---|---|
| Breast Cancer Wisconsin | Binary | 569 | 30 | 2 (malignant / benign) |
| Wine | Multiclass | 178 | 13 | 3 (class_0 / class_1 / class_2) |

The goals are:
- Measure QKSVM predictive performance as qubit count and ZZ repetitions change.
- Compare performance against matched-input classical RBF SVM baselines.
- Validate quantum kernel matrix numerical properties (symmetry, PSD, range).
- Record kernel construction, SVC fitting, and prediction timings.
- Verify sample-cap enforcement and caching behaviour.
- Identify scalability limitations for PennyLane simulation-based Gram matrices.

---

## 2. Feature Reduction Methodology

Feature reduction is performed in a strictly leakage-safe pipeline:

1. **Stratified Train/Test Split:** 75% training, 25% test, stratified by class label.
2. **Preprocessing (Training-Only Fit):** `StandardScaler` applied via `fit_preprocessor(X_train)`.
3. **Feature Selection (Training-Only Fit):** Mutual Information (`mutual_info_classif`) via `fit_selector(X_train, y_train, k=n_qubits)`.
4. **Transform-Only Application:** Test features are transformed using the fitted training artifacts.
5. **Matched Inputs:** Identical feature arrays (same column identities, order, and numerical values) are provided to both QKSVM and classical RBF SVM.

> [!IMPORTANT]
> No feature is selected, ranked, or inspected using test data at any stage.

---

## 3. Qubit and Repetition Configurations

| Qubits | Features Used | ZZ Reps | Total Configurations (per dataset) |
|---|---|---|---|
| 2 | 2 | 1, 2 | 2 |
| 4 | 4 | 1, 2 | 2 |
| 6 | 6 | 1, 2 | 2 |
| **Total per dataset** | | | **6** |

**Primary experiment matrix:** 6 configurations × 2 datasets = **12 unique configurations**.

Each configuration is repeated with **3 deterministic stratified train/test splits** using seeds [42, 101, 202] (project seed convention), yielding 36 Quantum SVM runs and 36 paired classical SVM runs (**72 total experiment records**).

---

## 4. Split and Random Seed Methodology

| Parameter | Value | Rationale |
|---|---|---|
| Test size | 25% | Standard held-out partition for small datasets |
| Split seeds | 42, 101, 202 | Project-established seed triplet for three-seed reproducibility |
| Feature selection seed | Matches split seed | Ensures consistent MI score ranking per split |
| SVM random state | Matches split seed | Reproducibility of SVC Platt calibration (when enabled) |
| Quantum kernel seed | N/A | PennyLane default.qubit is deterministic without shots |

Three repeated splits allow mean accuracy and std to be reported per configuration, without claiming full cross-validation statistical rigour.

---

## 5. Sample Cap Behaviour

```python
DEFAULT_TRAIN_SAMPLE_CAP = 200
overflow_strategy = "stratified_subsample"   # enabled by default for Day 34
```

For the primary datasets:
- **Breast Cancer:** 569 × 0.75 ≈ **426 training samples** — exceeds the 200-sample cap.
- **Wine:** 178 × 0.75 ≈ **133 training samples** — within the 200-sample cap.

Breast Cancer experiments will use **stratified subsampling to 200 training samples**, preserving class proportions and recording original sample indices. Wine experiments use the full training partition without subsampling.

> [!CAUTION]
> Subsampling changes what the quantum kernel sees. Accuracy comparisons between classical (uses all 426 samples) and quantum (uses 200 samples) cannot be declared as equivalent inputs when subsampling is applied. All Breast Cancer comparisons are matched on the **subsampled** training partition.

---

## 6. Kernel Matrix Validation

For every configuration, both `K_train_train` $(N_\text{train}, N_\text{train})$ and `K_test_train` $(N_\text{test}, N_\text{train})$ are numerically validated:

| Check | Expected | Tolerance |
|---|---|---|
| All values finite | Yes | — |
| Value range | $[0, 1]$ | $\pm 10^{-6}$ |
| Symmetry: $\|K - K^T\|_\infty$ | $< 10^{-6}$ | Numerical |
| Diagonal: $\|K_{ii} - 1\|$ | $< 10^{-6}$ | Numerical |
| Positive semidefinite (min eigenvalue) | $\geq -10^{-6}$ | Schur theorem |

The quantum fidelity kernel:
$$K(x_i, x_j) = |\langle\phi(x_i)|\phi(x_j)\rangle|^2$$
is PSD by the Schur Product Theorem (Hadamard product of two PSD matrices is PSD). Floating-point arithmetic may introduce small negative eigenvalues.

---

## 7. Quantum SVM Metrics

Evaluation metrics are computed by the shared `evaluate_predictions` engine for both binary and multiclass tasks:

| Metric | Binary | Multiclass |
|---|---|---|
| Accuracy | ✓ | ✓ |
| Balanced accuracy | ✓ | ✓ |
| Precision macro / weighted | ✓ | ✓ |
| Recall macro / weighted | ✓ | ✓ |
| F1 macro / weighted | ✓ | ✓ |
| ROC-AUC | Decision scores (OVR) | Probabilities required (OVR) |
| Confusion matrix | ✓ | ✓ |

For Wine multiclass, ROC-AUC is not computed without `probability=True` (Platt scaling), since decision scores from multi-class SVMs are not calibrated probabilities.

---

## 8. Classical SVM Baseline

| Parameter | Value |
|---|---|
| Kernel | RBF |
| C | 1.0 |
| Gamma | `scale` (σ = 1 / (n_features × Var(X))) |
| Probability | False |
| Inputs | Identical to quantum (same split, same selected features, same transformed values) |

The classical SVM uses the **full** training partition, while the QKSVM uses the subsampled partition for Breast Cancer. This difference is recorded in experiment metadata. For Wine, both use the same (capped) training set.

---

## 9. Runtime Breakdown

The following timings are measured independently with `time.perf_counter()`:

| Phase | Measurement |
|---|---|
| Data loading | Total dataset ingestion |
| Preprocessing + feature selection | Scaling fit, transform, MI selector |
| Quantum train kernel construction | `K_train_train` generation via PennyLane statevector evaluations |
| Quantum test kernel construction | `K_test_train` generation via PennyLane statevector evaluations |
| Cache retrieval | Disk read + checksum verification (when cache_hit=True) |
| Quantum SVM fitting | `sklearn.svm.SVC.fit()` on precomputed `K_train_train` |
| Quantum SVM prediction | `SVC.predict()` on `K_test_train` |
| Classical SVM fitting | `SVMClassifier.fit()` with RBF kernel |
| Classical SVM prediction | `SVMClassifier.predict()` |

> [!NOTE]
> Cache construction time includes disk I/O for atomic write but NOT quantum circuit evaluation (which precedes the write). Cache retrieval time is logged separately as `cache_load_seconds` and is never mixed with quantum `total_matrix_time`.

---

## 10. Cache-Hit Observations

The Day 33 caching infrastructure enables:
- **Cold run (seed=42):** Computes statevectors and saves matrices to disk.
- **Subsequent runs** with identical inputs (seeds 101, 202 on same dataset): May hit cache if the kernel config and training array bytes exactly match — which they will NOT for different splits (different data → different fingerprint).
- **Cache IS hit** when the same experiment is run twice with identical seed, features, and kernel configuration.

Cache hit verification: Running the script twice with identical parameters will show `cache_hit=True` on the second run with significantly faster wall time.

---

## 11. Scalability Limitations

### Classical Simulation Complexity

| Resource | Scaling |
|---|---|
| Statevector memory | $O(2^n_\text{qubits})$ complex amplitudes |
| Statevector evaluations | $O(N_\text{train} + N_\text{test})$ circuits |
| Gram matrix computation | $O(N_\text{train}^2 + N_\text{test} \cdot N_\text{train})$ inner products |
| Storage | $8(N_\text{train}^2 + N_\text{test} \cdot N_\text{train})$ bytes |

At 6 qubits, each statevector requires $2^6 = 64$ complex amplitudes. At 10 qubits (max), $2^{10} = 1024$. The 200-sample cap controls the quadratic growth of Gram matrix computation.

### Key Scalability Constraints

1. **Qubit overhead:** Increasing qubits from 2→4→6 increases statevector size but ZZ feature-map circuits add $O(n_\text{qubits}^2)$ two-qubit CNOT gates per repetition.
2. **Repetition overhead:** Each additional ZZ rep adds one full layer of single-qubit and two-qubit gates, increasing simulation depth linearly.
3. **Sample cap:** 200 samples is an engineering safeguard for practical experiment runtime. It is not a theoretical quantum constraint.
4. **Cache reuse:** Rerunning identical configurations recovers time savings via the atomic disk cache.

> [!WARNING]
> PennyLane `default.qubit` performs exponentially expensive exact state simulation on classical CPU. Increasing qubits beyond 10 or running more than ~500 samples without caps will become prohibitively slow.

---

## 12. Numerical Stability Observations

- Quantum fidelity kernels are PSD by construction (Schur Product Theorem). Small negative eigenvalues (order $10^{-14}$ to $10^{-10}$) arise from floating-point arithmetic and are expected.
- Symmetry errors of order $10^{-16}$ arise from floating-point non-commutativity of inner products.
- The implementation explicitly symmetrises: $K \leftarrow \frac{1}{2}(K + K^T)$ and enforces unit diagonal before SVC fitting.

---

## 13. Simulator Disclaimer

All results in this evaluation are produced by **PennyLane `default.qubit`**, a classical exact statevector simulator running on CPU. These results:
- Do **not** demonstrate quantum speedup over classical hardware.
- Do **not** represent what a real quantum device would produce.
- Are subject to classical floating-point arithmetic limitations.

Demonstration of potential quantum advantage requires both a large-scale problem and actual quantum hardware access.

---

## 14. Deliverables

| File | Description |
|---|---|
| `examples/day34_quantum_svm_evaluation.py` | Reproducible evaluation script |
| `tests/test_day34_quantum_svm_evaluation.py` | 56 unit and integration tests |
| `reports/quantum_kernel/day34_evaluation/breast_cancer_results.json` | Per-record BC results |
| `reports/quantum_kernel/day34_evaluation/wine_results.json` | Per-record Wine results |
| `reports/quantum_kernel/day34_evaluation/combined_summary.json` | All 72 records |
| `reports/quantum_kernel/day34_evaluation/classical_vs_quantum_comparison.json` | Accuracy comparison table |
| `reports/quantum_kernel/day34_evaluation/matrix_validation_summary.json` | Kernel matrix diagnostics |
| `reports/quantum_kernel/day34_evaluation/runtime_summary.json` | Timing breakdown |
| `reports/quantum_kernel/day34_evaluation/*_accuracy_vs_qubits.png` | Accuracy vs qubit plots |
| `reports/quantum_kernel/day34_evaluation/*_accuracy_vs_reps.png` | Accuracy vs repetitions plots |
| `reports/quantum_kernel/day34_evaluation/*_kernel_construction_time.png` | Timing plots |
| `reports/quantum_kernel/day34_evaluation/*_kernel_heatmap.png` | Kernel matrix heatmaps |
| `reports/quantum_kernel/day34_evaluation/*_runtime_comparison.png` | Runtime bar charts |
| `docs/QUANTUM_KERNEL_SVM_EVALUATION.md` | This technical note |
