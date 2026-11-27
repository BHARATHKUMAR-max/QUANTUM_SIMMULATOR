# Quantum VQC Reproducibility, Deterministic Seeding, and Numerical Safety

This document details the reproducibility engineering, random state partitioning, batch execution modes, numerical failure detection, and repeated experiment containment implemented in **Day 26** for the Variational Quantum Classifier (VQC) in **QML Benchmark Studio**.

---

## 1. Architectural Goals & Safety Principles

Variational Quantum Circuits (VQCs) are hybrid quantum-classical optimization loops sensitive to initialization points, stochastic gradient noise, and numerical instability near equator states or sharp gradient landscapes.

To ensure scientific integrity:
1. **Deterministic Reproducibility:** Every stochastic operation (weight initialization, batch shuffling, validation splitting) must produce bitwise identical trajectories across independent runs when provided the same master seed.
2. **Stream Isolation:** Multiple components must never share a single mutating global RNG instance. Independent random streams are generated from a master seed via NumPy `SeedSequence`.
3. **Explicit Batching:** Both minibatch (default: 16) and full-batch modes are explicitly supported. Partial remainder batches are processed cleanly without dropping samples.
4. **Active Numerical Guardrails:** Every forward evaluation, cross-entropy loss computation, parameter gradient, and optimizer update is strictly audited for non-finite values (`NaN`, `±Inf`).
5. **No Silent Swallowing:** A failed run never returns uninitialized weights as valid, never sets `is_fitted_ = True`, and preserves comprehensive diagnostic metadata.
6. **Repeated Runs Failure Containment:** In multi-seed benchmark suites, a failure on one seed is recorded with full diagnostics while allowing other seeds to complete; summary statistics are computed exclusively over successful runs.

---

## 2. Deterministic Seeding via `SeedSequence`

Rather than relying on unseeded global `np.random` calls or mutating a single state across multiple submodules, Day 26 introduces `derive_reproducible_seeds()`:

```python
from backend.quantum.vqc_trainer import derive_reproducible_seeds

init_seed, shuffle_seed, val_seed = derive_reproducible_seeds(master_seed)
```

### Stream Allocation:
- `init_seed`: Drives `ParameterizedVQC.init_weights()` and classical linear head initialization (`np.random.default_rng(init_seed)`).
- `shuffle_seed`: Drives epoch minibatch shuffling in `_AdamTrainer` (`np.random.default_rng(shuffle_seed).permutation(n_samples)`).
- `val_seed`: Reserved for independent validation sampling or stratifications.

### Invariants:
- If `master_seed` is identical, the derived seeds are identical.
- Within a run, `init_seed != shuffle_seed != val_seed` ensuring non-overlapping pseudorandom sequences.
- If `master_seed is None`, unseeded generation is supported for quick non-reproducible exploratory sessions.

---

## 3. Batch Modes and Mechanics

### Mode Specification:
- **Minibatch (default `batch_size=16`):**
  - Dataset of $N$ samples partitioned into $\lceil N / 16 \rceil$ batches per epoch.
  - Final incomplete batch (where $N \pmod{16} \neq 0$) is processed in full; no training samples are dropped.
- **Full-batch (`batch_size=None` or `batch_size >= N`):**
  - Evaluates all training samples in a single forward/backward pass per epoch.
  - Fallback is automatic if `batch_size` exceeds training set size.

### Optimizer Compatibility:
| Optimizer | Supported Batch Modes | Mechanism |
|---|---|---|
| **Adam** (`adam`) | Minibatch & Full-batch | Parameter-shift / Autodiff gradients per batch via PennyLane `compute_grad` |
| **COBYLA** (`cobyla`) | Full-batch Only | SciPy gradient-free simplex evaluation on full dataset |

> [!IMPORTANT]
> If a user configures `batch_size` with `optimizer="cobyla"`, `VQCTrainingConfig` immediately raises a descriptive `ValueError` explaining that COBYLA requires full-batch evaluation.

---

## 4. Active Numerical Safety Guardrails

Training loops are instrumented with strict non-finite checks at four distinct execution stages:

```
[1. Pre-Step Parameters Check] -> [2. Forward Pass & Loss Check] -> [3. Gradient Check] -> [4. Post-Update Check]
```

### Stage Audits:
1. **Pre-Step Check:** Verifies that quantum circuit weights and classical head parameters are finite prior to computing cost.
2. **Loss Check:** Verifies that binary or multiclass cross-entropy loss is finite ($-\infty < L < \infty$). Non-finite values trigger `failure_stage="loss"`, `failure_type="nan_loss"` or `"inf_loss"`.
3. **Gradient Check:** Inspects `grad` from `opt.compute_grad` before applying updates. Non-finite values trigger `failure_stage="gradient"`, `failure_type="nan_gradient"` or `"inf_gradient"`.
4. **Post-Update Check:** Verifies parameters after `opt.apply_grad`. Non-finite values trigger `failure_stage="parameter_update"`, `failure_type="non_finite_params"`.

### Exception Hierarchy & State Invalidation:
- When any guardrail trips, a `VQCNumericalError` (subclass of `VQCTrainingError`) is raised.
- `VQCClassifier.fit()` catches `VQCTrainingError`, immediately sets `self.is_fitted_ = False`, records partial history to `self.history_`, and re-raises.
- Subsequent calls to `predict()` or `predict_proba()` raise `RuntimeError("VQCClassifier instance is not fitted yet")`.

---

## 5. Structured Failure Metadata Schema

Every `VQCTrainingResult` and `VQCRunRecord` contains structured audit metadata:

```json
{
  "seed": 999,
  "status": "failed",
  "batch_mode": "minibatch",
  "train_time": 0.42,
  "n_epochs_completed": 2,
  "best_epoch": 2,
  "converged": false,
  "failure_stage": "gradient",
  "failure_type": "nan_gradient",
  "failure_message": "Non-finite VQC parameter gradients encountered at epoch 3, batch 1.",
  "failed_epoch": 3,
  "failed_batch": 1,
  "partial_history": [0.6931, 0.6542]
}
```

---

## 6. Repeated Runs Interface & Failure Containment

Multi-seed experimentation is orchestrated via `backend.quantum.vqc_repeated_runs.run_vqc_repeated()`:

```python
from backend.quantum.vqc_repeated_runs import run_vqc_repeated

result = run_vqc_repeated(
    X=X,
    y=y,
    seeds=[42, 101, 202],
    model_config=model_cfg,
    training_config=train_cfg,
    test_size=0.25,
    stratify=True,
)
```

### Key Engineering Properties:
1. **Per-Seed Isolation:** Completely re-instantiates `VQCClassifier` and re-fits preprocessing per seed.
2. **Failure Containment:** If seed $S_k$ fails with a numerical error, the error is logged into a `failed` `VQCRunRecord`, and execution immediately proceeds to seed $S_{k+1}$.
3. **Unbiased Summary Statistics:**
   - `mean_accuracy`, `std_accuracy`
   - `mean_f1`, `std_f1`
   - `mean_train_time`, `std_train_time`
   - `mean_final_loss`, `std_final_loss`
   Summary metrics are calculated strictly across successful runs ($N_{\text{successful}}$).

---

## 7. Simulator Constraints & Hardware Considerations

All VQC implementations in QML Benchmark Studio execute on PennyLane's `default.qubit` state-vector simulator:
- **Scaling:** State vector dimension scales as $2^N$ where $N$ is the qubit count ($2 \le N \le 10$).
- **Gradients:** Minibatch parameter-shift or autodiff computations require $2 \times N_{\text{params}}$ circuit evaluations per batch.
- **Scientific Integrity:** Demonstrations on small datasets (e.g. 60 samples, 2–4 qubits) are illustrative. No quantum speedup, superiority, or real quantum hardware advantage is claimed.
