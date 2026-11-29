# Day 36 — VQC Trainability and Barren Plateau Protocol

## 1. Executive Summary

This document defines the controlled experimental protocol for investigating gradient behaviour and potential barren plateaus in the existing Variational Quantum Classifier (VQC) used in QML Benchmark Studio.

**Day 36 is a protocol-design milestone.** The full 1,200-trial sweep is defined and validated here but is not executed in Day 36.

> [!IMPORTANT]
> This protocol reuses the existing PennyLane VQC architecture (ParameterizedVQC). No new gates, no new circuit designs, no changes to existing modules.

---

## 2. Scientific Context

Barren plateaus are regions of parameter space where gradients vanish exponentially with system size. They are a known trainability challenge for parameterized quantum circuits. This protocol is designed to measure gradient behaviour under controlled conditions and characterize whether the existing VQC architecture exhibits symptoms consistent with barren plateaus.

**Interpretation wording** (use exactly as written, no stronger claims):

> *Observed gradient behaviour is consistent with a barren plateau under the tested architecture, initialization and objective.*

**Claims that are explicitly NOT permitted:**
- "Quantum advantage"
- "Quantum speedup"
- "Universal proof of barren plateau"
- "Definitive gradient vanishing"

---

## 3. Experimental Tracks

### Track A — Architecture-Only (Dataset-Independent)

| Property | Value |
|---|---|
| Input encoding | None — no feature encoding, no data |
| Observable | `qml.expval(qml.PauliZ(0))` |
| Objective | `cost = (1.0 - expval_z) / 2.0` |
| Gradient independence | Dataset-independent by construction |
| Use case | Pure architecture gradient characterization |

### Track B — Dataset-Dependent

| Property | Value |
|---|---|
| Input encoding | Existing angle encoding (RY rotation, `[-π, π]`) |
| Datasets | Breast Cancer (binary), Wine (multiclass) |
| Binary objective | Binary cross-entropy (Day 24 implementation) |
| Multiclass objective | Categorical cross-entropy with softmax head |
| Gradient separation | Quantum circuit gradients and classical head gradients are NEVER mixed |

---

## 4. Variable Classification

### Independent Variables (Swept)

| Variable | Track A | Track B |
|---|---|---|
| `n_qubits` | 2, 4, 6, 8, 10 | Fixed at 4 |
| `depth` | 1, 2, 3, 4 | Fixed at 2 |
| `entanglement` | linear, circular | Fixed at linear |
| `init_seed` | 30 per architecture | 30 per condition |
| `dataset_size` | N/A | 16, 32, 64, 128 |
| `dataset` | N/A | breast_cancer, wine |

### Controlled Variables (Fixed)

| Variable | Value | Rationale |
|---|---|---|
| `rotation_gates` | RX+RY+RZ | Same as existing VQC default |
| `objective` (Track A) | `(1 - Z_0) / 2` | Standard, local PauliZ observable |
| `encoding_rotation` (Track B) | RY | Same as existing VQC |
| `device` | default.qubit | CPU statevector, no GPU |
| `gradient_method` | parameter_shift | PennyLane-native |
| `shots` | None | Analytic statevector |
| `preprocessing` (Track B) | Existing pipeline | No changes to Day 25–35 preprocessing |

### Dependent Measurements

Gradient vector, L2 norm, mean absolute gradient, variance, standard deviation, median norm, IQR, fraction near zero, per-layer statistics, non-finite count.

### Recorded Metadata (Per Trial)

PennyLane version, NumPy version, Python version, `init_seed`, `param_shape`, `n_params`, `rotation_gates`, `entanglement`, `n_qubits`, `depth`.

---

## 5. Experimental Matrix

### Track A Architecture Sweep

| Qubit Count | Depth | Entanglement | n\_params | Config # |
|---|---|---|---|---|
| 2 | 1 | linear | 6 | 1 |
| 2 | 1 | circular | 6 | 2 |
| 2 | 2 | linear | 12 | 3 |
| 2 | 2 | circular | 12 | 4 |
| 2 | 3 | linear | 18 | 5 |
| 2 | 3 | circular | 18 | 6 |
| 2 | 4 | linear | 24 | 7 |
| 2 | 4 | circular | 24 | 8 |
| 4 | 1 | linear | 12 | 9 |
| 4 | 1 | circular | 12 | 10 |
| 4 | 2 | linear | 24 | 11 |
| 4 | 2 | circular | 24 | 12 |
| 4 | 3 | linear | 36 | 13 |
| 4 | 3 | circular | 36 | 14 |
| 4 | 4 | linear | 48 | 15 |
| 4 | 4 | circular | 48 | 16 |
| 6 | 1 | linear | 18 | 17 |
| 6 | 1 | circular | 18 | 18 |
| 6 | 2 | linear | 36 | 19 |
| 6 | 2 | circular | 36 | 20 |
| 6 | 3 | linear | 54 | 21 |
| 6 | 3 | circular | 54 | 22 |
| 6 | 4 | linear | 72 | 23 |
| 6 | 4 | circular | 72 | 24 |
| 8 | 1 | linear | 24 | 25 |
| 8 | 1 | circular | 24 | 26 |
| 8 | 2 | linear | 48 | 27 |
| 8 | 2 | circular | 48 | 28 |
| 8 | 3 | linear | 72 | 29 |
| 8 | 3 | circular | 72 | 30 |
| 8 | 4 | linear | 96 | 31 |
| 8 | 4 | circular | 96 | 32 |
| 10 | 1 | linear | 30 | 33 |
| 10 | 1 | circular | 30 | 34 |
| 10 | 2 | linear | 60 | 35 |
| 10 | 2 | circular | 60 | 36 |
| 10 | 3 | linear | 90 | 37 |
| 10 | 3 | circular | 90 | 38 |
| 10 | 4 | linear | 120 | 39 |
| 10 | 4 | circular | 120 | 40 |

**Total: 40 architecture configurations × 30 initializations = 1,200 planned trials.**

### Track B Dataset-Size Sweep

| Dataset | Size | n\_qubits (fixed) | depth (fixed) | Gradient outputs |
|---|---|---|---|---|
| breast_cancer | 16 | 4 | 2 | quantum only |
| breast_cancer | 32 | 4 | 2 | quantum only |
| breast_cancer | 64 | 4 | 2 | quantum only |
| breast_cancer | 128 | 4 | 2 | quantum only |
| wine | 16 | 4 | 2 | quantum + head (separate) |
| wine | 32 | 4 | 2 | quantum + head (separate) |
| wine | 64 | 4 | 2 | quantum + head (separate) |
| wine | 128 | 4 | 2 | quantum + head (separate) |

---

## 6. Initialization Protocol

```
theta_i ~ U(0, 2*pi)   -- Uniform, independent per parameter per trial
```

- **Distribution:** Uniform on `[0, 2π]` — standard for barren plateau studies.
- **RNG type:** `numpy.random.default_rng(seed)` — local generator, never modifies global state.
- **Seed derivation:** `numpy.random.SeedSequence(base_seed).spawn(n_trials)` — independent, non-overlapping streams.
- **Recording:** Every seed, parameter shape, parameter count, distribution and range are recorded per trial.
- **No reuse:** Initialization seeds are never reused across trials or architectures.

---

## 7. Circuit Architecture

The Track A circuit is identical to the existing `ParameterizedVQC` ansatz:

```
Step A: [No encoding in Track A]
Step B: For each layer l in 0..depth-1:
           For each qubit q in 0..n_qubits-1:
               RX(theta[l,q,0]), RY(theta[l,q,1]), RZ(theta[l,q,2])
Step C: Entanglement (linear: CNOT(0→1), CNOT(1→2), ...
                       circular: linear + CNOT(n-1→0) for n ≥ 3)
Step D: Measure qml.expval(qml.PauliZ(0))
```

**Parameter count formula:**
```
n_params = depth × n_qubits × len(rotation_gates)
         = depth × n_qubits × 3    (for RX+RY+RZ)
```

> [!NOTE]
> No new gates have been added. The circuit is exactly the existing VQC architecture with encoding removed.

---

## 8. Gradient Statistics Definitions

### Type 1: Per-Initialization Statistics (single trial)

| Statistic | Formula |
|---|---|
| L2 norm | `\|\|g\|\|_2 = sqrt(sum(g_i^2))` |
| Mean absolute | `mean(abs(g_i))` |
| Max absolute | `max(abs(g_i))` |
| Standard deviation | `std(g_i)` |
| Variance | `var(g_i)` |
| Fraction near-zero | `mean(abs(g_i) < 1e-3)` |
| Non-finite count | `count(isnan(g_i) or isinf(g_i))` |

### Type 2: Across-Initialization Statistics (ensemble of 30 trials)

| Statistic | Description |
|---|---|
| Mean norm | `mean(L2_norm_i over i=1..30)` |
| Std of norm | `std(L2_norm_i)` |
| Median norm | `median(L2_norm_i)` |
| IQR | `Q75 - Q25 of L2_norm_i` |
| Variance of mean\_abs | `var(mean_abs_i)` |
| Fraction near-zero initializations | Fraction where majority of gradients near zero |

### Type 3: Per-Layer Statistics

For each variational layer `l`, compute Type 1 statistics on the sub-vector `g[l*n_per_layer:(l+1)*n_per_layer]`.

### Type 4: Per-Example vs Full-Batch Gradients (Track B)

- **Per-example:** gradient computed on a single data point.
- **Full-batch:** gradient computed on the full training subset.
- **Minibatch:** gradient on a random minibatch.

These are explicitly distinguishable outputs; never aggregated without labeling.

---

## 9. Gradient Separation Requirement (Track B)

```
quantum_grads   = d(cost)/d(theta_i)   for circuit weights only
head_w_grads    = d(cost)/d(W_head)    for linear head weights (multiclass)
head_b_grads    = d(cost)/d(b_head)    for linear head bias (multiclass)
```

> [!CAUTION]
> Quantum circuit gradients are NEVER added to or averaged with classical head gradients. They are returned as separate arrays and must be analyzed independently.

---

## 10. Dataset-Size Controls (Track B)

- Stratified subsets: all classes represented in every subset.
- Deterministic: same `(size, seed)` always produces the same subset.
- Test data strictly excluded from gradient computation.
- No data leakage: subset is selected from training partition only.
- Class feasibility verified: each class has at least 1 sample.

---

## 11. Reproducibility Requirements

Every trial records:

| Field | Recorded value |
|---|---|
| `init_seed` | Integer seed used for this trial |
| `param_shape` | `(depth, n_qubits, n_rotation_gates)` |
| `n_params` | `depth × n_qubits × n_gates` |
| `distribution` | `"uniform"` |
| `init_low` | `0.0` |
| `init_high` | `6.283185...` (2π) |
| `pennylane_version` | From `qml.__version__` |
| `numpy_version` | From `np.__version__` |
| `python_version` | From `platform.python_version()` |
| `device_name` | `"default.qubit"` |
| `gradient_method` | `"parameter_shift"` |
| `shots` | `null` (analytic) |

---

## 12. Interpretation Criteria

### Barren Plateau Indicators (observed symptoms, not proof)

| Symptom | Interpretation |
|---|---|
| Mean gradient norm decreases exponentially with n\_qubits | Consistent with barren plateau |
| Variance of gradient components near zero for large circuits | Consistent with barren plateau |
| High fraction\_near\_zero across initializations | Consistent with barren plateau |
| Gradient norm near zero uniformly across initializations | Consistent with barren plateau |

**Required interpretation wording:**
> *Observed gradient behaviour is consistent with a barren plateau under the tested architecture, initialization and objective.*

**Never claim:** universal proof, guaranteed trainability failure, or quantum speed comparisons.

---

## 13. Scientific Limitations

1. **Classical simulator experiments only** — no actual quantum hardware, no quantum noise.
2. **Result scope is bounded** — findings apply only to the tested qubit counts (2, 4, 6, 8, 10), depths (1–4), entanglement patterns (linear, circular), and rotation sequences (RX+RY+RZ).
3. **Single objective (Track A)** — `(1 - Z_0) / 2` with PauliZ observable; different objectives may exhibit different gradient landscapes.
4. **Uniform initialization only** — alternative distributions (e.g. near-zero, Haar-random) are not tested in this protocol.
5. **30 initializations per architecture** — statistical power is limited; true distributions require more samples.
6. **No hardware noise** — gradient landscapes on real quantum hardware may differ significantly.
7. **Comparison to classical is not in scope** — this protocol characterizes gradient behaviour, not classical vs quantum performance.

---

## 14. Future Visualizations (not implemented in Day 36)

The following visualizations are planned for future days when the full sweep is executed:

- Gradient norm vs. n\_qubits (scatter/line, one line per depth and entanglement).
- Variance of gradient norm vs. n\_qubits (log scale).
- Per-layer gradient norm heatmap (depth × n\_qubits).
- Gradient norm distribution (histogram) per architecture.
- Dataset-size effect on gradient norm (Track B).

---

## 15. File Inventory

| File | Purpose |
|---|---|
| `backend/quantum/trainability_config.py` | Configuration schemas and architecture generator |
| `backend/quantum/trainability_protocol.py` | Protocol implementation (circuits, gradients, statistics) |
| `backend/quantum/gradient_measurement.py` | Reusable gradient measurement engine with autodiff & layer breakdown (Day 37) |
| `backend/quantum/trainability_repeated_runs.py` | Repeated initialization runner, sample std (ddof=1), failure containment (Day 38) |
| `backend/quantum/qubit_scaling.py` | Qubit-scaling experiment engine, artifact persistence, and plotting (Day 39) |
| `backend/quantum/depth_entanglement.py` | Depth and entanglement experiment engine, causal-cone analysis, and plotting (Day 40) |
| `configs/trainability_protocol.yaml` | YAML protocol specification |
| `docs/TRAINABILITY_PROTOCOL.md` | This document |
| `docs/GRADIENT_MEASUREMENT.md` | Detailed gradient measurement documentation and verification (Day 37) |
| `docs/TRAINABILITY_REPEATED_INITIALIZATIONS.md` | Repeated initialization runner documentation and statistical properties (Day 38) |
| `docs/QUBIT_SCALING_EXPERIMENT.md` | Qubit-scaling empirical report, quantitative tables, and visual artifacts (Day 39) |
| `docs/DEPTH_ENTANGLEMENT_EXPERIMENT.md` | Depth and entanglement empirical report, causal-cone derivation, and visual artifacts (Day 40) |
| `examples/trainability_repeated_initializations_demo.py` | Demonstration script of 10-trial repeated initialization sweep (Day 38) |
| `tests/test_trainability_protocol.py` | 20 unit tests (small synthetic circuits only) |
| `tests/test_gradient_measurement.py` | 25 unit tests for gradient measurement, statistics, and validation (Day 37) |
| `tests/test_trainability_repeated_runs.py` | 27 unit tests for repeated runs, seed derivation, and failure containment (Day 38) |
| `tests/test_qubit_scaling_experiment.py` | Unit and integration tests for Day 39 qubit-scaling experiment |
| `tests/test_depth_entanglement_experiment.py` | Unit and integration tests for Day 40 depth & entanglement experiment |

---

## 16. What Day 36 Implements vs. What Is Planned

| Item | Day 36 Status |
|---|---|
| Protocol configuration schemas | ✅ Implemented |
| Architecture sweep generator (40 configs) | ✅ Implemented |
| TrainabilityCircuit (Track A) | ✅ Implemented |
| Parameter initialization U(0, 2π) | ✅ Implemented |
| Track A gradient computation | ✅ Implemented |
| Track B gradient computation (separated) | ✅ Implemented |
| Gradient statistics (per-init) | ✅ Implemented |
| Gradient statistics (across-init) | ✅ Implemented |
| Per-layer gradient statistics | ✅ Implemented |
| Dataset-size subset creation | ✅ Implemented |
| Protocol validation | ✅ Implemented |
| YAML configuration file | ✅ Implemented |
| Unit tests (20 tests) | ✅ Implemented |
| **Full 1,200-trial sweep execution** | ⬜ **NOT in Day 36 scope** |
| Visualization of sweep results | ⬜ Not in Day 36 scope |
| Statistical analysis of barren plateau evidence | ⬜ Future day |
