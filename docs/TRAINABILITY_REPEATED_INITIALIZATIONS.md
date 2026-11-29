# Day 38 — Repeated VQC Gradient Initializations

**Project:** QML Benchmark Studio  
**Date:** 2026-11-29  
**Status:** ✅ Implemented and Validated

---

## 1. Executive Summary

This document describes the design, implementation, and statistical properties of the **Repeated VQC Gradient Initialization Runner** (`backend/quantum/trainability_repeated_runs.py`).

In variational quantum algorithms, assessing trainability and barren plateaus requires empirical distribution sampling over circuit parameter space. Relying on a single circuit initialization risks confusing local saddle points or favorable starting angles with typical landscape topology. Day 38 introduces a multi-trial runner that:
- Enforces at least 10 independent random initializations per configuration (with native support for 20, 30, and $N \ge 10$).
- Uses deterministic seed derivation via NumPy's `SeedSequence` without mutating global random state.
- Collects granular per-trial records, per-layer breakdowns, and aggregate distributional summaries using sample standard deviation (`ddof=1`).
- Contains individual trial execution failures and isolates numerically invalid (NaN/Inf) gradients without corrupting statistical aggregates.
- Provides structured JSON serialization and persistence.

---

## 2. Repeated-Run Architecture

The repeated-initialization pipeline operates as follows:

```
Master Seed (e.g., 42)
       │
       ▼
[SeedSequence.spawn(N)] ────► [Seed 0, Seed 1, ..., Seed N-1] (Verified Unique)
                                     │
       ┌─────────────────────────────┴─────────────────────────────┐
       ▼                                                           ▼
[Trial 0]                                                   [Trial N-1]
- Local RNG: U(0, 2π)                                       - Local RNG: U(0, 2π)
- Fresh Parameter Tensor                                    - Fresh Parameter Tensor
- Call measure_vqc_gradients()                             - Call measure_vqc_gradients()
- Record IndividualRunResult                                - Record IndividualRunResult
       │                                                           │
       └─────────────────────────────┬─────────────────────────────┘
                                     ▼
                       [Failure Containment Filter]
                        (Success vs Invalid vs Failed)
                                     │
                                     ▼
                     [Aggregate Statistical Engine]
                     - Norm Distribution (Mean, Std ddof=1, Median, IQR)
                     - Magnitude Distribution
                     - Variance Distribution
                     - Per-Layer Aggregation
                     - Execution Reliability
                                     │
                                     ▼
                       [RepeatedInitializationResult]
                       (Structured JSON Persistence)
```

---

## 3. Seed Derivation & Independence of Initializations

### Deterministic Seed Derivation
Random initialization seeds are derived from a single master seed using NumPy's `SeedSequence`:
```python
ss = np.random.SeedSequence(base_seed)
children = ss.spawn(n_trials)
seeds = [int(child.generate_state(1)[0]) % (2**31) for child in children]
```
* **Collision-free streams:** `SeedSequence.spawn()` produces provably non-overlapping independent pseudorandom streams.
* **Global state isolation:** Global `np.random.get_state()` is explicitly preserved across runner execution using a `try...finally` block.
* **No parameter reuse:** Each trial instantiates fresh float64 weights using `initialize_parameters(n_qubits, depth, rotation_gates, seed=s)`. Mutable arrays from preceding iterations are never passed forward.

---

## 4. Individual Measurement Schema

Every trial produces an `InitializationRunResult` containing:
- `experiment_id`: Unique trial identifier (e.g., `a_2q_d1_linear_idx0_s536987300`).
- `configuration_id`: Architecture key (e.g., `a_2q_d1_linear`).
- `track`: Track A (`architecture_only`) or Track B (`dataset_dependent`).
- `n_qubits`, `depth`, `entanglement`, `rotation_gates`, `param_shape`, `n_parameters`.
- `initialization_index`: 0-based trial index.
- `initialization_seed`: The exact 32-bit integer seed for this trial.
- `initialization_distribution`: Always `"uniform U(0, 2*pi)"`.
- `objective`, `observable`.
- `gradient_l2_norm`, `gradient_mean`, `gradient_mean_abs`, `gradient_variance`, `gradient_std`.
- `near_zero_fraction` (components with $|g_i| < 10^{-3}$).
- `non_finite_count`: Count of NaN or Inf values.
- `per_layer_statistics`: List of layer-specific gradient metrics.
- `gradient_calculation_duration`: Forward-backward autodiff timing in seconds.
- `numerical_validation_status`: `"passed"`, `"failed"`, or `"not_run"`.
- `run_status`: `"success"`, `"failed"`, or `"numerically_invalid"`.
- `raw_quantum_gradient`, `raw_head_w_gradient`, `raw_head_b_gradient`: Full unrounded gradient vectors.

---

## 5. Aggregate Statistical Definitions

Statistics are aggregated strictly over successful runs ($N_\text{succ}$):

### 1. Gradient Norm Distribution
* **Mean L2 Norm:** $\mu_{\|\mathbf{g}\|} = \frac{1}{N_\text{succ}} \sum_{k=1}^{N_\text{succ}} \|\mathbf{g}^{(k)}\|_2$
* **Sample Standard Deviation (`ddof=1`):**
  $$s_{\|\mathbf{g}\|} = \sqrt{\frac{1}{N_\text{succ} - 1} \sum_{k=1}^{N_\text{succ}} \left(\|\mathbf{g}^{(k)}\|_2 - \mu_{\|\mathbf{g}\|}\right)^2}$$
  *(Reported as `None` if $N_\text{succ} < 2$.)*
* **Median L2 Norm:** 50th percentile of $\|\mathbf{g}^{(k)}\|_2$.
* **Min / Max L2 Norm:** Peak and trough observed norms.
* **IQR L2 Norm:** $Q_{75} - Q_{25}$ (interquartile range).

### 2. Gradient Magnitude Distribution
* **Mean of Mean-Absolute Gradients:** $\mu_{\langle|g|\rangle} = \frac{1}{N_\text{succ}} \sum_{k=1}^{N_\text{succ}} \langle|g^{(k)}|\rangle$
* **Sample Standard Deviation:** $s_{\langle|g|\rangle}$ with `ddof=1`.
* **Variance Across Runs:** $s^2_{\langle|g|\rangle}$ across initialization-level observations.

### 3. Within-Vector Variance Distribution
* **Mean Vector Variance:** Signed average of individual within-vector variances $\sigma_k^2$ (which use population `ddof=0`).
* **Median Vector Variance:** 50th percentile of $\sigma_k^2$.
* **Std of Vector Variance:** Sample std of $\sigma_k^2$ across runs (`ddof=1`).

> [!IMPORTANT]
> **Distinction of Variances:**
> - $\sigma_k^2$ is the **within-vector variance** of parameter derivatives in a single trial ($M$ parameters, `ddof=0`).
> - $s^2$ is the **sample variance across independent initializations** ($N_\text{succ}$ trials, `ddof=1`).
> Raw parameter gradients from different trials are **never** pooled into a single vector to compute across-initialization variance.

### 4. Near-Zero Behaviour
* **Mean Near-Zero Fraction:** Average fraction of components with $|g_i| < 10^{-3}$.
* **Near-Zero Initialization Fraction:** Fraction of initializations where the majority ($>50\%$) of gradient components are near zero.

### 5. Execution Reliability
* `requested_initializations`, `successful_initializations`, `failed_initializations`, `numerically_invalid_initializations`.
* $\text{Success Rate} = \frac{N_\text{succ}}{N_\text{req}}$, $\text{Failure Rate} = \frac{N_\text{fail} + N_\text{invalid}}{N_\text{req}}$.

---

## 6. Per-Layer Aggregation

When parameter shapes are uniform across successful trials, the runner aggregates each variational layer $l \in \{0, \dots, \text{depth}-1\}$:
* Layer mean L2 norm $\mu_{\|\mathbf{g}^{(l)}\|}$
* Layer sample standard deviation $s_{\|\mathbf{g}^{(l)}\|}$ (`ddof=1`)
* Layer median L2 norm
* Layer mean absolute gradient $\mu_{\langle|g^{(l)}|\rangle}$
* Layer mean variance and mean near-zero fraction

If a run presents an incompatible parameter shape, it is excluded from layer aggregation to prevent combining mismatched circuit dimensions.

---

## 7. Failure Handling & Numerical Safeguards

1. **Isolation:** An exception or numerical failure during trial $k$ does not abort trial $k+1$.
2. **Failure Categorization:**
   * `"success"`: All checks passed, gradients finite, autodiff completed.
   * `"numerically_invalid"`: Non-finite gradients (NaN/Inf) detected or validation failed.
   * `"failed"`: Unhandled simulator or runtime exception.
3. **No Zero Imputation:** Failed or invalid trials are **never** treated as zero gradients. Imputing zero would artificially depress mean gradient norms and mimic barren plateau behavior.
4. **Preserved Reliability Counts:** Failed runs remain in `requested_initializations` and are documented with `failure_stage`, `failure_message`, and `exception_type`.

---

## 8. Why a Single Gradient Measurement Cannot Establish a Barren Plateau

A single gradient measurement at parameter $\boldsymbol{\theta}_0$ cannot establish the presence of a barren plateau:
1. **Accidental Critical Points:** Random parameters may land near local minima, saddles, or inflection points where $\nabla C \approx 0$, even in trainably steep landscapes.
2. **Lucky Steep Regions:** Conversely, a single large gradient does not prove trainability, as it may sample a rare steep canyon in an otherwise flat plateau.
3. **Definition of Barren Plateaus:** Mathematically, a barren plateau is defined by the **variance of the gradient vanishing exponentially** over the entire parameter Haar/uniform measure:
   $$\operatorname{Var}_{\boldsymbol{\theta}} \left[ \frac{\partial C}{\partial \theta_j} \right] \le \mathcal{O}\left( \frac{1}{2^{2n}} \right)$$
   Establishing consistency with a barren plateau requires sampling distributions across $N \ge 10$ independent random initializations.

---

## 9. Limitations & Scope Constraints

* **Classical Simulator Only:** Measurements use PennyLane's `default.qubit` statevector simulator on CPU.
* **Scope:** Protocol validated for 2, 4, 6 qubits and depths 1–4.
* **Non-Execution of Full Sweep:** The full 1,200-trial architecture sweep is intentionally deferred to subsequent experiment milestones.
