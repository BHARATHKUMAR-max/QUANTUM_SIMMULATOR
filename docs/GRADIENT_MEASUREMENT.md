# Day 37 — VQC Gradient Measurement Module

**Project:** QML Benchmark Studio  
**Date:** 2026-11-29  
**Status:** ✅ Implemented and Validated

---

## 1. Executive Summary

This document describes the design, implementation, and verification of the reusable **VQC Gradient Measurement Module** (`backend/quantum/gradient_measurement.py`) for the Variational Quantum Classifier (VQC) in QML Benchmark Studio.

This module builds upon the experimental protocol established in Day 36 (`docs/TRAINABILITY_PROTOCOL.md`), implementing exact autodiff gradient evaluation, rigorous per-vector and per-layer statistical metrics, robust numerical validation, quantum/classical gradient separation, and structured JSON-serializable outputs.

> [!IMPORTANT]
> This milestone implements and validates the gradient measurement engine on small diagnostic circuits (2, 4, and 6 qubits). The full 1,200-trial barren plateau sweep is defined in the Day 36 protocol and is **not** executed in Day 37.

---

## 2. Differentiated Objectives & Parameter Groups

The module supports both experimental tracks specified in Day 36:

### Track A: Architecture-Only (Dataset-Independent)

* **Initial State:** Computational zero state $|0\dots 0\rangle$.
* **Variational Layers:** Trainable rotation sequence ($R_X(\theta), R_Y(\theta), R_Z(\theta)$) on all $n$ qubits.
* **Entanglement:** Linear or circular CNOT chains.
* **Observable:** Local Pauli-Z on wire 0: $\hat{O} = Z_0$.
* **Objective Function:**
  $$C(\boldsymbol{\theta}) = \frac{1 - \langle Z_0 \rangle(\boldsymbol{\theta})}{2} \in [0.0, 1.0]$$
* **Differentiated Parameters:** Quantum circuit weight tensor $\boldsymbol{\theta}$ of shape $(\text{depth}, n_\text{qubits}, n_\text{rotation\_gates})$.
* **Independence:** Entirely dataset-independent — evaluating with the same parameters yields identical gradients regardless of any external data.

### Track B: Dataset-Dependent (Supervised Classification)

* **Feature Encoding:** Angle encoding using $R_Y$ rotations scaled to $[-\pi, \pi]$.
* **Binary Classification:**
  * Readout: Single designated wire (wire 0).
  * Probability mapping: $P(y=1|x) = \frac{1 - z}{2}$, $P(y=0|x) = \frac{1 + z}{2}$.
  * Objective: Binary cross-entropy loss.
  * Differentiated parameters: Quantum circuit parameters $\boldsymbol{\theta}$.
* **Multiclass Classification:**
  * Readout: All $n$ qubit Pauli-Z expectations $h(x) = [\langle Z_0 \rangle, \dots, \langle Z_{n-1} \rangle]^T$.
  * Classical head: Trainable linear transformation $s(x) = \mathbf{W} h(x) + \mathbf{b}$, followed by softmax.
  * Objective: Categorical cross-entropy loss.
  * Differentiated parameters: Quantum circuit parameters $\boldsymbol{\theta}$, classical head weights $\mathbf{W}$, classical head bias $\mathbf{b}$.

### Strict Quantum/Classical Gradient Separation
Quantum circuit parameter gradients are **never** combined or averaged with classical linear head gradients. For multiclass Track B, three separate gradient vectors and statistics records are produced:
1. `quantum_gradient_stats` / `raw_quantum_gradient` ($\frac{\partial \mathcal{L}}{\partial \boldsymbol{\theta}}$)
2. `head_w_gradient_stats` / `raw_head_w_gradient` ($\frac{\partial \mathcal{L}}{\partial \mathbf{W}}$)
3. `head_b_gradient_stats` / `raw_head_b_gradient` ($\frac{\partial \mathcal{L}}{\partial \mathbf{b}}$)

---

## 3. PennyLane Autodiff Implementation

Gradients are computed using PennyLane's automatic differentiation engine:

```python
# Track A core calculation
params_pnp = pnp.array(params.copy(), requires_grad=True)
qnode = circuit.get_qnode()

def _cost(w):
    expval = qnode(w)
    return (1.0 - expval) / 2.0

grad_fn = qml.grad(_cost)
grad = grad_fn(params_pnp)
quantum_grad = np.asarray(grad, dtype=np.float64).flatten()
```

### Invariants:
1. **No parameter detachment:** Parameters remain attached to the PennyLane Autograd computational graph.
2. **Native parameter-shift compatibility:** The underlying QNode supports analytic parameter-shift differentiation on statevector devices.
3. **No finite differences for measurement:** Automatic differentiation is the sole measurement method; finite differences are reserved exclusively for optional diagnostic cross-validation.

---

## 4. Gradient Statistics & Mathematical Formulas

For each gradient vector $\mathbf{g} = (g_1, g_2, \dots, g_M)$, the following statistics are computed:

| Metric | Symbol / Formula | Description |
|---|---|---|
| **L2 Norm** | $\|\mathbf{g}\|_2 = \sqrt{\sum_{i=1}^M g_i^2}$ | Overall Euclidean gradient magnitude |
| **Mean** | $\bar{g} = \frac{1}{M} \sum_{i=1}^M g_i$ | Signed average gradient |
| **Mean Absolute** | $\langle |g| \rangle = \frac{1}{M} \sum_{i=1}^M |g_i|$ | Average absolute gradient magnitude |
| **Population Variance** | $\sigma^2 = \frac{1}{M} \sum_{i=1}^M (g_i - \bar{g})^2$ | Sample dispersion with `ddof=0` |
| **Population Std Dev** | $\sigma = \sqrt{\sigma^2}$ | Standard deviation with `ddof=0` |
| **Min / Max** | $\min(g_i), \max(g_i)$ | Extreme signed gradient values |
| **Max Absolute** | $\max(|g_i|)$ | Peak gradient component |
| **Near-Zero Count** | $\sum_{i=1}^M \mathbb{I}(|g_i| < \tau)$ | Count of gradients below threshold $\tau$ (default: $10^{-3}$) |
| **Near-Zero Fraction** | $\frac{\text{Near-Zero Count}}{M}$ | Fraction of parameters exhibiting near-zero gradients |
| **Non-Finite Count** | $\sum_{i=1}^M \mathbb{I}(\text{isnan}(g_i) \lor \text{isinf}(g_i))$ | Count of invalid numerical components |

### Population Variance Convention (`ddof=0`)
We explicitly employ population variance ($\text{ddof}=0$) because the gradient vector $\mathbf{g}$ represents the complete population of parameters in the model for that trial, not an incomplete sample drawn from a larger parameter vector.

### Handling Non-Finite and All-Zero Gradients
* **Non-finite values (NaN / Inf):** Counted in `n_non_finite`. They are **never** silently replaced with zero. The measurement is flagged `has_non_finite = True` and `is_valid = False`, with the top-level status marked `numerically_invalid`.
* **All-zero gradients:** If all finite components are exactly zero, valid zero statistics are returned with `all_zero = True` and `is_valid = True`.

---

## 5. Layer-Level Gradient Decomposition

For VQC circuits, parameters are structured in a 3D tensor:
$$\text{Shape} = (\text{depth}, n_\text{qubits}, n_\text{rotation\_gates})$$

The parameter layout is partitioned into $\text{depth}$ independent segments of size $n_\text{qubits} \times n_\text{rotation\_gates}$. For each layer $l \in \{0, \dots, \text{depth}-1\}$, `calculate_layer_gradient_statistics()` computes:
* Layer index $l$
* Parameter count per layer
* Layer L2 norm $\|\mathbf{g}^{(l)}\|_2$
* Layer mean $\bar{g}^{(l)}$ and mean absolute $\langle |g^{(l)}| \rangle$
* Layer population variance and standard deviation
* Layer near-zero fraction

This allows investigating whether gradients decay preferentially in early layers vs. later layers (a critical diagnostic for trainability in deep circuits).

---

## 6. Numerical Validation & Diagnostic Cross-Check

The module includes `validate_gradient_values()`, performing four checks:
1. **Shape match:** Gradient length matches $\text{depth} \times n_\text{qubits} \times n_\text{gates}$.
2. **Dtype verification:** Gradient values are 64-bit floating point (`np.float64`).
3. **Finiteness:** Zero occurrences of NaN or Inf.
4. **Finite-Difference Cross-Check (Optional Diagnostic):**
   $$\left(\frac{\partial C}{\partial \theta_i}\right)_\text{FD} \approx \frac{C(\boldsymbol{\theta} + \epsilon \mathbf{e}_i) - C(\boldsymbol{\theta} - \epsilon \mathbf{e}_i)}{2\epsilon}$$
   with default $\epsilon = 10^{-4}$.
   The relative error is bounded by:
   $$\max_i \frac{|g_{i,\text{autodiff}} - g_{i,\text{FD}}|}{|g_{i,\text{FD}}| + 10^{-8}} \le \text{tolerance} \quad (10^{-2})$$

---

## 7. Structured JSON Log Format

Every measurement produces a comprehensive `GradientMeasurementResult` that serializes cleanly via `.to_json()`:

```json
{
  "experiment_id": "a_2q_d1_linear_s42",
  "track": "architecture_only",
  "n_qubits": 2,
  "depth": 1,
  "entanglement": "linear",
  "rotation_gates": "RX+RY+RZ",
  "param_shape": [1, 2, 3],
  "n_quantum_params": 6,
  "init_seed": 42,
  "init_distribution": "uniform U(0, 2*pi)",
  "device_name": "default.qubit",
  "differentiation_method": "autodiff_pennylane",
  "objective_name": "track_a_cost = (1 - expval_PauliZ_0) / 2",
  "observable": "qml.expval(qml.PauliZ(0))",
  "differentiated_param_group": "quantum_circuit_weights",
  "quantum_gradient_stats": {
    "gradient_l2_norm": 0.44917454378772397,
    "gradient_mean": 0.08861298816812854,
    "gradient_mean_abs": 0.1585799787140784,
    "gradient_variance": 0.02581696515869408,
    "gradient_std": 0.16067658559570885,
    "gradient_min": -0.16911689255776957,
    "gradient_max": 0.2806295326792015,
    "gradient_max_abs": 0.2806295326792015,
    "n_parameters": 6,
    "n_finite": 6,
    "n_non_finite": 0,
    "near_zero_count": 0,
    "near_zero_fraction": 0.0,
    "near_zero_threshold": 0.001,
    "all_zero": false,
    "has_non_finite": false,
    "is_valid": true,
    "variance_convention": "population (ddof=0)"
  },
  "layer_gradient_stats": [
    {
      "layer_index": 0,
      "n_parameters": 6,
      "gradient_l2_norm": 0.44917454378772397,
      "gradient_mean": 0.08861298816812854,
      "gradient_mean_abs": 0.1585799787140784,
      "gradient_variance": 0.02581696515869408,
      "gradient_std": 0.16067658559570885,
      "near_zero_fraction": 0.0,
      "n_non_finite": 0,
      "has_non_finite": false
    }
  ],
  "validation_status": "passed",
  "circuit_construction_time_s": 0.002814,
  "gradient_calculation_time_s": 0.003921,
  "validation_time_s": 0.000105,
  "total_measurement_time_s": 0.006840,
  "status": "success",
  "pennylane_version": "0.45.1",
  "numpy_version": "2.5.5",
  "python_version": "3.13.1"
}
```

> [!NOTE]
> **Runtime Environment Provenance:**
> The above JSON payload reflects the active project environment runtime versions (`pennylane==0.45.1`, `numpy==2.5.5`, `python==3.13.1`). Historical benchmark trials executed and logged in earlier milestones recorded environment versions corresponding to those specific protocol runs; historical raw artifacts remain immutable per scientific auditing standards.

---

## 8. Timing Definitions

Execution times are recorded using high-precision `time.perf_counter()`:
* **Circuit Construction Time (`circuit_construction_time_s`):** Time to instantiate the PennyLane device and QNode and initialize the parameter tensor.
* **Gradient Calculation Time (`gradient_calculation_time_s`):** Dedicated autodiff forward-backward evaluation time.
* **Validation Time (`validation_time_s`):** Time spent running shape, finiteness, and finite-difference checks.
* **Total Measurement Time (`total_measurement_time_s`):** End-to-end duration of the measurement invocation.

Unrelated classical data preprocessing, train-test splitting, or model fitting are strictly excluded from the gradient timing metrics.

---

## 9. Scientific Limitations

1. **Statevector Simulator Only:** All measurements are obtained via analytic statevector simulation (`default.qubit` with `shots=None`) on classical CPU hardware. Shot noise and hardware decoherence are not modeled.
2. **Circuit Scope:** Validated on 2, 4, and 6 qubits, depths 1–4, and linear/circular entanglement.
3. **No Claim of Advantage:** These classical simulations do not imply quantum speedup or quantum advantage.
4. **Interpretation:** Vanishing gradient norms are evaluated strictly according to the Day 36 interpretation standard:
   > *"Observed gradient behaviour is consistent with a barren plateau under the tested architecture, initialization and objective."*
