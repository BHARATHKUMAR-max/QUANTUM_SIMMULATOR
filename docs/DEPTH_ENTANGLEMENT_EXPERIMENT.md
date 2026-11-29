# VQC Depth and Entanglement Trainability Experiment Report

**Project:** QML Benchmark Studio  
**Date:** 2026-11-29  
**Workspace:** `D:\QUANTUM_PROJECT\`  
**Target:** Day 40 — Circuit Depth and Entanglement Architecture Experiments  
**Implementation Module:** [backend/quantum/depth_entanglement.py](file:///D:/QUANTUM_PROJECT/backend/quantum/depth_entanglement.py)  
**Configuration Reference:** [trainability_protocol.yaml](file:///D:/QUANTUM_PROJECT/configs/trainability_protocol.yaml)  

---

## 1. Executive Summary

This report documents the empirical execution and theoretical analysis of the **VQC Depth and Entanglement Trainability Experiment** (Day 40). We evaluated 8 distinct circuit architectures across depths $D \in \{1, 2, 3, 4\}$ and entanglement topologies (`linear` vs `circular`) on an $n=6$ qubit system, executing $N = 30$ independent random initializations per configuration (240 trials total).

### Core Findings:
1. **Entanglement Topology Radically Governs Causal-Cone Expansion:**  
   - In **linear entanglement**, the backward causal cone of local observable $Z_0$ expands slowly by at most one wire per layer. At Depth 1, only 2 of 18 parameters (11.1%) are active; at Depth 4, only 29 of 72 parameters (40.3%) can influence $Z_0$.
   - In **circular entanglement**, the feedback gate $\text{CNOT}(5 \to 0)$ wraps around the entire 6-qubit register in a single entangling step. Active parameter coverage increases dramatically from $55.6\%$ at Depth 1 to $88.9\%$ at Depth 4 (64 of 72 parameters active).
2. **Circular Entanglement Induces Faster Gradient Concentration:**  
   - Across active parameters, circular entanglement exhibits substantially smaller gradient variance ($\approx 0.0018 - 0.0031$) at depths 2–4 compared to linear entanglement ($\approx 0.0116 - 0.0361$).
   - The feedback CNOT in circular entanglement entangles all 6 wires into global multi-qubit operators, accelerating Hilbert space scrambling and concentrating gradients more rapidly than open-boundary linear CNOT chains.
3. **Parity Suppression at Circular Depth 1:**  
   At Depth 1 circular, the backward-propagated operator is a 5-qubit Pauli string ($I_0 \otimes Z_1 \otimes Z_2 \otimes Z_3 \otimes Z_4 \otimes Z_5$). Single-qubit rotations acting on $|000000\rangle$ yield near-zero expectation perturbations, causing a sharp drop in $L_2$ norm ($0.025$) and variance ($0.00018$).
4. **Execution Safety and Telemetry:**  
   All 240 trials completed with a 100% success rate and zero budget overruns in $9.35$ seconds total runtime.

> [!IMPORTANT]
> **Scientific Requirement & Boundary:**  
> *"Observed gradient behaviour is consistent with a barren plateau under the tested architecture, initialization and objective."*  
> All experiments were executed on classical CPU statevector simulation (`default.qubit`). No quantum hardware was used, and no claims of quantum advantage or speedup are made.

---

## 2. Experimental Setup and Matrix

The experiment adhered to Track A (Architecture-Only Trainability) of the Day 36 trainability protocol.

| Dimension | Specification |
| :--- | :--- |
| **System Size ($n$)** | $6$ qubits (fixed) |
| **Circuit Depths ($D$)** | $1, 2, 3, 4$ |
| **Entanglement Patterns** | `linear` and `circular` (8 configurations total) |
| **Trainable Rotation Gates** | `RX+RY+RZ` per wire per layer |
| **Parameter Count Formula** | $P(D) = 3 \times n \times D = 18 \times D$ ($18, 36, 54, 72$ parameters) |
| **Initial Quantum State** | Computational zero state $|000000\rangle$ (no data encoding) |
| **Observable & Cost Function** | Local Pauli-Z on wire 0: $C(\theta) = \frac{1 - \langle Z_0 \rangle}{2}$ |
| **Initialization Distribution** | Uniform random distribution: $\theta_k \sim \mathcal{U}[0, 2\pi]$ |
| **Independent Initializations** | $N = 30$ per configuration ($240$ trials total) |
| **Master Seed** | `42` (paired seeds derived via `SeedSequence(42).spawn(30)`) |
| **Simulator & Differentiation** | PennyLane `default.qubit` (reverse-mode autodiff, `qml.grad`) |
| **Execution Budgets** | Max $600$s per configuration, max $3600$s total experiment |
| **Execution Order** | Linear D1 $\to$ Linear D2 $\to$ Linear D3 $\to$ Linear D4 $\to$ Circular D1 $\to$ Circular D2 $\to$ Circular D3 $\to$ Circular D4 |

---

## 3. Causal Cone and Structural Zero Analysis

### 3.1 Mathematical Derivation

Let $O = Z_0 \otimes I_1 \otimes \dots \otimes I_5$ be the observable on wire 0.

#### Linear Entanglement:
- **Forward entanglers:** $\text{CNOT}(0 \to 1), \text{CNOT}(1 \to 2), \text{CNOT}(2 \to 3), \text{CNOT}(3 \to 4), \text{CNOT}(4 \to 5)$.
- In Layer $D-1$ (final layer), wire 0 is only a control for $\text{CNOT}(0 \to 1)$. Since $\text{CNOT}^\dagger (Z_0 \otimes I) \text{CNOT} = Z_0 \otimes I$, wire 0 remains uncoupled from wire 1 in the final layer. On wire 0, $R_Z$ commutes with $Z_0$, leaving only $RX$ and $RY$ active (**2 active parameters**).
- For each preceding layer $l < D-1$, the backward adjoint propagation allows $X$ operators to propagate at most one additional wire to the right:
  $$\text{Active Wires in Layer } l: \quad q \le \min(D - 1 - l, 5)$$
- **Analytical Active Parameter Counts:**
  - Depth 1: 2 active, 16 structural zeros ($11.1\%$ active)
  - Depth 2: $6 + 2 = 8$ active, 28 structural zeros ($22.2\%$ active)
  - Depth 3: $9 + 6 + 2 = 17$ active, 37 structural zeros ($31.5\%$ active)
  - Depth 4: $12 + 9 + 6 + 2 = 29$ active, 43 structural zeros ($40.3\%$ active)

#### Circular Entanglement:
- **Forward entanglers:** Linear CNOTs plus $\text{CNOT}(5 \to 0)$.
- In the final layer, wire 0 is the **target** of $\text{CNOT}(5 \to 0)$. Under conjugation:
  $$\text{CNOT}_{5 \to 0}^\dagger (I_5 \otimes Z_0) \text{CNOT}_{5 \to 0} = Z_5 \otimes Z_0$$
  Back-propagating through all linear CNOTs produces the 5-qubit correlated operator $I_0 \otimes Z_1 \otimes Z_2 \otimes Z_3 \otimes Z_4 \otimes Z_5$.
  - Wire 0 operator is $I_0$ ($3$ structural zeros).
  - Wires 1–5 have $Z_q$, so $RZ$ commutes with $Z_q$ ($5$ structural zeros).
  - Only $RX, RY$ on wires 1–5 are active ($5 \times 2 = \mathbf{10}$ active, $\mathbf{8}$ structural zeros).
- In all earlier layers ($l < D-1$), single-qubit rotations mix $X, Y, Z$ operators, entangling all 6 wires. Thus, **all 18 parameters are active** in every layer before the final layer.
- **Analytical Active Parameter Counts:**
  - Depth 1: 10 active, 8 structural zeros ($55.6\%$ active)
  - Depth 2: $18 + 10 = 28$ active, 8 structural zeros ($77.8\%$ active)
  - Depth 3: $18 + 18 + 10 = 46$ active, 8 structural zeros ($85.2\%$ active)
  - Depth 4: $18 + 18 + 18 + 10 = 64$ active, 8 structural zeros ($88.9\%$ active)

---

## 4. Quantitative Results Table

All 240 trials completed successfully with zero numerical errors, budget overflows, or NaN values.

| Config ID | Topology | Depth ($D$) | Total Params | Active Params | Struct Zeros | Full Mean L2 | Active Mean L2 | Full Var ($\mathbb{E}[\text{Var}(g)]$) | Active Var ($\mathbb{E}[\text{Var}(g_{\text{act}})]$) | Var Across Inits (Active) | Full Near-Zero % | Active Near-Zero % | Runtime (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `linear_depth_1` | Linear | 1 | 18 | 2 | 16 | 0.3577 | 0.3577 | 0.00725 | **0.03607** | 0.06991 | 88.89% | 0.00% | 0.53 |
| `linear_depth_2` | Linear | 2 | 36 | 8 | 28 | 0.4368 | 0.4368 | 0.00561 | **0.02213** | 0.02536 | 77.96% | 0.83% | 0.87 |
| `linear_depth_3` | Linear | 3 | 54 | 17 | 37 | 0.5678 | 0.5678 | 0.00618 | **0.01873** | 0.02024 | 69.20% | 2.16% | 1.31 |
| `linear_depth_4` | Linear | 4 | 72 | 29 | 43 | 0.5779 | 0.5779 | 0.00477 | **0.01160** | 0.01176 | 60.88% | 2.87% | 1.67 |
| `circular_depth_1` | Circular | 1 | 18 | 10 | 8 | 0.0253 | 0.0253 | 0.00011 | **0.00019** | 0.00022 | 71.48% | 48.67% | 0.48 |
| `circular_depth_2` | Circular | 2 | 36 | 28 | 8 | 0.2757 | 0.2757 | 0.00239 | **0.00306** | 0.00314 | 27.78% | 7.14% | 1.02 |
| `circular_depth_3` | Circular | 3 | 54 | 46 | 8 | 0.2856 | 0.2856 | 0.00159 | **0.00186** | 0.00184 | 17.59% | 3.26% | 1.46 |
| `circular_depth_4` | Circular | 4 | 72 | 64 | 8 | 0.3634 | 0.3634 | 0.00184 | **0.00207** | 0.00213 | 13.06% | 2.19% | 2.02 |

---

## 5. Visualizations and Artifacts

Seven analytical figures were generated in [reports/trainability/depth_entanglement/](file:///D:/QUANTUM_PROJECT/reports/trainability/depth_entanglement/):

| Figure | Link | Description |
| :--- | :--- | :--- |
| **Gradient Variance vs Depth** | [gradient_variance_vs_depth.png](file:///D:/QUANTUM_PROJECT/reports/trainability/depth_entanglement/gradient_variance_vs_depth.png) | Log-scale comparison of mean gradient variance across depths for linear vs circular, full vs active. |
| **Gradient L2 Norm vs Depth** | [gradient_l2_norm_vs_depth.png](file:///D:/QUANTUM_PROJECT/reports/trainability/depth_entanglement/gradient_l2_norm_vs_depth.png) | Mean $\pm 1\sigma$ gradient norm comparison between topologies. |
| **Gradient Norm Distributions** | [gradient_norm_distributions.png](file:///D:/QUANTUM_PROJECT/reports/trainability/depth_entanglement/gradient_norm_distributions.png) | Boxplots with jittered points for all 30 initializations across all 8 configurations. |
| **Mean Absolute Gradient vs Depth** | [mean_absolute_gradient_vs_depth.png](file:///D:/QUANTUM_PROJECT/reports/trainability/depth_entanglement/mean_absolute_gradient_vs_depth.png) | Per-parameter average gradient magnitude across depths. |
| **Near-Zero Gradient Fraction** | [near_zero_gradient_fraction.png](file:///D:/QUANTUM_PROJECT/reports/trainability/depth_entanglement/near_zero_gradient_fraction.png) | Percentage of gradients with $|\partial C/\partial \theta| < 10^{-3}$ across depths. |
| **Active Parameter Fraction** | [active_parameter_fraction.png](file:///D:/QUANTUM_PROJECT/reports/trainability/depth_entanglement/active_parameter_fraction.png) | Reverse causal cone parameter coverage percentage for linear vs circular entanglement. |
| **Gradient Runtime vs Depth** | [gradient_runtime_vs_depth.png](file:///D:/QUANTUM_PROJECT/reports/trainability/depth_entanglement/gradient_runtime_vs_depth.png) | Autodiff calculation time per trial on `default.qubit` CPU statevector. |

### Data Artifacts:
- [experiment_config.json](file:///D:/QUANTUM_PROJECT/reports/trainability/depth_entanglement/experiment_config.json): Experiment matrix, seeds, and hardware metadata.
- [raw_initialization_results.json](file:///D:/QUANTUM_PROJECT/reports/trainability/depth_entanglement/raw_initialization_results.json): All 240 trials with unrounded gradient vectors.
- [aggregate_results.json](file:///D:/QUANTUM_PROJECT/reports/trainability/depth_entanglement/aggregate_results.json): Aggregate statistics and layer-by-layer metrics.
- [causal_cone_results.json](file:///D:/QUANTUM_PROJECT/reports/trainability/depth_entanglement/causal_cone_results.json): Full vs active comparison metrics for all 8 configurations.
- [reproducibility_metadata.json](file:///D:/QUANTUM_PROJECT/reports/trainability/depth_entanglement/reproducibility_metadata.json): System environment, seeds, gate orders, and git provenance.
- [execution_summary.json](file:///D:/QUANTUM_PROJECT/reports/trainability/depth_entanglement/execution_summary.json): High-level trial counts and telemetry.

---

## 6. Scientific Interpretation & Answers to Core Questions

### Q1: Does increasing depth increase the active causal cone?
**Yes.** In linear entanglement, active parameters grow from 2 at $D=1$ to 8 ($D=2$), 17 ($D=3$), and 29 ($D=4$). In circular entanglement, active parameters expand from 10 at $D=1$ to 28 ($D=2$), 46 ($D=3$), and 64 ($D=4$).

### Q2: Does circular entanglement produce a different active parameter fraction from linear?
**Yes, significantly higher.** Circular entanglement connects wire 5 back to wire 0 via $\text{CNOT}(5 \to 0)$, wrapping the entire register in a single layer. Consequently, circular entanglement achieves active parameter fractions of $55.6\% - 88.9\%$, whereas linear entanglement reaches only $11.1\% - 40.3\%$.

### Q3: Does active-only gradient variance change with depth?
**Yes.**  
- In **linear entanglement**, active variance decreases gradually from $0.0361$ at $D=1$ down to $0.0116$ at $D=4$ as more qubits are coupled into the light cone.
- In **circular entanglement**, active variance drops to $0.0031$ at $D=2$ and stabilizes at $\approx 0.0019 - 0.0021$ at depths 3–4. Circular topology scrambles parameter information across the register nearly an order of magnitude faster than linear topology.

### Q4: Does full-vector gradient variance differ from active-only variance?
**Yes.** In linear architectures, full-vector variance is diluted by structural zeros (e.g. at $D=1$, full variance is $0.00725$ while active variance is $0.03607$, a 5x distortion). In circular architectures at depths 2–4, where $78\%-89\%$ of parameters are active, the gap between full and active variance narrows significantly.

### Q5: Are gradient norms stable or do they change with depth?
- In **linear entanglement**, the $L_2$ norm increases with depth ($0.358 \to 0.437 \to 0.568 \to 0.578$) because the number of active parameters contributing non-zero gradient elements grows from 2 to 29.
- In **circular entanglement**, the $L_2$ norm rises from $0.025$ at $D=1$ to $\approx 0.28 - 0.36$ at depths 2–4.

### Q6: Are near-zero gradients primarily structural or initialization-dependent?
**Primarily structural in linear entanglement.** For linear configurations, the full near-zero fractions ($88.9\%, 78.0\%, 69.2\%, 60.9\%$) correspond directly to the structural zero fractions ($88.9\%, 77.8\%, 68.5\%, 59.7\%$), while causally active near-zero fractions remain below $2.9\%$. In circular $D=1$, near-zero gradients are physically induced by 5-qubit correlated parity suppression on $|000000\rangle$.

### Q7: Which architecture has the largest gradient variance?
**Linear Depth 1 has the largest active gradient variance ($0.03607$).** Linear architectures consistently maintain higher gradient variance than circular architectures because open boundaries restrict multi-qubit entanglement propagation.

### Q8: Which configurations have the highest computational cost?
**Circular Depth 4 had the highest computational cost ($2.02$ seconds for 30 trials), followed by Linear Depth 4 ($1.67$ seconds).** Simulator runtime scales linearly with circuit depth.

### Q9: Did any configuration exceed the runtime budget?
**No.** All 8 configurations completed within $0.48 - 2.02$ seconds, vastly below the 600-second per-configuration threshold and 3600-second total experiment budget.

---

## 7. Scientific Limitations
- **Classical Simulator Only:** Executed on PennyLane `default.qubit` CPU statevector simulator.
- **Fixed System Size:** System size was held constant at $n=6$ qubits; depth sweeps across variable qubit counts may reveal distinct transition points.
- **No Quantum Advantage Claim:** These gradient scaling measurements evaluate the geometric properties of variational parameter landscapes and do not demonstrate quantum superiority or speedup over classical machine learning.
