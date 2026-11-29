# VQC Qubit-Scaling Trainability Experiment Report

**Project:** QML Benchmark Studio  
**Date:** 2026-11-29  
**Workspace:** `D:\QUANTUM_PROJECT\`  
**Configuration Reference:** [trainability_protocol.yaml](file:///D:/QUANTUM_PROJECT/configs/trainability_protocol.yaml)  
**Implementation Modules:**  
- [qubit_scaling.py](file:///D:/QUANTUM_PROJECT/backend/quantum/qubit_scaling.py)  
- [trainability_repeated_runs.py](file:///D:/QUANTUM_PROJECT/backend/quantum/trainability_repeated_runs.py)  
- [gradient_measurement.py](file:///D:/QUANTUM_PROJECT/backend/quantum/gradient_measurement.py)  
- [trainability_config.py](file:///D:/QUANTUM_PROJECT/backend/quantum/trainability_config.py)  
- [trainability_protocol.py](file:///D:/QUANTUM_PROJECT/backend/quantum/trainability_protocol.py)  

---

## 1. Executive Summary

This report documents the empirical execution and analysis of the **VQC Qubit-Scaling Trainability Experiment** (Day 39). Using the standardized Day 36 trainability protocol and Day 37–38 gradient measurement engines, we executed a controlled sweep across five system sizes ($n \in \{2, 4, 6, 8, 10\}$ qubits) with 30 independent random initializations per configuration (150 trials total).

### Core Scientific Findings:
1. **Exponential/Algebraic Concentration of Gradients:** As qubit count scaled from 2 to 10 at fixed circuit depth $L=2$, the mean gradient variance decayed monotonically from $0.0156$ down to $0.0032$, while the mean of mean absolute gradient elements decayed from $0.0793$ to $0.0151$.
2. **Proliferation of Vanishing Parameters:** The mean fraction of near-zero gradients ($|\partial C/\partial \theta_k| < 10^{-3}$) increased from $33.89\%$ at $n=2$ to $86.83\%$ at $n=10$.
3. **Causal Cone / Locality Effects:** Because the cost function measures a local observable on wire 0 ($\langle Z_0 \rangle$) and the ansatz uses linear nearest-neighbour entanglement with depth $L=2$, parameters on distant wires ($j \ge 3$) lie outside or on the boundary of the causal cone of wire 0, producing vanishing analytic gradients.
4. **Scientific Conclusion:** Under the tested architecture, parameter initialization ($\mathcal{U}[-\pi, \pi]$), and cost objective, the observed gradient behaviour is consistent with a barren plateau / gradient concentration phenomenon.

> [!IMPORTANT]
> **Scientific Requirement & Boundary:**  
> *"Observed gradient behaviour is consistent with a barren plateau under the tested architecture, initialization and objective."*  
> All experiments were conducted on a classical CPU statevector simulator (`default.qubit`). No quantum hardware was used, and no claims of quantum speedup, quantum advantage, or superior computational efficiency are made.

---

## 2. Experimental Setup and Protocol

The experiment adhered strictly to Track A (Architecture-Only Trainability) of the Day 36 trainability protocol.

| Dimension | Specification |
| :--- | :--- |
| **Qubit Counts ($n$)** | $2, 4, 6, 8, 10$ |
| **Circuit Depth ($L$)** | $2$ layers (fixed) |
| **Ansatz Layer Composition** | Trainable rotations (`RX`, `RY`, `RZ`) per wire + Linear CNOT entanglement |
| **Parameter Count Formula** | $P(n) = 3 \times n \times L = 6n$ ($12, 24, 36, 48, 60$ parameters) |
| **Initial Quantum State** | Computational ground state $|0\rangle^{\otimes n}$ (no data encoding) |
| **Observable & Cost Function** | Local Pauli-Z on wire 0: $C(\theta) = \frac{1 - \langle \psi(\theta) | Z_0 | \psi(\theta) \rangle}{2}$ |
| **Parameter Initialization** | Uniform random distribution: $\theta_k \sim \mathcal{U}[0, 2\pi]$ (equivalent modulo $2\pi$ to $\mathcal{U}[-\pi, \pi]$) |
| **Independent Initializations** | $N = 30$ per qubit configuration ($150$ total evaluations) |
| **Master Seed** | `42` (deterministic derivation per init: $\text{seed}_i = \text{hash}(\text{master\_seed}, n, L, i)$) |
| **Simulation Backend** | PennyLane `default.qubit` (classical CPU statevector) |
| **Differentiation Engine** | PennyLane Reverse-Mode Autodiff |
| **Near-Zero Threshold** | $\tau = 10^{-3}$ ($0.001$) |

---

## 3. Quantitative Results Summary

All 150 trials completed successfully with zero numerical errors, NaN, or infinite gradients.

| Qubits ($n$) | Params ($P$) | Mean $L_2$ Norm | Std $L_2$ Norm | Mean Abs Grad ($\mathbb{E}[\|\nabla C\|_1/P]$) | Mean Within-Vec Variance | Mean Near-Zero Fraction ($< 10^{-3}$) | Mean Time (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2** | 12 | 0.4365 | 0.1087 | 0.0793 | 0.01560 | 33.89% | 0.0068 |
| **4** | 24 | 0.4399 | 0.1276 | 0.0387 | 0.00832 | 67.36% | 0.0169 |
| **6** | 36 | 0.4368 | 0.1372 | 0.0259 | 0.00561 | 77.96% | 0.0224 |
| **8** | 48 | 0.4539 | 0.1192 | 0.0198 | 0.00450 | 83.54% | 0.0287 |
| **10** | 60 | 0.4252 | 0.1277 | 0.0151 | 0.00322 | 86.83% | 0.0464 |

### Per-Layer Gradient Distribution Insights

Inspecting the per-layer breakdowns in [aggregate_results.json](file:///D:/QUANTUM_PROJECT/reports/trainability/qubit_scaling/aggregate_results.json):
- In Layer 0, the mean $L_2$ norm remains between $0.37$ and $0.43$ across qubit counts, but this norm is concentrated in the small subset of parameters connected to wire 0 via the forward light-cone.
- In Layer 1 (the final layer before measurement), parameters on wires $j \ge 1$ produce zero or near-zero gradient with respect to $Z_0$ because linear CNOT gates after wire 0 rotation gates cannot propagate information backwards to $Z_0$.
- Consequently, as qubit count increases, an ever-larger fraction of parameters has zero influence on the objective function, driving the overall near-zero fraction from $33.9\%$ up to $86.8\%$.

---

## 4. Visualizations and Artifacts

Six analytical plots were generated and saved to `reports/trainability/qubit_scaling/`:

| Artifact | File Link | Description |
| :--- | :--- | :--- |
| **Gradient Variance vs Qubits** (Primary) | [gradient_variance_vs_qubits.png](file:///D:/QUANTUM_PROJECT/reports/trainability/qubit_scaling/gradient_variance_vs_qubits.png) | Logarithmic scaling of mean within-vector gradient variance with standard deviation error bars. |
| **Gradient L2 Norm vs Qubits** | [gradient_l2_norm_vs_qubits.png](file:///D:/QUANTUM_PROJECT/reports/trainability/qubit_scaling/gradient_l2_norm_vs_qubits.png) | Mean $\pm$ 1 std and median $L_2$ norm across system sizes. |
| **Gradient Norm Distributions** | [gradient_norm_distributions.png](file:///D:/QUANTUM_PROJECT/reports/trainability/qubit_scaling/gradient_norm_distributions.png) | Boxplots with jittered scatter overlay showing full initialization spread for each qubit count. |
| **Mean Absolute Gradient vs Qubits** | [mean_absolute_gradient_vs_qubits.png](file:///D:/QUANTUM_PROJECT/reports/trainability/qubit_scaling/mean_absolute_gradient_vs_qubits.png) | Monotonic decay of per-parameter average gradient magnitude $\frac{1}{P} \sum_k \|\partial C / \partial \theta_k\|$. |
| **Near-Zero Fraction vs Qubits** | [near_zero_fraction_vs_qubits.png](file:///D:/QUANTUM_PROJECT/reports/trainability/qubit_scaling/near_zero_fraction_vs_qubits.png) | Percentage of parameter gradients with absolute magnitude below threshold ($10^{-3}$). |
| **Calculation Time vs Qubits** | [gradient_calculation_time_vs_qubits.png](file:///D:/QUANTUM_PROJECT/reports/trainability/qubit_scaling/gradient_calculation_time_vs_qubits.png) | Classical autodiff execution time per trial on the statevector simulator. |

### Data Artifacts:
- [SCIENTIFIC_AUDIT.md](file:///D:/QUANTUM_PROJECT/reports/trainability/qubit_scaling/SCIENTIFIC_AUDIT.md): Comprehensive scientific validation audit, Heisenberg-picture causal cone derivation, and recalculated statistics.
- [causal_cone_audit_results.json](file:///D:/QUANTUM_PROJECT/reports/trainability/qubit_scaling/causal_cone_audit_results.json): Audit data comparing full-vector vs causally active parameters across all 5 qubit counts.
- [experiment_config.json](file:///D:/QUANTUM_PROJECT/reports/trainability/qubit_scaling/experiment_config.json): Exact configuration parameters, seed, and hardware metadata.
- [raw_initialization_results.json](file:///D:/QUANTUM_PROJECT/reports/trainability/qubit_scaling/raw_initialization_results.json): Full unrounded gradient vectors and statistics for all 150 trials.
- [aggregate_results.json](file:///D:/QUANTUM_PROJECT/reports/trainability/qubit_scaling/aggregate_results.json): Statistical aggregates, layer breakdowns, and distributional summaries.
- [reproducibility_metadata.json](file:///D:/QUANTUM_PROJECT/reports/trainability/qubit_scaling/reproducibility_metadata.json): PennyLane/NumPy/Python versions, platform, and hash seeds.
- [execution_summary.json](file:///D:/QUANTUM_PROJECT/reports/trainability/qubit_scaling/execution_summary.json): Top-level summary of trials, successes, and per-qubit runtime benchmarks.

---

## 5. Scientific Interpretation and Limitations

### 5.1 Causal Cones vs Haar-Random Scrambling
In literature (e.g., McClean et al., 2018; Cerezo et al., 2021), barren plateaus are typically proven for deep random circuits ($L \gg 1$) forming approximate 2-designs, where gradient variance concentrates exponentially as $\mathcal{O}(2^{-n})$. 
In this shallow circuit experiment ($L=2$):
1. The ansatz does not form a 2-design across all qubits.
2. Instead, the rapid drop in average parameter gradient and variance is primarily driven by **operator locality and causal cone boundaries**: a local observable on wire 0 only depends on parameters within its reverse causal cone. With linear entanglement and $L=2$, gates on distant wires ($j \ge 3$) cannot affect the expectation value of $Z_0$.
3. When averaging across all circuit parameters ($P = 6n$), the parameters outside the causal cone contribute zero gradient, mathematically compressing the mean absolute gradient and variance as $\mathcal{O}(1/n)$ or faster.

### 5.2 Scientific Limitations
- **Classical Simulation Only:** All results were derived using PennyLane's `default.qubit` statevector simulator on classical CPU hardware. Physical quantum hardware was not utilized.
- **Fixed Depth & Entanglement:** Measurements reflect exclusively depth $L=2$ and linear entanglement; deeper circuits or circular/all-to-all entanglement may exhibit stronger global entanglement scrambling.
- **No Quantum Advantage Claim:** These gradient scaling measurements characterize the trainability properties of variational quantum circuits; they do not establish or imply quantum speedup, quantum advantage, or superior algorithmic efficiency over classical machine learning.
