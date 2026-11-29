# Scientific Validation Audit: VQC Qubit-Scaling Trainability Experiment

**Project:** QML Benchmark Studio  
**Date:** 2026-11-29  
**Workspace:** `D:\QUANTUM_PROJECT\`  
**Target:** Day 39 Qubit-Scaling Experiment Artifacts & Documentation  
**Audit Dataset:** [raw_initialization_results.json](file:///D:/QUANTUM_PROJECT/reports/trainability/qubit_scaling/raw_initialization_results.json) (150 trials)  
**Audit Quantitative Companion:** [causal_cone_audit_results.json](file:///D:/QUANTUM_PROJECT/reports/trainability/qubit_scaling/causal_cone_audit_results.json)  

---

## 1. Executive Summary of Audit Findings

A rigorous mathematical and empirical audit was conducted on the completed Day 39 VQC Qubit-Scaling Trainability Experiment ($n \in \{2, 4, 6, 8, 10\}$ qubits, depth $L=2$, linear CNOT entanglement, local Pauli-$Z_0$ observable).

### Core Audit Discoveries:
1. **The Observed Gradient Decay is Structural, Not an Exponential Barren Plateau:**  
   Across all 150 trials, exactly **8 parameters** can influence the observable $\langle Z_0 \rangle$. The remaining $P(n) - 8$ parameters ($4$ at $n=2$, $16$ at $n=4$, $28$ at $n=6$, $40$ at $n=8$, $52$ at $n=10$) are **identically zero** ($\approx 10^{-17}$ floating-point precision) due to the strict reverse causal cone of the circuit.
2. **Causally Active Variance is Flat Across Qubit Counts:**  
   When gradient statistics are evaluated strictly over the 8 causally active parameters, the mean gradient variance is **completely invariant** to qubit count:
   - $n=2$: $0.02249$
   - $n=4$: $0.02254$
   - $n=6$: $0.02213$
   - $n=8$: $0.02453$
   - $n=10$: $0.02141$  
   Similarly, the mean absolute gradient of active parameters is flat at $\approx 0.116 \pm 0.002$.
3. **The Near-Zero Gradient Fraction is Almost Entirely Structural:**  
   The measured near-zero fractions ($33.89\%, 67.36\%, 77.96\%, 83.54\%, 86.83\%$) match the architectural fraction of structural zeros ($\frac{4}{12}=33.33\%, \frac{16}{24}=66.67\%, \frac{28}{36}=77.78\%, \frac{40}{48}=83.33\%, \frac{52}{60}=86.67\%$). Among causally relevant parameters, the near-zero fraction is only $0.8\% - 2.1\%$.
4. **Initialization Sampling Convention Verified:**  
   The codebase, configuration schemas, and saved raw data strictly sample from $\mathcal{U}[0, 2\pi]$ (not $\mathcal{U}[-\pi, \pi]$). While physically and mathematically equivalent modulo $2\pi$ for Pauli rotations, the documentation in `QUBIT_SCALING_EXPERIMENT.md` contained a typographical error stating $\mathcal{U}[-\pi, \pi]$.
5. **Telemetry Clarification:**  
   The recorded `device_executions: 150` reflects the count of reverse-mode autodiff evaluations (`qml.grad`), where each trial computes the full parameter gradient vector in a single adjoint pass on `default.qubit`, rather than 150 forward circuit executions or parameter-shift circuit evaluations (which would have required $2P + 1$ forward passes per trial, totaling 3,750 executions).

---

## 2. Causal Cone and Structural Zero Audit

### 2.1 Mathematical Heisenberg-Picture Analysis

In Track A, the ansatz consists of $L=2$ layers with single-qubit rotations followed by linear nearest-neighbour CNOT entanglers:
$$\text{For each layer } l \in \{0, 1\}: \quad \bigotimes_{q=0}^{n-1} R_Z(\theta_{l, q, 2}) R_Y(\theta_{l, q, 1}) R_X(\theta_{l, q, 0}), \quad \text{followed by} \quad \prod_{i=0}^{n-2} \text{CNOT}(i \to i+1)$$
The cost function measures the local Pauli operator on wire 0:
$$O = Z_0 \otimes I_1 \otimes \dots \otimes I_{n-1}$$

Under Heisenberg adjoint propagation $U^\dagger O U$:

#### Layer 1 (Final Layer):
1. **Entangling Block:**  
   The entanglers are $\text{CNOT}(0 \to 1), \text{CNOT}(1 \to 2), \dots, \text{CNOT}(n-2 \to n-1)$.  
   Wire 0 is only a **control** qubit. For any control $c$ and target $t$:
   $$\text{CNOT}_{c \to t}^\dagger (Z_c \otimes I_t) \text{CNOT}_{c \to t} = Z_c \otimes I_t$$
   Since wire 0 is never a target, and no other CNOT acts on wire 0, the operator after the entangling block in Layer 1 remains:
   $$O_{\text{after L1 CNOT}} = Z_0 \otimes I_1 \otimes \dots \otimes I_{n-1}$$
2. **Single-Qubit Rotations:**
   - **Wire 0:** The gate sequence before measurement is $R_Z(\theta) R_Y(\theta) R_X(\theta)$.  
     - For $R_Z$: $[R_Z(\theta), Z] = 0$. Because $R_Z$ commutes with $Z_0$, **the gradient $\frac{\partial \langle Z_0 \rangle}{\partial \theta_{1, 0, RZ}} \equiv 0$ is identically zero for all parameter values**.
     - For $R_X, R_Y$: These do not commute with $Z_0$, producing non-zero gradients (**2 active parameters**).
   - **Wires $1 \dots n-1$:** The Heisenberg operator has identity $I$ on all wires $q \ge 1$. For any unitary $U_q$, $U_q^\dagger I_q U_q = I_q$.  
     Therefore, **all parameters on wires $1 \dots n-1$ in Layer 1 have identically zero gradient** (**$3(n-1)$ structural zeros**).

#### Layer 0 (Input Layer):
1. **Pullback through Layer 1 Rotations:**  
   On wire 0, the single-qubit rotations in Layer 1 rotate $Z_0$ into an arbitrary single-qubit Pauli operator:
   $$A_0 = a X_0 + b Y_0 + c Z_0$$
   On all other wires $q \ge 1$, the operator is still identity $I_q$.
2. **Layer 0 Entangling Block:**  
   In the forward circuit, the entangling gates are applied in ascending order:
   $$\text{Forward:} \quad \text{CNOT}(0 \to 1) \longrightarrow \text{CNOT}(1 \to 2) \longrightarrow \dots \longrightarrow \text{CNOT}(n-2 \to n-1)$$
   In the reverse (Heisenberg) direction, gates are applied in reverse order:
   $$\text{Backward:} \quad \text{CNOT}(n-2 \to n-1)^\dagger \dots \longrightarrow \text{CNOT}(1 \to 2)^\dagger \longrightarrow \text{CNOT}(0 \to 1)^\dagger$$
   - Gates $\text{CNOT}(q \to q+1)^\dagger$ for $q \ge 1$ act on $I_q \otimes I_{q+1}$, leaving them invariant as $I \otimes I$.
   - The final gate $\text{CNOT}(0 \to 1)^\dagger$ transforms $A_0 \otimes I_1$:
     $$\text{CNOT}^\dagger (X_0 \otimes I_1) \text{CNOT} = X_0 \otimes X_1, \quad \text{CNOT}^\dagger (Y_0 \otimes I_1) \text{CNOT} = Y_0 \otimes X_1, \quad \text{CNOT}^\dagger (Z_0 \otimes I_1) \text{CNOT} = Z_0 \otimes I_1$$
   - Notice that while $X_1$ is generated on wire 1, **$\text{CNOT}(1 \to 2)^\dagger$ was already traversed earlier in the reverse sequence**. It cannot act on $X_1$.
   - Hence, no Pauli operator can ever propagate to wire 2 or beyond in depth $L=2$.
3. **Layer 0 Single-Qubit Rotations:**
   - **Wire 0:** Non-zero gradients on $RX, RY, RZ$ (**3 active parameters**).
   - **Wire 1:** Non-zero gradients on $RX, RY, RZ$ (**3 active parameters**).
   - **Wires $2 \dots n-1$:** Operator is $I$, producing identically zero gradients (**$3(n-2)$ structural zeros**).

### 2.2 Numerical Verification Across 150 Trials

Inspecting the maximum absolute gradient element across all 30 random initializations for each qubit count in [raw_initialization_results.json](file:///D:/QUANTUM_PROJECT/reports/trainability/qubit_scaling/raw_initialization_results.json):

| Qubit Count ($n$) | Total Params ($P$) | Layer 0 Active Params | Layer 1 Active Params | Total Active Params | Structural Zeros ($P - 8$) | Max Gradient on Inactive Params |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2** | 12 | 6 (W0: 3, W1: 3) | 2 (W0: RX, RY) | **8** | 4 | $< 1.1 \times 10^{-16}$ |
| **4** | 24 | 6 (W0: 3, W1: 3) | 2 (W0: RX, RY) | **8** | 16 | $< 1.1 \times 10^{-16}$ |
| **6** | 36 | 6 (W0: 3, W1: 3) | 2 (W0: RX, RY) | **8** | 28 | $< 1.2 \times 10^{-16}$ |
| **8** | 48 | 6 (W0: 3, W1: 3) | 2 (W0: RX, RY) | **8** | 40 | $< 1.1 \times 10^{-16}$ |
| **10** | 60 | 6 (W0: 3, W1: 3) | 2 (W0: RX, RY) | **8** | 52 | $< 1.7 \times 10^{-16}$ |

> [!IMPORTANT]
> For every system size from 2 to 10 qubits, **the exact same 8 parameters** are active. All other $P - 8$ parameters have gradient zero to machine precision, confirming the analytical causal-cone proof.

---

## 3. Recalculated Gradient Statistics Audit

We recalculated all gradient statistics from [raw_initialization_results.json](file:///D:/QUANTUM_PROJECT/reports/trainability/qubit_scaling/raw_initialization_results.json) in two distinct modes:
1. **Full Parameter Vector (Length $P = 6n$):** Standard evaluation across all circuit parameters.
2. **Causally Active Subvector (Length 8):** Evaluation restricted to the 8 parameters inside the causal cone.

### Comprehensive Comparison Table

| Metric | Evaluation Scope | $n=2$ | $n=4$ | $n=6$ | $n=8$ | $n=10$ | Scaling Trend |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mean $L_2$ Norm** | Full Vector | 0.4365 | 0.4399 | 0.4368 | 0.4539 | 0.4252 | Flat ($\approx 0.438$) |
| | Causally Active | 0.4365 | 0.4399 | 0.4368 | 0.4539 | 0.4252 | Identical to Full |
| **Mean Absolute Gradient** | Full Vector | 0.0793 | 0.0387 | 0.0259 | 0.0198 | 0.0151 | Decays as $\mathcal{O}(1/n)$ |
| | Causally Active | **0.1190** | **0.1161** | **0.1166** | **0.1189** | **0.1131** | **Completely Flat** |
| **Mean Within-Vec Variance** | Full Vector | 0.01560 | 0.00832 | 0.00561 | 0.00450 | 0.00322 | Decays as $\mathcal{O}(1/n)$ |
| | Causally Active | **0.02249** | **0.02254** | **0.02213** | **0.02453** | **0.02141** | **Completely Flat** |
| **Variance Across Inits** | Full Vector | 0.01695 | 0.00875 | 0.00563 | 0.00465 | 0.00328 | Decays as $\mathcal{O}(1/n)$ |
| | Causally Active | **0.02542** | **0.02624** | **0.02536** | **0.02793** | **0.02461** | **Completely Flat** |
| **Structural Zero Fraction** | Theoretical | 33.33% | 66.67% | 77.78% | 83.33% | 86.67% | Monotonic increase |
| **Near-Zero Fraction ($< 10^{-3}$)** | Full Vector | 33.89% | 67.36% | 77.96% | 83.54% | 86.83% | Matches structural zeros |
| | Causally Active | **0.83%** | **2.08%** | **0.83%** | **1.25%** | **1.25%** | **Virtually Zero** |

### Mathematical Mechanism of Full-Vector Variance Decay
Because the non-active parameters are strictly 0, the full parameter vector gradient mean is $\bar{g}_{\text{full}} \approx 0$.
The within-vector variance simplifies to:
$$\text{Var}(g_{\text{full}}) = \frac{1}{P} \sum_{k=1}^P g_k^2 = \frac{1}{6n} \sum_{k \in \text{active}} g_k^2 = \frac{\|g_{\text{active}}\|_2^2}{6n}$$
Since the causal cone ensures $\|g_{\text{active}}\|_2 \approx 0.438$ across all qubit sizes, the full variance is:
$$\text{Var}(g_{\text{full}}) \approx \frac{(0.438)^2}{6n} \approx \frac{0.192}{6n}$$
- $n=2$: $\frac{0.192}{12} \approx 0.0160$ (measured: $0.0156$)
- $n=4$: $\frac{0.192}{24} \approx 0.0080$ (measured: $0.0083$)
- $n=6$: $\frac{0.192}{36} \approx 0.0053$ (measured: $0.0056$)
- $n=8$: $\frac{0.192}{48} \approx 0.0040$ (measured: $0.0045$)
- $n=10$: $\frac{0.192}{60} \approx 0.0032$ (measured: $0.0032$)

**Conclusion:** The observed reduction in variance does **NOT** persist when restricted to causally active parameters. The apparent decay is an algebraic artifact of averaging a fixed 8-parameter active subspace over a linearly growing parameter dimension $P = 6n$.

---

## 4. Initialization Consistency Audit

### Issue Inspected:
`QUBIT_SCALING_EXPERIMENT.md` documented parameters as sampled from Uniform($-\pi, \pi$), whereas the task specification specified Uniform($0, 2\pi$).

### Verification of Codebase & Raw Artifacts:
1. `backend/quantum/trainability_protocol.py` line 228:
   `low: float = 0.0, high: float = float(2 * np.pi)`
2. `backend/quantum/trainability_config.py` line 138:
   `init_low: float = 0.0, init_high: float = float(2 * np.pi)`
3. `reports/trainability/qubit_scaling/experiment_config.json` line 11:
   `"initialization_distribution": "theta_i ~ Uniform(0, 2*pi)"`
4. `reports/trainability/qubit_scaling/reproducibility_metadata.json` line 18:
   `"initialization_distribution": "theta_i ~ Uniform(0, 2*pi)"`
5. Numerical inspection of trial parameter vectors across all 150 trials confirmed all parameter values satisfy $0.0 \le \theta_{l, q, g} < 2\pi$.

### Physical & Mathematical Equivalence:
For standard single-qubit rotation gates generated by Pauli matrices:
$$R_P(\theta + 2\pi) = \exp\left(-i \frac{\theta + 2\pi}{2} P\right) = \exp\left(-i \pi P\right) \exp\left(-i \frac{\theta}{2} P\right) = -I \cdot R_P(\theta)$$
Since the global phase $-1$ cancels out in density matrices $\rho = |\psi\rangle\langle\psi|$ and expectation values $\langle \psi | Z_0 | \psi \rangle$, the distribution $\mathcal{U}[0, 2\pi]$ is isomorphic to $\mathcal{U}[-\pi, \pi]$ over $\text{SU}(2)$.  
**Action Taken:** Documented this typographical mismatch; confirmed that the actual experiment correctly used $\mathcal{U}[0, 2\pi]$ with complete reproducibility.

---

## 5. Device Execution Telemetry Audit

### Issue Inspected:
The report records `device_executions: 150`. What does PennyLane actually count for this differentiation method?

### Telemetry Investigation:
1. **Differentiation Method:**  
   The experiment utilized PennyLane reverse-mode autodiff (`qml.grad` with `default.qubit`), which computes analytic gradients via statevector backpropagation on the classical CPU.
2. **Execution Count Semantics:**  
   In `backend/quantum/qubit_scaling.py`, `device_executions` counts the number of gradient evaluation calls:
   ```python
   device_execution_counter += rep_res.successful_initializations  # 5 configs x 30 inits = 150
   ```
3. **Contrast with Parameter-Shift Rule:**  
   On physical quantum hardware or shot-based simulators where reverse-mode autodiff is impossible, gradients must be evaluated via the parameter-shift rule:
   $$N_{\text{circuits}} = 2 \times P + 1$$
   Across the 150 trials of our sweep, parameter shift would have required:
   $$30 \times (2(12)+1) + 30 \times (2(24)+1) + 30 \times (2(36)+1) + 30 \times (2(48)+1) + 30 \times (2(60)+1) = 3,750 \text{ circuit executions}$$
4. **Semantics Clarification:**  
   The field name `device_executions` in this experiment denotes **150 adjoint autodiff gradient passes on `default.qubit`**, not 150 forward quantum circuit evaluations.

---

## 6. Explicit Scientific Answers to Core Questions

### Q1: Does the full-gradient variance decrease with qubit count?
**Yes.** The full-gradient variance decreases monotonically from $0.01560$ at $n=2$ down to $0.00322$ at $n=10$.

### Q2: Does the causally relevant gradient variance also decrease?
**No.** When calculated strictly across the 8 causally active parameters, the gradient variance is flat: $0.02249$ ($n=2$), $0.02254$ ($n=4$), $0.02213$ ($n=6$), $0.02453$ ($n=8$), and $0.02141$ ($n=10$). The mean absolute gradient of active parameters is likewise flat ($\approx 0.116 \pm 0.002$).

### Q3: Is the increasing near-zero fraction mostly structural?
**Yes, virtually 100% structural.** The measured near-zero gradient fractions ($33.89\%, 67.36\%, 77.96\%, 83.54\%, 86.83\%$) are explained almost entirely by the structural zero fractions ($33.33\%, 66.67\%, 77.78\%, 83.33\%, 86.67\%$). Among the 8 causally active parameters, only $0.8\% - 2.1\%$ of gradient values are below $10^{-3}$.

### Q4: Does the experiment provide evidence of a barren plateau, structural gradient sparsity, or both?
**The experiment provides direct evidence of structural gradient sparsity, and NO evidence of an exponential barren plateau.**  
An exponential barren plateau (as defined by McClean et al., 2018) requires the variance of causally active parameters to vanish exponentially as $\mathcal{O}(2^{-n})$ due to high entanglement forming a 2-design across the Hilbert space. In this shallow ansatz ($L=2$), entanglement does not scramble information across the register. The active parameters retain strong, non-vanishing gradients ($\mathbb{E}[|g|] \approx 0.116$). The overall variance reduction is purely an algebraic dilution resulting from appending structurally unentangled inactive qubits.

### Q5: What conclusions are justified by this shallow local-observable architecture?
1. **Ansatz Depth is Insufficient for Hilbert Space Scrambling:** $L=2$ with linear entanglement is far too shallow to create a global barren plateau.
2. **Local Observables Create Extreme Gradient Sparsity in Shallow Circuits:** With nearest-neighbour CNOTs, distant qubits ($q \ge 2$) have zero influence on wire 0. Adding qubits without increasing circuit depth simply adds uncoupled parameters.
3. **Barren Plateau Studies Require Deep Circuits or Global Entanglement:** To rigorously observe true barren plateaus, future experiments must sweep depth ($L \ge n$) and/or use global observables or all-to-all/circular entanglement where causal cones cover the full register.
4. **No Quantum Advantage:** This classical simulation characterizes the geometric trainability of VQC parameter spaces and does not imply or demonstrate any computational advantage over classical ML.
