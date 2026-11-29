# Comprehensive Research Report: VQC Trainability, Gradient Landscapes, and Causal Cone Dynamics

**Project:** QML Benchmark Studio  
**Workspace:** `D:\QUANTUM_PROJECT\`  
**Date:** 2026-11-29  
**Milestone:** Day 42 — Research Analysis and Scientific Interpretation  
**Authors:** Google DeepMind Assistant (Antigravity) & QML Benchmark Studio Core Team  
**Artifact Path:** `reports/trainability/TRAINABILITY_FINDINGS_REPORT.md`  

---

## Section 1 — Executive Summary

### 1.1 Research Objective
The overarching objective of the trainability research campaign (Days 36–41) was to establish a rigorous, empirically grounded methodology for measuring, auditing, and interpreting the gradient behaviour of parameterized Variational Quantum Classifiers (VQCs). Specifically, the investigation aimed to characterize how gradient magnitudes, parameter variances, and near-zero fractions behave as circuit dimensions scale along two primary axes:
1. **System width** (qubit count scaling from $n=2$ to $n=10$ at fixed depth).
2. **Circuit depth and entanglement topology** (depth scaling $D \in \{1, 2, 3, 4\}$ comparing Linear vs. Circular nearest-neighbour CNOT entanglers on $n=6$ qubits).

### 1.2 Experimental Scope & Execution
All experiments were executed on classical statevector simulation through PennyLane's `default.qubit` device using exact reverse-mode automatic differentiation (`qml.grad`). No quantum hardware or physical quantum processors were employed; all computational execution counts represent simulator adjoint sweeps rather than physical circuit shots. Across the campaign:
- **Day 39 (Qubit Scaling):** Evaluated 5 configurations ($n \in \{2, 4, 6, 8, 10\}$ qubits, depth $L=2$, linear entanglement, local Pauli-$Z_0$ observable), with 30 independent random initializations ($\mathcal{U}[0, 2\pi]$) per configuration, yielding **150 total trials** executed with 100% numerical validity in 3.76 seconds.
- **Day 40 (Depth & Entanglement):** Evaluated 8 configurations ($n=6$ qubits, depths $D \in \{1, 2, 3, 4\}$, Linear vs. Circular CNOT chains, local Pauli-$Z_0$ observable), with 30 independent random initializations per configuration, yielding **240 total trials** executed with 100% numerical validity in 9.35 seconds.
- **Total Campaign Volume:** 390 individual gradient vectors, comprising 18,360 individual parameter derivative evaluations.

### 1.3 Main Gradient Observations
1. **Qubit Scaling Invariance of the Active Cone:** In the Day 39 scaling sweep, full-vector gradient variance appears to decay from $0.0156$ ($n=2$) to $0.0032$ ($n=10$). However, mathematical and empirical audits revealed that this decay is an artifact of **structural zero dilution**: exactly 8 parameters can influence the local $Z_0$ observable at depth 2 regardless of total qubit count. When evaluated strictly over the 8 causally active parameters, the mean gradient variance is **completely invariant** to qubit count: $\approx 0.0226 \pm 0.0011$ across all $n \in \{2, 4, 6, 8, 10\}$, and the active mean absolute gradient is flat at $0.1167 \pm 0.0021$.
2. **Topological Entanglement Contrast:** In the Day 40 depth sweep, circular entanglement dramatically accelerated the spreading of the backward causal cone across the circuit wires. By Depth 2, circular entanglement activates 28 of 36 parameters (77.8%), compared to only 8 of 36 parameters (22.2%) for linear entanglement.
3. **Matched-Parameter Gradient Suppression:** When comparing the identical set of active parameter coordinates shared between Linear and Circular architectures, circular entanglement exhibits **$5.2\times$ to $10.3\times$ lower parameter variance across initializations**.
4. **Depth-1 Parity Suppression:** Circular entanglement at Depth 1 exhibited an anomalously small active gradient norm ($0.0253$) and active variance ($0.00019$). This was proven to stem from product-state expectation factorization across a multi-qubit Pauli parity operator ($I_0 \otimes Z_1 \dots Z_5$), rather than an exponential barren plateau.

### 1.4 Important Scientific Qualifications & Caveats
- **No Demonstration of an Exponential Barren Plateau:** The experiments observed structural parameter sparsity, operator factorization, and topology-dependent variance suppression. None of these observations constitute an empirical demonstration of an asymptotic exponential barren plateau ($\text{Var}(\partial L) \sim \mathcal{O}(2^{-n})$).
- **Architecture & Task Specificity:** All observations are conditioned on the hardware-efficient ansatz, unentangled input state $|0\rangle^{\otimes n}$, single-qubit measurement $Z_0$, and uniform random initialization $\mathcal{U}[0, 2\pi)$. They do not generalize to alternate ansatzes, global observables, or problem-tailored initializations.
- **Classical Simulation Context:** The results describe mathematical properties of statevectors and adjoint pullback operators; they do not reflect device noise, decoherence, or finite sampling shot noise.

### 1.5 Overall Conclusion
Observed gradient behaviour is architecture-, observable-, and initialization-dependent under the tested conditions. The experiments reveal structural gradient sparsity and topology-dependent gradient statistics, but do not establish a universal or asymptotic barren plateau.

---

## Section 2 — Research Questions

The research campaign addressed six fundamental questions:

### 1. How does gradient behaviour change with qubit count?
At fixed circuit depth ($L=2$) with linear nearest-neighbour entanglement and a local observable $Z_0$, increasing qubit count from $n=2$ to $n=10$ causes the full-vector gradient norm and variance to decrease systematically. However, this decrease is non-dynamical: the backward Heisenberg causal cone cannot expand beyond wire 1 in depth 2. As a result, the number of causally active parameters remains strictly fixed at 8, while inactive parameters grow as $3nL - 8$. The apparent scaling decay is entirely explained by structural dilution:
$$\text{Var}_{\text{full}} \approx \text{Var}_{\text{active}} \times \frac{8}{3nL}$$
When evaluated exclusively within the active causal cone, gradient magnitudes and variances exhibit no decay with system width.

### 2. How does gradient behaviour change with circuit depth?
As circuit depth increases from $D=1$ to $D=4$ at fixed width ($n=6$), the backward causal cone expands deeper into earlier layers and wider across adjacent wires. In linear entanglement, active parameters expand linearly with depth ($2 \to 8 \to 17 \to 29$), increasing the causal coverage of the circuit from 11.1% to 40.3%. In circular entanglement, the periodic boundary condition allows backward operator spreading to wrap around both ends, activating all wires by Depth 2 ($10 \to 28 \to 46 \to 64$), reaching 88.9% parameter coverage by Depth 4. Across depths 2–4, active parameter variance declines as operator spreading increases multi-qubit Pauli entanglement.

### 3. How does entanglement topology affect gradient statistics?
Entanglement topology fundamentally governs the geometry and speed of operator spreading. Linear entanglement restricts information propagation to a lightcone with velocity $v \le 1$ wire per layer. Circular entanglement introduces a periodic shortcut ($\text{CNOT}_{5 \to 0}$), creating multi-qubit correlated parity operators in fewer layers. For identical depths and identical parameter coordinates, circular entanglement produces significantly smaller gradient variances ($5.2\times$ to $10.3\times$ lower) than linear entanglement due to denser multi-qubit operator entanglement.

### 4. How much do random initializations influence observed gradients?
Across all 390 trials, random initializations produced substantial variance within any single configuration:
- In Day 39 ($n=6$, Linear $D=2$), individual trial L2 norms ranged from $0.187$ to $0.749$ (sample standard deviation $0.137$).
- In Day 40 ($n=6$, Linear $D=4$), individual trial L2 norms ranged from $0.344$ to $0.841$.
- Individual parameter gradients vary widely depending on whether single-qubit rotations align or commute with the backward-propagated Pauli string. A single random initialization is fundamentally unrepresentative of a quantum circuit's trainability; robust statistical conclusions require ensemble averaging across multiple random seeds.

### 5. How do causal-cone structure and structural-zero parameters affect gradient statistics?
Causal-cone geometry induces exact mathematical zeros in the gradient vector. Parameters located outside the observable's backward lightcone have derivative identically zero ($\le 10^{-16}$, limited only by floating-point precision) for *all* parameter values and all initializations. Conflating structural zeros with dynamical gradient suppression severely distorts trainability assessments. In shallow circuits, structural zeros dominate the gradient vector (up to 86.7% at $n=10$), making active-cone isolation essential.

### 6. What can and cannot be concluded about barren plateaus?
- **What CAN be concluded:** Hardware-efficient ansatzes with local observables exhibit strict causal cone boundaries in shallow regimes; circular entanglement spreads operators and suppresses gradient variance much more rapidly than linear entanglement; and apparent gradient decay across qubit counts in shallow circuits is predominantly structural dilution.
- **What CANNOT be concluded:** The data do not prove the existence, onset, or absence of an asymptotic exponential barren plateau. We cannot conclude that these circuits are untrainable, that barren plateaus have been proven on physical hardware, or that circular topology induces universal Haar scrambling.

---

## Section 3 — Experimental Methodology

### 3.1 Experimental Protocols

#### Day 39: Qubit-Scaling Protocol
- **Qubit Counts:** $n \in \{2, 4, 6, 8, 10\}$.
- **Ansatz Architecture:** Parameterized Variational Quantum Classifier (VQC) with fixed depth $L=2$.
- **Variational Rotations:** Layer-wise single-qubit rotation sequence $R_Z(\theta_2) R_Y(\theta_1) R_X(\theta_0)$ on every wire.
- **Entanglement Topology:** Linear nearest-neighbour CNOT chain applied in ascending index order:
  $$\prod_{q=0}^{n-2} \text{CNOT}(q \to q+1)$$
- **Measurement Observable:** Local Pauli-$Z$ on wire 0 ($O = Z_0 \otimes I_1 \dots \otimes I_{n-1}$).
- **Objective Function:** Normalized expectation loss:
  $$\mathcal{L}(\boldsymbol{\theta}) = \frac{1 - \langle Z_0 \rangle_{\boldsymbol{\theta}}}{2} \in [0, 1]$$
- **Input State:** Unentangled ground state $|0\rangle^{\otimes n}$.
- **Parameter Initialization:** Independent uniform random angles $\theta \sim \mathcal{U}[0, 2\pi)$.
- **Replication:** 30 independent random initializations per qubit count, generated from deterministic Master Seed 42 using NumPy `SeedSequence`.
- **Total Executions:** 150 trials.

#### Day 40: Depth and Entanglement Protocol
- **Qubit Count:** Fixed at $n=6$.
- **Circuit Depths:** $D \in \{1, 2, 3, 4\}$ layers.
- **Entanglement Topologies:**
  1. *Linear:* Nearest-neighbour CNOT chain $\text{CNOT}(0 \to 1), \text{CNOT}(1 \to 2), \dots, \text{CNOT}(4 \to 5)$ (5 entangling gates per layer).
  2. *Circular:* Linear chain plus periodic boundary closure $\text{CNOT}(5 \to 0)$ (6 entangling gates per layer).
- **Variational Rotations, Observable, Cost & Input:** Identical to Day 39 protocol.
- **Replication:** 30 independent random initializations per configuration (8 configurations total), using paired random seeds across topologies.
- **Total Executions:** 240 trials.

### 3.2 Computational Implementation & Differentiation
- **Simulation Engine:** PennyLane `default.qubit` statevector simulator running in Python 3.13.
- **Differentiation Method:** Reverse-mode automatic differentiation (`qml.grad`), computing exact analytical gradients via backpropagation through statevector matrix multiplications.
- **Execution Accounting:** Each trial executes exactly one adjoint gradient pass on the simulator (`device_executions: 1`). Parameter-shift differentiation (which would require $2P + 1$ forward passes, or 3,750 forward evaluations for Day 39 and 12,000 for Day 40) was intentionally avoided to optimize classical simulation efficiency while preserving floating-point precision.

### 3.3 Statistical & Mathematical Metrics

To avoid methodological errors, gradient statistics are strictly partitioned into distinct mathematical definitions:

1. **Gradient L2 Norm:** Euclidean length of the parameter gradient vector:
   $$\|\nabla \mathcal{L}\|_2 = \sqrt{\sum_{p=1}^P \left(\frac{\partial \mathcal{L}}{\partial \theta_p}\right)^2}$$
   Because structural zeros contribute zero to the sum of squares, $\|\nabla \mathcal{L}_{\text{full}}\|_2 \equiv \|\nabla \mathcal{L}_{\text{active}}\|_2$.

2. **Within-Vector Variance:** The sample variance evaluated across parameters within a single initialization trial $s$:
   $$\text{Var}_{\text{within}}^{(s)} = \frac{1}{P - 1} \sum_{p=1}^P \left( g_p^{(s)} - \bar{g}^{(s)} \right)^2$$
   This measures parameter gradient non-uniformity across circuit coordinates.

3. **Across-Initialization Sample Variance:** The sample variance evaluated across independent random seeds $s \in \{1, \dots, N\}$ for a fixed parameter coordinate $p$, averaged over all parameters:
   $$\text{Var}_{\text{across}}(p) = \frac{1}{N - 1} \sum_{s=1}^N \left( g_p^{(s)} - \bar{g}_p \right)^2, \quad \overline{\text{Var}}_{\text{across}} = \frac{1}{P} \sum_{p=1}^P \text{Var}_{\text{across}}(p)$$
   This is the standard theoretical quantity evaluated in barren plateau theorems.

4. **Mean Absolute Gradient:** Arithmetic mean of absolute parameter derivatives:
   $$\overline{|g|} = \frac{1}{P} \sum_{p=1}^P |g_p|$$

5. **Near-Zero Gradient Fraction:** Fraction of parameter coordinates in a trial with $|g_p| < 10^{-3}$:
   $$\phi_{\text{near-zero}} = \frac{1}{P} \sum_{p=1}^P \mathbb{I}(|g_p| < 10^{-3})$$

6. **Active vs. Structural-Zero Separation:** Parameters are partitioned into causally active ($\mathcal{A}$) and structural zeros ($\mathcal{Z}$) via Heisenberg operator pullback. Active metrics are computed using $P_{\text{active}} = |\mathcal{A}|$ in the denominator.

---

## Section 4 — Day 39: Qubit-Scaling Findings

### 4.1 Empirical Results Summary

The empirical measurements obtained from all 150 trials across $n \in \{2, 4, 6, 8, 10\}$ qubits are summarized in Table 4.1:

**Table 4.1: Day 39 Qubit-Scaling Empirical Results (Fixed Depth $L=2$, Linear Entanglement, $N=30$ seeds each)**

| Qubits ($n$) | Total Params ($P$) | Active Params ($P_{\text{act}}$) | Struct. Zeros ($P_{\text{sz}}$) | Full-Vector Within Var | Full-Vector Across Var | Active-Only Within Var | Active-Only Across Var | Active Mean \|∇\| | Gradient L2 Norm | Struct. Zero Frac. |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2** | 12 | 8 | 4 | $0.015603$ | $0.016945$ | $0.022487$ | $0.025418$ | $0.119007$ | $0.436456$ | $33.33\%$ |
| **4** | 24 | 8 | 16 | $0.008318$ | $0.008747$ | $0.022540$ | $0.026241$ | $0.116063$ | $0.439941$ | $66.67\%$ |
| **6** | 36 | 8 | 28 | $0.005609$ | $0.005635$ | $0.022134$ | $0.025355$ | $0.116565$ | $0.436831$ | $77.78\%$ |
| **8** | 48 | 8 | 40 | $0.004497$ | $0.004655$ | $0.024527$ | $0.027928$ | $0.118887$ | $0.453911$ | $83.33\%$ |
| **10** | 60 | 8 | 52 | $0.003220$ | $0.003282$ | $0.021412$ | $0.024614$ | $0.113133$ | $0.425215$ | $86.67\%$ |

### 4.2 Causal Cone Analysis & Structural Zeros

To understand why the full-vector variance decays while the active variance is constant, consider the Heisenberg adjoint pullback of the observable $O = Z_0 \otimes I_1 \dots \otimes I_{n-1}$:

1. **Layer 1 (Readout Layer):**
   - The entangling block is $\prod_{q=0}^{n-2} \text{CNOT}(q \to q+1)$. Wire 0 acts only as a control. For control $c$ and target $t$, $\text{CNOT}^\dagger (Z_c \otimes I_t) \text{CNOT} = Z_c \otimes I_t$. Thus, the CNOT block leaves $Z_0$ unchanged.
   - On wire 0, the single-qubit rotations are $R_Z(\theta_2) R_Y(\theta_1) R_X(\theta_0)$. Because $[R_Z, Z] = 0$, the parameter $\theta_2$ on wire 0 commutes with the observable, producing an identically zero gradient for all states.
   - Gates $RX, RY$ on wire 0 do not commute with $Z_0$, giving **2 active parameters**.
   - On wires $1 \dots n-1$, the observable is identity $I$. Single-qubit rotations satisfy $U^\dagger I U = I$, producing zero gradient (**$3(n-1)$ structural zeros**).

2. **Layer 0 (Input Layer):**
   - Single-qubit rotations on wire 0 in Layer 1 rotate $Z_0$ into a linear combination $A_0 = a X_0 + b Y_0 + c Z_0$.
   - Pulling back through the Layer 0 CNOT block: $\text{CNOT}(0 \to 1)^\dagger$ transforms $X_0 \otimes I_1 \to X_0 \otimes X_1$ and $Y_0 \otimes I_1 \to Y_0 \otimes X_1$.
   - Although $X_1$ is generated on wire 1, the gate $\text{CNOT}(1 \to 2)^\dagger$ in the reverse sequence was already applied before $\text{CNOT}(0 \to 1)^\dagger$. Hence, $X_1$ cannot propagate to wire 2.
   - Therefore, the operator at Layer 0 single-qubit rotations has non-trivial support **only on wires 0 and 1**.
   - Wires 0 and 1 each have 3 active parameters ($RX, RY, RZ$), totaling **6 active parameters**.
   - Wires $2 \dots n-1$ have operator $I$, yielding **$3(n-2)$ structural zeros**.

Across all qubit counts, exactly $2 + 6 = \mathbf{8}$ parameters are causally active. The remaining $3nL - 8$ parameters are identically zero ($< 1.7 \times 10^{-16}$ in empirical measurements).

### 4.3 Structural Dilution vs. Barren Plateaus

Because the 8 active parameters have statistically invariant variance across initializations ($\approx 0.0259 \pm 0.0012$) and invariant mean absolute gradient ($\approx 0.1167 \pm 0.0021$), the apparent decay of full-vector variance from $0.0156$ to $0.0032$ is purely a **dilution effect**:
$$\overline{\text{Var}}_{\text{full}}(n) = \frac{1}{3nL} \sum_{p=1}^{3nL} \text{Var}(g_p) = \frac{1}{6n} \left[ \sum_{p \in \text{active}} \text{Var}(g_p) + \sum_{p \in \text{zero}} 0 \right] = \frac{8}{6n} \overline{\text{Var}}_{\text{active}} \approx \frac{4}{3n} (0.0259)$$
Evaluating this formula:
- $n=2$: $\frac{4}{6}(0.0259) = 0.0173$ (measured: $0.0169$)
- $n=4$: $\frac{4}{12}(0.0259) = 0.0086$ (measured: $0.0087$)
- $n=6$: $\frac{4}{18}(0.0259) = 0.0058$ (measured: $0.0056$)
- $n=8$: $\frac{4}{24}(0.0259) = 0.0043$ (measured: $0.0047$)
- $n=10$: $\frac{4}{30}(0.0259) = 0.0035$ (measured: $0.0033$)

The agreement is exact within empirical sampling error. **The Day 39 qubit-scaling data provide no evidence of an exponential barren plateau.** Rather, they demonstrate that shallow circuits with local observables exhibit strict causal cone localization.

---

## Section 5 — Day 40: Depth and Entanglement Findings

### 5.1 Empirical Results Summary

The empirical measurements obtained from all 240 trials across Depths $1 \dots 4$ for Linear and Circular entanglers ($n=6$ qubits, 30 seeds each) are summarized in Table 5.1:

**Table 5.1: Day 40 Depth & Entanglement Empirical Results ($n=6$ Qubits, $N=30$ seeds each)**

| Configuration | Depth ($D$) | Total Params | Active Params | Struct. Zeros | Full Within Var | Full Across Var | Active Within Var | Active Across Var | Active Mean \|∇\| | Gradient L2 Norm | Active Near-Zero Frac. |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Linear D1** | 1 | 18 | 2 | 16 | $0.007248$ | $0.007768$ | $0.036066$ | $0.069913$ | $0.205623$ | $0.357740$ | $0.00\%$ |
| **Linear D2** | 2 | 36 | 8 | 28 | $0.005609$ | $0.005635$ | $0.022134$ | $0.025355$ | $0.116565$ | $0.436831$ | $0.83\%$ |
| **Linear D3** | 3 | 54 | 17 | 37 | $0.006176$ | $0.006371$ | $0.018727$ | $0.020236$ | $0.102022$ | $0.567766$ | $2.16\%$ |
| **Linear D4** | 4 | 72 | 29 | 43 | $0.004769$ | $0.004737$ | $0.011603$ | $0.011760$ | $0.078843$ | $0.577950$ | $2.87\%$ |
| **Circular D1** | 1 | 18 | 10 | 8 | $0.000111$ | $0.000122$ | $0.000186$ | $0.000219$ | $0.005571$ | $0.025335$ | $48.67\%$ |
| **Circular D2** | 2 | 36 | 28 | 8 | $0.002392$ | $0.002445$ | $0.003060$ | $0.003144$ | $0.034810$ | $0.275696$ | $7.14\%$ |
| **Circular D3** | 3 | 54 | 46 | 8 | $0.001586$ | $0.001571$ | $0.001857$ | $0.001845$ | $0.030865$ | $0.285620$ | $3.26\%$ |
| **Circular D4** | 4 | 72 | 64 | 8 | $0.001843$ | $0.001896$ | $0.002070$ | $0.002133$ | $0.035035$ | $0.363379$ | $2.19\%$ |

### 5.2 Causal Cone Evolution

The causal-cone coverage of the two topologies differs fundamentally due to the boundary condition:

**Table 5.2: Independently Verified Analytical Active Parameter Counts ($n=6$)**

| Depth ($D$) | Linear Active Params | Linear Causal Coverage | Circular Active Params | Circular Causal Coverage | Active Count Ratio (Circ / Lin) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 2 | $11.1\%$ | 10 | $55.6\%$ | $5.00\times$ |
| **2** | 8 | $22.2\%$ | 28 | $77.8\%$ | $3.50\times$ |
| **3** | 17 | $31.5\%$ | 46 | $85.2\%$ | $2.71\times$ |
| **4** | 29 | $40.3\%$ | 64 | $88.9\%$ | $2.21\times$ |

#### Mechanism of Circular Rapid Cone Expansion:
In linear entanglement, backward propagation from $Z_0$ can spread rightward by at most one wire per layer because $\text{CNOT}(q \to q+1)^\dagger$ gates are ordered in reverse index order. At Depth 4, only wires 0, 1, 2, 3 can be reached.
In circular entanglement, wire 0 is the **target** of $\text{CNOT}(5 \to 0)$. Because target $Z$ back-propagates to control $Z$, conjugation by the circular gate immediately injects a $Z$ operator onto wire 5:
$$\text{CNOT}_{5 \to 0}^\dagger (Z_0 \otimes I_5) \text{CNOT}_{5 \to 0} = Z_0 \otimes Z_5$$
Traversing the linear chain in reverse order pulls $Z_5$ across all wires, generating a multi-qubit Pauli operator spanning the entire register in a single layer. Consequently, circular entanglement activates 77.8% of the circuit by Depth 2 and 88.9% by Depth 4.

### 5.3 Circular Depth-1 Parity-Product Suppression

A striking anomaly in Table 5.1 is Circular Depth 1, where the gradient L2 norm collapses to $0.0253$ and active variance is $0.000219$ (two orders of magnitude smaller than Linear Depth 1).

**Mathematical Explanation:**
1. In Circular Depth 1, the observable pulled back before the CNOT layer is:
   $$O_{\text{before CNOTs}} = I_0 \otimes Z_1 \otimes Z_2 \otimes Z_3 \otimes Z_4 \otimes Z_5$$
2. Because there are no preceding entangling layers, the quantum state immediately before the CNOTs is an exact unentangled product state:
   $$|\psi\rangle = \bigotimes_{q=0}^5 U_q |0\rangle, \quad \text{where } U_q = R_Z(\theta_{q,2}) R_Y(\theta_{q,1}) R_X(\theta_{q,0})$$
3. The expectation value of a tensor product observable on a product state factorizes completely:
   $$\langle O \rangle = \langle \psi_0 | I_0 | \psi_0 \rangle \times \prod_{q=1}^5 \langle \psi_q | Z_q | \psi_q \rangle = 1 \times \prod_{q=1}^5 \langle Z_q \rangle$$
4. Differentiating with respect to parameter $\theta_k$ on wire $k \in \{1, \dots, 5\}$:
   $$\frac{\partial \langle O \rangle}{\partial \theta_k} = \frac{\partial \langle Z_k \rangle}{\partial \theta_k} \times \prod_{q \ne k, q \ge 1} \langle Z_q \rangle$$
5. For random angles $\theta \sim \mathcal{U}[0, 2\pi)$, each single-qubit expectation $\langle Z_q \rangle = \cos(\theta_{q,1})$ is a zero-mean random variable with $|\langle Z_q \rangle| \le 1$ and variance $\mathbb{E}[\cos^2(\theta)] = 0.5$.
6. The product of four independent random variables with magnitude $< 1$ has expected magnitude:
   $$\mathbb{E}\left[\prod_{q=1}^4 |\cos(\theta_q)|\right] = \left(\frac{2}{\pi}\right)^4 \approx 0.165$$
   Squaring yields an expected variance suppression factor of $(0.5)^4 = 0.0625 = \frac{1}{16}$.

This product-state expectation factorization causes the observed gradient suppression. **This is not an exponential barren plateau**; it is an artifact of measuring a multi-qubit correlated Pauli string on an unentangled product state. At Depth 2+, inter-qubit entanglement prevents factorization, and the gradient norm recovers to $0.2757$.

---

## Section 6 — Matched-Parameter Comparison

### 6.1 Motivation for Parameter-Matched Auditing
Comparing raw active parameter variances between Linear and Circular architectures at identical depth can be misleading because circular entanglement activates significantly more parameters (e.g., at Depth 4: 64 active parameters vs. 29). To eliminate active-count bias, we analyzed the subset of parameter coordinates that are simultaneously active in **both** architectures:
- **Depth 1:** 0 common coordinates (Linear activates wire 0; Circular activates wires 1–5).
- **Depth 2:** 6 common coordinates (Layer 0, Wire 0: $RX, RY, RZ$; Wire 1: $RX, RY, RZ$).
- **Depth 3:** 15 common coordinates.
- **Depth 4:** 27 common coordinates.

### 6.2 Empirical Matched-Parameter Results
Extracted from `reports/trainability/depth_entanglement/matched_parameter_audit_results.json`:

**Table 6.1: Matched Parameter Gradient Statistics (Depths 2, 3, 4 on $n=6$ Qubits, $N=30$ seeds each)**

| Depth ($D$) | Common Active Coordinates | Metric | Linear Architecture | Circular Architecture | Ratio (Linear / Circular) |
| :---: | :---: |---|:---:|:---:|:---:|
| **2** | 6 | Gradient L2 Norm | $0.370841$ | $0.111910$ | $3.31\times$ |
| | | Mean Absolute Gradient | $0.113546$ | $0.037055$ | $3.06\times$ |
| | | Within-Vector Variance | $0.020371$ | $0.003184$ | $6.40\times$ |
| | | **Across-Init Variance** | **$0.026062$** | **$0.003622$** | **$7.19\times$** |
| **3** | 15 | Gradient L2 Norm | $0.515718$ | $0.155150$ | $3.32\times$ |
| | | Mean Absolute Gradient | $0.097754$ | $0.031189$ | $3.13\times$ |
| | | Within-Vector Variance | $0.017576$ | $0.001738$ | $10.11\times$ |
| | | **Across-Init Variance** | **$0.019050$** | **$0.001849$** | **$10.30\times$** |
| **4** | 27 | Gradient L2 Norm | $0.551945$ | $0.236991$ | $2.33\times$ |
| | | Mean Absolute Gradient | $0.077576$ | $0.035660$ | $2.18\times$ |
| | | Within-Vector Variance | $0.011350$ | $0.002083$ | $5.45\times$ |
| | | **Across-Init Variance** | **$0.011514$** | **$0.002211$** | **$5.21\times$** |

### 6.3 Scientific Interpretation
Even when restricted to the exact same parameter coordinates (same layers, same wires, same Pauli generators), circular entanglement exhibits **$5.2\times$ to $10.3\times$ lower across-initialization variance** than linear entanglement.
- This confirms that circular entanglement suppresses gradient variance faster not merely because it includes more parameters, but because the periodic CNOT shortcut distributes multi-qubit entanglement across the register in fewer layers.
- **Important Qualification:** This finding characterizes the tested 6-qubit hardware-efficient ansatz and uniform initialization. It does not imply that circular entanglement is universally worse for optimization, nor does it establish that circular entanglement induces Haar-randomness faster on arbitrary architectures.

---

## Section 7 — Alternative Causes of Small Gradients

A critical vulnerability in quantum machine learning literature is the conflation of any small gradient with a barren plateau. In practical VQC architectures, small gradients can arise from multiple distinct physical, architectural, and numerical sources.

```
┌────────────────────────────────────────────────────────────────────────┐
│                   Taxonomy of Small Gradient Origins                   │
├────────────────────────────────────┬───────────────────────────────────┤
│ Origin Category                    │ Primary Mechanism                 │
├────────────────────────────────────┼───────────────────────────────────┤
│ A. Initialization & Sampling       │ Extreme angles, poor seed sample  │
│ B. Observable & Objective Scaling  │ Cost normalization, local vs glob │
│ C. Circuit Architecture            │ Structural zeros, causal lightcone│
│ D. Operator Entanglement           │ Parity factorization, scrambling  │
│ E. Training Dynamics               │ Loss saturation, gradient clipping│
└────────────────────────────────────┴───────────────────────────────────┘
```

### 7.1 Cause A: Parameter Initialization & Distribution
- **Investigated:** Uniform random angles $\theta \sim \mathcal{U}[0, 2\pi)$ were tested across 30 seeds per configuration.
- **Mechanism:** When single-qubit rotations happen to align with the backward-propagated Pauli operator (e.g., $R_Z(\theta)$ acting on a state polarized along $Z$), the derivative $\sin(\theta)$ can vanish. Furthermore, empirical sample sizes ($N=30$) introduce sampling variance.
- **Uninvestigated (Hypothesis):** Alternative initialization strategies—such as Gaussian initializations with small standard deviation $\mathcal{N}(0, \sigma^2)$ (identity initialization) or layer-wise pre-training—can prevent gradient suppression by keeping circuits near the identity operation.

### 7.2 Cause B: Objective Function and Observable Structure
- **Investigated:** Local Pauli-$Z_0$ observable with normalized loss $\mathcal{L} = (1 - \langle Z_0 \rangle)/2$.
- **Mechanism:** 
  1. The derivative of $\mathcal{L}$ carries an explicit scaling factor of $\frac{1}{2}$.
  2. Local observables act on a single qubit, confining the backward lightcone to a subset of wires in shallow circuits.
- **Uninvestigated (Hypothesis):** Global observables (e.g., $O = Z^{\otimes n}$) have backward causal cones that immediately cover all $n$ qubits at Depth 1, but are proven theoretically to exhibit barren plateaus even at shallow depths (Cerezo et al., 2021). Changing the observable changes the gradient landscape by orders of magnitude.

### 7.3 Cause C: Circuit Structure and Causal Cones (Structural Zeros)
- **Investigated:** Rigorously proven by Heisenberg operator pullback and verified across all 390 trials.
- **Mechanism:** Parameters outside the backward lightcone of the observable have analytical derivative $\equiv 0$. In shallow circuits, structural zeros can account for over 85% of the parameter vector. Treating these as "vanishing gradients" mischaracterizes architectural sparsity as numerical trainability failure.

### 7.4 Cause D: Operator Factorization and Pre-Entanglement Parity
- **Investigated:** Circular Depth 1 multi-qubit parity suppression ($I_0 \otimes Z_1 \dots Z_5$).
- **Mechanism:** When an observable back-propagates into a high-weight Pauli string before sufficient entangling layers have been applied, the expectation value factorizes across unentangled product state qubits. The product of multiple independent fractional expectations suppresses the derivative by $\mathcal{O}(c^k)$, independent of any barren plateau theorem.

### 7.5 Cause E: Optimization and Training Dynamics
- **Investigated:** Adam optimizer convergence across 30 epochs on Breast Cancer Wisconsin and Wine datasets (Days 25–28).
- **Mechanism:** During actual VQC training, gradients evolve along the trajectory. As loss approaches a local minimum or plateaus, gradients naturally diminish. Trainability measurements at initialization do not capture trajectory dynamics, adaptive learning rates, or momentum accumulation.

---

## Section 8 — Relationship to Barren Plateaus

### 8.1 Mathematical Definition of a Barren Plateau
A rigorous barren plateau (McClean et al., 2018) is defined as a phenomenon wherein the variance of the partial derivative of the loss function with respect to any circuit parameter vanishes **exponentially** with the number of qubits $n$:
$$\text{Var}_{\boldsymbol{\theta}}\left(\frac{\partial \mathcal{L}}{\partial \theta_p}\right) \le \mathcal{O}\left(\frac{1}{2^n}\right) \quad \text{or} \quad \mathcal{O}\left(b^{-n}\right) \text{ with } b > 1$$
Under this condition, the probability that the gradient magnitude exceeds any threshold $\epsilon > 0$ is exponentially bounded by Chebyshev's inequality:
$$\mathbb{P}\left(\left|\frac{\partial \mathcal{L}}{\partial \theta_p}\right| \ge \epsilon\right) \le \frac{\text{Var}\left(\frac{\partial \mathcal{L}}{\partial \theta_p}\right)}{\epsilon^2} \le \frac{\mathcal{O}(2^{-n})}{\epsilon^2}$$
This renders gradient-based classical optimization impossible on physical quantum hardware because resolving the gradient direction requires an exponential number of measurement shots $\mathcal{O}(2^n)$.

### 8.2 Distinct Concepts That Must Not Be Conflated

```mermaid
flowchart TD
    SG["Small Gradients\n(Single trial |g_p| < 10^-3)"]
    SZ["Structural Zeros\n(Analytical dL/dp = 0 via causal cone)"]
    PF["Parity Factorization\n(Product state expectation product)"]
    GC["Gradient Concentration\n(Variance suppression across seeds)"]
    BP["Barren Plateau\n(Exponential scaling Var ~ 2^-n)"]

    SG -.->|Can be caused by| SZ
    SG -.->|Can be caused by| PF
    SG -.->|Can be caused by| GC
    GC -.->|Requires proof of 2^-n scaling to be| BP
```

1. **Small Gradient $\ne$ Barren Plateau:** A gradient element can be small because a parameter is near a local extremum, because the loss scale is small, or due to random angle sampling.
2. **Structural Zero $\ne$ Barren Plateau:** A structural zero is an exact zero resulting from gate commutativity or disjoint lightcones. It does not scale exponentially; it is identically zero for all $n$.
3. **Topology-Dependent Variance Suppression $\ne$ Barren Plateau:** In Day 40, circular entanglement reduced variance by $5.2\times\text{–}10.3\times$ relative to linear entanglement at fixed $n=6$. This demonstrates operator spreading, not exponential qubit scaling.

### 8.3 Scientific Assessment of Current Evidence
- **Day 39 Limitation:** Tested only 5 qubit counts ($n=2, 4, 6, 8, 10$) at fixed depth $L=2$ with a local observable. Causally active variance was completely flat ($\approx 0.022$). No exponential decay was observed.
- **Day 40 Limitation:** Fixed qubit count at $n=6$ and varied depth across 4 values. Qubit scaling was not evaluated.
- **Standardized Cautious Conclusion:**
  > *"Observed gradient behaviour is architecture-, observable- and initialization-dependent under the tested conditions. The experiments reveal structural gradient sparsity and topology-dependent gradient statistics, but do not establish a universal or asymptotic barren plateau."*

---

## Section 9 — Role of Dataset Size

### 9.1 Distinguishing Experimental Protocol from Executed Milestones
In the Day 36 trainability protocol specification (`docs/TRAINABILITY_PROTOCOL.md`), Track C proposed exploring how dataset size ($M \in \{10, 50, 100, 200, \text{full}\}$) affects empirical loss gradients. However, it is essential to distinguish planned protocol from executed experiment:
- **Days 39 and 40 were strictly architecture-level experiments:** They investigated circuit width, depth, and topology at parameter initialization using the unentangled ground state $|0\rangle^{\otimes n}$.
- **No dataset-size scaling experiments were conducted in Days 39 or 40.**

### 9.2 Theoretical Impact of Dataset Size on Empirical Gradients
In supervised quantum machine learning, the empirical loss gradient is an average over $M$ training samples:
$$\nabla \mathcal{L}_{\text{emp}}(\boldsymbol{\theta}) = \frac{1}{M} \sum_{i=1}^M \nabla \ell(\boldsymbol{\theta}; \mathbf{x}_i, y_i)$$
- **Sample Averaging:** If individual sample gradients $\nabla \ell_i$ are independent and have zero mean, the variance of the empirical gradient over dataset sampling scales as $\mathcal{O}(1/M)$ by the Central Limit Theorem.
- **Dataset Size Does Not Prevent Barren Plateaus:** If an architecture suffers from a barren plateau, every individual sample gradient $\nabla \ell_i$ is exponentially concentrated around zero. Averaging over $M$ samples cannot restore a vanishing gradient.
- **Conclusion:** Dataset size affects gradient estimator variance and batch stochasticity during training, but does not alter the fundamental causal cone or barren plateau properties of the ansatz.

---

## Section 10 — Visual Evidence

The interactive visual artifacts produced in Day 41 (`reports/trainability/visualizations/`) provide direct empirical support for these findings. All charts are self-contained HTML files rendered using Plotly CDN.

### 10.1 Chart A — Gradient Variance vs. Qubit Count
- **Artifact:** `reports/trainability/visualizations/gradient_variance_vs_qubits.html`
- **Research Question:** How does gradient variance scale with system width from 2 to 10 qubits?
- **Visual Evidence:** Plots full-vector within-vector variance, full-vector across-init variance, active-only within-vector variance, active-only across-init variance, and the theoretical dilution curve $8 / (3nL)$ on a logarithmic y-axis.
- **Interpretation:** The active variance curves are horizontal lines ($\approx 0.022$), confirming width invariance. The full-vector variance curves match the $8 / (3nL)$ theoretical curve exactly, proving that observed full-vector decay is structural dilution.
- **Limitations:** Limited to depth $L=2$ and linear entanglement.

### 10.2 Chart B — Gradient Variance vs. Circuit Depth
- **Artifact:** `reports/trainability/visualizations/gradient_variance_vs_depth.html`
- **Research Question:** How does circuit depth and entanglement topology affect gradient variance?
- **Visual Evidence:** Compares Linear vs. Circular entanglement across depths 1, 2, 3, 4 for both full-vector and active-only metrics on a logarithmic y-axis. Annotations highlight the matched-parameter comparison (Linear Depth 4 vs. Circular Depth 2).
- **Interpretation:** Circular active variance is systematically lower than Linear active variance across all depths. Circular Depth 1 displays the parity suppression dip ($0.000219$).
- **Limitations:** Fixed system size ($n=6$).

### 10.3 Chart C — Gradient Norm Distributions Across Initializations
- **Artifact:** `reports/trainability/visualizations/gradient_norm_distributions.html`
- **Research Question:** How widely do gradient norms vary across independent random initializations?
- **Visual Evidence:** 13 box plots (5 qubit scaling + 8 depth/topology) displaying median, IQR, whiskers, and 30 individual jittered trial scatter points.
- **Interpretation:** Demonstrates significant spread across random seeds (e.g., L2 norm ranges from $0.18$ to $0.75$ in Linear D2), proving that single-seed measurements are statistically unreliable.
- **Limitations:** 30 seeds per configuration provide an empirical sample, not a complete distribution.

### 10.4 Chart D — Per-Layer Gradient Statistics
- **Artifact:** `reports/trainability/visualizations/layer_gradient_statistics.html`
- **Research Question:** How do gradient magnitudes and variances distribute across layers from input to readout?
- **Visual Evidence:** Grouped bar charts comparing mean absolute gradient and variance for Linear vs. Circular at Depths 4 and 2.
- **Interpretation:** In linear entanglement, Layer 0 (earliest layer) has active gradients only on wires 0 and 1, whereas Circular distributes gradients across all layers.
- **Limitations:** Averages across 30 seeds; does not display coordinate-wise covariance.

### 10.5 Chart E — VQC Training & Validation Loss Convergence
- **Artifact:** `reports/trainability/visualizations/vqc_loss_convergence.html`
- **Research Question:** How do gradients drive optimization during real multi-epoch VQC training?
- **Visual Evidence:** Real 30-epoch training and validation loss curves from Days 25–28 for Breast Cancer Wisconsin and Wine datasets, showing individual seed trajectories (seeds 42, 101, 202) and shaded Mean $\pm 1\sigma$ bands.
- **Interpretation:** Demonstrates stable convergence of the 4-qubit VQC under Adam optimization, proving that the tested architecture is trainable on structured classification benchmarks.
- **Limitations:** 4 qubits, 2 layers; does not test deep barren plateau regimes.

### 10.6 Chart F — Initialization Trial Inspector
- **Artifact:** `reports/trainability/visualizations/initialization_comparison.html`
- **Research Question:** How do individual trials behave across all 13 experimental configurations?
- **Visual Evidence:** Scatter plot mapping all 390 trials with interactive hover tooltips displaying seed, norm, variance, near-zero fraction, and active parameter count.
- **Interpretation:** Confirms 100% numerical validity, zero NaN/Inf occurrences, and transparent trial-by-trial reproducibility.

---

## Section 11 — Limitations of the Current Evidence

To maintain scientific integrity, all conclusions must be bounded by the following explicit experimental limitations:

1. **Classical Simulation Boundary:** All results were generated using PennyLane's `default.qubit` classical statevector simulator. No physical quantum computers or quantum processing units (QPUs) were used.
2. **Sample Size:** Each configuration was evaluated on 30 independent random initializations. While sufficient for estimating means and standard deviations, 30 samples cannot resolve extreme tail distributions.
3. **Qubit and Depth Bounds:** System size was restricted to $n \le 10$ qubits and depth $D \le 4$ layers due to exponential classical simulation scaling $\mathcal{O}(2^n)$.
4. **Observable Restriction:** Experiments evaluated a single local observable ($Z_0$). Global observables, multi-wire correlators, and Hamiltonians were not tested in the scaling sweeps.
5. **Ansatz Restriction:** Experiments evaluated one specific hardware-efficient ansatz (alternating $R_Z R_Y R_X$ rotations and CNOT entanglers). Alternating layered ansatzes, Hamiltonian variational ansatzes, and tensor network ansatzes were not investigated.
6. **Initialization Distribution:** Initializations were sampled exclusively from uniform random angles $\mathcal{U}[0, 2\pi)$. Specialized initializations (identity initialization, Gaussian near-zero) were not tested.
7. **No Direct Frame-Potential or OTOC Measurements:** We did not compute frame potentials, Haar measure distances, or out-of-time-ordered correlators (OTOCs). Claims of "faster scrambling" are qualified as multi-qubit Pauli operator spreading.
8. **No Asymptotic Proof:** The empirical results do not prove or disprove asymptotic exponential scaling theorems.
9. **No Universality Claims for Topology:** The observed $5.2\times\text{–}10.3\times$ variance suppression in circular entanglement applies strictly to the tested 6-qubit architecture and local $Z_0$ observable.
10. **Simulator-Specific Timings:** Execution durations (3.76s for Day 39, 9.35s for Day 40) reflect single-thread classical CPU linear algebra, not quantum execution speeds.

---

## Section 12 — Future Work

The findings establish clear foundations for targeted future investigations (to be executed in subsequent research milestones):

1. **Alternative Parameter Initializations:** Compare uniform $\mathcal{U}[0, 2\pi)$ against Gaussian identity initializations $\mathcal{N}(0, \sigma^2)$ and layer-wise pre-training to determine whether localized initializations preserve trainability at greater depths.
2. **Global vs. Local Observable Scaling Sweeps:** Perform controlled scaling experiments comparing local $Z_0$ against global observables ($Z^{\otimes n}$) and staggered sums ($\sum Z_i$) across 2–12 qubits to empirically demonstrate observable-induced barren plateaus.
3. **Larger Qubit Counts via Tensor Network Simulators:** Utilize matrix product state (MPS) or Clifford+T simulators to extend 1D linear causal-cone experiments to $n=20\text{–}50$ qubits where classical statevector simulation is intractable.
4. **Alternative Entanglement Topologies:** Evaluate all-to-all entanglement, star topology, and 2D grid entanglement to map the relationship between graph connectivity and operator spreading.
5. **In-Training Gradient Landscape Tracking:** Track gradient norms, active variances, and condition numbers at every optimization step throughout VQC training to study dynamical barren plateaus.
6. **Controlled Optimizer and Learning Rate Benchmarks:** Compare Adam, COBYLA, and Quantum Natural Gradient (QNG) on deep architectures to evaluate optimizer resilience against variance suppression.
7. **Empirical Dataset-Size Scaling Sweep:** Formally execute the planned Day 36 Track C protocol, evaluating batch gradient variance across sample sizes $M \in \{10, 50, 100, 200, 500\}$.
8. **Haar Measure and Unitary $t$-Design Diagnostics:** Numerically compute the frame potential:
   $$\mathcal{F}_{\text{ansatz}}^{(t)} = \int_{U, V} |\text{Tr}(U^\dagger V)|^{2t} \, d\mu(U) d\mu(V)$$
   to rigorously quantify how closely the ansatz approximates a 2-design as depth increases.
9. **Finite Shot Noise and Hardware Emulation:** Evaluate the impact of finite measurement shots ($S \in \{100, 1000, 10000\}$) and depolarizing noise on gradient signal-to-noise ratio (SNR).

---

## Section 13 — Final Conclusions

To ensure scientific rigor, all conclusions are partitioned into four strict epistemic categories:

### 13.1 Directly Measured Empirical Results
- Across 150 trials in Day 39, the active-parameter gradient variance remained approximately constant at $0.0226 \pm 0.0011$ across 2, 4, 6, 8, and 10 qubits.
- Across 240 trials in Day 40, circular entanglement at Depth 1 exhibited an active gradient norm of $0.0253$, compared to $0.3577$ for linear entanglement.
- Restricting comparison to identical active parameter coordinates, circular entanglement exhibited $5.2\times$ to $10.3\times$ lower across-initialization variance than linear entanglement at Depths 2, 3, and 4.
- All 390 trials executed with 100% numerical validity, zero non-finite values, and exact reproducibility.

### 13.2 Analytically Proven Results (Causal Cones)
- In depth $L=2$ with linear entanglement and local observable $Z_0$, exactly 8 parameters can influence the expectation value. The remaining $3nL - 8$ parameters are identically zero to machine precision ($< 1.7 \times 10^{-16}$).
- In circular entanglement on 6 qubits, active parameter counts scale as 10 ($D=1$), 28 ($D=2$), 46 ($D=3$), and 64 ($D=4$).
- The apparent $O(1/n)$ decay of full-vector gradient variance in Day 39 is mathematically proven to be a structural dilution effect governed by $8 / (3nL)$.
- The Depth 1 circular gradient suppression is proven to result from unentangled product state expectation factorization across a 5-qubit Pauli parity operator.

### 13.3 Plausible Interpretations
- Circular entanglement suppresses gradient variance faster than linear entanglement because the periodic boundary condition allows backward operator spreading to wrap around both boundaries, entangling more qubits in fewer layers.
- The high near-zero fraction in shallow linear VQCs is an architectural feature of causal cone localization, not an indicator of untrainability.

### 13.4 Unverified Hypotheses (Requiring Future Work)
- It is unverified whether circular entanglement leads to an exponential barren plateau at deeper layers faster than linear entanglement.
- It is unverified whether identity initializations can bypass the observed variance reduction in circular architectures.
- It is unverified whether these observations hold under physical device noise and finite shot counts.

### 13.5 Concluding Statement
The trainability campaign of Days 36–41 has established that VQC gradient landscapes in shallow circuits are governed primarily by **causal-cone localization**, **structural parameter sparsity**, and **entanglement-topology operator spreading**. Full-vector variance metrics that include structural zeros severely misrepresent circuit trainability. When evaluated rigorously on active parameters, shallow linear VQCs exhibit robust gradient invariance across qubit counts. Circular entanglement accelerates operator spreading and reduces parameter variance, but does not constitute an asymptotic barren plateau under the tested conditions.
