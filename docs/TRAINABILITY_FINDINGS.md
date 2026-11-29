# VQC Trainability & Gradient Landscape Findings

**Project:** QML Benchmark Studio  
**Workspace:** `D:\QUANTUM_PROJECT\`  
**Milestone:** Day 42 — Research Analysis & Scientific Synthesis  
**Main Research Report:** [reports/trainability/TRAINABILITY_FINDINGS_REPORT.md](file:///D:/QUANTUM_PROJECT/reports/trainability/TRAINABILITY_FINDINGS_REPORT.md)  
**Visualization Suite:** [reports/trainability/visualizations/](file:///D:/QUANTUM_PROJECT/reports/trainability/visualizations/)  

---

## 1. Overview & Context

This document provides a concise research summary of the **Variational Quantum Classifier (VQC) Trainability Campaign** conducted during Days 36–41 of the QML Benchmark Studio.

The campaign systematically investigated gradient behaviour across 390 classical statevector simulation trials (`default.qubit`), analyzing:
1. **Width Scaling (Day 39):** $n \in \{2, 4, 6, 8, 10\}$ qubits at fixed depth $L=2$ with linear CNOT entanglement and local Pauli-$Z_0$ measurement (150 trials).
2. **Depth & Topology Scaling (Day 40):** Depths $D \in \{1, 2, 3, 4\}$ on $n=6$ qubits comparing Linear vs. Circular CNOT entangling chains (240 trials).
3. **Interactive Visualization Suite (Day 41):** Six publication-grade Plotly HTML figures synthesizing all 390 trials and 6 complete multi-epoch VQC training histories.

---

## 2. Core Scientific Findings

### 2.1 Qubit Scaling: Active Causal Cone Invariance vs. Structural Dilution
- In shallow circuits ($L=2$) with a local observable $Z_0$, the backward Heisenberg causal cone restricts non-zero derivatives to exactly **8 parameters** across all qubit counts ($n=2$ to $n=10$).
- When evaluated strictly over the 8 active parameters, the mean gradient variance across initializations is **completely invariant to qubit count**:
  $$\text{Var}_{\text{active}} \approx 0.0226 \pm 0.0011 \quad (\forall n \in \{2, 4, 6, 8, 10\})$$
- The observed decay in full-vector variance from $0.0156$ ($n=2$) to $0.0032$ ($n=10$) is mathematically proven to be a **structural dilution artifact** caused by zero-padding ($3nL - 8$ structural zeros):
  $$\text{Var}_{\text{full}}(n) \approx \text{Var}_{\text{active}} \times \frac{8}{3nL} = \frac{4}{3n} (0.0259)$$
- **Conclusion:** There is **no evidence of an exponential barren plateau** in the Day 39 scaling sweep.

### 2.2 Depth & Topology: Circular Operator Spreading
- Circular entanglement accelerates the backward spreading of the observable's lightcone due to the periodic boundary closure ($\text{CNOT}_{5 \to 0}$).
- By Depth 2, circular entanglement activates **77.8%** of parameters (28 of 36), compared to only **22.2%** (8 of 36) for linear entanglement.
- At Depth 4, circular entanglement covers **88.9%** (64 of 72 parameters) versus **40.3%** (29 of 72 parameters) for linear entanglement.

### 2.3 Parameter-Matched Comparison
- Restricting comparison to the exact same parameter coordinates active in both architectures (Depths 2–4):
  - **Depth 2 (6 matched coordinates):** Linear across-init variance is $0.0261$; Circular is $0.0036$ (**$7.19\times$ lower in circular**).
  - **Depth 3 (15 matched coordinates):** Linear across-init variance is $0.0191$; Circular is $0.0018$ (**$10.30\times$ lower in circular**).
  - **Depth 4 (27 matched coordinates):** Linear across-init variance is $0.0115$; Circular is $0.0022$ (**$5.21\times$ lower in circular**).
- Circular entanglement suppresses gradient variance faster because the periodic CNOT shortcut distributes multi-qubit Pauli entanglement across the register in fewer layers.

### 2.4 Circular Depth-1 Parity Suppression
- At Circular Depth 1, the gradient norm collapsed to $0.0253$ (active variance $0.000219$).
- This was proven to be caused by **product-state expectation factorization**: the observable back-propagates to a 5-qubit Pauli operator $I_0 \otimes Z_1 \dots Z_5$. On an unentangled product state, the expectation factorizes into $\prod_{q=1}^5 \langle Z_q \rangle$, whose derivative scales as the product of 4 fractional random numbers ($|\langle Z_q \rangle| < 1$).
- At Depth 2+, inter-qubit entanglement prevents factorization, and the gradient norm recovers to $0.2757$.

---

## 3. Methodological Distinctions

A key outcome of this research is the rigorous separation of frequently conflated gradient phenomena:

| Phenomenon | Definition | Cause in VQC | Is it a Barren Plateau? |
|---|---|---|:---:|
| **Small Gradient** | Magnitude $|g_p| < 10^{-3}$ in a single trial | Angle sampling near extrema, objective scaling | **No** |
| **Structural Zero** | Analytical $\partial \mathcal{L} / \partial \theta_p \equiv 0$ | Parameter outside backward Heisenberg lightcone | **No** |
| **Parity Factorization** | Gradient suppressed by $\mathcal{O}(c^k)$ with $c < 1$ | Unentangled product state measured against multi-qubit Pauli string | **No** |
| **Topology Suppression** | Variance reduced by $5\times\text{--}10\times$ at fixed $n=6$ | Dense multi-qubit operator spreading via periodic boundary CNOTs | **No** |
| **Barren Plateau** | Variance vanishes exponentially: $\text{Var}(g_p) \sim \mathcal{O}(2^{-n})$ | Haar-measure state randomization / approximate 2-design convergence | **Requires proof of $\mathcal{O}(2^{-n})$ scaling** |

> **Standardized Epistemic Conclusion:**  
> *"Observed gradient behaviour is architecture-, observable- and initialization-dependent under the tested conditions. The experiments reveal structural gradient sparsity and topology-dependent gradient statistics, but do not establish a universal or asymptotic barren plateau."*

---

## 4. Key Artifacts & Primary References

- **Full Scientific Report:** [reports/trainability/TRAINABILITY_FINDINGS_REPORT.md](file:///D:/QUANTUM_PROJECT/reports/trainability/TRAINABILITY_FINDINGS_REPORT.md)
- **Day 39 Qubit Scaling Audit:** [reports/trainability/qubit_scaling/SCIENTIFIC_AUDIT.md](file:///D:/QUANTUM_PROJECT/reports/trainability/qubit_scaling/SCIENTIFIC_AUDIT.md)
- **Day 40 Depth & Entanglement Audit:** [reports/trainability/depth_entanglement/SCIENTIFIC_AUDIT.md](file:///D:/QUANTUM_PROJECT/reports/trainability/depth_entanglement/SCIENTIFIC_AUDIT.md)
- **Matched Parameter Audit:** [reports/trainability/depth_entanglement/matched_parameter_audit_results.json](file:///D:/QUANTUM_PROJECT/reports/trainability/depth_entanglement/matched_parameter_audit_results.json)
- **Interactive Visualizations:**
  - [gradient_variance_vs_qubits.html](file:///D:/QUANTUM_PROJECT/reports/trainability/visualizations/gradient_variance_vs_qubits.html) (Chart A: Qubit Scaling)
  - [gradient_variance_vs_depth.html](file:///D:/QUANTUM_PROJECT/reports/trainability/visualizations/gradient_variance_vs_depth.html) (Chart B: Depth & Entanglement)
  - [gradient_norm_distributions.html](file:///D:/QUANTUM_PROJECT/reports/trainability/visualizations/gradient_norm_distributions.html) (Chart C: L2 Norm Boxplots)
  - [layer_gradient_statistics.html](file:///D:/QUANTUM_PROJECT/reports/trainability/visualizations/layer_gradient_statistics.html) (Chart D: Per-Layer Statistics)
  - [vqc_loss_convergence.html](file:///D:/QUANTUM_PROJECT/reports/trainability/visualizations/vqc_loss_convergence.html) (Chart E: VQC Convergence Curves)
  - [initialization_comparison.html](file:///D:/QUANTUM_PROJECT/reports/trainability/visualizations/initialization_comparison.html) (Chart F: 390-Trial Inspector)

---

## 5. Experimental Limitations & Future Research

### Boundaries of Current Evidence:
1. **Classical Simulation Only:** Evaluated on PennyLane `default.qubit` statevector simulator; no quantum processing units (QPUs) were used.
2. **Fixed Regimes:** $n \le 10$ qubits, $D \le 4$ layers, single local observable $Z_0$, uniform initialization $\mathcal{U}[0, 2\pi)$.
3. **No Direct Frame Potentials:** Multi-qubit operator spreading was observed; unitary 2-design convergence was not mathematically computed.

### Priority Future Directions:
1. **Alternative Initializations:** Test Gaussian identity initializations $\mathcal{N}(0, \sigma^2)$ and layer-wise pre-training to mitigate operator spreading.
2. **Global vs. Local Observables:** Empirically demonstrate observable-induced barren plateaus using $Z^{\otimes n}$ across 2–12 qubits.
3. **Tensor Network Simulators:** Extend linear 1D causal-cone sweeps to $n=20\text{--}50$ qubits using Matrix Product States (MPS).
4. **Dynamical Landscape Tracking:** Measure parameter condition numbers and gradient SNR during actual multi-epoch gradient descent.
