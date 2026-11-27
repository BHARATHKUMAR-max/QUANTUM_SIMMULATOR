# Reusable ZZ Feature Map Architecture

**Project:** QML Benchmark Studio  
**Module:** `backend.quantum.feature_maps`  
**Reference Class:** `ZZFeatureMap`, `ZZFeatureMapConfig`  
**Date:** 2026-11-27  

---

## 1. Mathematical Formulation

The ZZ Feature Map is a second-order Pauli expansion data encoding circuit originally introduced by Havlíček et al. (*Nature* 567, 209–212, 2019) for quantum classification. It maps a classical feature vector $\mathbf{x} \in \mathbb{R}^n$ into an $n$-qubit quantum Hilbert space $\mathcal{H} = (\mathbb{C}^2)^{\otimes n}$.

For $R$ repetitions (layers), the total unitary transformation is:

$$
U_{\text{total}}(\mathbf{x}) = \left[ U_\Phi(\mathbf{x}) \right]^R
$$

Where each layer $r \in \{1, \dots, R\}$ is defined as:

$$
U_\Phi(\mathbf{x}) = \left( \prod_{(j, k) \in E} \exp\left( -i \, \phi_{jk}(\mathbf{x}) \, Z_j Z_k \right) \right) \left( \prod_{j=0}^{n-1} R_Z\left(\phi_j(\mathbf{x})\right) H_j \right)
$$

Where:
- $H_j$ creates an equal superposition across all computational basis states.
- $R_Z(\phi_j(\mathbf{x}))$ introduces non-linear single-qubit phase shifts: $R_Z(\theta) = \exp\left(-i \frac{\theta}{2} Z\right)$.
- $\exp\left(-i \phi_{jk}(\mathbf{x}) Z_j Z_k\right)$ generates two-qubit data-dependent quantum entanglement.
- $E$ is the set of interacting qubit pairs defined by the entanglement topology.

---

## 2. Phase Functions

### Single-Qubit Phase
The single-qubit rotation angle is linearly proportional to the corresponding input feature:

$$
\phi_j(\mathbf{x}) = \text{rotation\_scaling} \cdot x_j \quad (\text{default: } 2.0 \cdot x_j)
$$

### Two-Qubit Entangling Phases
Two phase interaction formulations are supported:

1. **Havlíček Phase (Default):**
   $$
   \phi_{jk}(\mathbf{x}) = 2 (\pi - x_j)(\pi - x_k)
   $$
   This construction guarantees that if $x_j = \pi$ or $x_k = \pi$, the entangling interaction vanishes ($\phi_{jk} = 0$), providing well-conditioned periodic boundary properties.

2. **Product Phase:**
   $$
   \phi_{jk}(\mathbf{x}) = 2 x_j x_k
   $$
   Standard bilinear interaction directly proportional to pairwise feature products.

---

## 3. Quantum Gate Decomposition in PennyLane

In standard gate-based quantum architectures and the PennyLane simulator context, the two-qubit interaction gate $\exp\left(-i \phi_{jk} Z_j Z_k\right)$ is decomposed using standard native gates:

$$
\exp\left(-i \phi_{jk} Z_j Z_k\right) = \text{CNOT}(j, k) \cdot R_Z(2 \phi_{jk}, \text{wire}=k) \cdot \text{CNOT}(j, k)
$$

### Circuit Decomposition Flow:
```
Wire j: ──H──RZ(phi_j)──╭●─────────────────╭●──
                        │                  │
Wire k: ──H──RZ(phi_k)──╰X──RZ(2*phi_jk)───╰X──
```

---

## 4. Entanglement Topologies

The edge set $E$ is configurable:

### Linear Entanglement
Interactions occur exclusively between nearest-neighbor qubits along a 1D chain:
$$
E_{\text{linear}} = \{(0, 1), (1, 2), \dots, (n-2, n-1)\} \implies |E| = n - 1
$$

### Circular Entanglement
Nearest-neighbor chain plus a periodic wrap-around connection closing the loop:
$$
E_{\text{circular}} = \{(0, 1), (1, 2), \dots, (n-2, n-1), (n-1, 0)\} \implies |E| = n \quad (\text{for } n \ge 3)
$$

> [!IMPORTANT]
> **2-Qubit Circular Invariant:** For $n=2$ qubits, circular connectivity does **not** duplicate the single $(0, 1)$ edge. The edge set remains $[(0, 1)]$ to preserve gate count and mathematical determinism.

---

## 5. Gate Count and Circuit Depth Trade-Offs

For an $n$-qubit circuit with $R$ repetitions and $|E|$ interaction edges:

| Component | Per Layer | Total ($R$ Repetitions) | Example (4 Qubits, $R=2$, Linear) | Example (4 Qubits, $R=2$, Circular) |
|---|---|---|---|---|
| Hadamard Gates ($H$) | $n$ | $R \cdot n$ | $2 \cdot 4 = 8$ | $2 \cdot 4 = 8$ |
| Single-Qubit $R_Z$ | $n$ | $R \cdot n$ | $2 \cdot 4 = 8$ | $2 \cdot 4 = 8$ |
| CNOT Gates | $2 |E|$ | $2 R \cdot |E|$ | $2 \cdot 2 \cdot 3 = 12$ | $2 \cdot 2 \cdot 4 = 16$ |
| Two-Qubit $R_Z$ | $|E|$ | $R \cdot |E|$ | $2 \cdot 3 = 6$ | $2 \cdot 4 = 8$ |
| **Total Operations** | $2n + 3|E|$ | $R(2n + 3|E|)$ | **34 gates** | **40 gates** |

### Depth & Cost Considerations:
- **Depth Scaling:** Increasing repetitions $R$ enhances circuit expressivity and feature interaction order, but linearly increases quantum circuit depth and simulation runtime.
- **Hardware Noise:** On NISQ quantum hardware, higher $R$ accumulates CNOT gate errors and decoherence. In classical statevector simulation, $R \ge 1$ increases state preparation execution time proportionally.
- **Recommended Default:** $R=1$ or $R=2$ provides sufficient non-linear embedding while remaining computationally lightweight.

---

## 6. Feature-to-Qubit Mapping & Safety

- **Strict 1-to-1 Mapping:** Feature $i$ ($x_i$) is strictly mapped to qubit wire $i$.
- **No Padding or Truncation:** If $\text{len}(\mathbf{x}) \ne n_{\text{qubits}}$, the architecture strictly raises a `ValueError`. Silent zero-padding or feature truncation is strictly forbidden.
- **Zero Leakage Scaling:** When `scaling_range=(s_min, s_max)` is specified, min-max scaling parameters ($\mathbf{x}_{\min}, \mathbf{x}_{\max}$) are fitted strictly on training data via `fm.fit(X_train)` and applied without test-set leakage.

---

## 7. Comparison: ZZ Feature Map vs. VQC Angle Encoding

| Characteristic | VQC Angle Encoding (`AngleEncoder`) | ZZ Feature Map (`ZZFeatureMap`) |
|---|---|---|
| **Primary Paradigm** | Variational Quantum Classifier (VQC) | Quantum Kernel SVM (QSVM) |
| **Entanglement in Encoding** | None (separable 1-qubit rotations $R_X, R_Y, R_Z$) | High (pairwise two-qubit ZZ entangling gates) |
| **Parameters** | Non-trainable feature encoder, but followed by parameterized trainable ansatz | Fully non-trainable, deterministic quantum state embedding |
| **Repetitions** | 1 (applied once per sample) | Configurable ($R \ge 1$ layers) |
| **Output Representation** | Expectation values $\langle Z_i \rangle \in [-1, 1]$ | Complex statevector $|\phi(\mathbf{x})\rangle \in \mathbb{C}^{2^n}$ or state overlap $|\langle\phi(\mathbf{x}_i)|\phi(\mathbf{x}_j)\rangle|^2$ |
| **Role in Benchmark** | Direct neural-network-like classification via Adam/COBYLA | Implicit Hilbert space feature mapping for dual-space SVM solver |

---

## 8. Integration with Quantum Fidelity Kernel

The `QuantumFidelityKernel` (`backend.quantum.quantum_kernel`) directly leverages `ZZFeatureMap` for circuit construction:

```python
from backend.quantum import ZZFeatureMap, ZZFeatureMapConfig, QuantumFidelityKernel

# 1. Independent Feature Map Usage
fm = ZZFeatureMap(n_qubits=4, reps=2, entanglement="circular")
psi = fm.state([0.1, 0.2, 0.3, 0.4])

# 2. Kernel Matrix Evaluation
kernel = QuantumFidelityKernel(n_qubits=4, reps=2, entanglement="circular")
K = kernel.transform(X_train)  # Positive semidefinite Gram matrix
```

Numerical equivalence between `QuantumFidelityKernel.compute_kernel(x1, x2)` and $|\langle\phi(\mathbf{x}_1)|\phi(\mathbf{x}_2)\rangle|^2$ is verified to within float precision ($\Delta < 10^{-12}$).
