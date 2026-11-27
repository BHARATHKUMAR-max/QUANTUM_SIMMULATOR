# Day 29: Quantum Fidelity Kernel Demonstration Report

**Generated:** 2026-11-27T05:58:41.219934+00:00  
**Device:** PennyLane `default.qubit` (Classical Quantum Circuit Simulator)  
**Kernel Definition:** $K(x_i, x_j) = |\langle\phi(x_i)|\phi(x_j)\rangle|^2 = |\langle 0| U_\phi(x_i)^\dagger U_\phi(x_j) |0\rangle|^2$

---

## 1. Measured Numerical Verification

| Property | Target Value / Tolerance | Measured Value | Status |
|---|---|---|---|
| **Self-Kernel Diagonal $K(x_i, x_i)$** | $1.0 \pm 1\times 10^{-8}$ | Error: 0.00e+00 | ✅ Verified |
| **Gram Matrix Symmetry $\max|K - K^T|$** | $\le 1\times 10^{-8}$ | Error: 0.00e+00 | ✅ Verified |
| **Numerical Range $K(x_i, x_j)$** | $[0.0, 1.0]$ | [0.001186, 1.000000] | ✅ Verified |
| **Positive Semidefiniteness (PSD)** | Min Eigenvalue $\ge -1\times 10^{-10}$ | 0.52820317 | ✅ Verified |
| **Cross-Kernel Symmetry $\max|K_{12} - K_{21}^T|$** | $\le 1\times 10^{-8}$ | Error: 1.11e-16 | ✅ Verified |

---

## 2. Timing & Execution Performance

- **2-Qubit Single-Pair Evaluation:** 13.86 ms
- **4-Qubit Gram Matrix (15×15, 225 pairs):** 87.20 ms
- **4-Qubit Cross-Kernel (8×15, 120 pairs):** 211.19 ms

---

## 3. Mathematical Foundations

1. **Feature Map:** Second-order Pauli expansion (ZZ feature map) with Hadamard superposition, single-qubit $R_Z(2 x_i)$ rotations, and two-qubit $CNOT \to R_Z(2(\pi - x_i)(\pi - x_j)) \to CNOT$ interactions.
2. **Gram Matrix PSD Guarantee:** By the **Schur Product Theorem**, the elementwise (Hadamard) product of two positive semidefinite matrices is positive semidefinite. Since the quantum state Gram matrix $A_{ij} = \langle\phi(x_i)|\phi(x_j)\rangle$ is positive semidefinite, $K_{ij} = |A_{ij}|^2 = A_{ij} \overline{A_{ij}}$ is strictly positive semidefinite.
