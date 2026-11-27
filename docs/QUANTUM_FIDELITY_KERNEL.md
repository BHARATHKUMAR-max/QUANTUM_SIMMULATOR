# Day 29: Quantum Fidelity Kernel

**Module:** `backend/quantum/quantum_kernel.py`  
**Test Suite:** `tests/test_quantum_kernel.py` (26 tests, 100% passing)  
**Demonstration Script:** `examples/quantum_fidelity_kernel_demo.py`  
**Generated Reports:** `reports/quantum_kernel/`  
**Hardware Notice:** Classical CPU simulation via PennyLane `default.qubit` statevector simulator.

---

## 1. Mathematical Definition & Core Principles

The **Quantum Fidelity Kernel** computes the squared overlap between two quantum states prepared by a parameterized quantum feature map:

$$K(x_i, x_j) = |\langle \phi(x_i) | \phi(x_j) \rangle|^2 = |\langle 0 | U_\phi(x_i)^\dagger U_\phi(x_j) | 0 \rangle|^2$$

Where:
- $x_i, x_j \in \mathbb{R}^n$ are classical feature vectors.
- $|\phi(x)\rangle = U_\phi(x)|0^{\otimes n}\rangle$ is the normalized quantum statevector in Hilbert space $\mathcal{H} = (\mathbb{C}^2)^{\otimes n}$.
- $K(x_i, x_j) \in [0, 1]$ is the fidelity (transition probability between the two quantum states).

### Distinct from Variational Quantum Classifiers (VQC)

It is critical to distinguish the **Quantum Fidelity Kernel** from the **Variational Quantum Classifier (VQC)**:

| Property | Variational Quantum Classifier (VQC) | Quantum Fidelity Kernel (QSVM) |
|---|---|---|
| **Ansatz** | Fixed data encoding + **trainable variational rotations** | **Fixed, non-trainable feature map** $U_\phi(x)$ |
| **Parameters** | Optimized via gradient descent (Adam) or COBYLA | **Zero trainable quantum parameters** |
| **Output** | Pauli-Z expectation values $\langle Z_i \rangle$ mapped to class probabilities | Pairwise quantum state transition probabilities $K(x_i, x_j)$ |
| **Optimization Space** | Non-convex parameter landscape (barren plateaus risk) | Convex quadratic programming in dual SVM formulation |
| **Training Pipeline** | Quantum circuit evaluated at every epoch for every batch | Quantum circuits evaluated once to construct the Gram matrix |

---

## 2. Quantum Feature Map Architecture

### 2.1 The ZZ Feature Map

The primary feature map implemented is the second-order Pauli expansion (ZZ feature map, Havlíček et al., *Nature* 2019):

$$U_\phi(x) = \left[ \left(\prod_{(i,j) \in E} e^{-i \phi_{ij}(x) Z_i Z_j}\right) \left(\prod_{i=0}^{n-1} R_Z(\phi_i(x)) H_i\right) \right]^{\text{reps}}$$

Where:
1. **Initial Superposition:** Hadamard gates $H^{\otimes n}$ create an equal superposition of all computational basis states.
2. **Single-Qubit Rotations:** $R_Z(\phi_i(x))$ where $\phi_i(x) = \text{rotation\_scaling} \cdot x_i$ (default scaling is $2.0$).
3. **Two-Qubit Entangling Interactions:** Controlled-Z interactions $e^{-i \phi_{ij}(x) Z_i Z_j}$ for all active qubit pairs $(i, j) \in E$.

### 2.2 Entanglement Topologies

Connectivity graph $E$ determines the entangling pairs:

- **Linear Entanglement (`entanglement="linear"`):**
  $$E = \{(0, 1), (1, 2), \dots, (n-2, n-1)\}$$
  Nearest-neighbor chain with $n-1$ two-qubit interactions per repetition.
- **Circular Entanglement (`entanglement="circular"`):**
  $$E = \{(0, 1), (1, 2), \dots, (n-2, n-1), (n-1, 0)\} \quad (\text{for } n \ge 3)$$
  Periodic boundary condition. For $n=2$, circular does not duplicate the single $(0, 1)$ connection.

### 2.3 Phase Interaction Functions

Two interaction formulas are supported:
- **`interaction_type="havlicek"` (Default):**
  $$\phi_{ij}(x) = 2.0 (\pi - x_i)(\pi - x_j)$$
  Captures non-linear feature correlations that are provably hard to estimate classically for specific constructed distributions.
- **`interaction_type="product"`:**
  $$\phi_{ij}(x) = 2.0 x_i x_j$$
  Standard bilinear feature product.

---

## 3. Circuit Implementation & Overlap Calculation

In PennyLane, each ZZ interaction is decomposed into elementary gates:

```
Wire i:  ─────●─────────────────────────●─────
              │                         │
Wire j:  ────X└─── RZ(phi_ij) ───X────
```

### Evaluation Strategies

Two mathematically equivalent evaluation methods are implemented:

1. **Statevector Overlap (Default for Gram Matrices):**
   Evaluates each sample once: $|\phi(x_k)\rangle = U_\phi(x_k)|0\rangle$.
   For $N$ samples, computing all states requires only $N$ quantum circuit evaluations.
   The entire Gram matrix is then computed via vectorized inner products:
   $$K_{ij} = |\langle\phi(x_i) | \phi(x_j)\rangle|^2 = |\Phi \Phi^\dagger|^2$$
   Execution time scales as $\mathcal{O}(N \cdot 2^n)$ rather than $\mathcal{O}(N^2 \cdot \text{circuit\_time})$.

2. **Adjoint Circuit Overlap:**
   Directly executes the transition probability circuit on device:
   $$|0\dots0\rangle \xrightarrow{U_\phi(x_j)} |\phi(x_j)\rangle \xrightarrow{U_\phi(x_i)^\dagger} U_\phi(x_i)^\dagger U_\phi(x_j)|0\dots0\rangle$$
   Measures the probability of the all-zero state $P(|0\dots0\rangle)$.
   Verified identical to statevector overlap to within $< 10^{-15}$.

---

## 4. Numerical Invariants & Verification

For any valid normalized quantum states, the kernel satisfies strict mathematical invariants:

| Property | Mathematical Invariant | Measured Value (from Demo) |
|---|---|---|
| **Self-Kernel (Diagonal)** | $K(x_i, x_i) = 1.0$ | Error: $0.00 \times 10^{0}$ |
| **Symmetry** | $K(x_i, x_j) = K(x_j, x_i)$ | $\max|K - K^T| = 0.00 \times 10^{0}$ |
| **Range Boundedness** | $0.0 \le K(x_i, x_j) \le 1.0$ | $[0.001186, 1.000000]$ |
| **Positive Semidefiniteness** | $\lambda_{\min}(K) \ge 0.0$ | $\lambda_{\min} = +0.52820317$ (PSD: True) |
| **Cross-Kernel Transpose** | $K(X_1, X_2) = K(X_2, X_1)^T$ | Error: $1.11 \times 10^{-16}$ |

### Why the Gram Matrix is Strictly Positive Semidefinite

Let $A_{ij} = \langle \phi(x_i) | \phi(x_j) \rangle$ be the state Gram matrix. As a matrix of inner products in Hilbert space $\mathcal{H}$, $A$ is positive semidefinite.

The fidelity kernel matrix entries are:
$$K_{ij} = |A_{ij}|^2 = A_{ij} \overline{A_{ij}} = (A \odot \overline{A})_{ij}$$

Where $\odot$ denotes the Hadamard (elementwise) matrix product. By the **Schur Product Theorem**, the Hadamard product of two positive semidefinite matrices is positive semidefinite. Therefore, $K(X, X)$ is guaranteed to be a valid Mercer kernel and positive semidefinite.

---

## 5. Usage in Upcoming Quantum Kernel SVM (Day 30+)

The `QuantumFidelityKernel` serves as the drop-in custom kernel function for `sklearn.svm.SVC`:

```python
from backend.quantum.quantum_kernel import QuantumFidelityKernel
from sklearn.svm import SVC

# 1. Instantiate quantum fidelity kernel
kernel = QuantumFidelityKernel(n_qubits=4, feature_map="zz", entanglement="linear")

# 2. Compute training Gram matrix
K_train = kernel.transform(X_train)

# 3. Train classical SVM using precomputed quantum kernel
svm = SVC(kernel="precomputed", C=1.0)
svm.fit(K_train, y_train)

# 4. Predict on test data using cross-kernel
K_test = kernel.compute_matrix(X_test, X_train)
y_pred = svm.predict(K_test)
```

---

## 6. Simulator Hardware Notice

All simulations in this project execute on classical CPUs via PennyLane `default.qubit` (pure Python) or `lightning.qubit` (C++ multithreaded). No GPU acceleration is utilized, and no quantum computational speedup over classical algorithms is claimed.
