"""
examples/zz_feature_map_demo.py
===============================
Demonstration and circuit artifact generator for Day 30 ZZ Feature Map Architecture.

Generates:
  1. 2-qubit, reps=1, linear entanglement diagram (.png and .txt)
  2. 4-qubit, reps=2, linear entanglement diagram (.png and .txt)
  3. 4-qubit, reps=2, circular entanglement diagram (.png and .txt)

Outputs saved to:
  reports/quantum_kernel/circuits/
"""

import os
from pathlib import Path
import sys

# Ensure repository root is in Python path for direct execution
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from backend.quantum.feature_maps import (
    ZZFeatureMap,
    ZZFeatureMapConfig,
    get_entanglement_pairs,
)
from backend.quantum.quantum_kernel import QuantumFidelityKernel


def main() -> None:
    output_dir = Path("reports/quantum_kernel/circuits")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Day 30: ZZ Feature Map Architecture & Circuit Generation Demo")
    print("=" * 70)

    # -------------------------------------------------------------------------
    # Configuration 1: 2-Qubit, Reps=1, Linear Entanglement
    # -------------------------------------------------------------------------
    print("\n[1/3] Generating 2-Qubit, Reps=1, Linear Entanglement Circuit...")
    cfg_2q_lin = ZZFeatureMapConfig(
        n_qubits=2,
        reps=1,
        entanglement="linear",
        interaction_type="havlicek",
    )
    fm_2q_lin = ZZFeatureMap(cfg_2q_lin)
    x_2q = np.array([0.25, 0.75], dtype=float)

    path_2q = output_dir / "2qubit_reps1_linear"
    saved_png_2q = fm_2q_lin.save_circuit_visualization(path_2q, x=x_2q)
    print(f"  Saved diagram to: {saved_png_2q} (and .txt)")
    print(f"  Entanglement pairs: {fm_2q_lin.entanglement_pairs_}")
    print("  Text Circuit Diagram:\n")
    print(fm_2q_lin.draw(x_2q))

    # -------------------------------------------------------------------------
    # Configuration 2: 4-Qubit, Reps=2, Linear Entanglement
    # -------------------------------------------------------------------------
    print("\n[2/3] Generating 4-Qubit, Reps=2, Linear Entanglement Circuit...")
    cfg_4q_lin = ZZFeatureMapConfig(
        n_qubits=4,
        reps=2,
        entanglement="linear",
        interaction_type="havlicek",
    )
    fm_4q_lin = ZZFeatureMap(cfg_4q_lin)
    x_4q = np.array([0.1, 0.3, 0.5, 0.7], dtype=float)

    path_4q_lin = output_dir / "4qubit_reps2_linear"
    saved_png_4q_lin = fm_4q_lin.save_circuit_visualization(path_4q_lin, x=x_4q)
    print(f"  Saved diagram to: {saved_png_4q_lin} (and .txt)")
    print(f"  Entanglement pairs: {fm_4q_lin.entanglement_pairs_}")
    print("  Text Circuit Diagram:\n")
    print(fm_4q_lin.draw(x_4q))

    # -------------------------------------------------------------------------
    # Configuration 3: 4-Qubit, Reps=2, Circular Entanglement
    # -------------------------------------------------------------------------
    print("\n[3/3] Generating 4-Qubit, Reps=2, Circular Entanglement Circuit...")
    cfg_4q_circ = ZZFeatureMapConfig(
        n_qubits=4,
        reps=2,
        entanglement="circular",
        interaction_type="havlicek",
    )
    fm_4q_circ = ZZFeatureMap(cfg_4q_circ)

    path_4q_circ = output_dir / "4qubit_reps2_circular"
    saved_png_4q_circ = fm_4q_circ.save_circuit_visualization(path_4q_circ, x=x_4q)
    print(f"  Saved diagram to: {saved_png_4q_circ} (and .txt)")
    print(f"  Entanglement pairs: {fm_4q_circ.entanglement_pairs_}")
    print("  Text Circuit Diagram:\n")
    print(fm_4q_circ.draw(x_4q))

    # -------------------------------------------------------------------------
    # Numerical Fidelity Verification
    # -------------------------------------------------------------------------
    print("\n[Verification] Cross-Checking ZZFeatureMap with QuantumFidelityKernel...")
    x_sample_a = np.array([0.1, 0.2, 0.3, 0.4])
    x_sample_b = np.array([0.5, 0.6, 0.7, 0.8])

    kernel = QuantumFidelityKernel(
        n_qubits=4,
        reps=2,
        entanglement="circular",
        interaction_type="havlicek",
    )
    fidelity_kernel_val = kernel.compute_kernel(x_sample_a, x_sample_b)

    psi_a = fm_4q_circ.state(x_sample_a)
    psi_b = fm_4q_circ.state(x_sample_b)
    overlap_val = float(np.abs(np.vdot(psi_a, psi_b)) ** 2)

    print(f"  QuantumFidelityKernel.compute_kernel: {fidelity_kernel_val:.10f}")
    print(f"  ZZFeatureMap state overlap (|vdot|^2): {overlap_val:.10f}")
    assert abs(fidelity_kernel_val - overlap_val) < 1e-12, "Discrepancy detected!"
    print("  Numerical equivalence check: PASSED (diff < 1e-12)")

    print("\n" + "=" * 70)
    print("Day 30 Demonstration Completed Successfully!")
    print("All circuit artifacts generated in: reports/quantum_kernel/circuits/")
    print("=" * 70)


if __name__ == "__main__":
    main()
