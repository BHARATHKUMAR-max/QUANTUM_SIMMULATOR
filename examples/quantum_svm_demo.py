"""
Quantum Kernel SVM Demo — Day 32
==================================
Demonstrates the full QKSVM pipeline on two datasets:
  A. Breast Cancer — binary classification
  B. Wine — multiclass (3-class) classification

Usage:
    python examples/quantum_svm_demo.py

Requires:
    pip install scikit-learn pennylane numpy
"""

from __future__ import annotations

import sys
import json
import math
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from backend.quantum.quantum_kernel import QuantumFidelityKernel, QuantumKernelConfig
from backend.quantum.kernel_matrix import generate_kernel_matrices, validate_kernel_matrices
from backend.quantum.quantum_svm import QuantumSVMClassifier, QuantumSVMConfig, SIMULATOR_DISCLAIMER

REPORT_DIR = REPO_ROOT / "reports" / "quantum_kernel"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def print_header(title: str) -> None:
    print("\n" + "=" * 65)
    print(f"  {title}")
    print("=" * 65)


def print_metrics(result) -> None:
    m = result.evaluation
    t = result.to_dict()["timing"]
    print(f"  Accuracy          : {m.accuracy:.4f}" if m.accuracy is not None else "  Accuracy          : N/A")
    print(f"  Balanced Accuracy : {m.balanced_accuracy:.4f}" if m.balanced_accuracy is not None else "  Balanced Accuracy : N/A")
    print(f"  F1 Macro          : {m.f1_macro:.4f}" if m.f1_macro is not None else "  F1 Macro          : N/A")
    roc = m.roc_auc if m.roc_auc is not None else m.roc_auc_ovr_macro
    print(f"  ROC-AUC           : {roc:.4f}" if roc is not None else "  ROC-AUC           : N/A")
    print(f"  Classes           : {result.classes}")
    print(f"  n_train           : {result.n_train}")
    print(f"  n_test            : {result.n_test}")
    print(f"  n_qubits          : {result.n_qubits}")
    print(f"  Support vectors   : {result.support_vectors_count}")
    print()
    print(f"  Kernel train time : {t['kernel_train_matrix_seconds']:.3f} s" if t['kernel_train_matrix_seconds'] is not None else "  Kernel train time : N/A")
    print(f"  Kernel test time  : {t['kernel_test_matrix_seconds']:.3f} s" if t['kernel_test_matrix_seconds'] is not None else "  Kernel test time  : N/A")
    print(f"  Total kernel time : {t['total_kernel_seconds']:.3f} s" if t.get('total_kernel_seconds') is not None else "  Total kernel time : N/A")
    print(f"  SVM fit time      : {t['svm_fit_seconds']:.4f} s")
    print(f"  Predict time      : {t['predict_seconds']:.4f} s")
    print(f"  SVM total time    : {t['svm_total_seconds']:.4f} s" if t.get('svm_total_seconds') is not None else "  SVM total time    : N/A")
    print(f"  Total exp time    : {t['total_experiment_seconds']:.3f} s" if t.get('total_experiment_seconds') is not None else f"  Total exp time    : {t['total_seconds']:.3f} s")


# =============================================================================
# Experiment A — Breast Cancer (binary)
# =============================================================================

print_header("Day 32 — Quantum Kernel SVM Demo")
print(f"  {SIMULATOR_DISCLAIMER}")

print_header("Experiment A — Breast Cancer (Binary, 4 qubits)")

data = load_breast_cancer()
X_raw, y_bc = data.data, data.target

# Select 4 features with highest variance
var_idx = np.argsort(X_raw.var(axis=0))[::-1][:4]
X_bc = X_raw[:, var_idx]

# Small stratified subset
X_bc_tr_raw, X_bc_te_raw, y_bc_tr, y_bc_te = train_test_split(
    X_bc, y_bc, train_size=20, test_size=10, random_state=42, stratify=y_bc
)

# Leakage-safe scaling
scaler_bc = MinMaxScaler(feature_range=(0, math.pi))
X_bc_tr = scaler_bc.fit_transform(X_bc_tr_raw)
X_bc_te = scaler_bc.transform(X_bc_te_raw)

print(f"  X_train : {X_bc_tr.shape}, X_test : {X_bc_te.shape}")
print(f"  Classes : {np.unique(y_bc_tr).tolist()}")
print(f"  Config  : ZZ feature map, 4 qubits, linear entanglement, C=1.0")
print()

# Build kernel
kc_bc = QuantumKernelConfig(n_qubits=4, feature_map="zz", reps=1, entanglement="linear")
kernel_bc = QuantumFidelityKernel(kc_bc)
kernel_bc.fit(X_bc_tr)

# Generate kernel matrices
print("  Generating kernel matrices …")
km_bc = generate_kernel_matrices(X_bc_tr, X_bc_te, kernel_bc)
print(f"  K_train_train : {km_bc.K_train_train.shape}")
print(f"  K_test_train  : {km_bc.K_test_train.shape}")
vr_bc = validate_kernel_matrices(km_bc.K_train_train, km_bc.K_test_train, n_train=20, n_test=10)
print(f"  Validation    : {'PASSED' if vr_bc.passed else 'FAILED'}")
print()

# Fit SVM
svm_cfg_bc = QuantumSVMConfig(C=1.0, probability=False)
clf_bc = QuantumSVMClassifier(svm_cfg_bc, kc_bc)
clf_bc.fit_precomputed(km_bc.K_train_train, y_bc_tr)
result_bc = clf_bc.predict_precomputed(km_bc.K_test_train, y_bc_te, kernel_result=km_bc)

print_header("Experiment A — Results")
print_metrics(result_bc)

# Save report
report_bc = result_bc.to_dict()
report_bc["dataset"] = "breast_cancer"
report_bc["kernel_matrix_shapes"] = {
    "K_train_train": list(km_bc.K_train_train.shape),
    "K_test_train": list(km_bc.K_test_train.shape),
}
with open(REPORT_DIR / "quantum_svm_breast_cancer.json", "w") as f:
    json.dump(report_bc, f, indent=2)
print(f"\n  Report saved → {REPORT_DIR / 'quantum_svm_breast_cancer.json'}")

# =============================================================================
# Experiment B — Wine (multiclass, 3 qubits)
# =============================================================================

print_header("Experiment B — Wine (3-class, 3 qubits)")

wine = load_wine()
X_wine_raw, y_wine = wine.data, wine.target

# Select 3 features with highest variance
var_idx_w = np.argsort(X_wine_raw.var(axis=0))[::-1][:3]
X_wine = X_wine_raw[:, var_idx_w]

# Small stratified subset (need at least 3 of each class)
X_wine_tr_raw, X_wine_te_raw, y_wine_tr, y_wine_te = train_test_split(
    X_wine, y_wine, train_size=18, test_size=9, random_state=42, stratify=y_wine
)

scaler_wine = MinMaxScaler(feature_range=(0, math.pi))
X_wine_tr = scaler_wine.fit_transform(X_wine_tr_raw)
X_wine_te = scaler_wine.transform(X_wine_te_raw)

print(f"  X_train : {X_wine_tr.shape}, X_test : {X_wine_te.shape}")
print(f"  Classes : {np.unique(y_wine_tr).tolist()}")
print(f"  Config  : ZZ feature map, 3 qubits, linear entanglement, C=1.0, probability=True")
print()

kc_wine = QuantumKernelConfig(n_qubits=3, feature_map="zz", reps=1, entanglement="linear")
kernel_wine = QuantumFidelityKernel(kc_wine)
kernel_wine.fit(X_wine_tr)

print("  Generating kernel matrices …")
km_wine = generate_kernel_matrices(X_wine_tr, X_wine_te, kernel_wine)
print(f"  K_train_train : {km_wine.K_train_train.shape}")
print(f"  K_test_train  : {km_wine.K_test_train.shape}")
vr_wine = validate_kernel_matrices(
    km_wine.K_train_train, km_wine.K_test_train, n_train=18, n_test=9
)
print(f"  Validation    : {'PASSED' if vr_wine.passed else 'FAILED'}")
print()

# probability=True for multiclass ROC-AUC
svm_cfg_wine = QuantumSVMConfig(C=1.0, probability=True)
clf_wine = QuantumSVMClassifier(svm_cfg_wine, kc_wine)
clf_wine.fit_precomputed(km_wine.K_train_train, y_wine_tr)
result_wine = clf_wine.predict_precomputed(
    km_wine.K_test_train, y_wine_te, kernel_result=km_wine
)

print_header("Experiment B — Results")
print_metrics(result_wine)

# Save report
report_wine = result_wine.to_dict()
report_wine["dataset"] = "wine"
report_wine["kernel_matrix_shapes"] = {
    "K_train_train": list(km_wine.K_train_train.shape),
    "K_test_train": list(km_wine.K_test_train.shape),
}
with open(REPORT_DIR / "quantum_svm_wine.json", "w") as f:
    json.dump(report_wine, f, indent=2)
print(f"\n  Report saved → {REPORT_DIR / 'quantum_svm_wine.json'}")

# =============================================================================
# Summary
# =============================================================================

print_header("Summary")
print(f"  Breast Cancer accuracy : {result_bc.evaluation.accuracy:.4f}" if result_bc.evaluation.accuracy else "  Breast Cancer accuracy : N/A")
print(f"  Wine          accuracy : {result_wine.evaluation.accuracy:.4f}" if result_wine.evaluation.accuracy else "  Wine          accuracy : N/A")
print()
print("  NOTE: These are simulation results on PennyLane default.qubit.")
print("  No quantum speedup is claimed. Dataset subsets are too small for")
print("  statistical significance. Results are for integration validation only.")
print_header("DONE — Day 32 Quantum Kernel SVM Demo Complete")
