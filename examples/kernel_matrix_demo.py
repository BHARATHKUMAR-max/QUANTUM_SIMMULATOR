"""
Kernel Matrix Generation Demo — Day 31
=======================================
Demonstrates quantum kernel matrix generation on a small Breast Cancer subset.

Usage:
    python examples/kernel_matrix_demo.py

Requirements:
    pip install scikit-learn pennylane numpy
"""

from __future__ import annotations

import sys
import json
import time
import math
from pathlib import Path

# Allow running directly from repository root
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from backend.quantum.quantum_kernel import QuantumFidelityKernel, QuantumKernelConfig
from backend.quantum.kernel_matrix import (
    DEFAULT_TRAIN_SAMPLE_CAP,
    KernelMatrixProgress,
    KernelMatrixResult,
    fit_and_generate_kernel_matrices,
    generate_kernel_matrices,
    validate_kernel_matrices,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

N_QUBITS = 4
N_FEATURES = N_QUBITS
N_TRAIN = 20
N_TEST = 10
RANDOM_STATE = 42
REPORT_DIR = REPO_ROOT / "reports" / "quantum_kernel"
REPORT_FILE = REPORT_DIR / "kernel_matrix_summary.json"

# ---------------------------------------------------------------------------
# 1. Load and prepare dataset
# ---------------------------------------------------------------------------

print("=" * 65)
print("  Day 31 — Quantum Kernel Matrix Generation Demo")
print("  Dataset: Breast Cancer Wisconsin (subset)")
print("=" * 65)
print()

data = load_breast_cancer()
X_raw, y = data.data, data.target

# Select top N_FEATURES (by variance) for a small experiment
variances = X_raw.var(axis=0)
top_idx = np.argsort(variances)[::-1][:N_FEATURES]
X_selected = X_raw[:, top_idx]

# Split before scaling (leakage-safe)
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_selected, y,
    train_size=N_TRAIN,
    test_size=N_TEST,
    random_state=RANDOM_STATE,
    stratify=y,
)

# Scale to [0, π] using training statistics only
scaler = MinMaxScaler(feature_range=(0, math.pi))
X_train = scaler.fit_transform(X_train_raw)
X_test = scaler.transform(X_test_raw)

print(f"  X_train shape : {X_train.shape}")
print(f"  X_test  shape : {X_test.shape}")
print(f"  n_qubits      : {N_QUBITS}")
print(f"  feature_map   : zz (ZZ entangling)")
print(f"  reps          : 1")
print(f"  entanglement  : linear")
print()

# ---------------------------------------------------------------------------
# 2. Build and fit quantum kernel
# ---------------------------------------------------------------------------

print("Building and fitting quantum kernel on X_train only …")
cfg = QuantumKernelConfig(
    n_qubits=N_QUBITS,
    feature_map="zz",
    reps=1,
    entanglement="linear",
)
kernel = QuantumFidelityKernel(cfg)
kernel.fit(X_train)
print("  Kernel fitted. (scaling parameters locked to X_train)")
print()

# ---------------------------------------------------------------------------
# 3. Progress callback
# ---------------------------------------------------------------------------

progress_log: list[str] = []

def on_progress(p: KernelMatrixProgress) -> None:
    pct = (p.completed / p.total * 100) if p.total > 0 else 0
    msg = f"  [{p.stage:20s}] {p.completed:3d}/{p.total:3d}  ({pct:5.1f}%)"
    progress_log.append(msg)
    print(msg)

# ---------------------------------------------------------------------------
# 4. Generate kernel matrices
# ---------------------------------------------------------------------------

print("Generating kernel matrices …")
print()
t0 = time.perf_counter()
result: KernelMatrixResult = generate_kernel_matrices(
    X_train,
    X_test,
    kernel,
    progress_callback=on_progress,
)
wall_time = time.perf_counter() - t0
print()

# ---------------------------------------------------------------------------
# 5. Display results
# ---------------------------------------------------------------------------

print("=" * 65)
print("  SHAPES")
print("=" * 65)
print(f"  K_train_train shape : {result.K_train_train.shape}  (n_train × n_train)")
print(f"  K_test_train  shape : {result.K_test_train.shape}  (n_test  × n_train)")
print()

print("=" * 65)
print("  STATISTICS — K_train_train")
print("=" * 65)
print(f"  min       : {result.K_train_train.min():.6f}")
print(f"  max       : {result.K_train_train.max():.6f}")
print(f"  mean      : {result.K_train_train.mean():.6f}")
print(f"  diagonal  : {np.diag(result.K_train_train).round(4)}")
print()

print("=" * 65)
print("  STATISTICS — K_test_train")
print("=" * 65)
print(f"  min  : {result.K_test_train.min():.6f}")
print(f"  max  : {result.K_test_train.max():.6f}")
print(f"  mean : {result.K_test_train.mean():.6f}")
print()

print("=" * 65)
print("  TIMING")
print("=" * 65)
print(f"  train matrix time : {result.training_matrix_time:.3f} s")
print(f"  test  matrix time : {result.test_matrix_time:.3f} s")
print(f"  total (module)    : {result.total_matrix_time:.3f} s")
print(f"  wall clock        : {wall_time:.3f} s")
print()

# ---------------------------------------------------------------------------
# 6. Validate
# ---------------------------------------------------------------------------

print("=" * 65)
print("  VALIDATION")
print("=" * 65)
vr = validate_kernel_matrices(
    result.K_train_train,
    result.K_test_train,
    n_train=result.n_train,
    n_test=result.n_test,
    raise_on_failure=False,
)
print(f"  Overall passed      : {vr.passed}")
print(f"  Symmetry OK         : {vr.training_symmetric}")
print(f"  Diagonal OK         : {vr.training_diagonal_unit}")
print(f"  Train finite OK     : {vr.training_finite}")
print(f"  Test  finite OK     : {vr.test_finite}")
print(f"  Train range [0,1]   : {vr.training_range_ok}")
print(f"  Test  range [0,1]   : {vr.test_range_ok}")
if vr.failures:
    for m in vr.failures:
        print(f"  ⚠  {m}")
print()

# ---------------------------------------------------------------------------
# 7. Save JSON summary report
# ---------------------------------------------------------------------------

REPORT_DIR.mkdir(parents=True, exist_ok=True)

summary = result.summary_dict()
# summary_dict already includes validation sub-key; add dataset context
summary["dataset"] = {
    "name": "breast_cancer",
    "n_train": N_TRAIN,
    "n_test": N_TEST,
    "n_features": N_FEATURES,
    "n_qubits": N_QUBITS,
    "feature_map": "zz",
    "reps": 1,
    "entanglement": "linear",
    "random_state": RANDOM_STATE,
}
summary["wall_time_seconds"] = round(wall_time, 4)
summary["progress_steps"] = len(progress_log)

with open(REPORT_FILE, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print(f"  JSON report saved → {REPORT_FILE}")
print()

# ---------------------------------------------------------------------------
# 8. Convenience wrapper demo
# ---------------------------------------------------------------------------

print("=" * 65)
print("  FIT-AND-GENERATE CONVENIENCE WRAPPER DEMO")
print("=" * 65)
print("  (Small 6-train / 3-test subset, n_qubits=2)")

rng = np.random.default_rng(99)
Xd_train = rng.uniform(0, math.pi, (6, 2))
Xd_test = rng.uniform(0, math.pi, (3, 2))
cfg2 = QuantumKernelConfig(n_qubits=2, feature_map="zz", reps=1)

# fit_and_generate returns (KernelMatrixResult, QuantumFidelityKernel)
r2, kern2 = fit_and_generate_kernel_matrices(Xd_train, Xd_test, cfg2)
print(f"  K_train_train shape : {r2.K_train_train.shape}")
print(f"  K_test_train  shape : {r2.K_test_train.shape}")
print(f"  Diagonal            : {np.diag(r2.K_train_train).round(4)}")
print(f"  Kernel type         : {type(kern2).__name__}")
print()

print("=" * 65)
print("  DONE — Day 31 kernel matrix generation demo complete.")
print("=" * 65)
