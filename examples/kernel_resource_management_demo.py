"""Demonstration of Quantum Kernel Resource Management: Caps, Caching, and Guardrails.

Day 33 Deliverable for QML Benchmark Studio.
Demonstrates:
  1. Default training sample cap enforcement (200 samples) and overflow exception.
  2. Deterministic stratified subsampling with class balance preservation.
  3. Quantum kernel matrix caching:
     - Run 1: Cache Miss (computes via PennyLane quantum fidelity kernel).
     - Run 2: Cache Hit (loads instantly from disk, verifying timing isolation).
     - Run 3: Parameter Change Invalidation (reps=2 triggering Cache Miss).
  4. Memory estimation and guardrail checks.
  5. JSON summary report export.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

# Ensure repository root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.quantum import (
    DEFAULT_CACHE_DIR,
    DEFAULT_TRAIN_SAMPLE_CAP,
    KernelMatrixCache,
    KernelResourceConfig,
    QuantumFidelityKernel,
    QuantumKernelConfig,
    QuantumSVMClassifier,
    QuantumSVMConfig,
    apply_training_sample_cap,
    estimate_kernel_matrix_memory,
    generate_kernel_matrices,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("kernel_resource_demo")


def main() -> None:
    print("=" * 80)
    print(" DAY 33 — QUANTUM KERNEL CAPS, CACHING & RUNTIME GUARDRAILS DEMO")
    print("=" * 80)

    demo_dir = PROJECT_ROOT / "reports" / "quantum_kernel" / "cache" / "demo"
    if demo_dir.exists():
        shutil.rmtree(demo_dir)
    demo_dir.mkdir(parents=True, exist_ok=True)

    summary_data: dict = {
        "day": 33,
        "title": "Quantum Kernel Caps, Caching and Runtime Guardrails",
        "default_cap": DEFAULT_TRAIN_SAMPLE_CAP,
        "demonstrations": {},
    }

    # -------------------------------------------------------------------------
    # 1. Analytical Memory Estimation
    # -------------------------------------------------------------------------
    print("\n[1] Analytical Memory Estimation:")
    sizes = [(50, 10), (200, 40), (500, 100), (2000, 500)]
    mem_estimates = []
    for n_tr, n_te in sizes:
        est = estimate_kernel_matrix_memory(n_tr, n_te)
        mem_estimates.append(est)
        print(f"  - Train: {n_tr:4d}, Test: {n_te:4d} => "
              f"Train Mat: {est['train_matrix_mb']:6.3f} MB, "
              f"Test Mat: {est['test_matrix_mb']:6.3f} MB, "
              f"Total: {est['total_matrix_mb']:6.3f} MB")
    summary_data["demonstrations"]["memory_estimates"] = mem_estimates

    # -------------------------------------------------------------------------
    # 2. Sample Cap Enforcement & Exception Handling
    # -------------------------------------------------------------------------
    print("\n[2] Training Sample Cap Enforcement:")
    rng = np.random.RandomState(42)
    n_features = 4
    X_large = rng.uniform(0, 1, (250, n_features))
    y_large = rng.choice([0, 1], size=250)

    print(f"  Testing input with {len(X_large)} samples against default cap ({DEFAULT_TRAIN_SAMPLE_CAP})...")
    cap_exception_caught = False
    cap_error_msg = ""
    try:
        cfg_strict = KernelResourceConfig(train_sample_cap=200, overflow_strategy="error")
        apply_training_sample_cap(X_large, y_large, cfg_strict)
    except ValueError as e:
        cap_exception_caught = True
        cap_error_msg = str(e)
        print(f"  [PASS] Successfully caught expected ValueError:\n    '{cap_error_msg[:100]}...'")

    summary_data["demonstrations"]["cap_enforcement"] = {
        "overflow_samples": len(X_large),
        "cap": DEFAULT_TRAIN_SAMPLE_CAP,
        "exception_caught": cap_exception_caught,
        "error_message": cap_error_msg,
    }

    # -------------------------------------------------------------------------
    # 3. Deterministic Stratified Subsampling
    # -------------------------------------------------------------------------
    print("\n[3] Deterministic Stratified Subsampling:")
    # Create unbalanced dataset: 210 samples (140 class 0, 70 class 1 => 2:1 ratio)
    X_unbalanced = rng.uniform(0, 1, (210, n_features))
    y_unbalanced = np.array([0] * 140 + [1] * 70)

    cfg_subsample = KernelResourceConfig(
        train_sample_cap=60,
        overflow_strategy="stratified_subsample",
        random_state=42,
    )
    X_sub, y_sub, meta_sub = apply_training_sample_cap(X_unbalanced, y_unbalanced, cfg_subsample)

    orig_ratio = np.mean(y_unbalanced == 1)
    sub_ratio = np.mean(y_sub == 1)
    print(f"  Original count: {len(X_unbalanced)} (Class 0: 140, Class 1: 70, Pos ratio: {orig_ratio:.3f})")
    print(f"  Subsampled count: {len(X_sub)} (Class 0: {meta_sub['selected_class_distribution']['0']}, "
          f"Class 1: {meta_sub['selected_class_distribution']['1']}, Pos ratio: {sub_ratio:.3f})")
    print(f"  Selected indices sample: {meta_sub['selected_train_indices'][:10]}... "
          f"({len(meta_sub['selected_train_indices'])} total)")

    summary_data["demonstrations"]["subsampling"] = {
        "original_samples": len(X_unbalanced),
        "subsampled_samples": len(X_sub),
        "original_positive_ratio": orig_ratio,
        "subsampled_positive_ratio": sub_ratio,
        "class_proportions_preserved": bool(abs(orig_ratio - sub_ratio) < 0.05),
    }

    # -------------------------------------------------------------------------
    # 4. Quantum Kernel Matrix Caching & Invalidation Workflow
    # -------------------------------------------------------------------------
    print("\n[4] Quantum Kernel Matrix Caching Workflow:")
    cache = KernelMatrixCache(cache_dir=demo_dir, enabled=True)

    # Use a small dataset for fast simulation demo
    n_train, n_test = 15, 6
    X_train = rng.uniform(0.1, 0.9, (n_train, n_features))
    y_train = np.array([0] * 8 + [1] * 7)
    X_test = rng.uniform(0.1, 0.9, (n_test, n_features))
    y_test = np.array([0] * 3 + [1] * 3)

    kernel_cfg1 = QuantumKernelConfig(
        n_qubits=n_features,
        feature_map="zz",
        reps=1,
        entanglement="linear",
    )
    kernel1 = QuantumFidelityKernel(kernel_cfg1)
    kernel1.fit(X_train)

    res_cfg = KernelResourceConfig(train_sample_cap=200, enable_cache=True, cache_dir=str(demo_dir))

    # Run 1: Cache Miss
    print("  [Run 1] Generating matrices (Initial run - expecting Cache Miss)...")
    t0 = time.perf_counter()
    res1 = generate_kernel_matrices(X_train, X_test, kernel1, resource_config=res_cfg, cache=cache)
    t_run1 = time.perf_counter() - t0
    hit1 = res1.execution_metadata.get("cache_hit", False)
    print(f"    -> Cache Hit: {hit1}")
    print(f"    -> Total Wall Time: {t_run1:.4f}s")
    print(f"    -> Quantum Construction Time: {res1.total_matrix_time:.4f}s")

    # Run 2: Cache Hit
    print("  [Run 2] Generating matrices with identical inputs (expecting Cache Hit)...")
    t0 = time.perf_counter()
    res2 = generate_kernel_matrices(X_train, X_test, kernel1, resource_config=res_cfg, cache=cache)
    t_run2 = time.perf_counter() - t0
    hit2 = res2.execution_metadata.get("cache_hit", False)
    load_sec2 = res2.execution_metadata.get("cache_load_seconds", 0.0)
    print(f"    -> Cache Hit: {hit2}")
    print(f"    -> Total Wall Time: {t_run2:.4f}s")
    print(f"    -> Cache Load Time: {load_sec2:.4f}s")
    speedup = t_run1 / max(t_run2, 1e-6)
    print(f"    -> Speedup: {speedup:.1f}x faster using cache!")

    # Verify exact numerical match
    assert np.allclose(res1.K_train_train, res2.K_train_train)
    assert np.allclose(res1.K_test_train, res2.K_test_train)

    # Run 3: Cache Invalidation via Parameter Change (reps=2)
    print("  [Run 3] Changing kernel parameter (reps=2) (expecting Cache Miss)...")
    kernel_cfg2 = QuantumKernelConfig(
        n_qubits=n_features,
        feature_map="zz",
        reps=2,
        entanglement="linear",
    )
    kernel2 = QuantumFidelityKernel(kernel_cfg2)
    kernel2.fit(X_train)

    t0 = time.perf_counter()
    res3 = generate_kernel_matrices(X_train, X_test, kernel2, resource_config=res_cfg, cache=cache)
    t_run3 = time.perf_counter() - t0
    hit3 = res3.execution_metadata.get("cache_hit", False)
    print(f"    -> Cache Hit: {hit3}")
    print(f"    -> Total Wall Time: {t_run3:.4f}s")
    print(f"    -> Quantum Construction Time: {res3.total_matrix_time:.4f}s")

    summary_data["demonstrations"]["caching_workflow"] = {
        "run1_initial": {
            "cache_hit": hit1,
            "wall_time_s": t_run1,
            "construction_time_s": res1.total_matrix_time,
            "fingerprint": res1.execution_metadata.get("cache_key"),
        },
        "run2_cached": {
            "cache_hit": hit2,
            "wall_time_s": t_run2,
            "cache_load_time_s": load_sec2,
            "speedup_factor": speedup,
            "fingerprint": res2.execution_metadata.get("cache_key"),
        },
        "run3_invalidation": {
            "cache_hit": hit3,
            "wall_time_s": t_run3,
            "construction_time_s": res3.total_matrix_time,
            "fingerprint": res3.execution_metadata.get("cache_key"),
        },
    }

    # -------------------------------------------------------------------------
    # 5. QuantumSVMClassifier End-to-End with Caps and Cache
    # -------------------------------------------------------------------------
    print("\n[5] QuantumSVMClassifier Integration with Caps & Cache:")
    qsvm_cfg = QuantumSVMConfig(
        C=1.0,
        train_sample_cap=12,
        overflow_strategy="stratified_subsample",
        enable_cache=True,
        cache_dir=str(demo_dir),
        random_state=42,
    )
    clf = QuantumSVMClassifier(qsvm_cfg, kernel_config=kernel_cfg1)
    clf.fit(X_train, y_train)

    qsvm_result = clf.predict(X_test, y_test)
    y_pred = qsvm_result.y_pred

    meta = qsvm_result.metadata
    print("  Classifier fit and predict successful!")
    print(f"  Original train samples: {meta.get('original_train_samples')}")
    print(f"  Fitted train samples: {meta.get('actual_train_samples')}")
    print(f"  Subsampling applied: {meta.get('subsampling_applied')}")
    print(f"  Predictions: {y_pred.tolist()}")
    print(f"  SVM fit time: {qsvm_result.svm_fit_time_seconds:.4f}s")
    print(f"  Predict time: {qsvm_result.predict_time_seconds:.4f}s")
    print(f"  Total time: {qsvm_result.total_time_seconds:.4f}s")

    summary_data["demonstrations"]["qsvm_integration"] = {
        "original_train_samples": meta.get("original_train_samples"),
        "actual_train_samples": meta.get("actual_train_samples"),
        "subsampling_applied": meta.get("subsampling_applied"),
        "y_pred": [int(p) for p in y_pred],
        "svm_fit_time_seconds": qsvm_result.svm_fit_time_seconds,
        "predict_time_seconds": qsvm_result.predict_time_seconds,
        "total_time_seconds": qsvm_result.total_time_seconds,
    }

    # -------------------------------------------------------------------------
    # Save Report
    # -------------------------------------------------------------------------
    report_path = PROJECT_ROOT / "reports" / "quantum_kernel" / "kernel_resource_management_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)

    print(f"\n[DONE] Summary written to: {report_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
