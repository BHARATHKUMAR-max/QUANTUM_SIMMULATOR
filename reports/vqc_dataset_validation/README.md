# Day 28: VQC Dataset Validation Report

**Generated:** 2026-11-27T05:30:44.478035+00:00  
**Hardware:** Classical CPU Simulation via PennyLane `default.qubit`  
**Evaluation Engine:** `backend.quantum.vqc_evaluation`  
**Comparison Mode:** `matched_reduced`

---

## 1. Executive Summary

This report documents the end-to-end integration testing and empirical validation of the **Variational Quantum Classifier (VQC)** subsystem on two benchmark datasets:
1. **Breast Cancer Wisconsin Diagnostic**: Binary classification with 4 qubits and 4 reduced features.
2. **Wine**: Multiclass (3 classes) classification with 3 qubits, 3 reduced features, and classical softmax head.

Both experiments executed with strict **zero data leakage** (all standard scaling and mutual-information feature selection fitted exclusively on training partitions), **fixed split consistency** across initialization seeds `[42, 101, 202]`, and **single-forward-pass inference telemetry**.

---

## 2. Empirical Benchmark Results

| Dataset | Task | Qubits | Params (Q + Head = Total) | Train/Test N | Accuracy (mean ± std) | F1-Macro (mean ± std) | Mean Train Time | Mean Inf Time | Device Executions (Train / Inf) |
|---|---|---|---|---|---|---|---|---|---|
| **Breast Cancer** | Binary | 4 | 12 + 0 = 12 | 90 / 30 | 0.7556 ± 0.1018 | 0.7414 ± 0.0918 | 59.59s | 0.116s | 4860 / 30 |
| **Wine** | 3-Class | 3 | 9 + 12 = 21 | 90 / 30 | 0.7778 ± 0.0839 | 0.7348 ± 0.1614 | 35.47s | 0.089s | 4860 / 30 |

---

## 3. Training & Validation Loss Dynamics

- **Breast Cancer:** Loss curves saved to `breast_cancer_loss.png`. Smooth convergence under Adam (lr=0.01) across all seeds.
- **Wine:** Loss curves saved to `wine_loss.png`. Classical multiclass softmax head trained jointly with quantum parameters.

---

## 4. Key Architectural Guarantees Verified

1. **Leakage Elimination:** Preprocessor (`StandardScaler`) and supervised feature selector (`SelectKBest` with mutual information) were fitted strictly on `X_train`. Validation and test data never entered any fitted state.
2. **Fixed Split Consistency (`split_mode="fixed"`):** Dedicated `split_seed=42` was used to partition data once. All three initialization seeds (`42, 101, 202`) evaluated on the exact same test partition (`test_indices` identical).
3. **Probability & Label Semantics:**
   - Breast Cancer: Predicted probabilities shape `(30, 2)`, sum to 1.0, labels belong to `['benign', 'malignant']`.
   - Wine: Predicted probabilities shape `(30, 3)`, sum to 1.0, labels belong to `['class_0', 'class_1', 'class_2']`.
4. **Telemetry Fidelity:** Telemetry reflects PennyLane simulator `default.qubit` device executions (`telemetry_type="device_executions"`). Reused single forward pass for probability and label outputs.
5. **Persistence Integrity:** Full JSON serialization and deserialization verified via `VQCRepeatedExperimentResult.save_json()` and `load_json()`. All fields, training histories, timings, and metadata preserved intact.
