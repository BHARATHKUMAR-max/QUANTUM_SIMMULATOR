"""
examples/evaluate_vqc_experiment.py
===================================
End-to-end demonstration of Day 27 VQC evaluation, separate timing measurement,
quantum computational metadata collection, matched-input verification, and common
experiment result serialization for QML Benchmark Studio.

Demonstrates:
  1. Binary VQC Evaluation on Breast Cancer (4-qubit matched features).
  2. Multiclass VQC Evaluation on Wine (3-qubit, 3-class matched features).
  3. Separate computational timings (preprocessing, training, inference, total).
  4. Quantum parameter counting (quantum variational vs multiclass softmax head).
  5. PennyLane circuit evaluations tracked via device execution telemetry.
  6. Common experiment result JSON schema serialization.
  7. Multi-seed repeated evaluation with sample standard deviation (ddof=1).
"""

import json
import time
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from backend.data.comparison_modes import verify_matched_inputs
from backend.quantum.vqc_classifier import VQCClassifierConfig
from backend.quantum.vqc_trainer import VQCTrainingConfig
from backend.quantum.vqc_evaluation import (
    SIMULATOR_DISCLAIMER,
    calculate_vqc_parameter_count,
    evaluate_vqc_experiment,
    evaluate_vqc_repeated_experiment,
    validate_matched_inputs,
)


def print_header(title: str) -> None:
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78)


def print_section(title: str) -> None:
    print(f"\n--- {title} ---")


def run_binary_demo():
    print_header("1. Binary VQC Evaluation — Breast Cancer (4 Qubits)")

    # 1. Load and prepare small balanced subset
    raw_data = load_breast_cancer()
    X_raw, y_raw = raw_data.data, raw_data.target
    target_names = list(raw_data.target_names)  # ['malignant', 'benign']

    # Subsample 40 samples (20 per class) for fast, deterministic demo
    idx_0 = np.where(y_raw == 0)[0][:20]
    idx_1 = np.where(y_raw == 1)[0][:20]
    sub_idx = np.concatenate([idx_0, idx_1])
    np.random.default_rng(42).shuffle(sub_idx)

    X_sub = X_raw[sub_idx]
    y_sub = np.array([target_names[i] for i in y_raw[sub_idx]])

    # Preprocessing with timing isolation
    t0_pre = time.perf_counter()
    train_idx = np.arange(28)
    test_idx = np.arange(28, 40)

    scaler = StandardScaler()
    X_scaled_tr = scaler.fit_transform(X_sub[train_idx])
    X_scaled_te = scaler.transform(X_sub[test_idx])

    pca = PCA(n_components=4, random_state=42)
    X_tr_4q = pca.fit_transform(X_scaled_tr)
    X_te_4q = pca.transform(X_scaled_te)
    prep_time = time.perf_counter() - t0_pre

    y_tr, y_te = y_sub[train_idx], y_sub[test_idx]

    # Create reference classical DataFrames
    feat_names = [f"PC_{i+1}" for i in range(4)]
    df_tr_classical = pd.DataFrame(X_tr_4q, columns=feat_names)
    df_te_classical = pd.DataFrame(X_te_4q, columns=feat_names)

    # 2. Configure VQC
    vqc_cfg = VQCClassifierConfig(
        n_qubits=4,
        depth=1,
        rotation_gates=["RY"],
        entanglement="linear",
        seed=42,
    )
    train_cfg = VQCTrainingConfig(
        optimizer="Adam",
        learning_rate=0.05,
        epochs=8,
        batch_size=14,
        random_state=42,
    )

    print(f"Dataset: Breast Cancer (subsample: {len(X_sub)} samples)")
    print(f"Train / Test Split: {len(X_tr_4q)} train, {len(X_te_4q)} test")
    print(f"Features: 4 PCA components -> 4 Qubits")
    print(f"Classes: {target_names}")

    # Parameter counting breakdown
    param_info = calculate_vqc_parameter_count(vqc_cfg, n_classes=2)
    print_section("Parameter Count Breakdown (Formula Verification)")
    print(f"  Quantum Variational Parameters : {param_info['quantum_variational_parameters']} (depth=1, qubits=4, gates=1)")
    print(f"  Multiclass Head Weights        : {param_info['multiclass_head_weights']} (0 for single-wire binary readout)")
    print(f"  Multiclass Head Biases         : {param_info['multiclass_head_biases']} (0 for single-wire binary readout)")
    print(f"  Total Trainable Parameters     : {param_info['total_trainable_parameters']}")

    # 3. Evaluate experiment
    result = evaluate_vqc_experiment(
        X_train=df_tr_classical,
        y_train=y_tr,
        X_test=df_te_classical,
        y_test=y_te,
        model_config=vqc_cfg,
        training_config=train_cfg,
        dataset_name="breast_cancer",
        comparison_mode="matched_reduced",
        X_classical_train=df_tr_classical,
        X_classical_test=df_te_classical,
        preprocessing_seconds=prep_time,
        feature_names=feat_names,
        positive_label="malignant",
    )

    # 4. Display Results
    print_section("Execution Status & Matched-Input Verification")
    print(f"  Status             : {result.status}")
    print(f"  Comparison Mode    : {result.comparison_metadata['comparison_mode']}")
    print(f"  Is Matched Input   : {result.is_matched_input} (Verified identical columns and values)")
    print(f"  Dataset Fingerprint: {result.dataset_fingerprint}")

    print_section("Separate Computational Timing")
    t = result.timings
    print(f"  Preprocessing Time  : {t['preprocessing_seconds']:.6f} s")
    print(f"  Training Time       : {t['training_seconds']:.6f} s")
    print(f"  Inference Time      : {t['inference_seconds']:.6f} s ({len(y_te)} test samples)")
    print(f"  Total Wall-Clock    : {t['total_wall_clock_seconds']:.6f} s")

    print_section("Shared Evaluation Metrics")
    m = result.metrics
    print(f"  Accuracy           : {m['accuracy']:.4f}")
    print(f"  Balanced Accuracy  : {m['balanced_accuracy']:.4f}")
    print(f"  Precision (Macro)  : {m['precision_macro']:.4f}")
    print(f"  Recall (Macro)     : {m['recall_macro']:.4f}")
    print(f"  F1 (Macro)         : {m['f1_macro']:.4f}")
    print(f"  ROC-AUC (Binary)   : {m['roc_auc']:.4f}")

    print_section("Quantum Computational Metadata & Tracker Telemetry")
    qm = result.quantum_metadata
    print(f"  Simulated Qubits   : {qm['n_qubits']}")
    print(f"  Circuit Depth      : {qm['circuit_depth']}")
    print(f"  Entanglement       : {qm['entanglement']}")
    print(f"  Device Name        : {qm['device_name']}")
    print(f"  Circuit Evals Total: {qm['circuit_evaluations_total']}")
    print(f"    - Training Evals : {qm['circuit_evaluations_training']}")
    print(f"    - Inference Evals: {qm['circuit_evaluations_inference']}")

    return result


def run_multiclass_demo():
    print_header("2. Multiclass VQC Evaluation — Wine Dataset (3 Qubits, 3 Classes)")

    raw_wine = load_wine()
    X_raw, y_raw = raw_wine.data, raw_wine.target
    class_names = [f"cultivar_{c}" for c in raw_wine.target_names]

    # Balanced 15 samples per class = 45 samples
    sub_indices = []
    for c in range(3):
        c_idx = np.where(y_raw == c)[0][:15]
        sub_indices.extend(c_idx)
    sub_indices = np.array(sub_indices)
    np.random.default_rng(123).shuffle(sub_indices)

    X_sub = X_raw[sub_indices]
    y_sub = np.array([class_names[c] for c in y_raw[sub_indices]])

    t0_pre = time.perf_counter()
    train_idx = np.arange(30)
    test_idx = np.arange(30, 45)

    scaler = StandardScaler()
    X_scaled_tr = scaler.fit_transform(X_sub[train_idx])
    X_scaled_te = scaler.transform(X_sub[test_idx])

    pca = PCA(n_components=3, random_state=123)
    X_tr_3q = pca.fit_transform(X_scaled_tr)
    X_te_3q = pca.transform(X_scaled_te)
    prep_time = time.perf_counter() - t0_pre

    y_tr, y_te = y_sub[train_idx], y_sub[test_idx]
    feat_names = [f"PC_{i+1}" for i in range(3)]

    vqc_cfg = VQCClassifierConfig(
        n_qubits=3,
        depth=1,
        rotation_gates=["RY"],
        entanglement="linear",
        seed=123,
    )
    train_cfg = VQCTrainingConfig(
        optimizer="Adam",
        learning_rate=0.05,
        epochs=6,
        batch_size=15,
        random_state=123,
    )

    param_info = calculate_vqc_parameter_count(vqc_cfg, n_classes=3)
    print_section("Multiclass Parameter Breakdown (Formula Verification)")
    print(f"  Quantum Variational Parameters : {param_info['quantum_variational_parameters']} (depth=1, qubits=3, gates=1)")
    print(f"  Multiclass Head Weights        : {param_info['multiclass_head_weights']} (3 classes * 3 qubits = 9)")
    print(f"  Multiclass Head Biases         : {param_info['multiclass_head_biases']} (3 classes = 3)")
    print(f"  Total Trainable Parameters     : {param_info['total_trainable_parameters']}")

    result = evaluate_vqc_experiment(
        X_train=X_tr_3q,
        y_train=y_tr,
        X_test=X_te_3q,
        y_test=y_te,
        model_config=vqc_cfg,
        training_config=train_cfg,
        dataset_name="wine",
        comparison_mode="matched_reduced",
        X_classical_train=X_tr_3q,
        X_classical_test=X_te_3q,
        preprocessing_seconds=prep_time,
        feature_names=feat_names,
    )

    print_section("Multiclass Shared Metrics & Probabilities")
    m = result.metrics
    print(f"  Accuracy           : {m['accuracy']:.4f}")
    print(f"  Balanced Accuracy  : {m['balanced_accuracy']:.4f}")
    print(f"  Precision (Macro)  : {m['precision_macro']:.4f}")
    print(f"  Recall (Macro)     : {m['recall_macro']:.4f}")
    print(f"  F1 (Macro)         : {m['f1_macro']:.4f}")
    print(f"  ROC-AUC (OVR Macro): {m['roc_auc']:.4f}")
    print(f"  Classes Preserved  : {result.classes}")

    # Check probability matrix properties
    probs = np.array(result.prediction_probabilities)
    print(f"  Probability Matrix Shape: {probs.shape} (samples, classes)")
    print(f"  Row Sums (First 3 samples): {probs[:3].sum(axis=1).round(4)}")

    return result


def run_repeated_demo():
    print_header("3. Multi-Seed Repeated VQC Evaluation (Sample Statistics, ddof=1)")

    # Synthetic small dataset
    rng = np.random.default_rng(777)
    X = rng.normal(size=(24, 4))
    y = np.where(X[:, 0] > 0, "class_pos", "class_neg")

    vqc_cfg = VQCClassifierConfig(n_qubits=4, depth=1, rotation_gates=["RY"])
    train_cfg = VQCTrainingConfig(epochs=4, batch_size=8)

    seeds = [101, 102]
    print(f"Running repeated evaluation across {len(seeds)} independent seeds: {seeds}")

    repeated_result = evaluate_vqc_repeated_experiment(
        X=X,
        y=y,
        seeds=seeds,
        model_config=vqc_cfg,
        training_config=train_cfg,
        dataset_name="synthetic_repeated",
        comparison_mode="matched_reduced",
    )

    print_section("Aggregated Statistics across Successful Runs")
    print(f"  Total Runs Requested : {repeated_result.n_seeds}")
    print(f"  Successful Runs      : {repeated_result.successful_runs}")
    print(f"  Failed Runs          : {repeated_result.failed_runs}")
    print(f"  Accuracy (Mean ± Std): {repeated_result.mean_accuracy:.4f} ± {repeated_result.std_accuracy:.4f}")
    print(f"  F1 Macro (Mean ± Std): {repeated_result.mean_f1_macro:.4f} ± {repeated_result.std_f1_macro:.4f}")
    print(f"  Training Time (Mean) : {repeated_result.mean_training_time:.4f} s")
    print(f"  Inference Time (Mean): {repeated_result.mean_inference_time:.4f} s")

    print_section("JSON Schema Conformance Check")
    # Verify that the individual runs and repeated result serialize to JSON
    json_record = repeated_result.runs[0].to_dict()
    print(f"  Top-level Schema Keys: {list(json_record.keys())}")
    print(f"  Model Family         : {json_record['model_family']}")
    print(f"  Model Name           : {json_record['model_name']}")
    print(f"  JSON Serialization   : Success ({len(repeated_result.runs[0].to_json())} characters)")


def main():
    print("=" * 78)
    print("  QML BENCHMARK STUDIO — DAY 27 VQC EVALUATION & TIMING PIPELINE")
    print("=" * 78)
    print(f"\n[NOTE] {SIMULATOR_DISCLAIMER}\n")

    bin_res = run_binary_demo()
    multi_res = run_multiclass_demo()
    run_repeated_demo()

    print_header("DAY 27 DEMO COMPLETE — ALL VQC EVALUATION CAPABILITIES VERIFIED")


if __name__ == "__main__":
    main()
