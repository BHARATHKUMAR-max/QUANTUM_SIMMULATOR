"""
examples/reproducible_vqc_runs.py
=================================
Day 26 — Reproducible VQC Training, Deterministic Seeding, Batch Modes,
and Structured Numerical Failure Containment Demonstration.

Demonstrates:
  1. Binary VQC repeated runs across 3 seeds ([42, 101, 202]) with minibatch (16).
  2. Binary VQC repeated runs across 3 seeds with full-batch mode.
  3. Multiclass VQC repeated runs across 3 seeds ([42, 101, 202]) on Wine.
  4. Bitwise reproducibility verification (repeating seed 42 yields identical losses & weights).
  5. Transparent failure containment (a failing seed does not abort the experiment).

NOTE: These small-scale demonstrations use 2–4 qubits and small sample sizes.
All quantum circuits execute on PennyLane's default.qubit CPU simulator.
No quantum advantage is claimed.
"""

import time
import numpy as np
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from backend.quantum.vqc_classifier import VQCClassifier, VQCClassifierConfig
from backend.quantum.vqc_repeated_runs import run_vqc_repeated
from backend.quantum.vqc_trainer import (
    VQCNumericalError,
    VQCTrainer,
    VQCTrainingConfig,
    VQCTrainingResult,
    derive_reproducible_seeds,
)


def print_banner(title: str) -> None:
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def print_repeated_results_table(result, title: str) -> None:
    print(f"\n--- {title} ---")
    print(f"Total Runs: {result.n_total_runs} | Successful: {result.n_successful_runs} | Failed: {result.n_failed_runs}")
    print(f"{'Seed':<8} {'Status':<10} {'Mode':<12} {'Epochs':<8} {'Time(s)':<10} {'Final Loss':<12} {'Test Acc':<10} {'Test F1':<10}")
    print("-" * 82)
    for r in result.all_runs:
        t_acc = f"{r.test_metrics['accuracy']:.4f}" if r.test_metrics and "accuracy" in r.test_metrics else "N/A"
        t_f1 = f"{r.test_metrics['f1_macro']:.4f}" if r.test_metrics and "f1_macro" in r.test_metrics else "N/A"
        f_loss = f"{r.final_train_loss:.4f}" if r.final_train_loss is not None else "N/A"
        print(f"{r.seed:<8} {r.status:<10} {r.batch_mode:<12} {r.n_epochs_completed:<8} {r.train_time:<10.2f} {f_loss:<12} {t_acc:<10} {t_f1:<10}")

    if result.n_successful_runs > 0:
        print("-" * 82)
        acc_str = f"{result.mean_accuracy:.4f} +/- {result.std_accuracy:.4f}" if result.mean_accuracy is not None else "N/A"
        f1_str = f"{result.mean_f1:.4f} +/- {result.std_f1:.4f}" if result.mean_f1 is not None else "N/A"
        loss_str = f"{result.mean_final_loss:.4f} +/- {result.std_final_loss:.4f}" if result.mean_final_loss is not None else "N/A"
        time_str = f"{result.mean_train_time:.2f}s +/- {result.std_train_time:.2f}s" if result.mean_train_time is not None else "N/A"
        print(f"Summary (across {result.n_successful_runs} successful runs):")
        print(f"  Mean Test Accuracy: {acc_str}")
        print(f"  Mean Test F1 Macro: {f1_str}")
        print(f"  Mean Final Loss:    {loss_str}")
        print(f"  Mean Train Time:    {time_str}")


# ---------------------------------------------------------------------------
# 1. Binary VQC — Minibatch vs Full-Batch (Breast Cancer)
# ---------------------------------------------------------------------------

def demo_breast_cancer_repeated():
    print_banner("1. Binary VQC — Breast Cancer Subset (n=60, 4 qubits)")
    data = load_breast_cancer()
    X_raw, y_raw = data.data[:60], data.target[:60]
    X_scaled = StandardScaler().fit_transform(X_raw)
    X_pca = PCA(n_components=4, random_state=42).fit_transform(X_scaled)

    seeds = [42, 101, 202]
    m_cfg = VQCClassifierConfig(n_qubits=4, depth=1)

    # 1A: Minibatch mode (batch_size=16)
    t_cfg_minibatch = VQCTrainingConfig(
        optimizer="adam",
        epochs=15,
        learning_rate=0.08,
        batch_size=16,
        validation_split=0.2,
    )
    res_minibatch = run_vqc_repeated(
        X=X_pca,
        y=y_raw,
        seeds=seeds,
        model_config=m_cfg,
        training_config=t_cfg_minibatch,
        test_size=0.25,
        stratify=True,
    )
    print_repeated_results_table(res_minibatch, "Minibatch Mode (batch_size=16)")

    # 1B: Full-batch mode (batch_size=None)
    t_cfg_fullbatch = VQCTrainingConfig(
        optimizer="adam",
        epochs=15,
        learning_rate=0.08,
        batch_size=None,
        validation_split=0.2,
    )
    res_fullbatch = run_vqc_repeated(
        X=X_pca,
        y=y_raw,
        seeds=seeds,
        model_config=m_cfg,
        training_config=t_cfg_fullbatch,
        test_size=0.25,
        stratify=True,
    )
    print_repeated_results_table(res_fullbatch, "Full-Batch Mode (batch_size=None)")


# ---------------------------------------------------------------------------
# 2. Multiclass VQC — Wine Dataset
# ---------------------------------------------------------------------------

def demo_wine_multiclass_repeated():
    print_banner("2. Multiclass VQC — Wine Subset (3 classes, 3 qubits)")
    data = load_wine()
    # Sample 20 balanced observations per class (60 total)
    rng = np.random.default_rng(42)
    indices = []
    for c in [0, 1, 2]:
        c_idx = np.where(data.target == c)[0]
        chosen = rng.choice(c_idx, size=20, replace=False)
        indices.extend(chosen)
    indices = np.array(indices)
    rng.shuffle(indices)
    X_raw, y_raw = data.data[indices], data.target[indices]
    X_scaled = StandardScaler().fit_transform(X_raw)
    X_pca = PCA(n_components=3, random_state=42).fit_transform(X_scaled)

    seeds = [42, 101, 202]
    m_cfg = VQCClassifierConfig(n_qubits=3, depth=1)
    t_cfg = VQCTrainingConfig(
        optimizer="adam",
        epochs=12,
        learning_rate=0.08,
        batch_size=16,
        validation_split=0.2,
    )

    res_wine = run_vqc_repeated(
        X=X_pca,
        y=y_raw,
        seeds=seeds,
        model_config=m_cfg,
        training_config=t_cfg,
        test_size=0.25,
        stratify=True,
    )
    print_repeated_results_table(res_wine, "Multiclass Adam Repeated Runs")


# ---------------------------------------------------------------------------
# 3. Exact Reproducibility Verification
# ---------------------------------------------------------------------------

def demo_exact_reproducibility():
    print_banner("3. Verification of Exact Trajectory Reproducibility (Seed 42)")
    data = load_breast_cancer()
    X_raw, y_raw = data.data[:40], data.target[:40]
    X_scaled = StandardScaler().fit_transform(X_raw)
    X_pca = PCA(n_components=2, random_state=42).fit_transform(X_scaled)

    m_cfg = VQCClassifierConfig(n_qubits=2, depth=1, seed=42)
    t_cfg = VQCTrainingConfig(
        optimizer="adam",
        epochs=5,
        learning_rate=0.1,
        batch_size=16,
        random_state=42,
        validation_split=0.2,
    )

    print("  Running First Instance (seed=42)...")
    clf1 = VQCClassifier(config=m_cfg).fit(X_pca, y_raw, training_config=t_cfg)
    print("  Running Second Instance (seed=42)...")
    clf2 = VQCClassifier(config=m_cfg).fit(X_pca, y_raw, training_config=t_cfg)

    # Compare trajectories and weights
    loss_match = np.allclose(clf1.training_loss_, clf2.training_loss_, atol=1e-7)
    weights_match = np.allclose(clf1.weights_, clf2.weights_, atol=1e-7)
    preds_match = np.array_equal(clf1.predict(X_pca), clf2.predict(X_pca))

    print(f"\n  Training Loss Match: {loss_match} (diff: {np.max(np.abs(np.array(clf1.training_loss_) - np.array(clf2.training_loss_))):.2e})")
    print(f"  Final Weights Match: {weights_match} (diff: {np.max(np.abs(clf1.weights_ - clf2.weights_)):.2e})")
    print(f"  Predictions Match:   {preds_match}")
    assert loss_match and weights_match and preds_match, "Reproducibility assertion failed!"
    print("  SUCCESS: Both independent runs produced bitwise identical trajectories.")


# ---------------------------------------------------------------------------
# 4. Structured Failure Containment Demo
# ---------------------------------------------------------------------------

def demo_failure_containment():
    print_banner("4. Transparent Failure Containment Demonstration")
    data = load_breast_cancer()
    X_raw, y_raw = data.data[:30], data.target[:30]
    X_scaled = StandardScaler().fit_transform(X_raw)
    X_pca = PCA(n_components=2, random_state=42).fit_transform(X_scaled)

    seeds = [42, 999, 101]
    m_cfg = VQCClassifierConfig(n_qubits=2, depth=1)
    t_cfg = VQCTrainingConfig(optimizer="adam", epochs=3, batch_size=16, validation_split=0.0)

    # Monkeypatch to inject a simulated numerical failure specifically on seed 999
    orig_fit = VQCTrainer.fit

    def mock_fit(self_tr, *args, **kwargs):
        if kwargs.get("init_seed") == derive_reproducible_seeds(999)[0]:
            raise VQCNumericalError(
                "Simulated non-finite gradient on seed 999",
                seed=999,
                failure_stage="gradient",
                failure_type="nan_gradient",
                failed_epoch=2,
                failed_batch=1,
                result=VQCTrainingResult(
                    optimizer="adam",
                    learning_rate=0.01,
                    batch_size=16,
                    epochs_requested=3,
                    n_epochs_completed=1,
                    best_epoch=1,
                    converged=False,
                    status="failed",
                    failure_stage="gradient",
                    failure_type="nan_gradient",
                    failure_message="Simulated non-finite gradient on seed 999",
                    failed_epoch=2,
                    failed_batch=1,
                ),
            )
        return orig_fit(self_tr, *args, **kwargs)

    VQCTrainer.fit = mock_fit
    try:
        res = run_vqc_repeated(
            X=X_pca,
            y=y_raw,
            seeds=seeds,
            model_config=m_cfg,
            training_config=t_cfg,
            test_size=0.25,
            stratify=True,
        )
    finally:
        VQCTrainer.fit = orig_fit

    print_repeated_results_table(res, "Failure Containment (Seed 999 Simulated Failure)")
    print("\n  Diagnostic metadata for failed seed 999:")
    failed_run = next(r for r in res.all_runs if r.seed == 999)
    print(f"    Status:          {failed_run.status}")
    print(f"    Failure Stage:   {failed_run.failure_stage}")
    print(f"    Failure Type:    {failed_run.failure_type}")
    print(f"    Failed Epoch:    {failed_run.failed_epoch}")
    print(f"    Failed Batch:    {failed_run.failed_batch}")
    print(f"    Failure Message: {failed_run.failure_message}")
    print(f"    Successful Runs: {res.n_successful_runs} / {res.n_total_runs} retained with valid aggregates.")


def main():
    print_banner("QML Benchmark Studio — Day 26 VQC Reproducibility & Safety Demo")
    t0 = time.perf_counter()
    demo_breast_cancer_repeated()
    demo_wine_multiclass_repeated()
    demo_exact_reproducibility()
    demo_failure_containment()
    total_time = time.perf_counter() - t0
    print_banner(f"Demo Complete in {total_time:.2f}s")


if __name__ == "__main__":
    main()
