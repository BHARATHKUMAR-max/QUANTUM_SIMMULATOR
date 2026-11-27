"""
examples/train_vqc_classifier.py
==================================
Day 25 — VQC Classifier Training Demonstration

Demonstrates:
  - Binary VQC training on a small Breast Cancer subset.
  - Multiclass VQC training on a small Wine subset.
  - Adam optimizer training with mini-batch and full-batch modes.
  - Optional COBYLA demonstration (gradient-free).
  - Training and validation loss histories.
  - Predictions and probability outputs.
  - Training duration and optimizer metadata.

NOTE: These are small-scale demonstrations using 2–4 qubits and
<100 samples per dataset. They are NOT statistically meaningful
benchmarks. No quantum speedup is claimed. All circuits run on
PennyLane's default.qubit CPU simulator.
"""

import time
import numpy as np
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from backend.quantum.vqc_classifier import VQCClassifier, VQCClassifierConfig
from backend.quantum.vqc_trainer import VQCTrainingConfig


def print_header(title: str) -> None:
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def print_loss_summary(clf, label: str) -> None:
    losses = clf.training_loss_
    val_losses = [l for l in clf.validation_loss_ if l is not None]
    print(f"\n  [{label}] Training loss history (every 5th epoch):")
    for i, l in enumerate(losses):
        if i % 5 == 0 or i == len(losses) - 1:
            val_str = f"  val={val_losses[i]:.4f}" if i < len(val_losses) else ""
            print(f"    epoch {i+1:3d}: train={l:.4f}{val_str}")
    print(f"\n  Epochs completed: {clf.n_epochs_}")
    print(f"  Best epoch:       {clf.best_epoch_}")
    print(f"  Converged:        {clf.converged_}")
    print(f"  Optimizer:        {clf.optimizer_metadata_.get('optimizer', 'N/A')}")
    print(f"  Training time:    {clf.get_timing()['training_time_seconds']:.2f}s")


# ---------------------------------------------------------------------------
# 1. Binary Classification — Breast Cancer Subset
# ---------------------------------------------------------------------------

def demo_binary_breast_cancer(n_epochs: int = 20, n_samples: int = 60) -> None:
    print_header("Binary VQC — Breast Cancer Subset (n=60, 4 features, 4 qubits)")

    # Load dataset
    data = load_breast_cancer()
    X_full, y_full = data.data, data.target  # 0=malignant, 1=benign

    # Subsample for speed
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X_full), size=min(n_samples, len(X_full)), replace=False)
    X_sub, y_sub = X_full[idx], y_full[idx]
    y_labels = np.array([data.target_names[yi] for yi in y_sub])  # string labels

    # Standardize and PCA to 4 features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_sub)
    pca = PCA(n_components=4, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    # Train/test split
    X_tr, X_te, y_tr, y_te = train_test_split(X_pca, y_labels, test_size=0.25, random_state=42, stratify=y_labels)
    print(f"  Train: {len(X_tr)}, Test: {len(X_te)}")
    print(f"  Feature shape: {X_tr.shape}")

    # VQC with Adam, full-batch
    clf = VQCClassifier(VQCClassifierConfig(n_qubits=4, depth=1, random_state=42))
    clf.fit(
        X_tr, y_tr,
        training_config=VQCTrainingConfig(
            optimizer="adam",
            learning_rate=0.05,
            epochs=n_epochs,
            batch_size=None,
            validation_split=0.2,
            random_state=42,
        )
    )

    print_loss_summary(clf, "Adam full-batch")

    # Predictions
    y_pred = clf.predict(X_te)
    y_proba = clf.predict_proba(X_te)
    accuracy = np.mean(y_pred == y_te)
    print(f"\n  Test accuracy:    {accuracy:.3f} (small demo — not statistically meaningful)")
    print(f"  Proba shape:      {y_proba.shape}")
    print(f"  Proba row sums:   min={y_proba.sum(axis=1).min():.6f}, max={y_proba.sum(axis=1).max():.6f}")
    print(f"  Classes:          {clf.classes_.tolist()}")

    # Mini-batch variant
    print("\n  --- Repeating with mini-batch (batch_size=16) ---")
    clf_mb = VQCClassifier(VQCClassifierConfig(n_qubits=4, depth=1, random_state=42))
    clf_mb.fit(
        X_tr, y_tr,
        training_config=VQCTrainingConfig(
            optimizer="adam",
            learning_rate=0.05,
            epochs=n_epochs,
            batch_size=16,
            validation_split=0.2,
            random_state=42,
        )
    )
    y_pred_mb = clf_mb.predict(X_te)
    acc_mb = np.mean(y_pred_mb == y_te)
    print(f"  Mini-batch test accuracy: {acc_mb:.3f}")
    print(f"  Mini-batch final train loss: {clf_mb.training_loss_[-1]:.4f}")


# ---------------------------------------------------------------------------
# 2. Multiclass Classification — Wine Subset
# ---------------------------------------------------------------------------

def demo_multiclass_wine(n_epochs: int = 20, n_samples: int = 60) -> None:
    print_header("Multiclass VQC — Wine Subset (n=60, 3 features, 3 qubits)")

    data = load_wine()
    X_full, y_full = data.data, data.target

    # Subsample
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X_full), size=min(n_samples, len(X_full)), replace=False)
    X_sub, y_sub = X_full[idx], y_full[idx]
    y_labels = np.array([data.target_names[yi] for yi in y_sub])  # string labels

    # Standardize and PCA to 3 features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_sub)
    pca = PCA(n_components=3, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    # Train/test split
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_pca, y_labels, test_size=0.25, random_state=42, stratify=y_labels
    )
    print(f"  Train: {len(X_tr)}, Test: {len(X_te)}")
    print(f"  Classes: {sorted(np.unique(y_labels))}")

    # VQC with Adam
    clf = VQCClassifier(VQCClassifierConfig(n_qubits=3, depth=1, random_state=42))
    clf.fit(
        X_tr, y_tr,
        training_config=VQCTrainingConfig(
            optimizer="adam",
            learning_rate=0.05,
            epochs=n_epochs,
            batch_size=None,
            validation_split=0.2,
            random_state=42,
        )
    )

    print_loss_summary(clf, "Adam multiclass")

    y_pred = clf.predict(X_te)
    y_proba = clf.predict_proba(X_te)
    accuracy = np.mean(y_pred == y_te)
    print(f"\n  Test accuracy:  {accuracy:.3f} (small demo — not statistically meaningful)")
    print(f"  Proba shape:    {y_proba.shape}")
    print(f"  Row sums:       all close to 1? {np.allclose(y_proba.sum(axis=1), 1.0, atol=1e-5)}")


# ---------------------------------------------------------------------------
# 3. COBYLA Demonstration (Small)
# ---------------------------------------------------------------------------

def demo_cobyla_binary(n_iter: int = 40) -> None:
    print_header("COBYLA Binary Demo (gradient-free, 2 qubits, n=16, full-batch)")

    rng = np.random.default_rng(42)
    X = np.vstack([rng.normal([1.5, 1.5], 0.2, (8, 2)), rng.normal([-1.5, -1.5], 0.2, (8, 2))])
    y = np.array(["class_A"] * 8 + ["class_B"] * 8)

    clf = VQCClassifier(VQCClassifierConfig(n_qubits=2, depth=1, random_state=42))
    t0 = time.perf_counter()
    clf.fit(X, y, training_config=VQCTrainingConfig(
        optimizer="cobyla",
        epochs=n_iter,
        batch_size=None,
        validation_split=0.0,
        random_state=42,
    ))
    elapsed = time.perf_counter() - t0

    meta = clf.optimizer_metadata_
    print(f"  COBYLA completed. nfev={meta['nfev']}, success={meta['scipy_success']}")
    print(f"  Final train loss: {clf.training_loss_[-1]:.4f}")
    print(f"  Wall time: {elapsed:.2f}s")
    print(f"\n  NOTE: {meta['note']}")

    proba = clf.predict_proba(X)
    print(f"\n  Proba shape: {proba.shape}, row sums all 1? {np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("\nQML Benchmark Studio — Day 25: VQC Training Demonstration")
    print("PennyLane default.qubit CPU simulator. No quantum speedup claimed.")

    demo_binary_breast_cancer(n_epochs=20)
    demo_multiclass_wine(n_epochs=20)
    demo_cobyla_binary(n_iter=40)

    print("\n" + "=" * 60)
    print("  Demonstration complete.")
    print("=" * 60)
