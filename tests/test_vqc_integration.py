"""
tests/test_vqc_integration.py
=============================
Comprehensive integration test suite for Day 28:
End-to-End VQC Integration Testing on Binary (Breast Cancer) and Multiclass (Wine) Datasets.

Covers all 14 Section 8 requirements:
  1. Breast Cancer binary end-to-end experiment.
  2. Wine three-class end-to-end experiment.
  3. Correct class counts and label preservation.
  4. Binary probability shape and normalization.
  5. Multiclass probability shape and normalization.
  6. Shared metric integration.
  7. Fixed split consistency across initialization seeds.
  8. Reproducibility for identical configurations and seeds.
  9. Training and validation loss history integrity.
  10. Non-finite loss and numerical failure handling.
  11. Experiment result schema compliance.
  12. Persistence and reload integrity.
  13. Runtime and telemetry metadata.
  14. Failed-run preservation.

Uses small deterministic fixtures for fast, routine automated regression testing.
"""

import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, load_wine

from backend.data.dataset_loader import load_breast_cancer_data, load_wine_data
from backend.data.feature_selection import fit_selector, transform_with_selector
from backend.data.preprocessing import fit_preprocessor, transform_with_preprocessor
from backend.data.schemas import FeatureSelectionConfig, PreprocessingConfig
from backend.quantum.vqc_classifier import VQCClassifier, VQCClassifierConfig
from backend.quantum.vqc_evaluation import (
    VQCExperimentResult,
    VQCRepeatedExperimentResult,
    evaluate_vqc_experiment,
    evaluate_vqc_repeated_experiment,
    validate_matched_inputs,
)
from backend.quantum.vqc_trainer import VQCNumericalError, VQCTrainingConfig


@pytest.fixture
def bc_fixture():
    """Small deterministic Breast Cancer binary fixture (24 samples, 4 features)."""
    raw = load_breast_cancer()
    # 24 samples: 12 malignant (0), 12 benign (1)
    idx_0 = np.where(raw.target == 0)[0][:12]
    idx_1 = np.where(raw.target == 1)[0][:12]
    indices = np.concatenate([idx_0, idx_1])
    np.random.default_rng(42).shuffle(indices)

    X_df = pd.DataFrame(raw.data[indices, :4], columns=[f"feat_{i}" for i in range(4)])
    target_names = list(raw.target_names)
    y_labels = pd.Series([target_names[t] for t in raw.target[indices]])
    return X_df, y_labels


@pytest.fixture
def wine_fixture():
    """Small deterministic Wine 3-class fixture (24 samples, 3 features)."""
    raw = load_wine()
    # 24 samples: 8 from each of class 0, 1, 2
    idx_0 = np.where(raw.target == 0)[0][:8]
    idx_1 = np.where(raw.target == 1)[0][:8]
    idx_2 = np.where(raw.target == 2)[0][:8]
    indices = np.concatenate([idx_0, idx_1, idx_2])
    np.random.default_rng(123).shuffle(indices)

    X_df = pd.DataFrame(raw.data[indices, :3], columns=[f"feat_{i}" for i in range(3)])
    target_names = list(raw.target_names)
    y_labels = pd.Series([target_names[t] for t in raw.target[indices]])
    return X_df, y_labels


# =====================================================================
# Requirements 1-5: Binary and Multiclass Experiments & Probabilities
# =====================================================================

class TestEndToEndExperiments:
    """Verifies complete binary and multiclass workflows with label semantics."""

    def test_breast_cancer_binary_end_to_end(self, bc_fixture):
        """Req 1, 3, 4: Breast Cancer binary workflow, 2 classes, valid probabilities."""
        X_df, y_series = bc_fixture
        X_train, X_test = X_df.iloc[:16], X_df.iloc[16:]
        y_train, y_test = y_series.iloc[:16], y_series.iloc[16:]

        model_cfg = VQCClassifierConfig(
            n_qubits=4, depth=1, rotation_gates="RY", entanglement="linear", seed=42
        )
        train_cfg = VQCTrainingConfig(optimizer="adam", epochs=3, batch_size=8, random_state=42)

        res = evaluate_vqc_experiment(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            model_config=model_cfg,
            training_config=train_cfg,
            dataset_name="breast_cancer_test",
        )

        assert res.status == "completed"
        assert res.n_classes == 2
        assert sorted(res.classes) == ["benign", "malignant"]
        assert len(res.predictions) == len(X_test)
        for pred in res.predictions:
            assert pred in ["benign", "malignant"]

        probs = np.array(res.prediction_probabilities)
        assert probs.shape == (len(X_test), 2)
        assert np.all(np.isfinite(probs))
        assert np.all((probs >= 0.0) & (probs <= 1.0))
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(len(X_test)), atol=1e-5)

    def test_wine_multiclass_end_to_end(self, wine_fixture):
        """Req 2, 3, 5: Wine multiclass workflow, 3 classes, valid softmax probabilities."""
        X_df, y_series = wine_fixture
        X_train, X_test = X_df.iloc[:18], X_df.iloc[18:]
        y_train, y_test = y_series.iloc[:18], y_series.iloc[18:]

        model_cfg = VQCClassifierConfig(
            n_qubits=3, depth=1, rotation_gates="RY", entanglement="linear", seed=42
        )
        train_cfg = VQCTrainingConfig(optimizer="adam", epochs=3, batch_size=8, random_state=42)

        res = evaluate_vqc_experiment(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            model_config=model_cfg,
            training_config=train_cfg,
            dataset_name="wine_test",
        )

        assert res.status == "completed"
        assert res.n_classes == 3
        assert sorted(res.classes) == ["class_0", "class_1", "class_2"]
        assert len(res.predictions) == len(X_test)
        for pred in res.predictions:
            assert pred in ["class_0", "class_1", "class_2"]

        probs = np.array(res.prediction_probabilities)
        assert probs.shape == (len(X_test), 3)
        assert np.all(np.isfinite(probs))
        assert np.all((probs >= 0.0) & (probs <= 1.0))
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(len(X_test)), atol=1e-5)


# =====================================================================
# Requirements 6-9: Metrics, Reproducibility, History Integrity
# =====================================================================

class TestMetricsAndReproducibility:
    """Verifies shared metrics, split consistency, and identical seed reproducibility."""

    def test_shared_metric_integration(self, bc_fixture):
        """Req 6: Standard metrics are populated with valid bounded values."""
        X_df, y_series = bc_fixture
        res = evaluate_vqc_experiment(
            X_train=X_df.iloc[:16],
            y_train=y_series.iloc[:16],
            X_test=X_df.iloc[16:],
            y_test=y_series.iloc[16:],
            model_config=VQCClassifierConfig(n_qubits=4, depth=1, seed=42),
            training_config=VQCTrainingConfig(epochs=2, random_state=42),
        )

        m = res.metrics
        for key in ["accuracy", "precision_macro", "recall_macro", "f1_macro", "balanced_accuracy"]:
            assert m[key] is not None
            assert 0.0 <= m[key] <= 1.0

        if m["roc_auc"] is not None:
            assert 0.0 <= m["roc_auc"] <= 1.0

    def test_fixed_split_consistency_and_reproducibility(self, bc_fixture):
        """Req 7, 8: Fixed split reuses exact indices; identical seed reproduces exact history."""
        X_df, y_series = bc_fixture
        model_cfg = VQCClassifierConfig(n_qubits=4, depth=1, rotation_gates="RY")
        train_cfg = VQCTrainingConfig(epochs=3, batch_size=8)

        # Run 1 with seeds [42, 101]
        rep1 = evaluate_vqc_repeated_experiment(
            X=X_df,
            y=y_series,
            seeds=[42, 101],
            model_config=model_cfg,
            training_config=train_cfg,
            split_seed=99,
            split_mode="fixed",
        )

        assert rep1.split_mode == "fixed"
        assert rep1.train_indices is not None
        assert rep1.test_indices is not None
        # Indices must match across seeds
        assert rep1.runs[0].train_indices == rep1.runs[1].train_indices
        assert rep1.runs[0].test_indices == rep1.runs[1].test_indices

        # Run 2 with identical seed 42
        rep2 = evaluate_vqc_repeated_experiment(
            X=X_df,
            y=y_series,
            seeds=[42],
            model_config=model_cfg,
            training_config=train_cfg,
            split_seed=99,
            split_mode="fixed",
        )

        # Reproducibility verification
        hist1 = rep1.runs[0].trainability["training_loss_history"]
        hist2 = rep2.runs[0].trainability["training_loss_history"]
        np.testing.assert_allclose(hist1, hist2, rtol=1e-5)
        assert rep1.runs[0].predictions == rep2.runs[0].predictions

    def test_loss_history_integrity(self, bc_fixture):
        """Req 9: Loss history lengths equal epochs, values finite, validation tracked."""
        X_df, y_series = bc_fixture
        epochs = 4
        res = evaluate_vqc_experiment(
            X_train=X_df.iloc[:16],
            y_train=y_series.iloc[:16],
            X_test=X_df.iloc[16:],
            y_test=y_series.iloc[16:],
            model_config=VQCClassifierConfig(n_qubits=4, depth=1, seed=42),
            training_config=VQCTrainingConfig(epochs=epochs, validation_split=0.2, random_state=42),
        )

        t_meta = res.trainability
        assert t_meta is not None
        tr_loss = t_meta["training_loss_history"]
        val_loss = t_meta["validation_loss_history"]

        assert len(tr_loss) == epochs
        assert len(val_loss) == epochs
        assert all(np.isfinite(tr_loss))
        assert all(np.isfinite(val_loss))


# =====================================================================
# Requirements 10, 14: Failure Handling and Preservation
# =====================================================================

class TestFailureContainmentAndPreservation:
    """Verifies that numerical errors are captured and preserved without discarding runs."""

    def test_numerical_failure_preservation_in_repeated_runs(self, bc_fixture):
        """Req 10, 14: Failed runs are preserved in runs list with error metadata."""
        X_df, y_series = bc_fixture
        model_cfg = VQCClassifierConfig(n_qubits=4, depth=1)
        train_cfg = VQCTrainingConfig(epochs=2)

        original_fit = VQCClassifier.fit

        def patched_fit(self, X, y, **kwargs):
            t_cfg = kwargs.get("training_config")
            if t_cfg and t_cfg.random_state == 101:
                raise VQCNumericalError("Simulated NaN loss at epoch 1")
            return original_fit(self, X, y, **kwargs)

        with patch.object(VQCClassifier, "fit", side_effect=patched_fit, autospec=True):
            repeated = evaluate_vqc_repeated_experiment(
                X=X_df,
                y=y_series,
                seeds=[42, 101, 202],
                model_config=model_cfg,
                training_config=train_cfg,
            )

        assert repeated.n_total_runs == 3
        assert repeated.successful_runs == 2
        assert repeated.failed_runs == 1
        assert len(repeated.runs) == 3

        failed_runs = [r for r in repeated.runs if r.status == "failed"]
        assert len(failed_runs) == 1
        assert failed_runs[0].seed == 101
        assert failed_runs[0].error_type == "VQCNumericalError"
        assert "Simulated NaN" in failed_runs[0].error_message


# =====================================================================
# Requirements 11-13: Schema, Persistence, Telemetry
# =====================================================================

class TestSchemaPersistenceAndTelemetry:
    """Verifies JSON schema compliance, file persistence/reload, and execution telemetry."""

    def test_schema_compliance_and_telemetry(self, bc_fixture):
        """Req 11, 13: Schema fields present, device_executions tracked accurately."""
        X_df, y_series = bc_fixture
        res = evaluate_vqc_experiment(
            X_train=X_df.iloc[:16],
            y_train=y_series.iloc[:16],
            X_test=X_df.iloc[16:],
            y_test=y_series.iloc[16:],
            model_config=VQCClassifierConfig(n_qubits=4, depth=1, seed=42),
            training_config=VQCTrainingConfig(epochs=2, random_state=42),
        )

        d = res.to_dict()
        assert d["model_name"] == "vqc"
        assert d["model_family"] == "quantum"
        assert d["schema_version"] == "1.0.0"

        qmeta = res.quantum_metadata
        assert qmeta["telemetry_type"] == "device_executions"
        assert qmeta["simulator_backend"] == "default.qubit"
        assert qmeta["simulated_qubits"] == 4
        assert qmeta["device_executions_total"] > 0
        assert qmeta["device_executions_training"] > 0
        assert qmeta["device_executions_inference"] == len(X_df.iloc[16:])
        assert qmeta["circuit_evaluations_detail"]["single_forward_pass_reused"] is True

    def test_persistence_save_and_reload(self, bc_fixture):
        """Req 12: save_json and load_json preserve all fields and reconstructed types."""
        X_df, y_series = bc_fixture
        res = evaluate_vqc_experiment(
            X_train=X_df.iloc[:16],
            y_train=y_series.iloc[:16],
            X_test=X_df.iloc[16:],
            y_test=y_series.iloc[16:],
            model_config=VQCClassifierConfig(n_qubits=4, depth=1, seed=42),
            training_config=VQCTrainingConfig(epochs=2, random_state=42),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = Path(tmpdir) / "test_result.json"
            res.save_json(file_path)
            assert file_path.exists()

            reloaded = VQCExperimentResult.load_json(file_path)
            assert reloaded.experiment_id == res.experiment_id
            assert reloaded.run_id == res.run_id
            assert reloaded.metrics == res.metrics
            assert reloaded.timings == res.timings
            assert reloaded.predictions == res.predictions
            assert reloaded.quantum_metadata == res.quantum_metadata
            assert reloaded.to_dict() == res.to_dict()

    def test_repeated_persistence_save_and_reload(self, bc_fixture):
        """Req 12: Repeated experiment result save and reload preserves nested runs."""
        X_df, y_series = bc_fixture
        rep = evaluate_vqc_repeated_experiment(
            X=X_df,
            y=y_series,
            seeds=[42, 101],
            model_config=VQCClassifierConfig(n_qubits=4, depth=1),
            training_config=VQCTrainingConfig(epochs=2),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = Path(tmpdir) / "repeated_result.json"
            rep.save_json(file_path)
            assert file_path.exists()

            reloaded = VQCRepeatedExperimentResult.load_json(file_path)
            assert reloaded.experiment_id == rep.experiment_id
            assert reloaded.successful_runs == rep.successful_runs
            assert len(reloaded.runs) == len(rep.runs)
            assert isinstance(reloaded.runs[0], VQCExperimentResult)
            assert reloaded.runs[0].metrics == rep.runs[0].metrics
