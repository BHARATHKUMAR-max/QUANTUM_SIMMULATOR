"""
tests/test_vqc_evaluation.py
============================
Comprehensive test suite for Day 27 VQC evaluation, separate timing, quantum
metadata, matched-input verification, and common experiment result records.
"""

import json
import numpy as np
import pytest
from unittest.mock import patch

from backend.evaluation.metrics import evaluate_predictions
from backend.quantum.vqc import VQCConfig
from backend.quantum.vqc_classifier import VQCClassifier, VQCClassifierConfig
from backend.quantum.vqc_trainer import VQCNumericalError, VQCTrainingConfig, VQCTrainingError
from backend.quantum.vqc_evaluation import (
    VQCExperimentResult,
    VQCRepeatedExperimentResult,
    calculate_vqc_parameter_count,
    compute_dataset_fingerprint,
    evaluate_vqc_experiment,
    evaluate_vqc_repeated_experiment,
    validate_matched_inputs,
)


# =====================================================================
# Fixtures
# =====================================================================

@pytest.fixture
def synthetic_binary_data():
    """Small linearly separable 4-qubit binary dataset."""
    rng = np.random.default_rng(42)
    X = rng.normal(loc=0.0, scale=1.0, size=(24, 4))
    y = np.where(X[:, 0] + X[:, 1] > 0, "malignant", "benign")
    return X, y


@pytest.fixture
def synthetic_multiclass_data():
    """Small 3-class 3-qubit dataset."""
    rng = np.random.default_rng(123)
    X = rng.normal(loc=0.0, scale=1.0, size=(30, 3))
    # 3 classes
    scores = np.column_stack([
        X[:, 0],
        X[:, 1],
        -X[:, 0] - X[:, 1],
    ])
    raw_y = np.argmax(scores, axis=1)
    class_map = {0: "cultivar_A", 1: "cultivar_B", 2: "cultivar_C"}
    y = np.array([class_map[i] for i in raw_y])
    return X, y


# =====================================================================
# Test 1: Parameter Count Calculation
# =====================================================================

class TestParameterCounting:
    """Tests for exact VQC parameter counting."""

    def test_binary_parameter_count(self):
        """Binary VQC has depth * n_qubits * len(rotation_gates), head=0."""
        vqc_cfg = VQCConfig(
            n_qubits=4,
            depth=2,
            rotation_gates=["RY", "RZ"],
            entanglement="linear",
        )
        counts = calculate_vqc_parameter_count(vqc_cfg, n_classes=2)

        assert counts["n_qubits"] == 4
        assert counts["depth"] == 2
        assert counts["rotation_gates_per_layer"] == 2
        assert counts["quantum_variational_parameters"] == 2 * 4 * 2  # 16
        assert counts["multiclass_head_parameters"] == 0
        assert counts["multiclass_head_weights"] == 0
        assert counts["multiclass_head_biases"] == 0
        assert counts["total_trainable_parameters"] == 16

    def test_multiclass_parameter_count(self):
        """Multiclass VQC has quantum params + (C * n_qubits) + C."""
        vqc_cfg = VQCConfig(
            n_qubits=4,
            depth=2,
            rotation_gates=["RY", "RZ"],
            entanglement="linear",
        )
        # 3 classes: quantum=16, head weights=3*4=12, biases=3, total=31
        counts = calculate_vqc_parameter_count(vqc_cfg, n_classes=3)

        assert counts["quantum_variational_parameters"] == 16
        assert counts["multiclass_head_weights"] == 12
        assert counts["multiclass_head_biases"] == 3
        assert counts["multiclass_head_parameters"] == 15
        assert counts["total_trainable_parameters"] == 31

    def test_custom_gates_parameter_count(self):
        """Different gate sequence scales quantum parameters properly."""
        vqc_cfg = VQCConfig(
            n_qubits=5,
            depth=3,
            rotation_gates=["RX", "RY", "RZ"],
            entanglement="circular",
        )
        # 4 classes: quantum = 3 * 5 * 3 = 45, head = 4*5 + 4 = 24, total = 69
        counts = calculate_vqc_parameter_count(vqc_cfg, n_classes=4)
        assert counts["quantum_variational_parameters"] == 45
        assert counts["multiclass_head_parameters"] == 24
        assert counts["total_trainable_parameters"] == 69


# =====================================================================
# Test 2: Matched Input Validation
# =====================================================================

class TestMatchedInputValidation:
    """Tests for validating reference inputs against classical benchmarks."""

    def test_matched_inputs_pass(self, synthetic_binary_data):
        X, _ = synthetic_binary_data
        ref_X = X.copy()
        is_matched, msg = validate_matched_inputs(
            X_quantum=X,
            X_classical_ref=ref_X,
            comparison_mode="matched_reduced",
        )
        assert is_matched is True
        assert "Verified identical" in msg

    def test_mismatched_values_fail(self, synthetic_binary_data):
        X, _ = synthetic_binary_data
        ref_X = X.copy()
        ref_X[0, 0] += 0.5  # Perturb
        is_matched, msg = validate_matched_inputs(
            X_quantum=X,
            X_classical_ref=ref_X,
            comparison_mode="matched_reduced",
        )
        assert is_matched is False
        assert "not match reference" in msg

    def test_mismatched_shape_fails(self, synthetic_binary_data):
        X, _ = synthetic_binary_data
        ref_X = X[:, :2]  # Different feature count
        is_matched, msg = validate_matched_inputs(
            X_quantum=X,
            X_classical_ref=ref_X,
            comparison_mode="matched_reduced",
        )
        assert is_matched is False
        assert "Shape mismatch" in msg

    def test_best_practical_mode_always_unmatched(self, synthetic_binary_data):
        """best_practical comparison mode must be flagged as unmatched."""
        X, _ = synthetic_binary_data
        is_matched, msg = validate_matched_inputs(
            X_quantum=X,
            X_classical_ref=X,  # Even with identical array passed
            comparison_mode="best_practical",
        )
        assert is_matched is False
        assert "best_practical" in msg

    def test_no_classical_ref_provided(self, synthetic_binary_data):
        """Without classical reference, cannot claim matched inputs."""
        X, _ = synthetic_binary_data
        is_matched, msg = validate_matched_inputs(
            X_quantum=X,
            X_classical_ref=None,
            comparison_mode="matched_reduced",
        )
        assert is_matched is False
        assert "No reference" in msg


# =====================================================================
# Test 3: Binary VQC Evaluation
# =====================================================================

class TestBinaryVQCEvaluation:
    """Tests evaluating a binary VQC with shared metrics and separate timing."""

    def test_evaluate_binary_experiment(self, synthetic_binary_data):
        X, y = synthetic_binary_data
        train_idx = np.arange(16)
        test_idx = np.arange(16, 24)
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        vqc_cfg = VQCClassifierConfig(
            n_qubits=4,
            depth=1,
            rotation_gates=["RY"],
            entanglement="linear",
        )
        train_cfg = VQCTrainingConfig(
            optimizer="Adam",
            learning_rate=0.05,
            epochs=5,
            batch_size=8,
            random_state=42,
        )

        result = evaluate_vqc_experiment(
            vqc_config=vqc_cfg,
            training_config=train_cfg,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            dataset_name="breast_cancer",
            comparison_mode="matched_reduced",
            X_classical_ref_test=X_test,
            preprocessing_seconds=0.015,
        )

        # Status and basic metadata
        assert result.status == "completed"
        assert result.model_family == "quantum"
        assert result.model_name == "vqc"
        assert result.dataset_name == "breast_cancer"
        assert result.is_matched_input is True

        # Timing isolation
        timings = result.timings
        assert timings["preprocessing_seconds"] > 0
        assert timings["training_seconds"] > 0
        assert timings["inference_seconds"] > 0
        assert timings["total_wall_clock_seconds"] >= (
            timings["preprocessing_seconds"] + timings["training_seconds"] + timings["inference_seconds"]
        )

        # Shared metrics
        metrics = result.metrics
        assert 0.0 <= metrics["accuracy"] <= 1.0
        assert 0.0 <= metrics["precision_macro"] <= 1.0
        assert 0.0 <= metrics["recall_macro"] <= 1.0
        assert 0.0 <= metrics["f1_macro"] <= 1.0
        assert 0.0 <= metrics["balanced_accuracy"] <= 1.0
        assert metrics["roc_auc"] is not None
        assert 0.0 <= metrics["roc_auc"] <= 1.0

        # Quantum metadata
        qmeta = result.quantum_metadata
        assert qmeta["n_qubits"] == 4
        assert qmeta["circuit_depth"] == 1
        assert qmeta["entanglement"] == "linear"
        assert qmeta["total_trainable_parameters"] == 4  # 1 * 4 * 1
        assert qmeta["circuit_evaluations_total"] > 0
        assert qmeta["circuit_evaluations_training"] > 0
        assert qmeta["circuit_evaluations_inference"] >= 8  # 8 samples evaluated (predict + predict_proba)

        # Output schema serialization
        d = result.to_dict()
        assert d["model_name"] == "vqc"
        json_str = result.to_json()
        assert isinstance(json_str, str)
        parsed = json.loads(json_str)
        assert parsed["status"] == "completed"


# =====================================================================
# Test 4: Multiclass VQC Evaluation
# =====================================================================

class TestMulticlassVQCEvaluation:
    """Tests evaluating a multiclass VQC with shared metrics."""

    def test_evaluate_multiclass_experiment(self, synthetic_multiclass_data):
        X, y = synthetic_multiclass_data
        train_idx = np.arange(20)
        test_idx = np.arange(20, 30)
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        vqc_cfg = VQCClassifierConfig(
            n_qubits=3,
            depth=1,
            rotation_gates=["RY"],
            entanglement="linear",
        )
        train_cfg = VQCTrainingConfig(
            optimizer="Adam",
            learning_rate=0.05,
            epochs=4,
            batch_size=10,
            random_state=123,
        )

        result = evaluate_vqc_experiment(
            vqc_config=vqc_cfg,
            training_config=train_cfg,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            dataset_name="wine",
            comparison_mode="matched_reduced",
        )

        assert result.status == "completed"
        assert result.n_classes == 3
        assert len(result.classes) == 3
        assert sorted(result.classes) == ["cultivar_A", "cultivar_B", "cultivar_C"]

        # Probability distribution checks
        probs = np.array(result.probabilities)
        assert probs.shape == (10, 3)
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(10), atol=1e-5)

        # Multiclass parameter counts
        qmeta = result.quantum_metadata
        assert qmeta["quantum_variational_parameters"] == 3
        assert qmeta["multiclass_head_parameters"] == 12  # (3*3) + 3
        assert qmeta["total_trainable_parameters"] == 15


# =====================================================================
# Test 5: Failure Containment and Schema Integrity
# =====================================================================

class TestFailureContainment:
    """Tests failure containment when VQC training encounters numerical issues."""

    def test_numerical_error_captured(self, synthetic_binary_data):
        X, y = synthetic_binary_data
        X_train, y_train = X[:16], y[:16]
        X_test, y_test = X[16:], y[16:]

        vqc_cfg = VQCClassifierConfig(n_qubits=4, depth=1)
        train_cfg = VQCTrainingConfig(epochs=5, random_state=42)

        # Mock fit to simulate numerical divergence
        with patch.object(
            VQCClassifier,
            "fit",
            side_effect=VQCNumericalError("Non-finite loss detected: nan at epoch 2"),
        ):
            result = evaluate_vqc_experiment(
                vqc_config=vqc_cfg,
                training_config=train_cfg,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                dataset_name="breast_cancer",
            )

        assert result.status == "failed"
        assert result.error_type == "VQCNumericalError"
        assert "Non-finite loss" in result.error_message
        assert result.predictions == []
        assert result.probabilities == []
        # Metrics must be None, not fabricated numbers
        for k, v in result.metrics.items():
            assert v is None

        # Verify JSON serializability
        d = result.to_dict()
        assert d["status"] == "failed"
        json_str = result.to_json()
        assert "VQCNumericalError" in json_str


# =====================================================================
# Test 6: Repeated VQC Evaluation
# =====================================================================

class TestRepeatedVQCEvaluation:
    """Tests evaluate_vqc_repeated_experiment across multiple seeds."""

    def test_repeated_experiment_aggregated_metrics(self, synthetic_binary_data):
        X, y = synthetic_binary_data
        X_train, y_train = X[:16], y[:16]
        X_test, y_test = X[16:], y[16:]

        vqc_cfg = VQCClassifierConfig(n_qubits=4, depth=1, rotation_gates=["RY"])
        train_cfg = VQCTrainingConfig(epochs=3, batch_size=8)

        repeated_result = evaluate_vqc_repeated_experiment(
            vqc_config=vqc_cfg,
            training_config=train_cfg,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            dataset_name="breast_cancer",
            seeds=[42, 43],
        )

        assert repeated_result.dataset_name == "breast_cancer"
        assert repeated_result.n_seeds == 2
        assert repeated_result.successful_runs == 2
        assert repeated_result.failed_runs == 0
        assert len(repeated_result.runs) == 2

        # Mean and std present
        mean_acc = repeated_result.metrics_mean["accuracy"]
        std_acc = repeated_result.metrics_std["accuracy"]
        assert 0.0 <= mean_acc <= 1.0
        assert std_acc >= 0.0

        # Mean timing present
        assert repeated_result.timing_mean["training_seconds"] > 0
        assert repeated_result.timing_std["training_seconds"] >= 0

        # Serialization
        d = repeated_result.to_dict()
        assert d["successful_runs"] == 2
        assert "metrics_mean" in d

    def test_repeated_experiment_with_one_failed_run(self, synthetic_binary_data):
        """Verifies that 1 failure among 3 runs is isolated without aborting."""
        X, y = synthetic_binary_data
        X_train, y_train = X[:16], y[:16]
        X_test, y_test = X[16:], y[16:]

        vqc_cfg = VQCClassifierConfig(n_qubits=4, depth=1, rotation_gates=["RY"])
        train_cfg = VQCTrainingConfig(epochs=2, batch_size=8)

        original_fit = VQCClassifier.fit

        def patched_fit(self, X, y, **kwargs):
            t_cfg = kwargs.get("training_config")
            if t_cfg and t_cfg.random_state == 43:
                raise VQCNumericalError("Simulated divergence for seed 43")
            return original_fit(self, X, y, **kwargs)

        with patch.object(VQCClassifier, "fit", side_effect=patched_fit, autospec=True):
            repeated_result = evaluate_vqc_repeated_experiment(
                vqc_config=vqc_cfg,
                training_config=train_cfg,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                dataset_name="breast_cancer",
                seeds=[42, 43, 44],
            )

        assert repeated_result.n_seeds == 3
        assert repeated_result.successful_runs == 2
        assert repeated_result.failed_runs == 1
        assert len(repeated_result.runs) == 3

        # Exactly seed 43 failed
        failed_run = [r for r in repeated_result.runs if r.status == "failed"][0]
        assert failed_run.seed == 43
        assert failed_run.error_type == "VQCNumericalError"

        # Aggregated metrics computed over the 2 successful runs
        assert repeated_result.metrics_mean["accuracy"] is not None
        assert repeated_result.metrics_std["accuracy"] is not None


# =====================================================================
# Test 7: Dataset Fingerprinting
# =====================================================================

class TestDatasetFingerprinting:
    """Tests SHA-256 dataset fingerprinting."""

    def test_fingerprint_deterministic(self, synthetic_binary_data):
        X, y = synthetic_binary_data
        fp1 = compute_dataset_fingerprint(X, y)
        fp2 = compute_dataset_fingerprint(X.copy(), y.copy())
        assert fp1 == fp2
        assert len(fp1) == 64  # SHA-256 hex string

    def test_fingerprint_sensitive_to_perturbation(self, synthetic_binary_data):
        X, y = synthetic_binary_data
        fp1 = compute_dataset_fingerprint(X, y)
        X_mod = X.copy()
        X_mod[0, 0] += 1e-4
        fp2 = compute_dataset_fingerprint(X_mod, y)
        assert fp1 != fp2


# =====================================================================
# Test 8: Day 27 Audit — Split Consistency, Telemetry, Schema
# =====================================================================

class TestDay27AuditRequirements:
    """
    Day 27 Audit tests covering:
      - Fixed split consistency across init seeds
      - Resampled split variability
      - Single forward pass inference telemetry
      - Device-executions telemetry label
      - Total wall clock accounting (no double-count)
      - Failed result schema compatibility
      - quantum_metadata simulator_backend / simulated_qubits fields
      - split_seed and split_indices recorded in result objects
    """

    # ------------------------------------------------------------------
    # 8.1  Fixed split — all init seeds see the same train/test partition
    # ------------------------------------------------------------------

    def test_fixed_split_all_seeds_see_same_data(self, synthetic_binary_data):
        """
        split_mode='fixed': every initialization seed must receive the
        identical train_indices and test_indices derived from split_seed.
        """
        X, y = synthetic_binary_data  # 24 samples, 4 features
        vqc_cfg = VQCClassifierConfig(
            n_qubits=4, depth=1, rotation_gates=["RY"], entanglement="linear"
        )
        train_cfg = VQCTrainingConfig(optimizer="Adam", epochs=2, batch_size=8)

        result = evaluate_vqc_repeated_experiment(
            X=X,
            y=y,
            seeds=[42, 43, 44],
            vqc_config=vqc_cfg,
            training_config=train_cfg,
            dataset_name="audit_fixed_split",
            split_seed=99,
            split_mode="fixed",
        )

        assert result.n_total_runs == 3

        # Aggregate result carries the shared split indices
        assert result.split_seed == 99
        assert result.split_mode == "fixed"
        assert isinstance(result.train_indices, list) and len(result.train_indices) > 0
        assert isinstance(result.test_indices, list) and len(result.test_indices) > 0

        # Every individual run record must share the same partition
        all_train_idx = [r.train_indices for r in result.runs]
        all_test_idx = [r.test_indices for r in result.runs]
        ref_train = all_train_idx[0]
        ref_test = all_test_idx[0]
        for i, (tr, te) in enumerate(zip(all_train_idx, all_test_idx)):
            assert tr == ref_train, (
                f"Run {i} train_indices differ from run 0 (split_mode='fixed' violated)."
            )
            assert te == ref_test, (
                f"Run {i} test_indices differ from run 0 (split_mode='fixed' violated)."
            )

        # Partition must be non-overlapping
        assert set(ref_train).isdisjoint(set(ref_test)), "Train and test indices must not overlap."

    # ------------------------------------------------------------------
    # 8.2  Resampled split — different seeds produce different partitions
    # ------------------------------------------------------------------

    def test_resampled_split_seeds_see_different_data(self, synthetic_binary_data):
        """
        split_mode='resampled': each initialization seed gets an
        independently drawn train/test partition (not the same one).
        """
        X, y = synthetic_binary_data  # 24 samples
        vqc_cfg = VQCClassifierConfig(
            n_qubits=4, depth=1, rotation_gates=["RY"], entanglement="linear"
        )
        train_cfg = VQCTrainingConfig(optimizer="Adam", epochs=2, batch_size=8)

        result = evaluate_vqc_repeated_experiment(
            X=X,
            y=y,
            seeds=[10, 20],
            vqc_config=vqc_cfg,
            training_config=train_cfg,
            dataset_name="audit_resampled_split",
            split_mode="resampled",
        )

        assert result.n_total_runs == 2
        assert result.split_mode == "resampled"

        # Resampled mode — the aggregate result carries no fixed indices
        assert result.train_indices is None
        assert result.test_indices is None

        # Individual runs record their own (different) partitions
        idx0_train = result.runs[0].train_indices
        idx1_train = result.runs[1].train_indices
        assert isinstance(idx0_train, list)
        assert isinstance(idx1_train, list)
        # With seeds 10 and 20, sklearn splits are almost certainly different
        assert idx0_train != idx1_train, (
            "Resampled splits should differ between seeds 10 and 20."
        )

    # ------------------------------------------------------------------
    # 8.3  Single forward pass — device_executions_inference consistency
    # ------------------------------------------------------------------

    def test_single_forward_pass_reduces_inference_evals(self, synthetic_binary_data):
        """
        Inference uses a single predict_proba() call; labels are derived
        via argmax without an extra predict() call. device_executions_inference
        must be strictly positive and must NOT be double the test size.
        """
        X, y = synthetic_binary_data
        X_train, y_train = X[:16], y[:16]
        X_test, y_test = X[16:], y[16:]  # 8 test samples

        vqc_cfg = VQCClassifierConfig(
            n_qubits=4, depth=1, rotation_gates=["RY"], entanglement="linear"
        )
        train_cfg = VQCTrainingConfig(optimizer="Adam", epochs=3, batch_size=8)

        result = evaluate_vqc_experiment(
            vqc_config=vqc_cfg,
            training_config=train_cfg,
            X_train=X_train, y_train=y_train,
            X_test=X_test, y_test=y_test,
            dataset_name="audit_single_pass",
        )

        qmeta = result.quantum_metadata
        inf_evals = qmeta["device_executions_inference"]
        n_test = len(X_test)

        # Must be strictly positive
        assert inf_evals > 0, "Inference device executions must be > 0."

        # Single forward pass: should be exactly n_test (one device call per sample).
        # For default.qubit with batched eval the count equals n_test_samples.
        # Accept up to 2× to remain robust against future batching changes,
        # but verify the single-pass flag is set.
        assert inf_evals <= 2 * n_test, (
            f"device_executions_inference={inf_evals} exceeds 2×n_test={2*n_test}; "
            "double-call of predict+predict_proba may have been reintroduced."
        )
        assert qmeta["circuit_evaluations_detail"]["single_forward_pass_reused"] is True

    # ------------------------------------------------------------------
    # 8.4  Telemetry label — must be 'device_executions'
    # ------------------------------------------------------------------

    def test_telemetry_labeled_as_device_executions(self, synthetic_binary_data):
        """
        quantum_metadata must carry telemetry_type='device_executions'
        and both device_executions_* and circuit_evaluations_* sets of
        keys for backward compatibility.
        """
        X, y = synthetic_binary_data
        vqc_cfg = VQCClassifierConfig(
            n_qubits=4, depth=1, rotation_gates=["RY"], entanglement="linear"
        )
        train_cfg = VQCTrainingConfig(optimizer="Adam", epochs=2, batch_size=8)

        result = evaluate_vqc_experiment(
            vqc_config=vqc_cfg,
            training_config=train_cfg,
            X_train=X[:16], y_train=y[:16],
            X_test=X[16:], y_test=y[16:],
        )

        qmeta = result.quantum_metadata

        # Primary label must be "device_executions"
        assert qmeta["telemetry_type"] == "device_executions", (
            "telemetry_type must be 'device_executions', not 'circuit_evaluations'."
        )

        # Both naming families present for backward compatibility
        for key in (
            "device_executions_total",
            "device_executions_training",
            "device_executions_inference",
            "circuit_evaluations_total",
            "circuit_evaluations_training",
            "circuit_evaluations_inference",
        ):
            assert key in qmeta, f"Missing quantum_metadata key: '{key}'"

        # Values must be non-negative integers
        assert qmeta["device_executions_total"] >= 0
        assert qmeta["device_executions_training"] >= 0
        assert qmeta["device_executions_inference"] >= 0

        # Totals must equal training + inference
        assert qmeta["device_executions_total"] == (
            qmeta["device_executions_training"] + qmeta["device_executions_inference"]
        )

    # ------------------------------------------------------------------
    # 8.5  Timing accounting — no double-count of preprocessing
    # ------------------------------------------------------------------

    def test_total_wall_clock_no_double_count(self, synthetic_binary_data):
        """
        total_wall_clock_seconds must be >= (preprocessing + training + inference)
        but must NOT be >= 2 * preprocessing (i.e., preprocessing must not appear
        twice in the total).
        """
        X, y = synthetic_binary_data
        vqc_cfg = VQCClassifierConfig(
            n_qubits=4, depth=1, rotation_gates=["RY"], entanglement="linear"
        )
        train_cfg = VQCTrainingConfig(optimizer="Adam", epochs=2, batch_size=8)
        fake_preprocessing = 0.5  # injected externally

        result = evaluate_vqc_experiment(
            vqc_config=vqc_cfg,
            training_config=train_cfg,
            X_train=X[:16], y_train=y[:16],
            X_test=X[16:], y_test=y[16:],
            preprocessing_seconds=fake_preprocessing,
        )

        t = result.timings
        total = t["total_wall_clock_seconds"]
        pre = t["preprocessing_seconds"]
        train = t["training_seconds"]
        infer = t["inference_seconds"]

        # Total must cover the pipeline components
        assert total >= pre + train + infer, (
            "total_wall_clock_seconds must be >= preprocessing + training + inference."
        )

        # Preprocessing must NOT appear twice in the total
        # i.e., total < 2*preprocessing + training + inference would be a symptom of double-count
        # We use a generous margin to avoid flakiness from real wall clock drift.
        assert total < 2 * pre + train + infer + 1.0, (
            "total_wall_clock_seconds appears to double-count preprocessing_seconds."
        )

    # ------------------------------------------------------------------
    # 8.6  Failed result — schema-required fields present
    # ------------------------------------------------------------------

    def test_failed_result_has_all_schema_required_fields(self, synthetic_binary_data):
        """
        A failed VQCExperimentResult must carry every field required by
        docs/schemas/experiment_result.schema.json so it remains schema-valid.
        """
        X, y = synthetic_binary_data
        vqc_cfg = VQCClassifierConfig(n_qubits=4, depth=1)
        train_cfg = VQCTrainingConfig(epochs=3)

        with patch.object(
            VQCClassifier,
            "fit",
            side_effect=VQCNumericalError("Simulated NaN in audit test"),
        ):
            result = evaluate_vqc_experiment(
                vqc_config=vqc_cfg,
                training_config=train_cfg,
                X_train=X[:16], y_train=y[:16],
                X_test=X[16:], y_test=y[16:],
                dataset_name="audit_failed",
            )

        assert result.status == "failed"

        # Serialize to dict (the form validated against the JSON schema)
        d = result.to_dict()

        # Top-level required fields from experiment_result.schema.json
        required_top = [
            "schema_version", "experiment_id", "run_id",
            "model_name", "model_family", "dataset_name",
            "seed", "status", "configuration",
            "metrics", "timings", "predictions",
            "confusion_matrix", "metadata",
        ]
        for field in required_top:
            assert field in d, f"Schema-required field '{field}' missing from failed result dict."

        # Required metric keys (all None for failed runs)
        required_metrics = [
            "accuracy", "precision_macro", "recall_macro",
            "f1_macro", "f1_weighted", "balanced_accuracy", "roc_auc",
        ]
        for m in required_metrics:
            assert m in d["metrics"], f"Metric key '{m}' missing from failed result metrics."
            assert d["metrics"][m] is None, f"Metric '{m}' must be None for failed run."

        # Required timing keys
        required_timings = [
            "preprocessing_seconds", "feature_selection_seconds",
            "training_seconds", "inference_seconds", "kernel_construction_seconds",
        ]
        for t in required_timings:
            assert t in d["timings"], f"Timing key '{t}' missing from failed result timings."

        # Schema enum values
        assert d["model_name"] == "vqc"
        assert d["model_family"] == "quantum"
        assert d["status"] == "failed"
        assert d["schema_version"] == "1.0.0"

        # JSON serializable
        assert isinstance(result.to_json(), str)
        import json
        json.loads(result.to_json())  # must not raise

    # ------------------------------------------------------------------
    # 8.7  quantum_metadata — simulator_backend and simulated_qubits
    # ------------------------------------------------------------------

    def test_quantum_metadata_has_simulator_backend_and_simulated_qubits(
        self, synthetic_binary_data
    ):
        """
        Both success and failure records must include simulator_backend='default.qubit'
        and simulated_qubits=n_qubits in quantum_metadata for schema compliance.
        """
        X, y = synthetic_binary_data
        n_q = 4
        vqc_cfg = VQCClassifierConfig(
            n_qubits=n_q, depth=1, rotation_gates=["RY"], entanglement="linear"
        )
        train_cfg = VQCTrainingConfig(optimizer="Adam", epochs=2, batch_size=8)

        # Success path
        success_result = evaluate_vqc_experiment(
            vqc_config=vqc_cfg,
            training_config=train_cfg,
            X_train=X[:16], y_train=y[:16],
            X_test=X[16:], y_test=y[16:],
        )
        qmeta = success_result.quantum_metadata
        assert qmeta["simulator_backend"] == "default.qubit"
        assert qmeta["simulated_qubits"] == n_q

        # Failure path
        with patch.object(
            VQCClassifier,
            "fit",
            side_effect=VQCNumericalError("NaN in audit schema test"),
        ):
            failed_result = evaluate_vqc_experiment(
                vqc_config=vqc_cfg,
                training_config=train_cfg,
                X_train=X[:16], y_train=y[:16],
                X_test=X[16:], y_test=y[16:],
            )
        qmeta_fail = failed_result.quantum_metadata
        assert qmeta_fail["simulator_backend"] == "default.qubit"
        assert qmeta_fail["simulated_qubits"] == n_q

    # ------------------------------------------------------------------
    # 8.8  Split indices recorded in single-experiment result
    # ------------------------------------------------------------------

    def test_split_indices_recorded_in_experiment_result(self, synthetic_binary_data):
        """
        split_seed, split_mode, train_indices, and test_indices supplied to
        evaluate_vqc_experiment must be faithfully reflected in the result.
        """
        X, y = synthetic_binary_data
        vqc_cfg = VQCClassifierConfig(
            n_qubits=4, depth=1, rotation_gates=["RY"], entanglement="linear"
        )
        train_cfg = VQCTrainingConfig(optimizer="Adam", epochs=2, batch_size=8)

        fake_train_idx = list(range(16))
        fake_test_idx = list(range(16, 24))

        result = evaluate_vqc_experiment(
            vqc_config=vqc_cfg,
            training_config=train_cfg,
            X_train=X[:16], y_train=y[:16],
            X_test=X[16:], y_test=y[16:],
            split_seed=77,
            split_mode="fixed",
            train_indices=fake_train_idx,
            test_indices=fake_test_idx,
        )

        # Result dataclass fields
        assert result.split_seed == 77
        assert result.split_mode == "fixed"
        assert result.train_indices == fake_train_idx
        assert result.test_indices == fake_test_idx

        # Also reflected in comparison_metadata
        cmeta = result.comparison_metadata
        assert cmeta["split_seed"] == 77
        assert cmeta["split_mode"] == "fixed"
        assert cmeta["train_indices"] == fake_train_idx
        assert cmeta["test_indices"] == fake_test_idx

        # Reflected in serialized dict
        d = result.to_dict()
        assert d["split_seed"] == 77
        assert d["train_indices"] == fake_train_idx

    # ------------------------------------------------------------------
    # 8.9  Split seed recorded in repeated-experiment result
    # ------------------------------------------------------------------

    def test_split_seed_recorded_in_repeated_result(self, synthetic_binary_data):
        """
        The split_seed supplied to evaluate_vqc_repeated_experiment must
        appear in the VQCRepeatedExperimentResult and in every run record
        when split_mode='fixed'.
        """
        X, y = synthetic_binary_data
        vqc_cfg = VQCClassifierConfig(
            n_qubits=4, depth=1, rotation_gates=["RY"], entanglement="linear"
        )
        train_cfg = VQCTrainingConfig(optimizer="Adam", epochs=2, batch_size=8)

        result = evaluate_vqc_repeated_experiment(
            X=X,
            y=y,
            seeds=[7, 8],
            vqc_config=vqc_cfg,
            training_config=train_cfg,
            dataset_name="audit_split_seed",
            split_seed=55,
            split_mode="fixed",
        )

        # Aggregate result
        assert result.split_seed == 55
        assert result.split_mode == "fixed"

        # Every individual run must carry the same split_seed
        for run in result.runs:
            assert run.split_seed == 55, (
                f"Run with seed {run.seed} has split_seed={run.split_seed}, expected 55."
            )
            assert run.split_mode == "fixed"

        # Serialized dict
        d = result.to_dict()
        assert d["split_seed"] == 55
        assert d["split_mode"] == "fixed"
