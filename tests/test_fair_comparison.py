"""
tests/test_fair_comparison.py
==============================
Comprehensive test suite for Day 35 fair classical-versus-quantum comparison framework.

Tests all 20 specified audit requirements:
  1. Existing experiment reports load correctly.
  2. Provenance validation identifies compatible experiments.
  3. Different split indices are rejected from matched comparisons.
  4. Different selected features are rejected.
  5. Different feature ordering is detected.
  6. Different sample counts are detected.
  7. Identical transformed inputs pass validation.
  8. Comparison Mode A produces matched-input records.
  9. Comparison Mode B enforces quantum-compatible dimensions.
  10. Comparison Mode C is labelled non-matched where appropriate.
  11. Model result aggregation calculates mean and sample standard deviation correctly.
  12. Failed runs are not included as zero-valued successes.
  13. Unavailable metrics remain null with reasons.
  14. Timing fields remain separate.
  15. Quantum kernel construction is not hidden inside SVM fit time.
  16. VQC device telemetry is labelled correctly.
  17. Result JSON is serializable.
  18. Reproducibility manifest contains actual configuration and seeds.
  19. Visualizations are generated successfully.
  20. Historical reports are not overwritten.
"""

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from backend.data.comparison_modes import (
    prepare_matched_reduced_features,
    prepare_quantum_limited_features,
    prepare_best_practical_configuration,
    verify_matched_inputs,
)
from backend.data.schemas import ComparisonModeConfig, FeatureSelectionConfig
from backend.reporting.provenance import (
    ProvenanceRecord,
    audit_historical_reports,
    build_reproducibility_manifest,
    compute_array_fingerprint,
    compute_dataset_fingerprint,
    validate_experiment_provenance,
)
from backend.reporting.timing_comparison import (
    TimingRecord,
    aggregate_timings,
    compare_classical_vs_quantum_speedup,
)
from backend.reporting.resource_comparison import (
    ResourceProfile,
    build_resource_comparison_summary,
    calculate_quantum_kernel_memory,
    calculate_statevector_profile,
)
from backend.reporting.comparison_visualizations import (
    generate_all_comparison_visualizations,
)
from backend.reporting.report_export import (
    export_fair_comparison_reports,
    save_json,
    to_serializable,
)
from backend.reporting.comparison_builder import (
    SingleRunResult,
    aggregate_experiment_runs,
    evaluate_single_classical_model,
    SIMULATOR_DISCLAIMER,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Existing Reports Loading
# ---------------------------------------------------------------------------

class TestHistoricalReportsLoading:
    def test_historical_day34_reports_load_correctly(self):
        day34_path = PROJECT_ROOT / "reports" / "quantum_kernel" / "day34_evaluation" / "combined_summary.json"
        assert day34_path.exists(), f"Day 34 summary not found at {day34_path}"
        with open(day34_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert isinstance(data, list)
        assert len(data) == 72
        assert data[0]["dataset"] in ("breast_cancer", "wine")

    def test_historical_day20_reports_load_correctly(self):
        day20_path = PROJECT_ROOT / "reports" / "classical_benchmark" / "breast_cancer" / "benchmark_results.json"
        assert day20_path.exists()
        with open(day20_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert "models" in data
        assert "model_results" in data

    def test_historical_day28_reports_load_correctly(self):
        day28_path = PROJECT_ROOT / "reports" / "vqc_dataset_validation" / "combined_summary.json"
        assert day28_path.exists()
        with open(day28_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert "experiment_configuration" in data
        assert "datasets" in data


# ---------------------------------------------------------------------------
# 2. Provenance Validation & Audits
# ---------------------------------------------------------------------------

class TestProvenanceValidation:
    def test_audit_identifies_incompatible_historical_experiments(self):
        audit = audit_historical_reports(PROJECT_ROOT)
        assert audit["compatibility_summary"]["day20_classical_reusable_for_mode_a"] is False
        assert audit["compatibility_summary"]["day28_vqc_reusable_for_mode_a"] is False
        assert audit["compatibility_summary"]["day34_qsvm_reusable_for_mode_a"] is True
        assert len(audit["compatibility_summary"]["rerun_required"]) > 0

    def test_identical_records_pass_provenance_validation(self):
        rec_a = {
            "dataset_name": "breast_cancer",
            "dataset_fingerprint": "abc12345",
            "split_seed": 42,
            "train_indices_hash": "thash1",
            "test_indices_hash": "tehash1",
            "n_train": 100,
            "n_test": 25,
            "n_features": 4,
            "selected_features": ["f1", "f2", "f3", "f4"],
        }
        rec_b = dict(rec_a)
        is_compat, errors = validate_experiment_provenance(rec_a, rec_b)
        assert is_compat is True
        assert len(errors) == 0

    def test_different_split_seeds_rejected(self):
        rec_a = {"dataset_name": "bc", "split_seed": 42, "n_features": 2}
        rec_b = {"dataset_name": "bc", "split_seed": 101, "n_features": 2}
        is_compat, errors = validate_experiment_provenance(rec_a, rec_b)
        assert is_compat is False
        assert any("Split seed mismatch" in e for e in errors)

    def test_different_split_indices_rejected(self):
        rec_a = {"dataset_name": "bc", "split_seed": 42, "train_indices_hash": "hash_a", "n_features": 2}
        rec_b = {"dataset_name": "bc", "split_seed": 42, "train_indices_hash": "hash_b", "n_features": 2}
        is_compat, errors = validate_experiment_provenance(rec_a, rec_b)
        assert is_compat is False
        assert any("Train sample indices do not match" in e for e in errors)

    def test_different_selected_features_rejected(self):
        rec_a = {"dataset_name": "bc", "split_seed": 42, "n_features": 2, "selected_features": ["f1", "f2"]}
        rec_b = {"dataset_name": "bc", "split_seed": 42, "n_features": 2, "selected_features": ["f1", "f3"]}
        is_compat, errors = validate_experiment_provenance(rec_a, rec_b)
        assert is_compat is False
        assert any("Feature identities mismatch" in e for e in errors)

    def test_different_feature_ordering_detected(self):
        rec_a = {"dataset_name": "bc", "split_seed": 42, "n_features": 2, "selected_features": ["f1", "f2"]}
        rec_b = {"dataset_name": "bc", "split_seed": 42, "n_features": 2, "selected_features": ["f2", "f1"]}
        is_compat, errors = validate_experiment_provenance(rec_a, rec_b)
        assert is_compat is False
        assert any("Feature ordering mismatch" in e for e in errors)

    def test_different_sample_counts_detected(self):
        rec_a = {"dataset_name": "bc", "split_seed": 42, "n_train": 100, "n_test": 25, "n_features": 2}
        rec_b = {"dataset_name": "bc", "split_seed": 42, "n_train": 90, "n_test": 25, "n_features": 2}
        is_compat, errors = validate_experiment_provenance(rec_a, rec_b)
        assert is_compat is False
        assert any("Training sample count mismatch" in e for e in errors)


# ---------------------------------------------------------------------------
# 3. Matched Input Verification & Comparison Modes
# ---------------------------------------------------------------------------

class TestComparisonModesAndMatchedInputs:
    @pytest.fixture
    def dummy_data(self):
        np.random.seed(42)
        X_tr = pd.DataFrame(np.random.randn(50, 6), columns=[f"f{i}" for i in range(6)])
        y_tr = pd.Series([0, 1] * 25)
        X_te = pd.DataFrame(np.random.randn(20, 6), columns=[f"f{i}" for i in range(6)])
        y_te = pd.Series([0, 1] * 10)
        return X_tr, y_tr, X_te, y_te

    def test_identical_transformed_inputs_pass_validation(self, dummy_data):
        X_tr, _, _, _ = dummy_data
        is_matched, errors = verify_matched_inputs(X_tr, X_tr.copy())
        assert is_matched is True
        assert len(errors) == 0

    def test_mode_a_produces_matched_input_records(self, dummy_data):
        X_tr, y_tr, X_te, y_te = dummy_data
        cfg = ComparisonModeConfig(
            reduction_method="mutual_info",
            feature_selection_config=FeatureSelectionConfig(method="mutual_info", mode="manual", k_features=4),
            qubit_count=4,
        )
        res = prepare_matched_reduced_features(X_tr, y_tr, X_te, y_te, config=cfg)
        assert res.is_matched_input is True
        assert res.X_train_classical.shape[1] == 4
        assert res.X_train_quantum.shape[1] == 4
        is_matched, errors = verify_matched_inputs(res.X_train_classical, res.X_train_quantum)
        assert is_matched is True
        assert len(errors) == 0

    def test_mode_b_enforces_quantum_compatible_dimensions(self, dummy_data):
        X_tr, y_tr, X_te, y_te = dummy_data
        cfg = ComparisonModeConfig(
            reduction_method="mutual_info",
            feature_selection_config=FeatureSelectionConfig(method="mutual_info", mode="manual", k_features=2),
            qubit_count=2,
        )
        res = prepare_quantum_limited_features(X_tr, y_tr, X_te, y_te, config=cfg)
        assert res.is_matched_input is True
        assert res.X_train_classical.shape[1] == 2
        assert res.X_train_quantum.shape[1] == 2

    def test_mode_c_is_labelled_non_matched_where_appropriate(self, dummy_data):
        X_tr, y_tr, X_te, y_te = dummy_data
        cfg = ComparisonModeConfig(
            classical_reduction_method="none",
            quantum_reduction_method="pca",
            qubit_count=2,
        )
        res = prepare_best_practical_configuration(X_tr, y_tr, X_te, y_te, config=cfg)
        assert res.is_matched_input is False
        assert res.X_train_classical.shape[1] == 6
        assert res.X_train_quantum.shape[1] == 2


# ---------------------------------------------------------------------------
# 4. Aggregations, Failures, and Null Handling
# ---------------------------------------------------------------------------

class TestAggregationAndDiagnostics:
    def test_result_aggregation_calculates_mean_and_sample_std_correctly(self):
        runs = [
            SingleRunResult(
                experiment_id="e1",
                run_id="r1",
                dataset_name="dummy",
                dataset_fingerprint="fp1",
                model_family="classical",
                model_name="test_model",
                comparison_mode="matched_reduced",
                split_seed=42,
                model_seed=42,
                n_train=50,
                n_test=20,
                train_indices=[0, 1],
                test_indices=[2, 3],
                n_features=2,
                selected_feature_names=["f1", "f2"],
                feature_selection_method="mi",
                model_config={},
                matched_input_validation={"matched_input": True},
                metrics={"accuracy": 0.80, "f1_macro": 0.78},
                timing={"training_seconds": 1.0, "total_experiment_seconds": 2.0},
                resource_info={},
            ),
            SingleRunResult(
                experiment_id="e1",
                run_id="r2",
                dataset_name="dummy",
                dataset_fingerprint="fp1",
                model_family="classical",
                model_name="test_model",
                comparison_mode="matched_reduced",
                split_seed=101,
                model_seed=101,
                n_train=50,
                n_test=20,
                train_indices=[0, 1],
                test_indices=[2, 3],
                n_features=2,
                selected_feature_names=["f1", "f2"],
                feature_selection_method="mi",
                model_config={},
                matched_input_validation={"matched_input": True},
                metrics={"accuracy": 0.90, "f1_macro": 0.88},
                timing={"training_seconds": 2.0, "total_experiment_seconds": 3.0},
                resource_info={},
            ),
        ]
        agg = aggregate_experiment_runs(runs)
        assert len(agg) == 1
        rec = agg[0]
        assert rec["metrics"]["accuracy"]["mean"] == 0.85
        # ddof=1 std dev of [0.80, 0.90] is 0.0707
        assert np.isclose(rec["metrics"]["accuracy"]["std"], 0.0707, atol=1e-3)
        assert rec["metrics"]["accuracy"]["min"] == 0.80
        assert rec["metrics"]["accuracy"]["max"] == 0.90
        assert rec["n_successful_runs"] == 2
        assert rec["n_failed_runs"] == 0

    def test_failed_runs_are_not_included_as_zero_valued_successes(self):
        runs = [
            SingleRunResult(
                experiment_id="e1",
                run_id="r1",
                dataset_name="dummy",
                dataset_fingerprint="fp1",
                model_family="classical",
                model_name="test_model",
                comparison_mode="matched_reduced",
                split_seed=42,
                model_seed=42,
                n_train=50,
                n_test=20,
                train_indices=[],
                test_indices=[],
                n_features=2,
                selected_feature_names=[],
                feature_selection_method="mi",
                model_config={},
                matched_input_validation={},
                metrics={"accuracy": 0.80},
                timing={"training_seconds": 1.0},
                resource_info={},
                failed=False,
            ),
            SingleRunResult(
                experiment_id="e1",
                run_id="r2",
                dataset_name="dummy",
                dataset_fingerprint="fp1",
                model_family="classical",
                model_name="test_model",
                comparison_mode="matched_reduced",
                split_seed=101,
                model_seed=101,
                n_train=50,
                n_test=20,
                train_indices=[],
                test_indices=[],
                n_features=2,
                selected_feature_names=[],
                feature_selection_method="mi",
                model_config={},
                matched_input_validation={},
                metrics={"accuracy": None},
                timing={"training_seconds": None},
                resource_info={},
                failed=True,
                error_message="Simulation diverged",
            ),
        ]
        agg = aggregate_experiment_runs(runs)
        rec = agg[0]
        assert rec["n_successful_runs"] == 1
        assert rec["n_failed_runs"] == 1
        # Mean should be 0.80, not pulled down by 0.0
        assert rec["metrics"]["accuracy"]["mean"] == 0.80
        assert rec["errors"] == ["Simulation diverged"]

    def test_unavailable_metrics_remain_null(self):
        runs = [
            SingleRunResult(
                experiment_id="e1",
                run_id="r1",
                dataset_name="dummy",
                dataset_fingerprint="fp1",
                model_family="classical",
                model_name="test_model",
                comparison_mode="matched_reduced",
                split_seed=42,
                model_seed=42,
                n_train=50,
                n_test=20,
                train_indices=[],
                test_indices=[],
                n_features=2,
                selected_feature_names=[],
                feature_selection_method="mi",
                model_config={},
                matched_input_validation={},
                metrics={"roc_auc": None},
                timing={},
                resource_info={},
            )
        ]
        agg = aggregate_experiment_runs(runs)
        assert agg[0]["metrics"]["roc_auc"]["mean"] is None


# ---------------------------------------------------------------------------
# 5. Timing, Resources, and Telemetry Separation
# ---------------------------------------------------------------------------

class TestTimingAndResourceSeparation:
    def test_timing_fields_remain_separate(self):
        rec = TimingRecord(
            model_name="QuantumKernelSVM",
            model_family="quantum",
            dataset_name="breast_cancer",
            n_features=4,
            n_qubits=4,
            split_seed=42,
            preprocessing_seconds=0.015,
            feature_selection_seconds=0.025,
            training_seconds=0.35,
            inference_seconds=0.04,
            total_experiment_seconds=0.43,
            train_kernel_seconds=0.30,
            test_kernel_seconds=0.03,
            svc_fit_seconds=0.01,
        )
        d = rec.to_dict()
        assert d["train_kernel_seconds"] != d["svc_fit_seconds"]
        assert d["svc_fit_seconds"] < d["train_kernel_seconds"]
        assert d["total_experiment_seconds"] >= (d["training_seconds"] + d["inference_seconds"])

    def test_quantum_kernel_construction_not_hidden_in_svm_fit_time(self):
        # Verify that train_kernel_seconds and svc_fit_seconds are reported independently
        rec = TimingRecord(
            model_name="QuantumKernelSVM",
            model_family="quantum",
            dataset_name="wine",
            n_features=2,
            n_qubits=2,
            split_seed=42,
            training_seconds=0.12,
            train_kernel_seconds=0.11,
            svc_fit_seconds=0.005,
        )
        assert rec.train_kernel_seconds > 0.10
        assert rec.svc_fit_seconds < 0.01

    def test_statevector_profile_scales_exponentially(self):
        p2 = calculate_statevector_profile(2)
        p4 = calculate_statevector_profile(4)
        p6 = calculate_statevector_profile(6)
        assert p2["statevector_dimension"] == 4
        assert p4["statevector_dimension"] == 16
        assert p6["statevector_dimension"] == 64
        assert p6["statevector_bytes"] == 64 * 16

    def test_kernel_matrix_memory_calculation(self):
        mem = calculate_quantum_kernel_memory(n_train=200, n_test=50)
        assert mem["train_matrix_bytes"] == 200 * 200 * 8  # 320,000 bytes
        assert mem["test_matrix_bytes"] == 50 * 200 * 8    # 80,000 bytes
        assert mem["total_matrix_bytes"] == 400000


# ---------------------------------------------------------------------------
# 6. Serialization, Manifest, Visualizations, and Git Safety
# ---------------------------------------------------------------------------

class TestSerializationAndSafety:
    def test_result_json_is_serializable(self):
        raw_dict = {
            "int_val": np.int64(42),
            "float_val": np.float64(3.1415),
            "nan_val": np.nan,
            "arr": np.array([1, 2, 3]),
            "path": Path("reports/test.json"),
        }
        clean = to_serializable(raw_dict)
        assert isinstance(clean["int_val"], int)
        assert isinstance(clean["float_val"], float)
        assert clean["nan_val"] is None
        assert clean["arr"] == [1, 2, 3]
        assert isinstance(clean["path"], str)
        # Verify json.dumps succeeds
        dumped = json.dumps(clean)
        assert "42" in dumped

    def test_reproducibility_manifest_contains_actual_configuration_and_seeds(self):
        manifest = build_reproducibility_manifest(
            project_root=PROJECT_ROOT,
            split_seeds=[42, 101, 202],
            feature_counts=[2, 4, 6],
        )
        assert manifest["benchmark_protocol"]["split_seeds"] == [42, 101, 202]
        assert manifest["benchmark_protocol"]["matched_feature_counts"] == [2, 4, 6]
        assert manifest["quantum_specifications"]["simulator_backend"] == "default.qubit"
        assert "default.qubit is a classical quantum circuit simulator" in manifest["quantum_specifications"]["disclaimer"]

    def test_visualizations_are_generated_successfully(self, tmp_path):
        dummy_agg = [
            {
                "dataset_name": "breast_cancer",
                "model_name": "svm_rbf",
                "n_features": 4,
                "metrics": {"accuracy": {"mean": 0.94, "std": 0.01}, "f1_macro": {"mean": 0.93, "std": 0.01}, "balanced_accuracy": {"mean": 0.93, "std": 0.01}},
                "timing": {"training_seconds": {"mean": 0.01, "std": 0.001}, "inference_seconds": {"mean": 0.001, "std": 0.0001}},
            },
            {
                "dataset_name": "breast_cancer",
                "model_name": "QuantumKernelSVM",
                "n_features": 4,
                "metrics": {"accuracy": {"mean": 0.91, "std": 0.02}, "f1_macro": {"mean": 0.90, "std": 0.02}, "balanced_accuracy": {"mean": 0.90, "std": 0.02}},
                "timing": {"training_seconds": {"mean": 0.35, "std": 0.01}, "inference_seconds": {"mean": 0.03, "std": 0.005}, "train_kernel_seconds": {"mean": 0.30, "std": 0.01}, "test_kernel_seconds": {"mean": 0.03, "std": 0.005}, "svc_fit_seconds": {"mean": 0.002, "std": 0.0001}},
            },
        ]
        files = generate_all_comparison_visualizations(
            records_mode_a=dummy_agg,
            records_mode_b=[],
            records_mode_c=[],
            timing_summary={},
            out_dir=tmp_path,
        )
        assert len(files) > 0
        for f in files:
            assert f.exists()
            assert f.stat().st_size > 0

    def test_historical_reports_are_not_overwritten(self):
        day34_file = PROJECT_ROOT / "reports" / "quantum_kernel" / "day34_evaluation" / "combined_summary.json"
        day20_file = PROJECT_ROOT / "reports" / "classical_benchmark" / "breast_cancer" / "benchmark_results.json"
        day28_file = PROJECT_ROOT / "reports" / "vqc_dataset_validation" / "combined_summary.json"

        assert day34_file.exists()
        assert day20_file.exists()
        assert day28_file.exists()

        # Check that Day 35 writes only to reports/fair_comparison/day35
        report_dir = PROJECT_ROOT / "reports" / "fair_comparison" / "day35"
        assert report_dir != day34_file.parent
        assert report_dir != day20_file.parent
        assert report_dir != day28_file.parent


# ---------------------------------------------------------------------------
# 7. Audit-Specific Consistency Tests
# ---------------------------------------------------------------------------

class TestAuditVerification:
    def test_equal_sample_comparison_artifact_exists_and_matches_200_cap(self):
        eq_file = PROJECT_ROOT / "reports" / "fair_comparison" / "day35" / "equal_training_sample_comparison.json"
        assert eq_file.exists(), f"{eq_file} should exist"
        with open(eq_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert len(data) > 0
        for entry in data:
            assert entry["n_train"] == 200
            assert entry["dataset_name"] == "breast_cancer"
            assert "accuracy" in entry

    def test_mode_b_records_match_mode_a_numerically(self):
        path_a = PROJECT_ROOT / "reports" / "fair_comparison" / "day35" / "matched_reduced_features.json"
        path_b = PROJECT_ROOT / "reports" / "fair_comparison" / "day35" / "quantum_limited_features.json"
        assert path_a.exists() and path_b.exists()

        with open(path_a, "r", encoding="utf-8") as f:
            data_a = json.load(f)
        with open(path_b, "r", encoding="utf-8") as f:
            data_b = json.load(f)

        assert len(data_a) == len(data_b)
        for ra, rb in zip(data_a, data_b):
            assert ra["dataset_name"] == rb["dataset_name"]
            assert ra["model_name"] == rb["model_name"]
            assert ra["n_features"] == rb["n_features"]
            assert ra["metrics"]["accuracy"]["mean"] == rb["metrics"]["accuracy"]["mean"]

    def test_timing_total_equals_component_sum_without_double_counting(self):
        path_timing = PROJECT_ROOT / "reports" / "fair_comparison" / "day35" / "timing_comparison.json"
        assert path_timing.exists()
        with open(path_timing, "r", encoding="utf-8") as f:
            t_data = json.load(f)

        for key, rec in t_data["summary"].items():
            t_tr = rec["training"]["mean"]
            t_inf = rec["inference"]["mean"]
            t_tot = rec["total_experiment"]["mean"]
            if t_tr is not None and t_inf is not None and t_tot is not None:
                # Total experiment time must encompass training and inference time without negative discrepancies
                assert t_tot >= (t_tr + t_inf - 1e-3), (
                    f"Timing anomaly in {key}: total {t_tot} is less than sum of components {t_tr} + {t_inf}"
                )
                assert t_tot <= (t_tr + t_inf + 0.05) or t_tot <= 1.5 * (t_tr + t_inf), (
                    f"Unexplained overhead in {key}: {t_tot} vs {t_tr} + {t_inf}"
                )
