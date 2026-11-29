"""Unit Tests for Pydantic API Schemas and Server-Side Validation.

Tests dataset schemas, preprocessing rules, classical model parameter boundaries,
quantum circuit guardrails (strictly 2 to 10 qubits), evaluation configs, and error formats.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from backend.api.schemas.common import ErrorDetail, ErrorResponse, HealthCheckResponse
from backend.api.schemas.datasets import (
    DatasetMetadata,
    DatasetProfileResponse,
    DatasetSourceRequest,
    DatasetUploadResponse,
    TargetSelectionRequest,
)
from backend.api.schemas.evaluation import (
    ConfusionMatrixResponse,
    EvaluationConfigRequest,
    EvaluationMetricsResponse,
    TimingMetricsResponse,
)
from backend.api.schemas.experiment import (
    ExperimentErrorResponse,
    ExperimentProgressResponse,
    ExperimentState,
    ExperimentStatusResponse,
)
from backend.api.schemas.models import (
    ClassicalModelItem,
    DummyHyperparameters,
    MLPHyperparameters,
    RandomForestHyperparameters,
    SVMHyperparameters,
)
from backend.api.schemas.preprocessing import PreprocessingConfigRequest
from backend.api.schemas.quantum import QuantumConfigRequest


class TestDatasetSchemas:
    """Tests for dataset request and response schemas."""

    def test_valid_builtin_dataset_requests(self):
        bc_req = DatasetSourceRequest(source_type="builtin", dataset_name="breast_cancer")
        assert bc_req.dataset_name == "breast_cancer"
        wine_req = DatasetSourceRequest(source_type="builtin", dataset_name="wine")
        assert wine_req.dataset_name == "wine"

    def test_invalid_builtin_dataset_name_rejected(self):
        with pytest.raises(ValidationError) as exc_info:
            DatasetSourceRequest(source_type="builtin", dataset_name="iris")
        assert "Invalid builtin dataset" in str(exc_info.value)

    def test_upload_requires_target_column(self):
        with pytest.raises(ValidationError) as exc_info:
            DatasetSourceRequest(source_type="upload", dataset_name="custom", file_path="data.csv")
        assert "target_column must be specified" in str(exc_info.value)

    def test_path_traversal_in_file_path_rejected(self):
        with pytest.raises(ValidationError) as exc_info:
            DatasetSourceRequest(
                source_type="upload",
                dataset_name="custom",
                file_path="../../etc/passwd",
                target_column="target",
            )
        assert "path traversal" in str(exc_info.value).lower()

    def test_absolute_system_path_rejected(self):
        with pytest.raises(ValidationError) as exc_info:
            DatasetSourceRequest(
                source_type="upload",
                dataset_name="custom",
                file_path="C:\\Windows\\System32\\calc.exe",
                target_column="target",
            )
        assert "rejected" in str(exc_info.value).lower()

    def test_dataset_metadata_validation(self):
        meta = DatasetMetadata(
            dataset_id="bc",
            dataset_name="Breast Cancer",
            source_type="builtin",
            sample_count=569,
            feature_count=30,
            class_count=2,
            feature_names=["f1", "f2"],
            class_labels=["0", "1"],
            target_column="diagnosis",
            is_valid=True,
        )
        assert meta.sample_count == 569
        assert meta.is_valid is True


class TestPreprocessingSchemas:
    """Tests for preprocessing configuration validation."""

    def test_valid_preprocessing_default(self):
        cfg = PreprocessingConfigRequest(scaling="standard", imputation="mean")
        assert cfg.scaling == "standard"
        assert cfg.feature_selection_method == "none"

    def test_mutual_info_requires_k_features(self):
        with pytest.raises(ValidationError) as exc_info:
            PreprocessingConfigRequest(feature_selection_method="mutual_info", k_features=None)
        assert "k_features must be specified" in str(exc_info.value)

    def test_anova_f_requires_k_features(self):
        with pytest.raises(ValidationError) as exc_info:
            PreprocessingConfigRequest(feature_selection_method="anova_f", k_features=None)
        assert "k_features must be specified" in str(exc_info.value)

    def test_valid_mutual_info_with_k_features(self):
        cfg = PreprocessingConfigRequest(feature_selection_method="mutual_info", k_features=4)
        assert cfg.k_features == 4

    def test_pca_requires_components_or_variance(self):
        with pytest.raises(ValidationError) as exc_info:
            PreprocessingConfigRequest(feature_selection_method="pca")
        assert "PCA requires either" in str(exc_info.value)

    def test_valid_pca_with_variance_ratio(self):
        cfg = PreprocessingConfigRequest(feature_selection_method="pca", pca_variance_ratio=0.95)
        assert cfg.pca_variance_ratio == 0.95

    def test_invalid_correlation_threshold_bounds(self):
        with pytest.raises(ValidationError):
            PreprocessingConfigRequest(correlation_threshold=0.1)  # below 0.5
        with pytest.raises(ValidationError):
            PreprocessingConfigRequest(correlation_threshold=1.5)  # above 0.99

    def test_unsupported_scaling_option_rejected(self):
        with pytest.raises(ValidationError):
            PreprocessingConfigRequest(scaling="z_score")  # type: ignore


class TestClassicalModelSchemas:
    """Tests for classical model hyperparameter validation."""

    def test_dummy_classifier_hyperparameters(self):
        d = DummyHyperparameters(strategy="most_frequent")
        assert d.strategy == "most_frequent"
        with pytest.raises(ValidationError):
            DummyHyperparameters(strategy="invalid_strategy")  # type: ignore

    def test_svm_hyperparameters(self):
        svm = SVMHyperparameters(kernel="rbf", C=10.0, gamma="scale")
        assert svm.C == 10.0
        with pytest.raises(ValidationError):
            SVMHyperparameters(kernel="poly")  # type: ignore
        with pytest.raises(ValidationError):
            SVMHyperparameters(C=-1.0)
        with pytest.raises(ValidationError):
            SVMHyperparameters(gamma=-0.5)

    def test_mlp_hyperparameters(self):
        mlp = MLPHyperparameters(hidden_layer_sizes=[100, 50], activation="relu")
        assert mlp.hidden_layer_sizes == [100, 50]
        with pytest.raises(ValidationError):
            MLPHyperparameters(hidden_layer_sizes=[])
        with pytest.raises(ValidationError):
            MLPHyperparameters(hidden_layer_sizes=[-10])
        with pytest.raises(ValidationError):
            MLPHyperparameters(max_iter=5)  # min 10

    def test_random_forest_hyperparameters(self):
        rf = RandomForestHyperparameters(n_estimators=100, max_depth=5)
        assert rf.n_estimators == 100
        with pytest.raises(ValidationError):
            RandomForestHyperparameters(n_estimators=0)
        with pytest.raises(ValidationError):
            RandomForestHyperparameters(criterion="invalid_crit")  # type: ignore

    def test_classical_model_item_validation(self):
        item = ClassicalModelItem(
            model_id="svm",
            enabled=True,
            hyperparameters={"kernel": "linear", "C": 2.0},
        )
        assert item.model_id == "svm"


class TestQuantumValidationGuardrails:
    """Critical server-side validation tests for quantum circuit constraints."""

    def test_two_qubits_accepted(self):
        cfg = QuantumConfigRequest(n_qubits=2)
        assert cfg.n_qubits == 2

    def test_ten_qubits_accepted(self):
        cfg = QuantumConfigRequest(n_qubits=10)
        assert cfg.n_qubits == 10

    def test_one_qubit_strictly_rejected(self):
        with pytest.raises(ValidationError) as exc_info:
            QuantumConfigRequest(n_qubits=1)
        assert "n_qubits must be between 2 and 10" in str(exc_info.value)
        assert "1 qubit" in str(exc_info.value)

    def test_zero_or_negative_qubits_rejected(self):
        with pytest.raises(ValidationError):
            QuantumConfigRequest(n_qubits=0)
        with pytest.raises(ValidationError):
            QuantumConfigRequest(n_qubits=-4)

    def test_eleven_or_more_qubits_strictly_rejected(self):
        with pytest.raises(ValidationError) as exc_info:
            QuantumConfigRequest(n_qubits=11)
        assert "n_qubits must be between 2 and 10" in str(exc_info.value)
        with pytest.raises(ValidationError):
            QuantumConfigRequest(n_qubits=20)

    def test_circuit_depth_bounds(self):
        assert QuantumConfigRequest(circuit_depth=1).circuit_depth == 1
        assert QuantumConfigRequest(circuit_depth=4).circuit_depth == 4
        with pytest.raises(ValidationError):
            QuantumConfigRequest(circuit_depth=0)
        with pytest.raises(ValidationError):
            QuantumConfigRequest(circuit_depth=5)

    def test_unsupported_entanglement_rejected(self):
        with pytest.raises(ValidationError):
            QuantumConfigRequest(entanglement="all_to_all")  # type: ignore
        with pytest.raises(ValidationError):
            QuantumConfigRequest(entanglement="star")  # type: ignore

    def test_unsupported_optimizer_rejected(self):
        with pytest.raises(ValidationError):
            QuantumConfigRequest(optimizer="sgd")  # type: ignore
        with pytest.raises(ValidationError):
            QuantumConfigRequest(optimizer="qng")  # type: ignore

    def test_invalid_learning_rate_rejected(self):
        with pytest.raises(ValidationError):
            QuantumConfigRequest(learning_rate=0.0)
        with pytest.raises(ValidationError):
            QuantumConfigRequest(learning_rate=-0.01)
        with pytest.raises(ValidationError):
            QuantumConfigRequest(learning_rate=1.5)

    def test_unsupported_device_rejected(self):
        with pytest.raises(ValidationError) as exc_info:
            QuantumConfigRequest(device_name="qiskit.aer")
        assert "Unsupported quantum device" in str(exc_info.value)

    def test_rotation_gate_syntax_validation(self):
        assert QuantumConfigRequest(rotation_gates="RX+RY").rotation_gates == "RX+RY"
        assert QuantumConfigRequest(rotation_gates="RY").rotation_gates == "RY"
        with pytest.raises(ValidationError) as exc_info:
            QuantumConfigRequest(rotation_gates="H+CNOT")
        assert "Unsupported rotation gate" in str(exc_info.value)


class TestEvaluationAndStatusSchemas:
    """Tests for evaluation configs and experiment lifecycle state schemas."""

    def test_evaluation_config_validation(self):
        cfg = EvaluationConfigRequest(test_size=0.2, n_seeds=5, cv_folds=5)
        assert cfg.test_size == 0.2
        assert cfg.cv_folds == 5
        with pytest.raises(ValidationError):
            EvaluationConfigRequest(test_size=0.05)  # min 0.1
        with pytest.raises(ValidationError):
            EvaluationConfigRequest(test_size=0.6)   # max 0.5
        with pytest.raises(ValidationError):
            EvaluationConfigRequest(cv_folds=1)      # min 2
        with pytest.raises(ValidationError):
            EvaluationConfigRequest(cv_folds=20)     # max 10

    def test_experiment_state_enum(self):
        assert ExperimentState.PENDING == "pending"
        assert ExperimentState.RUNNING == "running"
        assert ExperimentState.COMPLETED == "completed"
        assert ExperimentState.from_str("created") == ExperimentState.PENDING
        assert ExperimentState.from_str("RUNNING") == ExperimentState.RUNNING

    def test_experiment_status_progress_bounds(self):
        st = ExperimentStatusResponse(
            experiment_id="exp-1",
            current_status=ExperimentState.RUNNING,
            progress_percentage=45.5,
            current_stage="training_vqc",
            models_total=10,
            models_completed=4,
        )
        assert st.progress_percentage == 45.5
        with pytest.raises(ValidationError):
            ExperimentStatusResponse(
                experiment_id="exp-2",
                current_status=ExperimentState.RUNNING,
                progress_percentage=150.0,  # max 100.0
            )

    def test_error_response_serialization(self):
        err = ErrorResponse(
            error_code="VALIDATION_ERROR",
            message="Field n_qubits out of range.",
            status_code=422,
            details=[ErrorDetail(field="n_qubits", message="Must be <= 10")],
        )
        d = err.model_dump()
        assert d["error_code"] == "VALIDATION_ERROR"
        assert d["status_code"] == 422
        assert len(d["details"]) == 1
