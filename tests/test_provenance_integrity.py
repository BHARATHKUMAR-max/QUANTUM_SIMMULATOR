"""Provenance Integrity and Version Detection Tests.

Verifies:
1. New experiment provenance uses the installed runtime `qml.__version__`.
2. The experiment manager dynamically detects PennyLane version without hardcoding.
3. Repository fallback uses the installed version when the version field is absent or None.
4. Historical experiment version records remain unchanged when explicitly stored.
5. Missing or unavailable PennyLane imports are handled safely with an 'unknown' fallback.
"""

from __future__ import annotations

import sys
from unittest.mock import patch
import pytest
import pennylane as qml
import sklearn
from fastapi.testclient import TestClient

from backend.api.dataset_manager import reset_dataset_manager
from backend.api.experiment_manager import (
    get_experiment_manager,
    get_installed_pennylane_version,
    get_provenance_metadata,
    reset_experiment_manager,
)
from backend.api.main import app
from backend.storage.experiment_repository import (
    ExperimentRepository,
    _get_default_pennylane_version,
)


@pytest.fixture(autouse=True)
def clean_state(tmp_path):
    """Ensure clean experiment manager and temporary SQLite database for tests."""
    reset_dataset_manager()
    reset_experiment_manager()
    yield
    reset_experiment_manager()
    reset_dataset_manager()


@pytest.fixture
def client():
    return TestClient(app)


def _get_minimal_payload() -> dict:
    return {
        "experiment_name": "Provenance Test Experiment",
        "dataset_id": "breast_cancer",
        "comparison_mode": "matched_reduced",
        "classical_models": [{"model_name": "dummy", "enabled": True, "hyperparameters": {}}],
        "quantum_models": [],
        "evaluation": {
            "n_repeats": 1,
            "test_size": 0.2,
            "random_seed": 42,
            "metrics": ["accuracy"],
        },
    }


def test_new_experiment_provenance_uses_runtime_qml_version(client: TestClient):
    """Verify new experiment submission uses runtime qml.__version__ and sklearn.__version__."""
    meta = get_provenance_metadata()
    assert meta["pennylane_version"] == qml.__version__
    assert meta["scikit_learn_version"] == sklearn.__version__
    assert meta["pennylane_version"] == "0.45.1"
    assert meta["scikit_learn_version"] == "1.9.1"

    # Submit via API
    res = client.post("/api/v1/experiments/run", json=_get_minimal_payload())
    assert res.status_code == 202
    exp_id = res.json()["experiment_id"]

    # Verify snapshot config endpoint
    snap_res = client.get(f"/api/v1/experiments/{exp_id}/config")
    assert snap_res.status_code == 200
    snap = snap_res.json()
    assert snap["environment_provenance"]["pennylane_version"] == qml.__version__
    assert snap["environment_provenance"]["scikit_learn_version"] == sklearn.__version__

    # Verify repository storage record
    manager = get_experiment_manager()
    repo_record = manager.repository.get_experiment(exp_id)
    assert repo_record["pennylane_version"] == qml.__version__
    assert repo_record["scikit_learn_version"] == sklearn.__version__


def test_experiment_manager_does_not_hardcode_version():
    """Verify experiment manager dynamically reads mocked versions rather than static strings."""
    with patch("pennylane.__version__", "1.99.0"):
        assert get_installed_pennylane_version() == "1.99.0"
        meta = get_provenance_metadata()
        assert meta["pennylane_version"] == "1.99.0"


def test_repository_fallback_uses_installed_version(tmp_path):
    """Verify repository fallback populates runtime version when pennylane_version is omitted or None."""
    db_file = tmp_path / "test_repo_fallback.db"
    repo = ExperimentRepository(db_path=db_file)
    repo.initialize_database()

    # Save experiment without pennylane_version
    record_no_ver = {
        "experiment_id": "test-fallback-001",
        "experiment_name": "Fallback Test",
        "dataset_id": "breast_cancer",
        # pennylane_version omitted
    }
    repo.save_experiment(record_no_ver)

    retrieved = repo.get_experiment("test-fallback-001")
    assert retrieved is not None
    assert retrieved["pennylane_version"] == qml.__version__

    # Save experiment with pennylane_version explicitly None
    record_none_ver = {
        "experiment_id": "test-fallback-002",
        "experiment_name": "None Version Test",
        "dataset_id": "breast_cancer",
        "pennylane_version": None,
    }
    repo.save_experiment(record_none_ver)

    retrieved_none = repo.get_experiment("test-fallback-002")
    assert retrieved_none is not None
    assert retrieved_none["pennylane_version"] == qml.__version__


def test_explicitly_stored_historical_version_remains_unchanged(tmp_path):
    """Verify that explicitly supplied historical versions (e.g. 0.40.0) are preserved exactly."""
    db_file = tmp_path / "test_historical.db"
    repo = ExperimentRepository(db_path=db_file)
    repo.initialize_database()

    historical_record = {
        "experiment_id": "hist-exp-1234",
        "experiment_name": "Historical Run",
        "dataset_id": "breast_cancer",
        "pennylane_version": "0.40.0",
        "scikit_learn_version": "1.6.0",
        "python_version": "3.11.0",
        "environment_provenance": {
            "pennylane_version": "0.40.0",
            "scikit_learn_version": "1.6.0",
        },
    }
    repo.save_experiment(historical_record)

    loaded = repo.get_experiment("hist-exp-1234")
    assert loaded is not None
    # Must preserve the historical value exactly
    assert loaded["pennylane_version"] == "0.40.0"
    assert loaded["scikit_learn_version"] == "1.6.0"
    assert loaded["python_version"] == "3.11.0"
    assert loaded["environment_provenance"]["pennylane_version"] == "0.40.0"


def test_missing_or_unavailable_pennylane_handled_safely():
    """Verify that if pennylane import fails, fallback returns 'unknown' without crashing."""
    with patch.dict(sys.modules, {"pennylane": None}):
        assert get_installed_pennylane_version() == "unknown"
        assert _get_default_pennylane_version() == "unknown"
        meta = get_provenance_metadata()
        assert meta["pennylane_version"] == "unknown"
        assert meta["scikit_learn_version"] == sklearn.__version__
