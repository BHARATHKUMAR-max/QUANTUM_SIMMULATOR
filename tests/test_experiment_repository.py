"""Tests for ExperimentRepository SQLite Data Access Layer.

Validates CRUD operations, monotonic progress updates, runs/aggregates storage,
audit event logging, and startup interrupted experiment recovery.
"""

from datetime import datetime, timezone
from pathlib import Path
import tempfile
from typing import Generator
import pytest

from backend.storage.experiment_repository import ExperimentRepository


@pytest.fixture
def repository() -> Generator[ExperimentRepository, None, None]:
    """Provide isolated repository instance on temporary SQLite database."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "test_repo.db"
        repo = ExperimentRepository(db_path=db_path)
        repo.initialize_database()
        yield repo


class TestExperimentRepositoryCRUD:
    """Test experiment creation, status updates, run storage, and deletion."""

    def test_save_and_get_experiment(self, repository: ExperimentRepository):
        """Verify experiment creation, snapshot storage, and full deserialization."""
        exp_id = "test-exp-001"
        data = {
            "experiment_id": exp_id,
            "experiment_name": "Repository Test Experiment",
            "description": "Testing repository CRUD",
            "dataset_id": "breast_cancer",
            "dataset_fingerprint": "abc123datasetfp",
            "comparison_mode": "matched_reduced",
            "preprocessing_config": {"numerical_scaling": "standard"},
            "classical_models_config": [{"model_name": "svm", "enabled": True}],
            "quantum_models_config": [{"model_id": "vqc", "n_qubits": 4, "circuit_depth": 2}],
            "evaluation_config": {"n_runs": 3},
            "config_snapshot": {"experiment_name": "Repository Test Experiment"},
            "config_fingerprint": "a" * 64,
            "schema_version": "1.0.0",
            "status": "pending",
            "progress_percentage": 0.0,
            "models_total": 6,
            "submitted_at": datetime.now(timezone.utc).isoformat(),
        }

        repository.save_experiment(data)

        fetched = repository.get_experiment(exp_id)
        assert fetched is not None
        assert fetched["experiment_id"] == exp_id
        assert fetched["experiment_name"] == "Repository Test Experiment"
        assert fetched["dataset_id"] == "breast_cancer"
        assert fetched["dataset_fingerprint"] == "abc123datasetfp"
        assert fetched["status"] == "pending"
        assert fetched["config_fingerprint"] == "a" * 64
        assert fetched["preprocessing_config"]["numerical_scaling"] == "standard"
        assert fetched["models_total"] == 6

        # Check submitted event was logged
        events = repository.get_experiment_events(exp_id)
        assert len(events) >= 1
        assert events[0]["event_type"] == "submitted"

    def test_update_status_and_monotonic_progress(self, repository: ExperimentRepository):
        """Verify status transitions and strict monotonic progress enforcement."""
        exp_id = "test-exp-progress"
        repository.save_experiment({
            "experiment_id": exp_id,
            "experiment_name": "Progress Test",
            "dataset_id": "wine",
            "config_snapshot": {},
            "config_fingerprint": "fp1",
            "status": "pending",
            "progress_percentage": 0.0,
        })

        # Update to running at 25%
        repository.update_experiment_status(exp_id, status="running", stage="data_split", progress=25.0)
        rec = repository.get_experiment(exp_id)
        assert rec["status"] == "running"
        assert rec["current_stage"] == "data_split"
        assert rec["progress_percentage"] == 25.0
        assert rec["started_at"] is not None

        # Update progress to 50%
        repository.update_experiment_progress(exp_id, progress=50.0, stage="training_svm", current_model="svm")
        rec = repository.get_experiment(exp_id)
        assert rec["progress_percentage"] == 50.0
        assert rec["current_stage"] == "training_svm"
        assert rec["current_model"] == "svm"

        # Attempt to regress progress to 30% - must remain at 50%
        repository.update_experiment_progress(exp_id, progress=30.0)
        rec = repository.get_experiment(exp_id)
        assert rec["progress_percentage"] == 50.0

        # Complete experiment - must reach 100%
        repository.update_experiment_status(exp_id, status="completed", summary_metrics={"accuracy": 0.95})
        rec = repository.get_experiment(exp_id)
        assert rec["status"] == "completed"
        assert rec["progress_percentage"] == 100.0
        assert rec["completed_at"] is not None
        assert rec["summary_metrics"]["accuracy"] == 0.95

    def test_save_and_retrieve_runs_and_aggregates(self, repository: ExperimentRepository):
        """Verify individual runs and aggregates are persisted with foreign key integrity."""
        exp_id = "test-exp-runs"
        repository.save_experiment({
            "experiment_id": exp_id,
            "experiment_name": "Runs Test",
            "dataset_id": "breast_cancer",
            "config_snapshot": {},
            "config_fingerprint": "fp2",
            "status": "running",
        })

        # Save run 1
        run1_id = repository.save_experiment_run({
            "experiment_id": exp_id,
            "run_number": 0,
            "model_name": "svm",
            "model_family": "classical",
            "seed": 42,
            "status": "completed",
            "metrics": {"accuracy": 0.92, "f1_macro": 0.91},
            "confusion_matrix": [[10, 2], [1, 15]],
            "timings": {"training_seconds": 0.05, "inference_seconds": 0.01},
        })
        assert run1_id is not None

        # Save run 2
        run2_id = repository.save_experiment_run({
            "experiment_id": exp_id,
            "run_number": 1,
            "model_name": "svm",
            "model_family": "classical",
            "seed": 142,
            "status": "completed",
            "metrics": {"accuracy": 0.94, "f1_macro": 0.93},
            "confusion_matrix": [[11, 1], [1, 15]],
            "timings": {"training_seconds": 0.04, "inference_seconds": 0.01},
        })

        # Save aggregate
        agg_id = repository.save_experiment_aggregate({
            "experiment_id": exp_id,
            "model_name": "svm",
            "model_family": "classical",
            "n_runs": 2,
            "successful_runs": 2,
            "failed_runs": 0,
            "metrics_aggregates": {
                "accuracy": {"mean": 0.93, "std": 0.01414, "min": 0.92, "max": 0.94},
                "f1_macro": {"mean": 0.92, "std": 0.01414, "min": 0.91, "max": 0.93},
            },
            "aggregate_confusion_matrix": [[10, 2], [1, 15]],
            "aggregate_timings": {"mean_train_time": 0.045},
        })
        assert agg_id is not None

        # Retrieve runs
        runs = repository.get_experiment_runs(exp_id)
        assert len(runs) == 2
        assert runs[0]["metrics"]["accuracy"] == 0.92
        assert runs[1]["metrics"]["accuracy"] == 0.94
        assert runs[0]["confusion_matrix"] == [[10, 2], [1, 15]]

        # Retrieve aggregates
        aggs = repository.get_experiment_aggregates(exp_id)
        assert len(aggs) == 1
        assert aggs[0]["model_name"] == "svm"
        assert aggs[0]["metrics_aggregates"]["accuracy"]["mean"] == 0.93

    def test_interrupted_experiments_recovery_on_startup(self, repository: ExperimentRepository):
        """Verify unfinished jobs (pending, validating, running) are safely marked failed on restart."""
        # Create 3 jobs in active states
        repository.save_experiment({
            "experiment_id": "interrupted-pending",
            "experiment_name": "Pending Job",
            "dataset_id": "breast_cancer",
            "config_snapshot": {},
            "config_fingerprint": "fpp",
            "status": "pending",
        })
        repository.save_experiment({
            "experiment_id": "interrupted-running",
            "experiment_name": "Running Job",
            "dataset_id": "breast_cancer",
            "config_snapshot": {},
            "config_fingerprint": "fpr",
            "status": "running",
            "started_at": "2026-01-01T00:00:00Z",
        })
        repository.save_experiment({
            "experiment_id": "already-completed",
            "experiment_name": "Completed Job",
            "dataset_id": "wine",
            "config_snapshot": {},
            "config_fingerprint": "fpc",
            "status": "completed",
        })

        # Save a completed run for the running job before crash
        repository.save_experiment_run({
            "experiment_id": "interrupted-running",
            "run_number": 0,
            "model_name": "dummy",
            "model_family": "classical",
            "seed": 42,
            "status": "completed",
            "metrics": {"accuracy": 0.65},
        })

        # Trigger recovery
        recovered = repository.recover_interrupted_experiments()
        assert recovered == 2

        # Check pending job became failed
        p_rec = repository.get_experiment("interrupted-pending")
        assert p_rec["status"] == "failed"
        assert p_rec["error_code"] == "SERVER_INTERRUPTED"
        assert "interrupted" in p_rec["message"].lower()

        # Check running job became failed and preserved its run
        r_rec = repository.get_experiment("interrupted-running")
        assert r_rec["status"] == "failed"
        assert r_rec["error_code"] == "SERVER_INTERRUPTED"
        runs = repository.get_experiment_runs("interrupted-running")
        assert len(runs) == 1
        assert runs[0]["metrics"]["accuracy"] == 0.65

        # Check already completed job was untouched
        c_rec = repository.get_experiment("already-completed")
        assert c_rec["status"] == "completed"

    def test_delete_experiment_cascades_cleanly(self, repository: ExperimentRepository):
        """Verify deleting an experiment removes child runs, aggregates, and events."""
        exp_id = "delete-target"
        repository.save_experiment({
            "experiment_id": exp_id,
            "experiment_name": "To Delete",
            "dataset_id": "wine",
            "config_snapshot": {},
            "config_fingerprint": "fpd",
            "status": "completed",
        })
        repository.save_experiment_run({
            "experiment_id": exp_id,
            "run_number": 0,
            "model_name": "svm",
            "model_family": "classical",
            "seed": 42,
            "status": "completed",
        })

        deleted = repository.delete_experiment(exp_id)
        assert deleted is True

        assert repository.get_experiment(exp_id) is None
        assert len(repository.get_experiment_runs(exp_id)) == 0
        assert len(repository.get_experiment_events(exp_id)) == 0
