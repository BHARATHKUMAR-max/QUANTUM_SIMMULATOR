"""Experiment Repository for QML Benchmark Studio SQLite Persistence.

Provides atomic CRUD operations, lifecycle state persistence, run and aggregate storage,
monotonic progress tracking, audit event logging, and startup recovery.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import uuid

from backend.storage.database import get_connection, transaction
from backend.storage.migrations import apply_migrations
from backend.storage.serialization import deserialize_json, serialize_json

logger = logging.getLogger("qml_benchmark_storage.repository")


def _get_default_pennylane_version() -> str:
    """Return runtime PennyLane version for fallback, or 'unknown' if unavailable."""
    try:
        import pennylane as qml
        return qml.__version__
    except ImportError:
        return "unknown"


class ExperimentRepository:
    """Thread-safe persistent data access layer for experiment lifecycle and results."""

    def __init__(self, db_path: Optional[Union[str, Path]] = None) -> None:
        self.db_path = db_path

    def initialize_database(self) -> None:
        """Run schema migrations and initialize tables."""
        apply_migrations(self.db_path)

    # -------------------------------------------------------------------------
    # Experiment Record Operations
    # -------------------------------------------------------------------------

    def save_experiment(self, exp_dict: Dict[str, Any]) -> None:
        """Persist a new experiment record with immutable configuration snapshot."""
        now_iso = datetime.now(timezone.utc).isoformat()
        experiment_id = exp_dict["experiment_id"]

        sql = """
        INSERT INTO experiments (
            experiment_id, experiment_name, description, dataset_id,
            dataset_fingerprint, comparison_mode, preprocessing_config,
            classical_models_config, quantum_models_config, evaluation_config,
            config_snapshot, config_fingerprint, schema_version,
            python_version, pennylane_version, scikit_learn_version,
            environment_provenance, dataset_metadata, random_seeds,
            status, progress_percentage, current_stage, current_model,
            current_seed, models_completed, models_total, message,
            cancellation_requested, cancellation_reason,
            submitted_at, started_at, completed_at, updated_at,
            total_execution_time, error_code, error_details, summary_metrics
        ) VALUES (
            ?, ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?, ?
        );
        """

        with transaction(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                sql,
                (
                    experiment_id,
                    exp_dict.get("experiment_name", exp_dict.get("name", "Unnamed Experiment")),
                    exp_dict.get("description", ""),
                    exp_dict.get("dataset_id", "unknown"),
                    exp_dict.get("dataset_fingerprint"),
                    exp_dict.get("comparison_mode", "matched_reduced"),
                    serialize_json(exp_dict.get("preprocessing_config", {})),
                    serialize_json(exp_dict.get("classical_models_config", [])),
                    serialize_json(exp_dict.get("quantum_models_config", [])),
                    serialize_json(exp_dict.get("evaluation_config", {})),
                    serialize_json(exp_dict.get("config_snapshot", exp_dict.get("raw_config", {}))),
                    exp_dict.get("config_fingerprint", ""),
                    exp_dict.get("schema_version", "1.0.0"),
                    exp_dict.get("python_version"),
                    exp_dict.get("pennylane_version") or _get_default_pennylane_version(),
                    exp_dict.get("scikit_learn_version"),
                    serialize_json(exp_dict.get("environment_provenance", {})),
                    serialize_json(exp_dict.get("dataset_metadata", {})),
                    serialize_json(exp_dict.get("random_seeds", [])),
                    exp_dict.get("status", "pending"),
                    float(exp_dict.get("progress_percentage", 0.0)),
                    exp_dict.get("current_stage", "pending"),
                    exp_dict.get("current_model"),
                    exp_dict.get("current_seed"),
                    int(exp_dict.get("models_completed", 0)),
                    int(exp_dict.get("models_total", 0)),
                    exp_dict.get("message", "Experiment queued for execution."),
                    1 if exp_dict.get("cancellation_requested", False) else 0,
                    exp_dict.get("cancellation_reason"),
                    exp_dict.get("submitted_at", now_iso),
                    exp_dict.get("started_at"),
                    exp_dict.get("completed_at"),
                    exp_dict.get("updated_at", now_iso),
                    exp_dict.get("total_execution_time"),
                    exp_dict.get("error_code"),
                    serialize_json(exp_dict.get("error_details")),
                    serialize_json(exp_dict.get("summary_metrics")),
                ),
            )
            # Record initial submitted event
            event_id = str(uuid.uuid4())
            cursor.execute(
                """
                INSERT INTO experiment_events (
                    event_id, experiment_id, event_type, stage, message, details, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    event_id,
                    experiment_id,
                    "submitted",
                    "pending",
                    exp_dict.get("message", "Experiment queued."),
                    serialize_json({"submitted_at": exp_dict.get("submitted_at", now_iso)}),
                    now_iso,
                ),
            )
            cursor.close()

    def update_experiment_status(
        self,
        experiment_id: str,
        status: str,
        stage: Optional[str] = None,
        progress: Optional[float] = None,
        message: Optional[str] = None,
        started_at: Optional[str] = None,
        completed_at: Optional[str] = None,
        total_execution_time: Optional[float] = None,
        error_code: Optional[str] = None,
        error_details: Optional[Dict[str, Any]] = None,
        summary_metrics: Optional[Dict[str, Any]] = None,
        cancellation_requested: Optional[bool] = None,
        cancellation_reason: Optional[str] = None,
    ) -> None:
        """Update mutable lifecycle status fields for an experiment."""
        now_iso = datetime.now(timezone.utc).isoformat()
        set_clauses = ["status = ?", "updated_at = ?"]
        params: List[Any] = [status, now_iso]

        if stage is not None:
            set_clauses.append("current_stage = ?")
            params.append(stage)

        if progress is not None:
            # Monotonic enforcement in SQL
            set_clauses.append("progress_percentage = MAX(progress_percentage, ?)")
            params.append(min(100.0, max(0.0, float(progress))))

        if message is not None:
            set_clauses.append("message = ?")
            params.append(message)

        if started_at is not None:
            set_clauses.append("started_at = COALESCE(started_at, ?)")
            params.append(started_at)
        elif status == "running":
            set_clauses.append("started_at = COALESCE(started_at, ?)")
            params.append(now_iso)

        if completed_at is not None:
            set_clauses.append("completed_at = ?")
            params.append(completed_at)
        elif status in ("completed", "failed", "cancelled", "interrupted"):
            set_clauses.append("completed_at = COALESCE(completed_at, ?)")
            params.append(now_iso)
            if status == "completed":
                set_clauses.append("progress_percentage = 100.0")

        if total_execution_time is not None:
            set_clauses.append("total_execution_time = ?")
            params.append(float(total_execution_time))

        if error_code is not None:
            set_clauses.append("error_code = ?")
            params.append(error_code)

        if error_details is not None:
            set_clauses.append("error_details = ?")
            params.append(serialize_json(error_details))

        if summary_metrics is not None:
            set_clauses.append("summary_metrics = ?")
            params.append(serialize_json(summary_metrics))

        if cancellation_requested is not None:
            set_clauses.append("cancellation_requested = ?")
            params.append(1 if cancellation_requested else 0)

        if cancellation_reason is not None:
            set_clauses.append("cancellation_reason = ?")
            params.append(cancellation_reason)

        params.append(experiment_id)
        sql = f"UPDATE experiments SET {', '.join(set_clauses)} WHERE experiment_id = ?;"

        with transaction(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(sql, params)
            # Record status transition event
            event_id = str(uuid.uuid4())
            cursor.execute(
                """
                INSERT INTO experiment_events (
                    event_id, experiment_id, event_type, stage, message, details, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    event_id,
                    experiment_id,
                    f"status_{status}",
                    stage,
                    message or f"Status changed to {status}",
                    serialize_json({
                        "status": status,
                        "progress": progress,
                        "error_code": error_code,
                    }),
                    now_iso,
                ),
            )
            cursor.close()

    def update_experiment_progress(
        self,
        experiment_id: str,
        progress: float,
        stage: Optional[str] = None,
        current_model: Optional[str] = None,
        current_seed: Optional[int] = None,
        models_completed: Optional[int] = None,
        message: Optional[str] = None,
    ) -> None:
        """Update live execution progress telemetry with monotonic enforcement."""
        now_iso = datetime.now(timezone.utc).isoformat()
        set_clauses = [
            "progress_percentage = MAX(progress_percentage, ?)",
            "updated_at = ?",
        ]
        params: List[Any] = [min(100.0, max(0.0, float(progress))), now_iso]

        if stage is not None:
            set_clauses.append("current_stage = ?")
            params.append(stage)
        if current_model is not None:
            set_clauses.append("current_model = ?")
            params.append(current_model)
        if current_seed is not None:
            set_clauses.append("current_seed = ?")
            params.append(int(current_seed))
        if models_completed is not None:
            set_clauses.append("models_completed = ?")
            params.append(int(models_completed))
        if message is not None:
            set_clauses.append("message = ?")
            params.append(message)

        params.append(experiment_id)
        sql = f"""
        UPDATE experiments
        SET {', '.join(set_clauses)}
        WHERE experiment_id = ?
          AND status NOT IN ('completed', 'failed', 'cancelled', 'interrupted');
        """

        with transaction(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(sql, params)
            cursor.close()

    # -------------------------------------------------------------------------
    # Individual Runs Operations
    # -------------------------------------------------------------------------

    def save_experiment_run(self, run_dict: Dict[str, Any]) -> str:
        """Persist a single model execution run record."""
        run_id = run_dict.get("run_id") or str(uuid.uuid4())
        experiment_id = run_dict["experiment_id"]
        now_iso = datetime.now(timezone.utc).isoformat()

        sql = """
        INSERT INTO experiment_runs (
            run_id, experiment_id, run_number, model_name, model_family,
            seed, status, split_metadata, metrics, confusion_matrix,
            timings, quantum_metadata, trainability_metadata, error_details, created_at
        ) VALUES (
            ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?
        );
        """

        with transaction(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                sql,
                (
                    run_id,
                    experiment_id,
                    int(run_dict.get("run_number", 0)),
                    run_dict.get("model_name", "unknown"),
                    run_dict.get("model_family", "classical"),
                    int(run_dict.get("seed", 42)),
                    run_dict.get("status", "completed"),
                    serialize_json(run_dict.get("split_metadata")),
                    serialize_json(run_dict.get("metrics", {})),
                    serialize_json(run_dict.get("confusion_matrix")),
                    serialize_json(run_dict.get("timings", {})),
                    serialize_json(run_dict.get("quantum_metadata")),
                    serialize_json(run_dict.get("trainability_metadata")),
                    serialize_json(run_dict.get("error_details")),
                    run_dict.get("created_at", now_iso),
                ),
            )
            cursor.close()

        return run_id

    # -------------------------------------------------------------------------
    # Aggregate Operations
    # -------------------------------------------------------------------------

    def save_experiment_aggregate(self, agg_dict: Dict[str, Any]) -> str:
        """Persist or replace aggregate metrics for a model across seeds."""
        aggregate_id = agg_dict.get("aggregate_id") or str(uuid.uuid4())
        experiment_id = agg_dict["experiment_id"]
        model_name = agg_dict["model_name"]
        now_iso = datetime.now(timezone.utc).isoformat()

        sql = """
        INSERT INTO experiment_aggregates (
            aggregate_id, experiment_id, model_name, model_family,
            n_runs, successful_runs, failed_runs, metrics_aggregates,
            aggregate_confusion_matrix, aggregate_timings, metadata, created_at
        ) VALUES (
            ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?, ?
        )
        ON CONFLICT(experiment_id, model_name) DO UPDATE SET
            n_runs = excluded.n_runs,
            successful_runs = excluded.successful_runs,
            failed_runs = excluded.failed_runs,
            metrics_aggregates = excluded.metrics_aggregates,
            aggregate_confusion_matrix = excluded.aggregate_confusion_matrix,
            aggregate_timings = excluded.aggregate_timings,
            metadata = excluded.metadata,
            created_at = excluded.created_at;
        """

        with transaction(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                sql,
                (
                    aggregate_id,
                    experiment_id,
                    model_name,
                    agg_dict.get("model_family", "classical"),
                    int(agg_dict.get("n_runs", 0)),
                    int(agg_dict.get("successful_runs", 0)),
                    int(agg_dict.get("failed_runs", 0)),
                    serialize_json(agg_dict.get("metrics_aggregates", {})),
                    serialize_json(agg_dict.get("aggregate_confusion_matrix")),
                    serialize_json(agg_dict.get("aggregate_timings", {})),
                    serialize_json(agg_dict.get("metadata")),
                    agg_dict.get("created_at", now_iso),
                ),
            )
            cursor.close()

        return aggregate_id

    # -------------------------------------------------------------------------
    # Retrieval Operations
    # -------------------------------------------------------------------------

    def get_experiment(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve full experiment record with deserialized JSON columns."""
        sql = "SELECT * FROM experiments WHERE experiment_id = ?;"
        with get_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (experiment_id,))
            row = cursor.fetchone()
            cursor.close()

        if not row:
            return None

        return self._format_experiment_row(row)

    def list_experiments(
        self,
        page: int = 1,
        page_size: int = 20,
        status: Optional[str] = None,
        dataset_id: Optional[str] = None,
        model_type: Optional[str] = None,
        created_after: Optional[str] = None,
        created_before: Optional[str] = None,
        sort_by: str = "submitted_at",
        sort_order: str = "desc",
    ) -> Tuple[List[Dict[str, Any]], int]:
        """List experiment summaries with filtering, pagination, and deterministic ordering."""
        page = max(1, page)
        page_size = min(100, max(1, page_size))
        offset = (page - 1) * page_size

        where_clauses: List[str] = []
        params: List[Any] = []

        if status:
            where_clauses.append("status = ?")
            params.append(status.lower().strip())

        if dataset_id:
            where_clauses.append("dataset_id = ?")
            params.append(dataset_id.strip())

        if created_after:
            where_clauses.append("submitted_at >= ?")
            params.append(created_after.strip())

        if created_before:
            where_clauses.append("submitted_at <= ?")
            params.append(created_before.strip())

        if model_type:
            # Query classical_models_config or quantum_models_config JSON
            where_clauses.append(
                "(classical_models_config LIKE ? OR quantum_models_config LIKE ?)"
            )
            pattern = f'%"{model_type.strip()}"%'
            params.extend([pattern, pattern])

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        # Validate sorting column to prevent SQL injection
        allowed_sorts = {
            "submitted_at": "submitted_at",
            "experiment_name": "experiment_name",
            "status": "status",
            "progress_percentage": "progress_percentage",
            "dataset_id": "dataset_id",
            "completed_at": "completed_at",
        }
        order_col = allowed_sorts.get(sort_by, "submitted_at")
        order_dir = "ASC" if sort_order.lower() == "asc" else "DESC"

        count_sql = f"SELECT COUNT(*) FROM experiments {where_sql};"
        list_sql = f"""
        SELECT * FROM experiments
        {where_sql}
        ORDER BY {order_col} {order_dir}, experiment_id ASC
        LIMIT ? OFFSET ?;
        """

        with get_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(count_sql, params)
            total_count = cursor.fetchone()[0]

            cursor.execute(list_sql, params + [page_size, offset])
            rows = cursor.fetchall()
            cursor.close()

        items = [self._format_experiment_row(r) for r in rows]
        return items, total_count

    def get_experiment_runs(
        self,
        experiment_id: str,
        model_name: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve individual model run records for an experiment."""
        sql = """
        SELECT * FROM experiment_runs
        WHERE experiment_id = ?
        """
        params: List[Any] = [experiment_id]
        if model_name:
            sql += " AND model_name = ?"
            params.append(model_name)
        sql += " ORDER BY model_name ASC, run_number ASC;"

        with get_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(sql, params)
            rows = cursor.fetchall()
            cursor.close()

        return [self._format_run_row(r) for r in rows]

    def get_experiment_aggregates(self, experiment_id: str) -> List[Dict[str, Any]]:
        """Retrieve stored aggregate metric records for an experiment."""
        sql = """
        SELECT * FROM experiment_aggregates
        WHERE experiment_id = ?
        ORDER BY model_name ASC;
        """
        with get_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (experiment_id,))
            rows = cursor.fetchall()
            cursor.close()

        return [self._format_aggregate_row(r) for r in rows]

    def get_experiment_events(self, experiment_id: str) -> List[Dict[str, Any]]:
        """Retrieve chronological execution lifecycle events for an experiment."""
        sql = """
        SELECT * FROM experiment_events
        WHERE experiment_id = ?
        ORDER BY timestamp ASC;
        """
        with get_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (experiment_id,))
            rows = cursor.fetchall()
            cursor.close()

        return [
            {
                "event_id": r["event_id"],
                "experiment_id": r["experiment_id"],
                "event_type": r["event_type"],
                "stage": r["stage"],
                "message": r["message"],
                "details": deserialize_json(r["details"]),
                "timestamp": r["timestamp"],
            }
            for r in rows
        ]

    def delete_experiment(self, experiment_id: str) -> bool:
        """Delete an experiment and all associated child records (runs, aggregates, events)."""
        sql = "DELETE FROM experiments WHERE experiment_id = ?;"
        with transaction(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (experiment_id,))
            deleted = cursor.rowcount > 0
            cursor.close()
        return deleted

    def recover_interrupted_experiments(self) -> int:
        """Mark unfinished experiments from previous crashes/restarts as interrupted/failed.
        
        Preserves all completed run records while setting a clear error code and message.
        Returns the number of recovered experiments.
        """
        now_iso = datetime.now(timezone.utc).isoformat()
        interrupted_sql = """
        SELECT experiment_id, status FROM experiments
        WHERE status IN ('pending', 'validating', 'running');
        """
        update_sql = """
        UPDATE experiments
        SET status = 'failed',
            completed_at = ?,
            updated_at = ?,
            error_code = 'SERVER_INTERRUPTED',
            error_details = ?,
            message = 'Experiment interrupted by server restart or shutdown.'
        WHERE experiment_id = ?;
        """
        event_sql = """
        INSERT INTO experiment_events (
            event_id, experiment_id, event_type, stage, message, details, timestamp
        ) VALUES (?, ?, ?, ?, ?, ?, ?);
        """

        recovered_count = 0
        with transaction(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(interrupted_sql)
            rows = cursor.fetchall()
            for r in rows:
                exp_id = r["experiment_id"]
                err_dict = {
                    "error_code": "SERVER_INTERRUPTED",
                    "error_message": "Execution was interrupted by application shutdown or server restart.",
                    "stage": "interrupted_recovery",
                    "timestamp": now_iso,
                    "previous_status": r["status"],
                }
                cursor.execute(update_sql, (now_iso, now_iso, serialize_json(err_dict), exp_id))
                cursor.execute(
                    event_sql,
                    (
                        str(uuid.uuid4()),
                        exp_id,
                        "interrupted",
                        "recovery",
                        "Experiment interrupted by server shutdown.",
                        serialize_json(err_dict),
                        now_iso,
                    ),
                )
                recovered_count += 1
            cursor.close()

        if recovered_count > 0:
            logger.info("Recovered %d interrupted experiments on startup.", recovered_count)

        return recovered_count

    # -------------------------------------------------------------------------
    # Row Formatters
    # -------------------------------------------------------------------------

    def _format_experiment_row(self, r: sqlite3.Row) -> Dict[str, Any]:
        """Convert a database row into a structured dictionary with parsed JSON fields."""
        return {
            "experiment_id": r["experiment_id"],
            "experiment_name": r["experiment_name"],
            "name": r["experiment_name"],
            "description": r["description"],
            "dataset_id": r["dataset_id"],
            "dataset_fingerprint": r["dataset_fingerprint"],
            "comparison_mode": r["comparison_mode"],
            "preprocessing_config": deserialize_json(r["preprocessing_config"]),
            "classical_models_config": deserialize_json(r["classical_models_config"]),
            "quantum_models_config": deserialize_json(r["quantum_models_config"]),
            "evaluation_config": deserialize_json(r["evaluation_config"]),
            "config_snapshot": deserialize_json(r["config_snapshot"]),
            "configuration": deserialize_json(r["config_snapshot"]),
            "config_fingerprint": r["config_fingerprint"],
            "fingerprint": r["config_fingerprint"],
            "schema_version": r["schema_version"],
            "python_version": r["python_version"],
            "pennylane_version": r["pennylane_version"],
            "scikit_learn_version": r["scikit_learn_version"],
            "environment_provenance": deserialize_json(r["environment_provenance"]),
            "dataset_metadata": deserialize_json(r["dataset_metadata"]),
            "random_seeds": deserialize_json(r["random_seeds"]),
            "status": r["status"],
            "current_status": r["status"],
            "progress_percentage": r["progress_percentage"],
            "progress_pct": r["progress_percentage"],
            "current_stage": r["current_stage"],
            "current_model": r["current_model"],
            "current_seed": r["current_seed"],
            "models_completed": r["models_completed"],
            "models_total": r["models_total"],
            "message": r["message"],
            "cancellation_requested": bool(r["cancellation_requested"]),
            "cancellation_reason": r["cancellation_reason"],
            "submitted_at": r["submitted_at"],
            "started_at": r["started_at"],
            "completed_at": r["completed_at"],
            "updated_at": r["updated_at"],
            "total_execution_time": r["total_execution_time"],
            "error_code": r["error_code"],
            "error_details": deserialize_json(r["error_details"]),
            "summary_metrics": deserialize_json(r["summary_metrics"]),
        }

    def _format_run_row(self, r: sqlite3.Row) -> Dict[str, Any]:
        """Convert a run database row into a structured dictionary."""
        return {
            "run_id": r["run_id"],
            "experiment_id": r["experiment_id"],
            "run_number": r["run_number"],
            "model_name": r["model_name"],
            "model_family": r["model_family"],
            "seed": r["seed"],
            "status": r["status"],
            "split_metadata": deserialize_json(r["split_metadata"]),
            "metrics": deserialize_json(r["metrics"]),
            "confusion_matrix": deserialize_json(r["confusion_matrix"]),
            "timings": deserialize_json(r["timings"]),
            "quantum_metadata": deserialize_json(r["quantum_metadata"]),
            "trainability_metadata": deserialize_json(r["trainability_metadata"]),
            "error_details": deserialize_json(r["error_details"]),
            "created_at": r["created_at"],
        }

    def _format_aggregate_row(self, r: sqlite3.Row) -> Dict[str, Any]:
        """Convert an aggregate database row into a structured dictionary."""
        return {
            "aggregate_id": r["aggregate_id"],
            "experiment_id": r["experiment_id"],
            "model_name": r["model_name"],
            "model_family": r["model_family"],
            "n_runs": r["n_runs"],
            "successful_runs": r["successful_runs"],
            "failed_runs": r["failed_runs"],
            "metrics_aggregates": deserialize_json(r["metrics_aggregates"]),
            "aggregate_confusion_matrix": deserialize_json(r["aggregate_confusion_matrix"]),
            "aggregate_timings": deserialize_json(r["aggregate_timings"]),
            "metadata": deserialize_json(r["metadata"]),
            "created_at": r["created_at"],
        }


# Global repository instance pointing to default database
experiment_repository = ExperimentRepository()


def get_experiment_repository(db_path: Optional[Union[str, Path]] = None) -> ExperimentRepository:
    """Retrieve ExperimentRepository instance, optionally overriding database path."""
    if db_path is not None:
        return ExperimentRepository(db_path=db_path)
    return experiment_repository
