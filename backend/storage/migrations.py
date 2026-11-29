"""Database Schema Migrations and Version Management for QML Benchmark Studio.

Maintains database version tracking, incremental migrations, schema validation,
and schema provisioning using SQLite.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from pathlib import Path
import sqlite3
from typing import List, Optional, Tuple, Union

from backend.storage.database import create_connection

logger = logging.getLogger("qml_benchmark_storage.migrations")

CURRENT_SCHEMA_VERSION = 1

MIGRATION_V1_SQL = """
-- 1. Schema migration version tracking table
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    description TEXT NOT NULL,
    applied_at TEXT NOT NULL
);

-- 2. Core experiments table
CREATE TABLE IF NOT EXISTS experiments (
    experiment_id TEXT PRIMARY KEY,
    experiment_name TEXT NOT NULL,
    description TEXT,
    dataset_id TEXT NOT NULL,
    dataset_fingerprint TEXT,
    comparison_mode TEXT,
    preprocessing_config TEXT,
    classical_models_config TEXT,
    quantum_models_config TEXT,
    evaluation_config TEXT,
    config_snapshot TEXT NOT NULL,
    config_fingerprint TEXT NOT NULL,
    schema_version TEXT NOT NULL DEFAULT '1.0.0',
    python_version TEXT,
    pennylane_version TEXT,
    scikit_learn_version TEXT,
    environment_provenance TEXT,
    dataset_metadata TEXT,
    random_seeds TEXT,
    status TEXT NOT NULL,
    progress_percentage REAL NOT NULL DEFAULT 0.0,
    current_stage TEXT,
    current_model TEXT,
    current_seed INTEGER,
    models_completed INTEGER NOT NULL DEFAULT 0,
    models_total INTEGER NOT NULL DEFAULT 0,
    message TEXT,
    cancellation_requested INTEGER NOT NULL DEFAULT 0,
    cancellation_reason TEXT,
    submitted_at TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT,
    updated_at TEXT NOT NULL,
    total_execution_time REAL,
    error_code TEXT,
    error_details TEXT,
    summary_metrics TEXT
);

-- 3. Individual model run records
CREATE TABLE IF NOT EXISTS experiment_runs (
    run_id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL REFERENCES experiments(experiment_id) ON DELETE CASCADE,
    run_number INTEGER NOT NULL,
    model_name TEXT NOT NULL,
    model_family TEXT NOT NULL,
    seed INTEGER NOT NULL,
    status TEXT NOT NULL,
    split_metadata TEXT,
    metrics TEXT,
    confusion_matrix TEXT,
    timings TEXT,
    quantum_metadata TEXT,
    trainability_metadata TEXT,
    error_details TEXT,
    created_at TEXT NOT NULL
);

-- 4. Aggregate metrics across repetitions
CREATE TABLE IF NOT EXISTS experiment_aggregates (
    aggregate_id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL REFERENCES experiments(experiment_id) ON DELETE CASCADE,
    model_name TEXT NOT NULL,
    model_family TEXT NOT NULL,
    n_runs INTEGER NOT NULL,
    successful_runs INTEGER NOT NULL,
    failed_runs INTEGER NOT NULL,
    metrics_aggregates TEXT NOT NULL,
    aggregate_confusion_matrix TEXT,
    aggregate_timings TEXT,
    metadata TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(experiment_id, model_name)
);

-- 5. Execution lifecycle event stream
CREATE TABLE IF NOT EXISTS experiment_events (
    event_id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL REFERENCES experiments(experiment_id) ON DELETE CASCADE,
    event_type TEXT NOT NULL,
    stage TEXT,
    message TEXT,
    details TEXT,
    timestamp TEXT NOT NULL
);

-- 6. Indexes for query optimization
CREATE INDEX IF NOT EXISTS idx_experiments_status ON experiments(status);
CREATE INDEX IF NOT EXISTS idx_experiments_dataset ON experiments(dataset_id);
CREATE INDEX IF NOT EXISTS idx_experiments_submitted ON experiments(submitted_at);
CREATE INDEX IF NOT EXISTS idx_runs_experiment ON experiment_runs(experiment_id);
CREATE INDEX IF NOT EXISTS idx_runs_model ON experiment_runs(experiment_id, model_name);
CREATE INDEX IF NOT EXISTS idx_aggregates_experiment ON experiment_aggregates(experiment_id);
CREATE INDEX IF NOT EXISTS idx_events_experiment ON experiment_events(experiment_id);
"""


def get_current_schema_version(conn: sqlite3.Connection) -> int:
    """Retrieve the highest migration version applied, or 0 if uninitialized."""
    cursor = conn.cursor()
    try:
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='schema_migrations';")
        if not cursor.fetchone():
            return 0
        cursor.execute("SELECT MAX(version) FROM schema_migrations;")
        row = cursor.fetchone()
        return row[0] if row and row[0] is not None else 0
    finally:
        cursor.close()


def apply_migrations(db_path: Optional[Union[str, Path]] = None) -> int:
    """Execute all pending database schema migrations in transaction.
    
    Returns:
        The updated schema version after migrations.
    """
    conn = create_connection(db_path)
    try:
        current_version = get_current_schema_version(conn)
        if current_version < 1:
            logger.info("Applying database migration V1 (initial schema)...")
            cursor = conn.cursor()
            cursor.executescript(MIGRATION_V1_SQL)
            now_iso = datetime.now(timezone.utc).isoformat()
            cursor.execute(
                "INSERT INTO schema_migrations (version, description, applied_at) VALUES (?, ?, ?);",
                (1, "Initial QML Benchmark Studio schema", now_iso),
            )
            conn.commit()
            cursor.close()
            logger.info("Database migration V1 applied successfully.")
            return 1
        return current_version
    except Exception as e:
        conn.rollback()
        logger.exception("Failed to apply database migrations: %s", e)
        raise
    finally:
        conn.close()
