"""Tests for SQLite Database Connection, Pragmas, Transactions, and Serialization.

Validates foreign keys, WAL mode, transaction rollback, thread safety,
NumPy JSON serialization, and CSV formula injection protection.
"""

import math
from pathlib import Path
import sqlite3
import tempfile
import threading
from typing import Generator
import pytest
import numpy as np

from backend.storage.database import create_connection, get_connection, transaction
from backend.storage.migrations import (
    CURRENT_SCHEMA_VERSION,
    apply_migrations,
    get_current_schema_version,
)
from backend.storage.serialization import (
    deserialize_json,
    sanitize_csv_cell,
    serialize_json,
)


@pytest.fixture
def temp_db_path() -> Generator[Path, None, None]:
    """Provide isolated temporary SQLite database path."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_file = Path(tmp_dir) / "test_storage.db"
        yield db_file


class TestDatabaseCoreAndPragmas:
    """Test connection creation, pragma configuration, and migration execution."""

    def test_database_initialization_and_version(self, temp_db_path: Path):
        """Verify migrations execute cleanly and record schema version 1."""
        version = apply_migrations(temp_db_path)
        assert version == CURRENT_SCHEMA_VERSION

        conn = create_connection(temp_db_path)
        try:
            curr_v = get_current_schema_version(conn)
            assert curr_v == CURRENT_SCHEMA_VERSION
        finally:
            conn.close()

    def test_foreign_keys_strictly_enforced(self, temp_db_path: Path):
        """Verify SQLite foreign key constraints reject orphan child records."""
        apply_migrations(temp_db_path)

        with pytest.raises(sqlite3.IntegrityError):
            with transaction(temp_db_path) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    INSERT INTO experiment_runs (
                        run_id, experiment_id, run_number, model_name, model_family,
                        seed, status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    ("r1", "nonexistent-exp-id", 0, "svm", "classical", 42, "completed", "2026-01-01T00:00:00Z"),
                )

    def test_transaction_rollback_on_exception(self, temp_db_path: Path):
        """Verify changes rollback completely when an unhandled exception occurs."""
        apply_migrations(temp_db_path)

        with pytest.raises(RuntimeError):
            with transaction(temp_db_path) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    INSERT INTO experiments (
                        experiment_id, experiment_name, dataset_id,
                        config_snapshot, config_fingerprint, status,
                        submitted_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    ("exp-rollback", "Rollback Test", "breast_cancer", "{}", "fp123", "pending", "now", "now"),
                )
                raise RuntimeError("Simulated failure inside transaction")

        with get_connection(temp_db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM experiments WHERE experiment_id = 'exp-rollback';")
            assert cursor.fetchone() is None

    def test_concurrent_readers_and_writers_safety(self, temp_db_path: Path):
        """Verify multiple threads can read and write concurrently under WAL mode."""
        apply_migrations(temp_db_path)

        errors = []

        def worker(worker_id: int):
            try:
                for i in range(10):
                    exp_id = f"worker-{worker_id}-exp-{i}"
                    with transaction(temp_db_path) as conn:
                        cursor = conn.cursor()
                        cursor.execute(
                            """
                            INSERT INTO experiments (
                                experiment_id, experiment_name, dataset_id,
                                config_snapshot, config_fingerprint, status,
                                submitted_at, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                            """,
                            (exp_id, f"Exp {worker_id}-{i}", "breast_cancer", "{}", "fp", "pending", "now", "now"),
                        )
                    # Read immediately
                    with get_connection(temp_db_path) as conn:
                        cursor = conn.cursor()
                        cursor.execute("SELECT experiment_name FROM experiments WHERE experiment_id = ?;", (exp_id,))
                        row = cursor.fetchone()
                        assert row is not None
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(w,)) for w in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"Concurrent thread errors encountered: {errors}"


class TestSerializationAndSanitization:
    """Test JSON serialization of NumPy types and CSV formula injection mitigations."""

    def test_numpy_scalars_and_arrays_serialized_cleanly(self):
        """Verify NumPy integer, float, bool, and array types serialize without errors."""
        payload = {
            "int_val": np.int64(42),
            "float_val": np.float64(3.14159),
            "bool_val": np.bool_(True),
            "array_val": np.array([1, 2, 3], dtype=np.int32),
            "nested": {
                "nan_float": np.float64(np.nan),
                "inf_float": np.float64(np.inf),
            },
        }

        json_str = serialize_json(payload)
        deserialized = deserialize_json(json_str)

        assert deserialized["int_val"] == 42
        assert abs(deserialized["float_val"] - 3.14159) < 1e-4
        assert deserialized["bool_val"] is True
        assert deserialized["array_val"] == [1, 2, 3]
        assert deserialized["nested"]["nan_float"] is None
        assert deserialized["nested"]["inf_float"] is None

    def test_unsupported_binary_types_raise_type_error(self):
        """Verify arbitrary non-serializable objects (including pickle objects) are strictly rejected."""
        class ArbitraryObject:
            pass

        with pytest.raises(TypeError, match="not JSON serializable"):
            serialize_json({"unsupported": ArbitraryObject()})

    def test_csv_formula_injection_sanitization(self):
        """Verify dangerous spreadsheet formula characters (=, +, -, @) are escaped with a single quote."""
        assert sanitize_csv_cell("=1+1") == "'=1+1"
        assert sanitize_csv_cell("+cmd|' /C calc'!A0") == "'+cmd|' /C calc'!A0"
        assert sanitize_csv_cell("-5+2") == "'-5+2"
        assert sanitize_csv_cell("@SUM(A1:A10)") == "'@SUM(A1:A10)"
        assert sanitize_csv_cell("\tmalicious") == "'\tmalicious"
        assert sanitize_csv_cell("\rmalicious") == "'\rmalicious"

        # Safe values should not be altered
        assert sanitize_csv_cell("standard_scaler") == "standard_scaler"
        assert sanitize_csv_cell("42") == "42"
        assert sanitize_csv_cell(123) == 123
        assert sanitize_csv_cell(0.95) == 0.95
        assert sanitize_csv_cell(True) is True
        assert sanitize_csv_cell(None) == ""
