"""SQLite Database Engine and Connection Management for QML Benchmark Studio.

Provides thread-safe connection factories, strict foreign key enforcement, WAL mode,
transaction context managers, and automatic schema provisioning.
"""

from __future__ import annotations

from contextlib import contextmanager
import logging
import os
from pathlib import Path
import sqlite3
from typing import Generator, Optional, Union

from backend.api.config import settings

logger = logging.getLogger("qml_benchmark_storage.database")

DEFAULT_DB_PATH = Path("backend/storage/qml_benchmark_studio.db")


def get_database_path() -> Path:
    """Resolve active database path from environment or settings."""
    env_path = os.getenv("QML_DATABASE_PATH") or os.getenv("DATABASE_PATH") or getattr(settings, "DATABASE_PATH", None)
    if env_path:
        return Path(env_path)
    return DEFAULT_DB_PATH


def create_connection(db_path: Optional[Union[str, Path]] = None) -> sqlite3.Connection:
    """Create and configure a dedicated SQLite connection.
    
    Each thread or request receives its own connection instance to prevent thread contention.
    Enforces foreign keys, WAL journal mode, and busy timeout.
    """
    target_path = Path(db_path) if db_path is not None else get_database_path()

    # Automatically provision parent directory for disk databases
    if str(target_path) != ":memory:":
        target_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(
        str(target_path),
        timeout=float(getattr(settings, "SQLITE_BUSY_TIMEOUT_MS", 5000)) / 1000.0,
        detect_types=sqlite3.PARSE_DECLTYPES,
    )
    conn.row_factory = sqlite3.Row

    # Enforce SQLite Pragmas
    cursor = conn.cursor()
    cursor.execute("PRAGMA foreign_keys = ON;")
    if str(target_path) != ":memory:":
        cursor.execute("PRAGMA journal_mode = WAL;")
        cursor.execute("PRAGMA synchronous = NORMAL;")
    cursor.execute(f"PRAGMA busy_timeout = {getattr(settings, 'SQLITE_BUSY_TIMEOUT_MS', 5000)};")
    cursor.close()

    return conn


@contextmanager
def get_connection(db_path: Optional[Union[str, Path]] = None) -> Generator[sqlite3.Connection, None, None]:
    """Context manager yielding a standalone SQLite connection, guaranteed to close."""
    conn = create_connection(db_path)
    try:
        yield conn
    finally:
        conn.close()


@contextmanager
def transaction(db_path: Optional[Union[str, Path]] = None) -> Generator[sqlite3.Connection, None, None]:
    """Context manager executing operations within an atomic transaction.
    
    Automatically commits on normal completion or rolls back on exception before closing.
    """
    conn = create_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
