"""Storage Package for QML Benchmark Studio.

Provides durable SQLite persistence, schema migrations, and serialization utilities.
"""

from backend.storage.database import (
    DEFAULT_DB_PATH,
    create_connection,
    get_connection,
    get_database_path,
    transaction,
)
from backend.storage.experiment_repository import (
    ExperimentRepository,
    experiment_repository,
    get_experiment_repository,
)
from backend.storage.migrations import (
    CURRENT_SCHEMA_VERSION,
    apply_migrations,
    get_current_schema_version,
)
from backend.storage.serialization import (
    QMLJSONEncoder,
    deserialize_json,
    sanitize_csv_cell,
    serialize_json,
)

__all__ = [
    "DEFAULT_DB_PATH",
    "create_connection",
    "get_connection",
    "get_database_path",
    "transaction",
    "ExperimentRepository",
    "experiment_repository",
    "get_experiment_repository",
    "CURRENT_SCHEMA_VERSION",
    "apply_migrations",
    "get_current_schema_version",
    "QMLJSONEncoder",
    "deserialize_json",
    "sanitize_csv_cell",
    "serialize_json",
]
