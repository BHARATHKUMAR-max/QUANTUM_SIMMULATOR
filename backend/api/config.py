"""Application Configuration for QML Benchmark Studio API.

Provides centralized, environment-aware configuration for the FastAPI application,
including server settings, CORS policies, API metadata, and execution guardrails.
"""

from __future__ import annotations

import os
from typing import List


class APISettings:
    """Application settings read from environment variables with safe defaults."""

    def __init__(self) -> None:
        self.APP_NAME: str = os.getenv("APP_NAME", "QML Benchmark Studio API")
        self.APP_VERSION: str = os.getenv("APP_VERSION", "1.0.0")
        self.API_DESCRIPTION: str = (
            "Research-grade REST API bridging the Python Quantum Machine Learning (QML) "
            "Benchmark Studio engine with the modern React + TypeScript dashboard. "
            "Enables rigorous classical vs. quantum benchmarking, trainability analysis, "
            "and execution tracking."
        )
        self.API_V1_PREFIX: str = os.getenv("API_V1_PREFIX", "/api/v1")
        self.ENV: str = os.getenv("APP_ENV", "development").lower()
        self.DEBUG: bool = os.getenv("APP_DEBUG", "false").lower() in ("true", "1", "yes")

        # Network host & port
        self.HOST: str = os.getenv("API_HOST", "127.0.0.1")
        self.PORT: int = int(os.getenv("API_PORT", "8000"))

        # CORS Configuration
        # Defaults tailored for local Vite dev server
        cors_raw = os.getenv(
            "CORS_ALLOWED_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
        )
        self.CORS_ALLOWED_ORIGINS: List[str] = [
            origin.strip() for origin in cors_raw.split(",") if origin.strip()
        ]

        # Computational guardrails
        self.MIN_QUBITS: int = 2
        self.MAX_QUBITS: int = 10
        self.MIN_DEPTH: int = 1
        self.MAX_DEPTH: int = 4

        # Dataset upload configuration
        self.MAX_UPLOAD_SIZE_BYTES: int = int(
            os.getenv("MAX_UPLOAD_SIZE_BYTES", str(10 * 1024 * 1024))
        )
        self.UPLOAD_DIR: str = os.getenv("UPLOAD_DIR", "backend/storage/uploads")

        # Database configuration (SQLite)
        self.DATABASE_PATH: str = os.getenv(
            "QML_DATABASE_PATH",
            os.getenv("DATABASE_PATH", "backend/storage/qml_benchmark_studio.db"),
        )
        self.SQLITE_BUSY_TIMEOUT_MS: int = int(os.getenv("SQLITE_BUSY_TIMEOUT_MS", "5000"))


# Global singleton settings instance
settings = APISettings()
