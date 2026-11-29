"""Common API Schemas and Response Conventions.

Defines standardized response envelopes, health check models, and structured error payloads.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class APIInfoResponse(BaseModel):
    """API root metadata response."""
    title: str = Field(..., description="API title")
    version: str = Field(..., description="API semantic version")
    description: str = Field(..., description="API purpose and scope summary")
    docs_url: str = Field("/docs", description="Interactive Swagger UI endpoint")
    redoc_url: str = Field("/redoc", description="ReDoc endpoint")
    health_url: str = Field("/health", description="System health endpoint")
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Current server timestamp (UTC)",
    )


class HealthCheckResponse(BaseModel):
    """Health check response schema."""
    status: str = Field("healthy", description="Operational health status ('healthy', 'degraded')")
    app_name: str = Field(..., description="Application name")
    version: str = Field(..., description="Application version")
    python_version: str = Field(..., description="Host Python runtime version")
    environment: str = Field(..., description="Execution environment (e.g., 'development', 'production')")
    capabilities: Dict[str, Any] = Field(
        default_factory=dict,
        description="Safe summary of available backend capabilities without executing circuits",
    )
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Health check execution timestamp (UTC)",
    )


class ErrorDetail(BaseModel):
    """Detailed error item for validation or execution issues."""
    field: Optional[str] = Field(None, description="Affected field or location")
    message: str = Field(..., description="Specific error or validation message")
    error_type: Optional[str] = Field(None, description="Error type identifier")


class ErrorResponse(BaseModel):
    """Standardized API error envelope for client consumption."""
    error_code: str = Field(..., description="Machine-readable error identifier")
    message: str = Field(..., description="Human-readable error description")
    status_code: int = Field(..., description="HTTP status code")
    details: Optional[List[ErrorDetail]] = Field(None, description="Detailed validation or error list")
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Error occurrence timestamp (UTC)",
    )
