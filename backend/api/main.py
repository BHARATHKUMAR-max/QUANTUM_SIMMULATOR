"""QML Benchmark Studio - FastAPI Application Entry Point.

Serves as the primary communication bridge between the Python quantum ML research backend
and the modern React + TypeScript dashboard.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from typing import Any, Dict

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.api.config import settings
from backend.api.experiment_manager import get_experiment_manager
from backend.api.routes import (
    datasets,
    experiments,
    exports,
    health,
    results,
    trainability,
)
from backend.api.schemas.common import APIInfoResponse, ErrorDetail, ErrorResponse

logger = logging.getLogger("qml_benchmark_api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for application startup and orderly worker shutdown."""
    manager = get_experiment_manager()
    manager.start()
    yield
    manager.shutdown()


# Instantiate FastAPI application with metadata and lifespan
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=settings.API_DESCRIPTION,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# CORS Configuration (Vite Dev Server + Configurable Environment)
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["Content-Type", "Content-Disposition"],
    max_age=600,
)


# ---------------------------------------------------------------------------
# Standardized Error Handlers
# ---------------------------------------------------------------------------
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Format Pydantic schema validation failures into standardized ErrorResponse."""
    details = []
    for err in exc.errors():
        field_loc = " -> ".join(str(loc) for loc in err.get("loc", []))
        msg = err.get("msg", "Validation error")
        err_type = err.get("type", "value_error")
        details.append(ErrorDetail(field=field_loc, message=msg, error_type=err_type))

    error_response = ErrorResponse(
        error_code="VALIDATION_ERROR",
        message="Request payload failed schema validation constraints.",
        status_code=422,
        details=details,
    )
    return JSONResponse(
        status_code=422,
        content=error_response.model_dump(),
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """Format HTTPExceptions into standardized ErrorResponse envelope."""
    error_code = "HTTP_ERROR"
    if exc.status_code == status.HTTP_404_NOT_FOUND:
        error_code = "NOT_FOUND"
    elif exc.status_code == status.HTTP_400_BAD_REQUEST:
        error_code = "BAD_REQUEST"
    elif exc.status_code == 413:
        error_code = "PAYLOAD_TOO_LARGE"
    elif exc.status_code == 415:
        error_code = "UNSUPPORTED_MEDIA_TYPE"
    elif exc.status_code == 422:
        error_code = "UNPROCESSABLE_ENTITY"
    elif exc.status_code == status.HTTP_501_NOT_IMPLEMENTED:
        error_code = "NOT_IMPLEMENTED"

    error_response = ErrorResponse(
        error_code=error_code,
        message=str(exc.detail),
        status_code=exc.status_code,
        details=None,
    )
    return JSONResponse(
        status_code=exc.status_code,
        content=error_response.model_dump(),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all internal server error handler preventing stack trace leakage."""
    logger.exception("Unhandled server error processing request: %s", request.url)
    error_response = ErrorResponse(
        error_code="INTERNAL_SERVER_ERROR",
        message="An unexpected server error occurred while processing the request.",
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        details=None,
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=error_response.model_dump(),
    )


# ---------------------------------------------------------------------------
# Root & Health Endpoints
# ---------------------------------------------------------------------------
@app.get(
    "/",
    response_model=APIInfoResponse,
    summary="API Root Information",
    description="Returns API service information, active version, and documentation links.",
    tags=["Root"],
)
async def root() -> APIInfoResponse:
    """Return top-level API metadata."""
    return APIInfoResponse(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description=settings.API_DESCRIPTION,
        docs_url="/docs",
        redoc_url="/redoc",
        health_url="/health",
    )


# Root health alias (/health)
app.include_router(health.router)

# ---------------------------------------------------------------------------
# Versioned API Routers (/api/v1)
# ---------------------------------------------------------------------------
api_v1_router = FastAPI()

app.include_router(health.router, prefix=settings.API_V1_PREFIX)
app.include_router(datasets.router, prefix=settings.API_V1_PREFIX)
app.include_router(experiments.router, prefix=settings.API_V1_PREFIX)
app.include_router(results.router, prefix=settings.API_V1_PREFIX)
app.include_router(trainability.router, prefix=settings.API_V1_PREFIX)
app.include_router(exports.router, prefix=settings.API_V1_PREFIX)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.api.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
    )
