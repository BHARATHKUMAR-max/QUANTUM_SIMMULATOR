"""Health Check Router for QML Benchmark Studio API.

Provides system operational status, version diagnostics, and safely detectable backend capabilities.
"""

from __future__ import annotations

import sys
from fastapi import APIRouter
from backend.api.config import settings
from backend.api.schemas.common import HealthCheckResponse

router = APIRouter(tags=["Health & Status"])


def _detect_backend_capabilities() -> dict:
    """Safely detect available capabilities without executing expensive operations."""
    capabilities = {
        "pennylane_installed": False,
        "default_qubit_available": False,
        "scikit_learn_installed": False,
        "builtin_datasets": ["breast_cancer", "wine"],
        "classical_models": ["dummy", "svm", "mlp", "random_forest"],
        "quantum_models": ["vqc", "qksvm"],
        "max_simulated_qubits": settings.MAX_QUBITS,
    }
    try:
        import pennylane as qml
        capabilities["pennylane_installed"] = True
        capabilities["pennylane_version"] = qml.__version__
        capabilities["default_qubit_available"] = True
    except ImportError:
        pass

    try:
        import sklearn
        capabilities["scikit_learn_installed"] = True
        capabilities["scikit_learn_version"] = sklearn.__version__
    except ImportError:
        pass

    return capabilities


@router.get(
    "/health",
    response_model=HealthCheckResponse,
    summary="System Health Check",
    description="Returns service health status, runtime environment, and backend capabilities.",
)
async def get_health() -> HealthCheckResponse:
    """Perform non-invasive health check."""
    return HealthCheckResponse(
        status="healthy",
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        environment=settings.ENV,
        capabilities=_detect_backend_capabilities(),
    )
