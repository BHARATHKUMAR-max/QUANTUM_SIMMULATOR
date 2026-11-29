"""Trainability API Router for QML Benchmark Studio.

Provides endpoints to inspect trainability visualizations, causal cone statistics,
and barren plateau audit summaries.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict
from fastapi import APIRouter, HTTPException, status

router = APIRouter(prefix="/trainability", tags=["Trainability & Gradients"])


@router.get(
    "/visualizations",
    summary="Get Trainability Visualizations Manifest",
    description="Returns the registry of interactive Plotly HTML charts generated across Days 39-41.",
)
async def get_visualizations_manifest() -> Dict[str, Any]:
    """Retrieve manifest describing available interactive trainability visualizations."""
    manifest_path = Path("reports/trainability/visualizations/visualization_manifest.json")
    if not manifest_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Visualization manifest not found on server.",
        )
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)


@router.get(
    "/qubit-scaling-summary",
    summary="Get Qubit Scaling Summary (Day 39)",
    description="Returns audited causal cone and structural dilution metrics across 2-10 qubits.",
)
async def get_qubit_scaling_summary() -> Dict[str, Any]:
    """Retrieve Day 39 qubit-scaling audit summary."""
    path = Path("reports/trainability/qubit_scaling/causal_cone_audit_results.json")
    if not path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Day 39 qubit-scaling audit results not found.",
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@router.get(
    "/depth-entanglement-summary",
    summary="Get Depth & Entanglement Summary (Day 40)",
    description="Returns audited Linear vs. Circular entanglement metrics and matched-parameter comparisons.",
)
async def get_depth_entanglement_summary() -> Dict[str, Any]:
    """Retrieve Day 40 depth and entanglement audit summary."""
    path = Path("reports/trainability/depth_entanglement/matched_parameter_audit_results.json")
    if not path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Day 40 matched-parameter audit results not found.",
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@router.post(
    "/sweep",
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
    summary="Execute Custom Trainability Sweep (Placeholder)",
    description="Initiates on-demand barren plateau gradient sweeps. Scheduled for future milestone.",
)
async def run_trainability_sweep():
    """Placeholder for on-demand trainability sweep."""
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="On-demand custom trainability sweep execution is scheduled for future milestone.",
    )
