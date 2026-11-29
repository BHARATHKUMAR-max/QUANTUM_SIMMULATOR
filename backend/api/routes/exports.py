"""Exports API Router for QML Benchmark Studio.

Provides durable JSON and tabular CSV exports for completed and executed experiments,
ensuring cryptographic provenance, run-level transparency, and formula injection safety.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import io
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException, Query, status
from fastapi.responses import Response, StreamingResponse

from backend.api.experiment_manager import get_experiment_manager
from backend.storage.serialization import sanitize_csv_cell, serialize_json

router = APIRouter(prefix="/exports", tags=["Exports & Reporting"])


@router.get(
    "/{experiment_id}/json",
    summary="Export Experiment as Complete JSON Bundle",
    description="Retrieve a fully self-contained JSON export containing configuration snapshots, provenance, runs, aggregates, and audit events.",
)
async def export_experiment_json(experiment_id: str) -> Response:
    """Export complete experiment metadata, configuration snapshot, and results as JSON."""
    experiment_manager = get_experiment_manager()
    # Ensure experiment exists or raise 404
    managed_exp = experiment_manager.get_experiment(experiment_id)

    # Fetch complete records from repository
    exp_rec = experiment_manager.repository.get_experiment(experiment_id)
    if not exp_rec:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Experiment '{experiment_id}' not found in storage.",
        )

    runs = experiment_manager.repository.get_experiment_runs(experiment_id)
    aggregates = experiment_manager.repository.get_experiment_aggregates(experiment_id)
    events = experiment_manager.repository.get_experiment_events(experiment_id)

    export_bundle: Dict[str, Any] = {
        "export_schema_version": "1.0.0",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "experiment": {
            "experiment_id": exp_rec["experiment_id"],
            "experiment_name": exp_rec["experiment_name"],
            "description": exp_rec.get("description") or "",
            "dataset_id": exp_rec["dataset_id"],
            "dataset_fingerprint": exp_rec.get("dataset_fingerprint"),
            "comparison_mode": exp_rec.get("comparison_mode", "matched_reduced"),
            "status": exp_rec["status"],
            "progress_percentage": exp_rec.get("progress_percentage", 0.0),
            "submitted_at": exp_rec["submitted_at"],
            "started_at": exp_rec.get("started_at"),
            "completed_at": exp_rec.get("completed_at"),
            "total_execution_time": exp_rec.get("total_execution_time"),
            "error_code": exp_rec.get("error_code"),
            "error_details": exp_rec.get("error_details"),
            "summary_metrics": exp_rec.get("summary_metrics"),
        },
        "config_snapshot": exp_rec.get("config_snapshot") or {},
        "config_fingerprint": exp_rec.get("config_fingerprint"),
        "dataset_metadata": exp_rec.get("dataset_metadata") or {},
        "environment_provenance": exp_rec.get("environment_provenance") or {},
        "random_seeds": exp_rec.get("random_seeds") or [],
        "runs": runs,
        "aggregates": aggregates,
        "events": events,
    }

    json_content = serialize_json(export_bundle, indent=2)
    filename = f"experiment_{experiment_id}.json"

    return Response(
        content=json_content,
        media_type="application/json",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "X-Experiment-ID": experiment_id,
            "X-Experiment-Fingerprint": exp_rec.get("config_fingerprint", ""),
        },
    )


@router.get(
    "/{experiment_id}/csv",
    summary="Export Experiment Runs as Tabular CSV",
    description="Download a structured, flat CSV table with one row per model-seed repetition, protected against formula injection.",
)
async def export_experiment_csv(
    experiment_id: str,
    include_aggregates: bool = Query(False, description="Whether to append aggregate summary rows"),
) -> StreamingResponse:
    """Export tabular run records to CSV with strict sanitization against spreadsheet formula injection."""
    experiment_manager = get_experiment_manager()
    # Ensure experiment exists or raise 404
    managed_exp = experiment_manager.get_experiment(experiment_id)

    exp_rec = experiment_manager.repository.get_experiment(experiment_id)
    if not exp_rec:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Experiment '{experiment_id}' not found in storage.",
        )

    runs = experiment_manager.repository.get_experiment_runs(experiment_id)

    headers = [
        "experiment_id",
        "experiment_name",
        "dataset_id",
        "dataset_fingerprint",
        "model_name",
        "model_family",
        "seed",
        "run_number",
        "status",
        "accuracy",
        "balanced_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
        "roc_auc",
        "training_seconds",
        "inference_seconds",
        "preprocessing_seconds",
        "total_seconds",
        "n_qubits",
        "circuit_depth",
        "optimizer",
        "device",
        "error_message",
    ]

    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\r\n")
    writer.writerow(headers)

    exp_name = exp_rec.get("experiment_name", "")
    dataset_id = exp_rec.get("dataset_id", "")
    dataset_fp = exp_rec.get("dataset_fingerprint", "") or ""

    for r in runs:
        metrics = r.get("metrics") or {}
        timings = r.get("timings") or {}
        q_meta = r.get("quantum_metadata") or {}
        err = r.get("error_details") or {}

        row = [
            sanitize_csv_cell(r.get("experiment_id")),
            sanitize_csv_cell(exp_name),
            sanitize_csv_cell(dataset_id),
            sanitize_csv_cell(dataset_fp),
            sanitize_csv_cell(r.get("model_name")),
            sanitize_csv_cell(r.get("model_family")),
            r.get("seed"),
            r.get("run_number"),
            sanitize_csv_cell(r.get("status")),
            metrics.get("accuracy"),
            metrics.get("balanced_accuracy"),
            metrics.get("precision_macro"),
            metrics.get("recall_macro"),
            metrics.get("f1_macro"),
            metrics.get("f1_weighted"),
            metrics.get("roc_auc"),
            timings.get("training_seconds"),
            timings.get("inference_seconds"),
            timings.get("preprocessing_seconds"),
            timings.get("total_seconds"),
            q_meta.get("simulated_qubits"),
            q_meta.get("circuit_depth"),
            q_meta.get("optimizer"),
            q_meta.get("simulator_backend"),
            sanitize_csv_cell(err.get("error_message")),
        ]
        writer.writerow(row)

    if include_aggregates:
        aggregates = experiment_manager.repository.get_experiment_aggregates(experiment_id)
        for a in aggregates:
            agg_m = a.get("metrics_aggregates") or {}
            agg_t = a.get("aggregate_timings") or {}
            row = [
                sanitize_csv_cell(a.get("experiment_id")),
                sanitize_csv_cell(exp_name),
                sanitize_csv_cell(dataset_id),
                sanitize_csv_cell(dataset_fp),
                sanitize_csv_cell(f"{a.get('model_name')}_AGGREGATE"),
                sanitize_csv_cell(a.get("model_family")),
                "ALL",
                "AGGREGATE",
                f"n={a.get('n_runs', 0)}",
                agg_m.get("accuracy", {}).get("mean"),
                agg_m.get("balanced_accuracy", {}).get("mean"),
                agg_m.get("precision_macro", {}).get("mean"),
                agg_m.get("recall_macro", {}).get("mean"),
                agg_m.get("f1_macro", {}).get("mean"),
                agg_m.get("f1_weighted", {}).get("mean"),
                agg_m.get("roc_auc", {}).get("mean"),
                agg_t.get("mean_train_time"),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ]
            writer.writerow(row)

    csv_data = output.getvalue()
    filename = f"experiment_{experiment_id}_runs.csv"

    def iter_csv():
        yield csv_data

    return StreamingResponse(
        iter_csv(),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "X-Experiment-ID": experiment_id,
        },
    )


@router.post(
    "/report",
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
    summary="Generate Comprehensive Export Package (Placeholder)",
    description="Asynchronously bundles experiment results, plots, and markdown reports into exportable formats.",
)
async def generate_export_package():
    """Placeholder for report export generation."""
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Report bundling and export pipeline will be implemented in future backend milestone.",
    )


@router.get(
    "/{export_id}",
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
    summary="Download Export Package (Placeholder)",
    description="Retrieve generated zip or PDF export bundle by identifier.",
)
async def download_export_package(export_id: str):
    """Placeholder for export package download."""
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail=f"Export download for '{export_id}' will be available in future backend milestone.",
    )
