"""
backend/reporting/report_export.py
==================================
JSON artifact export, serialization sanitization, and structured file generation
for fair classical-versus-quantum comparison deliverables.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def to_serializable(obj: Any) -> Any:
    """Recursively convert NumPy and pandas types to standard JSON-serializable types."""
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [to_serializable(x) for x in obj.tolist()]
    if isinstance(obj, pd.DataFrame):
        return [to_serializable(r) for r in obj.to_dict(orient="records")]
    if isinstance(obj, pd.Series):
        return [to_serializable(x) for x in obj.tolist()]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_serializable(item) for item in obj]
    return obj


def save_json(data: Any, path: Union[str, Path], indent: int = 2) -> Path:
    """Save serializable data to a JSON file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    clean_data = to_serializable(data)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(clean_data, f, indent=indent, default=str)
    logger.info(f"Saved: {p.name}")
    return p


def export_fair_comparison_reports(
    out_dir: Union[str, Path],
    matched_reduced_features: List[Dict[str, Any]],
    quantum_limited_features: List[Dict[str, Any]],
    best_practical_configuration: List[Dict[str, Any]],
    combined_comparison_summary: Dict[str, Any],
    reproducibility_manifest: Dict[str, Any],
    model_failure_summary: Dict[str, Any],
    timing_comparison: Dict[str, Any],
    resource_comparison: Dict[str, Any],
) -> Dict[str, Path]:
    """
    Save all 8 mandatory JSON deliverables to the target report directory.
    """
    dir_path = Path(out_dir)
    dir_path.mkdir(parents=True, exist_ok=True)

    saved_paths: Dict[str, Path] = {}

    targets = [
        ("matched_reduced_features.json", matched_reduced_features),
        ("quantum_limited_features.json", quantum_limited_features),
        ("best_practical_configuration.json", best_practical_configuration),
        ("combined_comparison_summary.json", combined_comparison_summary),
        ("reproducibility_manifest.json", reproducibility_manifest),
        ("model_failure_summary.json", model_failure_summary),
        ("timing_comparison.json", timing_comparison),
        ("resource_comparison.json", resource_comparison),
    ]

    for filename, payload in targets:
        target_path = dir_path / filename
        save_json(payload, target_path)
        saved_paths[filename] = target_path

    logger.info(f"All 8 fair comparison JSON reports exported successfully to {dir_path}")
    return saved_paths
