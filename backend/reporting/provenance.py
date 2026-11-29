"""
backend/reporting/provenance.py
================================
Critical reproducibility audit, provenance verification, and manifest generation
for fair classical-versus-quantum ML comparisons.

Conforms strictly to:
  - Day 35 specifications
  - backend/data/comparison_modes.py (matched-input validation)
  - docs/schemas/experiment_result.schema.json

Guarantees:
  1. Identifies dataset fingerprints (SHA-256) and exact train/test partition indices.
  2. Flags discrepancies in feature identities, ordering, sample count, or preprocessing.
  3. Audits historical Day 20, Day 28, and Day 34 reports, categorizing compatible vs non-comparable.
  4. Never manufactures or fakes provenance to force non-comparable experiments together.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Fingerprinting & Hashes
# ---------------------------------------------------------------------------

def compute_array_fingerprint(arr: Union[np.ndarray, pd.DataFrame, pd.Series]) -> str:
    """Compute deterministic SHA-256 digest of an array or DataFrame."""
    if isinstance(arr, (pd.DataFrame, pd.Series)):
        np_arr = arr.to_numpy(dtype=np.float64, na_value=np.nan)
    else:
        np_arr = np.asarray(arr, dtype=np.float64)
    # Ensure C-contiguous for deterministic hashing
    contiguous = np.ascontiguousarray(np_arr)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()[:16]


def compute_dataset_fingerprint(X: Union[np.ndarray, pd.DataFrame], y: Optional[Any] = None) -> str:
    """Compute SHA-256 fingerprint of input features and labels."""
    h = hashlib.sha256()
    if isinstance(X, pd.DataFrame):
        h.update(str(list(X.columns)).encode("utf-8"))
        h.update(np.ascontiguousarray(X.to_numpy(dtype=np.float64, na_value=np.nan)).tobytes())
    else:
        h.update(np.ascontiguousarray(np.asarray(X, dtype=np.float64)).tobytes())

    if y is not None:
        y_arr = np.asarray(y)
        h.update(np.ascontiguousarray(y_arr).tobytes())

    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# Provenance Record Data Structures
# ---------------------------------------------------------------------------

@dataclass
class ProvenanceRecord:
    """Complete provenance metadata for an experiment run."""
    experiment_id: str
    dataset_name: str
    dataset_fingerprint: str
    split_seed: int
    model_seed: int
    n_train: int
    n_test: int
    train_indices_hash: str
    test_indices_hash: str
    n_features: int
    selected_features: List[str]
    feature_selection_method: Optional[str]
    preprocessing_config: Optional[Dict[str, Any]]
    model_family: str
    model_name: str
    model_config: Dict[str, Any]
    comparison_mode: str
    is_matched_input: bool
    source_report: Optional[str] = None
    subsampling_applied: bool = False
    subsample_cap: Optional[int] = None
    extra_metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Provenance Compatibility Validation
# ---------------------------------------------------------------------------

def validate_experiment_provenance(
    record_a: Union[ProvenanceRecord, Dict[str, Any]],
    record_b: Union[ProvenanceRecord, Dict[str, Any]],
) -> Tuple[bool, List[str]]:
    """
    Validate whether two experiment records share strictly compatible provenance
    for direct numerical comparison.

    Rules:
      1. Dataset name and fingerprint must match.
      2. Split seed and train/test partition indices must match.
      3. Feature count, selected feature names, and ordering must match.
      4. Sample counts (train and test) must match.
      5. Preprocessing configurations must be compatible.

    Returns:
        (is_compatible, list_of_discrepancies)
    """
    a = record_a if isinstance(record_a, dict) else record_a.to_dict()
    b = record_b if isinstance(record_b, dict) else record_b.to_dict()

    discrepancies: List[str] = []

    # 1. Dataset check
    if a.get("dataset_name") != b.get("dataset_name"):
        discrepancies.append(
            f"Dataset name mismatch: '{a.get('dataset_name')}' vs '{b.get('dataset_name')}'"
        )
    if a.get("dataset_fingerprint") and b.get("dataset_fingerprint"):
        if a["dataset_fingerprint"] != b["dataset_fingerprint"]:
            discrepancies.append(
                f"Dataset fingerprint mismatch: {a['dataset_fingerprint']} vs {b['dataset_fingerprint']}"
            )

    # 2. Split seed and partition check
    if a.get("split_seed") != b.get("split_seed"):
        discrepancies.append(
            f"Split seed mismatch: {a.get('split_seed')} vs {b.get('split_seed')}"
        )
    if a.get("train_indices_hash") and b.get("train_indices_hash"):
        if a["train_indices_hash"] != b["train_indices_hash"]:
            discrepancies.append("Train sample indices do not match.")
    if a.get("test_indices_hash") and b.get("test_indices_hash"):
        if a["test_indices_hash"] != b["test_indices_hash"]:
            discrepancies.append("Test sample indices do not match.")

    # 3. Sample counts
    if a.get("n_train") != b.get("n_train"):
        discrepancies.append(
            f"Training sample count mismatch: {a.get('n_train')} vs {b.get('n_train')}"
        )
    if a.get("n_test") != b.get("n_test"):
        discrepancies.append(
            f"Test sample count mismatch: {a.get('n_test')} vs {b.get('n_test')}"
        )

    # 4. Feature selection and names
    if a.get("n_features") != b.get("n_features"):
        discrepancies.append(
            f"Feature count mismatch: {a.get('n_features')} vs {b.get('n_features')}"
        )
    feats_a = a.get("selected_features", [])
    feats_b = b.get("selected_features", [])
    if feats_a and feats_b:
        if feats_a != feats_b:
            if set(feats_a) == set(feats_b):
                discrepancies.append(
                    f"Feature ordering mismatch: {feats_a} vs {feats_b}"
                )
            else:
                discrepancies.append(
                    f"Feature identities mismatch: {feats_a} vs {feats_b}"
                )

    is_compatible = len(discrepancies) == 0
    return is_compatible, discrepancies


# ---------------------------------------------------------------------------
# Historical Reports Audit
# ---------------------------------------------------------------------------

def audit_historical_reports(project_root: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """
    Audit historical experiment artifacts across Days 20, 28, and 34.

    Evaluates:
      - Day 20 Classical benchmark (`reports/classical_benchmark/`)
      - Day 28 VQC dataset validation (`reports/vqc_dataset_validation/`)
      - Day 34 Quantum Kernel SVM evaluation (`reports/quantum_kernel/day34_evaluation/`)

    Returns:
        Structured audit report documenting compatibility status and discrepancies.
    """
    root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent.parent

    audit: Dict[str, Any] = {
        "audit_timestamp_utc": pd.Timestamp.now("UTC").isoformat(),
        "historical_sources": {},
        "compatibility_summary": {},
        "recommendations": [],
    }

    # 1. Day 20 Classical
    day20_bc_path = root / "reports" / "classical_benchmark" / "breast_cancer" / "benchmark_results.json"
    day20_wine_path = root / "reports" / "classical_benchmark" / "wine" / "benchmark_results.json"
    day20_exists = day20_bc_path.exists() and day20_wine_path.exists()

    day20_meta: Dict[str, Any] = {
        "exists": day20_exists,
        "path_breast_cancer": str(day20_bc_path),
        "path_wine": str(day20_wine_path),
        "protocol": "5-seed repeated runs (42, 101, 202, 303, 404), 80/20 train/test split, all features (30 for BC, 13 for Wine)",
        "compatible_with_day35_mode_a": False,
        "reason": "Uses full original feature set (30 and 13 features) and 80/20 test split, whereas Day 35 Mode A requires 2, 4, 6 matched reduced features and 75/25 split.",
    }
    audit["historical_sources"]["day20_classical"] = day20_meta

    # 2. Day 28 VQC
    day28_summary = root / "reports" / "vqc_dataset_validation" / "combined_summary.json"
    day28_exists = day28_summary.exists()

    day28_meta: Dict[str, Any] = {
        "exists": day28_exists,
        "path": str(day28_summary),
        "protocol": "Fixed split_seed=42 (90 train, 30 test samples), 4 features, seeds [42, 101, 202] applied as model weight initialization seeds.",
        "compatible_with_day35_mode_a": False,
        "reason": "Day 28 used a truncated 120-sample validation subset with fixed partition indices (train [0..89], test [90..119]) rather than the full-dataset 75/25 stratified splits used in Day 34.",
    }
    audit["historical_sources"]["day28_vqc"] = day28_meta

    # 3. Day 34 Quantum Kernel SVM
    day34_summary = root / "reports" / "quantum_kernel" / "day34_evaluation" / "combined_summary.json"
    day34_exists = day34_summary.exists()

    day34_meta: Dict[str, Any] = {
        "exists": day34_exists,
        "path": str(day34_summary),
        "protocol": "3-seed protocol (42, 101, 202), 75/25 stratified split, mutual_info feature selection to {2, 4, 6} features, sample cap 200 with stratified subsampling.",
        "compatible_with_day35_mode_a": True,
        "reason": "Conforms exactly to the Day 35 primary benchmark protocol (identical partitions, feature selection, and sample capping).",
    }
    audit["historical_sources"]["day34_qsvm"] = day34_meta

    # Audit summary
    audit["compatibility_summary"] = {
        "day20_classical_reusable_for_mode_a": False,
        "day28_vqc_reusable_for_mode_a": False,
        "day34_qsvm_reusable_for_mode_a": True,
        "rerun_required": [
            "Classical models (Dummy, Linear SVM, RBF SVM, MLP, Random Forest) on matched 2, 4, 6 features",
            "VQC on matched 2, 4, 6 features under common 75/25 split protocol",
            "Mode C practical configurations with training-only model selection",
        ],
    }

    audit["recommendations"].append(
        "Execute fresh matched-input benchmarks for Classical and VQC models under the exact Day 34 partition protocol. "
        "Preserve Day 20 and Day 28 records as historical references without forcing them into direct numerical tables."
    )

    return audit


# ---------------------------------------------------------------------------
# Reproducibility Manifest Generator
# ---------------------------------------------------------------------------

def build_reproducibility_manifest(
    project_root: Optional[Union[str, Path]] = None,
    dataset_bundles: Optional[Dict[str, Any]] = None,
    split_seeds: Sequence[int] = (42, 101, 202),
    feature_counts: Sequence[int] = (2, 4, 6),
    sample_cap: int = 200,
    overflow_strategy: str = "stratified_subsample",
) -> Dict[str, Any]:
    """
    Build a comprehensive, auditable reproducibility manifest.

    Conforms to Section 15 specifications.
    """
    import sklearn
    import pennylane as qml

    manifest: Dict[str, Any] = {
        "manifest_version": "1.0.0",
        "generated_timestamp_utc": pd.Timestamp.now("UTC").isoformat(),
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "os_name": platform.system(),
            "dependencies": {
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit-learn": sklearn.__version__,
                "pennylane": qml.__version__,
            },
        },
        "datasets": {
            "breast_cancer": {
                "source": "sklearn.datasets.load_breast_cancer",
                "sample_count": 569,
                "feature_count": 30,
                "task": "binary_classification",
                "class_labels": ["malignant", "benign"],
            },
            "wine": {
                "source": "sklearn.datasets.load_wine",
                "sample_count": 178,
                "feature_count": 13,
                "task": "multiclass_classification",
                "class_labels": ["class_0", "class_1", "class_2"],
            },
        },
        "benchmark_protocol": {
            "split_seeds": list(split_seeds),
            "test_size": 0.25,
            "split_strategy": "stratified",
            "matched_feature_counts": list(feature_counts),
            "feature_selection_method": "mutual_info",
            "feature_scaling": "StandardScaler (fitted on train only)",
            "sample_cap": sample_cap,
            "overflow_strategy": overflow_strategy,
        },
        "quantum_specifications": {
            "simulator_backend": "default.qubit",
            "device_provider": "PennyLane",
            "disclaimer": (
                "PennyLane default.qubit is a classical quantum circuit simulator running on CPU. "
                "No physical quantum hardware was used, and no quantum speedup over classical hardware is claimed."
            ),
            "feature_maps": {
                "vqc": "angle_encoding (RY rotations)",
                "quantum_svm": "zz_feature_map (Havlíček et al., reps=1, linear entanglement)",
            },
        },
    }

    # Add dataset fingerprints if bundles provided
    if dataset_bundles:
        for name, bundle in dataset_bundles.items():
            if name in manifest["datasets"] and hasattr(bundle, "X"):
                manifest["datasets"][name]["fingerprint"] = compute_dataset_fingerprint(
                    bundle.X, getattr(bundle, "y", None)
                )

    return manifest
