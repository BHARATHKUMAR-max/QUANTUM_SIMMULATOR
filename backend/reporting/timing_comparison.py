"""
backend/reporting/timing_comparison.py
======================================
Isolated computational timing, separate cost accounting, and execution telemetry
for fair classical-versus-quantum ML comparisons.

Guarantees:
  1. Strict separation of preprocessing, feature selection, training, and inference.
  2. Quantum Kernel construction (train Gram, test Gram, SVC fit) is never conflated with SVM fitting.
  3. Preprocessing costs are reported independently as shared pipeline operations.
  4. Objective ratio comparisons without biased promotional language.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Union
import numpy as np


@dataclass
class TimingRecord:
    """Detailed computational timing record for an experiment."""
    model_name: str
    model_family: str  # "classical" or "quantum"
    dataset_name: str
    n_features: int
    n_qubits: Optional[int]
    split_seed: int
    preprocessing_seconds: float = 0.0
    feature_selection_seconds: float = 0.0
    training_seconds: float = 0.0
    inference_seconds: float = 0.0
    total_experiment_seconds: float = 0.0

    # Quantum Kernel SVM granular timings
    train_kernel_seconds: Optional[float] = None
    test_kernel_seconds: Optional[float] = None
    svc_fit_seconds: Optional[float] = None
    cache_hit: bool = False

    # VQC granular timings
    vqc_training_seconds: Optional[float] = None
    device_executions: Optional[int] = None
    telemetry_type: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def aggregate_timings(records: Sequence[Union[TimingRecord, Dict[str, Any]]]) -> Dict[str, Any]:
    """
    Aggregate timings by (dataset_name, model_name, n_features).

    Calculates mean and sample standard deviation (ddof=1) for all timing phases.
    """
    grouped: Dict[str, List[Dict[str, Any]]] = {}

    for r in records:
        d = r if isinstance(r, dict) else r.to_dict()
        key = f"{d['dataset_name']}__{d['model_name']}__k{d['n_features']}"
        grouped.setdefault(key, []).append(d)

    summary: Dict[str, Any] = {}

    for key, items in grouped.items():
        sample = items[0]
        n_runs = len(items)

        def _stats(field_name: str) -> Dict[str, Optional[float]]:
            vals = [it[field_name] for it in items if it.get(field_name) is not None]
            if not vals:
                return {"mean": None, "std": None}
            m = float(np.mean(vals))
            s = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            return {"mean": round(m, 6), "std": round(s, 6)}

        summary[key] = {
            "dataset_name": sample["dataset_name"],
            "model_name": sample["model_name"],
            "model_family": sample["model_family"],
            "n_features": sample["n_features"],
            "n_qubits": sample.get("n_qubits"),
            "n_runs": n_runs,
            "preprocessing": _stats("preprocessing_seconds"),
            "feature_selection": _stats("feature_selection_seconds"),
            "training": _stats("training_seconds"),
            "inference": _stats("inference_seconds"),
            "total_experiment": _stats("total_experiment_seconds"),
            "train_kernel": _stats("train_kernel_seconds"),
            "test_kernel": _stats("test_kernel_seconds"),
            "svc_fit": _stats("svc_fit_seconds"),
        }

    return summary


def compare_classical_vs_quantum_speedup(
    timing_summary: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Compute objective wall-clock time comparisons between classical and quantum models.
    """
    comparisons: List[Dict[str, Any]] = []

    # Collect keys by dataset and feature count
    conditions: Dict[str, Dict[str, Any]] = {}
    for k, v in timing_summary.items():
        cond = f"{v['dataset_name']}__k{v['n_features']}"
        conditions.setdefault(cond, {})[v["model_name"]] = v

    for cond, models in conditions.items():
        dataset_name, k_str = cond.split("__")
        k = int(k_str.replace("k", ""))

        # Compare RBF SVM to QuantumKernelSVM and VQC
        ref_classical = models.get("svm_rbf") or models.get("SVM_RBF") or models.get("rbf_svm")
        q_svm = models.get("QuantumKernelSVM") or models.get("quantum_svm")
        vqc = models.get("VQC") or models.get("vqc")

        if ref_classical and (q_svm or vqc):
            c_train = ref_classical["training"]["mean"]
            c_infer = ref_classical["inference"]["mean"]
            c_total = ref_classical["total_experiment"]["mean"]

            entry: Dict[str, Any] = {
                "dataset_name": dataset_name,
                "n_features": k,
                "classical_baseline": ref_classical["model_name"],
                "classical_train_seconds": c_train,
                "classical_infer_seconds": c_infer,
                "classical_total_seconds": c_total,
            }

            if q_svm:
                q_train = q_svm["training"]["mean"]
                q_total = q_svm["total_experiment"]["mean"]
                q_ratio = (q_total / c_total) if (c_total and c_total > 0 and q_total) else None
                entry["qsvm_train_seconds"] = q_train
                entry["qsvm_total_seconds"] = q_total
                entry["qsvm_vs_classical_total_ratio"] = round(q_ratio, 2) if q_ratio else None

            if vqc:
                v_train = vqc["training"]["mean"]
                v_total = vqc["total_experiment"]["mean"]
                v_ratio = (v_total / c_total) if (c_total and c_total > 0 and v_total) else None
                entry["vqc_train_seconds"] = v_train
                entry["vqc_total_seconds"] = v_total
                entry["vqc_vs_classical_total_ratio"] = round(v_ratio, 2) if v_ratio else None

            comparisons.append(entry)

    return comparisons
