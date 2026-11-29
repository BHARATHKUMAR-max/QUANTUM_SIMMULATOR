"""
backend/reporting/resource_comparison.py
========================================
Resource requirements, memory footprints, and statevector dimensional tracking
for classical and quantum models.

Guarantees:
  1. Computes exact Gram matrix memory footprints ($N^2 \times 8$ bytes).
  2. Tracks quantum statevector dimensions ($2^n$ state amplitudes).
  3. Measures parameter counts (classical trainable weights vs quantum variational gates).
  4. Clearly documents simulator backend and disclaims classical CPU execution.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Union
import numpy as np


@dataclass
class ResourceProfile:
    """Resource profile for a benchmarked model configuration."""
    model_name: str
    model_family: str
    dataset_name: str
    n_features: int
    n_qubits: Optional[int]
    n_train_samples: int
    n_test_samples: int

    # Parameter counts
    trainable_parameters: int
    classical_parameters: int
    quantum_parameters: int

    # Memory and state dimension
    kernel_matrix_bytes: Optional[int] = None
    kernel_matrix_mb: Optional[float] = None
    statevector_dimension: Optional[int] = None
    statevector_bytes: Optional[int] = None

    # Subsampling
    sample_cap_enforced: bool = False
    original_train_samples: Optional[int] = None
    subsample_ratio: Optional[float] = None

    # Device & environment
    simulator_device: str = "default.qubit (classical CPU)"
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def calculate_quantum_kernel_memory(n_train: int, n_test: int) -> Dict[str, Any]:
    """Calculate exact memory requirements for train and test Gram matrices."""
    train_bytes = int(n_train * n_train * 8)  # float64
    test_bytes = int(n_test * n_train * 8)
    total_bytes = train_bytes + test_bytes
    return {
        "train_matrix_bytes": train_bytes,
        "test_matrix_bytes": test_bytes,
        "total_matrix_bytes": total_bytes,
        "total_matrix_mb": round(total_bytes / (1024 * 1024), 6),
    }


def calculate_statevector_profile(n_qubits: int) -> Dict[str, Any]:
    """Calculate statevector dimension and memory footprint."""
    dim = int(2 ** n_qubits)
    # complex128: 16 bytes per state amplitude
    mem_bytes = dim * 16
    return {
        "n_qubits": n_qubits,
        "statevector_dimension": dim,
        "statevector_bytes": mem_bytes,
        "statevector_kb": round(mem_bytes / 1024, 6),
    }


def build_resource_comparison_summary(
    profiles: Sequence[Union[ResourceProfile, Dict[str, Any]]],
) -> Dict[str, Any]:
    """Aggregate resource profiles across model families."""
    summary: Dict[str, Any] = {
        "classical_models": [],
        "quantum_models": [],
        "resource_insights": [],
    }

    for p in profiles:
        d = p if isinstance(p, dict) else p.to_dict()
        if d["model_family"] == "classical":
            summary["classical_models"].append(d)
        else:
            summary["quantum_models"].append(d)

    summary["resource_insights"].extend([
        "Quantum Kernel SVM requires O(N^2) memory for storing the Gram matrix, which consumes minimal memory at 200 samples (~0.3 MB) but scales quadratically.",
        "Classical statevector simulation of PennyLane default.qubit requires O(2^n) complex amplitudes, doubling memory with each additional qubit.",
        "VQC parameter count scales linearly with depth and qubits (d * n * gates), remaining small (12-18 parameters) compared to classical MLP (hundreds of weights).",
    ])

    return summary
