"""
backend/reporting
=================
Reporting, provenance verification, computational cost accounting, resource profiling,
and visualization generation for fair classical-versus-quantum ML comparisons.
"""

from backend.reporting.provenance import (
    ProvenanceRecord,
    audit_historical_reports,
    build_reproducibility_manifest,
    compute_array_fingerprint,
    compute_dataset_fingerprint,
    validate_experiment_provenance,
)
from backend.reporting.timing_comparison import (
    TimingRecord,
    aggregate_timings,
    compare_classical_vs_quantum_speedup,
)
from backend.reporting.resource_comparison import (
    ResourceProfile,
    build_resource_comparison_summary,
    calculate_quantum_kernel_memory,
    calculate_statevector_profile,
)
from backend.reporting.comparison_visualizations import (
    generate_all_comparison_visualizations,
)
from backend.reporting.report_export import (
    export_fair_comparison_reports,
    save_json,
    to_serializable,
)
from backend.reporting.comparison_builder import (
    SingleRunResult,
    aggregate_experiment_runs,
    evaluate_single_classical_model,
    evaluate_single_qsvm_model,
    evaluate_single_vqc_model,
)

__all__ = [
    "ProvenanceRecord",
    "audit_historical_reports",
    "build_reproducibility_manifest",
    "compute_array_fingerprint",
    "compute_dataset_fingerprint",
    "validate_experiment_provenance",
    "TimingRecord",
    "aggregate_timings",
    "compare_classical_vs_quantum_speedup",
    "ResourceProfile",
    "build_resource_comparison_summary",
    "calculate_quantum_kernel_memory",
    "calculate_statevector_profile",
    "generate_all_comparison_visualizations",
    "export_fair_comparison_reports",
    "save_json",
    "to_serializable",
    "SingleRunResult",
    "aggregate_experiment_runs",
    "evaluate_single_classical_model",
    "evaluate_single_qsvm_model",
    "evaluate_single_vqc_model",
]
