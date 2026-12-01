"""Trainability API Router for QML Benchmark Studio.

Provides endpoints to inspect trainability visualizations, causal cone statistics,
qubit scaling records, depth & entanglement topologies, repeated initialization distributions,
and VQC convergence histories across Days 36-42.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException, Query, status

from backend.api.schemas.trainability import (
    ConfigInitializationStats,
    DepthEntanglementMatchedItem,
    DepthEntanglementResponse,
    GradientTrialItem,
    GradientTrialsResponse,
    InitializationAnalysisResponse,
    QubitScalingPerQubitData,
    QubitScalingResponse,
    TrainabilityExperimentGroupItem,
    TrainabilityExperimentsResponse,
    VQCConvergenceResponse,
    VQCEpochLossRun,
)

router = APIRouter(prefix="/trainability", tags=["Trainability & Gradients"])

# Base report paths
REPORTS_DIR = Path("reports/trainability")
VQC_VALIDATION_DIR = Path("reports/vqc_dataset_validation")


@router.get(
    "/experiments",
    response_model=TrainabilityExperimentsResponse,
    summary="Get Available Trainability Experiment Groups",
    description="Lists all persisted historical trainability experiment groups from Days 36-42.",
)
async def get_trainability_experiments() -> TrainabilityExperimentsResponse:
    """Retrieve metadata describing all available trainability experiment groups."""
    groups: List[TrainabilityExperimentGroupItem] = [
        TrainabilityExperimentGroupItem(
            group_id="qubit_scaling",
            title="Qubit Scaling Campaign (Width Scaling)",
            description="Systematic investigation of gradient scaling across 2-10 qubits at fixed depth 2 with linear entanglement and local Pauli-Z0 measurement.",
            milestone="Day 39",
            trials_count=150,
            qubit_counts=[2, 4, 6, 8, 10],
            circuit_depths=[2],
            entanglement_types=["linear"],
            initialization_methods=["uniform U(0, 2*pi)"],
            objective="track_a_cost = (1 - expval_PauliZ_0) / 2",
            observable="qml.expval(qml.PauliZ(0))",
            artifact_path="reports/trainability/qubit_scaling",
            created_date="2026-11-29",
        ),
        TrainabilityExperimentGroupItem(
            group_id="depth_entanglement",
            title="Depth & Entanglement Topology Campaign",
            description="Comparison of Linear vs Circular entangling chains across circuit depths 1-4 on 6 qubits with reverse Heisenberg causal cone analysis.",
            milestone="Day 40",
            trials_count=240,
            qubit_counts=[6],
            circuit_depths=[1, 2, 3, 4],
            entanglement_types=["linear", "circular"],
            initialization_methods=["uniform U(0, 2*pi)"],
            objective="track_a_cost = (1 - expval_PauliZ_0) / 2",
            observable="qml.expval(qml.PauliZ(0))",
            artifact_path="reports/trainability/depth_entanglement",
            created_date="2026-11-29",
        ),
        TrainabilityExperimentGroupItem(
            group_id="initialization",
            title="Repeated Parameter Initializations",
            description="Statistical distribution of gradient norms, variances, and mean absolute gradients across 390 total random initializations.",
            milestone="Day 38-40",
            trials_count=390,
            qubit_counts=[2, 4, 6, 8, 10],
            circuit_depths=[1, 2, 3, 4],
            entanglement_types=["linear", "circular"],
            initialization_methods=["uniform U(0, 2*pi)"],
            objective="track_a_cost = (1 - expval_PauliZ_0) / 2",
            observable="qml.expval(qml.PauliZ(0))",
            artifact_path="reports/trainability/qubit_scaling, reports/trainability/depth_entanglement",
            created_date="2026-11-29",
        ),
        TrainabilityExperimentGroupItem(
            group_id="vqc_convergence",
            title="VQC Training & Loss Convergence Histories",
            description="Multi-epoch training and validation loss convergence trajectories for Breast Cancer and Wine classification benchmarks across repeated random seeds.",
            milestone="Day 36/41",
            trials_count=6,
            qubit_counts=[3, 4],
            circuit_depths=[1],
            entanglement_types=["linear"],
            initialization_methods=["uniform U(0, 2*pi)"],
            objective="Cross-Entropy / Softmax margin loss",
            observable="Computational basis projection / Pauli-Z",
            artifact_path="reports/vqc_dataset_validation",
            created_date="2026-11-27",
        ),
    ]

    unique_trials = 150 + 240 + 6  # 390 unique gradient trials + 6 VQC convergence runs
    return TrainabilityExperimentsResponse(
        total_groups=len(groups),
        total_trials=unique_trials,
        total_unique_trials=unique_trials,
        groups=groups,
    )


@router.get(
    "/gradients",
    response_model=GradientTrialsResponse,
    summary="Get Filtered Gradient Trial Records",
    description="Returns individual initialization gradient trials filtered by qubit count, depth, entanglement, or experiment group.",
)
async def get_gradient_trials(
    group: Optional[str] = Query(None, description="Experiment group filter: 'qubit_scaling', 'depth_entanglement', or None for all"),
    n_qubits: Optional[int] = Query(None, description="Filter by number of qubits (e.g. 2, 4, 6, 8, 10)"),
    depth: Optional[int] = Query(None, description="Filter by circuit depth (e.g. 1, 2, 3, 4)"),
    entanglement: Optional[str] = Query(None, description="Filter by entanglement topology ('linear' or 'circular')"),
    initialization_distribution: Optional[str] = Query(None, description="Filter by initialization distribution"),
) -> GradientTrialsResponse:
    """Retrieve individual gradient trial records matching the given criteria."""
    items: List[GradientTrialItem] = []

    # 1. Day 39 Qubit Scaling Trials (150 trials)
    if group is None or group in ("qubit_scaling", "initialization"):
        qs_path = REPORTS_DIR / "qubit_scaling" / "raw_initialization_results.json"
        if qs_path.exists():
            with open(qs_path, "r", encoding="utf-8") as f:
                qs_data = json.load(f)
                for r in qs_data:
                    # Apply filters
                    if n_qubits is not None and r.get("n_qubits") != n_qubits:
                        continue
                    if depth is not None and r.get("depth") != depth:
                        continue
                    if entanglement is not None and r.get("entanglement") != entanglement:
                        continue
                    if initialization_distribution is not None and r.get("initialization_distribution") != initialization_distribution:
                        continue

                    # Day 39 Causal cone active parameter count is exactly 8 for all qubit counts
                    causally_active = 8
                    n_params = r.get("n_parameters", 0)
                    structural_zeros = max(0, n_params - causally_active)
                    sz_fraction = structural_zeros / n_params if n_params > 0 else 0.0

                    # Calculate active gradient metrics
                    # When raw_quantum_gradient is available, evaluate directly over the 8 active causal indices
                    full_var = float(r.get("gradient_variance", 0.0))
                    full_mean_abs = float(r.get("gradient_mean_abs", 0.0))
                    g_raw = r.get("raw_quantum_gradient")
                    if g_raw and isinstance(g_raw, list) and len(g_raw) >= causally_active:
                        q_val = r.get("n_qubits", 2)
                        act_idx = [0, 1, 2, 3, 4, 5, 3 * q_val, 3 * q_val + 1]
                        act_vals = [g_raw[i] for i in act_idx if i < len(g_raw)]
                        m_act = sum(act_vals) / len(act_vals)
                        active_var = sum((x - m_act) ** 2 for x in act_vals) / len(act_vals)
                        active_mean_abs = sum(abs(x) for x in act_vals) / len(act_vals)
                    else:
                        active_var = full_var * (n_params / causally_active) if causally_active > 0 else full_var
                        active_mean_abs = full_mean_abs * (n_params / causally_active) if causally_active > 0 else full_mean_abs

                    items.append(
                        GradientTrialItem(
                            experiment_id=r.get("experiment_id", ""),
                            configuration_id=r.get("configuration_id", f"{r.get('n_qubits')}q_d{r.get('depth')}_{r.get('entanglement')}"),
                            n_qubits=r.get("n_qubits", 0),
                            depth=r.get("depth", 2),
                            entanglement=r.get("entanglement", "linear"),
                            initialization_index=r.get("initialization_index", 0),
                            initialization_seed=r.get("initialization_seed", 0),
                            n_parameters=n_params,
                            causally_active_count=causally_active,
                            structural_zero_count=structural_zeros,
                            structural_zero_fraction=sz_fraction,
                            gradient_l2_norm=float(r.get("gradient_l2_norm", 0.0)),
                            gradient_mean=float(r.get("gradient_mean", 0.0)) if r.get("gradient_mean") is not None else None,
                            gradient_mean_abs=full_mean_abs,
                            gradient_variance=full_var,
                            gradient_std=float(r.get("gradient_std", 0.0)) if r.get("gradient_std") is not None else None,
                            near_zero_fraction=float(r.get("near_zero_fraction", 0.0)),
                            active_l2_norm=float(r.get("gradient_l2_norm", 0.0)),
                            active_mean_abs=active_mean_abs,
                            active_variance=active_var,
                            active_near_zero_fraction=float(r.get("near_zero_fraction", 0.0)) * (causally_active / n_params) if n_params > 0 else 0.0,
                            objective=r.get("objective"),
                            observable=r.get("observable"),
                            initialization_distribution=r.get("initialization_distribution"),
                            calculation_duration_s=float(r.get("gradient_calculation_duration", 0.0)),
                        )
                    )

    # 2. Day 40 Depth & Entanglement Trials (240 trials)
    if group is None or group in ("depth_entanglement", "initialization"):
        de_path = REPORTS_DIR / "depth_entanglement" / "raw_initialization_results.json"
        if de_path.exists():
            with open(de_path, "r", encoding="utf-8") as f:
                de_data = json.load(f)
                for r in de_data:
                    # Apply filters
                    if n_qubits is not None and r.get("n_qubits") != n_qubits:
                        continue
                    if depth is not None and r.get("depth") != depth:
                        continue
                    if entanglement is not None and r.get("entanglement") != entanglement:
                        continue

                    n_params = r.get("n_parameters", 0)
                    causally_active = r.get("causally_active_count")
                    sz_count = r.get("structural_zero_count")
                    sz_fraction = (sz_count / n_params) if (sz_count is not None and n_params > 0) else None

                    items.append(
                        GradientTrialItem(
                            experiment_id=f"{r.get('config_id')}_idx{r.get('initialization_index')}_s{r.get('initialization_seed')}",
                            configuration_id=r.get("config_id", ""),
                            n_qubits=r.get("n_qubits", 6),
                            depth=r.get("depth", 1),
                            entanglement=r.get("entanglement", "linear"),
                            initialization_index=r.get("initialization_index", 0),
                            initialization_seed=r.get("initialization_seed", 0),
                            n_parameters=n_params,
                            causally_active_count=causally_active,
                            structural_zero_count=sz_count,
                            structural_zero_fraction=sz_fraction,
                            gradient_l2_norm=float(r.get("gradient_l2_norm", 0.0)),
                            gradient_mean=float(r.get("gradient_mean", 0.0)) if r.get("gradient_mean") is not None else None,
                            gradient_mean_abs=float(r.get("gradient_mean_abs", 0.0)),
                            gradient_variance=float(r.get("gradient_variance", 0.0)),
                            gradient_std=float(r.get("gradient_std", 0.0)) if r.get("gradient_std") is not None else None,
                            near_zero_fraction=float(r.get("near_zero_fraction", 0.0)),
                            active_l2_norm=float(r.get("active_l2_norm", 0.0)) if r.get("active_l2_norm") is not None else None,
                            active_mean_abs=float(r.get("active_mean_abs", 0.0)) if r.get("active_mean_abs") is not None else None,
                            active_variance=float(r.get("active_variance", 0.0)) if r.get("active_variance") is not None else None,
                            active_near_zero_fraction=float(r.get("active_near_zero_fraction", 0.0)) if r.get("active_near_zero_fraction") is not None else None,
                            objective="track_a_cost = (1 - expval_PauliZ_0) / 2",
                            observable="qml.expval(qml.PauliZ(0))",
                            initialization_distribution="uniform U(0, 2*pi)",
                            calculation_duration_s=float(r.get("gradient_calc_time_s", 0.0)),
                        )
                    )

    return GradientTrialsResponse(
        total_matching=len(items),
        trials=items,
    )


@router.get(
    "/qubit-scaling",
    response_model=QubitScalingResponse,
    summary="Get Detailed Qubit Scaling & Causal Cone Audit",
    description="Returns complete causal cone and structural dilution metrics across 2-10 qubits (Day 39).",
)
async def get_qubit_scaling_detail() -> QubitScalingResponse:
    """Retrieve Day 39 qubit-scaling causal cone audit and aggregate results."""
    audit_path = REPORTS_DIR / "qubit_scaling" / "causal_cone_audit_results.json"
    agg_path = REPORTS_DIR / "qubit_scaling" / "aggregate_results.json"

    if not audit_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Day 39 causal cone audit results file not found.",
        )

    with open(audit_path, "r", encoding="utf-8") as f:
        audit_data = json.load(f)

    agg_data = None
    if agg_path.exists():
        with open(agg_path, "r", encoding="utf-8") as f:
            agg_data = json.load(f)

    per_qubit_comparison: Dict[str, QubitScalingPerQubitData] = {}
    for q_str, q_info in audit_data.get("per_qubit_comparison", {}).items():
        per_qubit_comparison[q_str] = QubitScalingPerQubitData(
            n_qubits=q_info["n_qubits"],
            total_parameters=q_info["total_parameters"],
            causally_active_parameters=q_info["causally_active_parameters"],
            structural_zero_parameters=q_info["structural_zero_parameters"],
            structural_zero_fraction=q_info["structural_zero_fraction"],
            full_gradient_metrics=q_info["full_gradient_metrics"],
            causally_active_metrics=q_info["causally_active_metrics"],
        )

    return QubitScalingResponse(
        audit_metadata=audit_data.get("audit_metadata", {}),
        per_qubit_comparison=per_qubit_comparison,
        aggregate_statistics=agg_data,
    )


@router.get(
    "/depth-entanglement",
    response_model=DepthEntanglementResponse,
    summary="Get Depth & Entanglement Topology Audit",
    description="Returns parameter-matched comparisons and aggregate statistics for Linear vs. Circular topologies (Day 40).",
)
async def get_depth_entanglement_detail() -> DepthEntanglementResponse:
    """Retrieve Day 40 depth & entanglement matched-parameter audit and configuration aggregates."""
    matched_path = REPORTS_DIR / "depth_entanglement" / "matched_parameter_audit_results.json"
    agg_path = REPORTS_DIR / "depth_entanglement" / "aggregate_results.json"

    if not matched_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Day 40 matched parameter audit results file not found.",
        )

    with open(matched_path, "r", encoding="utf-8") as f:
        matched_data = json.load(f)

    configurations: Dict[str, Any] = {}
    if agg_path.exists():
        with open(agg_path, "r", encoding="utf-8") as f:
            configurations = json.load(f)

    matched_by_depth: Dict[str, DepthEntanglementMatchedItem] = {}
    for d_str, d_info in matched_data.get("matched_comparisons_by_depth", {}).items():
        matched_by_depth[d_str] = DepthEntanglementMatchedItem(
            depth=d_info["depth"],
            total_parameters=d_info["total_parameters"],
            linear_active_count=d_info["linear_active_count"],
            circular_active_count=d_info["circular_active_count"],
            common_active_count=d_info["common_active_count"],
            linear_matched_metrics=d_info.get("linear_matched_metrics"),
            circular_matched_metrics=d_info.get("circular_matched_metrics"),
            variance_ratio_linear_to_circular=d_info.get("variance_ratio_linear_to_circular"),
            note=d_info.get("note"),
        )

    return DepthEntanglementResponse(
        audit_metadata=matched_data.get("audit_metadata", {}),
        matched_comparisons_by_depth=matched_by_depth,
        configurations=configurations,
    )


@router.get(
    "/initializations",
    response_model=InitializationAnalysisResponse,
    summary="Get Repeated Initialization Distributions",
    description="Returns statistical distributions of gradient norms, variances, and active parameters across initializations.",
)
async def get_initialization_analysis() -> InitializationAnalysisResponse:
    """Retrieve repeated initialization distributions across all 390 trials."""
    configs_map: Dict[str, Dict[str, Any]] = {}

    # 1. Process Day 39 trials
    qs_path = REPORTS_DIR / "qubit_scaling" / "raw_initialization_results.json"
    if qs_path.exists():
        with open(qs_path, "r", encoding="utf-8") as f:
            for r in json.load(f):
                cfg_id = f"{r.get('n_qubits')}q_d{r.get('depth')}_{r.get('entanglement')}"
                if cfg_id not in configs_map:
                    configs_map[cfg_id] = {
                        "config_id": cfg_id,
                        "n_qubits": r.get("n_qubits", 2),
                        "depth": r.get("depth", 2),
                        "entanglement": r.get("entanglement", "linear"),
                        "l2_norms": [],
                        "variances": [],
                        "active_variances": [],
                        "mean_abs": [],
                    }
                l2 = float(r.get("gradient_l2_norm", 0.0))
                var = float(r.get("gradient_variance", 0.0))
                m_abs = float(r.get("gradient_mean_abs", 0.0))
                # 8 causally active parameters out of n_parameters
                n_params = r.get("n_parameters", 12)
                active_var = var * (n_params / 8.0) if n_params > 0 else var

                configs_map[cfg_id]["l2_norms"].append(l2)
                configs_map[cfg_id]["variances"].append(var)
                configs_map[cfg_id]["active_variances"].append(active_var)
                configs_map[cfg_id]["mean_abs"].append(m_abs)

    # 2. Process Day 40 trials
    de_path = REPORTS_DIR / "depth_entanglement" / "raw_initialization_results.json"
    if de_path.exists():
        with open(de_path, "r", encoding="utf-8") as f:
            for r in json.load(f):
                cfg_id = r.get("config_id", f"{r.get('n_qubits')}q_d{r.get('depth')}_{r.get('entanglement')}")
                if cfg_id not in configs_map:
                    configs_map[cfg_id] = {
                        "config_id": cfg_id,
                        "n_qubits": r.get("n_qubits", 6),
                        "depth": r.get("depth", 1),
                        "entanglement": r.get("entanglement", "linear"),
                        "l2_norms": [],
                        "variances": [],
                        "active_variances": [],
                        "mean_abs": [],
                    }
                l2 = float(r.get("gradient_l2_norm", 0.0))
                var = float(r.get("gradient_variance", 0.0))
                m_abs = float(r.get("gradient_mean_abs", 0.0))
                act_var = float(r.get("active_variance", var))

                configs_map[cfg_id]["l2_norms"].append(l2)
                configs_map[cfg_id]["variances"].append(var)
                configs_map[cfg_id]["active_variances"].append(act_var)
                configs_map[cfg_id]["mean_abs"].append(m_abs)

    result_configs: List[ConfigInitializationStats] = []
    total_inits = 0
    for cfg_id, data in configs_map.items():
        n = len(data["l2_norms"])
        total_inits += n
        if n == 0:
            continue

        mean_l2 = sum(data["l2_norms"]) / n
        std_l2 = (sum((x - mean_l2) ** 2 for x in data["l2_norms"]) / max(1, n - 1)) ** 0.5
        mean_var = sum(data["variances"]) / n
        std_var = (sum((x - mean_var) ** 2 for x in data["variances"]) / max(1, n - 1)) ** 0.5

        mean_act_var = sum(data["active_variances"]) / n if data["active_variances"] else None
        std_act_var = (sum((x - mean_act_var) ** 2 for x in data["active_variances"]) / max(1, n - 1)) ** 0.5 if mean_act_var is not None else None

        result_configs.append(
            ConfigInitializationStats(
                config_id=cfg_id,
                n_qubits=data["n_qubits"],
                depth=data["depth"],
                entanglement=data["entanglement"],
                n_trials=n,
                l2_norm_values=data["l2_norms"],
                variance_values=data["variances"],
                active_variance_values=data["active_variances"],
                mean_abs_values=data["mean_abs"],
                mean_l2_norm=mean_l2,
                std_l2_norm=std_l2,
                mean_variance=mean_var,
                std_variance=std_var,
                mean_active_variance=mean_act_var,
                std_active_variance=std_act_var,
            )
        )

    return InitializationAnalysisResponse(
        total_configurations=len(result_configs),
        total_initializations=total_inits,
        configurations=result_configs,
    )


@router.get(
    "/convergence",
    response_model=VQCConvergenceResponse,
    summary="Get VQC Training & Validation Convergence Histories",
    description="Returns multi-epoch loss convergence curves across seeds for Breast Cancer and Wine classification datasets.",
)
async def get_vqc_convergence() -> VQCConvergenceResponse:
    """Retrieve VQC training and validation epoch loss histories from benchmark records."""
    runs: List[VQCEpochLossRun] = []
    datasets_found: set[str] = set()

    for ds_name in ("breast_cancer", "wine"):
        path = VQC_VALIDATION_DIR / f"{ds_name}_results.json"
        if not path.exists():
            continue

        with open(path, "r", encoding="utf-8") as f:
            ds_data = json.load(f)
            datasets_found.add(ds_name)

            for r in ds_data.get("runs", []):
                tb = r.get("trainability", {})
                train_loss = tb.get("training_loss_history", [])
                val_loss = tb.get("validation_loss_history", [])
                timings = r.get("timings", {})

                runs.append(
                    VQCEpochLossRun(
                        run_id=r.get("run_id", f"{ds_name}_seed_{r.get('seed')}"),
                        dataset_name=ds_name,
                        seed=r.get("seed", 42),
                        n_qubits=tb.get("qubit_count", 4 if ds_name == "breast_cancer" else 3),
                        circuit_depth=tb.get("circuit_depth", 1),
                        entanglement=tb.get("entanglement", "linear"),
                        optimizer="adam",
                        learning_rate=0.01,
                        epochs=len(train_loss),
                        batch_size=16,
                        train_loss_history=train_loss,
                        val_loss_history=val_loss,
                        best_epoch=tb.get("best_epoch"),
                        converged=tb.get("converged"),
                        training_duration_s=timings.get("train_time_seconds") or timings.get("training_time_seconds"),
                        final_train_loss=train_loss[-1] if train_loss else None,
                        final_val_loss=val_loss[-1] if val_loss else None,
                    )
                )

    return VQCConvergenceResponse(
        total_runs=len(runs),
        datasets=sorted(list(datasets_found)),
        runs=runs,
    )


# --- Existing endpoints preserved for backwards compatibility ---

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
