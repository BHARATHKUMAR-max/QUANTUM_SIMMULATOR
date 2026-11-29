"""
backend/quantum/depth_entanglement.py
======================================
Depth and Entanglement Topology Trainability Experiment (Day 40 — QML Benchmark Studio).

Investigates how variational circuit depth (D in {1, 2, 3, 4}) and entanglement topology
('linear' vs 'circular') influence gradient magnitude, variance, and causal-cone localization
on an n=6 qubit system under the Track A architecture-only protocol.

Key Capabilities:
  - Deterministic 8-configuration execution (4 depths x 2 topologies x 30 initializations = 240 trials).
  - Paired seeds derived from master seed 42.
  - Analytical and numerical causal-cone / structural-zero classification.
  - Runtime budget guardrails (600s per config, 3600s total).
  - Clear separation between within-vector variance, across-initialization variance, and norm variance.
  - Structured JSON persistence and 7 publication-quality matplotlib figures.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pennylane as qml

from backend.quantum.gradient_measurement import (
    calculate_gradient_statistics,
    calculate_layer_gradient_statistics,
)
from backend.quantum.trainability_config import (
    NEAR_ZERO_GRADIENT_THRESHOLD,
    TRACK_A,
    derive_trial_seeds,
)
from backend.quantum.trainability_protocol import (
    TrainabilityCircuit,
    compute_gradient_track_a,
    initialize_parameters,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & Defaults
# ---------------------------------------------------------------------------

DEFAULT_N_QUBITS: int = 6
DEFAULT_DEPTHS: Tuple[int, ...] = (1, 2, 3, 4)
DEFAULT_ENTANGLEMENT_PATTERNS: Tuple[str, ...] = ("linear", "circular")
DEFAULT_ROTATION_GATES: str = "RX+RY+RZ"
DEFAULT_N_INITIALIZATIONS: int = 30
DEFAULT_MASTER_SEED: int = 42
DEFAULT_MAX_RUNTIME_PER_CONFIG_S: float = 600.0
DEFAULT_MAX_TOTAL_RUNTIME_S: float = 3600.0
DEFAULT_OUTPUT_DIR: str = os.path.join("reports", "trainability", "depth_entanglement")


# ---------------------------------------------------------------------------
# 1. Analytical Causal Cone Mapping
# ---------------------------------------------------------------------------

def compute_causal_cone_mask(
    n_qubits: int,
    depth: int,
    entanglement: str,
) -> np.ndarray:
    """
    Derive the analytical causal cone mask for the Track A circuit.

    Observable: local Pauli-Z on wire 0.
    Gate sequence per layer:
      Rotations: RX, RY, RZ on each wire.
      Entanglement:
        'linear': CNOT(0->1), CNOT(1->2), ..., CNOT(n-2->n-1)
        'circular': linear + CNOT(n-1->0) (for n >= 3)

    Returns:
        np.ndarray: Boolean array of shape (depth, n_qubits, 3) where True indicates
                    the parameter can analytically influence the expectation value of Z_0.
    """
    mask = np.zeros((depth, n_qubits, 3), dtype=bool)

    if entanglement == "linear":
        # Linear CNOT chain: backward propagation expands by 1 wire per preceding layer.
        # Layer d-1 (final layer, distance k=0): only Wire 0 (RX, RY) is active.
        # Layer d-2 (k=1): Wires 0..1 (all 3 gates).
        # Layer d-1-k: Wires 0..min(k, n_qubits-1).
        for l in range(depth):
            k = depth - 1 - l  # distance from final layer
            if k == 0:
                # Final layer: only Wire 0 RX and RY (RZ commutes with Z_0)
                mask[l, 0, 0] = True  # RX
                mask[l, 0, 1] = True  # RY
                mask[l, 0, 2] = False # RZ commutes with Z_0
            else:
                max_wire = min(k, n_qubits - 1)
                for q in range(max_wire + 1):
                    mask[l, q, :] = True

    elif entanglement == "circular":
        # Circular CNOT chain: CNOT(n-1 -> 0) target is Wire 0.
        # In final layer:
        #   Wire 0 operator is Identity -> Wire 0 parameters have 0 gradient.
        #   Wires 1..n-1 have Z_q operator -> RZ commutes with Z_q -> RX, RY active.
        # In all earlier layers (l < depth - 1):
        #   Rotations mix X, Y, Z operators -> full entanglement reaches ALL wires and ALL gates.
        for l in range(depth):
            if l == depth - 1:
                # Final layer
                for q in range(1, n_qubits):
                    mask[l, q, 0] = True  # RX
                    mask[l, q, 1] = True  # RY
                    mask[l, q, 2] = False # RZ commutes
            else:
                # All earlier layers: all wires, all gates active
                mask[l, :, :] = True
    else:
        raise ValueError(f"Unsupported entanglement: {entanglement}")

    return mask


# ---------------------------------------------------------------------------
# 2. Configuration Schema
# ---------------------------------------------------------------------------

@dataclass
class DepthEntanglementConfig:
    """Configuration specification for the Depth and Entanglement Experiment."""
    n_qubits: int = DEFAULT_N_QUBITS
    depths: Tuple[int, ...] = DEFAULT_DEPTHS
    entanglement_patterns: Tuple[str, ...] = DEFAULT_ENTANGLEMENT_PATTERNS
    rotation_gates: str = DEFAULT_ROTATION_GATES
    n_initializations: int = DEFAULT_N_INITIALIZATIONS
    master_seed: int = DEFAULT_MASTER_SEED
    max_runtime_per_config_s: float = DEFAULT_MAX_RUNTIME_PER_CONFIG_S
    max_total_runtime_s: float = DEFAULT_MAX_TOTAL_RUNTIME_S
    near_zero_threshold: float = NEAR_ZERO_GRADIENT_THRESHOLD
    device_name: str = "default.qubit"
    output_dir: str = DEFAULT_OUTPUT_DIR

    def __post_init__(self) -> None:
        if isinstance(self.depths, list):
            self.depths = tuple(self.depths)
        if isinstance(self.entanglement_patterns, list):
            self.entanglement_patterns = tuple(self.entanglement_patterns)
        self._validate()

    def _validate(self) -> None:
        if self.n_qubits < 2:
            raise ValueError(f"n_qubits must be >= 2, got {self.n_qubits}.")
        if not self.depths:
            raise ValueError("depths must contain at least one depth.")
        for d in self.depths:
            if d < 1:
                raise ValueError(f"depth must be >= 1, got {d}.")
        for ent in self.entanglement_patterns:
            if ent not in ("linear", "circular"):
                raise ValueError(f"Unsupported entanglement pattern: {ent}")
        if self.n_initializations < 10:
            raise ValueError(f"n_initializations must be >= 10, got {self.n_initializations}.")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["depths"] = list(self.depths)
        d["entanglement_patterns"] = list(self.entanglement_patterns)
        d["track"] = TRACK_A
        d["objective"] = "cost = (1.0 - expectation_z) / 2.0"
        d["observable"] = "local Pauli-Z on wire 0"
        d["initialization_distribution"] = "theta_i ~ Uniform(0, 2*pi)"
        return d


# ---------------------------------------------------------------------------
# 3. Trial and Aggregate Results Containers
# ---------------------------------------------------------------------------

@dataclass
class TrialResult:
    """Record of a single initialization measurement trial."""
    config_id: str
    entanglement: str
    depth: int
    n_qubits: int
    initialization_index: int
    initialization_seed: int
    n_parameters: int
    param_shape: List[int]
    gradient_l2_norm: float
    gradient_mean: float
    gradient_mean_abs: float
    gradient_variance: float
    gradient_std: float
    gradient_min: float
    gradient_max: float
    near_zero_fraction: float
    non_finite_count: int
    gradient_calc_time_s: float
    # Active vs Structural Zero Subvector Metrics
    causally_active_count: int
    structural_zero_count: int
    active_l2_norm: float
    active_mean_abs: float
    active_variance: float
    active_near_zero_fraction: float
    structural_zero_max_abs: float
    # Layer breakdown & raw gradients
    per_layer_statistics: List[Dict[str, Any]]
    raw_gradient: List[float]
    run_status: str
    failure_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ConfigurationAggregateResult:
    """Aggregate statistics for one architecture configuration (e.g. linear depth 2)."""
    config_id: str
    entanglement: str
    depth: int
    n_qubits: int
    n_parameters: int
    requested_initializations: int
    successful_initializations: int
    failed_initializations: int
    budget_exceeded: bool
    runtime_s: float
    # Causal cone properties
    causally_active_parameters: int
    structural_zero_parameters: int
    structural_zero_fraction: float
    numerically_verified_structural_zeros: int
    # Full-vector aggregate metrics across initializations
    mean_l2_norm: float
    std_l2_norm: Optional[float]
    median_l2_norm: float
    iqr_l2_norm: float
    mean_absolute_gradient: float
    std_absolute_gradient: Optional[float]
    mean_within_vector_variance: float
    median_within_vector_variance: float
    std_within_vector_variance: Optional[float]
    mean_variance_across_initializations: float
    mean_near_zero_fraction: float
    # Causally active aggregate metrics
    active_mean_l2_norm: float
    active_std_l2_norm: Optional[float]
    active_mean_absolute_gradient: float
    active_std_absolute_gradient: Optional[float]
    active_mean_within_vector_variance: float
    active_median_within_vector_variance: float
    active_mean_variance_across_initializations: float
    active_mean_near_zero_fraction: float
    # Timing statistics
    mean_gradient_calc_time_s: float
    std_gradient_calc_time_s: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DepthEntanglementExperimentResult:
    """Top-level container holding complete experiment outputs."""
    config: DepthEntanglementConfig
    configurations: Dict[str, ConfigurationAggregateResult]
    trials: List[TrialResult]
    total_duration_s: float
    device_telemetry: Dict[str, Any]
    output_dir: str
    saved_files: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 4. Core Execution Engine
# ---------------------------------------------------------------------------

def run_depth_entanglement_experiment(
    config: Optional[DepthEntanglementConfig] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> DepthEntanglementExperimentResult:
    """
    Execute the 8-configuration depth and entanglement experiment with runtime guardrails.

    Execution Order:
      1. linear depth 1
      2. linear depth 2
      3. linear depth 3
      4. linear depth 4
      5. circular depth 1
      6. circular depth 2
      7. circular depth 3
      8. circular depth 4
    """
    if config is None:
        config = DepthEntanglementConfig()

    t_exp_start = time.perf_counter()
    trial_seeds = derive_trial_seeds(config.master_seed, config.n_initializations)

    ordered_configs: List[Tuple[str, int]] = []
    for ent in config.entanglement_patterns:
        for d in config.depths:
            ordered_configs.append((ent, d))

    total_configs = len(ordered_configs)
    config_aggregates: Dict[str, ConfigurationAggregateResult] = {}
    all_trials: List[TrialResult] = []
    total_gradient_evaluations = 0

    orig_rng_state = np.random.get_state()
    try:
        for cfg_idx, (ent, d) in enumerate(ordered_configs):
            config_id = f"{ent}_depth_{d}"
            msg = f"Executing {config_id} (D={d}, {ent}, N={config.n_initializations})..."
            if progress_callback:
                progress_callback(cfg_idx + 1, total_configs, msg)
            else:
                print(f"[{cfg_idx + 1}/{total_configs}] {msg}")

            t_cfg_start = time.perf_counter()
            cfg_trials: List[TrialResult] = []
            budget_exceeded = False

            # Analytical causal cone mask for this configuration
            cone_mask = compute_causal_cone_mask(config.n_qubits, d, ent)
            flat_cone_mask = cone_mask.flatten()
            n_active_analytical = int(np.sum(flat_cone_mask))
            total_params = d * config.n_qubits * 3
            n_struct_zero_analytical = total_params - n_active_analytical

            # Build circuit
            circuit = TrainabilityCircuit(
                n_qubits=config.n_qubits,
                depth=d,
                entanglement=ent,
                rotation_gates=config.rotation_gates,
                device_name=config.device_name,
            )

            for init_idx, seed in enumerate(trial_seeds):
                # Runtime budget checks
                elapsed_total = time.perf_counter() - t_exp_start
                elapsed_cfg = time.perf_counter() - t_cfg_start

                if elapsed_total > config.max_total_runtime_s or elapsed_cfg > config.max_runtime_per_config_s:
                    budget_exceeded = True
                    logger.warning(
                        f"Runtime budget exceeded for {config_id} at trial {init_idx}. "
                        f"Elapsed cfg: {elapsed_cfg:.2f}s, total: {elapsed_total:.2f}s."
                    )
                    break

                t_trial_start = time.perf_counter()
                try:
                    # Initialize independent parameter tensor for this depth
                    params = initialize_parameters(
                        config.n_qubits,
                        d,
                        rotation_gates=config.rotation_gates,
                        seed=seed,
                        low=0.0,
                        high=float(2 * np.pi),
                    )

                    # Compute gradient via reverse-mode autodiff
                    t_grad_start = time.perf_counter()
                    grad_vec = compute_gradient_track_a(circuit, params)
                    t_grad_end = time.perf_counter()
                    calc_time = t_grad_end - t_grad_start
                    total_gradient_evaluations += 1

                    # Compute standard full-vector statistics
                    l2_norm = float(np.linalg.norm(grad_vec))
                    mean_val = float(np.mean(grad_vec))
                    mean_abs = float(np.mean(np.abs(grad_vec)))
                    variance = float(np.var(grad_vec, ddof=0))
                    std_dev = float(np.std(grad_vec, ddof=0))
                    min_val = float(np.min(grad_vec))
                    max_val = float(np.max(grad_vec))
                    near_zero_frac = float(np.mean(np.abs(grad_vec) < config.near_zero_threshold))
                    non_finite = int(np.sum(~np.isfinite(grad_vec)))

                    # Compute causally active subvector statistics
                    active_grads = grad_vec[flat_cone_mask]
                    inactive_grads = grad_vec[~flat_cone_mask]

                    active_l2 = float(np.linalg.norm(active_grads)) if len(active_grads) > 0 else 0.0
                    active_mabs = float(np.mean(np.abs(active_grads))) if len(active_grads) > 0 else 0.0
                    active_var = float(np.var(active_grads, ddof=0)) if len(active_grads) > 0 else 0.0
                    active_nz_frac = (
                        float(np.mean(np.abs(active_grads) < config.near_zero_threshold))
                        if len(active_grads) > 0
                        else 0.0
                    )
                    struct_max = float(np.max(np.abs(inactive_grads))) if len(inactive_grads) > 0 else 0.0

                    # Layer statistics
                    param_shape = [d, config.n_qubits, 3]
                    layer_stats = calculate_layer_gradient_statistics(
                        grad_vec,
                        param_shape=param_shape,
                        near_zero_threshold=config.near_zero_threshold,
                    )

                    trial = TrialResult(
                        config_id=config_id,
                        entanglement=ent,
                        depth=d,
                        n_qubits=config.n_qubits,
                        initialization_index=init_idx,
                        initialization_seed=seed,
                        n_parameters=total_params,
                        param_shape=param_shape,
                        gradient_l2_norm=l2_norm,
                        gradient_mean=mean_val,
                        gradient_mean_abs=mean_abs,
                        gradient_variance=variance,
                        gradient_std=std_dev,
                        gradient_min=min_val,
                        gradient_max=max_val,
                        near_zero_fraction=near_zero_frac,
                        non_finite_count=non_finite,
                        gradient_calc_time_s=calc_time,
                        causally_active_count=n_active_analytical,
                        structural_zero_count=n_struct_zero_analytical,
                        active_l2_norm=active_l2,
                        active_mean_abs=active_mabs,
                        active_variance=active_var,
                        active_near_zero_fraction=active_nz_frac,
                        structural_zero_max_abs=struct_max,
                        per_layer_statistics=layer_stats,
                        raw_gradient=grad_vec.tolist(),
                        run_status="success",
                    )
                    cfg_trials.append(trial)

                except Exception as exc:
                    logger.error(f"Error in {config_id} init {init_idx}: {exc}")
                    trial = TrialResult(
                        config_id=config_id,
                        entanglement=ent,
                        depth=d,
                        n_qubits=config.n_qubits,
                        initialization_index=init_idx,
                        initialization_seed=seed,
                        n_parameters=total_params,
                        param_shape=[d, config.n_qubits, 3],
                        gradient_l2_norm=0.0,
                        gradient_mean=0.0,
                        gradient_mean_abs=0.0,
                        gradient_variance=0.0,
                        gradient_std=0.0,
                        gradient_min=0.0,
                        gradient_max=0.0,
                        near_zero_fraction=1.0,
                        non_finite_count=0,
                        gradient_calc_time_s=0.0,
                        causally_active_count=n_active_analytical,
                        structural_zero_count=n_struct_zero_analytical,
                        active_l2_norm=0.0,
                        active_mean_abs=0.0,
                        active_variance=0.0,
                        active_near_zero_fraction=1.0,
                        structural_zero_max_abs=0.0,
                        per_layer_statistics=[],
                        raw_gradient=[],
                        run_status="failed",
                        failure_message=str(exc),
                    )
                    cfg_trials.append(trial)

            t_cfg_end = time.perf_counter()
            cfg_runtime = t_cfg_end - t_cfg_start
            all_trials.extend(cfg_trials)

            # Compute aggregate metrics for this configuration
            successful_trials = [t for t in cfg_trials if t.run_status == "success"]
            n_succ = len(successful_trials)
            n_fail = len(cfg_trials) - n_succ

            if n_succ >= 2:
                # Full vector aggregates
                l2s = [t.gradient_l2_norm for t in successful_trials]
                mabs = [t.gradient_mean_abs for t in successful_trials]
                within_vars = [t.gradient_variance for t in successful_trials]
                nz_fracs = [t.near_zero_fraction for t in successful_trials]
                times = [t.gradient_calc_time_s for t in successful_trials]

                mean_l2 = float(np.mean(l2s))
                std_l2 = float(np.std(l2s, ddof=1))
                med_l2 = float(np.median(l2s))
                iqr_l2 = float(np.percentile(l2s, 75) - np.percentile(l2s, 25))
                mean_mabs = float(np.mean(mabs))
                std_mabs = float(np.std(mabs, ddof=1))
                mean_wvar = float(np.mean(within_vars))
                med_wvar = float(np.median(within_vars))
                std_wvar = float(np.std(within_vars, ddof=1))
                mean_nz = float(np.mean(nz_fracs))
                mean_time = float(np.mean(times))
                std_time = float(np.std(times, ddof=1))

                # Across-initialization variance of individual gradient coordinates
                all_grads_mat = np.array([t.raw_gradient for t in successful_trials])
                var_across_inits = float(np.mean(np.var(all_grads_mat, axis=0, ddof=1)))

                # Numerical structural zero verification (coordinate max < 1e-12 across all inits)
                max_coord_abs = np.max(np.abs(all_grads_mat), axis=0)
                n_struct_zero_numerical = int(np.sum(max_coord_abs < 1e-12))

                # Causally active aggregates
                act_l2s = [t.active_l2_norm for t in successful_trials]
                act_mabs = [t.active_mean_abs for t in successful_trials]
                act_wvars = [t.active_variance for t in successful_trials]
                act_nzs = [t.active_near_zero_fraction for t in successful_trials]

                act_mean_l2 = float(np.mean(act_l2s))
                act_std_l2 = float(np.std(act_l2s, ddof=1))
                act_mean_mabs = float(np.mean(act_mabs))
                act_std_mabs = float(np.std(act_mabs, ddof=1))
                act_mean_wvar = float(np.mean(act_wvars))
                act_med_wvar = float(np.median(act_wvars))
                act_mean_nz = float(np.mean(act_nzs))

                act_grads_mat = all_grads_mat[:, flat_cone_mask]
                act_var_across_inits = (
                    float(np.mean(np.var(act_grads_mat, axis=0, ddof=1)))
                    if act_grads_mat.shape[1] > 0
                    else 0.0
                )
            else:
                mean_l2 = float(np.mean([t.gradient_l2_norm for t in successful_trials])) if n_succ == 1 else 0.0
                std_l2 = None
                med_l2 = mean_l2
                iqr_l2 = 0.0
                mean_mabs = 0.0
                std_mabs = None
                mean_wvar = 0.0
                med_wvar = 0.0
                std_wvar = None
                var_across_inits = 0.0
                mean_nz = 1.0
                mean_time = 0.0
                std_time = None
                n_struct_zero_numerical = n_struct_zero_analytical
                act_mean_l2 = 0.0
                act_std_l2 = None
                act_mean_mabs = 0.0
                act_std_mabs = None
                act_mean_wvar = 0.0
                act_med_wvar = 0.0
                act_var_across_inits = 0.0
                act_mean_nz = 1.0

            agg = ConfigurationAggregateResult(
                config_id=config_id,
                entanglement=ent,
                depth=d,
                n_qubits=config.n_qubits,
                n_parameters=total_params,
                requested_initializations=config.n_initializations,
                successful_initializations=n_succ,
                failed_initializations=n_fail,
                budget_exceeded=budget_exceeded,
                runtime_s=cfg_runtime,
                causally_active_parameters=n_active_analytical,
                structural_zero_parameters=n_struct_zero_analytical,
                structural_zero_fraction=float(n_struct_zero_analytical / total_params),
                numerically_verified_structural_zeros=n_struct_zero_numerical,
                mean_l2_norm=mean_l2,
                std_l2_norm=std_l2,
                median_l2_norm=med_l2,
                iqr_l2_norm=iqr_l2,
                mean_absolute_gradient=mean_mabs,
                std_absolute_gradient=std_mabs,
                mean_within_vector_variance=mean_wvar,
                median_within_vector_variance=med_wvar,
                std_within_vector_variance=std_wvar,
                mean_variance_across_initializations=var_across_inits,
                mean_near_zero_fraction=mean_nz,
                active_mean_l2_norm=act_mean_l2,
                active_std_l2_norm=act_std_l2,
                active_mean_absolute_gradient=act_mean_mabs,
                active_std_absolute_gradient=act_std_mabs,
                active_mean_within_vector_variance=act_mean_wvar,
                active_median_within_vector_variance=act_med_wvar,
                active_mean_variance_across_initializations=act_var_across_inits,
                active_mean_near_zero_fraction=act_mean_nz,
                mean_gradient_calc_time_s=mean_time,
                std_gradient_calc_time_s=std_time,
            )
            config_aggregates[config_id] = agg

    finally:
        np.random.set_state(orig_rng_state)

    total_duration = time.perf_counter() - t_exp_start

    device_telemetry = {
        "device_name": config.device_name,
        "device_type": "classical_statevector_simulator",
        "differentiation_method": "reverse_mode_autodiff (qml.grad)",
        "hardware_execution": "classical_cpu_only",
        "quantum_hardware": False,
        "total_gradient_evaluations": total_gradient_evaluations,
        "device_execution_definition": (
            "total_gradient_evaluations corresponds to the number of reverse-mode autodiff "
            "gradient passes performed across all trials on default.qubit. Each pass computes "
            "the full parameter gradient vector analytically via classical CPU backpropagation."
        ),
        "total_experiment_duration_s": total_duration,
    }

    result = DepthEntanglementExperimentResult(
        config=config,
        configurations=config_aggregates,
        trials=all_trials,
        total_duration_s=total_duration,
        device_telemetry=device_telemetry,
        output_dir=config.output_dir,
    )

    # Save artifacts and plots
    saved_files = save_depth_entanglement_artifacts(result, config.output_dir)
    result.saved_files = saved_files

    return result


# ---------------------------------------------------------------------------
# 5. Serialization and Persistence
# ---------------------------------------------------------------------------

def save_depth_entanglement_artifacts(
    result: DepthEntanglementExperimentResult,
    output_dir: str,
) -> List[str]:
    """Persist all 6 JSON artifacts and 7 visualization figures."""
    abs_dir = os.path.abspath(output_dir)
    os.makedirs(abs_dir, exist_ok=True)
    saved_files: List[str] = []

    # 1. experiment_config.json
    cfg_path = os.path.join(abs_dir, "experiment_config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(result.config.to_dict(), f, indent=2)
    saved_files.append(cfg_path)

    # 2. raw_initialization_results.json (unrounded full records)
    raw_path = os.path.join(abs_dir, "raw_initialization_results.json")
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump([t.to_dict() for t in result.trials], f, indent=2)
    saved_files.append(raw_path)

    # 3. aggregate_results.json
    agg_dict = {cid: agg.to_dict() for cid, agg in result.configurations.items()}
    agg_path = os.path.join(abs_dir, "aggregate_results.json")
    with open(agg_path, "w", encoding="utf-8") as f:
        json.dump(agg_dict, f, indent=2)
    saved_files.append(agg_path)

    # 4. causal_cone_results.json
    causal_dict = {
        cid: {
            "config_id": cid,
            "entanglement": agg.entanglement,
            "depth": agg.depth,
            "n_qubits": agg.n_qubits,
            "total_parameters": agg.n_parameters,
            "causally_active_parameters": agg.causally_active_parameters,
            "structural_zero_parameters": agg.structural_zero_parameters,
            "structural_zero_fraction": agg.structural_zero_fraction,
            "numerically_verified_structural_zeros": agg.numerically_verified_structural_zeros,
            "active_parameter_fraction": float(agg.causally_active_parameters / agg.n_parameters),
            "full_gradient_metrics": {
                "mean_l2_norm": agg.mean_l2_norm,
                "mean_absolute_gradient": agg.mean_absolute_gradient,
                "mean_within_vector_variance": agg.mean_within_vector_variance,
                "mean_variance_across_initializations": agg.mean_variance_across_initializations,
                "mean_near_zero_fraction": agg.mean_near_zero_fraction,
            },
            "causally_active_metrics": {
                "mean_l2_norm": agg.active_mean_l2_norm,
                "mean_absolute_gradient": agg.active_mean_absolute_gradient,
                "mean_within_vector_variance": agg.active_mean_within_vector_variance,
                "mean_variance_across_initializations": agg.active_mean_variance_across_initializations,
                "mean_near_zero_fraction": agg.active_mean_near_zero_fraction,
            },
        }
        for cid, agg in result.configurations.items()
    }
    causal_path = os.path.join(abs_dir, "causal_cone_results.json")
    with open(causal_path, "w", encoding="utf-8") as f:
        json.dump(causal_dict, f, indent=2)
    saved_files.append(causal_path)

    # 5. reproducibility_metadata.json
    trial_seeds = derive_trial_seeds(result.config.master_seed, result.config.n_initializations)
    repro_meta = {
        "pennylane_version": qml.__version__,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "master_seed": result.config.master_seed,
        "initialization_seeds": trial_seeds,
        "seed_derivation": "numpy.random.SeedSequence(master_seed).spawn(n_initializations)",
        "hardware_execution": "classical_cpu_statevector_simulator",
        "quantum_hardware": False,
        "device_telemetry": result.device_telemetry,
        "fixed_parameters": {
            "n_qubits": result.config.n_qubits,
            "rotation_gates": result.config.rotation_gates,
            "objective": "cost = (1.0 - expectation_z) / 2.0",
            "observable": "local Pauli-Z on wire 0",
            "initial_state": "|000000> (computational zero)",
            "initialization_distribution": "theta_i ~ Uniform(0, 2*pi)",
            "device": result.config.device_name,
        },
        "exact_gate_order": {
            "rotation_sequence": "RX(wire_q), RY(wire_q), RZ(wire_q) for q in 0..5",
            "linear_entanglement": "CNOT(0->1), CNOT(1->2), CNOT(2->3), CNOT(3->4), CNOT(4->5)",
            "circular_entanglement": "CNOT(0->1), CNOT(1->2), CNOT(2->3), CNOT(3->4), CNOT(4->5), CNOT(5->0)",
        },
    }
    repro_path = os.path.join(abs_dir, "reproducibility_metadata.json")
    with open(repro_path, "w", encoding="utf-8") as f:
        json.dump(repro_meta, f, indent=2)
    saved_files.append(repro_path)

    # 6. execution_summary.json
    total_requested = sum(agg.requested_initializations for agg in result.configurations.values())
    total_successful = sum(agg.successful_initializations for agg in result.configurations.values())
    total_failed = sum(agg.failed_initializations for agg in result.configurations.values())
    budget_exceeded_any = any(agg.budget_exceeded for agg in result.configurations.values())

    summary = {
        "experiment_name": "VQC Depth and Entanglement Trainability Experiment",
        "date": time.strftime("%Y-%m-%d", time.gmtime()),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_configurations": len(result.configurations),
        "total_trials_requested": total_requested,
        "total_trials_successful": total_successful,
        "total_trials_failed": total_failed,
        "overall_success_rate": float(total_successful / total_requested) if total_requested > 0 else 0.0,
        "budget_exceeded_any_configuration": budget_exceeded_any,
        "total_experiment_duration_s": result.total_duration_s,
        "device_telemetry": result.device_telemetry,
        "configuration_summaries": {
            cid: {
                "depth": agg.depth,
                "entanglement": agg.entanglement,
                "n_parameters": agg.n_parameters,
                "requested": agg.requested_initializations,
                "successful": agg.successful_initializations,
                "failed": agg.failed_initializations,
                "budget_exceeded": agg.budget_exceeded,
                "runtime_s": agg.runtime_s,
                "active_params": agg.causally_active_parameters,
                "structural_zeros": agg.structural_zero_parameters,
                "structural_zero_fraction": agg.structural_zero_fraction,
                "mean_l2_norm": agg.mean_l2_norm,
                "active_mean_l2_norm": agg.active_mean_l2_norm,
                "mean_within_vec_var": agg.mean_within_vector_variance,
                "active_mean_within_vec_var": agg.active_mean_within_vector_variance,
                "mean_var_across_inits": agg.mean_variance_across_initializations,
                "active_mean_var_across_inits": agg.active_mean_variance_across_initializations,
                "mean_near_zero_fraction": agg.mean_near_zero_fraction,
                "active_near_zero_fraction": agg.active_mean_near_zero_fraction,
            }
            for cid, agg in result.configurations.items()
        },
    }
    summary_path = os.path.join(abs_dir, "execution_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    saved_files.append(summary_path)

    # 7. Generate Plots
    plot_files = generate_depth_entanglement_plots(result, abs_dir)
    saved_files.extend(plot_files)

    return saved_files


# ---------------------------------------------------------------------------
# 6. Visualization Generation
# ---------------------------------------------------------------------------

def generate_depth_entanglement_plots(
    result: DepthEntanglementExperimentResult,
    output_dir: str,
) -> List[str]:
    """Generate all 7 required publication-quality plots."""
    os.makedirs(output_dir, exist_ok=True)
    generated: List[str] = []

    depths = list(result.config.depths)
    # Extract linear vs circular series
    lin_aggs = [result.configurations.get(f"linear_depth_{d}") for d in depths]
    circ_aggs = [result.configurations.get(f"circular_depth_{d}") for d in depths]

    # --- Plot 1: gradient_variance_vs_depth.png ---
    p1 = os.path.join(output_dir, "gradient_variance_vs_depth.png")
    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    
    lin_full_vars = [a.mean_within_vector_variance if a else 0.0 for a in lin_aggs]
    lin_act_vars = [a.active_mean_within_vector_variance if a else 0.0 for a in lin_aggs]
    circ_full_vars = [a.mean_within_vector_variance if a else 0.0 for a in circ_aggs]
    circ_act_vars = [a.active_mean_within_vector_variance if a else 0.0 for a in circ_aggs]

    ax.plot(depths, lin_full_vars, "o--", color="#1f77b4", label="Linear (Full Vector)", lw=2, ms=7)
    ax.plot(depths, lin_act_vars, "s-", color="#1f77b4", label="Linear (Causally Active)", lw=2, ms=7)
    ax.plot(depths, circ_full_vars, "o--", color="#d62728", label="Circular (Full Vector)", lw=2, ms=7)
    ax.plot(depths, circ_act_vars, "s-", color="#d62728", label="Circular (Causally Active)", lw=2, ms=7)

    ax.set_xlabel("Circuit Depth (Layers)", fontsize=12)
    ax.set_ylabel("Mean Gradient Variance (dimensionless)", fontsize=12)
    ax.set_title(
        "VQC Gradient Variance vs Depth (n=6 Qubits)\n"
        "Comparison of Full-Vector vs Causally Active Parameters",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xticks(depths)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.set_yscale("log")
    ax.legend(frameon=True, facecolor="white", edgecolor="#ccc", fontsize=10)
    plt.tight_layout()
    plt.savefig(p1)
    plt.close()
    generated.append(p1)

    # --- Plot 2: gradient_l2_norm_vs_depth.png ---
    p2 = os.path.join(output_dir, "gradient_l2_norm_vs_depth.png")
    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    lin_l2s = [a.mean_l2_norm if a else 0.0 for a in lin_aggs]
    lin_l2_stds = [a.std_l2_norm if a and a.std_l2_norm else 0.0 for a in lin_aggs]
    circ_l2s = [a.mean_l2_norm if a else 0.0 for a in circ_aggs]
    circ_l2_stds = [a.std_l2_norm if a and a.std_l2_norm else 0.0 for a in circ_aggs]

    ax.errorbar(depths, lin_l2s, yerr=lin_l2_stds, fmt="o-", color="#1f77b4", capsize=5, lw=2, ms=7, label="Linear Entanglement")
    ax.errorbar(depths, circ_l2s, yerr=circ_l2_stds, fmt="s-", color="#d62728", capsize=5, lw=2, ms=7, label="Circular Entanglement")

    ax.set_xlabel("Circuit Depth (Layers)", fontsize=12)
    ax.set_ylabel(r"Gradient $L_2$ Norm $\|\nabla C\|_2$", fontsize=12)
    ax.set_title(
        r"VQC Gradient $L_2$ Norm vs Circuit Depth" + "\n"
        r"(Mean $\pm 1\sigma$ across $N=30$ Initializations, $n=6$ Qubits)",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xticks(depths)
    ax.set_ylim(bottom=0.0)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(frameon=True, fontsize=11)
    plt.tight_layout()
    plt.savefig(p2)
    plt.close()
    generated.append(p2)

    # --- Plot 3: gradient_norm_distributions.png ---
    p3 = os.path.join(output_dir, "gradient_norm_distributions.png")
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    box_data = []
    box_labels = []
    positions = []
    pos_idx = 1
    jitter_rng = np.random.default_rng(123)

    for d in depths:
        # Linear
        l_trials = [t.gradient_l2_norm for t in result.trials if t.entanglement == "linear" and t.depth == d]
        # Circular
        c_trials = [t.gradient_l2_norm for t in result.trials if t.entanglement == "circular" and t.depth == d]
        
        box_data.extend([l_trials, c_trials])
        box_labels.extend([f"D={d}\nLin", f"D={d}\nCirc"])
        positions.extend([pos_idx, pos_idx + 0.8])

        # Add scatter jitter
        ax.scatter(pos_idx + jitter_rng.uniform(-0.1, 0.1, len(l_trials)), l_trials, color="#1f77b4", alpha=0.6, s=20)
        ax.scatter(pos_idx + 0.8 + jitter_rng.uniform(-0.1, 0.1, len(c_trials)), c_trials, color="#d62728", alpha=0.6, s=20)
        pos_idx += 2.2

    ax.boxplot(box_data, positions=positions, widths=0.5, patch_artist=True,
               boxprops=dict(facecolor="#eef2f5", color="#333"),
               medianprops=dict(color="#111", lw=2))
    ax.set_xticks(positions)
    ax.set_xticklabels(box_labels, fontsize=10)
    ax.set_ylabel(r"Gradient $L_2$ Norm", fontsize=12)
    ax.set_title("VQC Gradient Norm Distributions by Depth and Topology\n(Boxplots with Raw Initialization Points)", fontsize=13, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.6, axis="y")
    plt.tight_layout()
    plt.savefig(p3)
    plt.close()
    generated.append(p3)

    # --- Plot 4: mean_absolute_gradient_vs_depth.png ---
    p4 = os.path.join(output_dir, "mean_absolute_gradient_vs_depth.png")
    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    lin_full_mabs = [a.mean_absolute_gradient if a else 0.0 for a in lin_aggs]
    lin_act_mabs = [a.active_mean_absolute_gradient if a else 0.0 for a in lin_aggs]
    circ_full_mabs = [a.mean_absolute_gradient if a else 0.0 for a in circ_aggs]
    circ_act_mabs = [a.active_mean_absolute_gradient if a else 0.0 for a in circ_aggs]

    ax.plot(depths, lin_full_mabs, "o--", color="#1f77b4", label="Linear (Full Vector)", lw=2, ms=7)
    ax.plot(depths, lin_act_mabs, "s-", color="#1f77b4", label="Linear (Causally Active)", lw=2, ms=7)
    ax.plot(depths, circ_full_mabs, "o--", color="#d62728", label="Circular (Full Vector)", lw=2, ms=7)
    ax.plot(depths, circ_act_mabs, "s-", color="#d62728", label="Circular (Causally Active)", lw=2, ms=7)

    ax.set_xlabel("Circuit Depth (Layers)", fontsize=12)
    ax.set_ylabel("Mean Absolute Gradient Element", fontsize=12)
    ax.set_title("Mean Absolute Gradient vs Circuit Depth\nComparison of Full vs Active Parameters", fontsize=13, fontweight="bold")
    ax.set_xticks(depths)
    ax.set_ylim(bottom=0.0)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(frameon=True, fontsize=11)
    plt.tight_layout()
    plt.savefig(p4)
    plt.close()
    generated.append(p4)

    # --- Plot 5: near_zero_gradient_fraction.png ---
    p5 = os.path.join(output_dir, "near_zero_gradient_fraction.png")
    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    lin_nz = [a.mean_near_zero_fraction * 100 if a else 0.0 for a in lin_aggs]
    circ_nz = [a.mean_near_zero_fraction * 100 if a else 0.0 for a in circ_aggs]

    ax.plot(depths, lin_nz, "o-", color="#1f77b4", label="Linear Entanglement", lw=2, ms=7)
    ax.plot(depths, circ_nz, "s-", color="#d62728", label="Circular Entanglement", lw=2, ms=7)

    ax.set_xlabel("Circuit Depth (Layers)", fontsize=12)
    ax.set_ylabel(r"Near-Zero Gradient Fraction ($< 10^{-3}$) [%]", fontsize=12)
    ax.set_title("Near-Zero Gradient Fraction vs Depth\n(Structural Sparsity Decay Across Topologies)", fontsize=13, fontweight="bold")
    ax.set_xticks(depths)
    ax.set_ylim(-5, 105)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(frameon=True, fontsize=11)
    plt.tight_layout()
    plt.savefig(p5)
    plt.close()
    generated.append(p5)

    # --- Plot 6: active_parameter_fraction.png ---
    p6 = os.path.join(output_dir, "active_parameter_fraction.png")
    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    lin_act_frac = [float(a.causally_active_parameters / a.n_parameters) * 100 if a else 0.0 for a in lin_aggs]
    circ_act_frac = [float(a.causally_active_parameters / a.n_parameters) * 100 if a else 0.0 for a in circ_aggs]

    ax.plot(depths, lin_act_frac, "o-", color="#1f77b4", label="Linear Entanglement", lw=2.5, ms=8)
    ax.plot(depths, circ_act_frac, "s-", color="#d62728", label="Circular Entanglement", lw=2.5, ms=8)

    ax.set_xlabel("Circuit Depth (Layers)", fontsize=12)
    ax.set_ylabel("Causally Active Parameter Fraction [%]", fontsize=12)
    ax.set_title("Observable Reverse Causal-Cone Coverage vs Depth\n(Observable = Local Pauli-Z on Wire 0)", fontsize=13, fontweight="bold")
    ax.set_xticks(depths)
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(frameon=True, fontsize=11)
    plt.tight_layout()
    plt.savefig(p6)
    plt.close()
    generated.append(p6)

    # --- Plot 7: gradient_runtime_vs_depth.png ---
    p7 = os.path.join(output_dir, "gradient_runtime_vs_depth.png")
    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    lin_times = [a.mean_gradient_calc_time_s * 1000 if a else 0.0 for a in lin_aggs]
    circ_times = [a.mean_gradient_calc_time_s * 1000 if a else 0.0 for a in circ_aggs]

    ax.plot(depths, lin_times, "o-", color="#1f77b4", label="Linear Entanglement", lw=2, ms=7)
    ax.plot(depths, circ_times, "s-", color="#d62728", label="Circular Entanglement", lw=2, ms=7)

    ax.set_xlabel("Circuit Depth (Layers)", fontsize=12)
    ax.set_ylabel("Autodiff Gradient Calculation Time per Trial (ms)", fontsize=12)
    ax.set_title("Classical Statevector Simulator Runtime vs Circuit Depth\n(PennyLane default.qubit CPU Statevector)", fontsize=13, fontweight="bold")
    ax.set_xticks(depths)
    ax.set_ylim(bottom=0.0)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(frameon=True, fontsize=11)
    plt.tight_layout()
    plt.savefig(p7)
    plt.close()
    generated.append(p7)

    return generated


# ---------------------------------------------------------------------------
# 7. CLI Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    print("=" * 78)
    print("QML Benchmark Studio — Day 40: Depth & Entanglement Experiment")
    print("=" * 78)
    config = DepthEntanglementConfig()
    result = run_depth_entanglement_experiment(config)
    print("\n" + "=" * 78)
    print(f"Experiment completed in {result.total_duration_s:.2f} seconds.")
    print(f"Artifacts saved to: {os.path.abspath(result.output_dir)}")
    for f in result.saved_files:
        print(f"  - {os.path.basename(f)}")
    print("=" * 78)
