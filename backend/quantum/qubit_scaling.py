"""
backend/quantum/qubit_scaling.py
================================
VQC Qubit-Scaling Trainability Experiment Runner (Day 39 — QML Benchmark Studio).

Executes a controlled qubit-scaling experiment across qubit counts [2, 4, 6, 8, 10]
with depth=2, linear entanglement, 30 independent random initializations per qubit count,
master seed=42, and PennyLane autodiff on default.qubit.

Collects:
  - 150 total individual initialization records (30 per qubit count).
  - Aggregate gradient norm, variance, and magnitude distributions.
  - Per-layer statistical breakdowns.
  - Hardware/device execution telemetry (device_executions, timings).
  - Visualizations and structured JSON persistence artifacts.
"""

from __future__ import annotations

import json
import os
import platform
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive headless backend
import matplotlib.pyplot as plt
import numpy as np
import pennylane as qml

from backend.quantum.trainability_config import TRACK_A
from backend.quantum.trainability_repeated_runs import (
    InitializationRunResult,
    RepeatedInitializationConfig,
    RepeatedInitializationResult,
    run_repeated_gradient_measurements,
)

# ---------------------------------------------------------------------------
# Constants & Defaults
# ---------------------------------------------------------------------------

DEFAULT_QUBIT_COUNTS: Tuple[int, ...] = (2, 4, 6, 8, 10)
DEFAULT_DEPTH: int = 2
DEFAULT_ENTANGLEMENT: str = "linear"
DEFAULT_ROTATION_GATES: str = "RX+RY+RZ"
DEFAULT_N_INITIALIZATIONS: int = 30
DEFAULT_MASTER_SEED: int = 42
DEFAULT_DEVICE: str = "default.qubit"
DEFAULT_OUTPUT_DIR: str = os.path.join("reports", "trainability", "qubit_scaling")


# ---------------------------------------------------------------------------
# 1. Configuration Dataclass
# ---------------------------------------------------------------------------


@dataclass
class QubitScalingExperimentConfig:
    """
    Configuration specification for the Qubit-Scaling Trainability Experiment.

    Attributes:
        qubit_counts:       Tuple of qubit counts to evaluate (default: (2, 4, 6, 8, 10)).
        depth:              Circuit depth / variational layers (fixed at 2).
        entanglement:       Entanglement pattern (fixed at 'linear').
        rotation_gates:     Rotation sequence per qubit (fixed at 'RX+RY+RZ').
        n_initializations:  Independent initializations per configuration (fixed at 30).
        master_seed:        Master seed for deterministic seed derivation (default: 42).
        device_name:        PennyLane simulator device (default: 'default.qubit').
        shots:              Measurement shots (None for analytic statevector).
        near_zero_threshold: Magnitude threshold for near-zero gradients (default: 1e-3).
        output_dir:         Output directory path for artifacts and plots.
    """
    qubit_counts: Tuple[int, ...] = DEFAULT_QUBIT_COUNTS
    depth: int = DEFAULT_DEPTH
    entanglement: str = DEFAULT_ENTANGLEMENT
    rotation_gates: str = DEFAULT_ROTATION_GATES
    n_initializations: int = DEFAULT_N_INITIALIZATIONS
    master_seed: int = DEFAULT_MASTER_SEED
    device_name: str = DEFAULT_DEVICE
    shots: Optional[int] = None
    near_zero_threshold: float = 1e-3
    output_dir: str = DEFAULT_OUTPUT_DIR

    def __post_init__(self) -> None:
        if isinstance(self.qubit_counts, list):
            self.qubit_counts = tuple(self.qubit_counts)
        self._validate()

    def _validate(self) -> None:
        if not self.qubit_counts:
            raise ValueError("qubit_counts must contain at least one qubit count.")
        for q in self.qubit_counts:
            if not (2 <= q <= 10):
                raise ValueError(f"qubit_count {q} outside supported range [2, 10].")
        if self.depth < 1:
            raise ValueError(f"depth must be >= 1, got {self.depth}.")
        if self.n_initializations < 10:
            raise ValueError(f"n_initializations must be >= 10, got {self.n_initializations}.")
        if self.entanglement not in ("linear", "circular"):
            raise ValueError(f"Unsupported entanglement: {self.entanglement}")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["qubit_counts"] = list(self.qubit_counts)
        d["track"] = TRACK_A
        d["objective"] = "cost = (1.0 - expectation_z) / 2.0"
        d["observable"] = "local Pauli-Z on wire 0"
        d["initialization_distribution"] = "theta_i ~ Uniform(0, 2*pi)"
        return d


# ---------------------------------------------------------------------------
# 2. Results Container
# ---------------------------------------------------------------------------


@dataclass
class QubitScalingExperimentResult:
    """Container holding complete experimental data, telemetry, and metadata."""
    config: QubitScalingExperimentConfig
    repeated_results: Dict[int, RepeatedInitializationResult]
    total_duration_s: float
    qubit_durations_s: Dict[int, float]
    device_telemetry: Dict[str, Any]
    output_dir: str
    saved_files: List[str] = field(default_factory=list)

    def to_summary_dict(self) -> Dict[str, Any]:
        """Generate high-level summary dictionary across qubit counts."""
        qubit_summaries = {}
        total_requested = 0
        total_successful = 0
        total_failed = 0
        total_invalid = 0

        for q in self.config.qubit_counts:
            res = self.repeated_results[q]
            agg = res.aggregate_statistics
            norm_dist = agg.get("norm_distribution", {})
            mag_dist = agg.get("magnitude_distribution", {})
            var_dist = agg.get("variance_distribution", {})
            nz_dist = agg.get("near_zero_behaviour", {})

            total_requested += res.requested_initializations
            total_successful += res.successful_initializations
            total_failed += res.failed_initializations
            total_invalid += res.numerically_invalid_initializations

            # Collect calculation durations across runs
            calc_times = [
                r.gradient_calculation_duration
                for r in res.individual_runs
                if r.gradient_calculation_duration is not None
            ]
            mean_calc_time = float(np.mean(calc_times)) if calc_times else 0.0
            std_calc_time = float(np.std(calc_times, ddof=1)) if len(calc_times) >= 2 else 0.0

            qubit_summaries[str(q)] = {
                "n_qubits": q,
                "n_parameters": q * self.config.depth * 3,
                "requested_initializations": res.requested_initializations,
                "successful_initializations": res.successful_initializations,
                "failed_initializations": res.failed_initializations,
                "numerically_invalid_initializations": res.numerically_invalid_initializations,
                "mean_l2_norm": norm_dist.get("mean_l2_norm"),
                "std_l2_norm": norm_dist.get("std_l2_norm"),
                "median_l2_norm": norm_dist.get("median_l2_norm"),
                "iqr_l2_norm": norm_dist.get("iqr_l2_norm"),
                "mean_of_mean_abs": mag_dist.get("mean_of_mean_abs"),
                "std_of_mean_abs": mag_dist.get("std_of_mean_abs"),
                "mean_within_vector_variance": var_dist.get("mean_gradient_variance"),
                "median_within_vector_variance": var_dist.get("median_gradient_variance"),
                "std_within_vector_variance": var_dist.get("std_gradient_variance"),
                "mean_near_zero_fraction": nz_dist.get("mean_near_zero_fraction"),
                "near_zero_initialization_fraction": nz_dist.get("near_zero_initialization_fraction"),
                "mean_gradient_calc_time_s": mean_calc_time,
                "std_gradient_calc_time_s": std_calc_time,
                "total_qubit_time_s": self.qubit_durations_s.get(q, 0.0),
            }

        return {
            "experiment_name": "VQC Qubit-Scaling Trainability Experiment",
            "date": time.strftime("%Y-%m-%d"),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_configurations": len(self.config.qubit_counts),
            "total_trials_requested": total_requested,
            "total_trials_successful": total_successful,
            "total_trials_failed": total_failed,
            "total_trials_invalid": total_invalid,
            "overall_success_rate": float(total_successful / total_requested) if total_requested > 0 else 0.0,
            "total_experiment_duration_s": self.total_duration_s,
            "qubit_summaries": qubit_summaries,
            "device_telemetry": self.device_telemetry,
        }


# ---------------------------------------------------------------------------
# 3. Main Experiment Execution Function
# ---------------------------------------------------------------------------


def run_qubit_scaling_experiment(
    config: Optional[QubitScalingExperimentConfig] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> QubitScalingExperimentResult:
    """
    Execute the full 5-configuration qubit-scaling experiment.

    Runs 30 independent initializations for each qubit count in [2, 4, 6, 8, 10],
    saving all raw records, aggregate statistics, telemetry, and plots.

    Args:
        config: Optional configuration instance. If None, default configuration is used.
        progress_callback: Optional callable accepting (step, total_steps, message).

    Returns:
        QubitScalingExperimentResult containing all data, telemetry, and artifact paths.
    """
    if config is None:
        config = QubitScalingExperimentConfig()

    t_experiment_start = time.perf_counter()
    repeated_results: Dict[int, RepeatedInitializationResult] = {}
    qubit_durations: Dict[int, float] = {}
    total_configs = len(config.qubit_counts)

    device_execution_counter = 0

    for step_idx, q in enumerate(config.qubit_counts):
        msg = f"Executing qubit count {q} (depth={config.depth}, N={config.n_initializations})..."
        if progress_callback:
            progress_callback(step_idx + 1, total_configs, msg)

        t_q_start = time.perf_counter()

        # Build RepeatedInitializationConfig for this qubit count
        rep_cfg = RepeatedInitializationConfig(
            track=TRACK_A,
            n_qubits=q,
            depth=config.depth,
            entanglement=config.entanglement,
            rotation_gates=config.rotation_gates,
            n_initializations=config.n_initializations,
            master_seed=config.master_seed,
            device_name=config.device_name,
            shots=config.shots,
            near_zero_threshold=config.near_zero_threshold,
        )

        # Run repeated initializations
        rep_res = run_repeated_gradient_measurements(rep_cfg)
        t_q_end = time.perf_counter()

        repeated_results[q] = rep_res
        qubit_durations[q] = t_q_end - t_q_start
        device_execution_counter += rep_res.successful_initializations

    total_experiment_duration = time.perf_counter() - t_experiment_start

    # Device telemetry (PennyLane simulator telemetry)
    device_telemetry = {
        "device_name": config.device_name,
        "device_type": "classical_statevector_simulator",
        "hardware_execution": "classical_cpu_only",
        "quantum_hardware": False,
        "device_executions": device_execution_counter,
        "device_execution_definition": (
            "device_executions corresponds to the total number of autodiff-differentiated "
            "gradient circuit operations performed across all initializations on default.qubit."
        ),
        "total_experiment_duration_s": total_experiment_duration,
        "mean_calc_duration_per_qubit_s": {
            str(q): float(np.mean([r.gradient_calculation_duration for r in repeated_results[q].individual_runs]))
            for q in config.qubit_counts
        },
    }

    result = QubitScalingExperimentResult(
        config=config,
        repeated_results=repeated_results,
        total_duration_s=total_experiment_duration,
        qubit_durations_s=qubit_durations,
        device_telemetry=device_telemetry,
        output_dir=config.output_dir,
    )

    # Save artifacts and plots
    saved_files = save_qubit_scaling_artifacts(result, config.output_dir)
    result.saved_files = saved_files

    return result


# ---------------------------------------------------------------------------
# 4. Artifact Persistence
# ---------------------------------------------------------------------------


def save_qubit_scaling_artifacts(
    result: QubitScalingExperimentResult,
    output_dir: str,
) -> List[str]:
    """
    Persist all five required JSON files and six visualization plots.

    Files:
      1. experiment_config.json
      2. raw_initialization_results.json
      3. aggregate_results.json
      4. reproducibility_metadata.json
      5. execution_summary.json
      + 6 PNG visualization plots.

    Returns:
        List of generated file paths.
    """
    abs_dir = os.path.abspath(output_dir)
    os.makedirs(abs_dir, exist_ok=True)
    saved_files: List[str] = []

    # 1. experiment_config.json
    config_path = os.path.join(abs_dir, "experiment_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(result.config.to_dict(), f, indent=2)
    saved_files.append(config_path)

    # 2. raw_initialization_results.json (all 150 trials)
    all_raw_runs = []
    for q in result.config.qubit_counts:
        rep_res = result.repeated_results[q]
        for run in rep_res.individual_runs:
            all_raw_runs.append(run.to_dict())

    raw_path = os.path.join(abs_dir, "raw_initialization_results.json")
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(all_raw_runs, f, indent=2)
    saved_files.append(raw_path)

    # 3. aggregate_results.json
    aggregates = {
        str(q): {
            "n_qubits": q,
            "aggregate_statistics": result.repeated_results[q].aggregate_statistics,
            "per_layer_aggregates": result.repeated_results[q].per_layer_aggregates,
        }
        for q in result.config.qubit_counts
    }
    agg_path = os.path.join(abs_dir, "aggregate_results.json")
    with open(agg_path, "w", encoding="utf-8") as f:
        json.dump(aggregates, f, indent=2)
    saved_files.append(agg_path)

    # 4. reproducibility_metadata.json
    repro_meta = {
        "pennylane_version": qml.__version__,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "master_seed": result.config.master_seed,
        "seed_derivation": "numpy.random.SeedSequence(master_seed).spawn(30)",
        "hardware_execution": "classical_cpu_statevector_simulator",
        "quantum_hardware": False,
        "fixed_parameters": {
            "depth": result.config.depth,
            "entanglement": result.config.entanglement,
            "rotation_gates": result.config.rotation_gates,
            "objective": "cost = (1.0 - expectation_z) / 2.0",
            "observable": "local Pauli-Z on wire 0",
            "initial_state": "|0...0> (computational zero)",
            "initialization_distribution": "theta_i ~ Uniform(0, 2*pi)",
            "device": result.config.device_name,
            "shots": result.config.shots,
        },
    }
    repro_path = os.path.join(abs_dir, "reproducibility_metadata.json")
    with open(repro_path, "w", encoding="utf-8") as f:
        json.dump(repro_meta, f, indent=2)
    saved_files.append(repro_path)

    # 5. execution_summary.json
    summary = result.to_summary_dict()
    summary_path = os.path.join(abs_dir, "execution_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    saved_files.append(summary_path)

    # 6. Generate plots
    plot_files = generate_qubit_scaling_plots(result, abs_dir)
    saved_files.extend(plot_files)

    return saved_files


# ---------------------------------------------------------------------------
# 5. Visualizations
# ---------------------------------------------------------------------------


def generate_qubit_scaling_plots(
    result: QubitScalingExperimentResult,
    output_dir: str,
) -> List[str]:
    """
    Generate all required visualization figures using actual experimental measurements.

    Plots generated:
      1. gradient_variance_vs_qubits.png (PRIMARY plot, logarithmic scale, error bars)
      2. gradient_l2_norm_vs_qubits.png
      3. gradient_norm_distributions.png
      4. mean_absolute_gradient_vs_qubits.png
      5. near_zero_fraction_vs_qubits.png
      6. gradient_calculation_time_vs_qubits.png

    Returns:
        List of generated image paths.
    """
    os.makedirs(output_dir, exist_ok=True)
    generated_plots: List[str] = []

    qubits = np.array(result.config.qubit_counts)
    
    # Extract data arrays
    mean_vars = []
    std_vars = []
    mean_norms = []
    std_norms = []
    all_norms_by_qubit = []
    mean_of_mean_abs = []
    std_of_mean_abs = []
    near_zero_fracs = []
    mean_calc_times_ms = []
    std_calc_times_ms = []

    for q in qubits:
        rep_res = result.repeated_results[q]
        agg = rep_res.aggregate_statistics
        v_dist = agg.get("variance_distribution", {})
        n_dist = agg.get("norm_distribution", {})
        m_dist = agg.get("magnitude_distribution", {})
        nz_dist = agg.get("near_zero_behaviour", {})

        mv = v_dist.get("mean_gradient_variance", 0.0)
        sv = v_dist.get("std_gradient_variance", 0.0)
        mean_vars.append(mv if mv is not None else 0.0)
        std_vars.append(sv if sv is not None else 0.0)

        mn = n_dist.get("mean_l2_norm", 0.0)
        sn = n_dist.get("std_l2_norm", 0.0)
        mean_norms.append(mn if mn is not None else 0.0)
        std_norms.append(sn if sn is not None else 0.0)

        # Raw norms for boxplot
        q_norms = [r.gradient_l2_norm for r in rep_res.individual_runs if r.gradient_l2_norm is not None]
        all_norms_by_qubit.append(q_norms)

        mma = m_dist.get("mean_of_mean_abs", 0.0)
        sma = m_dist.get("std_of_mean_abs", 0.0)
        mean_of_mean_abs.append(mma if mma is not None else 0.0)
        std_of_mean_abs.append(sma if sma is not None else 0.0)

        nzf = nz_dist.get("mean_near_zero_fraction", 0.0)
        near_zero_fracs.append(nzf if nzf is not None else 0.0)

        # Durations in milliseconds
        times_ms = [r.gradient_calculation_duration * 1000 for r in rep_res.individual_runs if r.gradient_calculation_duration is not None]
        mean_calc_times_ms.append(float(np.mean(times_ms)) if times_ms else 0.0)
        std_calc_times_ms.append(float(np.std(times_ms, ddof=1)) if len(times_ms) >= 2 else 0.0)

    mean_vars = np.array(mean_vars, dtype=np.float64)
    std_vars = np.array(std_vars, dtype=np.float64)
    mean_norms = np.array(mean_norms, dtype=np.float64)
    std_norms = np.array(std_norms, dtype=np.float64)
    mean_of_mean_abs = np.array(mean_of_mean_abs, dtype=np.float64)
    std_of_mean_abs = np.array(std_of_mean_abs, dtype=np.float64)
    near_zero_fracs = np.array(near_zero_fracs, dtype=np.float64)
    mean_calc_times_ms = np.array(mean_calc_times_ms, dtype=np.float64)
    std_calc_times_ms = np.array(std_calc_times_ms, dtype=np.float64)

    # -------------------------------------------------------------------------
    # Plot 1: Primary Plot — Gradient Variance vs Qubit Count (Log Scale)
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=300)
    
    # Asymmetric error bars for log scale (prevent negative lower bound)
    lower_errors = np.minimum(std_vars, mean_vars * 0.9)  # prevent crossing 0
    yerr = [lower_errors, std_vars]

    ax.errorbar(
        qubits,
        mean_vars,
        yerr=yerr,
        fmt="o-",
        color="#1f77b4",
        ecolor="#4a90e2",
        elinewidth=1.5,
        capsize=4,
        capthick=1.5,
        markersize=6,
        linewidth=2,
        label=(
            f"Measured Mean Variance (N={result.config.n_initializations})\n"
            f"[Depth={result.config.depth}, {result.config.entanglement.capitalize()} Entanglement, Obs=Z_0]"
        ),
    )
    ax.set_yscale("log")
    ax.set_xticks(qubits)
    ax.set_xlabel("Number of Qubits", fontsize=11, fontweight="bold")
    ax.set_ylabel("Mean Gradient Variance (Dimensionless, Log Scale)", fontsize=11, fontweight="bold")
    ax.set_title("VQC Gradient Variance vs Qubit Count", fontsize=13, fontweight="bold", pad=12)
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend(fontsize=9, loc="best", framealpha=0.9)

    # Note explaining dimensionless quantity & simulation context
    fig.text(
        0.5, -0.02,
        "Note: Gradient variance is dimensionless (d(cost)/d(theta) with cost in [0, 1] and theta in rad).\n"
        "Measurements obtained via classical statevector simulation on PennyLane default.qubit.",
        ha="center", fontsize=8, color="#555555"
    )

    p1 = os.path.join(output_dir, "gradient_variance_vs_qubits.png")
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    generated_plots.append(p1)

    # -------------------------------------------------------------------------
    # Plot 2: Gradient L2 Norm vs Qubit Count
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    ax.errorbar(
        qubits,
        mean_norms,
        yerr=std_norms,
        fmt="s-",
        color="#2ca02c",
        ecolor="#5cd65c",
        elinewidth=1.5,
        capsize=4,
        markersize=6,
        linewidth=2,
        label=f"Mean L2 Norm ± 1 Std (N={result.config.n_initializations})",
    )
    ax.set_xticks(qubits)
    ax.set_xlabel("Number of Qubits", fontsize=11, fontweight="bold")
    ax.set_ylabel("Gradient L2 Norm ||g||_2", fontsize=11, fontweight="bold")
    ax.set_title("VQC Gradient L2 Norm vs Qubit Count", fontsize=13, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=9, loc="best")

    p2 = os.path.join(output_dir, "gradient_l2_norm_vs_qubits.png")
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    generated_plots.append(p2)

    # -------------------------------------------------------------------------
    # Plot 3: Gradient Norm Distributions Across Initializations (Boxplot)
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    box = ax.boxplot(
        all_norms_by_qubit,
        positions=qubits,
        widths=0.8,
        patch_artist=True,
        showmeans=True,
        meanline=True,
        boxprops=dict(facecolor="#d9eaf7", color="#1f77b4"),
        medianprops=dict(color="#d62728", linewidth=2),
        meanprops=dict(color="#2ca02c", linestyle="--", linewidth=1.5),
    )
    # Add jittered points
    rng = np.random.default_rng(42)
    for i, (q, q_norms) in enumerate(zip(qubits, all_norms_by_qubit)):
        jitter = rng.uniform(-0.15, 0.15, size=len(q_norms))
        ax.scatter(q + jitter, q_norms, color="#1f77b4", alpha=0.6, s=18, zorder=3)

    ax.set_xticks(qubits)
    ax.set_xlabel("Number of Qubits", fontsize=11, fontweight="bold")
    ax.set_ylabel("Gradient L2 Norm ||g||_2", fontsize=11, fontweight="bold")
    ax.set_title("Distribution of Gradient L2 Norm Across Initializations", fontsize=13, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.5)

    # Custom legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color="#d62728", lw=2, label="Median"),
        Line2D([0], [0], color="#2ca02c", lw=1.5, ls="--", label="Mean"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#1f77b4", markersize=6, alpha=0.7, label="Trial Observation (N=30)"),
    ]
    ax.legend(handles=legend_elements, fontsize=9, loc="best")

    p3 = os.path.join(output_dir, "gradient_norm_distributions.png")
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    generated_plots.append(p3)

    # -------------------------------------------------------------------------
    # Plot 4: Mean Absolute Gradient vs Qubit Count
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    ax.errorbar(
        qubits,
        mean_of_mean_abs,
        yerr=std_of_mean_abs,
        fmt="^-",
        color="#ff7f0e",
        ecolor="#ffbb78",
        elinewidth=1.5,
        capsize=4,
        markersize=6,
        linewidth=2,
        label=f"Mean of Mean-Abs ± 1 Std (N={result.config.n_initializations})",
    )
    ax.set_xticks(qubits)
    ax.set_xlabel("Number of Qubits", fontsize=11, fontweight="bold")
    ax.set_ylabel("Mean Absolute Gradient <|g|>", fontsize=11, fontweight="bold")
    ax.set_title("VQC Mean Absolute Gradient vs Qubit Count", fontsize=13, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=9, loc="best")

    p4 = os.path.join(output_dir, "mean_absolute_gradient_vs_qubits.png")
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    generated_plots.append(p4)

    # -------------------------------------------------------------------------
    # Plot 5: Near-Zero Gradient Fraction vs Qubit Count
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    ax.plot(
        qubits,
        near_zero_fracs,
        "d-",
        color="#9467bd",
        markersize=7,
        linewidth=2,
        label=f"Mean Near-Zero Fraction (|g_i| < {result.config.near_zero_threshold})",
    )
    ax.set_xticks(qubits)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Number of Qubits", fontsize=11, fontweight="bold")
    ax.set_ylabel("Fraction of Near-Zero Gradients", fontsize=11, fontweight="bold")
    ax.set_title("Near-Zero Gradient Fraction vs Qubit Count", fontsize=13, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=9, loc="best")

    p5 = os.path.join(output_dir, "near_zero_fraction_vs_qubits.png")
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    generated_plots.append(p5)

    # -------------------------------------------------------------------------
    # Plot 6: Gradient Calculation Time vs Qubit Count
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    ax.errorbar(
        qubits,
        mean_calc_times_ms,
        yerr=std_calc_times_ms,
        fmt="o-",
        color="#d62728",
        ecolor="#ff9896",
        elinewidth=1.5,
        capsize=4,
        markersize=6,
        linewidth=2,
        label="Mean Gradient Calculation Time ± 1 Std",
    )
    ax.set_xticks(qubits)
    ax.set_xlabel("Number of Qubits", fontsize=11, fontweight="bold")
    ax.set_ylabel("Duration per Initialization (ms)", fontsize=11, fontweight="bold")
    ax.set_title("VQC Gradient Calculation Time vs Qubit Count (default.qubit)", fontsize=13, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=9, loc="best")

    p6 = os.path.join(output_dir, "gradient_calculation_time_vs_qubits.png")
    fig.savefig(p6, bbox_inches="tight")
    plt.close(fig)
    generated_plots.append(p6)

    return generated_plots


# ---------------------------------------------------------------------------
# 6. Script Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    """CLI execution entrypoint."""
    print("=" * 78)
    print("QML Benchmark Studio — Day 39: VQC Qubit-Scaling Trainability Experiment")
    print("=" * 78)

    cfg = QubitScalingExperimentConfig()
    print("\nStarting 150-trial experiment across 5 qubit configurations...")
    print(f"Configurations: Qubits {list(cfg.qubit_counts)}, Depth {cfg.depth}, {cfg.n_initializations} inits/config")

    def progress(step, total, msg):
        print(f"[{step}/{total}] {msg}")

    res = run_qubit_scaling_experiment(config=cfg, progress_callback=progress)

    print("\n" + "=" * 78)
    print(f"Experiment completed in {res.total_duration_s:.2f} seconds.")
    print(f"Artifacts and plots saved to: {os.path.abspath(res.output_dir)}")
    print("Saved files:")
    for f in res.saved_files:
        print(f"  - {os.path.basename(f)}")
    print("=" * 78)


if __name__ == "__main__":
    main()
