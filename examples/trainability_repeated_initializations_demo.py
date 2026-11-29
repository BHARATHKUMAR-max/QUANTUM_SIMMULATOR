"""
examples/trainability_repeated_initializations_demo.py
======================================================
Demonstration script for Repeated VQC Gradient Initializations (Day 38).

Runs a real PennyLane gradient measurement sweep across 10 independent
initializations of a 2-qubit, depth-1 Track A VQC with master seed 42.

Displays:
  - Individual gradient L2 norms and seeds.
  - Aggregate mean, sample standard deviation (ddof=1), median, and IQR.
  - Gradient variance and magnitude distributions.
  - Execution reliability (successful vs. failed counts).
  - Deterministic reproducibility check across independent repetitions.
"""

import os
import sys

# Ensure repository root is in Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

from backend.quantum.trainability_config import TRACK_A
from backend.quantum.trainability_repeated_runs import (
    RepeatedInitializationConfig,
    run_repeated_gradient_measurements,
)


def main() -> None:
    print("=" * 78)
    print("QML Benchmark Studio — Day 38: Repeated VQC Gradient Initializations Demo")
    print("=" * 78)

    # 1. Configure the repeated run
    config = RepeatedInitializationConfig(
        track=TRACK_A,
        n_qubits=2,
        depth=1,
        entanglement="linear",
        rotation_gates="RX+RY+RZ",
        n_initializations=10,
        master_seed=42,
    )

    print("\n[1] Experiment Configuration:")
    print(f"    - Track:                   {config.track}")
    print(f"    - Qubits:                  {config.n_qubits}")
    print(f"    - Depth:                   {config.depth}")
    print(f"    - Entanglement:            {config.entanglement}")
    print(f"    - Rotation Gates:          {config.rotation_gates}")
    print(f"    - Requested Inits:         {config.n_initializations}")
    print(f"    - Master Seed:             {config.master_seed}")
    print(f"    - Device:                  {config.device_name}")

    # 2. Execute measurements
    print("\n[2] Executing 10 independent gradient measurements via PennyLane autodiff...")
    result = run_repeated_gradient_measurements(config)

    # 3. Individual run records
    print("\n[3] Individual Initialization Records:")
    print("    Idx | Seed       | L2 Norm    | Mean Abs   | Variance   | Calculation Time")
    print("    ----+------------+------------+------------+------------+-----------------")
    for r in result.individual_runs:
        print(
            f"    {r.initialization_index:3d} | "
            f"{r.initialization_seed:10d} | "
            f"{r.gradient_l2_norm:10.6f} | "
            f"{r.gradient_mean_abs:10.6f} | "
            f"{r.gradient_variance:10.6f} | "
            f"{r.gradient_calculation_duration * 1000:13.2f} ms"
        )

    # 4. Aggregate statistics
    agg = result.aggregate_statistics
    norm_dist = agg["norm_distribution"]
    mag_dist = agg["magnitude_distribution"]
    var_dist = agg["variance_distribution"]
    nz_dist = agg["near_zero_behaviour"]

    print("\n[4] Aggregate Statistical Summary:")
    print("    Gradient L2 Norm Distribution:")
    print(f"      - Mean L2 Norm:          {norm_dist['mean_l2_norm']:.6f}")
    print(f"      - Sample Std (ddof=1):   {norm_dist['std_l2_norm']:.6f}")
    print(f"      - Median L2 Norm:        {norm_dist['median_l2_norm']:.6f}")
    print(f"      - Min L2 Norm:           {norm_dist['min_l2_norm']:.6f}")
    print(f"      - Max L2 Norm:           {norm_dist['max_l2_norm']:.6f}")
    print(f"      - IQR (Q75 - Q25):       {norm_dist['iqr_l2_norm']:.6f}")

    print("\n    Gradient Magnitude Distribution:")
    print(f"      - Mean of Mean-Abs:      {mag_dist['mean_of_mean_abs']:.6f}")
    print(f"      - Sample Std Mean-Abs:   {mag_dist['std_of_mean_abs']:.6f}")
    print(f"      - Median Mean-Abs:       {mag_dist['median_mean_abs']:.6f}")
    print(f"      - Variance Across Runs:  {mag_dist['variance_of_mean_abs']:.6e}")

    print("\n    Within-Vector Variance Distribution:")
    print(f"      - Mean Vector Variance:  {var_dist['mean_gradient_variance']:.6f}")
    print(f"      - Median Vector Variance:{var_dist['median_gradient_variance']:.6f}")
    print(f"      - Std of Vector Variance:{var_dist['std_gradient_variance']:.6f}")

    print("\n    Near-Zero Fraction (< 1e-3):")
    print(f"      - Mean Near-Zero Frac:   {nz_dist['mean_near_zero_fraction']:.4f}")
    print(f"      - Near-Zero Inits Frac:  {nz_dist['near_zero_initialization_fraction']:.4f}")

    print("\n    Execution Reliability:")
    print(f"      - Requested:             {result.requested_initializations}")
    print(f"      - Successful:            {result.successful_initializations}")
    print(f"      - Failed:                {result.failed_initializations}")
    print(f"      - Numerically Invalid:   {result.numerically_invalid_initializations}")
    print(f"      - Success Rate:          {result.success_rate * 100:.1f}%")

    # 5. Reproducibility confirmation
    print("\n[5] Reproducibility Verification:")
    print("    Running second identical sweep with master_seed=42 to confirm determinism...")
    result_repeat = run_repeated_gradient_measurements(config)

    norms_1 = [r.gradient_l2_norm for r in result.individual_runs]
    norms_2 = [r.gradient_l2_norm for r in result_repeat.individual_runs]
    is_identical = np.allclose(norms_1, norms_2, atol=1e-12, rtol=1e-12)

    print(f"    - Identical L2 norms across all 10 initializations: {is_identical}")
    print(f"    - Delta max: {np.max(np.abs(np.array(norms_1) - np.array(norms_2))):.2e}")
    assert is_identical, "Reproducibility check failed!"

    print("\n" + "=" * 78)
    print("Demo completed successfully. All results generated via real PennyLane simulation.")
    print("=" * 78)


if __name__ == "__main__":
    main()
