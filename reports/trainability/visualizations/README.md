# Trainability Visualizations

Generated: 2026-11-29T07:54:54.493756+00:00
Workspace: `reports/trainability/visualizations/`

## Overview
This directory contains interactive, publication-quality Plotly HTML charts visualizing the results of the Day 25–40 VQC trainability and barren plateau experiments.

## Generated Charts

1. **[gradient_variance_vs_qubits.html](./gradient_variance_vs_qubits.html)** (Chart A)
   - Visualizes gradient variance across 2, 4, 6, 8, and 10 qubits (Day 39).
   - Separates full-vector variance (decaying ~ 1/n due to structural zero dilution) from causally active parameter variance (flat at ~0.022).
   - Includes theoretical dilution curve $8 / (3nL)$ and interactive filters.

2. **[gradient_variance_vs_depth.html](./gradient_variance_vs_depth.html)** (Chart B)
   - Compares Linear vs Circular entanglement across circuit depths 1, 2, 3, and 4 (Day 40).
   - Demonstrates that Circular entanglement suppresses gradient variance 5.7x–7.5x faster than Linear when matched for active parameter count (~28-29 parameters).

3. **[gradient_norm_distributions.html](./gradient_norm_distributions.html)** (Chart C)
   - Box and violin plots showing the distribution of gradient L2 norms across 30 independent random initializations.
   - Includes jittered scatter points for individual trials.

4. **[layer_gradient_statistics.html](./layer_gradient_statistics.html)** (Chart D)
   - Layer-by-layer breakdown of gradient magnitude and variance.
   - Contrasts information propagation across layers for Linear and Circular entanglers.

5. **[vqc_loss_convergence.html](./vqc_loss_convergence.html)** (Chart E)
   - Actual 30-epoch training and validation loss trajectories from Days 25–28 (Breast Cancer Wisconsin & Wine).
   - Shows individual seed trajectories plus Mean $\pm 1\sigma$ shaded bands.

6. **[initialization_comparison.html](./initialization_comparison.html)** (Chart F)
   - Individual trial inspector across all 13 experimental configurations (390 total trials: 150 Day 39 + 240 Day 40).
   - Provides seed-level drill-down for gradient norm, variance, near-zero fraction, and active parameter count.

## Simulation Context
> **Note:** Classical Statevector Simulation (default.qubit) | Analytical reverse Heisenberg causal cones
> All measurements were generated on classical statevector simulators. These results illustrate causal cone dynamics and entanglement connectivity effects; they do not constitute experimental demonstration of asymptotic quantum advantage or proof of barren plateaus on physical hardware.
