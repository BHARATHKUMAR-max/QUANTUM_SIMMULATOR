# Trainability Visualizations Specification

**Project:** QML Benchmark Studio  
**Module:** `backend/quantum/trainability_visualizations.py`  
**Artifact Directory:** `reports/trainability/visualizations/`  
**Test Suite:** `tests/test_trainability_visualizations.py`  
**Status:** Completed (Day 41)

---

## 1. Overview & Objectives

The **Trainability Visualizations** module provides a publication-grade, interactive visualization suite for Variational Quantum Classifier (VQC) trainability and barren plateau experiments. It synthesizes empirical data generated across Days 25 through 40 without rerunning expensive quantum simulations.

### Key Objectives
1. **Empirical Synthesis:** Transform 390 raw gradient trials (150 Day 39 qubit-scaling + 240 Day 40 depth-entanglement) and 6 complete VQC training histories (Days 25–28) into interpretable visual artifacts.
2. **Scientific Rigor & Clarity:** Clearly separate full-vector metrics (which suffer from structural zero dilution) from causally active parameter metrics (which isolate the true local gradient magnitude).
3. **Interactive Exploration:** Provide standalone Plotly HTML figures with client-side interactive dropdowns, enabling researchers to filter by qubit count, circuit depth, entanglement topology, and trial seeds.
4. **Hardware Scope Transparency:** Ensure every chart and export clearly communicates classical statevector simulation constraints (`default.qubit`), avoiding unfounded claims of quantum advantage or proven asymptotic barren plateaus.

---

## 2. Visualization Suite Architecture

The module `backend/quantum/trainability_visualizations.py` is architected into four decoupled layers:

```
┌─────────────────────────────────────────────────────────────────┐
│                     Data Ingestion Layer                        │
│  - load_qubit_scaling_data()      (Day 39 JSONs)                │
│  - load_depth_entanglement_data() (Day 40 JSONs)                │
│  - load_vqc_convergence_data()    (Days 25-28 VQC Histories)    │
└────────────────────────────────┬────────────────────────────────┘
                                 │
┌────────────────────────────────▼────────────────────────────────┐
│                   Statistical Aggregation Layer                 │
│  - compute_variance_breakdown() (within-vector vs across-init)  │
│  - layer statistics aggregation across 30 seeds                 │
└────────────────────────────────┬────────────────────────────────┘
                                 │
┌────────────────────────────────▼────────────────────────────────┐
│                   Plotly Figure Builders                        │
│  - create_qubit_variance_chart()            (Chart A)           │
│  - create_depth_variance_chart()            (Chart B)           │
│  - create_norm_distributions_chart()        (Chart C)           │
│  - create_layer_statistics_chart()          (Chart D)           │
│  - create_vqc_convergence_chart()           (Chart E)           │
│  - create_initialization_comparison_chart() (Chart F)           │
└────────────────────────────────┬────────────────────────────────┘
                                 │
┌────────────────────────────────▼────────────────────────────────┐
│                     Export & Manifest Layer                     │
│  - generate_all_trainability_charts()                           │
│  - visualization_manifest.json                                  │
│  - README.md                                                    │
└─────────────────────────────────────────────────────────────────┘
```

---

## 3. Catalog of Generated Charts

All charts are generated in `reports/trainability/visualizations/` as self-contained HTML files using Plotly's CDN bundle:

| Chart Filename | Title | Data Source | Primary Insights |
|---|---|---|---|
| `gradient_variance_vs_qubits.html` | Chart A: Gradient Variance vs Qubit Count | Day 39 (150 trials, 2–10 qubits) | Demonstrates that full-vector variance decays as $\sim 1/n$ due to structural zero dilution ($8 / 3nL$), whereas causally active variance remains constant ($\sim 0.022$). |
| `gradient_variance_vs_depth.html` | Chart B: Gradient Variance vs Circuit Depth | Day 40 (240 trials, depths 1–4) | Shows that Circular entanglement suppresses gradient variance 5.7×–7.5× faster than Linear entanglement when matched for active parameters (~28–29 params). |
| `gradient_norm_distributions.html` | Chart C: Gradient Norm Distributions Across Initializations | Day 39 & Day 40 (13 configs, 30 seeds each) | Box and jittered scatter plots revealing initialization stability and variance spread across all parameter spaces. |
| `layer_gradient_statistics.html` | Chart D: Per-Layer Gradient Statistics | Day 40 (Depths 1–4) | Layer-by-layer gradient magnitude and variance breakdown, highlighting how entanglement propagates gradients toward earlier layers. |
| `vqc_loss_convergence.html` | Chart E: VQC Training & Validation Convergence | Days 25–28 (Breast Cancer & Wine) | Real 30-epoch Adam optimization trajectories with individual seed runs and shaded Mean $\pm 1\sigma$ bands. |
| `initialization_comparison.html` | Chart F: Initialization Trial Inspector | Day 39 & Day 40 (390 total trials) | Granular seed-level scatter inspector displaying exact gradient norms, variances, near-zero fractions, and causal cone counts. |

---

## 4. Key Scientific and Methodological Distinctions

### 4.1 Within-Vector Variance vs. Across-Initialization Variance
- **Within-Vector Variance:** $\text{Var}_p(\partial L / \partial \theta_{p})$ evaluated within a single gradient vector across all parameters $p \in \{1, \dots, P\}$. This quantifies parameter non-uniformity within a given trial.
- **Across-Initialization Variance:** $\text{Var}_s(\partial L / \partial \theta_{p}^{(s)})$ evaluated for parameter $\theta_p$ across independent random seeds $s \in \{1, \dots, 30\}$. This is the rigorous theoretical quantity used in barren plateau theorems (e.g., McClean et al., 2018).
- **Separation in Charts:** Charts A and B explicitly present both metrics as distinct series.

### 4.2 Full Vector vs. Causally Active Parameters
- In our hardware-efficient ansatz measuring local observable $Z_0$:
  - Reverse Heisenberg causal cone analysis proves that distant qubits do not contribute to $\langle Z_0 \rangle$ at shallow depths.
  - In Day 39, exactly 8 parameters are causally active regardless of qubit count $n \in \{2, 4, 6, 8, 10\}$. The remaining $3nL - 8$ parameters are **structurally zero**.
  - Averaging over all parameters causes an apparent $O(1/n)$ decay solely due to zero-padding ("structural dilution").
  - Evaluating only causally active parameters proves that local gradients are invariant ($\approx 0.022$) across 2 to 10 qubits.
- **Visualization:** Chart A overlays the theoretical dilution curve $8 / (3nL)$ against empirical data.

### 4.3 Matched-Parameter Audit (Linear vs. Circular)
- Comparing Linear vs. Circular at equal depth is confounded by different active parameter counts (e.g., at Depth 4: Linear has 29 active parameters, Circular has 64).
- The true topological comparison occurs between:
  - **Linear Depth 4** (29 active parameters): Active variance $\approx 0.0152$
  - **Circular Depth 2** (28 active parameters): Active variance $\approx 0.0020$
- Circular entanglement exhibits **5.7× to 7.5× lower gradient variance** for the same number of active parameters, confirming that circular connectivity induces significantly greater state scrambling.
- **Visualization:** Chart B features annotated callouts highlighting this matched comparison.

---

## 5. Export Manifest & Artifact Structure

Running `python -m backend.quantum.trainability_visualizations` creates `reports/trainability/visualizations/visualization_manifest.json`:

```json
{
  "generated_at": "2026-11-29T07:54:54.493756+00:00",
  "output_directory": "reports/trainability/visualizations",
  "source_data": {
    "day_39_qubit_scaling": {
      "path": "reports/trainability/qubit_scaling",
      "trials_loaded": 150
    },
    "day_40_depth_entanglement": {
      "path": "reports/trainability/depth_entanglement",
      "trials_loaded": 240
    },
    "vqc_dataset_validation": {
      "path": "reports/vqc_dataset_validation",
      "runs_loaded": 6
    }
  },
  "charts": [
    { "filename": "gradient_variance_vs_qubits.html", "description": "...", "size_bytes": 12108 },
    { "filename": "gradient_variance_vs_depth.html", "description": "...", "size_bytes": 10879 },
    { "filename": "gradient_norm_distributions.html", "description": "...", "size_bytes": 20425 },
    { "filename": "layer_gradient_statistics.html", "description": "...", "size_bytes": 11128 },
    { "filename": "vqc_loss_convergence.html", "description": "...", "size_bytes": 25276 },
    { "filename": "initialization_comparison.html", "description": "...", "size_bytes": 107452 }
  ],
  "static_export_status": {
    "kaleido_installed": false,
    "note": "Static PNG export skipped (kaleido not installed). Interactive HTML files with embedded Plotly CDN provide full fidelity."
  },
  "disclaimer": "Classical Statevector Simulation (default.qubit) | Analytical reverse Heisenberg causal cones"
}
```

---

## 6. Verification & Automated Tests

The visualization module is verified by `tests/test_trainability_visualizations.py` covering 14 test cases:

1. `test_load_qubit_scaling_data`: Verifies loading of 150 Day 39 trials and causal cone metrics.
2. `test_load_qubit_scaling_missing_dir`: Verifies graceful fallback on missing directories.
3. `test_load_depth_entanglement_data`: Verifies loading of 240 Day 40 trials and 8 configurations.
4. `test_load_depth_entanglement_missing_dir`: Verifies fallback for depth data.
5. `test_load_vqc_convergence_data`: Verifies loading of 30-epoch loss histories across Breast Cancer and Wine.
6. `test_compute_variance_breakdown`: Validates mathematical correctness of within-vector and across-init sample variance.
7. `test_chart_a_qubit_variance`: Verifies log y-axis, 5 traces, dropdown menus, and disclaimer annotation.
8. `test_chart_b_depth_variance`: Verifies Linear and Circular traces, log scale, and matched annotations.
9. `test_chart_c_norm_distributions`: Verifies 13 boxplot traces and toggle filters.
10. `test_chart_d_layer_statistics`: Verifies grouped bar chart structure across circuit layers.
11. `test_chart_e_vqc_convergence`: Verifies real loss trajectories, individual seed traces, and shaded $\pm 1\sigma$ bands.
12. `test_chart_f_initialization_comparison`: Verifies all 390 trials plotted with hover metadata.
13. `test_generate_all_trainability_charts_tempdir`: End-to-end integration test creating all HTML charts, manifest, and README in a temporary workspace.
14. `test_empty_data_figure_handling`: Verifies that empty or malformed inputs do not raise unhandled exceptions.

All tests pass deterministically without network calls or quantum re-computations.
