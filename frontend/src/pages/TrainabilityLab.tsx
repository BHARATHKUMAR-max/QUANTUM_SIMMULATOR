// =============================================================================
// QML Benchmark Studio — Trainability Lab & Barren Plateau Research
// =============================================================================

import React, { useEffect, useState, useMemo } from 'react';
import { PageHeader } from '../components/common/PageHeader';
import { LoadingSpinner } from '../components/common/LoadingSpinner';
import { ErrorState } from '../components/common/ErrorState';
import { EmptyState } from '../components/common/EmptyState';
import { PlotlyChart } from '../components/visualization/PlotlyChart';
import { trainabilityService } from '../services/trainabilityService';
import type {
  DepthEntanglementResponse,
  GradientTrial,
  InitializationAnalysisResponse,
  QubitScalingResponse,
  TrainabilityExperimentGroup,
  VQCConvergenceResponse,
} from '../types/trainability';
import type { Data } from 'plotly.js';

type TabKey = 'qubit_scaling' | 'depth_entanglement' | 'initialization' | 'vqc_convergence' | 'all_trials';

export const TrainabilityLab: React.FC = () => {
  // Navigation State
  const [activeTab, setActiveTab] = useState<TabKey>('qubit_scaling');

  // Data State
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [groups, setGroups] = useState<TrainabilityExperimentGroup[]>([]);
  const [qubitScaling, setQubitScaling] = useState<QubitScalingResponse | null>(null);
  const [depthEntanglement, setDepthEntanglement] = useState<DepthEntanglementResponse | null>(null);
  const [initializationData, setInitializationData] = useState<InitializationAnalysisResponse | null>(null);
  const [vqcConvergence, setVqcConvergence] = useState<VQCConvergenceResponse | null>(null);
  const [allTrials, setAllTrials] = useState<GradientTrial[]>([]);

  // Filter State
  const [selectedQubit, setSelectedQubit] = useState<string>('all');
  const [selectedDepth, setSelectedDepth] = useState<string>('all');
  const [selectedEntanglement, setSelectedEntanglement] = useState<string>('all');
  const [selectedVqcDataset, setSelectedVqcDataset] = useState<string>('breast_cancer');
  const [selectedVqcSeed, setSelectedVqcSeed] = useState<string>('all');

  // Initial Data Fetch
  useEffect(() => {
    let isMounted = true;
    async function loadTrainabilityData() {
      try {
        setLoading(true);
        const [groupsRes, qsRes, deRes, initRes, vqcRes, trialsRes] = await Promise.all([
          trainabilityService.getExperiments(),
          trainabilityService.getQubitScaling(),
          trainabilityService.getDepthEntanglement(),
          trainabilityService.getInitializationAnalysis(),
          trainabilityService.getVQCConvergence(),
          trainabilityService.getGradientTrials(),
        ]);

        if (!isMounted) return;
        setGroups(groupsRes.groups);
        setQubitScaling(qsRes);
        setDepthEntanglement(deRes);
        setInitializationData(initRes);
        setVqcConvergence(vqcRes);
        setAllTrials(trialsRes.trials);
        setError(null);
      } catch (err: unknown) {
        if (!isMounted) return;
        setError(err instanceof Error ? err.message : 'Failed to load trainability artifacts');
      } finally {
        if (isMounted) setLoading(false);
      }
    }

    void loadTrainabilityData();
    return () => {
      isMounted = false;
    };
  }, []);

  // Filtered Trials for raw inspector
  const filteredTrials = useMemo(() => {
    return allTrials.filter((t) => {
      if (selectedQubit !== 'all' && t.n_qubits !== parseInt(selectedQubit, 10)) {
        return false;
      }
      if (selectedDepth !== 'all' && t.depth !== parseInt(selectedDepth, 10)) {
        return false;
      }
      if (selectedEntanglement !== 'all' && t.entanglement.toLowerCase() !== selectedEntanglement.toLowerCase()) {
        return false;
      }
      return true;
    });
  }, [allTrials, selectedQubit, selectedDepth, selectedEntanglement]);

  const handleResetFilters = () => {
    setSelectedQubit('all');
    setSelectedDepth('all');
    setSelectedEntanglement('all');
  };

  // ---------------------------------------------------------------------------
  // Chart Builders
  // ---------------------------------------------------------------------------

  // Chart 1: Qubit Scaling - Active vs Full Variance
  const qubitScalingChartData = useMemo<Data[]>(() => {
    if (!qubitScaling || !qubitScaling.per_qubit_comparison) return [];

    const qubits: number[] = [];
    const fullVars: number[] = [];
    const activeVars: number[] = [];
    const fullErrors: number[] = [];
    const activeErrors: number[] = [];

    const entries = Object.entries(qubitScaling.per_qubit_comparison).sort(
      ([a], [b]) => parseInt(a, 10) - parseInt(b, 10)
    );

    for (const [, item] of entries) {
      if (selectedQubit !== 'all' && item.n_qubits !== parseInt(selectedQubit, 10)) {
        continue;
      }
      qubits.push(item.n_qubits);
      fullVars.push(item.full_gradient_metrics.mean_variance_across_initializations);
      fullErrors.push(item.full_gradient_metrics.std_within_vector_variance);
      activeVars.push(item.causally_active_metrics.mean_variance_across_initializations);
      activeErrors.push(item.causally_active_metrics.std_within_vector_variance);
    }

    return [
      {
        x: qubits,
        y: fullVars,
        error_y: { type: 'data', array: fullErrors, visible: true },
        type: 'scatter',
        mode: 'lines+markers',
        name: 'Full Vector Variance (with Structural Dilution)',
        line: { color: '#ef4444', width: 3 },
        marker: { size: 9, symbol: 'circle' },
      },
      {
        x: qubits,
        y: activeVars,
        error_y: { type: 'data', array: activeErrors, visible: true },
        type: 'scatter',
        mode: 'lines+markers',
        name: 'Active Causal-Cone Variance (8 Active Params)',
        line: { color: '#0284c7', width: 3, dash: 'dash' },
        marker: { size: 9, symbol: 'square' },
      },
    ];
  }, [qubitScaling, selectedQubit]);

  // Chart 2: Depth & Entanglement - Linear vs Circular Variance
  const depthEntanglementChartData = useMemo<Data[]>(() => {
    if (!depthEntanglement || !depthEntanglement.configurations) return [];

    const depths: number[] = [1, 2, 3, 4];
    const linearVars: number[] = [];
    const circularVars: number[] = [];
    const linearMatchedVars: number[] = [];
    const circularMatchedVars: number[] = [];

    for (const d of depths) {
      const linKey = `linear_depth_${d}`;
      const circKey = `circular_depth_${d}`;
      const linCfg = depthEntanglement.configurations[linKey];
      const circCfg = depthEntanglement.configurations[circKey];

      linearVars.push(linCfg ? linCfg.mean_variance_across_initializations : 0);
      circularVars.push(circCfg ? circCfg.mean_variance_across_initializations : 0);

      const matched = depthEntanglement.matched_comparisons_by_depth[d.toString()];
      linearMatchedVars.push(matched?.linear_matched_metrics?.mean_variance_across_initializations ?? 0);
      circularMatchedVars.push(matched?.circular_matched_metrics?.mean_variance_across_initializations ?? 0);
    }

    const traces: Data[] = [];

    if (selectedEntanglement === 'all' || selectedEntanglement === 'linear') {
      traces.push({
        x: depths,
        y: linearVars,
        type: 'scatter',
        mode: 'lines+markers',
        name: 'Linear Entanglement (Full)',
        line: { color: '#3b82f6', width: 3 },
        marker: { size: 8, symbol: 'circle' },
      });
      traces.push({
        x: depths.slice(1), // Depths 2-4
        y: linearMatchedVars.slice(1),
        type: 'scatter',
        mode: 'lines+markers',
        name: 'Linear (Parameter-Matched)',
        line: { color: '#1d4ed8', width: 2, dash: 'dot' },
        marker: { size: 7, symbol: 'diamond' },
      });
    }

    if (selectedEntanglement === 'all' || selectedEntanglement === 'circular') {
      traces.push({
        x: depths,
        y: circularVars,
        type: 'scatter',
        mode: 'lines+markers',
        name: 'Circular Entanglement (Full)',
        line: { color: '#10b981', width: 3 },
        marker: { size: 8, symbol: 'square' },
      });
      traces.push({
        x: depths.slice(1), // Depths 2-4
        y: circularMatchedVars.slice(1),
        type: 'scatter',
        mode: 'lines+markers',
        name: 'Circular (Parameter-Matched)',
        line: { color: '#047857', width: 2, dash: 'dash' },
        marker: { size: 7, symbol: 'cross' },
      });
    }

    return traces;
  }, [depthEntanglement, selectedEntanglement]);

  // Chart 3: Initialization Distribution Box Plot
  const initializationChartData = useMemo<Data[]>(() => {
    if (!initializationData || !initializationData.configurations) return [];

    const traces: Data[] = [];
    const colors = [
      '#0284c7', '#3b82f6', '#6366f1', '#8b5cf6', '#a855f7',
      '#10b981', '#14b8a6', '#06b6d4', '#0ea5e9', '#64748b',
      '#f59e0b', '#f97316', '#ef4444'
    ];

    initializationData.configurations.forEach((cfg, idx) => {
      // Filter if applicable
      if (selectedQubit !== 'all' && cfg.n_qubits !== parseInt(selectedQubit, 10)) return;
      if (selectedDepth !== 'all' && cfg.depth !== parseInt(selectedDepth, 10)) return;
      if (selectedEntanglement !== 'all' && cfg.entanglement.toLowerCase() !== selectedEntanglement.toLowerCase()) return;

      traces.push({
        y: cfg.l2_norm_values,
        name: cfg.config_id,
        type: 'box',
        boxpoints: 'outliers',
        marker: { color: colors[idx % colors.length] },
      });
    });

    return traces;
  }, [initializationData, selectedQubit, selectedDepth, selectedEntanglement]);

  // Chart 4: VQC Training & Validation Loss Convergence
  const vqcConvergenceChartData = useMemo<Data[]>(() => {
    if (!vqcConvergence || !vqcConvergence.runs) return [];

    const traces: Data[] = [];
    const matchingRuns = vqcConvergence.runs.filter((r) => {
      if (r.dataset_name !== selectedVqcDataset) return false;
      if (selectedVqcSeed !== 'all' && r.seed !== parseInt(selectedVqcSeed, 10)) return false;
      return true;
    });

    const colors = ['#0284c7', '#10b981', '#f59e0b', '#8b5cf6'];

    matchingRuns.forEach((r, idx) => {
      const color = colors[idx % colors.length];
      const epochs = Array.from({ length: r.train_loss_history.length }, (_, i) => i + 1);

      traces.push({
        x: epochs,
        y: r.train_loss_history,
        type: 'scatter',
        mode: 'lines',
        name: `Seed ${r.seed} (Train Loss)`,
        line: { color, width: 2.5 },
      });

      if (r.val_loss_history && r.val_loss_history.length > 0) {
        traces.push({
          x: epochs,
          y: r.val_loss_history,
          type: 'scatter',
          mode: 'lines',
          name: `Seed ${r.seed} (Val Loss)`,
          line: { color, width: 2, dash: 'dash' },
        });
      }
    });

    return traces;
  }, [vqcConvergence, selectedVqcDataset, selectedVqcSeed]);

  return (
    <div data-testid="page-trainability-lab" className="container-fluid py-2">
      <PageHeader
        title="Trainability Lab"
        subtitle="Barren plateau investigations, parameter-shift gradient landscapes, and causal cone audits"
        icon="bi-bezier2"
        badge={
          <span
            className="badge border"
            style={{ backgroundColor: 'rgba(139, 92, 246, 0.1)', color: '#7c3aed' }}
          >
            Days 36–42 Campaign • 390 Trials
          </span>
        }
      />

      {/* Scientific Disclaimer Alert */}
      <div
        className="alert alert-warning border-start border-4 border-warning shadow-sm mb-4"
        role="alert"
        data-testid="scientific-disclaimer"
      >
        <div className="d-flex align-items-start">
          <i className="bi bi-shield-exclamation fs-4 me-3 text-warning flex-shrink-0" />
          <div>
            <h6 className="alert-heading fw-bold mb-1">
              Scientific Interpretation Notice & Epistemic Boundaries
            </h6>
            <p className="small mb-1 text-secondary">
              • <strong>Small Gradients vs. Barren Plateaus:</strong> Small gradients alone do not establish an exponential barren plateau. Gradient magnitude depends strongly on circuit depth, initialization scheme, observable locality, and cost function design.
            </p>
            <p className="small mb-1 text-secondary">
              • <strong>Structural Zero Distinction:</strong> Analytical zeros arising from parameters situated outside the backward Heisenberg causal cone of local observable <span className="font-monospace text-dark">$Z_0$</span> must not be conflated with Haar-randomized vanishing gradients.
            </p>
            <p className="small mb-0 text-secondary">
              • <strong>Classical Simulation:</strong> All presented empirical measurements were conducted via PennyLane statevector simulation (<span className="font-monospace text-dark">default.qubit</span>) under double-precision floating point, not on physical quantum processing units (QPUs).
            </p>
          </div>
        </div>
      </div>

      {/* Global Filter Toolbar */}
      <div className="qml-card p-3 mb-4 shadow-sm">
        <div className="row g-3 align-items-center">
          <div className="col-auto">
            <span className="fw-semibold text-secondary small text-uppercase">
              <i className="bi bi-funnel me-1" /> Filters:
            </span>
          </div>

          {/* Qubit Selector */}
          <div className="col-auto">
            <div className="input-group input-group-sm">
              <span className="input-group-text bg-light text-secondary">Qubits</span>
              <select
                aria-label="Filter by Qubits"
                className="form-select"
                value={selectedQubit}
                onChange={(e) => setSelectedQubit(e.target.value)}
              >
                <option value="all">All (2–10)</option>
                <option value="2">2 Qubits</option>
                <option value="4">4 Qubits</option>
                <option value="6">6 Qubits</option>
                <option value="8">8 Qubits</option>
                <option value="10">10 Qubits</option>
              </select>
            </div>
          </div>

          {/* Circuit Depth Selector */}
          <div className="col-auto">
            <div className="input-group input-group-sm">
              <span className="input-group-text bg-light text-secondary">Depth</span>
              <select
                aria-label="Filter by Depth"
                className="form-select"
                value={selectedDepth}
                onChange={(e) => setSelectedDepth(e.target.value)}
              >
                <option value="all">All (1–4)</option>
                <option value="1">Depth 1</option>
                <option value="2">Depth 2</option>
                <option value="3">Depth 3</option>
                <option value="4">Depth 4</option>
              </select>
            </div>
          </div>

          {/* Entanglement Selector */}
          <div className="col-auto">
            <div className="input-group input-group-sm">
              <span className="input-group-text bg-light text-secondary">Topology</span>
              <select
                aria-label="Filter by Topology"
                className="form-select"
                value={selectedEntanglement}
                onChange={(e) => setSelectedEntanglement(e.target.value)}
              >
                <option value="all">All Topologies</option>
                <option value="linear">Linear Nearest-Neighbour</option>
                <option value="circular">Circular Periodic Closure</option>
              </select>
            </div>
          </div>

          {/* Reset Filters Action */}
          <div className="col-auto">
            <button
              type="button"
              className="btn btn-sm btn-outline-secondary"
              onClick={handleResetFilters}
            >
              <i className="bi bi-arrow-counterclockwise me-1" />
              Reset
            </button>
          </div>

          {/* Trial Match Counter & Experimental Context */}
          <div className="col-auto ms-auto d-flex align-items-center gap-2">
            <span className="badge bg-secondary-subtle text-secondary border font-monospace">
              {filteredTrials.length} of {allTrials.length} trials matching
            </span>
            <span
              className="badge bg-info-subtle text-info border font-monospace"
              title="Fixed Single-Qubit Observable and Cost Function"
            >
              Observable: qml.PauliZ(0)
            </span>
          </div>
        </div>
      </div>

      {/* Research Group Navigation Tabs */}
      <ul className="nav nav-tabs mb-4 border-bottom" role="tablist">
        <li className="nav-item" role="presentation">
          <button
            type="button"
            className={`nav-link fw-semibold ${activeTab === 'qubit_scaling' ? 'active' : ''}`}
            onClick={() => setActiveTab('qubit_scaling')}
          >
            <i className="bi bi-arrows-expand me-1" />
            1. Qubit Scaling & Causal Cones (Day 39)
          </button>
        </li>
        <li className="nav-item" role="presentation">
          <button
            type="button"
            className={`nav-link fw-semibold ${activeTab === 'depth_entanglement' ? 'active' : ''}`}
            onClick={() => setActiveTab('depth_entanglement')}
          >
            <i className="bi bi-layers me-1" />
            2. Depth & Entanglement (Day 40)
          </button>
        </li>
        <li className="nav-item" role="presentation">
          <button
            type="button"
            className={`nav-link fw-semibold ${activeTab === 'initialization' ? 'active' : ''}`}
            onClick={() => setActiveTab('initialization')}
          >
            <i className="bi bi-shuffle me-1" />
            3. Initialization Distributions
          </button>
        </li>
        <li className="nav-item" role="presentation">
          <button
            type="button"
            className={`nav-link fw-semibold ${activeTab === 'vqc_convergence' ? 'active' : ''}`}
            onClick={() => setActiveTab('vqc_convergence')}
          >
            <i className="bi bi-graph-up me-1" />
            4. VQC Loss Convergence (Day 36/41)
          </button>
        </li>
        <li className="nav-item" role="presentation">
          <button
            type="button"
            className={`nav-link fw-semibold ${activeTab === 'all_trials' ? 'active' : ''}`}
            onClick={() => setActiveTab('all_trials')}
          >
            <i className="bi bi-table me-1" />
            5. Raw Trials Inspector ({filteredTrials.length})
          </button>
        </li>
      </ul>

      {loading && <LoadingSpinner message="Loading verified Day 36–42 trainability artifacts..." />}
      {error && <ErrorState message={error} onRetry={() => window.location.reload()} />}

      {!loading && !error && (
        <>
          {/* TAB 1: Qubit Scaling & Causal Cones */}
          {activeTab === 'qubit_scaling' && (
            <div className="row g-4 mb-4">
              <div className="col-lg-8">
                <PlotlyChart
                  title="Gradient Variance vs. Qubit Count: Active Invariance vs. Structural Dilution"
                  data={qubitScalingChartData}
                  layout={{
                    xaxis: { title: { text: 'Number of Qubits (n)' }, dtick: 2 },
                    yaxis: { title: { text: 'Gradient Variance across Initializations' }, rangemode: 'tozero' },
                    legend: { orientation: 'h', y: -0.2 },
                    margin: { t: 40, b: 80, l: 60, r: 20 },
                  }}
                  height={440}
                />
              </div>

              <div className="col-lg-4">
                <div className="qml-card p-4 h-100 shadow-sm">
                  <h6 className="fw-bold text-dark mb-3">
                    <i className="bi bi-cone me-2 text-primary" />
                    Causal Cone Findings (Day 39)
                  </h6>
                  <p className="small text-muted mb-3">
                    In a shallow circuit (<span className="font-monospace">Depth=2</span>) with local observable <span className="font-monospace">Z(0)</span>, the backward Heisenberg causal cone restricts non-zero derivatives to exactly <strong>8 parameters</strong> across all register widths from 2 to 10 qubits.
                  </p>

                  <div className="table-responsive mb-3">
                    <table className="table table-sm table-bordered text-center small mb-0">
                      <thead className="table-light">
                        <tr>
                          <th>Qubits</th>
                          <th>Total Params</th>
                          <th>Active</th>
                          <th>Structural Zeros</th>
                        </tr>
                      </thead>
                      <tbody>
                        {qubitScaling &&
                          Object.entries(qubitScaling.per_qubit_comparison).map(([q, data]) => (
                            <tr key={q} className={selectedQubit === q ? 'table-primary fw-bold' : ''}>
                              <td>{q}q</td>
                              <td>{data.total_parameters}</td>
                              <td className="text-primary fw-bold">{data.causally_active_parameters}</td>
                              <td className="text-danger">
                                {data.structural_zero_parameters} ({Math.round(data.structural_zero_fraction * 100)}%)
                              </td>
                            </tr>
                          ))}
                      </tbody>
                    </table>
                  </div>

                  <div className="p-3 bg-light rounded border small">
                    <strong>Epistemic Conclusion:</strong> Active parameter variance remains invariant (<span className="font-monospace">Var ≈ 0.0226 ± 0.0011</span>). The apparent decay in full-vector variance is mathematically proven to be a zero-padding dilution artifact (<span className="font-monospace">8 / 3nL</span>), not an exponential barren plateau. For parameter-wise across-initialization variance, <span className="font-monospace">Var_full = Var_active × (8 / 3nL)</span> is an exact mathematical identity (since inactive coordinates have zero variance); for within-vector sample variance, it holds within 4% since the vector mean is approximately zero.
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* TAB 2: Depth & Entanglement Topology */}
          {activeTab === 'depth_entanglement' && (
            <div className="row g-4 mb-4">
              <div className="col-lg-8">
                <PlotlyChart
                  title="Gradient Variance vs. Circuit Depth: Linear vs. Circular CNOT Chains (6 Qubits)"
                  data={depthEntanglementChartData}
                  layout={{
                    xaxis: { title: { text: 'Circuit Depth (Layers)' }, dtick: 1 },
                    yaxis: { title: { text: 'Gradient Variance' }, rangemode: 'tozero' },
                    legend: { orientation: 'h', y: -0.2 },
                    margin: { t: 40, b: 80, l: 60, r: 20 },
                  }}
                  height={440}
                />
              </div>

              <div className="col-lg-4">
                <div className="qml-card p-4 h-100 shadow-sm">
                  <h6 className="fw-bold text-dark mb-3">
                    <i className="bi bi-diagram-3 me-2 text-success" />
                    Matched-Parameter Analysis (Day 40)
                  </h6>
                  <p className="small text-muted mb-3">
                    Fair comparison restricted strictly to parameters active in <em>both</em> architectures on identical 6-qubit registers:
                  </p>

                  <div className="list-group list-group-flush mb-3 small">
                    {depthEntanglement &&
                      Object.entries(depthEntanglement.matched_comparisons_by_depth).map(([d, matched]) => (
                        <div key={d} className="list-group-item px-0 py-2">
                          <div className="d-flex justify-content-between fw-semibold">
                            <span>Depth {d} ({matched.common_active_count} Matched Coordinates)</span>
                            {matched.variance_ratio_linear_to_circular ? (
                              <span className="badge bg-warning-subtle text-dark border">
                                {matched.variance_ratio_linear_to_circular.toFixed(1)}× lower in Circular
                              </span>
                            ) : (
                              <span className="badge bg-light text-muted border">0 Overlap</span>
                            )}
                          </div>
                          <div className="text-muted" style={{ fontSize: '0.78rem' }}>
                            {matched.note ||
                              `Linear: ${matched.linear_matched_metrics?.mean_variance_across_initializations?.toFixed(4)} | Circular: ${matched.circular_matched_metrics?.mean_variance_across_initializations?.toFixed(4)}`}
                          </div>
                        </div>
                      ))}
                  </div>

                  <div className="p-3 bg-light rounded border small">
                    <strong>Circular Parity Suppression:</strong> Circular CNOTs close periodic boundaries, accelerating operator spreading into multi-qubit Pauli terms. At Depth 1, product-state expectation factorization causes artificial norm collapse, which recovers at Depth 2+.
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* TAB 3: Initialization Distributions */}
          {activeTab === 'initialization' && (
            <div className="row g-4 mb-4">
              <div className="col-lg-8">
                <PlotlyChart
                  title="Gradient L2-Norm Distributions across 390 Random Initializations (Uniform U[0, 2π))"
                  data={initializationChartData}
                  layout={{
                    xaxis: { title: { text: 'Circuit Configuration' }, tickangle: -45 },
                    yaxis: { title: { text: 'Gradient L2 Norm ||∇L||₂' }, rangemode: 'tozero' },
                    margin: { t: 40, b: 120, l: 60, r: 20 },
                  }}
                  height={460}
                />
              </div>

              <div className="col-lg-4">
                <div className="qml-card p-4 h-100 shadow-sm">
                  <h6 className="fw-bold text-dark mb-3">
                    <i className="bi bi-shuffle me-2 text-info" />
                    Initialization Statistics
                  </h6>
                  <p className="small text-muted mb-3">
                    Across 390 total random parameter initializations, gradient norms remain strictly non-zero with well-behaved variance distributions:
                  </p>

                  <div className="table-responsive mb-3" style={{ maxHeight: '280px', overflowY: 'auto' }}>
                    <table className="table table-sm table-hover small mb-0">
                      <thead className="table-light sticky-top">
                        <tr>
                          <th>Config</th>
                          <th>Mean ||g||</th>
                          <th>Mean Var</th>
                        </tr>
                      </thead>
                      <tbody>
                        {initializationData?.configurations.map((cfg) => (
                          <tr key={cfg.config_id}>
                            <td className="font-monospace text-truncate" style={{ maxWidth: '140px' }} title={cfg.config_id}>
                              {cfg.config_id}
                            </td>
                            <td>{cfg.mean_l2_norm.toFixed(4)}</td>
                            <td>{cfg.mean_variance.toFixed(4)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  <div className="p-3 bg-light rounded border small">
                    <strong>Parameter-Shift Stability:</strong> Numerical validation confirms zero non-finite gradients (no NaN/Inf) across all 390 evaluations.
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* TAB 4: VQC Loss Convergence */}
          {activeTab === 'vqc_convergence' && (
            <div className="row g-4 mb-4">
              <div className="col-lg-8">
                <PlotlyChart
                  title={`VQC Loss Convergence Trajectories: ${selectedVqcDataset.toUpperCase()} (Adam, lr=0.01)`}
                  data={vqcConvergenceChartData}
                  layout={{
                    xaxis: { title: { text: 'Training Epoch' }, dtick: 5 },
                    yaxis: { title: { text: 'Loss Value' }, rangemode: 'tozero' },
                    legend: { orientation: 'h', y: -0.2 },
                    margin: { t: 40, b: 80, l: 60, r: 20 },
                  }}
                  height={440}
                />
              </div>

              <div className="col-lg-4">
                <div className="qml-card p-4 h-100 shadow-sm">
                  <h6 className="fw-bold text-dark mb-3">
                    <i className="bi bi-sliders me-2 text-purple" />
                    Convergence Controls
                  </h6>

                  <div className="mb-3">
                    <label className="form-label small fw-semibold text-secondary">Dataset</label>
                    <div className="btn-group w-100 btn-group-sm">
                      <button
                        type="button"
                        className={`btn ${selectedVqcDataset === 'breast_cancer' ? 'btn-primary' : 'btn-outline-secondary'}`}
                        onClick={() => setSelectedVqcDataset('breast_cancer')}
                      >
                        Breast Cancer (4 Qubits)
                      </button>
                      <button
                        type="button"
                        className={`btn ${selectedVqcDataset === 'wine' ? 'btn-primary' : 'btn-outline-secondary'}`}
                        onClick={() => setSelectedVqcDataset('wine')}
                      >
                        Wine (3 Qubits)
                      </button>
                    </div>
                  </div>

                  <div className="mb-4">
                    <label className="form-label small fw-semibold text-secondary">Seed Filter</label>
                    <select
                      aria-label="Filter by Seed"
                      className="form-select form-select-sm"
                      value={selectedVqcSeed}
                      onChange={(e) => setSelectedVqcSeed(e.target.value)}
                    >
                      <option value="all">All Seeds (42, 101, 202)</option>
                      <option value="42">Seed 42</option>
                      <option value="101">Seed 101</option>
                      <option value="202">Seed 202</option>
                    </select>
                  </div>

                  <div className="p-3 bg-light rounded border small">
                    <div className="fw-semibold text-dark mb-1">Architecture Summary:</div>
                    <ul className="list-unstyled mb-0 text-muted" style={{ fontSize: '0.82rem' }}>
                      <li>• <strong>Optimizer:</strong> Adam (lr=0.01, batch_size=16)</li>
                      <li>• <strong>Epochs:</strong> 30 full training epochs</li>
                      <li>• <strong>Encoding:</strong> Angle encoding (RX+RY+RZ)</li>
                      <li>• <strong>Loss:</strong> Cross-entropy Softmax margin</li>
                    </ul>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* TAB 5: Raw Trials Inspector */}
          {activeTab === 'all_trials' && (
            <div className="qml-card shadow-sm mb-4">
              <div className="qml-card-header d-flex justify-content-between align-items-center">
                <h6 className="fw-bold text-dark mb-0">
                  <i className="bi bi-database me-2 text-primary" />
                  Individual Gradient Trials ({filteredTrials.length} matching)
                </h6>
                <span className="small text-muted font-monospace">
                  Displaying first 100 trials of {filteredTrials.length}
                </span>
              </div>

              {filteredTrials.length === 0 ? (
                <div className="p-4">
                  <EmptyState
                    icon="bi-funnel"
                    title="No Matching Trials"
                    description="No gradient trials match the current qubit, depth, and entanglement filters. Try resetting the filters."
                  />
                </div>
              ) : (
                <div className="table-responsive" style={{ maxHeight: '480px', overflowY: 'auto' }}>
                  <table className="table table-sm table-hover align-middle small mb-0">
                    <thead className="table-light sticky-top">
                      <tr>
                        <th className="ps-3">TRIAL ID</th>
                        <th>QUBITS</th>
                        <th>DEPTH</th>
                        <th>TOPOLOGY</th>
                        <th>ACTIVE / TOTAL</th>
                        <th>L2 NORM</th>
                        <th>VARIANCE</th>
                        <th>ACTIVE VAR</th>
                        <th>NEAR-ZERO %</th>
                      </tr>
                    </thead>
                    <tbody>
                      {filteredTrials.slice(0, 100).map((t) => (
                        <tr key={t.experiment_id}>
                          <td className="ps-3 font-monospace text-truncate" style={{ maxWidth: '200px' }} title={t.experiment_id}>
                            {t.experiment_id}
                          </td>
                          <td>{t.n_qubits}q</td>
                          <td>d{t.depth}</td>
                          <td>
                            <span className={`badge ${t.entanglement === 'linear' ? 'bg-primary-subtle text-primary' : 'bg-success-subtle text-success'} border`}>
                              {t.entanglement}
                            </span>
                          </td>
                          <td>
                            <span className="text-primary fw-semibold">{t.causally_active_count ?? '—'}</span> / {t.n_parameters}
                          </td>
                          <td className="font-monospace">{t.gradient_l2_norm.toFixed(4)}</td>
                          <td className="font-monospace">{t.gradient_variance.toFixed(5)}</td>
                          <td className="font-monospace text-primary fw-semibold">
                            {t.active_variance !== null && t.active_variance !== undefined ? t.active_variance.toFixed(5) : '—'}
                          </td>
                          <td className="text-muted">
                            {(t.near_zero_fraction * 100).toFixed(1)}%
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}

          {/* Research Campaign Summary Cards */}
          <div className="row g-3">
            {groups.map((g) => (
              <div key={g.group_id} className="col-md-6 col-lg-3">
                <div className="qml-card p-3 h-100 shadow-sm border-top border-3 border-primary">
                  <div className="d-flex justify-content-between align-items-start mb-2">
                    <span className="badge bg-primary-subtle text-primary border">{g.milestone}</span>
                    <span className="small text-muted font-monospace">{g.trials_count} Trials</span>
                  </div>
                  <h6 className="fw-bold text-dark mb-1">{g.title}</h6>
                  <p className="text-muted small mb-2 text-truncate-2" style={{ minHeight: '38px' }}>
                    {g.description}
                  </p>
                  <div className="small text-secondary font-monospace" style={{ fontSize: '0.75rem' }}>
                    Path: {g.artifact_path}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  );
};
