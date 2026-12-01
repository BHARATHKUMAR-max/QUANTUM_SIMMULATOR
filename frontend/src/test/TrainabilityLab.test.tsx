// =============================================================================
// QML Benchmark Studio — Trainability Lab Component Unit Tests
// =============================================================================

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, waitFor, fireEvent } from '@testing-library/react';
import React from 'react';
import { MemoryRouter } from 'react-router-dom';
import { TrainabilityLab } from '../pages/TrainabilityLab';
import { trainabilityService } from '../services/trainabilityService';
import { AppProvider } from '../context/AppContext';
import { healthService } from '../services/healthService';
import type {
  DepthEntanglementResponse,
  GradientTrialsResponse,
  InitializationAnalysisResponse,
  QubitScalingResponse,
  TrainabilityExperimentsResponse,
  VQCConvergenceResponse,
} from '../types/trainability';

// Mock PlotlyChart to avoid full Canvas/WebGL rendering in Vitest
vi.mock('../components/visualization/PlotlyChart', () => ({
  PlotlyChart: ({ title, data, empty }: any) => (
    <div data-testid="mock-plotly-chart">
      <div data-testid="chart-title">{title}</div>
      <div data-testid="chart-traces-count">{data ? data.length : 0}</div>
      {empty && <div data-testid="chart-empty">Empty</div>}
    </div>
  ),
}));

const mockExperiments: TrainabilityExperimentsResponse = {
  total_groups: 4,
  total_trials: 396,
  total_unique_trials: 396,
  groups: [
    {
      group_id: 'qubit_scaling',
      title: 'Qubit Scaling Campaign (Width Scaling)',
      description: 'Systematic investigation of gradient scaling across 2-10 qubits.',
      milestone: 'Day 39',
      trials_count: 150,
      qubit_counts: [2, 4, 6, 8, 10],
      circuit_depths: [2],
      entanglement_types: ['linear'],
      initialization_methods: ['uniform U(0, 2*pi)'],
      objective: 'track_a_cost = (1 - expval_PauliZ_0) / 2',
      observable: 'qml.expval(qml.PauliZ(0))',
      artifact_path: 'reports/trainability/qubit_scaling',
      created_date: '2026-11-29',
    },
    {
      group_id: 'depth_entanglement',
      title: 'Depth & Entanglement Topology Campaign',
      description: 'Comparison of Linear vs Circular entangling chains across circuit depths 1-4.',
      milestone: 'Day 40',
      trials_count: 240,
      qubit_counts: [6],
      circuit_depths: [1, 2, 3, 4],
      entanglement_types: ['linear', 'circular'],
      initialization_methods: ['uniform U(0, 2*pi)'],
      objective: 'track_a_cost = (1 - expval_PauliZ_0) / 2',
      observable: 'qml.expval(qml.PauliZ(0))',
      artifact_path: 'reports/trainability/depth_entanglement',
      created_date: '2026-11-29',
    },
  ],
};

const mockQubitScaling: QubitScalingResponse = {
  audit_metadata: { task: 'Day 39 Scientific Validation Audit' },
  per_qubit_comparison: {
    '2': {
      n_qubits: 2,
      total_parameters: 12,
      causally_active_parameters: 8,
      structural_zero_parameters: 4,
      structural_zero_fraction: 0.333,
      full_gradient_metrics: {
        mean_l2_norm: 0.436,
        std_l2_norm: 0.108,
        mean_absolute_gradient: 0.079,
        std_absolute_gradient: 0.018,
        mean_within_vector_variance: 0.0156,
        std_within_vector_variance: 0.0073,
        mean_near_zero_fraction: 0.338,
        mean_variance_across_initializations: 0.0169,
      },
      causally_active_metrics: {
        mean_l2_norm: 0.436,
        std_l2_norm: 0.108,
        mean_absolute_gradient: 0.119,
        std_absolute_gradient: 0.027,
        mean_within_vector_variance: 0.0225,
        std_within_vector_variance: 0.0108,
        mean_near_zero_fraction: 0.008,
        mean_variance_across_initializations: 0.0254,
      },
    },
    '4': {
      n_qubits: 4,
      total_parameters: 24,
      causally_active_parameters: 8,
      structural_zero_parameters: 16,
      structural_zero_fraction: 0.667,
      full_gradient_metrics: {
        mean_l2_norm: 0.440,
        std_l2_norm: 0.127,
        mean_absolute_gradient: 0.038,
        std_absolute_gradient: 0.011,
        mean_within_vector_variance: 0.0083,
        std_within_vector_variance: 0.0047,
        mean_near_zero_fraction: 0.669,
        mean_variance_across_initializations: 0.0091,
      },
      causally_active_metrics: {
        mean_l2_norm: 0.440,
        std_l2_norm: 0.127,
        mean_absolute_gradient: 0.116,
        std_absolute_gradient: 0.034,
        mean_within_vector_variance: 0.0224,
        std_within_vector_variance: 0.0125,
        mean_near_zero_fraction: 0.012,
        mean_variance_across_initializations: 0.0248,
      },
    },
  },
};

const mockDepthEntanglement: DepthEntanglementResponse = {
  audit_metadata: { task: 'Day 40 Scientific Validation Audit' },
  matched_comparisons_by_depth: {
    '1': {
      depth: 1,
      total_parameters: 18,
      linear_active_count: 2,
      circular_active_count: 10,
      common_active_count: 0,
      note: 'Zero overlap at Depth 1',
    },
    '2': {
      depth: 2,
      total_parameters: 36,
      linear_active_count: 8,
      circular_active_count: 28,
      common_active_count: 6,
      linear_matched_metrics: { mean_variance_across_initializations: 0.0261 },
      circular_matched_metrics: { mean_variance_across_initializations: 0.0036 },
      variance_ratio_linear_to_circular: 7.19,
    },
  },
  configurations: {
    linear_depth_1: { mean_variance_across_initializations: 0.0109 },
    linear_depth_2: { mean_variance_across_initializations: 0.0068 },
    circular_depth_1: { mean_variance_across_initializations: 0.0002 },
    circular_depth_2: { mean_variance_across_initializations: 0.0028 },
  },
};

const mockInitializations: InitializationAnalysisResponse = {
  total_configurations: 2,
  total_initializations: 60,
  configurations: [
    {
      config_id: '2q_d2_linear',
      n_qubits: 2,
      depth: 2,
      entanglement: 'linear',
      n_trials: 30,
      l2_norm_values: [0.43, 0.45, 0.41],
      variance_values: [0.015, 0.016, 0.014],
      active_variance_values: [0.022, 0.023, 0.021],
      mean_abs_values: [0.078, 0.081, 0.076],
      mean_l2_norm: 0.436,
      std_l2_norm: 0.108,
      mean_variance: 0.0156,
      std_variance: 0.0073,
      mean_active_variance: 0.0225,
      std_active_variance: 0.0108,
    },
  ],
};

const mockVqcConvergence: VQCConvergenceResponse = {
  total_runs: 2,
  datasets: ['breast_cancer', 'wine'],
  runs: [
    {
      run_id: 'bc_run_1',
      dataset_name: 'breast_cancer',
      seed: 42,
      n_qubits: 4,
      circuit_depth: 1,
      entanglement: 'linear',
      optimizer: 'adam',
      learning_rate: 0.01,
      epochs: 30,
      batch_size: 16,
      train_loss_history: [0.69, 0.65, 0.58, 0.45],
      val_loss_history: [0.70, 0.66, 0.60, 0.48],
      best_epoch: 4,
      converged: true,
      training_duration_s: 1.25,
      final_train_loss: 0.45,
      final_val_loss: 0.48,
    },
  ],
};

const mockTrials: GradientTrialsResponse = {
  total_matching: 2,
  trials: [
    {
      experiment_id: 'trial-1',
      configuration_id: '2q_d2_linear',
      n_qubits: 2,
      depth: 2,
      entanglement: 'linear',
      initialization_index: 0,
      initialization_seed: 536987300,
      n_parameters: 12,
      causally_active_count: 8,
      structural_zero_count: 4,
      structural_zero_fraction: 0.333,
      gradient_l2_norm: 0.595,
      gradient_mean: 0.03,
      gradient_mean_abs: 0.099,
      gradient_variance: 0.028,
      gradient_std: 0.169,
      near_zero_fraction: 0.333,
      active_l2_norm: 0.595,
      active_mean_abs: 0.148,
      active_variance: 0.042,
      active_near_zero_fraction: 0.222,
      objective: 'track_a_cost',
      observable: 'qml.expval(qml.PauliZ(0))',
      initialization_distribution: 'uniform U(0, 2*pi)',
      calculation_duration_s: 0.009,
    },
  ],
};

describe('TrainabilityLab Component', () => {
  beforeEach(() => {
    vi.clearAllMocks();

    vi.spyOn(healthService, 'checkHealth').mockResolvedValue({
      status: 'healthy',
      app_name: 'QML Benchmark Studio API',
      version: '1.0.0',
      python_version: '3.13.1',
      environment: 'development',
      capabilities: {},
      timestamp: '2026-11-30T00:00:00Z',
    });

    vi.spyOn(trainabilityService, 'getExperiments').mockResolvedValue(mockExperiments);
    vi.spyOn(trainabilityService, 'getQubitScaling').mockResolvedValue(mockQubitScaling);
    vi.spyOn(trainabilityService, 'getDepthEntanglement').mockResolvedValue(mockDepthEntanglement);
    vi.spyOn(trainabilityService, 'getInitializationAnalysis').mockResolvedValue(mockInitializations);
    vi.spyOn(trainabilityService, 'getVQCConvergence').mockResolvedValue(mockVqcConvergence);
    vi.spyOn(trainabilityService, 'getGradientTrials').mockResolvedValue(mockTrials);
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders page header, scientific disclaimer, and filter toolbar', async () => {
    render(
      <AppProvider>
        <MemoryRouter>
          <TrainabilityLab />
        </MemoryRouter>
      </AppProvider>
    );

    expect(screen.getByText('Trainability Lab')).toBeInTheDocument();
    expect(screen.getByTestId('scientific-disclaimer')).toBeInTheDocument();
    expect(screen.getByText(/Small Gradients vs. Barren Plateaus/i)).toBeInTheDocument();
    expect(screen.getByText(/Structural Zero Distinction/i)).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText(/Qubit Scaling Campaign/i)).toBeInTheDocument();
    });
  });

  it('renders Qubit Scaling tab with active causal-cone invariance vs structural dilution', async () => {
    render(
      <AppProvider>
        <MemoryRouter>
          <TrainabilityLab />
        </MemoryRouter>
      </AppProvider>
    );

    await waitFor(() => {
      expect(screen.getByText(/Active Invariance vs. Structural Dilution/i)).toBeInTheDocument();
      expect(screen.getByText(/Causal Cone Findings \(Day 39\)/i)).toBeInTheDocument();
      // Should show 8 active parameters
      expect(screen.getAllByText('8').length).toBeGreaterThanOrEqual(1);
    });
  });

  it('switches to Depth & Entanglement tab and renders matched parameter comparison', async () => {
    render(
      <AppProvider>
        <MemoryRouter>
          <TrainabilityLab />
        </MemoryRouter>
      </AppProvider>
    );

    await waitFor(() => {
      expect(screen.getByText(/2. Depth & Entanglement/i)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByText(/2. Depth & Entanglement/i));

    await waitFor(() => {
      expect(screen.getByText(/Linear vs. Circular CNOT Chains/i)).toBeInTheDocument();
      expect(screen.getByText(/lower in Circular/i)).toBeInTheDocument();
    });
  });

  it('switches to Initialization Distributions tab and displays norm distributions', async () => {
    render(
      <AppProvider>
        <MemoryRouter>
          <TrainabilityLab />
        </MemoryRouter>
      </AppProvider>
    );

    await waitFor(() => {
      expect(screen.getByText(/3. Initialization Distributions/i)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByText(/3. Initialization Distributions/i));

    await waitFor(() => {
      expect(screen.getByText(/Gradient L2-Norm Distributions across 390 Random Initializations/i)).toBeInTheDocument();
      expect(screen.getByText('2q_d2_linear')).toBeInTheDocument();
    });
  });

  it('switches to VQC Loss Convergence tab and allows dataset selection', async () => {
    render(
      <AppProvider>
        <MemoryRouter>
          <TrainabilityLab />
        </MemoryRouter>
      </AppProvider>
    );

    await waitFor(() => {
      expect(screen.getByText(/4. VQC Loss Convergence/i)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByText(/4. VQC Loss Convergence/i));

    await waitFor(() => {
      expect(screen.getByText(/VQC Loss Convergence Trajectories: BREAST_CANCER/i)).toBeInTheDocument();
      expect(screen.getByText(/Convergence Controls/i)).toBeInTheDocument();
    });
  });

  it('switches to Raw Trials Inspector tab and filters by qubit count', async () => {
    render(
      <AppProvider>
        <MemoryRouter>
          <TrainabilityLab />
        </MemoryRouter>
      </AppProvider>
    );

    await waitFor(() => {
      expect(screen.getByText(/5. Raw Trials Inspector/i)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByText(/5. Raw Trials Inspector/i));

    await waitFor(() => {
      expect(screen.getByText('trial-1')).toBeInTheDocument();
    });

    // Change qubit filter to 4
    const qubitSelect = screen.getByLabelText(/Filter by Qubits/i);
    fireEvent.change(qubitSelect, { target: { value: '4' } });

    await waitFor(() => {
      expect(screen.getByText(/No Matching Trials/i)).toBeInTheDocument();
    });

    // Reset filters
    fireEvent.click(screen.getByRole('button', { name: /Reset/i }));
    await waitFor(() => {
      expect(screen.getByText('trial-1')).toBeInTheDocument();
    });
  });

  it('handles API error state gracefully', async () => {
    vi.spyOn(trainabilityService, 'getExperiments').mockRejectedValue(new Error('Network error loading trainability'));

    render(
      <AppProvider>
        <MemoryRouter>
          <TrainabilityLab />
        </MemoryRouter>
      </AppProvider>
    );

    await waitFor(() => {
      expect(screen.getByText(/Network error loading trainability/i)).toBeInTheDocument();
    });
  });
});
