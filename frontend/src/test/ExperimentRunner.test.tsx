// =============================================================================
// QML Benchmark Studio — Experiment Runner Component Tests
// =============================================================================

import React from 'react';
import { describe, expect, it, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, waitFor, act } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { AppProvider } from '../context/AppContext';
import { ExperimentRunner } from '../pages/ExperimentRunner';
import { experimentService } from '../services/experimentService';
import { healthService } from '../services/healthService';
import type {
  ExperimentDetailResponse,
  ExperimentEventItemResponse,
  ExperimentHistoryResponse,
} from '../types/history';
import type { ExperimentStatusResponse } from '../types/experiment';

const mockHistory: ExperimentHistoryResponse = {
  items: [
    {
      experiment_id: 'exp-running-1234',
      experiment_name: 'Live VQC Optimization Run',
      dataset_id: 'breast_cancer',
      comparison_mode: 'matched_reduced',
      status: 'running',
      progress_percentage: 45.0,
      models_completed: 2,
      models_total: 5,
      submitted_at: '2026-11-30T10:00:00Z',
      config_fingerprint: 'abcdef1234567890',
      models: ['dummy', 'svm', 'vqc'],
    },
    {
      experiment_id: 'exp-completed-5678',
      experiment_name: 'Finished Classical Benchmark',
      dataset_id: 'wine',
      comparison_mode: 'quantum_limited',
      status: 'completed',
      progress_percentage: 100.0,
      models_completed: 5,
      models_total: 5,
      submitted_at: '2026-11-30T09:00:00Z',
      completed_at: '2026-11-30T09:02:15Z',
      total_execution_time: 135.2,
      config_fingerprint: '1234567890abcdef',
      models: ['dummy', 'svm', 'random_forest'],
    },
    {
      experiment_id: 'exp-failed-9999',
      experiment_name: 'Failed QKSVM Run',
      dataset_id: 'breast_cancer',
      comparison_mode: 'best_practical',
      status: 'failed',
      progress_percentage: 20.0,
      models_completed: 1,
      models_total: 5,
      submitted_at: '2026-11-30T08:00:00Z',
      config_fingerprint: 'fedcba0987654321',
      models: ['qksvm'],
    },
  ],
  total: 3,
  page: 1,
  page_size: 10,
  total_pages: 1,
};

const mockRunningDetail: ExperimentDetailResponse = {
  experiment_id: 'exp-running-1234',
  experiment_name: 'Live VQC Optimization Run',
  dataset_id: 'breast_cancer',
  comparison_mode: 'matched_reduced',
  status: 'running',
  progress_percentage: 45.0,
  current_stage: 'training',
  current_model: 'vqc',
  current_seed: 42,
  models_completed: 2,
  models_total: 5,
  submitted_at: '2026-11-30T10:00:00Z',
  started_at: '2026-11-30T10:00:02Z',
  config_snapshot: { comparison_mode: 'matched_reduced', classical_models: [], quantum_models: [] },
  config_fingerprint: 'abcdef1234567890abcdef1234567890abcdef1234567890abcdef1234567890',
  dataset_metadata: { sample_count: 569, feature_count: 30 },
  environment_provenance: { python: '3.13.1', pennylane: '0.45.1', scikit_learn: '1.9.1' },
  random_seeds: [42, 101, 202, 303, 404],
  message: 'Evaluating VQC on seed 42 (Epoch 12/50)',
};

const mockCompletedDetail: ExperimentDetailResponse = {
  experiment_id: 'exp-completed-5678',
  experiment_name: 'Finished Classical Benchmark',
  dataset_id: 'wine',
  comparison_mode: 'quantum_limited',
  status: 'completed',
  progress_percentage: 100.0,
  current_stage: 'completed',
  current_model: 'random_forest',
  current_seed: 404,
  models_completed: 5,
  models_total: 5,
  submitted_at: '2026-11-30T09:00:00Z',
  started_at: '2026-11-30T09:00:01Z',
  completed_at: '2026-11-30T09:02:15Z',
  total_execution_time: 135.2,
  config_snapshot: { comparison_mode: 'quantum_limited' },
  config_fingerprint: '1234567890abcdef1234567890abcdef1234567890abcdef1234567890abcdef',
  dataset_metadata: { sample_count: 178, feature_count: 13 },
  environment_provenance: { python: '3.13.1', pennylane: '0.45.1' },
  random_seeds: [42, 101, 202, 303, 404],
  message: 'Experiment completed successfully.',
};

const mockFailedDetail: ExperimentDetailResponse = {
  experiment_id: 'exp-failed-9999',
  experiment_name: 'Failed QKSVM Run',
  dataset_id: 'breast_cancer',
  comparison_mode: 'best_practical',
  status: 'failed',
  progress_percentage: 20.0,
  current_stage: 'failed',
  models_completed: 1,
  models_total: 5,
  submitted_at: '2026-11-30T08:00:00Z',
  config_snapshot: { comparison_mode: 'best_practical' },
  config_fingerprint: 'fedcba0987654321fedcba0987654321fedcba0987654321fedcba0987654321',
  error_code: 'OOM_KERNEL_MATRIX',
  message: 'Gram matrix computation exceeded memory bounds.',
  error_details: {
    error_code: 'OOM_KERNEL_MATRIX',
    error_message: 'Gram matrix computation exceeded memory bounds.',
    stage: 'quantum_kernel',
    model_identifier: 'qksvm',
    exception_type: 'MemoryError',
    timestamp: '2026-11-30T08:01:00Z',
    has_partial_results: false,
    details: { sample_cap: 500, available_ram_mb: 128 },
  },
};

const mockEvents: ExperimentEventItemResponse[] = [
  {
    event_id: 'ev-1',
    experiment_id: 'exp-running-1234',
    event_type: 'submission',
    stage: 'pending',
    message: 'Experiment accepted and queued.',
    timestamp: '2026-11-30T10:00:00Z',
  },
  {
    event_id: 'ev-2',
    experiment_id: 'exp-running-1234',
    event_type: 'status_change',
    stage: 'running',
    message: 'Worker picked up execution.',
    timestamp: '2026-11-30T10:00:02Z',
  },
];

describe('ExperimentRunner Component', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.useRealTimers();

    vi.spyOn(healthService, 'checkHealth').mockResolvedValue({
      status: 'healthy',
      app_name: 'QML Benchmark Studio API',
      version: '1.0.0',
      python_version: '3.13.1',
      environment: 'development',
      capabilities: {},
      timestamp: '2026-11-30T00:00:00Z',
    });

    vi.spyOn(experimentService, 'getHistory').mockResolvedValue(mockHistory);
    vi.spyOn(experimentService, 'getDetail').mockImplementation((id: string) => {
      if (id === 'exp-completed-5678') return Promise.resolve(mockCompletedDetail);
      if (id === 'exp-failed-9999') return Promise.resolve(mockFailedDetail);
      return Promise.resolve(mockRunningDetail);
    });
    vi.spyOn(experimentService, 'getEvents').mockResolvedValue(mockEvents);
    vi.spyOn(experimentService, 'getStatus').mockImplementation((id: string) => {
      return Promise.resolve({
        experiment_id: id,
        current_status: 'running',
        progress_percentage: 55.0,
        current_stage: 'training',
        current_model: 'vqc',
        models_completed: 2,
        models_total: 5,
        message: 'Evaluating VQC on seed 42',
      } as ExperimentStatusResponse);
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders history list with experiment items and status badges', async () => {
    render(
      <AppProvider>
        <MemoryRouter initialEntries={['/experiments/runner']}>
          <ExperimentRunner />
        </MemoryRouter>
      </AppProvider>
    );

    expect(screen.getByText('Experiment Runner')).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByText('Live VQC Optimization Run')).toBeInTheDocument();
      expect(screen.getByText('Finished Classical Benchmark')).toBeInTheDocument();
      expect(screen.getByText('Failed QKSVM Run')).toBeInTheDocument();
    });
  });

  it('filters experiment history by status tab', async () => {
    render(
      <AppProvider>
        <MemoryRouter initialEntries={['/experiments/runner']}>
          <ExperimentRunner />
        </MemoryRouter>
      </AppProvider>
    );

    await waitFor(() => {
      expect(screen.getByText('Live VQC Optimization Run')).toBeInTheDocument();
    });

    const runningFilterBtn = screen.getByRole('button', { name: /^Running$/i });
    fireEvent.click(runningFilterBtn);

    expect(experimentService.getHistory).toHaveBeenCalledWith(
      expect.objectContaining({ status: 'running' })
    );
  });

  it('renders detailed telemetry for selected running experiment', async () => {
    render(
      <AppProvider>
        <MemoryRouter initialEntries={['/experiments/runner?id=exp-running-1234']}>
          <ExperimentRunner />
        </MemoryRouter>
      </AppProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId('experiment-detail-panel')).toBeInTheDocument();
      expect(screen.getByText('Evaluating VQC on seed 42 (Epoch 12/50)')).toBeInTheDocument();
      expect(screen.getByText('45.0%')).toBeInTheDocument();
      expect(screen.getByText('2 / 5')).toBeInTheDocument();
    });
  });

  it('renders cancel experiment button and executes cooperative cancellation', async () => {
    vi.spyOn(experimentService, 'cancelExperiment').mockResolvedValue({
      experiment_id: 'exp-running-1234',
      status: 'cancelling',
      cancellation_requested: true,
      message: 'Cooperative cancellation requested.',
      timestamp: '2026-11-30T10:00:10Z',
    });

    render(
      <AppProvider>
        <MemoryRouter initialEntries={['/experiments/runner?id=exp-running-1234']}>
          <ExperimentRunner />
        </MemoryRouter>
      </AppProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId('cancel-experiment-btn')).toBeInTheDocument();
    });

    // Open confirmation box
    fireEvent.click(screen.getByTestId('cancel-experiment-btn'));
    expect(screen.getByText('Confirm Experiment Cancellation')).toBeInTheDocument();

    // Confirm cancellation
    fireEvent.click(screen.getByRole('button', { name: 'Confirm Cancellation' }));

    await waitFor(() => {
      expect(experimentService.cancelExperiment).toHaveBeenCalledWith(
        'exp-running-1234',
        expect.any(String)
      );
      expect(screen.getByText(/Cancellation Request Acknowledged/i)).toBeInTheDocument();
    });
  });

  it('renders completed experiment with View Performance Results button', async () => {
    render(
      <AppProvider>
        <MemoryRouter initialEntries={['/experiments/runner?id=exp-completed-5678']}>
          <ExperimentRunner />
        </MemoryRouter>
      </AppProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId('view-results-btn')).toBeInTheDocument();
      expect(screen.getByText(/View Performance Results/i)).toBeInTheDocument();
      expect(screen.queryByTestId('cancel-experiment-btn')).not.toBeInTheDocument();
    });
  });

  it('renders structured error diagnostics for failed experiment', async () => {
    render(
      <AppProvider>
        <MemoryRouter initialEntries={['/experiments/runner?id=exp-failed-9999']}>
          <ExperimentRunner />
        </MemoryRouter>
      </AppProvider>
    );

    await waitFor(() => {
      expect(screen.getByText(/Structured Error Diagnostics \(OOM_KERNEL_MATRIX\)/i)).toBeInTheDocument();
      expect(screen.getAllByText(/Gram matrix computation exceeded memory bounds/i).length).toBeGreaterThanOrEqual(1);
      expect(screen.getByText(/Exception: MemoryError/i)).toBeInTheDocument();
    });
  });

  it('renders chronological execution events table', async () => {
    render(
      <AppProvider>
        <MemoryRouter initialEntries={['/experiments/runner?id=exp-running-1234']}>
          <ExperimentRunner />
        </MemoryRouter>
      </AppProvider>
    );

    await waitFor(() => {
      expect(screen.getByText(/Execution Events & Lifecycle Log \(2\)/i)).toBeInTheDocument();
      expect(screen.getByText('Experiment accepted and queued.')).toBeInTheDocument();
      expect(screen.getByText('Worker picked up execution.')).toBeInTheDocument();
    });
  });

  it('toggles collapsible configuration snapshot and provenance', async () => {
    render(
      <AppProvider>
        <MemoryRouter initialEntries={['/experiments/runner?id=exp-running-1234']}>
          <ExperimentRunner />
        </MemoryRouter>
      </AppProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId('snapshot-toggle-header')).toBeInTheDocument();
    });

    // Expand snapshot
    fireEvent.click(screen.getByTestId('snapshot-toggle-header'));

    await waitFor(() => {
      expect(screen.getByText(/Runtime Environment Provenance/i)).toBeInTheDocument();
      expect(screen.getByText(/python: 3.13.1/i)).toBeInTheDocument();
      expect(screen.getByText(/pennylane: 0.45.1/i)).toBeInTheDocument();
    });
  });
});
