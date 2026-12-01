// =============================================================================
// QML Benchmark Studio — Performance Comparison Page Component Tests
// =============================================================================

import React from 'react';
import { describe, expect, it, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, waitFor, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { AppProvider } from '../context/AppContext';
import { PerformanceComparison } from '../pages/PerformanceComparison';
import { experimentService } from '../services/experimentService';
import { resultService } from '../services/resultService';
import { healthService } from '../services/healthService';
import type {
  ExperimentAggregateItemResponse,
  ExperimentDetailResponse,
  ExperimentHistoryResponse,
  ExperimentRunItemResponse,
} from '../types/history';
import type {
  ConfusionMatrixResponse,
  ExperimentResultResponse,
} from '../types/results';

const mockCompletedHistory: ExperimentHistoryResponse = {
  items: [
    {
      experiment_id: 'exp-comp-1111',
      experiment_name: 'Fair Matched Benchmark 5-Seed',
      dataset_id: 'breast_cancer',
      comparison_mode: 'matched_reduced',
      status: 'completed',
      progress_percentage: 100.0,
      models_completed: 10,
      models_total: 10,
      submitted_at: '2026-11-30T10:00:00Z',
      config_fingerprint: 'aaaabbbbccccdddd',
      models: ['dummy', 'svm', 'vqc', 'qksvm'],
    },
  ],
  total: 1,
  page: 1,
  page_size: 10,
  total_pages: 1,
};

const mockDetail: ExperimentDetailResponse = {
  experiment_id: 'exp-comp-1111',
  experiment_name: 'Fair Matched Benchmark 5-Seed',
  dataset_id: 'breast_cancer',
  comparison_mode: 'matched_reduced',
  status: 'completed',
  progress_percentage: 100.0,
  models_completed: 10,
  models_total: 10,
  submitted_at: '2026-11-30T10:00:00Z',
  started_at: '2026-11-30T10:00:02Z',
  completed_at: '2026-11-30T10:05:00Z',
  total_execution_time: 298.5,
  config_snapshot: { comparison_mode: 'matched_reduced' },
  config_fingerprint: 'aaaabbbbccccddddaaaabbbbccccddddaaaabbbbccccddddaaaabbbbccccdddd',
  dataset_fingerprint: 'datafingerprint1234567890datafingerprint1234567890datafingerprint12',
  dataset_metadata: { sample_count: 569, feature_count: 30 },
  environment_provenance: { python: '3.13.1', pennylane: '0.45.1', scikit_learn: '1.9.1' },
  random_seeds: [42, 101, 202, 303, 404],
};

const mockResult: ExperimentResultResponse = {
  experiment_id: 'exp-comp-1111',
  experiment_name: 'Fair Matched Benchmark 5-Seed',
  dataset_id: 'breast_cancer',
  status: 'completed',
  models: ['dummy', 'svm', 'vqc', 'qksvm'],
  model_results: {
    dummy: {
      model_name: 'dummy',
      model_family: 'classical',
      n_runs: 5,
      aggregates: {
        accuracy: { mean: 0.627, std: 0.012, min: 0.61, max: 0.64 },
        balanced_accuracy: { mean: 0.500, std: 0.000 },
        f1_macro: { mean: 0.385, std: 0.009 },
        f1_weighted: { mean: 0.483, std: 0.010 },
        precision_macro: { mean: 0.314, std: 0.006 },
        recall_macro: { mean: 0.500, std: 0.000 },
        train_time_seconds: { mean: 0.001, std: 0.0002 },
        inference_time_seconds: { mean: 0.0004, std: 0.0001 },
        preprocessing_time_seconds: { mean: 0.015, std: 0.002 },
        total_time_seconds: { mean: 0.016, std: 0.002 },
      },
    },
    svm: {
      model_name: 'svm',
      model_family: 'classical',
      n_runs: 5,
      aggregates: {
        accuracy: { mean: 0.947, std: 0.015, min: 0.93, max: 0.96 },
        balanced_accuracy: { mean: 0.938, std: 0.018 },
        f1_macro: { mean: 0.942, std: 0.016 },
        f1_weighted: { mean: 0.947, std: 0.015 },
        precision_macro: { mean: 0.949, std: 0.014 },
        recall_macro: { mean: 0.938, std: 0.018 },
        roc_auc: { mean: 0.982, std: 0.008 },
        train_time_seconds: { mean: 0.025, std: 0.004 },
        inference_time_seconds: { mean: 0.003, std: 0.0005 },
        preprocessing_time_seconds: { mean: 0.015, std: 0.002 },
        total_time_seconds: { mean: 0.043, std: 0.005 },
      },
    },
    vqc: {
      model_name: 'vqc',
      model_family: 'quantum',
      n_runs: 5,
      aggregates: {
        accuracy: { mean: 0.895, std: 0.021, min: 0.87, max: 0.92 },
        balanced_accuracy: { mean: 0.884, std: 0.024 },
        f1_macro: { mean: 0.887, std: 0.022 },
        f1_weighted: { mean: 0.895, std: 0.021 },
        precision_macro: { mean: 0.892, std: 0.020 },
        recall_macro: { mean: 0.884, std: 0.024 },
        roc_auc: { mean: 0.941, std: 0.015 },
        train_time_seconds: { mean: 4.821, std: 0.350 },
        inference_time_seconds: { mean: 0.125, std: 0.015 },
        preprocessing_time_seconds: { mean: 0.018, std: 0.003 },
        total_time_seconds: { mean: 4.964, std: 0.360 },
      },
    },
    qksvm: {
      model_name: 'qksvm',
      model_family: 'quantum',
      n_runs: 5,
      aggregates: {
        accuracy: { mean: 0.912, std: 0.018, min: 0.89, max: 0.93 },
        balanced_accuracy: { mean: 0.905, std: 0.020 },
        f1_macro: { mean: 0.908, std: 0.019 },
        f1_weighted: { mean: 0.912, std: 0.018 },
        precision_macro: { mean: 0.915, std: 0.017 },
        recall_macro: { mean: 0.905, std: 0.020 },
        roc_auc: { mean: 0.955, std: 0.012 },
        train_time_seconds: { mean: 0.010, std: 0.002 },
        inference_time_seconds: { mean: 0.002, std: 0.0005 },
        preprocessing_time_seconds: { mean: 0.018, std: 0.003 },
        kernel_matrix_time_seconds: { mean: 2.145, std: 0.110 },
        total_time_seconds: { mean: 2.175, std: 0.115 },
      },
    },
  },
};

const mockAggregates: ExperimentAggregateItemResponse[] = [
  {
    aggregate_id: 'agg-dummy',
    experiment_id: 'exp-comp-1111',
    model_name: 'dummy',
    model_family: 'classical',
    n_runs: 5,
    successful_runs: 5,
    failed_runs: 0,
    metrics_aggregates: mockResult.model_results.dummy.aggregates as any,
    created_at: '2026-11-30T10:05:00Z',
  },
  {
    aggregate_id: 'agg-svm',
    experiment_id: 'exp-comp-1111',
    model_name: 'svm',
    model_family: 'classical',
    n_runs: 5,
    successful_runs: 5,
    failed_runs: 0,
    metrics_aggregates: mockResult.model_results.svm.aggregates as any,
    created_at: '2026-11-30T10:05:00Z',
  },
  {
    aggregate_id: 'agg-vqc',
    experiment_id: 'exp-comp-1111',
    model_name: 'vqc',
    model_family: 'quantum',
    n_runs: 5,
    successful_runs: 5,
    failed_runs: 0,
    metrics_aggregates: mockResult.model_results.vqc.aggregates as any,
    created_at: '2026-11-30T10:05:00Z',
  },
  {
    aggregate_id: 'agg-qksvm',
    experiment_id: 'exp-comp-1111',
    model_name: 'qksvm',
    model_family: 'quantum',
    n_runs: 5,
    successful_runs: 5,
    failed_runs: 0,
    metrics_aggregates: mockResult.model_results.qksvm.aggregates as any,
    created_at: '2026-11-30T10:05:00Z',
  },
];

const mockConfusionMatrix: ConfusionMatrixResponse = {
  experiment_id: 'exp-comp-1111',
  confusion_matrices: {
    dummy: [
      [71, 0],
      [43, 0],
    ],
    svm: [
      [68, 3],
      [3, 40],
    ],
    vqc: [
      [65, 6],
      [6, 37],
    ],
    qksvm: [
      [66, 5],
      [5, 38],
    ],
  },
};

const mockRuns: ExperimentRunItemResponse[] = [
  {
    run_id: 'run-1',
    experiment_id: 'exp-comp-1111',
    run_number: 0,
    model_name: 'svm',
    model_family: 'classical',
    seed: 42,
    status: 'completed',
    metrics: { accuracy: 0.947, f1_macro: 0.942 },
    timings: { train_time_seconds: 0.024, inference_time_seconds: 0.003 },
    created_at: '2026-11-30T10:00:10Z',
  },
  {
    run_id: 'run-2',
    experiment_id: 'exp-comp-1111',
    run_number: 0,
    model_name: 'vqc',
    model_family: 'quantum',
    seed: 42,
    status: 'completed',
    metrics: { accuracy: 0.895, f1_macro: 0.887 },
    timings: { train_time_seconds: 4.810, inference_time_seconds: 0.120 },
    created_at: '2026-11-30T10:00:20Z',
  },
];

describe('PerformanceComparison Component', () => {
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

    vi.spyOn(experimentService, 'getHistory').mockResolvedValue(mockCompletedHistory);
    vi.spyOn(experimentService, 'getDetail').mockResolvedValue(mockDetail);
    vi.spyOn(resultService, 'getResults').mockResolvedValue(mockResult);
    vi.spyOn(experimentService, 'getAggregates').mockResolvedValue(mockAggregates);
    vi.spyOn(resultService, 'getConfusionMatrix').mockResolvedValue(mockConfusionMatrix);
    vi.spyOn(experimentService, 'getRuns').mockResolvedValue(mockRuns);
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders page header and completed experiment selector', async () => {
    render(
      <AppProvider>
        <MemoryRouter initialEntries={['/comparison']}>
          <PerformanceComparison />
        </MemoryRouter>
      </AppProvider>
    );

    expect(screen.getByText('Performance Comparison')).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByTestId('experiment-selector')).toBeInTheDocument();
      expect(screen.getByText(/Fair Matched Benchmark 5-Seed/i)).toBeInTheDocument();
    });
  });

  it('renders scientific comparison mode banner with fair comparison semantics', async () => {
    render(
      <AppProvider>
        <MemoryRouter initialEntries={['/comparison?experimentId=exp-comp-1111']}>
          <PerformanceComparison />
        </MemoryRouter>
      </AppProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId('comparison-mode-banner')).toBeInTheDocument();
      expect(screen.getAllByText(/Matched Reduced Features \(Fair Comparison\)/i).length).toBeGreaterThanOrEqual(1);
      expect(
        screen.getByText(/All classical and quantum models receive an identical reduced feature representation/i)
      ).toBeInTheDocument();
    });
  });

  it('renders empirical metrics comparison table with Mean ± Std Dev formatting', async () => {
    render(
      <AppProvider>
        <MemoryRouter initialEntries={['/comparison?experimentId=exp-comp-1111']}>
          <PerformanceComparison />
        </MemoryRouter>
      </AppProvider>
    );

    await waitFor(() => {
      const metricsCard = screen.getByTestId('metrics-table-card');
      expect(metricsCard).toBeInTheDocument();
      expect(within(metricsCard).getByText('dummy')).toBeInTheDocument();
      expect(within(metricsCard).getByText('svm')).toBeInTheDocument();
      expect(within(metricsCard).getByText('vqc')).toBeInTheDocument();
      expect(within(metricsCard).getByText('qksvm')).toBeInTheDocument();
      expect(within(metricsCard).getAllByText(/0.947/).length).toBeGreaterThanOrEqual(1);
      expect(within(metricsCard).getAllByText(/0.895/).length).toBeGreaterThanOrEqual(1);
      expect(within(metricsCard).getAllByText(/0.912/).length).toBeGreaterThanOrEqual(1);
    });
  });

  it('renders computational cost table distinguishing quantum kernel construction time', async () => {
    render(
      <AppProvider>
        <MemoryRouter initialEntries={['/comparison?experimentId=exp-comp-1111']}>
          <PerformanceComparison />
        </MemoryRouter>
      </AppProvider>
    );

    await waitFor(() => {
      const costCard = screen.getByTestId('computational-cost-card');
      expect(costCard).toBeInTheDocument();
      expect(within(costCard).getAllByText(/N\/A \(Classical\)/i).length).toBeGreaterThanOrEqual(1);
      expect(within(costCard).getByText(/N\/A \(VQC\)/i)).toBeInTheDocument();
      expect(within(costCard).getByText(/2.145s/)).toBeInTheDocument(); // QKSVM kernel matrix time
    });
  });

  it('renders confusion matrix card and allows switching model tabs', async () => {
    render(
      <AppProvider>
        <MemoryRouter initialEntries={['/comparison?experimentId=exp-comp-1111']}>
          <PerformanceComparison />
        </MemoryRouter>
      </AppProvider>
    );

    await waitFor(() => {
      const cmCard = screen.getByTestId('confusion-matrix-card');
      expect(cmCard).toBeInTheDocument();
      expect(within(cmCard).getByTestId('cm-model-tab-svm')).toBeInTheDocument();
      expect(within(cmCard).getByTestId('cm-model-tab-vqc')).toBeInTheDocument();
    });

    const cmCard = screen.getByTestId('confusion-matrix-card');
    fireEvent.click(within(cmCard).getByTestId('cm-model-tab-vqc'));
    await waitFor(() => {
      expect(within(cmCard).getByTestId('cm-model-tab-vqc')).toHaveClass('btn-primary');
    });
  });

  it('renders experiment provenance card with fingerprints and runtime versions', async () => {
    render(
      <AppProvider>
        <MemoryRouter initialEntries={['/comparison?experimentId=exp-comp-1111']}>
          <PerformanceComparison />
        </MemoryRouter>
      </AppProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId('provenance-card')).toBeInTheDocument();
      expect(screen.getByText(/aaaabbbbccccdddd/i)).toBeInTheDocument();
      expect(screen.getByText(/datafingerprint1234567890/i)).toBeInTheDocument();
      expect(screen.getByText(/pennylane: 0.45.1/i)).toBeInTheDocument();
    });
  });

  it('renders empty state when no completed experiments exist in database', async () => {
    vi.spyOn(experimentService, 'getHistory').mockResolvedValue({
      items: [],
      total: 0,
      page: 1,
      page_size: 10,
      total_pages: 0,
    });

    render(
      <AppProvider>
        <MemoryRouter initialEntries={['/comparison']}>
          <PerformanceComparison />
        </MemoryRouter>
      </AppProvider>
    );

    await waitFor(() => {
      expect(screen.getByText('No Completed Experiments')).toBeInTheDocument();
      expect(
        screen.getByText(/Run an experiment to completion from the Experiment Runner before comparing empirical benchmarks/i)
      ).toBeInTheDocument();
    });
  });
});
