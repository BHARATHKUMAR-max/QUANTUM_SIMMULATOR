import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import React from 'react';
import { MemoryRouter } from 'react-router-dom';
import { AppProvider } from '../context/AppContext';
import { Overview } from '../pages/Overview';
import { experimentService } from '../services/experimentService';
import { datasetService } from '../services/datasetService';
import { healthService } from '../services/healthService';
import type { ExperimentHistoryResponse } from '../types/history';
import type { BuiltinDatasetResponse } from '../types/dataset';

function renderOverview() {
  return render(
    <AppProvider>
      <MemoryRouter>
        <Overview />
      </MemoryRouter>
    </AppProvider>
  );
}

describe('Overview Dashboard Page', () => {
  beforeEach(() => {
    vi.restoreAllMocks();

    vi.spyOn(healthService, 'checkHealth').mockResolvedValue({
      status: 'healthy',
      app_name: 'QML Benchmark Studio API',
      version: '1.0.0',
      python_version: '3.11.9',
      environment: 'development',
      capabilities: {
        pennylane_installed: true,
        pennylane_version: '0.40.0',
        scikit_learn_installed: true,
        scikit_learn_version: '1.6.0',
        max_simulated_qubits: 10,
      },
      timestamp: '2026-11-30T00:00:00Z',
    });
  });

  it('renders welcome header and action buttons', async () => {
    vi.spyOn(experimentService, 'getHistory').mockResolvedValue({
      items: [],
      total: 0,
      page: 1,
      page_size: 1,
      total_pages: 0,
    });
    vi.spyOn(datasetService, 'getBuiltinDatasets').mockResolvedValue([]);

    renderOverview();

    expect(screen.getByRole('heading', { name: 'QML Benchmark Studio' })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /explore datasets/i })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /new experiment/i })).toBeInTheDocument();
  });

  it('queries backend history with pagination and displays real summary counts', async () => {
    // Mock getHistory returning different totals depending on query status
    vi.spyOn(experimentService, 'getHistory').mockImplementation(async (params) => {
      if (params?.status === 'completed') {
        return { items: [], total: 12, page: 1, page_size: 1, total_pages: 12 };
      }
      if (params?.status === 'running') {
        return { items: [], total: 2, page: 1, page_size: 1, total_pages: 2 };
      }
      if (params?.status === 'failed') {
        return { items: [], total: 1, page: 1, page_size: 1, total_pages: 1 };
      }
      // Overall total (no status filter)
      return { items: [], total: 15, page: 1, page_size: 1, total_pages: 15 };
    });

    vi.spyOn(datasetService, 'getBuiltinDatasets').mockResolvedValue([]);

    renderOverview();

    await waitFor(() => {
      expect(screen.getByTestId('total-experiments-count')).toHaveTextContent('15');
      expect(screen.getByTestId('completed-experiments-count')).toHaveTextContent('12');
      expect(screen.getByTestId('running-experiments-count')).toHaveTextContent('2');
      expect(screen.getByTestId('failed-experiments-count')).toHaveTextContent('1');
    });
  });

  it('renders recent experiments table when history records exist', async () => {
    const mockHistory: ExperimentHistoryResponse = {
      items: [
        {
          experiment_id: 'exp-1111-2222',
          experiment_name: 'Qubit Scaling Benchmark',
          dataset_id: 'breast_cancer',
          status: 'completed',
          progress_percentage: 100,
          models_completed: 5,
          models_total: 5,
          submitted_at: '2026-11-29T10:00:00Z',
          completed_at: '2026-11-29T10:05:00Z',
          config_fingerprint: 'abcd1234',
          models: ['svm', 'vqc'],
        },
      ],
      total: 1,
      page: 1,
      page_size: 5,
      total_pages: 1,
    };

    vi.spyOn(experimentService, 'getHistory').mockResolvedValue(mockHistory);
    vi.spyOn(datasetService, 'getBuiltinDatasets').mockResolvedValue([]);

    renderOverview();

    await waitFor(() => {
      expect(screen.getByTestId('recent-experiments-table')).toBeInTheDocument();
      expect(screen.getByText('Qubit Scaling Benchmark')).toBeInTheDocument();
      expect(screen.getByText('exp-1111-2222')).toBeInTheDocument();
      expect(screen.getByText('100%')).toBeInTheDocument();
      expect(screen.getByTestId('status-badge-completed')).toBeInTheDocument();
    });
  });

  it('displays empty state when zero experiments have been submitted', async () => {
    vi.spyOn(experimentService, 'getHistory').mockResolvedValue({
      items: [],
      total: 0,
      page: 1,
      page_size: 5,
      total_pages: 0,
    });
    vi.spyOn(datasetService, 'getBuiltinDatasets').mockResolvedValue([]);

    renderOverview();

    await waitFor(() => {
      expect(screen.getByText('No Experiments Recorded')).toBeInTheDocument();
    });
  });

  it('displays built-in dataset discovery metadata cards', async () => {
    const mockDatasets: BuiltinDatasetResponse[] = [
      {
        dataset_id: 'breast_cancer',
        display_name: 'Breast Cancer Wisconsin (Diagnostic)',
        description: 'Binary classification benchmark',
        sample_count: 569,
        feature_count: 30,
        class_count: 2,
        target_name: 'target',
        target_classes: ['malignant', 'benign'],
        feature_names: ['radius', 'texture'],
        feature_types: { radius: 'numerical', texture: 'numerical' },
        source_type: 'builtin',
        status: 'available',
      },
      {
        dataset_id: 'wine',
        display_name: 'Wine Recognition Dataset',
        description: 'Multiclass classification benchmark',
        sample_count: 178,
        feature_count: 13,
        class_count: 3,
        target_name: 'target',
        target_classes: ['class_0', 'class_1', 'class_2'],
        feature_names: ['alcohol', 'malic_acid'],
        feature_types: { alcohol: 'numerical', malic_acid: 'numerical' },
        source_type: 'builtin',
        status: 'available',
      },
    ];

    vi.spyOn(experimentService, 'getHistory').mockResolvedValue({
      items: [],
      total: 0,
      page: 1,
      page_size: 1,
      total_pages: 0,
    });
    vi.spyOn(datasetService, 'getBuiltinDatasets').mockResolvedValue(mockDatasets);

    renderOverview();

    await waitFor(() => {
      expect(screen.getByText('Breast Cancer Wisconsin (Diagnostic)')).toBeInTheDocument();
      expect(screen.getByText('Wine Recognition Dataset')).toBeInTheDocument();
      expect(screen.getByText('569')).toBeInTheDocument();
      expect(screen.getByText('178')).toBeInTheDocument();
    });
  });
});
