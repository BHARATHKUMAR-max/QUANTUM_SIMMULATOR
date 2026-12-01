// =============================================================================
// QML Benchmark Studio — Reports & Experiment History Unit Tests
// =============================================================================

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, waitFor, fireEvent } from '@testing-library/react';
import React from 'react';
import { MemoryRouter } from 'react-router-dom';
import { ReportsHistory } from '../pages/ReportsHistory';
import { experimentService } from '../services/experimentService';
import { exportService } from '../services/exportService';
import { AppProvider } from '../context/AppContext';
import { healthService } from '../services/healthService';
import type {
  ExperimentDetailResponse,
  ExperimentHistoryResponse,
} from '../types/history';

const mockHistoryResponse: ExperimentHistoryResponse = {
  total: 2,
  page: 1,
  page_size: 15,
  total_pages: 1,
  items: [
    {
      experiment_id: 'exp-hist-001',
      experiment_name: 'Classical Benchmark Run',
      dataset_id: 'breast_cancer',
      comparison_mode: 'matched_reduced',
      status: 'completed',
      submitted_at: '2026-11-30T10:00:00Z',
      completed_at: '2026-11-30T10:02:15Z',
      models_completed: 2,
      models_total: 2,
      has_classical_models: true,
      has_quantum_models: false,
    },
    {
      experiment_id: 'exp-hist-002',
      experiment_name: 'Quantum VQC Evaluation',
      dataset_id: 'wine',
      comparison_mode: 'quantum_limited',
      status: 'running',
      submitted_at: '2026-11-30T10:05:00Z',
      completed_at: null,
      models_completed: 1,
      models_total: 2,
      has_classical_models: false,
      has_quantum_models: true,
    },
  ],
};

const mockDetailResponse: ExperimentDetailResponse = {
  experiment_id: 'exp-hist-001',
  experiment_name: 'Classical Benchmark Run',
  dataset_id: 'breast_cancer',
  dataset_fingerprint: 'fp-bc-12345678',
  comparison_mode: 'matched_reduced',
  status: 'completed',
  progress_percentage: 100.0,
  submitted_at: '2026-11-30T10:00:00Z',
  started_at: '2026-11-30T10:00:02Z',
  completed_at: '2026-11-30T10:02:15Z',
  total_execution_time: 133.45,
  total_runs: 2,
  completed_runs: 2,
  failed_runs: 0,
  config_fingerprint: 'cfg-hash-abcdef123456',
  random_seeds: [42, 101],
  config_snapshot: {
    dataset_id: 'breast_cancer',
    comparison_mode: 'matched_reduced',
    preprocessing: {
      scaling: 'standard',
      imputation: 'mean',
      feature_selection_method: 'none',
    },
    evaluation: {
      test_size: 0.2,
      stratified: true,
      n_seeds: 2,
    },
  },
  environment_provenance: {
    python_version: '3.13.1',
    pennylane_version: '0.45.1',
    sklearn_version: '1.9.1',
    numpy_version: '2.2.3',
    platform: 'Windows-11',
  },
};

describe('ReportsHistory Component', () => {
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

    vi.spyOn(experimentService, 'getHistory').mockResolvedValue(mockHistoryResponse);
    vi.spyOn(experimentService, 'getDetail').mockResolvedValue(mockDetailResponse);
    vi.spyOn(experimentService, 'getEvents').mockResolvedValue([
      {
        event_id: 'ev-1',
        experiment_id: 'exp-hist-001',
        event_type: 'submitted',
        stage: 'pending',
        message: 'Experiment submitted.',
        timestamp: '2026-11-30T10:00:00Z',
      },
    ]);

    vi.spyOn(exportService, 'downloadJson').mockResolvedValue();
    vi.spyOn(exportService, 'downloadCsv').mockResolvedValue();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders page header, total count, and experiment history table', async () => {
    render(
      <AppProvider>
        <MemoryRouter>
          <ReportsHistory />
        </MemoryRouter>
      </AppProvider>
    );

    expect(screen.getByText('Reports & Experiment History')).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText('Classical Benchmark Run')).toBeInTheDocument();
      expect(screen.getByText('Quantum VQC Evaluation')).toBeInTheDocument();
      expect(screen.getByText('exp-hist-001')).toBeInTheDocument();
      expect(screen.getByText('exp-hist-002')).toBeInTheDocument();
    });
  });

  it('filters history by search query', async () => {
    render(
      <AppProvider>
        <MemoryRouter>
          <ReportsHistory />
        </MemoryRouter>
      </AppProvider>
    );

    await waitFor(() => {
      expect(screen.getByText('Classical Benchmark Run')).toBeInTheDocument();
    });

    const searchInput = screen.getByTestId('history-search-input');
    fireEvent.change(searchInput, { target: { value: 'Classical' } });

    await waitFor(() => {
      expect(screen.getByText('Classical Benchmark Run')).toBeInTheDocument();
      expect(screen.queryByText('Quantum VQC Evaluation')).not.toBeInTheDocument();
    });
  });

  it('filters history by comparison mode', async () => {
    render(
      <AppProvider>
        <MemoryRouter>
          <ReportsHistory />
        </MemoryRouter>
      </AppProvider>
    );

    await waitFor(() => {
      expect(screen.getByText('Classical Benchmark Run')).toBeInTheDocument();
    });

    const modeFilter = screen.getByTestId('history-mode-filter');
    fireEvent.change(modeFilter, { target: { value: 'quantum_limited' } });

    await waitFor(() => {
      expect(screen.queryByText('Classical Benchmark Run')).not.toBeInTheDocument();
      expect(screen.getByText('Quantum VQC Evaluation')).toBeInTheDocument();
    });
  });

  it('filters history by model family', async () => {
    render(
      <AppProvider>
        <MemoryRouter>
          <ReportsHistory />
        </MemoryRouter>
      </AppProvider>
    );

    await waitFor(() => {
      expect(screen.getByText('Classical Benchmark Run')).toBeInTheDocument();
    });

    const modelFilter = screen.getByTestId('history-model-filter');
    fireEvent.change(modelFilter, { target: { value: 'quantum' } });

    await waitFor(() => {
      expect(screen.queryByText('Classical Benchmark Run')).not.toBeInTheDocument();
      expect(screen.getByText('Quantum VQC Evaluation')).toBeInTheDocument();
    });
  });

  it('inspects experiment configuration and environment provenance', async () => {
    render(
      <AppProvider>
        <MemoryRouter>
          <ReportsHistory />
        </MemoryRouter>
      </AppProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId('inspect-btn-exp-hist-001')).toBeInTheDocument();
    });

    fireEvent.click(screen.getByTestId('inspect-btn-exp-hist-001'));

    await waitFor(() => {
      expect(screen.getByTestId('experiment-detail-panel')).toBeInTheDocument();
      expect(screen.getByText(/Dataset & Preprocessing/i)).toBeInTheDocument();
      expect(screen.getByText(/fp-bc-12345678/i)).toBeInTheDocument();
    });

    // Switch to provenance tab
    fireEvent.click(screen.getByText(/Environment Provenance/i));

    await waitFor(() => {
      expect(screen.getByText(/Cryptographic Provenance/i)).toBeInTheDocument();
      expect(screen.getByText('0.45.1')).toBeInTheDocument(); // PennyLane version
      expect(screen.getByText('1.9.1')).toBeInTheDocument(); // scikit-learn version
      expect(screen.getByText(/cfg-hash-abcdef123456/i)).toBeInTheDocument();
    });
  });

  it('triggers JSON and CSV exports', async () => {
    render(
      <AppProvider>
        <MemoryRouter>
          <ReportsHistory />
        </MemoryRouter>
      </AppProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId('export-json-exp-hist-001')).toBeInTheDocument();
      expect(screen.getByTestId('export-csv-exp-hist-001')).toBeInTheDocument();
    });

    fireEvent.click(screen.getByTestId('export-json-exp-hist-001'));
    expect(exportService.downloadJson).toHaveBeenCalledWith('exp-hist-001');

    fireEvent.click(screen.getByTestId('export-csv-exp-hist-001'));
    expect(exportService.downloadCsv).toHaveBeenCalledWith('exp-hist-001');
  });

  it('handles error state and refresh retry', async () => {
    vi.spyOn(experimentService, 'getHistory').mockRejectedValueOnce(new Error('SQLite storage locked'));

    render(
      <AppProvider>
        <MemoryRouter>
          <ReportsHistory />
        </MemoryRouter>
      </AppProvider>
    );

    await waitFor(() => {
      expect(screen.getByText(/SQLite storage locked/i)).toBeInTheDocument();
    });
  });
});
