import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen } from '@testing-library/react';
import React from 'react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { AppProvider } from '../context/AppContext';
import { AppLayout } from '../components/layout/AppLayout';
import { Overview } from '../pages/Overview';
import { DatasetStudio } from '../pages/DatasetStudio';
import { ExperimentConfiguration } from '../pages/ExperimentConfiguration';
import { ExperimentRunner } from '../pages/ExperimentRunner';
import { PerformanceComparison } from '../pages/PerformanceComparison';
import { TrainabilityLab } from '../pages/TrainabilityLab';
import { ReportsHistory } from '../pages/ReportsHistory';
import { NotFound } from '../pages/NotFound';
import { healthService } from '../services/healthService';

function renderWithRouter(initialEntry: string) {
  return render(
    <AppProvider>
      <MemoryRouter initialEntries={[initialEntry]}>
        <Routes>
          <Route path="/" element={<AppLayout />}>
            <Route index element={<Overview />} />
            <Route path="datasets" element={<DatasetStudio />} />
            <Route path="experiments/configure" element={<ExperimentConfiguration />} />
            <Route path="experiments/runner" element={<ExperimentRunner />} />
            <Route path="comparison" element={<PerformanceComparison />} />
            <Route path="trainability" element={<TrainabilityLab />} />
            <Route path="history" element={<ReportsHistory />} />
            <Route path="*" element={<NotFound />} />
          </Route>
        </Routes>
      </MemoryRouter>
    </AppProvider>
  );
}

describe('Application Shell & Route Resolution', () => {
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
        scikit_learn_installed: true,
        max_simulated_qubits: 10,
      },
      timestamp: '2026-11-30T00:00:00Z',
    });
  });

  it('renders application layout with sidebar and topbar', () => {
    renderWithRouter('/');
    expect(screen.getByTestId('app-container')).toBeInTheDocument();
    expect(screen.getByTestId('app-sidebar')).toBeInTheDocument();
    expect(screen.getByTestId('app-topbar')).toBeInTheDocument();
  });

  it('resolves Route: Overview (/)', () => {
    renderWithRouter('/');
    expect(screen.getByTestId('page-overview')).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'QML Benchmark Studio' })).toBeInTheDocument();
  });

  it('resolves Route: Dataset Studio (/datasets)', () => {
    renderWithRouter('/datasets');
    expect(screen.getByTestId('page-dataset-studio')).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Dataset Studio' })).toBeInTheDocument();
  });

  it('resolves Route: Experiment Configuration (/experiments/configure)', () => {
    renderWithRouter('/experiments/configure');
    expect(screen.getByTestId('page-experiment-configuration')).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Experiment Configuration' })).toBeInTheDocument();
  });

  it('resolves Route: Experiment Runner (/experiments/runner)', () => {
    renderWithRouter('/experiments/runner');
    expect(screen.getByTestId('page-experiment-runner')).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Experiment Runner' })).toBeInTheDocument();
  });

  it('resolves Route: Performance Comparison (/comparison)', () => {
    renderWithRouter('/comparison');
    expect(screen.getByTestId('page-performance-comparison')).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Performance Comparison' })).toBeInTheDocument();
  });

  it('resolves Route: Trainability Lab (/trainability)', () => {
    renderWithRouter('/trainability');
    expect(screen.getByTestId('page-trainability-lab')).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Trainability Lab' })).toBeInTheDocument();
  });

  it('resolves Route: Reports & History (/history)', () => {
    renderWithRouter('/history');
    expect(screen.getByTestId('page-reports-history')).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Reports & Experiment History' })).toBeInTheDocument();
  });

  it('resolves Route: 404 Not Found for unknown paths', () => {
    renderWithRouter('/some-nonexistent-subpath');
    expect(screen.getByTestId('page-not-found')).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: '404 — Page Not Found' })).toBeInTheDocument();
  });
});
