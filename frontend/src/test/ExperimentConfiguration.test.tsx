// =============================================================================
// QML Benchmark Studio — Experiment Configuration Page Component Tests
// =============================================================================

import React from 'react';
import { describe, expect, it, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { AppProvider } from '../context/AppContext';
import { ExperimentConfiguration } from '../pages/ExperimentConfiguration';
import { datasetService } from '../services/datasetService';
import { experimentService } from '../services/experimentService';
import { healthService } from '../services/healthService';

const mockBuiltins = [
  {
    dataset_id: 'breast_cancer',
    display_name: 'Breast Cancer Wisconsin (Diagnostic)',
    description: 'WDBC 30 nuclear features',
    sample_count: 569,
    feature_count: 30,
    class_count: 2,
    target_name: 'diagnosis',
    target_classes: ['benign', 'malignant'],
    feature_names: ['f1', 'f2'],
    feature_types: {},
    source_type: 'builtin' as const,
    status: 'VALID',
  },
  {
    dataset_id: 'wine',
    display_name: 'Wine Recognition Dataset',
    description: '13 chemical constituents',
    sample_count: 178,
    feature_count: 13,
    class_count: 3,
    target_name: 'class',
    target_classes: ['class_0', 'class_1', 'class_2'],
    feature_names: ['f1', 'f2'],
    feature_types: {},
    source_type: 'builtin' as const,
    status: 'VALID',
  },
];

describe('ExperimentConfiguration Page Component', () => {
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
    vi.spyOn(datasetService, 'getBuiltinDatasets').mockResolvedValue(mockBuiltins);
    vi.spyOn(datasetService, 'getDatasetMetadata').mockResolvedValue({
      dataset_id: 'breast_cancer',
      dataset_name: 'Breast Cancer Wisconsin',
      source_type: 'builtin',
      sample_count: 569,
      feature_count: 30,
      class_count: 2,
      feature_names: ['f1', 'f2'],
      class_labels: ['benign', 'malignant'],
      target_column: 'diagnosis',
      is_valid: true,
    });
  });

  const renderComponent = () => {
    return render(
      <AppProvider>
        <MemoryRouter>
          <ExperimentConfiguration />
        </MemoryRouter>
      </AppProvider>
    );
  };

  it('renders page header and initial configuration inputs', async () => {
    renderComponent();

    expect(screen.getByTestId('page-experiment-configuration')).toBeInTheDocument();
    expect(screen.getByText('Experiment Configuration')).toBeInTheDocument();
    expect(screen.getByTestId('input-experiment-name')).toHaveValue(
      'VQC vs Classical Baseline Benchmark'
    );

    await waitFor(() => {
      expect(screen.getByTestId('select-dataset')).toBeInTheDocument();
    });
  });

  it('switches between Simple and Advanced modes while preserving settings', async () => {
    renderComponent();

    const simpleBtn = screen.getByTestId('mode-simple-btn');
    const advancedBtn = screen.getByTestId('mode-advanced-btn');

    // Initially simple mode: research notes textarea is not rendered
    expect(screen.queryByLabelText(/Description & Research Notes/i)).not.toBeInTheDocument();

    // Switch to Advanced Mode
    fireEvent.click(advancedBtn);
    const descInput = await screen.findByLabelText(/Description & Research Notes/i);
    expect(descInput).toBeInTheDocument();

    // Type custom research note
    fireEvent.change(descInput, { target: { value: 'Custom research hypothesis' } });
    expect(descInput).toHaveValue('Custom research hypothesis');

    // Switch back to Simple Mode
    fireEvent.click(simpleBtn);
    expect(screen.queryByLabelText(/Description & Research Notes/i)).not.toBeInTheDocument();

    // Switch back to Advanced Mode: Confirm value was preserved
    fireEvent.click(advancedBtn);
    const descAfter = screen.getByLabelText(/Description & Research Notes/i);
    expect(descAfter).toHaveValue('Custom research hypothesis');
  });

  it('reveals and hides model panels based on selection without discarding state', async () => {
    renderComponent();

    // By default, Dummy, SVM, and VQC are checked
    expect(screen.getByTestId('panel-dummy')).toBeInTheDocument();
    expect(screen.getByTestId('panel-svm')).toBeInTheDocument();
    expect(screen.getByTestId('panel-vqc')).toBeInTheDocument();
    expect(screen.queryByTestId('panel-qksvm')).not.toBeInTheDocument();

    // Toggle QKSVM on
    const qkCheckbox = screen.getByTestId('checkbox-model-qksvm');
    fireEvent.click(qkCheckbox);

    // QKSVM panel appears
    const qkPanel = await screen.findByTestId('panel-qksvm');
    expect(qkPanel).toBeInTheDocument();

    // Change QKSVM qubits to 6
    const qkQubitsSlider = screen.getByTestId('qksvm-qubits-slider');
    fireEvent.change(qkQubitsSlider, { target: { value: '6' } });
    expect(qkQubitsSlider).toHaveValue('6');

    // Toggle QKSVM off
    fireEvent.click(qkCheckbox);
    await waitFor(() => {
      expect(screen.queryByTestId('panel-qksvm')).not.toBeInTheDocument();
    });

    // Toggle QKSVM back on: Value 6 must be preserved
    fireEvent.click(qkCheckbox);
    const restoredSlider = await screen.findByTestId('qksvm-qubits-slider');
    expect(restoredSlider).toHaveValue('6');
  });

  it('applies transparent recommended baselines on click', async () => {
    renderComponent();

    const applyBtn = screen.getByTestId('apply-recommendations-btn');
    fireEvent.click(applyBtn);

    // Success feedback rendered
    expect(
      screen.getByText(/Applied transparent baseline recommendation/i)
    ).toBeInTheDocument();
  });

  it('submits valid experiment and calls experimentService.submitExperiment', async () => {
    const submitSpy = vi.spyOn(experimentService, 'submitExperiment').mockResolvedValue({
      experiment_id: 'exp-uuid-1234-abcd',
      status: 'pending',
      submitted_at: '2026-11-30T10:00:00Z',
      message: 'Experiment submitted',
      status_url: '/api/v1/experiments/exp-uuid-1234-abcd/status',
    });

    renderComponent();

    const submitBtn = screen.getByTestId('submit-experiment-btn');
    expect(submitBtn).toBeEnabled();

    fireEvent.click(submitBtn);

    await waitFor(() => {
      expect(submitSpy).toHaveBeenCalledTimes(1);
    });
    expect(screen.getByText(/Experiment accepted/i)).toBeInTheDocument();
  });
});
