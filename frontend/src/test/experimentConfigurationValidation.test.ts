// =============================================================================
// QML Benchmark Studio — Experiment Validation Engine Tests
// =============================================================================

import { describe, expect, it } from 'vitest';
import { getDefaultFormState } from '../services/experimentAdapter';
import { validateExperimentConfig } from '../services/experimentValidation';

describe('Experiment Configuration Validation Engine', () => {
  it('validates default configuration successfully', () => {
    const state = getDefaultFormState();
    const result = validateExperimentConfig(state);
    expect(result.isValid).toBe(true);
    expect(Object.keys(result.errors)).toHaveLength(0);
  });

  it('rejects empty or whitespace experiment names', () => {
    const state = getDefaultFormState();
    state.experiment_name = '   ';
    let result = validateExperimentConfig(state);
    expect(result.isValid).toBe(false);
    expect(result.errors.experiment_name).toBeDefined();

    state.experiment_name = '';
    result = validateExperimentConfig(state);
    expect(result.isValid).toBe(false);
    expect(result.errors.experiment_name).toBeDefined();
  });

  it('rejects empty model selection', () => {
    const state = getDefaultFormState();
    state.selectedModels = {
      dummy: false,
      svm: false,
      mlp: false,
      random_forest: false,
      vqc: false,
      qksvm: false,
    };
    const result = validateExperimentConfig(state);
    expect(result.isValid).toBe(false);
    expect(result.errors.models).toBeDefined();
  });

  it('enforces 2-10 qubits and 1-4 depth for VQC', () => {
    const state = getDefaultFormState();
    state.selectedModels.vqc = true;

    // Below 2 qubits
    state.vqc.n_qubits = 1;
    let res = validateExperimentConfig(state);
    expect(res.isValid).toBe(false);
    expect(res.errors['vqc.n_qubits']).toContain('between 2 and 10');

    // Above 10 qubits
    state.vqc.n_qubits = 11;
    res = validateExperimentConfig(state);
    expect(res.isValid).toBe(false);
    expect(res.errors['vqc.n_qubits']).toContain('between 2 and 10');

    // Valid qubits
    state.vqc.n_qubits = 4;

    // Depth below 1
    state.vqc.circuit_depth = 0;
    res = validateExperimentConfig(state);
    expect(res.isValid).toBe(false);
    expect(res.errors['vqc.circuit_depth']).toContain('between 1 and 4');

    // Depth above 4
    state.vqc.circuit_depth = 5;
    res = validateExperimentConfig(state);
    expect(res.isValid).toBe(false);
    expect(res.errors['vqc.circuit_depth']).toContain('between 1 and 4');
  });

  it('enforces 2-10 qubits and 1-4 depth for QKSVM', () => {
    const state = getDefaultFormState();
    state.selectedModels.qksvm = true;

    state.qksvm.n_qubits = 1;
    let res = validateExperimentConfig(state);
    expect(res.isValid).toBe(false);
    expect(res.errors['qksvm.n_qubits']).toContain('between 2 and 10');

    state.qksvm.n_qubits = 6;
    state.qksvm.circuit_depth = 0;
    res = validateExperimentConfig(state);
    expect(res.isValid).toBe(false);
    expect(res.errors['qksvm.circuit_depth']).toContain('between 1 and 4');
  });

  it('validates feature selection k_features against dataset limits', () => {
    const state = getDefaultFormState();
    state.preprocessing.feature_selection_method = 'mutual_info';
    state.preprocessing.k_features = 1;

    // k < 2
    let res = validateExperimentConfig(state);
    expect(res.isValid).toBe(false);
    expect(res.errors['preprocessing.k_features']).toContain('between 2 and 30');

    // k > dataset feature count
    state.preprocessing.k_features = 15;
    const mockDatasetMeta = {
      dataset_id: 'small_data',
      dataset_name: 'Small Data',
      source_type: 'builtin',
      sample_count: 100,
      feature_count: 10,
      feature_names: [],
      is_valid: true,
    };
    res = validateExperimentConfig(state, mockDatasetMeta);
    expect(res.isValid).toBe(false);
    expect(res.errors['preprocessing.k_features']).toMatch(/cannot select 15 features/i);
  });

  it('generates warnings for Mode C and high qubit counts', () => {
    const state = getDefaultFormState();
    state.comparison_mode = 'best_practical';
    state.vqc.n_qubits = 8;

    const res = validateExperimentConfig(state);
    expect(res.warnings.comparison_mode).toBeDefined();
    expect(res.warnings['vqc.scaling']).toContain('Simulating 8 qubits');
  });
});
