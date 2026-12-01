// =============================================================================
// QML Benchmark Studio — Experiment Payload Serialization Tests
// =============================================================================

import { describe, expect, it } from 'vitest';
import {
  getDefaultFormState,
  resolveEvaluationSeeds,
  serializeFormToPayload,
  BASELINE_SEEDS,
} from '../services/experimentAdapter';

describe('Experiment Payload Serialization', () => {
  it('generates a valid baseline payload from default form state', () => {
    const state = getDefaultFormState();
    const payload = serializeFormToPayload(state);

    expect(payload.experiment_name).toBe('VQC vs Classical Baseline Benchmark');
    expect(payload.dataset_id).toBe('breast_cancer');
    expect(payload.comparison_mode).toBe('matched_reduced');

    // Models: Dummy, SVM, and VQC enabled by default
    expect(payload.classical_models).toHaveLength(2);
    expect(payload.classical_models.map((m) => m.model_id)).toEqual(['dummy', 'svm']);
    expect(payload.quantum_models).toHaveLength(1);
    expect(payload.quantum_models[0].model_id).toBe('vqc');
    expect(payload.quantum_models[0].n_qubits).toBe(4);
    expect(payload.quantum_models[0].circuit_depth).toBe(2);

    // Evaluation
    expect(payload.evaluation.n_seeds).toBe(5);
    expect(payload.evaluation.test_size).toBe(0.2);
    expect(payload.random_seeds).toEqual(BASELINE_SEEDS);
  });

  it('correctly maps all four classical models when enabled', () => {
    const state = getDefaultFormState();
    state.selectedModels = {
      dummy: true,
      svm: true,
      mlp: true,
      random_forest: true,
      vqc: false,
      qksvm: false,
    };
    state.mlp.hidden_layer_sizes = [64, 32];
    state.svm.C = 2.5;

    const payload = serializeFormToPayload(state);
    expect(payload.classical_models).toHaveLength(4);
    expect(payload.quantum_models).toHaveLength(0);

    const mlp = payload.classical_models.find((m) => m.model_id === 'mlp');
    expect(mlp?.hyperparameters.hidden_layer_sizes).toEqual([64, 32]);

    const svm = payload.classical_models.find((m) => m.model_id === 'svm');
    expect(svm?.hyperparameters.C).toBe(2.5);
  });

  it('correctly maps QKSVM parameters and ZZ feature map', () => {
    const state = getDefaultFormState();
    state.selectedModels = {
      dummy: false,
      svm: false,
      mlp: false,
      random_forest: false,
      vqc: false,
      qksvm: true,
    };
    state.qksvm.n_qubits = 6;
    state.qksvm.circuit_depth = 3;
    state.qksvm.feature_encoding = 'zz';
    state.qksvm.regularization_c = 5.0;

    const payload = serializeFormToPayload(state);
    expect(payload.quantum_models).toHaveLength(1);
    expect(payload.quantum_models[0].model_id).toBe('qksvm');
    expect(payload.quantum_models[0].n_qubits).toBe(6);
    expect(payload.quantum_models[0].circuit_depth).toBe(3);
    expect(payload.quantum_models[0].feature_encoding).toBe('zz');
    expect(payload.quantum_models[0].regularization_c).toBe(5.0);
  });

  it('serializes feature selection parameters depending on algorithm', () => {
    const state = getDefaultFormState();

    // Mutual Information
    state.preprocessing.feature_selection_method = 'mutual_info';
    state.preprocessing.k_features = 8;
    let payload = serializeFormToPayload(state);
    expect(payload.preprocessing.feature_selection_method).toBe('mutual_info');
    expect(payload.preprocessing.k_features).toBe(8);

    // Correlation
    state.preprocessing.feature_selection_method = 'correlation';
    state.preprocessing.correlation_threshold = 0.88;
    payload = serializeFormToPayload(state);
    expect(payload.preprocessing.feature_selection_method).toBe('correlation');
    expect(payload.preprocessing.correlation_threshold).toBe(0.88);

    // PCA
    state.preprocessing.feature_selection_method = 'pca';
    state.preprocessing.k_features = 5;
    state.preprocessing.pca_variance_ratio = 0.90;
    payload = serializeFormToPayload(state);
    expect(payload.preprocessing.feature_selection_method).toBe('pca');
    expect(payload.preprocessing.k_features).toBe(5);
    expect(payload.preprocessing.pca_variance_ratio).toBe(0.90);
  });

  it('resolves deterministic evaluation seeds reliably', () => {
    expect(resolveEvaluationSeeds(3)).toEqual([42, 101, 202]);
    expect(resolveEvaluationSeeds(5)).toEqual(BASELINE_SEEDS);
    const sevenSeeds = resolveEvaluationSeeds(7);
    expect(sevenSeeds).toHaveLength(7);
    expect(sevenSeeds.slice(0, 5)).toEqual(BASELINE_SEEDS);
  });
});
