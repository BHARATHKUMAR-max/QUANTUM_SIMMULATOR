// =============================================================================
// QML Benchmark Studio — Experiment Client-Side Validation Engine
// =============================================================================

import type { ExperimentFormState } from '../types/experiment';
import type { DatasetMetadata } from '../types/dataset';

export interface ValidationResult {
  isValid: boolean;
  errors: Record<string, string>;
  warnings: Record<string, string>;
}

/**
 * Validate full experiment configuration state against backend computational bounds.
 */
export function validateExperimentConfig(
  state: ExperimentFormState,
  datasetMeta?: DatasetMetadata | null
): ValidationResult {
  const errors: Record<string, string> = {};
  const warnings: Record<string, string> = {};

  // 1. Experiment Details
  if (!state.experiment_name || !state.experiment_name.trim()) {
    errors.experiment_name = 'Experiment name is required.';
  } else if (state.experiment_name.length > 128) {
    errors.experiment_name = 'Experiment name must not exceed 128 characters.';
  }

  if (state.description && state.description.length > 1024) {
    errors.description = 'Description must not exceed 1024 characters.';
  }

  if (!state.dataset_id) {
    errors.dataset_id = 'A target dataset must be selected.';
  }

  // 2. Model Selection
  const hasClassical =
    state.selectedModels.dummy ||
    state.selectedModels.svm ||
    state.selectedModels.mlp ||
    state.selectedModels.random_forest;
  const hasQuantum = state.selectedModels.vqc || state.selectedModels.qksvm;

  if (!hasClassical && !hasQuantum) {
    errors.models = 'At least one classical or quantum model must be selected for benchmarking.';
  }

  // 3. Quantum VQC Constraints (2-10 qubits, depth 1-4)
  if (state.selectedModels.vqc) {
    const vqc = state.vqc;
    if (vqc.n_qubits < 2 || vqc.n_qubits > 10) {
      errors['vqc.n_qubits'] = `Qubits must be between 2 and 10 (got ${vqc.n_qubits}).`;
    }
    if (vqc.circuit_depth < 1 || vqc.circuit_depth > 4) {
      errors['vqc.circuit_depth'] = `Circuit depth must be between 1 and 4 (got ${vqc.circuit_depth}).`;
    }
    if (!vqc.rotation_gates || !vqc.rotation_gates.trim()) {
      errors['vqc.rotation_gates'] = 'Rotation gate sequence must not be empty (e.g. RX+RY+RZ).';
    }
    if (vqc.learning_rate <= 0 || vqc.learning_rate > 1.0) {
      errors['vqc.learning_rate'] = 'Learning rate must be strictly between 0.0001 and 1.0.';
    }
    if (vqc.epochs < 1 || vqc.epochs > 200) {
      errors['vqc.epochs'] = 'Training epochs must be between 1 and 200.';
    }
    if (vqc.batch_size < 1 || vqc.batch_size > 128) {
      errors['vqc.batch_size'] = 'Batch size must be between 1 and 128.';
    }

    if (vqc.n_qubits > 6) {
      warnings['vqc.scaling'] =
        `Simulating ${vqc.n_qubits} qubits requires statevector dimension 2^${vqc.n_qubits} (${Math.pow(2, vqc.n_qubits)} amplitudes). Classical simulation latency will increase.`;
    }
  }

  // 4. Quantum Kernel SVM Constraints (2-10 qubits, depth 1-4)
  if (state.selectedModels.qksvm) {
    const qk = state.qksvm;
    if (qk.n_qubits < 2 || qk.n_qubits > 10) {
      errors['qksvm.n_qubits'] = `Qubits must be between 2 and 10 (got ${qk.n_qubits}).`;
    }
    if (qk.circuit_depth < 1 || qk.circuit_depth > 4) {
      errors['qksvm.circuit_depth'] = `Circuit depth must be between 1 and 4 (got ${qk.circuit_depth}).`;
    }
    if (qk.regularization_c <= 0 || qk.regularization_c > 100.0) {
      errors['qksvm.regularization_c'] = 'Regularization C must be strictly positive and <= 100.';
    }
    if (qk.max_samples < 10) {
      errors['qksvm.max_samples'] = 'Kernel sample cap must be at least 10 samples.';
    }

    warnings['qksvm.cost'] =
      'Quantum kernel matrix construction evaluates O(N^2) pairwise quantum circuit fidelities. A 200-sample limit is recommended for CPU simulation.';
  }

  // 5. Preprocessing & Feature Selection Constraints
  const prep = state.preprocessing;
  if (prep.feature_selection_method === 'mutual_info' || prep.feature_selection_method === 'anova_f') {
    if (prep.k_features < 2 || prep.k_features > 30) {
      errors['preprocessing.k_features'] = `Selected features (k) must be between 2 and 30 (got ${prep.k_features}).`;
    }
    if (datasetMeta && datasetMeta.feature_count && prep.k_features > datasetMeta.feature_count) {
      errors['preprocessing.k_features'] =
        `Cannot select ${prep.k_features} features from a dataset with only ${datasetMeta.feature_count} available features.`;
    }
  } else if (prep.feature_selection_method === 'correlation') {
    if (prep.correlation_threshold < 0.5 || prep.correlation_threshold > 0.99) {
      errors['preprocessing.correlation_threshold'] =
        `Collinearity threshold must be between 0.50 and 0.99 (got ${prep.correlation_threshold}).`;
    }
  } else if (prep.feature_selection_method === 'pca') {
    if (prep.k_features < 2 || prep.k_features > 30) {
      errors['preprocessing.k_features'] = `PCA component count must be between 2 and 30 (got ${prep.k_features}).`;
    }
    if (datasetMeta && datasetMeta.feature_count && prep.k_features > datasetMeta.feature_count) {
      errors['preprocessing.k_features'] =
        `PCA components (${prep.k_features}) cannot exceed dataset feature count (${datasetMeta.feature_count}).`;
    }
    if (prep.pca_variance_ratio < 0.5 || prep.pca_variance_ratio > 0.99) {
      errors['preprocessing.pca_variance_ratio'] =
        `PCA variance ratio must be between 0.50 and 0.99 (got ${prep.pca_variance_ratio}).`;
    }
  }

  // 6. Classical Hyperparameters
  if (state.selectedModels.svm) {
    if (state.svm.C <= 0 || state.svm.C > 1000.0) {
      errors['svm.C'] = 'SVM Regularization parameter C must be strictly positive and <= 1000.';
    }
  }

  if (state.selectedModels.mlp) {
    if (!state.mlp.hidden_layer_sizes || state.mlp.hidden_layer_sizes.length === 0) {
      errors['mlp.hidden_layer_sizes'] = 'At least one hidden layer neuron count must be defined.';
    } else if (state.mlp.hidden_layer_sizes.some((size) => size <= 0)) {
      errors['mlp.hidden_layer_sizes'] = 'All hidden layer sizes must be positive integers.';
    }
    if (state.mlp.max_iter < 10 || state.mlp.max_iter > 2000) {
      errors['mlp.max_iter'] = 'MLP max_iter must be between 10 and 2000 iterations.';
    }
    if (state.mlp.learning_rate_init <= 0 || state.mlp.learning_rate_init > 1.0) {
      errors['mlp.learning_rate_init'] = 'Initial learning rate must be between 0.0001 and 1.0.';
    }
  }

  if (state.selectedModels.random_forest) {
    if (state.random_forest.n_estimators < 1 || state.random_forest.n_estimators > 1000) {
      errors['random_forest.n_estimators'] = 'Estimator count must be between 1 and 1000.';
    }
    if (state.random_forest.min_samples_split < 2) {
      errors['random_forest.min_samples_split'] = 'min_samples_split must be at least 2.';
    }
  }

  // 7. Evaluation Constraints
  if (state.evaluation.test_size < 0.1 || state.evaluation.test_size > 0.5) {
    errors['evaluation.test_size'] = 'Held-out test split ratio must be between 0.10 and 0.50.';
  }
  if (state.evaluation.n_seeds < 1 || state.evaluation.n_seeds > 10) {
    errors['evaluation.n_seeds'] = 'Repeated evaluation runs must be between 1 and 10.';
  }
  if (state.evaluation.cv_folds !== null && state.evaluation.cv_folds !== undefined) {
    if (state.evaluation.cv_folds < 2 || state.evaluation.cv_folds > 10) {
      errors['evaluation.cv_folds'] = 'Cross-validation folds must be between 2 and 10.';
    }
  }
  if (!state.evaluation.metrics || state.evaluation.metrics.length === 0) {
    errors['evaluation.metrics'] = 'At least one performance evaluation metric must be selected.';
  }

  // 8. Comparison Mode Fairness Warning
  if (state.comparison_mode === 'best_practical') {
    warnings.comparison_mode =
      'Mode C (Best Practical): Classical models receive original features while quantum models receive reduced dimensions. Direct performance comparison is dimensionally unmatched.';
  }

  return {
    isValid: Object.keys(errors).length === 0,
    errors,
    warnings,
  };
}
