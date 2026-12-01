// =============================================================================
// QML Benchmark Studio — Experiment Configuration Adapter & State Management
// =============================================================================

import type {
  ClassicalModelItem,
  ExperimentFormState,
  ExperimentSubmissionRequest,
  PreprocessingConfigRequest,
  QuantumConfigRequest,
} from '../types/experiment';

export const BASELINE_SEEDS = [42, 101, 202, 303, 404];

/**
 * Return canonical initial configuration state with safe research-grade defaults.
 */
export function getDefaultFormState(): ExperimentFormState {
  return {
    configMode: 'simple',
    experiment_name: 'VQC vs Classical Baseline Benchmark',
    description: '',
    dataset_id: 'breast_cancer',
    comparison_mode: 'matched_reduced',
    selectedModels: {
      dummy: true,
      svm: true,
      mlp: false,
      random_forest: false,
      vqc: true,
      qksvm: false,
    },
    dummy: {
      strategy: 'most_frequent',
      random_state: 42,
    },
    svm: {
      kernel: 'rbf',
      C: 1.0,
      gamma: 'scale',
      probability: false,
      random_state: 42,
    },
    mlp: {
      hidden_layer_sizes: [100],
      activation: 'relu',
      solver: 'adam',
      alpha: 0.0001,
      max_iter: 200,
      learning_rate_init: 0.001,
      random_state: 42,
    },
    random_forest: {
      n_estimators: 100,
      criterion: 'gini',
      max_depth: null,
      min_samples_split: 2,
      min_samples_leaf: 1,
      random_state: 42,
    },
    vqc: {
      n_qubits: 4,
      circuit_depth: 2,
      entanglement: 'linear',
      rotation_gates: 'RX+RY+RZ',
      feature_encoding: 'angle',
      optimizer: 'adam',
      learning_rate: 0.01,
      epochs: 50,
      batch_size: 16,
      random_seed: 42,
      device_name: 'default.qubit',
    },
    qksvm: {
      n_qubits: 4,
      circuit_depth: 2,
      entanglement: 'linear',
      rotation_gates: 'RX+RY+RZ',
      feature_encoding: 'zz',
      regularization_c: 1.0,
      device_name: 'default.qubit',
      max_samples: 200,
    },
    preprocessing: {
      scaling: 'standard',
      imputation: 'mean',
      feature_selection_method: 'none',
      k_features: 4,
      correlation_threshold: 0.95,
      pca_variance_ratio: 0.95,
    },
    evaluation: {
      test_size: 0.2,
      stratified: true,
      random_seed: 42,
      n_seeds: 5,
      cv_folds: null,
      metrics: [
        'accuracy',
        'balanced_accuracy',
        'f1_macro',
        'f1_weighted',
        'precision_macro',
        'recall_macro',
      ],
    },
  };
}

/**
 * Generate reproducible seeds matching the requested repetition count.
 */
export function resolveEvaluationSeeds(n_seeds: number): number[] {
  if (n_seeds <= BASELINE_SEEDS.length) {
    return BASELINE_SEEDS.slice(0, n_seeds);
  }
  const seeds = [...BASELINE_SEEDS];
  for (let i = BASELINE_SEEDS.length; i < n_seeds; i++) {
    seeds.push(42 + i * 101);
  }
  return seeds;
}

/**
 * Convert canonical frontend form state to the exact Pydantic-compatible payload.
 */
export function serializeFormToPayload(state: ExperimentFormState): ExperimentSubmissionRequest {
  // 1. Classical Models
  const classical_models: ClassicalModelItem[] = [];

  if (state.selectedModels.dummy) {
    classical_models.push({
      model_id: 'dummy',
      model_name: 'dummy',
      enabled: true,
      hyperparameters: {
        strategy: state.dummy.strategy,
        random_state: state.dummy.random_state ?? 42,
      },
    });
  }

  if (state.selectedModels.svm) {
    classical_models.push({
      model_id: 'svm',
      model_name: 'svm',
      enabled: true,
      hyperparameters: {
        kernel: state.svm.kernel,
        C: Number(state.svm.C),
        gamma: state.svm.gamma,
        probability: Boolean(state.svm.probability),
        random_state: state.svm.random_state ?? 42,
      },
    });
  }

  if (state.selectedModels.mlp) {
    classical_models.push({
      model_id: 'mlp',
      model_name: 'mlp',
      enabled: true,
      hyperparameters: {
        hidden_layer_sizes: state.mlp.hidden_layer_sizes,
        activation: state.mlp.activation,
        solver: state.mlp.solver,
        alpha: Number(state.mlp.alpha),
        max_iter: Number(state.mlp.max_iter),
        learning_rate_init: Number(state.mlp.learning_rate_init),
        random_state: state.mlp.random_state ?? 42,
      },
    });
  }

  if (state.selectedModels.random_forest) {
    classical_models.push({
      model_id: 'random_forest',
      model_name: 'random_forest',
      enabled: true,
      hyperparameters: {
        n_estimators: Number(state.random_forest.n_estimators),
        criterion: state.random_forest.criterion,
        max_depth: state.random_forest.max_depth ? Number(state.random_forest.max_depth) : null,
        min_samples_split: Number(state.random_forest.min_samples_split),
        min_samples_leaf: Number(state.random_forest.min_samples_leaf),
        random_state: state.random_forest.random_state ?? 42,
      },
    });
  }

  // 2. Quantum Models
  const quantum_models: QuantumConfigRequest[] = [];

  if (state.selectedModels.vqc) {
    quantum_models.push({
      model_id: 'vqc',
      enabled: true,
      n_qubits: Number(state.vqc.n_qubits),
      circuit_depth: Number(state.vqc.circuit_depth),
      entanglement: state.vqc.entanglement,
      rotation_gates: state.vqc.rotation_gates,
      feature_encoding: state.vqc.feature_encoding,
      optimizer: state.vqc.optimizer,
      learning_rate: Number(state.vqc.learning_rate),
      epochs: Number(state.vqc.epochs),
      batch_size: Number(state.vqc.batch_size),
      random_seed: state.vqc.random_seed ?? 42,
      device_name: state.vqc.device_name || 'default.qubit',
      regularization_c: 1.0,
    });
  }

  if (state.selectedModels.qksvm) {
    quantum_models.push({
      model_id: 'qksvm',
      enabled: true,
      n_qubits: Number(state.qksvm.n_qubits),
      circuit_depth: Number(state.qksvm.circuit_depth),
      entanglement: state.qksvm.entanglement,
      rotation_gates: state.qksvm.rotation_gates,
      feature_encoding: state.qksvm.feature_encoding,
      optimizer: 'adam', // ignored for kernel SVM but satisfies schema
      learning_rate: 0.01,
      epochs: 50,
      batch_size: 16,
      random_seed: 42,
      device_name: state.qksvm.device_name || 'default.qubit',
      regularization_c: Number(state.qksvm.regularization_c),
    });
  }

  // 3. Preprocessing Payload
  const prep = state.preprocessing;
  const preprocessingPayload: PreprocessingConfigRequest = {
    scaling: prep.scaling,
    imputation: prep.imputation,
    feature_selection_method: prep.feature_selection_method,
  };

  if (prep.feature_selection_method === 'mutual_info' || prep.feature_selection_method === 'anova_f') {
    preprocessingPayload.k_features = Number(prep.k_features);
  } else if (prep.feature_selection_method === 'correlation') {
    preprocessingPayload.correlation_threshold = Number(prep.correlation_threshold);
  } else if (prep.feature_selection_method === 'pca') {
    preprocessingPayload.k_features = Number(prep.k_features);
    preprocessingPayload.pca_variance_ratio = Number(prep.pca_variance_ratio);
  }

  // 4. Evaluation Payload & Seeds
  const seeds = resolveEvaluationSeeds(state.evaluation.n_seeds);

  return {
    experiment_name: state.experiment_name.trim(),
    name: state.experiment_name.trim(),
    description: state.description ? state.description.trim() : '',
    dataset_id: state.dataset_id,
    comparison_mode: state.comparison_mode,
    preprocessing: preprocessingPayload,
    classical_models,
    quantum_models,
    evaluation: {
      test_size: Number(state.evaluation.test_size),
      stratified: Boolean(state.evaluation.stratified),
      random_seed: Number(state.evaluation.random_seed),
      n_seeds: Number(state.evaluation.n_seeds),
      cv_folds: state.evaluation.cv_folds ? Number(state.evaluation.cv_folds) : null,
      metrics: state.evaluation.metrics,
    },
    random_seeds: seeds,
  };
}
