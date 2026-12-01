// =============================================================================
// QML Benchmark Studio — Experiment Configuration, Status & Progress Types
// =============================================================================

export type ExperimentState =
  | 'pending'
  | 'validating'
  | 'queued'
  | 'running'
  | 'completed'
  | 'failed'
  | 'cancelled';

export type ComparisonMode = 'matched_reduced' | 'quantum_limited' | 'best_practical';

export type ScalingMethod = 'standard' | 'minmax' | 'robust' | 'none';
export type ImputationMethod = 'mean' | 'median' | 'most_frequent' | 'none';
export type FeatureSelectionMethod = 'none' | 'mutual_info' | 'anova_f' | 'correlation' | 'pca';

export type DummyStrategy = 'most_frequent' | 'stratified' | 'uniform' | 'prior' | 'constant';
export type SVMKernel = 'linear' | 'rbf';
export type MLPActivation = 'relu' | 'tanh' | 'logistic' | 'identity';
export type MLPSolver = 'adam' | 'sgd' | 'lbfgs';
export type RFCriterion = 'gini' | 'entropy' | 'log_loss';

export type QuantumOptimizer = 'adam' | 'cobyla';
export type EntanglementTopology = 'linear' | 'circular';
export type FeatureEncoding = 'angle' | 'zz';

// -----------------------------------------------------------------------------
// Model Hyperparameter Definitions
// -----------------------------------------------------------------------------

export interface DummyHyperparameters {
  strategy: DummyStrategy;
  random_state?: number;
  constant?: string | number | null;
}

export interface SVMHyperparameters {
  kernel: SVMKernel;
  C: number;
  gamma: 'scale' | 'auto' | number;
  probability?: boolean;
  random_state?: number;
}

export interface MLPHyperparameters {
  hidden_layer_sizes: number[];
  activation: MLPActivation;
  solver: MLPSolver;
  alpha: number;
  max_iter: number;
  learning_rate_init: number;
  random_state?: number;
}

export interface RandomForestHyperparameters {
  n_estimators: number;
  criterion: RFCriterion;
  max_depth: number | null;
  min_samples_split: number;
  min_samples_leaf: number;
  random_state?: number;
}

export interface VQCHyperparameters {
  n_qubits: number; // 2..10
  circuit_depth: number; // 1..4
  entanglement: EntanglementTopology;
  rotation_gates: string; // e.g. "RX+RY+RZ"
  feature_encoding: FeatureEncoding;
  optimizer: QuantumOptimizer;
  learning_rate: number; // 0.001..1.0
  epochs: number; // 1..200
  batch_size: number; // 1..128
  random_seed?: number;
  device_name: string;
}

export interface QKSVMHyperparameters {
  n_qubits: number; // 2..10
  circuit_depth: number; // 1..4
  entanglement: EntanglementTopology;
  rotation_gates: string;
  feature_encoding: FeatureEncoding;
  regularization_c: number; // 0.1..100.0
  device_name: string;
  max_samples: number; // default 200
}

// -----------------------------------------------------------------------------
// Backend Request Schemas (Pydantic-Compatible)
// -----------------------------------------------------------------------------

export interface ClassicalModelItem {
  model_id: 'dummy' | 'svm' | 'mlp' | 'random_forest';
  model_name?: string;
  enabled: boolean;
  hyperparameters: Record<string, unknown>;
}

export interface QuantumConfigRequest {
  model_id: 'vqc' | 'qksvm';
  enabled: boolean;
  n_qubits: number;
  circuit_depth: number;
  entanglement: EntanglementTopology;
  rotation_gates: string;
  feature_encoding: FeatureEncoding;
  optimizer: QuantumOptimizer;
  learning_rate: number;
  epochs: number;
  batch_size: number;
  random_seed?: number;
  device_name: string;
  regularization_c: number;
}

export interface PreprocessingConfigRequest {
  scaling: ScalingMethod;
  imputation: ImputationMethod;
  feature_selection_method: FeatureSelectionMethod;
  k_features?: number | null;
  correlation_threshold?: number | null;
  pca_variance_ratio?: number | null;
}

export interface EvaluationConfigRequest {
  test_size: number;
  stratified: boolean;
  random_seed: number;
  n_seeds: number;
  cv_folds?: number | null;
  metrics: string[];
}

export interface ExperimentSubmissionRequest {
  experiment_name: string;
  name?: string;
  description?: string;
  dataset_id: string;
  comparison_mode: ComparisonMode;
  preprocessing: PreprocessingConfigRequest;
  classical_models: ClassicalModelItem[];
  quantum_models: QuantumConfigRequest[];
  evaluation: EvaluationConfigRequest;
  random_seeds?: number[];
}

// -----------------------------------------------------------------------------
// Canonical Frontend Form State
// -----------------------------------------------------------------------------

export interface ExperimentFormState {
  configMode: 'simple' | 'advanced';
  experiment_name: string;
  description: string;
  dataset_id: string;
  comparison_mode: ComparisonMode;
  selectedModels: {
    dummy: boolean;
    svm: boolean;
    mlp: boolean;
    random_forest: boolean;
    vqc: boolean;
    qksvm: boolean;
  };
  dummy: DummyHyperparameters;
  svm: SVMHyperparameters;
  mlp: MLPHyperparameters;
  random_forest: RandomForestHyperparameters;
  vqc: VQCHyperparameters;
  qksvm: QKSVMHyperparameters;
  preprocessing: {
    scaling: ScalingMethod;
    imputation: ImputationMethod;
    feature_selection_method: FeatureSelectionMethod;
    k_features: number;
    correlation_threshold: number;
    pca_variance_ratio: number;
  };
  evaluation: {
    test_size: number;
    stratified: boolean;
    random_seed: number;
    n_seeds: number;
    cv_folds: number | null;
    metrics: string[];
  };
}

// -----------------------------------------------------------------------------
// API Response Definitions
// -----------------------------------------------------------------------------

export interface ConfigValidationResponse {
  valid: boolean;
  experiment_name: string;
  comparison_mode: string;
  dataset_name: string;
  models_configured: number;
  classical_count: number;
  quantum_count: number;
  message: string;
}

export interface ExperimentSubmissionResponse {
  experiment_id: string;
  status: ExperimentState;
  submitted_at: string;
  message: string;
  status_url: string;
}

export interface ExperimentProgressResponse {
  experiment_id: string;
  current_status: ExperimentState;
  progress_percentage: number;
  current_stage?: string | null;
  current_model?: string | null;
  current_seed?: number | null;
  models_completed?: number;
  models_total?: number;
  message?: string | null;
}

export interface ExperimentStatusResponse {
  experiment_id: string;
  current_status: ExperimentState;
  status?: ExperimentState;
  progress_percentage: number;
  progress_pct?: number;
  current_stage?: string | null;
  current_model?: string | null;
  models_completed?: number;
  models_total?: number;
  submitted_at?: string | null;
  started_at?: string | null;
  updated_at?: string | null;
  completed_at?: string | null;
  cancellation_requested?: boolean;
  message?: string | null;
  error_details?: ExperimentErrorResponse | null;
}

export interface ExperimentErrorResponse {
  error_code: string;
  error_message: string;
  stage?: string | null;
  model_identifier?: string | null;
  exception_type?: string | null;
  timestamp: string;
  has_partial_results: boolean;
  details?: Record<string, unknown> | null;
}

export interface ExperimentCancellationResponse {
  experiment_id: string;
  status: string;
  cancellation_requested: boolean;
  message: string;
  timestamp: string;
}
