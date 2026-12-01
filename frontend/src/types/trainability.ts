// =============================================================================
// QML Benchmark Studio — Trainability Types & Interfaces
// =============================================================================

export interface TrainabilityExperimentGroup {
  group_id: string;
  title: string;
  description: string;
  milestone: string;
  trials_count: number;
  qubit_counts: number[];
  circuit_depths: number[];
  entanglement_types: string[];
  initialization_methods: string[];
  objective: string;
  observable: string;
  artifact_path: string;
  created_date: string;
}

export interface TrainabilityExperimentsResponse {
  total_groups: number;
  total_trials: number;
  total_unique_trials?: number;
  groups: TrainabilityExperimentGroup[];
}

export interface GradientTrial {
  experiment_id: string;
  configuration_id: string;
  n_qubits: number;
  depth: number;
  entanglement: string;
  initialization_index: number;
  initialization_seed: number;
  n_parameters: number;
  causally_active_count?: number | null;
  structural_zero_count?: number | null;
  structural_zero_fraction?: number | null;
  gradient_l2_norm: number;
  gradient_mean?: number | null;
  gradient_mean_abs: number;
  gradient_variance: number;
  gradient_std?: number | null;
  near_zero_fraction: number;
  active_l2_norm?: number | null;
  active_mean_abs?: number | null;
  active_variance?: number | null;
  active_near_zero_fraction?: number | null;
  objective?: string | null;
  observable?: string | null;
  initialization_distribution?: string | null;
  calculation_duration_s?: number | null;
}

export interface GradientTrialsResponse {
  total_matching: number;
  trials: GradientTrial[];
}

export interface QubitScalingPerQubitData {
  n_qubits: number;
  total_parameters: number;
  causally_active_parameters: number;
  structural_zero_parameters: number;
  structural_zero_fraction: number;
  full_gradient_metrics: {
    mean_l2_norm: number;
    std_l2_norm: number;
    mean_absolute_gradient: number;
    std_absolute_gradient: number;
    mean_within_vector_variance: number;
    std_within_vector_variance: number;
    mean_near_zero_fraction: number;
    mean_variance_across_initializations: number;
  };
  causally_active_metrics: {
    mean_l2_norm: number;
    std_l2_norm: number;
    mean_absolute_gradient: number;
    std_absolute_gradient: number;
    mean_within_vector_variance: number;
    std_within_vector_variance: number;
    mean_near_zero_fraction: number;
    mean_variance_across_initializations: number;
  };
}

export interface QubitScalingResponse {
  audit_metadata: Record<string, any>;
  per_qubit_comparison: Record<string, QubitScalingPerQubitData>;
  aggregate_statistics?: Record<string, any>;
}

export interface DepthEntanglementMatchedItem {
  depth: number;
  total_parameters: number;
  linear_active_count: number;
  circular_active_count: number;
  common_active_count: number;
  linear_matched_metrics?: Record<string, any>;
  circular_matched_metrics?: Record<string, any>;
  variance_ratio_linear_to_circular?: number;
  note?: string;
}

export interface DepthEntanglementResponse {
  audit_metadata: Record<string, any>;
  matched_comparisons_by_depth: Record<string, DepthEntanglementMatchedItem>;
  configurations: Record<string, any>;
}

export interface ConfigInitializationStats {
  config_id: string;
  n_qubits: number;
  depth: number;
  entanglement: string;
  n_trials: number;
  l2_norm_values: number[];
  variance_values: number[];
  active_variance_values: number[];
  mean_abs_values: number[];
  mean_l2_norm: number;
  std_l2_norm: number;
  mean_variance: number;
  std_variance: number;
  mean_active_variance?: number | null;
  std_active_variance?: number | null;
}

export interface InitializationAnalysisResponse {
  total_configurations: number;
  total_initializations: number;
  configurations: ConfigInitializationStats[];
}

export interface VQCEpochLossRun {
  run_id: string;
  dataset_name: string;
  seed: number;
  n_qubits: number;
  circuit_depth: number;
  entanglement: string;
  optimizer: string;
  learning_rate: number;
  epochs: number;
  batch_size: number;
  train_loss_history: number[];
  val_loss_history: number[];
  best_epoch?: number | null;
  converged?: boolean | null;
  training_duration_s?: number | null;
  final_train_loss?: number | null;
  final_val_loss?: number | null;
}

export interface VQCConvergenceResponse {
  total_runs: number;
  datasets: string[];
  runs: VQCEpochLossRun[];
}
