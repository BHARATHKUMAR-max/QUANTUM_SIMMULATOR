// =============================================================================
// QML Benchmark Studio — Experiment Results, Metrics & Confusion Matrix Types
// =============================================================================

import type { ExperimentState } from './experiment';

export interface MetricStat {
  mean: number;
  std: number;
  min?: number;
  max?: number;
  successful_runs?: number;
  failed_runs?: number;
  total_runs?: number;
}

export interface ModelMetricSummary {
  accuracy?: MetricStat;
  balanced_accuracy?: MetricStat;
  precision_macro?: MetricStat;
  precision_weighted?: MetricStat;
  recall_macro?: MetricStat;
  recall_weighted?: MetricStat;
  f1_macro?: MetricStat;
  f1_weighted?: MetricStat;
  roc_auc?: MetricStat | null;
  roc_auc_ovr?: MetricStat | null;
  [key: string]: unknown;
}

export interface ModelRunDetail {
  run_number: number;
  random_state?: number;
  seed?: number;
  accuracy?: number | null;
  balanced_accuracy?: number | null;
  precision_macro?: number | null;
  precision_weighted?: number | null;
  recall_macro?: number | null;
  recall_weighted?: number | null;
  f1_macro?: number | null;
  f1_weighted?: number | null;
  roc_auc?: number | null;
  confusion_matrix?: number[][] | null;
  train_time_seconds?: number;
  inference_time_seconds?: number;
  preprocessing_time_seconds?: number;
  total_time_seconds?: number;
  timings?: Record<string, number>;
  svm_fit_time_seconds?: number;
  kernel_matrix_time_seconds?: number;
  kernel_train_matrix_seconds?: number;
  kernel_test_matrix_seconds?: number;
  [key: string]: unknown;
}

export interface ModelResultItem {
  model_name: string;
  model_family?: 'classical' | 'quantum' | string;
  model_type?: 'classical' | 'quantum' | string;
  n_runs?: number;
  aggregates?: Record<string, MetricStat>;
  metrics?: ModelMetricSummary | Record<string, unknown>;
  runs?: ModelRunDetail[];
  confusion_matrix?: number[][] | null;
  timings?: {
    mean_train_time_seconds?: number;
    mean_inference_time_seconds?: number;
    train_time_seconds?: MetricStat;
    inference_time_seconds?: MetricStat;
    preprocessing_time_seconds?: MetricStat;
    total_time_seconds?: MetricStat;
    kernel_matrix_time_seconds?: MetricStat;
    [key: string]: unknown;
  };
  trainability?: Record<string, unknown> | null;
  status?: string;
}

export interface ExperimentResultResponse {
  experiment_id: string;
  experiment_name: string;
  dataset_id: string;
  status: ExperimentState;
  models: string[];
  model_results: Record<string, ModelResultItem>;
  results?: Record<string, ModelResultItem>;
  summary?: Record<string, unknown> | null;
  timings?: Record<string, unknown> | null;
  trainability?: Record<string, unknown> | null;
  created_at?: string;
  completed_at?: string | null;
}

export interface EvaluationMetricsResponse {
  experiment_id: string;
  status?: string;
  model_name?: string | null;
  summary?: Record<string, unknown>;
  model_results?: Record<string, unknown>;
  metrics?: Record<string, unknown>;
}

export interface ConfusionMatrixResponse {
  experiment_id: string;
  confusion_matrices?: Record<string, number[][]>;
  model_name?: string;
  matrix?: number[][];
  class_labels?: string[];
}
