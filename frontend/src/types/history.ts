// =============================================================================
// QML Benchmark Studio — Persistent History, Runs & Aggregates Types
// =============================================================================

import type { ExperimentErrorResponse, ExperimentState } from './experiment';

export interface ExperimentHistoryItem {
  experiment_id: string;
  experiment_name: string;
  name?: string;
  dataset_id: string;
  dataset_fingerprint?: string | null;
  comparison_mode?: string;
  status: ExperimentState;
  current_status?: ExperimentState;
  progress_percentage: number;
  progress_pct?: number;
  current_stage?: string | null;
  current_model?: string | null;
  models_completed: number;
  models_total: number;
  submitted_at: string;
  started_at?: string | null;
  completed_at?: string | null;
  total_execution_time?: number | null;
  config_fingerprint: string;
  fingerprint?: string;
  error_code?: string | null;
  models: string[];
  has_quantum_models?: boolean;
  has_classical_models?: boolean;
}

export interface ExperimentHistoryResponse {
  items: ExperimentHistoryItem[];
  total: number;
  total_count?: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface ExperimentRunItemResponse {
  run_id: string;
  experiment_id: string;
  run_number: number;
  model_name: string;
  model_family: 'classical' | 'quantum' | string;
  seed: number;
  status: 'completed' | 'failed' | 'cancelled' | string;
  metrics: Record<string, unknown>;
  confusion_matrix?: number[][] | null;
  timings: Record<string, unknown>;
  quantum_metadata?: Record<string, unknown> | null;
  trainability_metadata?: Record<string, unknown> | null;
  error_details?: Record<string, unknown> | null;
  created_at: string;
}

export interface ExperimentAggregateItemResponse {
  aggregate_id: string;
  experiment_id: string;
  model_name: string;
  model_family: 'classical' | 'quantum' | string;
  n_runs: number;
  successful_runs: number;
  failed_runs: number;
  metrics_aggregates: Record<string, { mean: number; std: number; min?: number; max?: number }>;
  aggregate_confusion_matrix?: number[][] | null;
  aggregate_timings?: Record<string, unknown> | null;
  metadata?: Record<string, unknown> | null;
  created_at: string;
}

export interface ExperimentDetailResponse {
  experiment_id: string;
  experiment_name: string;
  name?: string;
  description?: string;
  dataset_id: string;
  dataset_fingerprint?: string | null;
  comparison_mode: string;
  status: ExperimentState;
  current_status?: ExperimentState;
  progress_percentage: number;
  progress_pct?: number;
  current_stage?: string | null;
  current_model?: string | null;
  current_seed?: number | null;
  models_completed: number;
  models_total: number;
  completed_runs?: number;
  total_runs?: number;
  submitted_at: string;
  started_at?: string | null;
  completed_at?: string | null;
  total_execution_time?: number | null;
  config_snapshot: Record<string, any>;
  configuration?: Record<string, any>;
  config_fingerprint: string;
  fingerprint?: string;
  dataset_metadata?: Record<string, unknown>;
  environment_provenance?: Record<string, string>;
  random_seeds?: number[];
  message?: string | null;
  cancellation_requested?: boolean;
  cancellation_reason?: string | null;
  error_code?: string | null;
  error_details?: ExperimentErrorResponse | null;
  summary_metrics?: Record<string, unknown> | null;
}

export interface ExperimentEventItemResponse {
  event_id: string;
  experiment_id: string;
  event_type: string;
  stage?: string | null;
  message: string;
  details?: Record<string, unknown> | null;
  timestamp: string;
}

