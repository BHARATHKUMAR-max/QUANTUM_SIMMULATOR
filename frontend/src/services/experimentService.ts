// =============================================================================
// QML Benchmark Studio — Experiment Execution & History Service
// =============================================================================

import { apiClient } from './apiClient';
import type {
  ConfigValidationResponse,
  ExperimentCancellationResponse,
  ExperimentProgressResponse,
  ExperimentStatusResponse,
  ExperimentSubmissionRequest,
  ExperimentSubmissionResponse,
} from '../types/experiment';
import type {
  ExperimentAggregateItemResponse,
  ExperimentDetailResponse,
  ExperimentEventItemResponse,
  ExperimentHistoryResponse,
  ExperimentRunItemResponse,
} from '../types/history';

export interface HistoryQueryParams {
  page?: number;
  page_size?: number;
  status?: string;
  dataset_name?: string;
  sort_by?: string;
  sort_order?: 'asc' | 'desc';
}

export const experimentService = {
  /**
   * Validate proposed experiment parameters before submission.
   */
  async validateConfig(config: ExperimentSubmissionRequest): Promise<ConfigValidationResponse> {
    const response = await apiClient.post<ConfigValidationResponse>(
      '/api/v1/experiments/validate-config',
      config
    );
    return response.data;
  },

  /**
   * Submit an experiment for asynchronous execution (HTTP 202).
   */
  async submitExperiment(
    config: ExperimentSubmissionRequest
  ): Promise<ExperimentSubmissionResponse> {
    const response = await apiClient.post<ExperimentSubmissionResponse>(
      '/api/v1/experiments/run',
      config
    );
    return response.data;
  },

  /**
   * Poll real-time status and telemetry for an experiment.
   */
  async getStatus(experimentId: string): Promise<ExperimentStatusResponse> {
    const response = await apiClient.get<ExperimentStatusResponse>(
      `/api/v1/experiments/${experimentId}/status`
    );
    return response.data;
  },

  /**
   * Retrieve lightweight progress telemetry (stage, seed, percentage).
   */
  async getProgress(experimentId: string): Promise<ExperimentProgressResponse> {
    const response = await apiClient.get<ExperimentProgressResponse>(
      `/api/v1/experiments/${experimentId}/progress`
    );
    return response.data;
  },

  /**
   * Retrieve immutable configuration snapshot.
   */
  async getSnapshot(experimentId: string): Promise<Record<string, unknown>> {
    const response = await apiClient.get<Record<string, unknown>>(
      `/api/v1/experiments/${experimentId}/config`
    );
    return response.data;
  },

  /**
   * Retrieve persistent execution lifecycle events.
   */
  async getEvents(experimentId: string): Promise<ExperimentEventItemResponse[]> {
    const response = await apiClient.get<ExperimentEventItemResponse[]>(
      `/api/v1/experiments/${experimentId}/events`
    );
    return response.data;
  },

  /**
   * Request cooperative cancellation of a pending or running experiment.
   */
  async cancelExperiment(
    experimentId: string,
    reason?: string
  ): Promise<ExperimentCancellationResponse> {
    const response = await apiClient.post<ExperimentCancellationResponse>(
      `/api/v1/experiments/${experimentId}/cancel`,
      reason ? { cancellation_reason: reason } : {}
    );
    return response.data;
  },

  /**
   * Retrieve paginated history of executed experiments.
   */
  async getHistory(params?: HistoryQueryParams): Promise<ExperimentHistoryResponse> {
    const response = await apiClient.get<ExperimentHistoryResponse>('/api/v1/experiments/history', {
      params,
    });
    return response.data;
  },

  /**
   * Retrieve full metadata and details for a single experiment from storage.
   */
  async getDetail(experimentId: string): Promise<ExperimentDetailResponse> {
    const response = await apiClient.get<ExperimentDetailResponse>(
      `/api/v1/experiments/${experimentId}`
    );
    return response.data;
  },

  /**
   * Retrieve individual evaluation runs/folds for an experiment.
   */
  async getRuns(experimentId: string, modelName?: string): Promise<ExperimentRunItemResponse[]> {
    const response = await apiClient.get<ExperimentRunItemResponse[]>(
      `/api/v1/experiments/${experimentId}/runs`,
      { params: modelName ? { model_name: modelName } : undefined }
    );
    return response.data;
  },

  /**
   * Retrieve aggregate summary statistics per model for an experiment.
   */
  async getAggregates(experimentId: string): Promise<ExperimentAggregateItemResponse[]> {
    const response = await apiClient.get<ExperimentAggregateItemResponse[]>(
      `/api/v1/experiments/${experimentId}/aggregates`
    );
    return response.data;
  },
};
