// =============================================================================
// QML Benchmark Studio — Results & Metrics Service
// =============================================================================

import { apiClient } from './apiClient';
import type {
  ConfusionMatrixResponse,
  EvaluationMetricsResponse,
  ExperimentResultResponse,
} from '../types/results';

export const resultService = {
  /**
   * Retrieve complete results envelope for a completed experiment.
   */
  async getResults(experimentId: string): Promise<ExperimentResultResponse> {
    const response = await apiClient.get<ExperimentResultResponse>(`/api/v1/results/${experimentId}`);
    return response.data;
  },

  /**
   * Retrieve metric summary across evaluated models.
   */
  async getMetrics(experimentId: string, modelName?: string): Promise<EvaluationMetricsResponse> {
    const response = await apiClient.get<EvaluationMetricsResponse>(
      `/api/v1/results/${experimentId}/metrics`,
      { params: modelName ? { model_name: modelName } : undefined }
    );
    return response.data;
  },

  /**
   * Retrieve confusion matrix for models in a completed experiment.
   */
  async getConfusionMatrix(
    experimentId: string,
    modelName?: string
  ): Promise<ConfusionMatrixResponse> {
    const response = await apiClient.get<ConfusionMatrixResponse>(
      `/api/v1/results/${experimentId}/confusion-matrix`,
      { params: modelName ? { model_name: modelName } : undefined }
    );
    return response.data;
  },
};
