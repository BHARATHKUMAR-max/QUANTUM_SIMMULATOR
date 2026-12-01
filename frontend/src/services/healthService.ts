// =============================================================================
// QML Benchmark Studio — Health & Root Service
// =============================================================================

import { apiClient } from './apiClient';
import type { APIInfoResponse, HealthCheckResponse } from '../types/common';

export const healthService = {
  /**
   * Check system health and capability diagnostics.
   * Calls /api/v1/health with fallback to /health.
   */
  async checkHealth(): Promise<HealthCheckResponse> {
    try {
      const response = await apiClient.get<HealthCheckResponse>('/api/v1/health');
      return response.data;
    } catch {
      // Fallback to root alias
      const response = await apiClient.get<HealthCheckResponse>('/health');
      return response.data;
    }
  },

  /**
   * Retrieve top-level API info from root endpoint.
   */
  async getRootInfo(): Promise<APIInfoResponse> {
    const response = await apiClient.get<APIInfoResponse>('/');
    return response.data;
  },
};
