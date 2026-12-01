// =============================================================================
// QML Benchmark Studio — Durable Exports Service
// =============================================================================

import { apiClient, downloadBlob } from './apiClient';

export const exportService = {
  /**
   * Fetch complete JSON export bundle object.
   */
  async getExportJsonBundle(experimentId: string): Promise<Record<string, unknown>> {
    const response = await apiClient.get<Record<string, unknown>>(
      `/api/v1/exports/${experimentId}/json`
    );
    return response.data;
  },

  /**
   * Trigger direct browser download of complete JSON export bundle.
   */
  async downloadJson(experimentId: string, filename?: string): Promise<void> {
    const finalName = filename || `experiment_${experimentId}_export.json`;
    await downloadBlob(`/api/v1/exports/${experimentId}/json`, finalName);
  },

  /**
   * Trigger direct browser download of CSV runs with formula injection mitigation.
   */
  async downloadCsv(
    experimentId: string,
    filename?: string,
    includeAggregates: boolean = true
  ): Promise<void> {
    const finalName = filename || `experiment_${experimentId}_runs.csv`;
    await downloadBlob(`/api/v1/exports/${experimentId}/csv`, finalName, {
      params: { include_aggregates: includeAggregates },
    });
  },
};
