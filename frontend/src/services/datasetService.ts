// =============================================================================
// QML Benchmark Studio — Dataset Operations Service
// =============================================================================

import { apiClient, uploadFile } from './apiClient';
import type {
  BuiltinDatasetResponse,
  DatasetDeleteResponse,
  DatasetMetadata,
  DatasetProfileRequest,
  DatasetProfileResponse,
  DatasetUploadResponse,
  DatasetValidationRequest,
  DatasetValidationResponse,
  TargetSelectionRequest,
  TargetSelectionResponse,
} from '../types/dataset';

export const datasetService = {
  /**
   * Discover available built-in benchmark datasets (Breast Cancer, Wine).
   */
  async getBuiltinDatasets(): Promise<BuiltinDatasetResponse[]> {
    const response = await apiClient.get<BuiltinDatasetResponse[]>('/api/v1/datasets/builtin');
    return response.data;
  },

  /**
   * Upload a custom CSV dataset.
   */
  async uploadDataset(
    file: File,
    onProgress?: (progressEvent: { loaded: number; total?: number }) => void
  ): Promise<DatasetUploadResponse> {
    const formData = new FormData();
    formData.append('file', file);
    return uploadFile<DatasetUploadResponse>('/api/v1/datasets/upload', formData, onProgress);
  },

  /**
   * Retrieve structured metadata for a dataset by ID.
   */
  async getDatasetMetadata(datasetId: string): Promise<DatasetMetadata> {
    const response = await apiClient.get<DatasetMetadata>(`/api/v1/datasets/${datasetId}`);
    return response.data;
  },

  /**
   * Validate a dataset against CSV validation rules.
   */
  async validateDataset(req: DatasetValidationRequest): Promise<DatasetValidationResponse> {
    const response = await apiClient.post<DatasetValidationResponse>('/api/v1/datasets/validate', req);
    return response.data;
  },

  /**
   * Compute comprehensive statistical profiling for a dataset.
   */
  async profileDataset(req: DatasetProfileRequest): Promise<DatasetProfileResponse> {
    const response = await apiClient.post<DatasetProfileResponse>('/api/v1/datasets/profile', req);
    return response.data;
  },

  /**
   * Set or confirm the target column for classification.
   */
  async selectTarget(req: TargetSelectionRequest): Promise<TargetSelectionResponse> {
    const response = await apiClient.post<TargetSelectionResponse>(
      '/api/v1/datasets/select-target',
      req
    );
    return response.data;
  },

  /**
   * Delete an uploaded custom dataset.
   */
  async deleteDataset(datasetId: string): Promise<DatasetDeleteResponse> {
    const response = await apiClient.delete<DatasetDeleteResponse>(
      `/api/v1/datasets/${datasetId}`
    );
    return response.data;
  },
};
