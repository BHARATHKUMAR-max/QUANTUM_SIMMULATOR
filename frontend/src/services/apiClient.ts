// =============================================================================
// QML Benchmark Studio — Reusable Axios API Client
// =============================================================================

import axios, { AxiosError, type AxiosInstance, type AxiosRequestConfig } from 'axios';
import type { ErrorResponse } from '../types/common';

// Base URL: In development with Vite proxy, relative path "" routes through localhost:5173 -> localhost:8000
const BASE_URL: string = import.meta.env.VITE_API_BASE_URL ?? '';

export class ApiError extends Error {
  errorCode: string;
  statusCode: number;
  details?: unknown;
  timestamp: string;

  constructor(errorResponse: ErrorResponse) {
    super(errorResponse.message);
    this.name = 'ApiError';
    this.errorCode = errorResponse.error_code;
    this.statusCode = errorResponse.status_code;
    this.details = errorResponse.details;
    this.timestamp = errorResponse.timestamp;
  }
}

export const apiClient: AxiosInstance = axios.create({
  baseURL: BASE_URL,
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json',
    Accept: 'application/json',
  },
});

// Centralized Response Interceptor: parse standardized ErrorResponse or network error
apiClient.interceptors.response.use(
  (response) => response,
  (error: AxiosError) => {
    if (error.response?.data && typeof error.response.data === 'object') {
      const data = error.response.data as Record<string, unknown>;
      // If server returned structured ErrorResponse
      if ('error_code' in data && 'message' in data) {
        return Promise.reject(
          new ApiError({
            error_code: String(data.error_code),
            message: String(data.message),
            status_code: error.response.status,
            details: (data.details as ErrorResponse['details']) ?? null,
            timestamp: String(data.timestamp || new Date().toISOString()),
          })
        );
      }
      // If standard FastAPI detail string or list
      if ('detail' in data) {
        const detail = data.detail;
        const msg = typeof detail === 'string' ? detail : JSON.stringify(detail);
        return Promise.reject(
          new ApiError({
            error_code: `HTTP_${error.response.status}`,
            message: msg,
            status_code: error.response.status,
            details: Array.isArray(detail) ? detail : null,
            timestamp: new Date().toISOString(),
          })
        );
      }
    }

    // Network error or timeout
    const networkMessage =
      error.code === 'ECONNABORTED'
        ? 'Request timed out while connecting to QML Benchmark API.'
        : error.message || 'Network error: Unable to reach backend server.';

    return Promise.reject(
      new ApiError({
        error_code: error.code || 'NETWORK_ERROR',
        message: networkMessage,
        status_code: error.response?.status || 0,
        details: null,
        timestamp: new Date().toISOString(),
      })
    );
  }
);

// Helper for multipart/form-data file uploads (no automatic retry)
export async function uploadFile<T>(
  endpoint: string,
  formData: FormData,
  onUploadProgress?: (progressEvent: { loaded: number; total?: number }) => void
): Promise<T> {
  const response = await apiClient.post<T>(endpoint, formData, {
    headers: {
      'Content-Type': 'multipart/form-data',
    },
    onUploadProgress: (e) => {
      if (onUploadProgress) {
        onUploadProgress({ loaded: e.loaded, total: e.total });
      }
    },
  });
  return response.data;
}

// Helper to download raw blob (CSV, JSON, etc.) and trigger browser download
export async function downloadBlob(
  endpoint: string,
  filename: string,
  config?: AxiosRequestConfig
): Promise<void> {
  const response = await apiClient.get<Blob>(endpoint, {
    ...config,
    responseType: 'blob',
  });

  const contentType = response.headers['content-type'];
  const blob = new Blob([response.data], {
    type: typeof contentType === 'string' ? contentType : 'application/octet-stream',
  });
  const url = window.URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.setAttribute('download', filename);
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  window.URL.revokeObjectURL(url);
}
