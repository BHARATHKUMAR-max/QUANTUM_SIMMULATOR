import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import { AxiosError, type InternalAxiosRequestConfig } from 'axios';
import { apiClient, ApiError } from '../services/apiClient';

describe('API Client & Error Normalization', () => {
  const originalAdapter = apiClient.defaults.adapter;

  beforeEach(() => {
    apiClient.defaults.adapter = originalAdapter;
  });

  afterEach(() => {
    apiClient.defaults.adapter = originalAdapter;
  });

  it('ApiError instantiates with structured fields', () => {
    const err = new ApiError({
      error_code: 'INVALID_CONFIG',
      message: 'At least one model must be enabled',
      status_code: 422,
      details: [{ field: 'classical_models', message: 'Empty list' }],
      timestamp: '2026-11-30T00:00:00Z',
    });

    expect(err.name).toBe('ApiError');
    expect(err.errorCode).toBe('INVALID_CONFIG');
    expect(err.statusCode).toBe(422);
    expect(err.message).toBe('At least one model must be enabled');
    expect(err.details).toEqual([{ field: 'classical_models', message: 'Empty list' }]);
  });

  it('handles structured API error responses from server', async () => {
    apiClient.defaults.adapter = async (config: InternalAxiosRequestConfig) => {
      const error = new AxiosError(
        'Request failed with status code 400',
        'ERR_BAD_REQUEST',
        config,
        undefined,
        {
          status: 400,
          statusText: 'Bad Request',
          headers: {},
          config,
          data: {
            error_code: 'DATASET_NOT_FOUND',
            message: 'Dataset with id "unknown" does not exist',
            details: null,
            timestamp: '2026-11-30T00:00:00Z',
          },
        }
      );
      throw error;
    };

    try {
      await apiClient.get('/api/v1/datasets/unknown');
      expect.unreachable('Should have thrown an error');
    } catch (err: unknown) {
      expect(err).toBeInstanceOf(ApiError);
      const apiErr = err as ApiError;
      expect(apiErr.errorCode).toBe('DATASET_NOT_FOUND');
      expect(apiErr.statusCode).toBe(400);
      expect(apiErr.message).toBe('Dataset with id "unknown" does not exist');
    }
  });

  it('handles generic FastAPI detail error responses', async () => {
    apiClient.defaults.adapter = async (config: InternalAxiosRequestConfig) => {
      const error = new AxiosError(
        'Request failed with status code 404',
        'ERR_BAD_REQUEST',
        config,
        undefined,
        {
          status: 404,
          statusText: 'Not Found',
          headers: {},
          config,
          data: {
            detail: 'Item not found',
          },
        }
      );
      throw error;
    };

    try {
      await apiClient.get('/api/v1/unknown');
      expect.unreachable('Should have thrown an error');
    } catch (err: unknown) {
      expect(err).toBeInstanceOf(ApiError);
      const apiErr = err as ApiError;
      expect(apiErr.statusCode).toBe(404);
      expect(apiErr.message).toBe('Item not found');
      expect(apiErr.errorCode).toBe('HTTP_404');
    }
  });

  it('handles network disconnection and timeout errors', async () => {
    apiClient.defaults.adapter = async (config: InternalAxiosRequestConfig) => {
      const error = new AxiosError(
        'Network Error: connection refused',
        'ECONNREFUSED',
        config
      );
      throw error;
    };

    try {
      await apiClient.get('/health');
      expect.unreachable('Should have thrown an error');
    } catch (err: unknown) {
      expect(err).toBeInstanceOf(ApiError);
      const apiErr = err as ApiError;
      expect(apiErr.errorCode).toBe('ECONNREFUSED');
      expect(apiErr.statusCode).toBe(0);
      expect(apiErr.message).toContain('Network Error');
    }
  });
});
