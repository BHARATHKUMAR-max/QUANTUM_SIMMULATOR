import { describe, it, expect, vi, beforeEach } from 'vitest';
import { renderHook, waitFor } from '@testing-library/react';
import { useBackendHealth } from '../hooks/useBackendHealth';
import { healthService } from '../services/healthService';
import type { HealthCheckResponse } from '../types/common';

describe('useBackendHealth Hook', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('starts in checking state and transitions to connected on success', async () => {
    const mockHealth: HealthCheckResponse = {
      status: 'healthy',
      app_name: 'QML Benchmark Studio API',
      version: '1.0.0',
      python_version: '3.11.9',
      environment: 'development',
      capabilities: {
        pennylane_installed: true,
        scikit_learn_installed: true,
        max_simulated_qubits: 10,
      },
      timestamp: '2026-11-30T00:00:00Z',
    };

    vi.spyOn(healthService, 'checkHealth').mockResolvedValueOnce(mockHealth);

    const { result } = renderHook(() => useBackendHealth(0));

    expect(result.current.status).toBe('checking');

    await waitFor(() => {
      expect(result.current.status).toBe('connected');
    });

    expect(result.current.data?.app_name).toBe('QML Benchmark Studio API');
    expect(result.current.error).toBeNull();
  });

  it('transitions to disconnected state on network error', async () => {
    vi.spyOn(healthService, 'checkHealth').mockRejectedValueOnce(
      new Error('Failed to fetch from backend')
    );

    const { result } = renderHook(() => useBackendHealth(0));

    await waitFor(() => {
      expect(result.current.status).toBe('disconnected');
    });

    expect(result.current.error).toBe('Failed to fetch from backend');
    expect(result.current.data).toBeNull();
  });

  it('allows manual refetch', async () => {
    const checkSpy = vi.spyOn(healthService, 'checkHealth').mockResolvedValue({
      status: 'healthy',
      app_name: 'QML Benchmark Studio API',
      version: '1.0.0',
      python_version: '3.11.9',
      environment: 'development',
      capabilities: {},
      timestamp: '2026-11-30T00:00:00Z',
    });

    const { result } = renderHook(() => useBackendHealth(0));

    await waitFor(() => {
      expect(result.current.status).toBe('connected');
    });

    await result.current.refetch();
    expect(checkSpy).toHaveBeenCalledTimes(2);
  });
});
