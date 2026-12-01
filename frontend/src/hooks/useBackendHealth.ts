// =============================================================================
// QML Benchmark Studio — Backend Health Monitoring Hook
// =============================================================================

import { useCallback, useEffect, useRef, useState } from 'react';
import { healthService } from '../services/healthService';
import type { HealthCheckResponse } from '../types/common';

export type HealthStatus = 'checking' | 'connected' | 'disconnected';

export interface UseBackendHealthResult {
  status: HealthStatus;
  data: HealthCheckResponse | null;
  error: string | null;
  lastChecked: Date | null;
  refetch: () => Promise<void>;
}

export function useBackendHealth(pollIntervalMs: number = 30000): UseBackendHealthResult {
  const [status, setStatus] = useState<HealthStatus>('checking');
  const [data, setData] = useState<HealthCheckResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [lastChecked, setLastChecked] = useState<Date | null>(null);
  const isMountedRef = useRef<boolean>(true);

  const check = useCallback(async () => {
    try {
      const res = await healthService.checkHealth();
      if (!isMountedRef.current) return;
      setData(res);
      setError(null);
      setStatus('connected');
      setLastChecked(new Date());
    } catch (err: unknown) {
      if (!isMountedRef.current) return;
      setData(null);
      const msg = err instanceof Error ? err.message : 'Backend unreachable';
      setError(msg);
      setStatus('disconnected');
      setLastChecked(new Date());
    }
  }, []);

  useEffect(() => {
    isMountedRef.current = true;
    void check();

    if (pollIntervalMs > 0) {
      const timer = window.setInterval(() => {
        void check();
      }, pollIntervalMs);

      return () => {
        isMountedRef.current = false;
        window.clearInterval(timer);
      };
    }

    return () => {
      isMountedRef.current = false;
    };
  }, [check, pollIntervalMs]);

  return {
    status,
    data,
    error,
    lastChecked,
    refetch: check,
  };
}
