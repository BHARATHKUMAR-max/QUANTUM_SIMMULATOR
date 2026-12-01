// =============================================================================
// QML Benchmark Studio — Common API Types & Response Envelopes
// =============================================================================

export interface APIInfoResponse {
  title: string;
  version: string;
  description: string;
  docs_url: string;
  redoc_url: string;
  health_url: string;
  timestamp: string;
}

export interface BackendCapabilities {
  pennylane_installed?: boolean;
  pennylane_version?: string;
  default_qubit_available?: boolean;
  scikit_learn_installed?: boolean;
  scikit_learn_version?: string;
  builtin_datasets?: string[];
  classical_models?: string[];
  quantum_models?: string[];
  max_simulated_qubits?: number;
  [key: string]: unknown;
}

export interface HealthCheckResponse {
  status: 'healthy' | 'degraded' | string;
  app_name: string;
  version: string;
  python_version: string;
  environment: string;
  capabilities: BackendCapabilities;
  timestamp: string;
}

export interface ErrorDetail {
  field?: string | null;
  message: string;
  error_type?: string | null;
}

export interface ErrorResponse {
  error_code: string;
  message: string;
  status_code: number;
  details?: ErrorDetail[] | null;
  timestamp: string;
}
