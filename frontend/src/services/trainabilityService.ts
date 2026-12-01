// =============================================================================
// QML Benchmark Studio — Trainability & Gradient Landscape Service
// =============================================================================

import { apiClient } from './apiClient';
import type {
  DepthEntanglementResponse,
  GradientTrialsResponse,
  InitializationAnalysisResponse,
  QubitScalingResponse,
  TrainabilityExperimentsResponse,
  VQCConvergenceResponse,
} from '../types/trainability';

export interface GradientFilterParams {
  group?: string;
  n_qubits?: number;
  depth?: number;
  entanglement?: string;
  initialization_distribution?: string;
}

export const trainabilityService = {
  /**
   * Fetch all available trainability experiment groups.
   */
  async getExperiments(): Promise<TrainabilityExperimentsResponse> {
    const response = await apiClient.get<TrainabilityExperimentsResponse>(
      '/api/v1/trainability/experiments'
    );
    return response.data;
  },

  /**
   * Fetch gradient trial records filtered by experimental criteria.
   */
  async getGradientTrials(params?: GradientFilterParams): Promise<GradientTrialsResponse> {
    const response = await apiClient.get<GradientTrialsResponse>(
      '/api/v1/trainability/gradients',
      { params }
    );
    return response.data;
  },

  /**
   * Fetch Day 39 qubit-scaling causal cone audit and aggregate results.
   */
  async getQubitScaling(): Promise<QubitScalingResponse> {
    const response = await apiClient.get<QubitScalingResponse>(
      '/api/v1/trainability/qubit-scaling'
    );
    return response.data;
  },

  /**
   * Fetch Day 40 depth & entanglement matched-parameter audit.
   */
  async getDepthEntanglement(): Promise<DepthEntanglementResponse> {
    const response = await apiClient.get<DepthEntanglementResponse>(
      '/api/v1/trainability/depth-entanglement'
    );
    return response.data;
  },

  /**
   * Fetch repeated initialization distributions across configurations.
   */
  async getInitializationAnalysis(): Promise<InitializationAnalysisResponse> {
    const response = await apiClient.get<InitializationAnalysisResponse>(
      '/api/v1/trainability/initializations'
    );
    return response.data;
  },

  /**
   * Fetch VQC multi-epoch loss convergence histories.
   */
  async getVQCConvergence(): Promise<VQCConvergenceResponse> {
    const response = await apiClient.get<VQCConvergenceResponse>(
      '/api/v1/trainability/convergence'
    );
    return response.data;
  },
};
