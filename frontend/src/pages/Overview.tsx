// =============================================================================
// QML Benchmark Studio — Functional Research Overview Dashboard
// =============================================================================

import React, { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import { useApp } from '../context/AppContext';
import { StatusBadge } from '../components/common/StatusBadge';
import { EmptyState } from '../components/common/EmptyState';
import { ErrorState } from '../components/common/ErrorState';
import { experimentService } from '../services/experimentService';
import { datasetService } from '../services/datasetService';
import type { ExperimentHistoryItem } from '../types/history';
import type { BuiltinDatasetResponse } from '../types/dataset';

interface GlobalExperimentCounts {
  total: number;
  completed: number;
  running: number;
  failed: number;
}

export const Overview: React.FC = () => {
  const { health } = useApp();

  const [counts, setCounts] = useState<GlobalExperimentCounts | null>(null);
  const [countsLoading, setCountsLoading] = useState<boolean>(true);
  const [countsError, setCountsError] = useState<string | null>(null);

  const [recentExperiments, setRecentExperiments] = useState<ExperimentHistoryItem[] | null>(null);
  const [recentLoading, setRecentLoading] = useState<boolean>(true);
  const [recentError, setRecentError] = useState<string | null>(null);

  const [datasets, setDatasets] = useState<BuiltinDatasetResponse[]>([]);
  const [datasetsLoading, setDatasetsLoading] = useState<boolean>(true);
  const [datasetsError, setDatasetsError] = useState<string | null>(null);

  // Fetch summary counts by querying backend total metadata with pagination
  const fetchCounts = useCallback(async () => {
    try {
      setCountsLoading(true);
      setCountsError(null);

      // Perform parallel requests querying total count per status
      const [allRes, compRes, runRes, failRes] = await Promise.all([
        experimentService.getHistory({ page: 1, page_size: 1 }),
        experimentService.getHistory({ page: 1, page_size: 1, status: 'completed' }),
        experimentService.getHistory({ page: 1, page_size: 1, status: 'running' }),
        experimentService.getHistory({ page: 1, page_size: 1, status: 'failed' }),
      ]);

      setCounts({
        total: allRes.total,
        completed: compRes.total,
        running: runRes.total,
        failed: failRes.total,
      });
    } catch (err: unknown) {
      setCountsError(err instanceof Error ? err.message : 'Failed to retrieve experiment counts');
    } finally {
      setCountsLoading(false);
    }
  }, []);

  // Fetch recent experiments list
  const fetchRecent = useCallback(async () => {
    try {
      setRecentLoading(true);
      setRecentError(null);
      const res = await experimentService.getHistory({
        page: 1,
        page_size: 5,
        sort_by: 'submitted_at',
        sort_order: 'desc',
      });
      setRecentExperiments(res.items);
    } catch (err: unknown) {
      setRecentError(err instanceof Error ? err.message : 'Failed to load recent experiments');
    } finally {
      setRecentLoading(false);
    }
  }, []);

  // Fetch built-in dataset discovery metadata
  const fetchDatasets = useCallback(async () => {
    try {
      setDatasetsLoading(true);
      setDatasetsError(null);
      const data = await datasetService.getBuiltinDatasets();
      setDatasets(data);
    } catch (err: unknown) {
      setDatasetsError(err instanceof Error ? err.message : 'Failed to discover built-in datasets');
    } finally {
      setDatasetsLoading(false);
    }
  }, []);

  const loadAllData = useCallback(() => {
    void fetchCounts();
    void fetchRecent();
    void fetchDatasets();
  }, [fetchCounts, fetchRecent, fetchDatasets]);

  useEffect(() => {
    loadAllData();
  }, [loadAllData]);

  const currentDate = new Date().toLocaleDateString(undefined, {
    weekday: 'long',
    year: 'numeric',
    month: 'long',
    day: 'numeric',
  });

  return (
    <div data-testid="page-overview">
      {/* Welcome Section */}
      <div className="d-flex flex-wrap align-items-center justify-content-between pb-3 mb-4 border-bottom">
        <div>
          <div className="d-flex align-items-center gap-2 mb-1">
            <h1 className="h3 fw-bold text-dark mb-0">QML Benchmark Studio</h1>
            <span className="badge bg-primary-subtle text-primary border border-primary-subtle small">
              Research Platform
            </span>
          </div>
          <p className="text-muted small mb-0">
            Reproducible empirical comparison between Parameterized Quantum Circuits and Classical ML baselines •{' '}
            <span className="text-secondary fw-medium">{currentDate}</span>
          </p>
        </div>
        <div className="d-flex align-items-center gap-2 mt-3 mt-md-0">
          <Link
            to="/datasets"
            className="btn btn-outline-secondary btn-sm d-flex align-items-center gap-1.5 shadow-sm"
          >
            <i className="bi bi-database" />
            <span>Explore Datasets</span>
          </Link>
          <Link
            to="/experiments/configure"
            className="btn btn-primary btn-sm d-flex align-items-center gap-1.5 shadow-sm"
          >
            <i className="bi bi-play-circle" />
            <span>New Experiment</span>
          </Link>
        </div>
      </div>

      {/* Backend Disconnection Banner */}
      {health.status === 'disconnected' && (
        <ErrorState
          compact
          message="FastAPI backend is offline (http://127.0.0.1:8000). Start server with `python -m uvicorn backend.api.main:app`."
          onRetry={() => {
            void health.refetch();
            loadAllData();
          }}
        />
      )}

      {/* B. Four Summary Cards */}
      <div className="row g-3 mb-4" data-testid="summary-cards-section">
        {/* Card 1: Total Experiments */}
        <div className="col-12 col-sm-6 col-xl-3">
          <motion.div
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.2, delay: 0.05 }}
            className="qml-card p-3 h-100 d-flex flex-column justify-content-between"
          >
            <div className="d-flex align-items-center justify-content-between mb-2">
              <span className="text-muted small fw-semibold text-uppercase">Total Experiments</span>
              <span className="badge bg-primary-subtle text-primary p-2 rounded-3">
                <i className="bi bi-stack fs-6" />
              </span>
            </div>
            {countsLoading ? (
              <div className="placeholder-glow py-2">
                <span className="placeholder col-6 bg-secondary" />
              </div>
            ) : countsError ? (
              <div className="text-danger small">
                <i className="bi bi-exclamation-circle me-1" />
                Error loading
              </div>
            ) : (
              <div className="d-flex align-items-baseline gap-2">
                <span className="h3 fw-bold mb-0 text-dark" data-testid="total-experiments-count">
                  {counts?.total ?? 0}
                </span>
                <span className="text-muted small">persisted</span>
              </div>
            )}
          </motion.div>
        </div>

        {/* Card 2: Completed */}
        <div className="col-12 col-sm-6 col-xl-3">
          <motion.div
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.2, delay: 0.1 }}
            className="qml-card p-3 h-100 d-flex flex-column justify-content-between"
          >
            <div className="d-flex align-items-center justify-content-between mb-2">
              <span className="text-muted small fw-semibold text-uppercase">Completed Jobs</span>
              <span className="badge bg-success-subtle text-success p-2 rounded-3">
                <i className="bi bi-check-circle fs-6" />
              </span>
            </div>
            {countsLoading ? (
              <div className="placeholder-glow py-2">
                <span className="placeholder col-6 bg-secondary" />
              </div>
            ) : countsError ? (
              <div className="text-danger small">
                <i className="bi bi-exclamation-circle me-1" />
                Error loading
              </div>
            ) : (
              <div className="d-flex align-items-baseline gap-2">
                <span className="h3 fw-bold mb-0 text-dark" data-testid="completed-experiments-count">
                  {counts?.completed ?? 0}
                </span>
                <span className="text-muted small">evaluated</span>
              </div>
            )}
          </motion.div>
        </div>

        {/* Card 3: Running */}
        <div className="col-12 col-sm-6 col-xl-3">
          <motion.div
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.2, delay: 0.15 }}
            className="qml-card p-3 h-100 d-flex flex-column justify-content-between"
          >
            <div className="d-flex align-items-center justify-content-between mb-2">
              <span className="text-muted small fw-semibold text-uppercase">Active Workers</span>
              <span className="badge bg-warning-subtle text-warning p-2 rounded-3">
                <i className="bi bi-arrow-repeat fs-6" />
              </span>
            </div>
            {countsLoading ? (
              <div className="placeholder-glow py-2">
                <span className="placeholder col-6 bg-secondary" />
              </div>
            ) : countsError ? (
              <div className="text-danger small">
                <i className="bi bi-exclamation-circle me-1" />
                Error loading
              </div>
            ) : (
              <div className="d-flex align-items-baseline gap-2">
                <span className="h3 fw-bold mb-0 text-dark" data-testid="running-experiments-count">
                  {counts?.running ?? 0}
                </span>
                <span className="text-muted small">running</span>
              </div>
            )}
          </motion.div>
        </div>

        {/* Card 4: Failed */}
        <div className="col-12 col-sm-6 col-xl-3">
          <motion.div
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.2, delay: 0.2 }}
            className="qml-card p-3 h-100 d-flex flex-column justify-content-between"
          >
            <div className="d-flex align-items-center justify-content-between mb-2">
              <span className="text-muted small fw-semibold text-uppercase">Failed Jobs</span>
              <span className="badge bg-danger-subtle text-danger p-2 rounded-3">
                <i className="bi bi-x-circle fs-6" />
              </span>
            </div>
            {countsLoading ? (
              <div className="placeholder-glow py-2">
                <span className="placeholder col-6 bg-secondary" />
              </div>
            ) : countsError ? (
              <div className="text-danger small">
                <i className="bi bi-exclamation-circle me-1" />
                Error loading
              </div>
            ) : (
              <div className="d-flex align-items-baseline gap-2">
                <span className="h3 fw-bold mb-0 text-dark" data-testid="failed-experiments-count">
                  {counts?.failed ?? 0}
                </span>
                <span className="text-muted small">failed / stopped</span>
              </div>
            )}
          </motion.div>
        </div>
      </div>

      {/* C. Recent Experiments Section */}
      <div className="qml-card mb-4" data-testid="recent-experiments-card">
        <div className="qml-card-header">
          <div className="d-flex align-items-center gap-2">
            <i className="bi bi-clock-history text-secondary" />
            <h2 className="h6 fw-bold mb-0 text-dark">Recent Experiments</h2>
          </div>
          <div className="d-flex align-items-center gap-2">
            <button
              type="button"
              className="btn btn-sm btn-link text-decoration-none p-0 text-muted"
              onClick={loadAllData}
              title="Refresh recent experiments"
            >
              <i className="bi bi-arrow-clockwise fs-6" />
            </button>
            <Link to="/history" className="btn btn-sm btn-outline-secondary">
              View All History
            </Link>
          </div>
        </div>
        <div className="qml-card-body p-0">
          {recentLoading && (
            <div className="p-4 text-center">
              <div className="spinner-border spinner-border-sm text-primary me-2" role="status" />
              <span className="text-muted small">Loading recent experiments...</span>
            </div>
          )}

          {recentError && (
            <div className="p-4">
              <ErrorState
                compact
                message={recentError}
                onRetry={() => void fetchRecent()}
              />
            </div>
          )}

          {!recentLoading && !recentError && (!recentExperiments || recentExperiments.length === 0) && (
            <div className="p-4">
              <EmptyState
                icon="bi-journal-x"
                title="No Experiments Recorded"
                description="No historical experiment runs found in durable SQLite storage. Configure and submit your first benchmark."
                actionText="Configure Experiment"
                onAction={() => {}}
              />
            </div>
          )}

          {!recentLoading && !recentError && recentExperiments && recentExperiments.length > 0 && (
            <div className="table-responsive">
              <table className="table table-hover align-middle mb-0" data-testid="recent-experiments-table">
                <thead className="table-light text-muted small">
                  <tr>
                    <th scope="col" className="ps-4">EXPERIMENT TITLE / ID</th>
                    <th scope="col">DATASET</th>
                    <th scope="col">MODELS</th>
                    <th scope="col">STATUS</th>
                    <th scope="col">PROGRESS</th>
                    <th scope="col">SUBMITTED</th>
                    <th scope="col" className="text-end pe-4">ACTION</th>
                  </tr>
                </thead>
                <tbody>
                  {recentExperiments.map((item) => (
                    <tr key={item.experiment_id}>
                      <td className="ps-4">
                        <div className="fw-semibold text-dark">{item.experiment_name}</div>
                        <small className="text-muted font-monospace" style={{ fontSize: '0.75rem' }}>
                          {item.experiment_id}
                        </small>
                      </td>
                      <td>
                        <span className="badge bg-light text-dark border">
                          {item.dataset_id}
                        </span>
                      </td>
                      <td>
                        <div className="d-flex flex-wrap gap-1" style={{ maxWidth: '200px' }}>
                          {item.models && item.models.length > 0 ? (
                            item.models.map((m, idx) => (
                              <span key={idx} className="badge bg-secondary-subtle text-secondary small" style={{ fontSize: '0.7rem' }}>
                                {m}
                              </span>
                            ))
                          ) : (
                            <span className="text-muted small">—</span>
                          )}
                        </div>
                      </td>
                      <td>
                        <StatusBadge status={item.status} size="sm" />
                      </td>
                      <td>
                        <div className="d-flex align-items-center gap-2" style={{ maxWidth: '140px' }}>
                          <div className="progress flex-grow-1" style={{ height: '6px' }}>
                            <div
                              className="progress-bar bg-primary"
                              role="progressbar"
                              style={{ width: `${item.progress_percentage}%` }}
                              aria-valuenow={item.progress_percentage}
                              aria-valuemin={0}
                              aria-valuemax={100}
                            />
                          </div>
                          <span className="small text-muted font-monospace" style={{ fontSize: '0.75rem' }}>
                            {Math.round(item.progress_percentage)}%
                          </span>
                        </div>
                      </td>
                      <td className="small text-muted">
                        <div>{new Date(item.submitted_at).toLocaleDateString()}</div>
                        <small className="text-secondary">{new Date(item.submitted_at).toLocaleTimeString()}</small>
                      </td>
                      <td className="text-end pe-4">
                        <Link
                          to={`/history`}
                          className="btn btn-sm btn-outline-primary py-0.5 px-2"
                          style={{ fontSize: '0.8rem' }}
                        >
                          Details
                        </Link>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>

      {/* D. Dataset Overview Section */}
      <div className="qml-card mb-4" data-testid="datasets-overview-section">
        <div className="qml-card-header">
          <div className="d-flex align-items-center gap-2">
            <i className="bi bi-database text-primary" />
            <h2 className="h6 fw-bold mb-0 text-dark">Built-in Benchmark Datasets</h2>
          </div>
          <Link to="/datasets" className="btn btn-sm btn-outline-primary">
            Open Dataset Studio
          </Link>
        </div>
        <div className="qml-card-body">
          {datasetsLoading && (
            <div className="p-3 text-center">
              <div className="spinner-border spinner-border-sm text-primary me-2" role="status" />
              <span className="text-muted small">Loading dataset metadata...</span>
            </div>
          )}

          {datasetsError && (
            <ErrorState compact message={datasetsError} onRetry={() => void fetchDatasets()} />
          )}

          {!datasetsLoading && !datasetsError && (
            <div className="row g-3">
              {datasets.map((ds) => (
                <div key={ds.dataset_id} className="col-md-6">
                  <div className="p-3 bg-light rounded-3 border h-100 d-flex flex-column justify-content-between">
                    <div>
                      <div className="d-flex align-items-center justify-content-between mb-1">
                        <h3 className="fw-bold text-dark h6 mb-0">{ds.display_name}</h3>
                        <span className="badge bg-white text-secondary border font-monospace small">
                          {ds.dataset_id}
                        </span>
                      </div>
                      <p className="text-muted small mb-3">{ds.description}</p>
                    </div>
                    <div className="pt-2 border-top d-flex flex-wrap align-items-center justify-content-between gap-2 text-muted small">
                      <span>
                        <strong className="text-dark">{ds.sample_count}</strong> samples
                      </span>
                      <span>•</span>
                      <span>
                        <strong className="text-dark">{ds.feature_count}</strong> features
                      </span>
                      <span>•</span>
                      <span>
                        <strong className="text-dark">{ds.class_count}</strong> classes (
                        <code className="text-primary">{ds.target_name}</code>)
                      </span>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* E. Backend Capabilities Diagnostic Card */}
      <div className="qml-card">
        <div className="qml-card-header">
          <div className="d-flex align-items-center gap-2">
            <i className="bi bi-cpu text-purple" />
            <h2 className="h6 fw-bold mb-0 text-dark">Simulation Engine & Capability Telemetry</h2>
          </div>
          <span className="badge bg-light text-dark border">
            Python {health.data?.python_version || '3.11+'}
          </span>
        </div>
        <div className="qml-card-body">
          <div className="row g-3">
            <div className="col-md-4">
              <div className="p-3 bg-light rounded-3">
                <div className="text-muted small mb-1 fw-semibold">PENNYLANE SIMULATOR</div>
                <div className="fw-bold text-dark d-flex align-items-center gap-2">
                  <i className="bi bi-patch-check-fill text-success" />
                  PennyLane {health.data?.capabilities.pennylane_version ? `v${health.data.capabilities.pennylane_version}` : 'Active'}
                </div>
                <small className="text-muted">default.qubit backend (Analytical parameter-shift gradients)</small>
              </div>
            </div>
            <div className="col-md-4">
              <div className="p-3 bg-light rounded-3">
                <div className="text-muted small mb-1 fw-semibold">CLASSICAL ML ENGINES</div>
                <div className="fw-bold text-dark d-flex align-items-center gap-2">
                  <i className="bi bi-patch-check-fill text-success" />
                  Scikit-Learn {health.data?.capabilities.scikit_learn_version ? `v${health.data.capabilities.scikit_learn_version}` : 'Active'}
                </div>
                <small className="text-muted">RBF SVM, Multi-Layer Perceptron, Random Forest, Dummy</small>
              </div>
            </div>
            <div className="col-md-4">
              <div className="p-3 bg-light rounded-3">
                <div className="text-muted small mb-1 fw-semibold">SIMULATION BOUNDS</div>
                <div className="fw-bold text-dark d-flex align-items-center gap-2">
                  <i className="bi bi-shield-lock-fill text-primary" />
                  Max {health.data?.capabilities.max_simulated_qubits ?? 10} Qubits / Depth 4
                </div>
                <small className="text-muted">Analytical Heisenberg causal-cone audit verified</small>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
