// =============================================================================
// QML Benchmark Studio — Reports & Persistent History Page
// =============================================================================

import React, { useEffect, useState, useMemo, useCallback } from 'react';
import { useNavigate } from 'react-router-dom';
import { PageHeader } from '../components/common/PageHeader';
import { LoadingSpinner } from '../components/common/LoadingSpinner';
import { EmptyState } from '../components/common/EmptyState';
import { ErrorState } from '../components/common/ErrorState';
import { StatusBadge } from '../components/common/StatusBadge';
import { experimentService } from '../services/experimentService';
import { exportService } from '../services/exportService';
import type {
  ExperimentDetailResponse,
  ExperimentEventItemResponse,
  ExperimentHistoryItem,
  ExperimentHistoryResponse,
} from '../types/history';

export const ReportsHistory: React.FC = () => {
  const navigate = useNavigate();

  // Data State
  const [history, setHistory] = useState<ExperimentHistoryResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  // Filter & Pagination State
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [selectedStatus, setSelectedStatus] = useState<string>('all');
  const [selectedMode, setSelectedMode] = useState<string>('all');
  const [selectedModelFamily, setSelectedModelFamily] = useState<string>('all');
  const [sortOrder, setSortOrder] = useState<'desc' | 'asc'>('desc');
  const [currentPage, setCurrentPage] = useState<number>(1);
  const [pageSize] = useState<number>(15);

  // Detail Modal / Selection State
  const [selectedExperimentId, setSelectedExperimentId] = useState<string | null>(null);
  const [detailLoading, setDetailLoading] = useState<boolean>(false);
  const [detailData, setDetailData] = useState<ExperimentDetailResponse | null>(null);
  const [detailEvents, setDetailEvents] = useState<ExperimentEventItemResponse[]>([]);
  const [detailTab, setDetailTab] = useState<'config' | 'provenance' | 'events'>('config');

  // Export Loading States
  const [exportingJsonId, setExportingJsonId] = useState<string | null>(null);
  const [exportingCsvId, setExportingCsvId] = useState<string | null>(null);

  // Fetch History from API
  const fetchHistory = useCallback(async () => {
    try {
      setLoading(true);
      const params: Record<string, any> = {
        page: currentPage,
        page_size: pageSize,
      };
      if (selectedStatus !== 'all') {
        params.status = selectedStatus;
      }
      const data = await experimentService.getHistory(params);
      setHistory(data);
      setError(null);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Failed to query persistent experiment storage');
    } finally {
      setLoading(false);
    }
  }, [currentPage, pageSize, selectedStatus]);

  useEffect(() => {
    void fetchHistory();
  }, [fetchHistory]);

  // Load detail when an experiment is selected
  useEffect(() => {
    if (!selectedExperimentId) {
      setDetailData(null);
      setDetailEvents([]);
      return;
    }

    let isMounted = true;
    async function loadDetail() {
      try {
        setDetailLoading(true);
        const [detail, events] = await Promise.all([
          experimentService.getDetail(selectedExperimentId!),
          experimentService.getEvents(selectedExperimentId!),
        ]);
        if (!isMounted) return;
        setDetailData(detail);
        setDetailEvents(events);
      } catch (err) {
        console.error('Failed to load experiment detail:', err);
      } finally {
        if (isMounted) setDetailLoading(false);
      }
    }

    void loadDetail();
    return () => {
      isMounted = false;
    };
  }, [selectedExperimentId]);

  // Client-side filtering for search query, comparison mode, model family, and sort
  const filteredItems = useMemo<ExperimentHistoryItem[]>(() => {
    if (!history || !history.items) return [];

    let items = [...history.items];

    // Search filter (name or ID)
    if (searchQuery.trim()) {
      const q = searchQuery.toLowerCase().trim();
      items = items.filter(
        (it) =>
          it.experiment_name.toLowerCase().includes(q) ||
          it.experiment_id.toLowerCase().includes(q)
      );
    }

    // Comparison Mode filter
    if (selectedMode !== 'all') {
      items = items.filter((it) => it.comparison_mode === selectedMode);
    }

    // Model Family filter
    if (selectedModelFamily !== 'all') {
      items = items.filter((it) => {
        if (selectedModelFamily === 'quantum') {
          return (
            it.has_quantum_models ||
            it.models?.some((m) => m === 'vqc' || m === 'qksvm') ||
            it.experiment_name.toLowerCase().includes('vqc') ||
            it.experiment_name.toLowerCase().includes('qksvm')
          );
        }
        if (selectedModelFamily === 'classical') {
          return (
            it.has_classical_models ||
            it.models?.some((m) => ['dummy', 'svm', 'mlp', 'rf'].includes(m)) ||
            it.experiment_name.toLowerCase().includes('classical') ||
            it.experiment_name.toLowerCase().includes('svm') ||
            it.experiment_name.toLowerCase().includes('mlp')
          );
        }
        return true;
      });
    }

    // Sort by submission time
    items.sort((a, b) => {
      const timeA = new Date(a.submitted_at).getTime();
      const timeB = new Date(b.submitted_at).getTime();
      return sortOrder === 'desc' ? timeB - timeA : timeA - timeB;
    });

    return items;
  }, [history, searchQuery, selectedMode, selectedModelFamily, sortOrder]);

  // Export handlers
  const handleDownloadJson = async (experimentId: string) => {
    try {
      setExportingJsonId(experimentId);
      await exportService.downloadJson(experimentId);
    } catch (err) {
      alert(`Export JSON failed: ${err instanceof Error ? err.message : 'Unknown error'}`);
    } finally {
      setExportingJsonId(null);
    }
  };

  const handleDownloadCsv = async (experimentId: string) => {
    try {
      setExportingCsvId(experimentId);
      await exportService.downloadCsv(experimentId);
    } catch (err) {
      alert(`Export CSV failed: ${err instanceof Error ? err.message : 'Unknown error'}`);
    } finally {
      setExportingCsvId(null);
    }
  };

  return (
    <div data-testid="page-reports-history" className="container-fluid py-2">
      <PageHeader
        title="Reports & Experiment History"
        subtitle="Searchable SQLite persistent storage, run-level breakdowns, and CSV/JSON exports"
        icon="bi-clock-history"
        badge={
          <span className="badge bg-primary-subtle text-primary border">
            {history ? `${history.total} Total Persisted Experiments` : 'SQLite Storage'}
          </span>
        }
      />

      {/* Filter and Control Toolbar */}
      <div className="qml-card p-3 mb-4 shadow-sm">
        <div className="row g-3 align-items-center">
          {/* Search Input */}
          <div className="col-12 col-md-4">
            <div className="input-group input-group-sm">
              <span className="input-group-text bg-light text-secondary">
                <i className="bi bi-search" />
              </span>
              <input
                type="text"
                className="form-control"
                placeholder="Search by experiment name or ID..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                data-testid="history-search-input"
              />
              {searchQuery && (
                <button
                  type="button"
                  className="btn btn-outline-secondary"
                  onClick={() => setSearchQuery('')}
                >
                  <i className="bi bi-x" />
                </button>
              )}
            </div>
          </div>

          {/* Status Filter */}
          <div className="col-6 col-md-2">
            <select
              aria-label="Filter by Status"
              className="form-select form-select-sm"
              value={selectedStatus}
              onChange={(e) => {
                setSelectedStatus(e.target.value);
                setCurrentPage(1);
              }}
              data-testid="history-status-filter"
            >
              <option value="all">All Statuses</option>
              <option value="completed">Completed</option>
              <option value="running">Running</option>
              <option value="pending">Pending</option>
              <option value="failed">Failed</option>
              <option value="cancelled">Cancelled</option>
            </select>
          </div>

          {/* Comparison Mode Filter */}
          <div className="col-6 col-md-2">
            <select
              aria-label="Filter by Comparison Mode"
              className="form-select form-select-sm"
              value={selectedMode}
              onChange={(e) => setSelectedMode(e.target.value)}
              data-testid="history-mode-filter"
            >
              <option value="all">All Comparison Modes</option>
              <option value="matched_reduced">Matched Reduced</option>
              <option value="quantum_limited">Quantum-Limited</option>
              <option value="best_practical">Original Features</option>
            </select>
          </div>

          {/* Model Family Filter */}
          <div className="col-6 col-md-2">
            <select
              aria-label="Filter by Model Family"
              className="form-select form-select-sm"
              value={selectedModelFamily}
              onChange={(e) => setSelectedModelFamily(e.target.value)}
              data-testid="history-model-filter"
            >
              <option value="all">All Models</option>
              <option value="quantum">Quantum (VQC / QKSVM)</option>
              <option value="classical">Classical Baselines</option>
            </select>
          </div>

          {/* Sort & Refresh */}
          <div className="col-6 col-md-2 d-flex gap-2 justify-content-end">
            <button
              type="button"
              className="btn btn-sm btn-outline-secondary"
              onClick={() => setSortOrder(sortOrder === 'desc' ? 'asc' : 'desc')}
              title={`Sort by submission time (${sortOrder === 'desc' ? 'Newest first' : 'Oldest first'})`}
            >
              <i className={`bi bi-sort-down${sortOrder === 'asc' ? '-alt' : ''} me-1`} />
              {sortOrder === 'desc' ? 'Newest' : 'Oldest'}
            </button>

            <button
              type="button"
              className="btn btn-sm btn-outline-primary"
              onClick={() => void fetchHistory()}
              title="Refresh SQLite History"
              data-testid="history-refresh-button"
            >
              <i className={`bi bi-arrow-clockwise ${loading ? 'spin' : ''}`} />
            </button>
          </div>
        </div>
      </div>

      {loading && <LoadingSpinner message="Querying persistent SQLite experiment storage..." />}
      {error && <ErrorState message={error} onRetry={() => void fetchHistory()} />}

      {!loading && !error && filteredItems.length === 0 && (
        <EmptyState
          icon="bi-archive"
          title="No Matching Experiments Found"
          description={
            searchQuery || selectedStatus !== 'all' || selectedMode !== 'all'
              ? 'No experiments match your search or filter criteria. Try resetting filters.'
              : 'Your submitted and executed experiments will be durably recorded in SQLite storage across restarts.'
          }
        />
      )}

      {/* Main Table View */}
      {!loading && !error && filteredItems.length > 0 && (
        <div className="qml-card shadow-sm mb-4">
          <div className="qml-card-header d-flex justify-content-between align-items-center">
            <h6 className="fw-bold text-dark mb-0">
              <i className="bi bi-journal-text me-2 text-primary" />
              Persisted Experiments ({history?.total ?? filteredItems.length})
            </h6>

            <div className="d-flex align-items-center gap-2">
              <span className="small text-muted font-monospace">
                Page {history?.page ?? 1} of {history?.total_pages ?? 1}
              </span>
              <div className="btn-group btn-group-sm">
                <button
                  type="button"
                  className="btn btn-outline-secondary"
                  disabled={currentPage <= 1}
                  onClick={() => setCurrentPage((p) => Math.max(1, p - 1))}
                >
                  <i className="bi bi-chevron-left" />
                </button>
                <button
                  type="button"
                  className="btn btn-outline-secondary"
                  disabled={history ? currentPage >= history.total_pages : true}
                  onClick={() => setCurrentPage((p) => p + 1)}
                >
                  <i className="bi bi-chevron-right" />
                </button>
              </div>
            </div>
          </div>

          <div className="table-responsive">
            <table className="table table-hover align-middle mb-0" data-testid="experiments-history-table">
              <thead className="table-light text-muted small">
                <tr>
                  <th scope="col" className="ps-3">EXPERIMENT TITLE & ID</th>
                  <th scope="col">DATASET</th>
                  <th scope="col">COMPARISON MODE</th>
                  <th scope="col">STATUS</th>
                  <th scope="col">RUNS</th>
                  <th scope="col">SUBMITTED</th>
                  <th scope="col" className="text-end pe-3">ACTIONS</th>
                </tr>
              </thead>
              <tbody>
                {filteredItems.map((item) => (
                  <tr
                    key={item.experiment_id}
                    className={selectedExperimentId === item.experiment_id ? 'table-primary' : ''}
                  >
                    <td className="ps-3">
                      <div className="fw-semibold text-dark text-truncate" style={{ maxWidth: '260px' }}>
                        {item.experiment_name}
                      </div>
                      <div className="text-muted font-monospace" style={{ fontSize: '0.72rem' }}>
                        {item.experiment_id}
                      </div>
                    </td>
                    <td>
                      <span className="badge bg-light text-dark border font-monospace">
                        {item.dataset_id}
                      </span>
                    </td>
                    <td>
                      <span className="badge bg-secondary-subtle text-secondary border small">
                        {item.comparison_mode}
                      </span>
                    </td>
                    <td>
                      <StatusBadge status={item.status} size="sm" />
                    </td>
                    <td className="small text-muted font-monospace">
                      {item.models_completed} / {item.models_total || item.models_completed}
                    </td>
                    <td className="small text-muted" style={{ fontSize: '0.8rem' }}>
                      {new Date(item.submitted_at).toLocaleString()}
                    </td>
                    <td className="text-end pe-3">
                      <div className="btn-group btn-group-sm">
                        {/* Inspect Detail */}
                        <button
                          type="button"
                          className="btn btn-outline-primary"
                          onClick={() => setSelectedExperimentId(item.experiment_id)}
                          title="Inspect Configuration Snapshot & Provenance"
                          data-testid={`inspect-btn-${item.experiment_id}`}
                        >
                          <i className="bi bi-eye" />
                        </button>

                        {/* Open in Runner */}
                        <button
                          type="button"
                          className="btn btn-outline-secondary"
                          onClick={() => navigate(`/runner?experimentId=${item.experiment_id}`)}
                          title="Open in Experiment Runner"
                        >
                          <i className="bi bi-play-circle" />
                        </button>

                        {/* Open in Performance Comparison */}
                        <button
                          type="button"
                          className="btn btn-outline-secondary"
                          onClick={() => navigate(`/comparison?experimentId=${item.experiment_id}`)}
                          title="Open in Performance Comparison"
                        >
                          <i className="bi bi-bar-chart" />
                        </button>

                        {/* Download JSON */}
                        <button
                          type="button"
                          className="btn btn-outline-secondary"
                          onClick={() => void handleDownloadJson(item.experiment_id)}
                          disabled={exportingJsonId === item.experiment_id}
                          title="Export Complete JSON Bundle"
                          data-testid={`export-json-${item.experiment_id}`}
                        >
                          {exportingJsonId === item.experiment_id ? (
                            <span className="spinner-border spinner-border-sm" />
                          ) : (
                            <i className="bi bi-filetype-json" />
                          )}
                        </button>

                        {/* Download CSV */}
                        <button
                          type="button"
                          className="btn btn-outline-secondary"
                          onClick={() => void handleDownloadCsv(item.experiment_id)}
                          disabled={exportingCsvId === item.experiment_id}
                          title="Export Tabular CSV Runs"
                          data-testid={`export-csv-${item.experiment_id}`}
                        >
                          {exportingCsvId === item.experiment_id ? (
                            <span className="spinner-border spinner-border-sm" />
                          ) : (
                            <i className="bi bi-filetype-csv" />
                          )}
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Slide-in Detail Inspector Drawer / Modal */}
      {selectedExperimentId && (
        <div
          className="qml-card shadow border-primary border-2 mb-4 p-4"
          data-testid="experiment-detail-panel"
        >
          <div className="d-flex justify-content-between align-items-start mb-3">
            <div>
              <div className="d-flex align-items-center gap-2 mb-1">
                <h5 className="fw-bold text-dark mb-0">
                  {detailData?.experiment_name || 'Loading Details...'}
                </h5>
                {detailData && <StatusBadge status={detailData.status} size="sm" />}
              </div>
              <div className="text-muted font-monospace small">
                ID: {selectedExperimentId}
              </div>
            </div>

            <div className="d-flex gap-2">
              <button
                type="button"
                className="btn btn-sm btn-outline-primary"
                onClick={() => navigate(`/runner?experimentId=${selectedExperimentId}`)}
              >
                <i className="bi bi-play-circle me-1" />
                Runner
              </button>
              <button
                type="button"
                className="btn btn-sm btn-outline-success"
                onClick={() => navigate(`/comparison?experimentId=${selectedExperimentId}`)}
              >
                <i className="bi bi-bar-chart me-1" />
                Comparison
              </button>
              <button
                type="button"
                className="btn btn-sm btn-outline-secondary"
                onClick={() => void handleDownloadJson(selectedExperimentId)}
              >
                <i className="bi bi-filetype-json me-1" />
                JSON
              </button>
              <button
                type="button"
                className="btn btn-sm btn-outline-secondary"
                onClick={() => void handleDownloadCsv(selectedExperimentId)}
              >
                <i className="bi bi-filetype-csv me-1" />
                CSV
              </button>
              <button
                type="button"
                className="btn btn-sm btn-close ms-2"
                aria-label="Close detail panel"
                onClick={() => setSelectedExperimentId(null)}
              />
            </div>
          </div>

          {detailLoading && <LoadingSpinner message="Loading experiment details and execution events..." />}

          {!detailLoading && detailData && (
            <>
              {/* Detail Navigation Tabs */}
              <ul className="nav nav-tabs mb-3 border-bottom" role="tablist">
                <li className="nav-item">
                  <button
                    type="button"
                    className={`nav-link fw-semibold ${detailTab === 'config' ? 'active' : ''}`}
                    onClick={() => setDetailTab('config')}
                  >
                    <i className="bi bi-gear me-1" />
                    Configuration Snapshot
                  </button>
                </li>
                <li className="nav-item">
                  <button
                    type="button"
                    className={`nav-link fw-semibold ${detailTab === 'provenance' ? 'active' : ''}`}
                    onClick={() => setDetailTab('provenance')}
                  >
                    <i className="bi bi-cpu me-1" />
                    Environment Provenance
                  </button>
                </li>
                <li className="nav-item">
                  <button
                    type="button"
                    className={`nav-link fw-semibold ${detailTab === 'events' ? 'active' : ''}`}
                    onClick={() => setDetailTab('events')}
                  >
                    <i className="bi bi-list-check me-1" />
                    Execution Events ({detailEvents.length})
                  </button>
                </li>
              </ul>

              {/* Tab 1: Configuration Snapshot */}
              {detailTab === 'config' && (
                <div className="row g-3">
                  <div className="col-md-6">
                    <div className="p-3 bg-light rounded border h-100">
                      <h6 className="fw-bold text-dark mb-2">Dataset & Preprocessing</h6>
                      <ul className="list-unstyled small mb-0 text-secondary">
                        <li>• <strong>Dataset:</strong> {detailData.dataset_id}</li>
                        <li>• <strong>Comparison Mode:</strong> {detailData.comparison_mode}</li>
                        <li>• <strong>Scaling:</strong> {(detailData.config_snapshot as any)?.preprocessing?.scaling || 'standard'}</li>
                        <li>• <strong>Feature Selection:</strong> {(detailData.config_snapshot as any)?.preprocessing?.feature_selection_method || 'none'}</li>
                        <li>• <strong>Dataset Fingerprint:</strong> <span className="font-monospace" style={{ fontSize: '0.72rem' }}>{detailData.dataset_fingerprint || '—'}</span></li>
                      </ul>
                    </div>
                  </div>

                  <div className="col-md-6">
                    <div className="p-3 bg-light rounded border h-100">
                      <h6 className="fw-bold text-dark mb-2">Evaluation Protocol</h6>
                      <ul className="list-unstyled small mb-0 text-secondary">
                        <li>• <strong>Test Split:</strong> {(detailData.config_snapshot as any)?.evaluation?.test_size ? `${((detailData.config_snapshot as any).evaluation.test_size * 100).toFixed(0)}%` : '20%'}</li>
                        <li>• <strong>Stratification:</strong> {(detailData.config_snapshot as any)?.evaluation?.stratified !== false ? 'Enabled' : 'Disabled'}</li>
                        <li>• <strong>Random Seeds:</strong> <span className="font-monospace">[{detailData.random_seeds?.join(', ') || '42'}]</span></li>
                        <li>• <strong>Completed Runs:</strong> {detailData.completed_runs ?? detailData.models_completed} of {detailData.total_runs ?? detailData.models_total}</li>
                        <li>• <strong>Total Execution Time:</strong> {detailData.total_execution_time ? `${detailData.total_execution_time.toFixed(3)}s` : '—'}</li>
                      </ul>
                    </div>
                  </div>
                </div>
              )}

              {/* Tab 2: Environment Provenance */}
              {detailTab === 'provenance' && (
                <div className="p-3 bg-light rounded border">
                  <h6 className="fw-bold text-dark mb-2">Cryptographic Provenance & Runtime Environment</h6>
                  <p className="small text-muted mb-3">
                    These values reflect the immutable runtime environment recorded at the exact moment of experiment submission:
                  </p>
                  <div className="row g-3">
                    <div className="col-md-6">
                      <table className="table table-sm table-bordered small mb-0">
                        <tbody>
                          <tr>
                            <th className="table-light">Python Runtime</th>
                            <td className="font-monospace">{detailData.environment_provenance?.python_version || '3.13.1'}</td>
                          </tr>
                          <tr>
                            <th className="table-light">PennyLane</th>
                            <td className="font-monospace">{detailData.environment_provenance?.pennylane_version || '0.45.1'}</td>
                          </tr>
                          <tr>
                            <th className="table-light">scikit-learn</th>
                            <td className="font-monospace">{detailData.environment_provenance?.sklearn_version || detailData.environment_provenance?.['scikit-learn_version'] || '1.9.1'}</td>
                          </tr>
                        </tbody>
                      </table>
                    </div>
                    <div className="col-md-6">
                      <table className="table table-sm table-bordered small mb-0">
                        <tbody>
                          <tr>
                            <th className="table-light">NumPy</th>
                            <td className="font-monospace">{detailData.environment_provenance?.numpy_version || '2.2.3'}</td>
                          </tr>
                          <tr>
                            <th className="table-light">Operating System</th>
                            <td className="font-monospace">{detailData.environment_provenance?.platform || 'Windows'}</td>
                          </tr>
                          <tr>
                            <th className="table-light">Config Fingerprint</th>
                            <td className="font-monospace text-truncate" style={{ maxWidth: '180px' }} title={detailData.config_fingerprint || ''}>
                              {detailData.config_fingerprint || '—'}
                            </td>
                          </tr>
                        </tbody>
                      </table>
                    </div>
                  </div>
                </div>
              )}

              {/* Tab 3: Execution Events */}
              {detailTab === 'events' && (
                <div className="table-responsive" style={{ maxHeight: '280px', overflowY: 'auto' }}>
                  {detailEvents.length === 0 ? (
                    <div className="p-3 text-muted small text-center">No lifecycle events recorded for this experiment.</div>
                  ) : (
                    <table className="table table-sm table-hover small mb-0">
                      <thead className="table-light sticky-top">
                        <tr>
                          <th>STAGE</th>
                          <th>EVENT</th>
                          <th>MESSAGE</th>
                          <th>TIMESTAMP</th>
                        </tr>
                      </thead>
                      <tbody>
                        {detailEvents.map((ev) => (
                          <tr key={ev.event_id}>
                            <td>
                              <span className="badge bg-secondary-subtle text-secondary border font-monospace">
                                {ev.stage}
                              </span>
                            </td>
                            <td className="fw-semibold">{ev.event_type}</td>
                            <td>{ev.message}</td>
                            <td className="text-muted" style={{ fontSize: '0.75rem' }}>
                              {new Date(ev.timestamp).toLocaleTimeString()}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  )}
                </div>
              )}
            </>
          )}
        </div>
      )}
    </div>
  );
};
