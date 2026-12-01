// =============================================================================
// QML Benchmark Studio — Experiment Runner & Real-Time Monitoring Page
// =============================================================================

import React, { useCallback, useEffect, useRef, useState } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { PageHeader } from '../components/common/PageHeader';
import { StatusBadge } from '../components/common/StatusBadge';
import { EmptyState } from '../components/common/EmptyState';
import { LoadingSpinner } from '../components/common/LoadingSpinner';
import { useApp } from '../context/AppContext';
import { experimentService } from '../services/experimentService';
import type {
  ExperimentDetailResponse,
  ExperimentEventItemResponse,
  ExperimentHistoryItem,
} from '../types/history';
import type { ExperimentCancellationResponse } from '../types/experiment';

const STATUS_FILTERS = [
  { label: 'All', value: '' },
  { label: 'Running', value: 'running' },
  { label: 'Pending', value: 'pending' },
  { label: 'Completed', value: 'completed' },
  { label: 'Failed', value: 'failed' },
  { label: 'Cancelled', value: 'cancelled' },
];

export const ExperimentRunner: React.FC = () => {
  const navigate = useNavigate();
  const [searchParams, setSearchParams] = useSearchParams();
  const { activeExperimentId, setActiveExperimentId } = useApp();

  // History list state
  const [historyItems, setHistoryItems] = useState<ExperimentHistoryItem[]>([]);
  const [totalCount, setTotalCount] = useState<number>(0);
  const [page, setPage] = useState<number>(1);
  const [pageSize] = useState<number>(10);
  const [totalPages, setTotalPages] = useState<number>(1);
  const [statusFilter, setStatusFilter] = useState<string>('');
  const [historyLoading, setHistoryLoading] = useState<boolean>(true);
  const [historyError, setHistoryError] = useState<string | null>(null);

  // Selected experiment detail state
  const selectedIdFromUrl = searchParams.get('id') || activeExperimentId || null;
  const [selectedId, setSelectedId] = useState<string | null>(selectedIdFromUrl);
  const [detail, setDetail] = useState<ExperimentDetailResponse | null>(null);
  const [events, setEvents] = useState<ExperimentEventItemResponse[]>([]);
  const [detailLoading, setDetailLoading] = useState<boolean>(false);
  const [detailError, setDetailError] = useState<string | null>(null);

  // Snapshot accordion state
  const [snapshotOpen, setSnapshotOpen] = useState<boolean>(false);

  // Cancellation state
  const [cancelling, setCancelling] = useState<boolean>(false);
  const [cancelConfirmOpen, setCancelConfirmOpen] = useState<boolean>(false);
  const [cancelFeedback, setCancelFeedback] = useState<ExperimentCancellationResponse | null>(null);
  const [cancelError, setCancelError] = useState<string | null>(null);

  // Polling ref to prevent overlapping polls
  const isPollingRef = useRef<boolean>(false);
  const pollTimerRef = useRef<number | null>(null);

  // ---------------------------------------------------------------------------
  // 1. Fetch Experiment History
  // ---------------------------------------------------------------------------
  const fetchHistory = useCallback(
    async (targetPage = page, targetFilter = statusFilter) => {
      try {
        setHistoryLoading(true);
        setHistoryError(null);
        const res = await experimentService.getHistory({
          page: targetPage,
          page_size: pageSize,
          status: targetFilter || undefined,
          sort_by: 'submitted_at',
          sort_order: 'desc',
        });
        setHistoryItems(res.items);
        setTotalCount(res.total);
        setTotalPages(res.total_pages || 1);
        setPage(res.page);

        // If no experiment currently selected and items exist, select the first one
        if (!selectedId && res.items.length > 0 && !selectedIdFromUrl) {
          const firstId = res.items[0].experiment_id;
          setSelectedId(firstId);
          setActiveExperimentId(firstId);
          setSearchParams({ id: firstId });
        }
      } catch (err) {
        setHistoryError(
          err instanceof Error ? err.message : 'Failed to retrieve experiment history.'
        );
      } finally {
        setHistoryLoading(false);
      }
    },
    [page, pageSize, statusFilter, selectedId, selectedIdFromUrl, setActiveExperimentId, setSearchParams]
  );

  useEffect(() => {
    fetchHistory();
  }, [fetchHistory]);

  // Keep selectedId in sync with URL
  useEffect(() => {
    const urlId = searchParams.get('id');
    if (urlId && urlId !== selectedId) {
      setSelectedId(urlId);
      setActiveExperimentId(urlId);
    }
  }, [searchParams, selectedId, setActiveExperimentId]);

  // ---------------------------------------------------------------------------
  // 2. Fetch Selected Experiment Details & Events
  // ---------------------------------------------------------------------------
  const fetchDetailAndEvents = useCallback(
    async (id: string, isPoll = false) => {
      if (!isPoll) {
        setDetailLoading(true);
        setDetailError(null);
      }
      try {
        const [detailData, eventsData] = await Promise.all([
          experimentService.getDetail(id),
          experimentService.getEvents(id).catch(() => []),
        ]);
        setDetail(detailData);
        setEvents(eventsData);
      } catch (err) {
        if (!isPoll) {
          setDetailError(
            err instanceof Error ? err.message : `Failed to load details for experiment ${id}.`
          );
        }
      } finally {
        if (!isPoll) {
          setDetailLoading(false);
        }
      }
    },
    []
  );

  // Trigger detail fetch when selectedId changes
  useEffect(() => {
    if (selectedId) {
      setCancelFeedback(null);
      setCancelError(null);
      fetchDetailAndEvents(selectedId, false);
    } else {
      setDetail(null);
      setEvents([]);
    }
  }, [selectedId, fetchDetailAndEvents]);

  // ---------------------------------------------------------------------------
  // 3. Polling for Active Experiments (~2 seconds)
  // ---------------------------------------------------------------------------
  useEffect(() => {
    if (pollTimerRef.current) {
      window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }

    if (!selectedId || !detail) return;

    const isTerminal = ['completed', 'failed', 'cancelled', 'interrupted'].includes(
      detail.status?.toLowerCase() || ''
    );

    if (isTerminal) return;

    pollTimerRef.current = window.setInterval(async () => {
      if (isPollingRef.current) return;
      isPollingRef.current = true;
      try {
        const statusRes = await experimentService.getStatus(selectedId);
        setDetail((prev) => {
          if (!prev) return prev;
          return {
            ...prev,
            status: statusRes.current_status,
            progress_percentage: statusRes.progress_percentage,
            current_stage: statusRes.current_stage || prev.current_stage,
            current_model: statusRes.current_model || prev.current_model,
            models_completed: statusRes.models_completed ?? prev.models_completed,
            models_total: statusRes.models_total ?? prev.models_total,
            message: statusRes.message || prev.message,
          };
        });

        // If status just transitioned to terminal, perform full refresh to update events & results
        if (
          ['completed', 'failed', 'cancelled', 'interrupted'].includes(
            statusRes.current_status?.toLowerCase() || ''
          )
        ) {
          if (pollTimerRef.current) {
            window.clearInterval(pollTimerRef.current);
            pollTimerRef.current = null;
          }
          fetchDetailAndEvents(selectedId, true);
          fetchHistory(page, statusFilter);
        }
      } catch {
        // Silently preserve state on intermittent poll network error
      } finally {
        isPollingRef.current = false;
      }
    }, 2000);

    return () => {
      if (pollTimerRef.current) {
        window.clearInterval(pollTimerRef.current);
        pollTimerRef.current = null;
      }
    };
  }, [selectedId, detail?.status, fetchDetailAndEvents, fetchHistory, page, statusFilter]);

  // ---------------------------------------------------------------------------
  // 4. Experiment Selection & Filter Handlers
  // ---------------------------------------------------------------------------
  const handleSelectExperiment = (id: string) => {
    setSelectedId(id);
    setActiveExperimentId(id);
    setSearchParams({ id });
  };

  const handleFilterChange = (filterVal: string) => {
    setStatusFilter(filterVal);
    setPage(1);
    fetchHistory(1, filterVal);
  };

  // ---------------------------------------------------------------------------
  // 5. Cooperative Cancellation Handler
  // ---------------------------------------------------------------------------
  const handleRequestCancellation = async () => {
    if (!selectedId) return;
    setCancelling(true);
    setCancelError(null);
    try {
      const res = await experimentService.cancelExperiment(
        selectedId,
        'User requested cancellation via Experiment Runner UI.'
      );
      setCancelFeedback(res);
      setCancelConfirmOpen(false);
      // Immediately refresh detail and history
      await fetchDetailAndEvents(selectedId, true);
      fetchHistory(page, statusFilter);
    } catch (err) {
      setCancelError(
        err instanceof Error ? err.message : 'Failed to request experiment cancellation.'
      );
    } finally {
      setCancelling(false);
    }
  };

  // Format comparison mode label with scientific semantics
  const formatComparisonMode = (mode?: string) => {
    switch (mode) {
      case 'matched_reduced':
        return 'Matched Reduced Features';
      case 'quantum_limited':
        return 'Quantum-Limited Features';
      case 'best_practical':
        return 'Original Features (Best Practical)';
      default:
        return mode || 'Matched Reduced';
    }
  };

  const isTerminalState = ['completed', 'failed', 'cancelled', 'interrupted'].includes(
    detail?.status?.toLowerCase() || ''
  );

  return (
    <div data-testid="page-experiment-runner" className="container-fluid px-3 py-2">
      <PageHeader
        title="Experiment Runner"
        subtitle="Live telemetry, stage tracking, model-seed progress, and cooperative cancellation"
        icon="bi-play-circle"
        actions={
          <div className="d-flex align-items-center gap-2">
            <button
              type="button"
              className="btn btn-sm btn-outline-secondary d-flex align-items-center gap-1"
              onClick={() => {
                fetchHistory();
                if (selectedId) fetchDetailAndEvents(selectedId);
              }}
              disabled={historyLoading}
              title="Refresh Experiment Catalog and Status"
            >
              <i className={`bi bi-arrow-clockwise ${historyLoading ? 'spin' : ''}`} />
              Refresh
            </button>
            <button
              type="button"
              className="btn btn-sm btn-primary d-flex align-items-center gap-1"
              onClick={() => navigate('/experiments/configure')}
            >
              <i className="bi bi-plus-circle" />
              New Experiment
            </button>
          </div>
        }
      />

      {/* Main 2-Column Layout */}
      <div className="row g-3">
        {/* =================================================================== */}
        {/* LEFT COLUMN: Experiment Catalog & Filter List                       */}
        {/* =================================================================== */}
        <div className="col-12 col-xl-5 col-xxl-4">
          <div className="card shadow-sm border-0 h-100">
            <div className="card-header bg-white border-bottom py-3">
              <div className="d-flex align-items-center justify-content-between mb-2">
                <span className="fw-bold text-dark small text-uppercase">
                  Experiment History ({totalCount})
                </span>
                <span className="badge bg-light text-secondary border">
                  Page {page} of {totalPages}
                </span>
              </div>

              {/* Status Filter Tabs */}
              <div className="d-flex flex-wrap gap-1">
                {STATUS_FILTERS.map((f) => (
                  <button
                    key={f.value}
                    type="button"
                    className={`btn btn-sm py-1 px-2 ${
                      statusFilter === f.value
                        ? 'btn-dark'
                        : 'btn-outline-secondary border-0 bg-light'
                    }`}
                    style={{ fontSize: '0.75rem' }}
                    onClick={() => handleFilterChange(f.value)}
                  >
                    {f.label}
                  </button>
                ))}
              </div>
            </div>

            {/* List Body */}
            <div className="card-body p-0" style={{ maxHeight: 'calc(100vh - 280px)', overflowY: 'auto' }}>
              {historyLoading && historyItems.length === 0 ? (
                <div className="py-5 text-center">
                  <LoadingSpinner message="Loading experiment catalog..." />
                </div>
              ) : historyError ? (
                <div className="p-3">
                  <div className="alert alert-danger small py-2 mb-0">
                    <i className="bi bi-exclamation-triangle me-1" />
                    {historyError}
                  </div>
                </div>
              ) : historyItems.length === 0 ? (
                <div className="p-4 text-center">
                  <EmptyState
                    icon="bi-inbox"
                    title="No Experiments Found"
                    description={
                      statusFilter
                        ? `No experiments found matching status filter '${statusFilter}'.`
                        : 'Submit your first experiment from the Configuration Studio.'
                    }
                    actionText="Configure Experiment"
                    onAction={() => navigate('/experiments/configure')}
                  />
                </div>
              ) : (
                <div className="list-group list-group-flush">
                  {historyItems.map((item) => {
                    const isSelected = item.experiment_id === selectedId;
                    return (
                      <button
                        key={item.experiment_id}
                        type="button"
                        className={`list-group-item list-group-item-action text-start p-3 border-bottom ${
                          isSelected ? 'bg-primary-subtle border-primary-subtle' : ''
                        }`}
                        onClick={() => handleSelectExperiment(item.experiment_id)}
                        data-testid={`experiment-item-${item.experiment_id}`}
                      >
                        <div className="d-flex align-items-start justify-content-between mb-1">
                          <span className="fw-semibold text-truncate me-2" style={{ maxWidth: '220px' }}>
                            {item.experiment_name}
                          </span>
                          <StatusBadge status={item.status} size="sm" />
                        </div>

                        <div className="d-flex align-items-center gap-2 small text-muted mb-2 font-monospace" style={{ fontSize: '0.75rem' }}>
                          <span>{item.experiment_id.slice(0, 8)}...</span>
                          <span>&bull;</span>
                          <span>{new Date(item.submitted_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}</span>
                          {item.total_execution_time !== null && item.total_execution_time !== undefined && (
                            <>
                              <span>&bull;</span>
                              <span>{Number(item.total_execution_time).toFixed(1)}s</span>
                            </>
                          )}
                        </div>

                        {/* Progress Bar in List */}
                        <div className="d-flex align-items-center justify-content-between small text-muted mb-1" style={{ fontSize: '0.72rem' }}>
                          <span>Progress</span>
                          <span className="fw-bold font-monospace">
                            {Number(item.progress_percentage || 0).toFixed(0)}%
                          </span>
                        </div>
                        <div className="progress mb-2" style={{ height: '4px' }}>
                          <div
                            className={`progress-bar ${
                              item.status === 'completed'
                                ? 'bg-success'
                                : item.status === 'failed'
                                ? 'bg-danger'
                                : item.status === 'cancelled'
                                ? 'bg-secondary'
                                : 'bg-primary'
                            }`}
                            style={{ width: `${Math.min(100, Math.max(0, item.progress_percentage || 0))}%` }}
                          />
                        </div>

                        {/* Meta Tags */}
                        <div className="d-flex flex-wrap align-items-center gap-1">
                          <span className="badge bg-light text-dark border extra-small" style={{ fontSize: '0.68rem' }}>
                            {item.dataset_id}
                          </span>
                          <span className="badge bg-light text-secondary border extra-small" style={{ fontSize: '0.68rem' }}>
                            {formatComparisonMode(item.comparison_mode)}
                          </span>
                          {item.models && item.models.length > 0 && (
                            <span className="badge bg-light text-muted border extra-small" style={{ fontSize: '0.68rem' }}>
                              {item.models.length} {item.models.length === 1 ? 'model' : 'models'}
                            </span>
                          )}
                        </div>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>

            {/* Pagination Footer */}
            {totalPages > 1 && (
              <div className="card-footer bg-white border-top py-2 d-flex align-items-center justify-content-between">
                <button
                  type="button"
                  className="btn btn-sm btn-outline-secondary"
                  disabled={page <= 1 || historyLoading}
                  onClick={() => {
                    const prev = page - 1;
                    setPage(prev);
                    fetchHistory(prev);
                  }}
                >
                  <i className="bi bi-chevron-left me-1" />
                  Prev
                </button>
                <span className="small text-muted">
                  Page {page} of {totalPages}
                </span>
                <button
                  type="button"
                  className="btn btn-sm btn-outline-secondary"
                  disabled={page >= totalPages || historyLoading}
                  onClick={() => {
                    const next = page + 1;
                    setPage(next);
                    fetchHistory(next);
                  }}
                >
                  Next
                  <i className="bi bi-chevron-right ms-1" />
                </button>
              </div>
            )}
          </div>
        </div>

        {/* =================================================================== */}
        {/* RIGHT COLUMN: Active Experiment Telemetry, Events & Controls        */}
        {/* =================================================================== */}
        <div className="col-12 col-xl-7 col-xxl-8">
          {!selectedId ? (
            <div className="card shadow-sm border-0 p-5 text-center h-100 d-flex align-items-center justify-content-center">
              <EmptyState
                icon="bi-cpu"
                title="No Experiment Selected"
                description="Select an experiment from the history list to inspect live execution telemetry, model-seed progress, and execution logs."
              />
            </div>
          ) : detailLoading && !detail ? (
            <div className="card shadow-sm border-0 p-5 text-center h-100 d-flex align-items-center justify-content-center">
              <LoadingSpinner message="Retrieving experiment telemetry..." />
            </div>
          ) : detailError ? (
            <div className="card shadow-sm border-0 p-4">
              <div className="alert alert-danger mb-0">
                <h5 className="alert-heading h6 fw-bold">
                  <i className="bi bi-exclamation-triangle me-2" />
                  Telemetry Load Failure
                </h5>
                <p className="mb-2 small">{detailError}</p>
                <button
                  type="button"
                  className="btn btn-sm btn-outline-danger"
                  onClick={() => fetchDetailAndEvents(selectedId)}
                >
                  Retry Connection
                </button>
              </div>
            </div>
          ) : detail ? (
            <div className="d-flex flex-flow-column gap-3">
              {/* Feedback Alert for Cancellation */}
              {cancelFeedback && (
                <div className="alert alert-warning alert-dismissible fade show mb-3 shadow-sm" role="alert">
                  <div className="fw-semibold">
                    <i className="bi bi-info-circle me-1" />
                    Cancellation Request Acknowledged
                  </div>
                  <div className="small">{cancelFeedback.message}</div>
                  <div className="extra-small text-muted mt-1">
                    Cooperative cancellation requested. The active model will finish its current safe execution boundary before halting.
                  </div>
                  <button
                    type="button"
                    className="btn-close"
                    aria-label="Close"
                    onClick={() => setCancelFeedback(null)}
                  />
                </div>
              )}

              {cancelError && (
                <div className="alert alert-danger alert-dismissible fade show mb-3" role="alert">
                  <div className="fw-semibold">
                    <i className="bi bi-x-circle me-1" />
                    Cancellation Error
                  </div>
                  <div className="small">{cancelError}</div>
                  <button
                    type="button"
                    className="btn-close"
                    aria-label="Close"
                    onClick={() => setCancelError(null)}
                  />
                </div>
              )}

              {/* SECTION A: Status & Telemetry Header Card */}
              <div className="card shadow-sm border-0 mb-3" data-testid="experiment-detail-panel">
                <div className="card-body p-4">
                  <div className="d-flex flex-wrap align-items-start justify-content-between gap-3 mb-4">
                    <div>
                      <div className="d-flex align-items-center gap-2 mb-1">
                        <h2 className="h5 fw-bold text-dark mb-0">{detail.experiment_name}</h2>
                        <StatusBadge status={detail.status} />
                      </div>
                      <div className="d-flex align-items-center gap-2 text-muted small font-monospace">
                        <span>ID: {detail.experiment_id}</span>
                        <button
                          type="button"
                          className="btn btn-link btn-sm text-secondary p-0"
                          onClick={() => navigator.clipboard?.writeText(detail.experiment_id)}
                          title="Copy Full UUID"
                        >
                          <i className="bi bi-copy" />
                        </button>
                      </div>
                    </div>

                    {/* Action Buttons */}
                    <div className="d-flex align-items-center gap-2">
                      {detail.status === 'completed' && (
                        <button
                          type="button"
                          className="btn btn-success d-flex align-items-center gap-2 shadow-sm"
                          onClick={() => navigate(`/comparison?experimentId=${detail.experiment_id}`)}
                          data-testid="view-results-btn"
                        >
                          <i className="bi bi-bar-chart-line-fill" />
                          <span>View Performance Results</span>
                        </button>
                      )}

                      {!isTerminalState && !detail.cancellation_requested && (
                        <button
                          type="button"
                          className="btn btn-outline-danger d-flex align-items-center gap-1"
                          onClick={() => setCancelConfirmOpen(true)}
                          disabled={cancelling}
                          data-testid="cancel-experiment-btn"
                        >
                          <i className="bi bi-stop-circle" />
                          <span>Cancel Experiment</span>
                        </button>
                      )}

                      {detail.cancellation_requested && !isTerminalState && (
                        <span className="badge bg-warning-subtle text-warning-emphasis border border-warning-subtle p-2">
                          <i className="bi bi-hourglass-split me-1 spin" />
                          Cancelling at next safe boundary...
                        </span>
                      )}
                    </div>
                  </div>

                  {/* Confirmation Modal Inline Box for Cancellation */}
                  {cancelConfirmOpen && (
                    <div className="alert alert-danger border-danger p-3 mb-4 rounded-3 shadow-sm">
                      <div className="fw-bold mb-1">
                        <i className="bi bi-exclamation-triangle-fill me-2" />
                        Confirm Experiment Cancellation
                      </div>
                      <p className="small text-dark mb-3">
                        Are you sure you want to cancel experiment <code>{detail.experiment_name}</code>?
                        The execution worker will safely conclude the current model trial and abort pending seeds.
                      </p>
                      <div className="d-flex align-items-center gap-2">
                        <button
                          type="button"
                          className="btn btn-sm btn-danger px-3"
                          onClick={handleRequestCancellation}
                          disabled={cancelling}
                        >
                          {cancelling ? (
                            <>
                              <span className="spinner-border spinner-border-sm me-1" />
                              Cancelling...
                            </>
                          ) : (
                            'Confirm Cancellation'
                          )}
                        </button>
                        <button
                          type="button"
                          className="btn btn-sm btn-outline-secondary"
                          onClick={() => setCancelConfirmOpen(false)}
                          disabled={cancelling}
                        >
                          Dismiss
                        </button>
                      </div>
                    </div>
                  )}

                  {/* Monotonic Progress Bar */}
                  <div className="mb-4">
                    <div className="d-flex align-items-center justify-content-between mb-2">
                      <span className="small text-secondary fw-semibold text-uppercase">
                        Pipeline Completion Progress
                      </span>
                      <span className="small font-monospace fw-bold fs-6">
                        {Number(detail.progress_percentage || 0).toFixed(1)}%
                      </span>
                    </div>
                    <div className="progress" style={{ height: '10px' }}>
                      <div
                        className={`progress-bar ${
                          !isTerminalState ? 'progress-bar-striped progress-bar-animated bg-primary' : 'bg-success'
                        }`}
                        role="progressbar"
                        style={{ width: `${Math.min(100, Math.max(0, detail.progress_percentage || 0))}%` }}
                        aria-valuenow={detail.progress_percentage || 0}
                        aria-valuemin={0}
                        aria-valuemax={100}
                      />
                    </div>
                    {detail.message && (
                      <div className="small text-muted mt-2 d-flex align-items-center gap-1 font-monospace">
                        <i className="bi bi-info-circle text-primary" />
                        <span>{detail.message}</span>
                      </div>
                    )}
                  </div>

                  {/* Telemetry Grid */}
                  <div className="row g-3 p-3 bg-light rounded-3 border">
                    <div className="col-6 col-md-3">
                      <span className="text-muted extra-small d-block text-uppercase">Current Model</span>
                      <strong className="text-dark font-monospace fs-6">
                        {detail.current_model || '—'}
                      </strong>
                    </div>

                    <div className="col-6 col-md-3">
                      <span className="text-muted extra-small d-block text-uppercase">Current Seed</span>
                      <strong className="text-dark font-monospace fs-6">
                        {detail.current_seed !== null && detail.current_seed !== undefined
                          ? detail.current_seed
                          : '—'}
                      </strong>
                    </div>

                    <div className="col-6 col-md-3">
                      <span className="text-muted extra-small d-block text-uppercase">Model-Seed Trials</span>
                      <strong className="text-dark font-monospace fs-6">
                        {detail.models_completed} / {detail.models_total || '—'}
                      </strong>
                    </div>

                    <div className="col-6 col-md-3">
                      <span className="text-muted extra-small d-block text-uppercase">Execution Time</span>
                      <strong className="text-dark font-monospace fs-6">
                        {detail.total_execution_time !== null && detail.total_execution_time !== undefined
                          ? `${Number(detail.total_execution_time).toFixed(1)}s`
                          : isTerminalState
                          ? '—'
                          : 'In progress...'}
                      </strong>
                    </div>
                  </div>

                  {/* Timestamps Row */}
                  <div className="d-flex flex-wrap align-items-center justify-content-between text-muted small mt-3 pt-3 border-top" style={{ fontSize: '0.78rem' }}>
                    <div>
                      <span className="fw-semibold">Submitted: </span>
                      <span>{new Date(detail.submitted_at).toLocaleString()}</span>
                    </div>
                    {detail.started_at && (
                      <div>
                        <span className="fw-semibold">Started: </span>
                        <span>{new Date(detail.started_at).toLocaleString()}</span>
                      </div>
                    )}
                    {detail.completed_at && (
                      <div>
                        <span className="fw-semibold">Completed: </span>
                        <span>{new Date(detail.completed_at).toLocaleString()}</span>
                      </div>
                    )}
                  </div>
                </div>
              </div>

              {/* SECTION B: Structured Failure Error Details (If Failed) */}
              {detail.status === 'failed' && detail.error_details && (
                <div className="card shadow-sm border-danger mb-3">
                  <div className="card-header bg-danger-subtle text-danger-emphasis py-2 px-3 fw-bold small">
                    <i className="bi bi-x-octagon-fill me-2" />
                    Structured Error Diagnostics ({detail.error_code || 'EXECUTION_FAILURE'})
                  </div>
                  <div className="card-body p-3">
                    <p className="fw-semibold text-danger mb-2 small">
                      {detail.error_details.error_message || detail.message || 'Execution error encountered.'}
                    </p>
                    {detail.error_details.exception_type && (
                      <div className="text-muted extra-small mb-1 font-monospace">
                        Exception: {detail.error_details.exception_type}
                        {detail.error_details.stage ? ` (Stage: ${detail.error_details.stage})` : ''}
                      </div>
                    )}
                    {detail.error_details.details && (
                      <details className="mt-2">
                        <summary className="small text-muted cursor-pointer">View Diagnostic Context</summary>
                        <pre className="p-2 bg-dark text-light rounded extra-small mt-1 mb-0 overflow-auto" style={{ maxHeight: '180px' }}>
                          {JSON.stringify(detail.error_details.details, null, 2)}
                        </pre>
                      </details>
                    )}
                  </div>
                </div>
              )}

              {/* SECTION C: Chronological Lifecycle Events & Logs */}
              <div className="card shadow-sm border-0 mb-3">
                <div className="card-header bg-white border-bottom py-3 d-flex align-items-center justify-content-between">
                  <div className="d-flex align-items-center gap-2">
                    <i className="bi bi-journal-text text-primary" />
                    <span className="fw-bold text-dark small text-uppercase">
                      Execution Events & Lifecycle Log ({events.length})
                    </span>
                  </div>
                  <button
                    type="button"
                    className="btn btn-sm btn-link text-secondary p-0"
                    onClick={() => fetchDetailAndEvents(selectedId, true)}
                  >
                    <i className="bi bi-arrow-clockwise me-1" />
                    Refresh Logs
                  </button>
                </div>

                <div className="card-body p-0" style={{ maxHeight: '280px', overflowY: 'auto' }}>
                  {events.length === 0 ? (
                    <div className="p-4 text-center text-muted small">
                      <i className="bi bi-clock-history fs-4 d-block mb-1 text-secondary" />
                      No persisted lifecycle events recorded yet.
                    </div>
                  ) : (
                    <div className="table-responsive">
                      <table className="table table-hover table-sm align-middle mb-0" style={{ fontSize: '0.8rem' }}>
                        <thead className="table-light">
                          <tr>
                            <th style={{ width: '150px' }}>Timestamp</th>
                            <th style={{ width: '130px' }}>Event Type</th>
                            <th style={{ width: '100px' }}>Stage</th>
                            <th>Message</th>
                          </tr>
                        </thead>
                        <tbody>
                          {events.map((ev) => (
                            <tr key={ev.event_id}>
                              <td className="text-muted font-monospace">
                                {new Date(ev.timestamp).toLocaleTimeString([], {
                                  hour: '2-digit',
                                  minute: '2-digit',
                                  second: '2-digit',
                                })}
                              </td>
                              <td>
                                <span className={`badge ${
                                  ev.event_type === 'submission'
                                    ? 'bg-info-subtle text-info-emphasis border'
                                    : ev.event_type === 'status_change'
                                    ? 'bg-primary-subtle text-primary-emphasis border'
                                    : ev.event_type === 'interrupted' || ev.event_type === 'failure'
                                    ? 'bg-danger-subtle text-danger-emphasis border'
                                    : 'bg-light text-dark border'
                                }`}>
                                  {ev.event_type}
                                </span>
                              </td>
                              <td className="text-muted font-monospace">{ev.stage || '—'}</td>
                              <td className="text-dark font-monospace text-break">{ev.message}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              </div>

              {/* SECTION D: Collapsible Configuration Snapshot & Provenance */}
              <div className="card shadow-sm border-0 mb-3">
                <div
                  className="card-header bg-white border-bottom py-3 d-flex align-items-center justify-content-between cursor-pointer"
                  onClick={() => setSnapshotOpen((prev) => !prev)}
                  data-testid="snapshot-toggle-header"
                >
                  <div className="d-flex align-items-center gap-2">
                    <i className="bi bi-file-earmark-code text-secondary" />
                    <span className="fw-bold text-dark small text-uppercase">
                      Immutable Configuration Snapshot & Provenance
                    </span>
                  </div>
                  <i className={`bi ${snapshotOpen ? 'bi-chevron-up' : 'bi-chevron-down'} text-secondary`} />
                </div>

                {snapshotOpen && (
                  <div className="card-body p-4 border-top bg-light">
                    <div className="row g-3 mb-3">
                      <div className="col-md-6">
                        <span className="text-muted extra-small d-block text-uppercase">Dataset ID</span>
                        <strong className="text-dark font-monospace">{detail.dataset_id}</strong>
                      </div>
                      <div className="col-md-6">
                        <span className="text-muted extra-small d-block text-uppercase">Comparison Mode</span>
                        <strong className="text-dark font-monospace">
                          {formatComparisonMode(detail.comparison_mode)}
                        </strong>
                      </div>
                      <div className="col-12">
                        <span className="text-muted extra-small d-block text-uppercase">SHA-256 Configuration Fingerprint</span>
                        <code className="text-primary extra-small text-break bg-white p-1 rounded border d-block">
                          {detail.config_fingerprint}
                        </code>
                      </div>
                      {detail.dataset_fingerprint && (
                        <div className="col-12">
                          <span className="text-muted extra-small d-block text-uppercase">Dataset SHA-256 Fingerprint</span>
                          <code className="text-secondary extra-small text-break bg-white p-1 rounded border d-block">
                            {detail.dataset_fingerprint}
                          </code>
                        </div>
                      )}
                    </div>

                    {/* Environment Provenance */}
                    {detail.environment_provenance && Object.keys(detail.environment_provenance).length > 0 && (
                      <div className="mb-3">
                        <span className="text-muted extra-small d-block text-uppercase mb-1">
                          Runtime Environment Provenance
                        </span>
                        <div className="d-flex flex-wrap gap-2">
                          {Object.entries(detail.environment_provenance).map(([key, val]) => (
                            <span key={key} className="badge bg-white text-dark border extra-small font-monospace">
                              {key}: {val}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}

                    {/* Raw Snapshot Viewer */}
                    <div>
                      <span className="text-muted extra-small d-block text-uppercase mb-1">
                        Canonical Configuration JSON
                      </span>
                      <pre className="p-3 bg-dark text-light rounded extra-small mb-0 overflow-auto" style={{ maxHeight: '200px' }}>
                        {JSON.stringify(detail.configuration || detail.config_snapshot, null, 2)}
                      </pre>
                    </div>
                  </div>
                )}
              </div>
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
};
