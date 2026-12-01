// =============================================================================
// QML Benchmark Studio — Performance Comparison & Empirical Analysis Page
// =============================================================================

import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import type { Data } from 'plotly.js';
import { PageHeader } from '../components/common/PageHeader';
import { EmptyState } from '../components/common/EmptyState';
import { LoadingSpinner } from '../components/common/LoadingSpinner';
import { StatusBadge } from '../components/common/StatusBadge';
import { PlotlyChart } from '../components/visualization/PlotlyChart';
import { experimentService } from '../services/experimentService';
import { resultService } from '../services/resultService';
import type {
  ExperimentDetailResponse,
  ExperimentHistoryItem,
  ExperimentRunItemResponse,
  ExperimentAggregateItemResponse,
} from '../types/history';
import type {
  ConfusionMatrixResponse,
  ExperimentResultResponse,
  MetricStat,
} from '../types/results';

export const PerformanceComparison: React.FC = () => {
  const navigate = useNavigate();
  const [searchParams, setSearchParams] = useSearchParams();

  // Completed experiments catalog for selection
  const [completedExperiments, setCompletedExperiments] = useState<ExperimentHistoryItem[]>([]);
  const [catalogLoading, setCatalogLoading] = useState<boolean>(true);
  const [catalogError, setCatalogError] = useState<string | null>(null);

  // Selected experiment IDs
  const paramExpId = searchParams.get('experimentId') || searchParams.get('id');
  const [selectedExpId, setSelectedExpId] = useState<string | null>(paramExpId);

  // Active experiment data
  const [experimentDetail, setExperimentDetail] = useState<ExperimentDetailResponse | null>(null);
  const [experimentResult, setExperimentResult] = useState<ExperimentResultResponse | null>(null);
  const [runs, setRuns] = useState<ExperimentRunItemResponse[]>([]);
  const [aggregates, setAggregates] = useState<ExperimentAggregateItemResponse[]>([]);
  const [confusionMatrices, setConfusionMatrices] = useState<Record<string, number[][]>>({});

  const [dataLoading, setDataLoading] = useState<boolean>(false);
  const [dataError, setDataError] = useState<string | null>(null);

  // Active model selected for Confusion Matrix inspection
  const [selectedMatrixModel, setSelectedMatrixModel] = useState<string>('');
  const [runsOpen, setRunsOpen] = useState<boolean>(false);

  // ---------------------------------------------------------------------------
  // 1. Fetch Completed Experiments Catalog
  // ---------------------------------------------------------------------------
  const fetchCompletedCatalog = useCallback(async () => {
    try {
      setCatalogLoading(true);
      setCatalogError(null);
      const res = await experimentService.getHistory({
        status: 'completed',
        page: 1,
        page_size: 50,
        sort_by: 'submitted_at',
        sort_order: 'desc',
      });
      setCompletedExperiments(res.items);

      // Auto-select first completed experiment if none in URL
      if (!paramExpId && res.items.length > 0) {
        const firstId = res.items[0].experiment_id;
        setSelectedExpId(firstId);
        setSearchParams({ experimentId: firstId });
      }
    } catch (err) {
      setCatalogError(
        err instanceof Error ? err.message : 'Failed to retrieve completed experiments.'
      );
    } finally {
      setCatalogLoading(false);
    }
  }, [paramExpId, setSearchParams]);

  useEffect(() => {
    fetchCompletedCatalog();
  }, [fetchCompletedCatalog]);

  // Sync selectedExpId with URL param
  useEffect(() => {
    if (paramExpId && paramExpId !== selectedExpId) {
      setSelectedExpId(paramExpId);
    }
  }, [paramExpId, selectedExpId]);

  // ---------------------------------------------------------------------------
  // 2. Load Selected Experiment Performance Data
  // ---------------------------------------------------------------------------
  const loadExperimentData = useCallback(async (expId: string) => {
    try {
      setDataLoading(true);
      setDataError(null);

      const [detailRes, resultRes, runsRes, aggsRes, cmRes] = await Promise.all([
        experimentService.getDetail(expId).catch(() => null),
        resultService.getResults(expId).catch(() => null),
        experimentService.getRuns(expId).catch(() => []),
        experimentService.getAggregates(expId).catch(() => []),
        resultService.getConfusionMatrix(expId).catch(() => ({ experiment_id: expId, confusion_matrices: {} } as ConfusionMatrixResponse)),
      ]);

      if (!resultRes && !detailRes) {
        throw new Error(`No persisted performance results found for experiment ${expId}.`);
      }

      setExperimentDetail(detailRes);
      setExperimentResult(resultRes);
      setRuns(runsRes);
      setAggregates(aggsRes);

      const matrices = cmRes.confusion_matrices || {};
      setConfusionMatrices(matrices);

      // Pick first model for confusion matrix viewer
      const availableModels = Object.keys(matrices);
      if (availableModels.length > 0) {
        setSelectedMatrixModel(availableModels[0]);
      } else if (resultRes?.models && resultRes.models.length > 0) {
        setSelectedMatrixModel(resultRes.models[0]);
      } else {
        setSelectedMatrixModel('');
      }
    } catch (err) {
      setDataError(
        err instanceof Error ? err.message : `Failed to load experiment data for ${expId}.`
      );
    } finally {
      setDataLoading(false);
    }
  }, []);

  useEffect(() => {
    if (selectedExpId) {
      loadExperimentData(selectedExpId);
    }
  }, [selectedExpId, loadExperimentData]);

  // Handle dropdown selection change
  const handleSelectExperiment = (expId: string) => {
    setSelectedExpId(expId);
    setSearchParams({ experimentId: expId });
  };

  // ---------------------------------------------------------------------------
  // 3. Comparison Mode Scientific Interpretation
  // ---------------------------------------------------------------------------
  const comparisonMode = experimentDetail?.comparison_mode || 'matched_reduced';

  const formatComparisonMode = (mode: string) => {
    switch (mode) {
      case 'matched_reduced':
        return {
          title: 'Matched Reduced Features (Fair Comparison)',
          badgeClass: 'bg-primary-subtle text-primary-emphasis border border-primary-subtle',
          description:
            'All classical and quantum models receive an identical reduced feature representation (N = Qubits) fitted exclusively on training data to ensure strict informational parity.',
        };
      case 'quantum_limited':
        return {
          title: 'Quantum-Limited Features (Strict Dimensionality)',
          badgeClass: 'bg-warning-subtle text-warning-emphasis border border-warning-subtle',
          description:
            'Both classical baselines and quantum models are strictly restricted to the quantum-compatible dimensionality ceiling determined by the number of simulated qubits.',
        };
      case 'best_practical':
        return {
          title: 'Original Features (Best Practical)',
          badgeClass: 'bg-secondary-subtle text-secondary-emphasis border border-secondary-subtle',
          description:
            'Classical models evaluate on the complete original feature matrix (best practical baseline), while quantum models receive compatible reduced features via PCA.',
        };
      default:
        return {
          title: mode,
          badgeClass: 'bg-light text-dark border',
          description: 'Comparison mode configuration.',
        };
    }
  };

  const modeInfo = formatComparisonMode(comparisonMode);

  // ---------------------------------------------------------------------------
  // 4. Model Metric Row Consolidation
  // ---------------------------------------------------------------------------
  interface UnifiedModelRow {
    modelName: string;
    modelFamily: 'classical' | 'quantum';
    nRuns: number;
    accuracy?: MetricStat;
    balancedAccuracy?: MetricStat;
    precisionMacro?: MetricStat;
    recallMacro?: MetricStat;
    f1Macro?: MetricStat;
    f1Weighted?: MetricStat;
    rocAuc?: MetricStat;
    trainTimeSeconds?: MetricStat;
    inferenceTimeSeconds?: MetricStat;
    preprocessingTimeSeconds?: MetricStat;
    totalTimeSeconds?: MetricStat;
    kernelMatrixTimeSeconds?: MetricStat;
  }

  const modelRows: UnifiedModelRow[] = useMemo(() => {
    const rowsMap = new Map<string, UnifiedModelRow>();

    // 1. Ingest from persisted aggregates table if available
    aggregates.forEach((agg) => {
      const metricsAgg = agg.metrics_aggregates || {};
      const isQuantum =
        agg.model_family === 'quantum' ||
        ['vqc', 'qksvm'].includes(agg.model_name.toLowerCase());

      rowsMap.set(agg.model_name, {
        modelName: agg.model_name,
        modelFamily: isQuantum ? 'quantum' : 'classical',
        nRuns: agg.successful_runs || agg.n_runs || 1,
        accuracy: metricsAgg.accuracy,
        balancedAccuracy: metricsAgg.balanced_accuracy,
        precisionMacro: metricsAgg.precision_macro,
        recallMacro: metricsAgg.recall_macro,
        f1Macro: metricsAgg.f1_macro,
        f1Weighted: metricsAgg.f1_weighted,
        rocAuc: metricsAgg.roc_auc,
        trainTimeSeconds: metricsAgg.train_time_seconds,
        inferenceTimeSeconds: metricsAgg.inference_time_seconds,
        preprocessingTimeSeconds: metricsAgg.preprocessing_time_seconds,
        totalTimeSeconds: metricsAgg.total_time_seconds,
        kernelMatrixTimeSeconds: isQuantum && agg.model_name.toLowerCase() === 'qksvm' ? metricsAgg.kernel_matrix_time_seconds : undefined,
      });
    });

    // 2. Augment / Fallback from experimentResult.model_results
    if (experimentResult?.model_results) {
      Object.entries(experimentResult.model_results).forEach(([mName, mData]) => {
        if (!rowsMap.has(mName)) {
          const isQuantum =
            mData.model_family === 'quantum' ||
            mData.model_type === 'quantum' ||
            ['vqc', 'qksvm'].includes(mName.toLowerCase());

          const aggs = mData.aggregates || {};
          const nRuns = mData.n_runs || mData.runs?.length || 1;

          rowsMap.set(mName, {
            modelName: mName,
            modelFamily: isQuantum ? 'quantum' : 'classical',
            nRuns,
            accuracy: aggs.accuracy,
            balancedAccuracy: aggs.balanced_accuracy,
            precisionMacro: aggs.precision_macro,
            recallMacro: aggs.recall_macro,
            f1Macro: aggs.f1_macro,
            f1Weighted: aggs.f1_weighted,
            rocAuc: aggs.roc_auc,
            trainTimeSeconds: aggs.train_time_seconds,
            inferenceTimeSeconds: aggs.inference_time_seconds,
            preprocessingTimeSeconds: aggs.preprocessing_time_seconds,
            totalTimeSeconds: aggs.total_time_seconds,
            kernelMatrixTimeSeconds: isQuantum && mName.toLowerCase() === 'qksvm' ? aggs.kernel_matrix_time_seconds : undefined,
          });
        }
      });
    }

    return Array.from(rowsMap.values()).sort((a, b) => {
      // Classical baselines first, then quantum models
      if (a.modelFamily !== b.modelFamily) {
        return a.modelFamily === 'classical' ? -1 : 1;
      }
      return a.modelName.localeCompare(b.modelName);
    });
  }, [aggregates, experimentResult]);

  // Helper to format metric stat: Mean ± Std Dev or single value
  const formatStat = (stat?: MetricStat | null, nRuns = 1) => {
    if (!stat || stat.mean === null || stat.mean === undefined || isNaN(stat.mean)) {
      return <span className="text-muted">—</span>;
    }
    const hasStd =
      nRuns > 1 &&
      stat.std !== null &&
      stat.std !== undefined &&
      !isNaN(stat.std) &&
      stat.std > 0;

    return (
      <span className="font-monospace">
        {stat.mean.toFixed(3)}
        {hasStd && (
          <span className="text-muted extra-small ms-1">
            &plusmn;{stat.std.toFixed(3)}
          </span>
        )}
      </span>
    );
  };

  // Helper to format timings in seconds
  const formatTiming = (stat?: MetricStat | null, nRuns = 1) => {
    if (!stat || stat.mean === null || stat.mean === undefined || isNaN(stat.mean)) {
      return <span className="text-muted">—</span>;
    }
    const hasStd =
      nRuns > 1 &&
      stat.std !== null &&
      stat.std !== undefined &&
      !isNaN(stat.std) &&
      stat.std > 0;

    return (
      <span className="font-monospace">
        {stat.mean >= 0.01 ? stat.mean.toFixed(3) : stat.mean.toExponential(2)}s
        {hasStd && (
          <span className="text-muted extra-small ms-1">
            &plusmn;{stat.std.toFixed(3)}s
          </span>
        )}
      </span>
    );
  };

  // ---------------------------------------------------------------------------
  // 5. Plotly Scientific Visualizations Data
  // ---------------------------------------------------------------------------

  // Chart A: Classification Accuracy by Model (Bar with error bars)
  const accuracyChartData: Data[] = useMemo(() => {
    if (modelRows.length === 0) return [];
    const classical = modelRows.filter((r) => r.modelFamily === 'classical');
    const quantum = modelRows.filter((r) => r.modelFamily === 'quantum');

    const traces: Data[] = [];

    if (classical.length > 0) {
      traces.push({
        x: classical.map((r) => r.modelName.toUpperCase()),
        y: classical.map((r) => r.accuracy?.mean ?? 0),
        error_y: {
          type: 'data',
          array: classical.map((r) => (r.nRuns > 1 ? r.accuracy?.std ?? 0 : 0)),
          visible: true,
          color: '#475569',
        },
        type: 'bar',
        name: 'Classical Baselines',
        marker: { color: '#3b82f6' },
      });
    }

    if (quantum.length > 0) {
      traces.push({
        x: quantum.map((r) => r.modelName.toUpperCase()),
        y: quantum.map((r) => r.accuracy?.mean ?? 0),
        error_y: {
          type: 'data',
          array: quantum.map((r) => (r.nRuns > 1 ? r.accuracy?.std ?? 0 : 0)),
          visible: true,
          color: '#475569',
        },
        type: 'bar',
        name: 'Quantum Models',
        marker: { color: '#8b5cf6' },
      });
    }

    return traces;
  }, [modelRows]);

  // Chart B: Macro-F1 Score by Model
  const f1ChartData: Data[] = useMemo(() => {
    if (modelRows.length === 0) return [];
    return [
      {
        x: modelRows.map((r) => r.modelName.toUpperCase()),
        y: modelRows.map((r) => r.f1Macro?.mean ?? 0),
        error_y: {
          type: 'data',
          array: modelRows.map((r) => (r.nRuns > 1 ? r.f1Macro?.std ?? 0 : 0)),
          visible: true,
          color: '#64748b',
        },
        type: 'bar',
        name: 'Macro-F1 Score',
        marker: {
          color: modelRows.map((r) => (r.modelFamily === 'quantum' ? '#a855f7' : '#0284c7')),
        },
      },
    ];
  }, [modelRows]);

  // Chart C: Balanced Accuracy vs Standard Accuracy
  const balancedAccChartData: Data[] = useMemo(() => {
    if (modelRows.length === 0) return [];
    return [
      {
        x: modelRows.map((r) => r.modelName.toUpperCase()),
        y: modelRows.map((r) => r.accuracy?.mean ?? 0),
        type: 'bar',
        name: 'Standard Accuracy',
        marker: { color: '#60a5fa' },
      },
      {
        x: modelRows.map((r) => r.modelName.toUpperCase()),
        y: modelRows.map((r) => r.balancedAccuracy?.mean ?? 0),
        type: 'bar',
        name: 'Balanced Accuracy',
        marker: { color: '#f59e0b' },
      },
    ];
  }, [modelRows]);

  // Chart D: Computational Wall-Clock Time (Training vs Inference)
  const timingChartData: Data[] = useMemo(() => {
    if (modelRows.length === 0) return [];
    return [
      {
        x: modelRows.map((r) => r.modelName.toUpperCase()),
        y: modelRows.map((r) => r.trainTimeSeconds?.mean ?? 0),
        type: 'bar',
        name: 'Training Time (s)',
        marker: { color: '#10b981' },
      },
      {
        x: modelRows.map((r) => r.modelName.toUpperCase()),
        y: modelRows.map((r) => r.inferenceTimeSeconds?.mean ?? 0),
        type: 'bar',
        name: 'Inference Time (s)',
        marker: { color: '#6366f1' },
      },
    ];
  }, [modelRows]);

  // ---------------------------------------------------------------------------
  // 6. Confusion Matrix Heatmap Construction
  // ---------------------------------------------------------------------------
  const activeMatrix = selectedMatrixModel ? confusionMatrices[selectedMatrixModel] : null;

  const confusionMatrixChartData: Data[] = useMemo(() => {
    if (!activeMatrix || activeMatrix.length === 0) return [];

    const numClasses = activeMatrix.length;
    const classLabels = Array.from({ length: numClasses }, (_, i) => `Class ${i}`);

    // Create text annotations matrix
    const annotations = activeMatrix.map((row) => row.map((val) => String(val)));

    return [
      {
        z: activeMatrix,
        x: classLabels,
        y: classLabels,
        type: 'heatmap',
        colorscale: 'Blues',
        showscale: true,
        text: annotations,
        texttemplate: '%{text}',
        textfont: { color: '#0f172a', size: 14 },
      },
    ];
  }, [activeMatrix]);

  return (
    <div data-testid="page-performance-comparison" className="container-fluid px-3 py-2">
      <PageHeader
        title="Performance Comparison"
        subtitle="Empirical benchmarking: Model metric parity, repeated-run variance, timings, and confusion matrices"
        icon="bi-bar-chart-line"
        actions={
          <div className="d-flex align-items-center gap-2">
            <button
              type="button"
              className="btn btn-sm btn-outline-secondary d-flex align-items-center gap-1"
              onClick={() => {
                fetchCompletedCatalog();
                if (selectedExpId) loadExperimentData(selectedExpId);
              }}
              disabled={catalogLoading || dataLoading}
            >
              <i className={`bi bi-arrow-clockwise ${catalogLoading || dataLoading ? 'spin' : ''}`} />
              Refresh
            </button>
            <button
              type="button"
              className="btn btn-sm btn-primary d-flex align-items-center gap-1"
              onClick={() => navigate('/experiments/runner')}
            >
              <i className="bi bi-play-circle" />
              Runner Monitor
            </button>
          </div>
        }
      />

      {/* SECTION 1: Experiment Selection Bar */}
      <div className="card shadow-sm border-0 mb-3">
        <div className="card-body p-3">
          <div className="row g-3 align-items-center">
            <div className="col-12 col-md-4 col-lg-3">
              <label htmlFor="experiment-select" className="form-label small fw-bold text-uppercase text-secondary mb-1">
                Select Completed Experiment
              </label>
              <select
                id="experiment-select"
                className="form-select form-select-sm font-monospace"
                value={selectedExpId || ''}
                onChange={(e) => handleSelectExperiment(e.target.value)}
                disabled={catalogLoading || completedExperiments.length === 0}
                data-testid="experiment-selector"
              >
                {completedExperiments.length === 0 && (
                  <option value="">No completed experiments found</option>
                )}
                {completedExperiments.map((exp) => (
                  <option key={exp.experiment_id} value={exp.experiment_id}>
                    {exp.experiment_name} ({exp.experiment_id.slice(0, 8)}) &bull; {new Date(exp.submitted_at).toLocaleDateString()}
                  </option>
                ))}
              </select>
            </div>

            {experimentDetail && (
              <div className="col-12 col-md-8 col-lg-9 d-flex flex-wrap align-items-center justify-content-md-end gap-2 pt-2 pt-md-0">
                <span className="badge bg-light text-dark border p-2 font-monospace">
                  <i className="bi bi-database me-1 text-primary" />
                  Dataset: {experimentDetail.dataset_id}
                </span>
                <span className={`badge p-2 font-monospace ${modeInfo.badgeClass}`}>
                  <i className="bi bi-sliders me-1" />
                  {modeInfo.title}
                </span>
                <StatusBadge status={experimentDetail.status} />
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Loading or Error States */}
      {catalogLoading && completedExperiments.length === 0 ? (
        <div className="card shadow-sm border-0 p-5 text-center my-3">
          <LoadingSpinner message="Loading completed experiment catalog..." />
        </div>
      ) : catalogError ? (
        <div className="alert alert-danger shadow-sm mb-3">
          <i className="bi bi-exclamation-triangle me-2" />
          {catalogError}
        </div>
      ) : completedExperiments.length === 0 ? (
        <div className="card shadow-sm border-0 p-5 text-center my-3">
          <EmptyState
            icon="bi-clipboard-data"
            title="No Completed Experiments"
            description="Run an experiment to completion from the Experiment Runner before comparing empirical benchmarks."
            actionText="Go to Runner"
            onAction={() => navigate('/experiments/runner')}
          />
        </div>
      ) : dataLoading && !experimentResult ? (
        <div className="card shadow-sm border-0 p-5 text-center my-3">
          <LoadingSpinner message="Calculating empirical metrics and timings..." />
        </div>
      ) : dataError ? (
        <div className="alert alert-danger shadow-sm mb-3">
          <i className="bi bi-exclamation-triangle me-2" />
          {dataError}
        </div>
      ) : (
        <>
          {/* SECTION 2: Comparison Mode Scientific Fairness Callout */}
          <div className="card shadow-sm border-0 mb-3 bg-light" data-testid="comparison-mode-banner">
            <div className="card-body p-3">
              <div className="d-flex align-items-start gap-2">
                <i className="bi bi-info-circle-fill text-primary fs-5 mt-1" />
                <div>
                  <div className="fw-bold text-dark small text-uppercase">
                    Scientific Comparison Semantics: {modeInfo.title}
                  </div>
                  <p className="small text-muted mb-0">{modeInfo.description}</p>
                </div>
              </div>
            </div>
          </div>

          {/* SECTION 3: Standard Classification Metrics Comparison Table */}
          <div className="card shadow-sm border-0 mb-4" data-testid="metrics-table-card">
            <div className="card-header bg-white border-bottom py-3 d-flex align-items-center justify-content-between">
              <div className="d-flex align-items-center gap-2">
                <i className="bi bi-table text-primary" />
                <h3 className="h6 fw-bold text-dark mb-0 text-uppercase">
                  Empirical Classification Metrics (Mean &plusmn; Sample Std Dev, ddof=1)
                </h3>
              </div>
              <span className="small text-muted font-monospace">
                Evaluated across {modelRows.length} models
              </span>
            </div>

            <div className="table-responsive">
              <table className="table table-hover align-middle mb-0" style={{ fontSize: '0.84rem' }}>
                <thead className="table-light">
                  <tr>
                    <th style={{ minWidth: '160px' }}>Model</th>
                    <th className="text-center" style={{ width: '80px' }}>Family</th>
                    <th className="text-center" style={{ width: '60px' }}>Runs</th>
                    <th className="text-end">Accuracy</th>
                    <th className="text-end">Balanced Acc</th>
                    <th className="text-end">Macro-F1</th>
                    <th className="text-end">Weighted-F1</th>
                    <th className="text-end">Precision (M)</th>
                    <th className="text-end">Recall (M)</th>
                    <th className="text-end">ROC-AUC</th>
                  </tr>
                </thead>
                <tbody>
                  {modelRows.length === 0 ? (
                    <tr>
                      <td colSpan={10} className="text-center py-4 text-muted">
                        No model metrics available for this experiment.
                      </td>
                    </tr>
                  ) : (
                    modelRows.map((row) => (
                      <tr key={row.modelName}>
                        <td className="fw-semibold text-dark font-monospace">
                          {row.modelName}
                        </td>
                        <td className="text-center">
                          <span
                            className={`badge ${
                              row.modelFamily === 'quantum'
                                ? 'bg-purple-subtle text-purple border'
                                : 'bg-primary-subtle text-primary border'
                            } extra-small`}
                            style={{
                              backgroundColor: row.modelFamily === 'quantum' ? '#f3e8ff' : '#e0f2fe',
                              color: row.modelFamily === 'quantum' ? '#7e22ce' : '#0369a1',
                            }}
                          >
                            {row.modelFamily}
                          </span>
                        </td>
                        <td className="text-center text-muted font-monospace">{row.nRuns}</td>
                        <td className="text-end">{formatStat(row.accuracy, row.nRuns)}</td>
                        <td className="text-end">{formatStat(row.balancedAccuracy, row.nRuns)}</td>
                        <td className="text-end fw-semibold text-primary">
                          {formatStat(row.f1Macro, row.nRuns)}
                        </td>
                        <td className="text-end">{formatStat(row.f1Weighted, row.nRuns)}</td>
                        <td className="text-end">{formatStat(row.precisionMacro, row.nRuns)}</td>
                        <td className="text-end">{formatStat(row.recallMacro, row.nRuns)}</td>
                        <td className="text-end">{formatStat(row.rocAuc, row.nRuns)}</td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
            <div className="card-footer bg-white border-top py-2 text-muted extra-small">
              Note: Sample standard deviations (&plusmn;s) are displayed only for repeated seeds (N &ge; 2). Null or missing metrics are preserved as &mdash; to avoid statistical fabrication.
            </div>
          </div>

          {/* SECTION 4: Scientific Visualizations (Plotly Grid) */}
          <div className="row g-3 mb-4">
            <div className="col-12 col-lg-6">
              <PlotlyChart
                title="Classification Accuracy by Model (with &plusmn;1&sigma; Error Bars)"
                data={accuracyChartData}
                layout={{
                  yaxis: { title: { text: 'Accuracy' }, range: [0, 1.05] },
                  xaxis: { title: { text: 'Model' } },
                  barmode: 'group',
                }}
                height={360}
              />
            </div>
            <div className="col-12 col-lg-6">
              <PlotlyChart
                title="Macro-F1 Score Comparison"
                data={f1ChartData}
                layout={{
                  yaxis: { title: { text: 'Macro-F1 Score' }, range: [0, 1.05] },
                  xaxis: { title: { text: 'Model' } },
                }}
                height={360}
              />
            </div>
            <div className="col-12 col-lg-6">
              <PlotlyChart
                title="Standard Accuracy vs. Balanced Accuracy (Imbalance Sensitivity)"
                data={balancedAccChartData}
                layout={{
                  yaxis: { title: { text: 'Score' }, range: [0, 1.05] },
                  xaxis: { title: { text: 'Model' } },
                  barmode: 'group',
                }}
                height={360}
              />
            </div>
            <div className="col-12 col-lg-6">
              <PlotlyChart
                title="Computational Cost: Training vs. Inference Latency (Seconds)"
                data={timingChartData}
                layout={{
                  yaxis: { title: { text: 'Seconds (Wall-Clock)' } },
                  xaxis: { title: { text: 'Model' } },
                  barmode: 'group',
                }}
                height={360}
              />
            </div>
          </div>

          {/* SECTION 5: Confusion Matrix Inspection & Heatmap */}
          <div className="card shadow-sm border-0 mb-4" data-testid="confusion-matrix-card">
            <div className="card-header bg-white border-bottom py-3 d-flex flex-wrap align-items-center justify-content-between gap-2">
              <div className="d-flex align-items-center gap-2">
                <i className="bi bi-grid-3x3 text-primary" />
                <h3 className="h6 fw-bold text-dark mb-0 text-uppercase">
                  Confusion Matrix Inspection
                </h3>
              </div>

              {/* Model Selector Tabs for Confusion Matrix */}
              <div className="d-flex flex-wrap gap-1">
                {Object.keys(confusionMatrices).map((mName) => (
                  <button
                    key={mName}
                    type="button"
                    className={`btn btn-sm py-1 px-3 ${
                      selectedMatrixModel === mName ? 'btn-primary' : 'btn-outline-secondary bg-light'
                    }`}
                    style={{ fontSize: '0.78rem' }}
                    onClick={() => setSelectedMatrixModel(mName)}
                    data-testid={`cm-model-tab-${mName}`}
                  >
                    {mName}
                  </button>
                ))}
              </div>
            </div>

            <div className="card-body p-4">
              {Object.keys(confusionMatrices).length === 0 || !activeMatrix ? (
                <div className="py-4 text-center text-muted small">
                  <i className="bi bi-grid-3x3 fs-3 d-block mb-2 text-secondary" />
                  No confusion matrix available for this model.
                </div>
              ) : (
                <div className="row align-items-center">
                  <div className="col-12 col-md-7 col-lg-8">
                    <PlotlyChart
                      title={`Confusion Matrix: ${selectedMatrixModel.toUpperCase()}`}
                      data={confusionMatrixChartData}
                      layout={{
                        xaxis: { title: { text: 'Predicted Class Label' }, side: 'bottom' },
                        yaxis: { title: { text: 'True Ground-Truth Class Label' }, autorange: 'reversed' },
                        margin: { l: 80, r: 40, t: 40, b: 60 },
                      }}
                      height={320}
                    />
                  </div>
                  <div className="col-12 col-md-5 col-lg-4">
                    <div className="p-3 bg-light rounded-3 border">
                      <h4 className="h6 fw-bold text-dark mb-2">Matrix Properties</h4>
                      <ul className="list-unstyled extra-small text-muted mb-0">
                        <li className="mb-2">
                          <strong>Model:</strong> {selectedMatrixModel}
                        </li>
                        <li className="mb-2">
                          <strong>Dimension:</strong> {activeMatrix.length} &times; {activeMatrix[0]?.length || 0} classes
                        </li>
                        <li className="mb-2">
                          <strong>Total Test Samples:</strong>{' '}
                          {activeMatrix.reduce((acc, row) => acc + row.reduce((rAcc, cell) => rAcc + cell, 0), 0)}
                        </li>
                        <li>
                          <strong>Diagonal (Correct Predictions):</strong>{' '}
                          {activeMatrix.reduce((acc, row, idx) => acc + (row[idx] || 0), 0)}
                        </li>
                      </ul>
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* SECTION 6: Computational Cost & Timing Breakdown */}
          <div className="card shadow-sm border-0 mb-4" data-testid="computational-cost-card">
            <div className="card-header bg-white border-bottom py-3">
              <div className="d-flex align-items-center gap-2">
                <i className="bi bi-clock-history text-primary" />
                <h3 className="h6 fw-bold text-dark mb-0 text-uppercase">
                  Computational Cost Analysis (Wall-Clock Seconds)
                </h3>
              </div>
            </div>

            <div className="table-responsive">
              <table className="table table-hover align-middle mb-0" style={{ fontSize: '0.84rem' }}>
                <thead className="table-light">
                  <tr>
                    <th>Model</th>
                    <th>Family</th>
                    <th className="text-end">Preprocessing Time</th>
                    <th className="text-end">Model Fitting / Train</th>
                    <th className="text-end">Inference Time</th>
                    <th className="text-end">Quantum Kernel Construction</th>
                    <th className="text-end fw-bold">Total Duration</th>
                  </tr>
                </thead>
                <tbody>
                  {modelRows.map((row) => (
                    <tr key={row.modelName}>
                      <td className="fw-semibold text-dark font-monospace">{row.modelName}</td>
                      <td>
                        <span className="badge bg-light text-secondary border extra-small">
                          {row.modelFamily}
                        </span>
                      </td>
                      <td className="text-end">{formatTiming(row.preprocessingTimeSeconds, row.nRuns)}</td>
                      <td className="text-end">{formatTiming(row.trainTimeSeconds, row.nRuns)}</td>
                      <td className="text-end">{formatTiming(row.inferenceTimeSeconds, row.nRuns)}</td>
                      <td className="text-end font-monospace">
                        {row.modelName.toLowerCase() === 'qksvm' ? (
                          formatTiming(row.kernelMatrixTimeSeconds, row.nRuns)
                        ) : (
                          <span className="text-muted extra-small">
                            N/A ({row.modelFamily === 'quantum' ? 'VQC' : 'Classical'})
                          </span>
                        )}
                      </td>
                      <td className="text-end fw-bold text-dark font-monospace">
                        {formatTiming(row.totalTimeSeconds, row.nRuns)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="card-footer bg-white border-top py-2 text-muted extra-small">
              Timing definitions: Preprocessing covers column transformations and PCA. Quantum Kernel Construction applies exclusively to QKSVM and is strictly separated from scikit-learn SVC fitting time.
            </div>
          </div>

          {/* SECTION 7: Experiment Provenance & Experimental Fairness */}
          {experimentDetail && (
            <div className="card shadow-sm border-0 mb-4" data-testid="provenance-card">
              <div className="card-header bg-white border-bottom py-3">
                <div className="d-flex align-items-center gap-2">
                  <i className="bi bi-shield-check text-primary" />
                  <h3 className="h6 fw-bold text-dark mb-0 text-uppercase">
                    Experiment Fairness & Provenance Metadata
                  </h3>
                </div>
              </div>

              <div className="card-body p-4 bg-light">
                <div className="row g-3">
                  <div className="col-12 col-md-4">
                    <span className="text-muted extra-small d-block text-uppercase">Dataset Identifier</span>
                    <strong className="text-dark font-monospace">{experimentDetail.dataset_id}</strong>
                  </div>

                  <div className="col-12 col-md-4">
                    <span className="text-muted extra-small d-block text-uppercase">Dataset Fingerprint</span>
                    <code className="text-secondary extra-small text-break bg-white p-1 rounded border d-block">
                      {experimentDetail.dataset_fingerprint || '—'}
                    </code>
                  </div>

                  <div className="col-12 col-md-4">
                    <span className="text-muted extra-small d-block text-uppercase">Configuration Fingerprint</span>
                    <code className="text-primary extra-small text-break bg-white p-1 rounded border d-block">
                      {experimentDetail.config_fingerprint}
                    </code>
                  </div>

                  <div className="col-12 col-md-4">
                    <span className="text-muted extra-small d-block text-uppercase">Random Seeds</span>
                    <span className="text-dark font-monospace small">
                      {experimentDetail.random_seeds && experimentDetail.random_seeds.length > 0
                        ? `[${experimentDetail.random_seeds.join(', ')}]`
                        : '—'}
                    </span>
                  </div>

                  <div className="col-12 col-md-8">
                    <span className="text-muted extra-small d-block text-uppercase mb-1">
                      Runtime Environment Provenance
                    </span>
                    <div className="d-flex flex-wrap gap-2">
                      {experimentDetail.environment_provenance &&
                        Object.entries(experimentDetail.environment_provenance).map(([k, v]) => (
                          <span key={k} className="badge bg-white text-dark border extra-small font-monospace">
                            {k}: {v}
                          </span>
                        ))}
                    </div>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* SECTION 8: Detailed Seed Runs Breakdown (Collapsible) */}
          {runs.length > 0 && (
            <div className="card shadow-sm border-0 mb-4" data-testid="runs-breakdown-card">
              <div
                className="card-header bg-white border-bottom py-3 d-flex align-items-center justify-content-between cursor-pointer"
                onClick={() => setRunsOpen((prev) => !prev)}
              >
                <div className="d-flex align-items-center gap-2">
                  <i className="bi bi-list-nested text-primary" />
                  <h3 className="h6 fw-bold text-dark mb-0 text-uppercase">
                    Individual Seed Repetitions ({runs.length} runs)
                  </h3>
                </div>
                <i className={`bi ${runsOpen ? 'bi-chevron-up' : 'bi-chevron-down'} text-secondary`} />
              </div>

              {runsOpen && (
                <div className="table-responsive">
                  <table className="table table-hover table-sm align-middle mb-0" style={{ fontSize: '0.8rem' }}>
                    <thead className="table-light">
                      <tr>
                        <th>Run #</th>
                        <th>Model</th>
                        <th>Family</th>
                        <th>Seed</th>
                        <th className="text-end">Accuracy</th>
                        <th className="text-end">Macro-F1</th>
                        <th className="text-end">Train Time</th>
                        <th className="text-end">Inference Time</th>
                      </tr>
                    </thead>
                    <tbody>
                      {runs.map((r) => (
                        <tr key={r.run_id}>
                          <td className="font-monospace text-muted">#{r.run_number}</td>
                          <td className="fw-semibold font-monospace">{r.model_name}</td>
                          <td>
                            <span className="badge bg-light text-secondary border extra-small">
                              {r.model_family}
                            </span>
                          </td>
                          <td className="font-monospace text-primary">{r.seed}</td>
                          <td className="text-end font-monospace">
                            {r.metrics?.accuracy !== undefined && r.metrics?.accuracy !== null
                              ? Number(r.metrics.accuracy).toFixed(3)
                              : '—'}
                          </td>
                          <td className="text-end font-monospace">
                            {r.metrics?.f1_macro !== undefined && r.metrics?.f1_macro !== null
                              ? Number(r.metrics.f1_macro).toFixed(3)
                              : '—'}
                          </td>
                          <td className="text-end font-monospace">
                            {r.timings?.train_time_seconds !== undefined
                              ? `${Number(r.timings.train_time_seconds).toFixed(3)}s`
                              : '—'}
                          </td>
                          <td className="text-end font-monospace">
                            {r.timings?.inference_time_seconds !== undefined
                              ? `${Number(r.timings.inference_time_seconds).toFixed(3)}s`
                              : '—'}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}
        </>
      )}
    </div>
  );
};
