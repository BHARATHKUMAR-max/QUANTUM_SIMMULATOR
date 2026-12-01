// =============================================================================
// QML Benchmark Studio — Plotly Scientific Chart Wrapper
// =============================================================================

import React, { Suspense, lazy } from 'react';
import type { Data, Layout, Config } from 'plotly.js';
import { LoadingSpinner } from '../common/LoadingSpinner';
import { EmptyState } from '../common/EmptyState';

// Lazy-load Plotly component to avoid loading heavy bundle until chart is needed
const Plot = lazy(() => import('react-plotly.js'));

export interface PlotlyChartProps {
  title?: string;
  data?: Data[];
  layout?: Partial<Layout>;
  config?: Partial<Config>;
  loading?: boolean;
  empty?: boolean;
  emptyMessage?: string;
  height?: number | string;
  className?: string;
}

export const PlotlyChart: React.FC<PlotlyChartProps> = ({
  title,
  data = [],
  layout = {},
  config = {},
  loading = false,
  empty = false,
  emptyMessage = 'No chart data available for this configuration.',
  height = 420,
  className = '',
}) => {
  if (loading) {
    return (
      <div className={`qml-card p-4 ${className}`} style={{ minHeight: height }}>
        {title && <h6 className="fw-semibold text-secondary mb-3">{title}</h6>}
        <LoadingSpinner message="Generating scientific visualization..." />
      </div>
    );
  }

  if (empty || data.length === 0) {
    return (
      <div className={`qml-card p-4 ${className}`} style={{ minHeight: height }}>
        {title && <h6 className="fw-semibold text-secondary mb-3">{title}</h6>}
        <EmptyState
          icon="bi-bar-chart"
          title="Chart Unavailable"
          description={emptyMessage}
        />
      </div>
    );
  }

  const defaultLayout: Partial<Layout> = {
    autosize: true,
    height: typeof height === 'number' ? height : undefined,
    margin: { l: 50, r: 30, t: title ? 50 : 30, b: 50 },
    paper_bgcolor: 'transparent',
    plot_bgcolor: 'transparent',
    font: {
      family: 'Inter, -apple-system, sans-serif',
      color: '#475569',
      size: 12,
    },
    title: title ? { text: title, font: { size: 14, color: '#0f172a' } } : undefined,
    ...layout,
  };

  const defaultConfig: Partial<Config> = {
    responsive: true,
    displayModeBar: true,
    displaylogo: false,
    modeBarButtonsToRemove: ['lasso2d', 'select2d'],
    ...config,
  };

  return (
    <div
      className={`qml-card p-3 ${className}`}
      style={{ minHeight: height }}
      data-testid="plotly-chart-container"
    >
      <Suspense fallback={<LoadingSpinner message="Loading visualization engine..." />}>
        <Plot
          data={data}
          layout={defaultLayout}
          config={defaultConfig}
          style={{ width: '100%', height: '100%' }}
          useResizeHandler
        />
      </Suspense>
    </div>
  );
};
