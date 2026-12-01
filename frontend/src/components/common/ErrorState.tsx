// =============================================================================
// QML Benchmark Studio — Error State Component
// =============================================================================

import React from 'react';

export interface ErrorStateProps {
  title?: string;
  message: string;
  errorCode?: string;
  onRetry?: () => void;
  compact?: boolean;
}

export const ErrorState: React.FC<ErrorStateProps> = ({
  title = 'An Error Occurred',
  message,
  errorCode,
  onRetry,
  compact = false,
}) => {
  if (compact) {
    return (
      <div
        className="alert alert-danger d-flex align-items-center justify-content-between p-3 my-2"
        role="alert"
        data-testid="error-state-compact"
      >
        <div className="d-flex align-items-center gap-2">
          <i className="bi bi-exclamation-triangle-fill fs-5" />
          <div>
            <div className="fw-semibold">{message}</div>
            {errorCode && <small className="text-muted">Code: {errorCode}</small>}
          </div>
        </div>
        {onRetry && (
          <button
            type="button"
            className="btn btn-sm btn-outline-danger ms-3"
            onClick={onRetry}
          >
            Retry
          </button>
        )}
      </div>
    );
  }

  return (
    <div
      className="qml-card p-5 text-center my-4 d-flex flex-column align-items-center justify-content-center border-danger-subtle"
      data-testid="error-state"
    >
      <div
        className="rounded-circle d-flex align-items-center justify-content-center mb-3"
        style={{
          width: '64px',
          height: '64px',
          backgroundColor: 'rgba(239, 68, 68, 0.1)',
          color: 'var(--qml-brand-danger)',
          fontSize: '1.75rem',
        }}
      >
        <i className="bi bi-exclamation-octagon-fill" />
      </div>
      <h5 className="fw-semibold text-danger mb-2">{title}</h5>
      <p className="text-muted mb-2" style={{ maxWidth: '480px' }}>
        {message}
      </p>
      {errorCode && (
        <span className="badge bg-light text-secondary border mb-4 font-monospace">
          {errorCode}
        </span>
      )}
      {onRetry && (
        <button
          type="button"
          className="btn btn-danger px-4 py-2 fw-medium shadow-sm"
          onClick={onRetry}
        >
          <i className="bi bi-arrow-clockwise me-2" />
          Retry Request
        </button>
      )}
    </div>
  );
};
