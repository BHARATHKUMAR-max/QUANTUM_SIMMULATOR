// =============================================================================
// QML Benchmark Studio — Loading Spinner Component
// =============================================================================

import React from 'react';

export interface LoadingSpinnerProps {
  message?: string;
  size?: 'sm' | 'md' | 'lg';
  fullPage?: boolean;
}

export const LoadingSpinner: React.FC<LoadingSpinnerProps> = ({
  message = 'Loading...',
  size = 'md',
  fullPage = false,
}) => {
  const spinnerSizeClass = size === 'sm' ? 'spinner-border-sm' : '';
  const spinnerStyle = size === 'lg' ? { width: '3rem', height: '3rem' } : {};

  const content = (
    <div
      className="d-flex flex-column align-items-center justify-content-center p-4"
      data-testid="loading-spinner"
    >
      <div
        className={`spinner-border text-primary ${spinnerSizeClass}`}
        role="status"
        style={spinnerStyle}
      >
        <span className="visually-hidden">Loading...</span>
      </div>
      {message && <p className="mt-3 text-muted fw-medium mb-0">{message}</p>}
    </div>
  );

  if (fullPage) {
    return (
      <div
        className="d-flex align-items-center justify-content-center min-vh-50 w-100"
        data-testid="loading-spinner-fullpage"
      >
        {content}
      </div>
    );
  }

  return content;
};
