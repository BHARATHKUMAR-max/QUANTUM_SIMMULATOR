// =============================================================================
// QML Benchmark Studio — Empty State Component
// =============================================================================

import React, { type ReactNode } from 'react';

export interface EmptyStateProps {
  icon?: string;
  title: string;
  description: string;
  actionText?: string;
  onAction?: () => void;
  children?: ReactNode;
}

export const EmptyState: React.FC<EmptyStateProps> = ({
  icon = 'bi-inbox',
  title,
  description,
  actionText,
  onAction,
  children,
}) => {
  return (
    <div
      className="qml-card p-5 text-center my-4 d-flex flex-column align-items-center justify-content-center"
      data-testid="empty-state"
    >
      <div
        className="rounded-circle d-flex align-items-center justify-content-center mb-3"
        style={{
          width: '64px',
          height: '64px',
          backgroundColor: 'rgba(99, 102, 241, 0.1)',
          color: 'var(--qml-brand-primary)',
          fontSize: '1.75rem',
        }}
      >
        <i className={`bi ${icon}`} />
      </div>
      <h5 className="fw-semibold text-dark mb-2">{title}</h5>
      <p className="text-muted mb-4" style={{ maxWidth: '480px' }}>
        {description}
      </p>
      {actionText && onAction && (
        <button
          type="button"
          className="btn btn-primary px-4 py-2 fw-medium shadow-sm"
          onClick={onAction}
        >
          {actionText}
        </button>
      )}
      {children}
    </div>
  );
};
