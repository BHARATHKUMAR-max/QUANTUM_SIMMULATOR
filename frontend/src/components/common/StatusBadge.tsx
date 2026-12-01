// =============================================================================
// QML Benchmark Studio — Status Badge Component
// =============================================================================

import React from 'react';
import type { ExperimentState } from '../../types/experiment';

export interface StatusBadgeProps {
  status: ExperimentState | string;
  showIcon?: boolean;
  size?: 'sm' | 'md';
}

interface StatusConfig {
  label: string;
  className: string;
  icon: string;
}

const statusConfigs: Record<string, StatusConfig> = {
  pending: {
    label: 'Pending',
    className: 'bg-secondary-subtle text-secondary border border-secondary-subtle',
    icon: 'bi-hourglass',
  },
  validating: {
    label: 'Validating',
    className: 'bg-info-subtle text-info-emphasis border border-info-subtle',
    icon: 'bi-shield-check',
  },
  queued: {
    label: 'Queued',
    className: 'bg-secondary-subtle text-secondary border border-secondary-subtle',
    icon: 'bi-clock',
  },
  running: {
    label: 'Running',
    className: 'bg-primary-subtle text-primary-emphasis border border-primary-subtle',
    icon: 'bi-gear-wide-connected',
  },
  completed: {
    label: 'Completed',
    className: 'bg-success-subtle text-success-emphasis border border-success-subtle',
    icon: 'bi-check-circle-fill',
  },
  failed: {
    label: 'Failed',
    className: 'bg-danger-subtle text-danger-emphasis border border-danger-subtle',
    icon: 'bi-x-circle-fill',
  },
  cancelled: {
    label: 'Cancelled',
    className: 'bg-warning-subtle text-warning-emphasis border border-warning-subtle',
    icon: 'bi-slash-circle',
  },
};

export const StatusBadge: React.FC<StatusBadgeProps> = ({
  status,
  showIcon = true,
  size = 'md',
}) => {
  const normStatus = (status || 'pending').toLowerCase();
  const config = statusConfigs[normStatus] || {
    label: normStatus.toUpperCase(),
    className: 'bg-light text-dark border',
    icon: 'bi-info-circle',
  };

  const padClass = size === 'sm' ? 'px-2 py-0.5' : 'px-2.5 py-1';
  const fontSize = size === 'sm' ? '0.75rem' : '0.825rem';

  return (
    <span
      className={`badge rounded-pill d-inline-flex align-items-center gap-1.5 fw-semibold ${padClass} ${config.className}`}
      style={{ fontSize }}
      data-testid={`status-badge-${normStatus}`}
    >
      {showIcon && (
        <i
          className={`bi ${config.icon} ${normStatus === 'running' ? 'spinner-border spinner-border-sm border-0' : ''}`}
        />
      )}
      <span>{config.label}</span>
    </span>
  );
};
