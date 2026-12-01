// =============================================================================
// QML Benchmark Studio — Page Header Component
// =============================================================================

import React, { type ReactNode } from 'react';

export interface PageHeaderProps {
  title: string;
  subtitle?: string;
  badge?: ReactNode;
  actions?: ReactNode;
  icon?: string;
}

export const PageHeader: React.FC<PageHeaderProps> = ({
  title,
  subtitle,
  badge,
  actions,
  icon,
}) => {
  return (
    <div className="d-flex flex-wrap align-items-center justify-content-between pb-3 mb-4 border-bottom">
      <div className="d-flex align-items-center gap-3">
        {icon && (
          <div
            className="rounded-3 d-flex align-items-center justify-content-center"
            style={{
              width: '44px',
              height: '44px',
              background: 'linear-gradient(135deg, rgba(99, 102, 241, 0.15) 0%, rgba(139, 92, 246, 0.15) 100%)',
              color: 'var(--qml-brand-primary)',
              fontSize: '1.4rem',
            }}
          >
            <i className={`bi ${icon}`} />
          </div>
        )}
        <div>
          <div className="d-flex align-items-center gap-2">
            <h2 className="h4 fw-bold text-dark mb-0">{title}</h2>
            {badge}
          </div>
          {subtitle && <p className="text-muted mb-0 mt-1 small">{subtitle}</p>}
        </div>
      </div>
      {actions && <div className="d-flex align-items-center gap-2 mt-2 mt-md-0">{actions}</div>}
    </div>
  );
};
