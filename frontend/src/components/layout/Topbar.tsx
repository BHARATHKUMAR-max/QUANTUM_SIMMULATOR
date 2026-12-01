// =============================================================================
// QML Benchmark Studio — Topbar with Backend Health Indicator
// =============================================================================

import React from 'react';
import { Link } from 'react-router-dom';
import { useApp } from '../../context/AppContext';

export const Topbar: React.FC = () => {
  const { health, toggleSidebar } = useApp();
  const { status, data, refetch } = health;

  return (
    <header className="topbar" data-testid="app-topbar">
      {/* Left: Mobile Toggle & System Title */}
      <div className="d-flex align-items-center gap-3">
        <button
          type="button"
          className="btn btn-sm btn-light border d-md-none"
          onClick={toggleSidebar}
          aria-label="Toggle navigation"
        >
          <i className="bi bi-list fs-5" />
        </button>
        <div className="d-none d-sm-block">
          <span className="text-muted small fw-medium">Research Workspace</span>
          <span className="mx-2 text-muted">/</span>
          <span className="fw-semibold text-dark">QML Benchmark Studio</span>
        </div>
      </div>

      {/* Right: Backend Connection Status Indicator & Quick Action */}
      <div className="d-flex align-items-center gap-3">
        {/* Connection Status Pill */}
        <div
          className={`connection-indicator ${status}`}
          data-testid="connection-indicator"
          title={
            status === 'connected'
              ? `Connected to ${data?.app_name || 'Backend'} (Python ${data?.python_version || ''})`
              : 'Backend disconnected or unreachable'
          }
        >
          <span className={`connection-pulse ${status}`} />
          {status === 'checking' && <span>Checking API...</span>}
          {status === 'connected' && (
            <span>
              Connected <small className="opacity-75">({data?.version || 'v1.0.0'})</small>
            </span>
          )}
          {status === 'disconnected' && (
            <div className="d-flex align-items-center gap-1.5">
              <span>Backend Offline</span>
              <button
                type="button"
                className="btn btn-link p-0 text-danger text-decoration-none ms-1"
                onClick={() => void refetch()}
                title="Retry backend connection"
                aria-label="Retry connection"
              >
                <i className="bi bi-arrow-clockwise" />
              </button>
            </div>
          )}
        </div>

        {/* Quick Action: New Experiment */}
        <Link
          to="/experiments/configure"
          className="btn btn-sm btn-primary d-flex align-items-center gap-1.5 fw-medium shadow-sm"
        >
          <i className="bi bi-plus-lg" />
          <span className="d-none d-md-inline">New Experiment</span>
        </Link>
      </div>
    </header>
  );
};
