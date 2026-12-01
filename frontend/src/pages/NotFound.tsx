// =============================================================================
// QML Benchmark Studio — 404 Not Found Page
// =============================================================================

import React from 'react';
import { Link } from 'react-router-dom';

export const NotFound: React.FC = () => {
  return (
    <div
      className="d-flex flex-column align-items-center justify-content-center p-5 text-center min-vh-50"
      data-testid="page-not-found"
    >
      <div
        className="rounded-circle d-flex align-items-center justify-content-center mb-3"
        style={{
          width: '72px',
          height: '72px',
          backgroundColor: 'rgba(99, 102, 241, 0.1)',
          color: 'var(--qml-brand-primary)',
          fontSize: '2rem',
        }}
      >
        <i className="bi bi-compass" />
      </div>
      <h2 className="fw-bold text-dark mb-2">404 — Page Not Found</h2>
      <p className="text-muted mb-4" style={{ maxWidth: '440px' }}>
        The requested route does not exist in QML Benchmark Studio. Please check the URL or return to the overview workspace.
      </p>
      <Link to="/" className="btn btn-primary px-4 py-2 fw-medium shadow-sm">
        <i className="bi bi-arrow-left me-2" />
        Return to Overview
      </Link>
    </div>
  );
};
