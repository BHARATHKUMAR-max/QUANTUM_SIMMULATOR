// =============================================================================
// QML Benchmark Studio — Responsive Sidebar Navigation
// =============================================================================

import React from 'react';
import { NavLink } from 'react-router-dom';
import { motion } from 'framer-motion';
import { useApp } from '../../context/AppContext';

interface NavItem {
  to: string;
  label: string;
  icon: string;
  badge?: string;
}

const navItems: NavItem[] = [
  { to: '/', label: 'Overview', icon: 'bi-grid-1x2' },
  { to: '/datasets', label: 'Dataset Studio', icon: 'bi-database' },
  { to: '/experiments/configure', label: 'Configuration', icon: 'bi-sliders' },
  { to: '/experiments/runner', label: 'Experiment Runner', icon: 'bi-play-circle' },
  { to: '/comparison', label: 'Comparison', icon: 'bi-bar-chart-line' },
  { to: '/trainability', label: 'Trainability Lab', icon: 'bi-bezier2', badge: 'Research' },
  { to: '/history', label: 'Reports & History', icon: 'bi-clock-history' },
];

export const Sidebar: React.FC = () => {
  const { sidebarCollapsed, toggleSidebar } = useApp();

  return (
    <aside
      className={`sidebar ${sidebarCollapsed ? 'collapsed' : ''}`}
      data-testid="app-sidebar"
    >
      {/* Brand Header */}
      <div className="p-3 border-bottom border-secondary-subtle d-flex align-items-center justify-content-between">
        <div className="d-flex align-items-center gap-2 overflow-hidden">
          <div
            className="rounded-3 d-flex align-items-center justify-content-center flex-shrink-0"
            style={{
              width: '38px',
              height: '38px',
              background: 'linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%)',
              color: '#ffffff',
              fontSize: '1.25rem',
            }}
          >
            <i className="bi bi-cpu" />
          </div>
          {!sidebarCollapsed && (
            <div className="text-truncate">
              <h1 className="h6 fw-bold text-white mb-0 text-truncate">QML Studio</h1>
              <small className="text-muted" style={{ fontSize: '0.725rem' }}>
                Benchmark Platform
              </small>
            </div>
          )}
        </div>
        <button
          type="button"
          className="btn btn-sm text-secondary p-1 border-0 d-none d-md-block"
          onClick={toggleSidebar}
          title={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
        >
          <i className={`bi ${sidebarCollapsed ? 'bi-chevron-right' : 'bi-chevron-left'}`} />
        </button>
      </div>

      {/* Navigation List */}
      <nav className="flex-grow-1 py-3 overflow-y-auto">
        <ul className="list-unstyled mb-0">
          {navItems.map((item) => (
            <li key={item.to}>
              <NavLink
                to={item.to}
                end={item.to === '/'}
                className={({ isActive }) =>
                  `nav-link-custom ${isActive ? 'active' : ''}`
                }
              >
                <i className={`bi ${item.icon} fs-5 flex-shrink-0`} />
                {!sidebarCollapsed && (
                  <span className="flex-grow-1 text-truncate">{item.label}</span>
                )}
                {!sidebarCollapsed && item.badge && (
                  <span
                    className="badge rounded-pill bg-primary-subtle text-primary border border-primary-subtle"
                    style={{ fontSize: '0.7rem' }}
                  >
                    {item.badge}
                  </span>
                )}
              </NavLink>
            </li>
          ))}
        </ul>
      </nav>

      {/* Footer / Architecture Provenance */}
      {!sidebarCollapsed && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ duration: 0.2 }}
          className="p-3 border-top border-secondary-subtle"
        >
          <div className="d-flex align-items-center justify-content-between mb-1">
            <span className="text-muted" style={{ fontSize: '0.75rem' }}>
              PennyLane + Scikit-Learn
            </span>
            <span className="badge bg-dark text-secondary border border-secondary" style={{ fontSize: '0.65rem' }}>
              v1.0.0
            </span>
          </div>
          <small className="text-secondary d-block" style={{ fontSize: '0.7rem' }}>
            Classical vs Quantum ML
          </small>
        </motion.div>
      )}
    </aside>
  );
};
