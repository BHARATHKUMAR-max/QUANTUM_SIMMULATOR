import { describe, it, expect, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import React from 'react';
import { LoadingSpinner } from '../components/common/LoadingSpinner';
import { EmptyState } from '../components/common/EmptyState';
import { ErrorState } from '../components/common/ErrorState';
import { StatusBadge } from '../components/common/StatusBadge';
import { PageHeader } from '../components/common/PageHeader';

describe('Common Components', () => {
  describe('LoadingSpinner', () => {
    it('renders with default message', () => {
      render(<LoadingSpinner />);
      expect(screen.getAllByText('Loading...').length).toBeGreaterThan(0);
      expect(screen.getByTestId('loading-spinner')).toBeInTheDocument();
    });

    it('renders custom message and fullPage wrapper', () => {
      render(<LoadingSpinner message="Simulating quantum state..." fullPage />);
      expect(screen.getByText('Simulating quantum state...')).toBeInTheDocument();
      expect(screen.getByTestId('loading-spinner-fullpage')).toBeInTheDocument();
    });
  });

  describe('EmptyState', () => {
    it('renders title, description and triggers action button', () => {
      const handleAction = vi.fn();
      render(
        <EmptyState
          title="No Datasets"
          description="Please upload a CSV file."
          actionText="Upload Now"
          onAction={handleAction}
        />
      );

      expect(screen.getByText('No Datasets')).toBeInTheDocument();
      expect(screen.getByText('Please upload a CSV file.')).toBeInTheDocument();
      const button = screen.getByRole('button', { name: 'Upload Now' });
      fireEvent.click(button);
      expect(handleAction).toHaveBeenCalledTimes(1);
    });
  });

  describe('ErrorState', () => {
    it('renders error message, error code and handles retry', () => {
      const handleRetry = vi.fn();
      render(
        <ErrorState
          title="Failed to Load"
          message="Server disconnected"
          errorCode="ERR_BACKEND_OFFLINE"
          onRetry={handleRetry}
        />
      );

      expect(screen.getByText('Failed to Load')).toBeInTheDocument();
      expect(screen.getByText('Server disconnected')).toBeInTheDocument();
      expect(screen.getByText('ERR_BACKEND_OFFLINE')).toBeInTheDocument();
      const retryBtn = screen.getByRole('button', { name: /retry/i });
      fireEvent.click(retryBtn);
      expect(handleRetry).toHaveBeenCalledTimes(1);
    });

    it('renders compact alert format', () => {
      render(<ErrorState message="Brief error alert" compact />);
      expect(screen.getByTestId('error-state-compact')).toBeInTheDocument();
      expect(screen.getByText('Brief error alert')).toBeInTheDocument();
    });
  });

  describe('StatusBadge', () => {
    const states = [
      'pending',
      'validating',
      'queued',
      'running',
      'completed',
      'failed',
      'cancelled',
    ] as const;

    states.forEach((status) => {
      it(`renders correctly for status: ${status}`, () => {
        render(<StatusBadge status={status} />);
        const badge = screen.getByTestId(`status-badge-${status}`);
        expect(badge).toBeInTheDocument();
        expect(badge.textContent?.toLowerCase()).toContain(status);
      });
    });
  });

  describe('PageHeader', () => {
    it('renders title, subtitle, and action buttons', () => {
      render(
        <PageHeader
          title="Overview Page"
          subtitle="Dashboard overview"
          actions={<button type="button">Run</button>}
        />
      );
      expect(screen.getByText('Overview Page')).toBeInTheDocument();
      expect(screen.getByText('Dashboard overview')).toBeInTheDocument();
      expect(screen.getByRole('button', { name: 'Run' })).toBeInTheDocument();
    });
  });
});
