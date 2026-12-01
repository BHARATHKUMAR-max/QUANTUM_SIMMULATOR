import '@testing-library/jest-dom';
import { vi } from 'vitest';
import React from 'react';

// Mock react-plotly.js in jsdom tests since WebGL/Canvas are not implemented in JSDOM
vi.mock('react-plotly.js', () => ({
  default: (props: Record<string, unknown>) =>
    React.createElement(
      'div',
      {
        'data-testid': 'mock-plotly-chart',
        'data-props': JSON.stringify(props.data || []),
      },
      'Mock Plotly Chart'
    ),
}));
