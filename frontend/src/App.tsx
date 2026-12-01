// =============================================================================
// QML Benchmark Studio — Application Router & Root
// =============================================================================

import React from 'react';
import { BrowserRouter, Route, Routes } from 'react-router-dom';
import { AppProvider } from './context/AppContext';
import { AppLayout } from './components/layout/AppLayout';
import { Overview } from './pages/Overview';
import { DatasetStudio } from './pages/DatasetStudio';
import { ExperimentConfiguration } from './pages/ExperimentConfiguration';
import { ExperimentRunner } from './pages/ExperimentRunner';
import { PerformanceComparison } from './pages/PerformanceComparison';
import { TrainabilityLab } from './pages/TrainabilityLab';
import { ReportsHistory } from './pages/ReportsHistory';
import { NotFound } from './pages/NotFound';

export const App: React.FC = () => {
  return (
    <AppProvider>
      <BrowserRouter>
        <Routes>
          <Route path="/" element={<AppLayout />}>
            <Route index element={<Overview />} />
            <Route path="datasets" element={<DatasetStudio />} />
            <Route path="experiments/configure" element={<ExperimentConfiguration />} />
            <Route path="experiments/runner" element={<ExperimentRunner />} />
            <Route path="comparison" element={<PerformanceComparison />} />
            <Route path="trainability" element={<TrainabilityLab />} />
            <Route path="history" element={<ReportsHistory />} />
            <Route path="*" element={<NotFound />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </AppProvider>
  );
};

export default App;
