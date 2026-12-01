// =============================================================================
// QML Benchmark Studio — Global Application Context
// =============================================================================

import React, { createContext, useContext, useState, type ReactNode } from 'react';
import { useBackendHealth, type UseBackendHealthResult } from '../hooks/useBackendHealth';

interface AppContextValue {
  health: UseBackendHealthResult;
  sidebarCollapsed: boolean;
  toggleSidebar: () => void;
  activeExperimentId: string | null;
  setActiveExperimentId: (id: string | null) => void;
}

const AppContext = createContext<AppContextValue | undefined>(undefined);

export const AppProvider: React.FC<{ children: ReactNode }> = ({ children }) => {
  const health = useBackendHealth(30000);
  const [sidebarCollapsed, setSidebarCollapsed] = useState<boolean>(false);
  const [activeExperimentId, setActiveExperimentId] = useState<string | null>(null);

  const toggleSidebar = () => {
    setSidebarCollapsed((prev) => !prev);
  };

  return (
    <AppContext.Provider
      value={{
        health,
        sidebarCollapsed,
        toggleSidebar,
        activeExperimentId,
        setActiveExperimentId,
      }}
    >
      {children}
    </AppContext.Provider>
  );
};

export function useApp(): AppContextValue {
  const context = useContext(AppContext);
  if (!context) {
    throw new Error('useApp must be used within an AppProvider');
  }
  return context;
}
