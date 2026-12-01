// =============================================================================
// QML Benchmark Studio — Experiment Configuration Page
// =============================================================================

import React, { useState, useEffect, useMemo, useCallback } from 'react';
import { useNavigate } from 'react-router-dom';
import { motion, AnimatePresence } from 'framer-motion';
import { PageHeader } from '../components/common/PageHeader';
import { useApp } from '../context/AppContext';
import { datasetService } from '../services/datasetService';
import { experimentService } from '../services/experimentService';
import {
  getDefaultFormState,
  serializeFormToPayload,
  resolveEvaluationSeeds,
} from '../services/experimentAdapter';
import { validateExperimentConfig } from '../services/experimentValidation';
import type {
  ComparisonMode,
  DummyStrategy,
  EntanglementTopology,
  ExperimentFormState,
  FeatureEncoding,
  FeatureSelectionMethod,
  ImputationMethod,
  MLPActivation,
  MLPSolver,
  QuantumOptimizer,
  RFCriterion,
  ScalingMethod,
  SVMKernel,
} from '../types/experiment';
import type { BuiltinDatasetResponse, DatasetMetadata } from '../types/dataset';

export const ExperimentConfiguration: React.FC = () => {
  const navigate = useNavigate();
  const { setActiveExperimentId, health } = useApp();

  // ---------------------------------------------------------------------------
  // Canonical Configuration State
  // ---------------------------------------------------------------------------
  const [formState, setFormState] = useState<ExperimentFormState>(getDefaultFormState);
  const [datasets, setDatasets] = useState<BuiltinDatasetResponse[]>([]);
  const [activeDatasetMeta, setActiveDatasetMeta] = useState<DatasetMetadata | null>(null);
  const [loadingDatasets, setLoadingDatasets] = useState<boolean>(true);
  const [submitting, setSubmitting] = useState<boolean>(false);
  const [validatingApi, setValidatingApi] = useState<boolean>(false);
  const [apiFeedback, setApiFeedback] = useState<{ type: 'success' | 'error'; message: string } | null>(null);

  // ---------------------------------------------------------------------------
  // Load Available Datasets
  // ---------------------------------------------------------------------------
  useEffect(() => {
    let isMounted = true;
    async function loadData() {
      try {
        setLoadingDatasets(true);
        const builtins = await datasetService.getBuiltinDatasets();
        if (isMounted) {
          setDatasets(builtins);
          if (builtins.length > 0 && !formState.dataset_id) {
            setFormState((prev) => ({ ...prev, dataset_id: builtins[0].dataset_id }));
          }
        }
      } catch (err) {
        console.error('Failed to load datasets:', err);
      } finally {
        if (isMounted) setLoadingDatasets(false);
      }
    }
    loadData();
    return () => {
      isMounted = false;
    };
  }, []);

  // Fetch metadata for active dataset to validate feature limits
  useEffect(() => {
    let isMounted = true;
    async function fetchMeta() {
      if (!formState.dataset_id) return;
      try {
        const meta = await datasetService.getDatasetMetadata(formState.dataset_id);
        if (isMounted) setActiveDatasetMeta(meta);
      } catch (err) {
        if (isMounted) setActiveDatasetMeta(null);
      }
    }
    fetchMeta();
    return () => {
      isMounted = false;
    };
  }, [formState.dataset_id]);

  // ---------------------------------------------------------------------------
  // Live Validation Engine
  // ---------------------------------------------------------------------------
  const validation = useMemo(() => {
    return validateExperimentConfig(formState, activeDatasetMeta);
  }, [formState, activeDatasetMeta]);

  // Count active models and calculate scheduled evaluations workload
  const classicalCount = useMemo(() => {
    return (
      (formState.selectedModels.dummy ? 1 : 0) +
      (formState.selectedModels.svm ? 1 : 0) +
      (formState.selectedModels.mlp ? 1 : 0) +
      (formState.selectedModels.random_forest ? 1 : 0)
    );
  }, [formState.selectedModels]);

  const quantumCount = useMemo(() => {
    return (
      (formState.selectedModels.vqc ? 1 : 0) +
      (formState.selectedModels.qksvm ? 1 : 0)
    );
  }, [formState.selectedModels]);

  const totalModels = classicalCount + quantumCount;
  const totalEvaluations = totalModels * formState.evaluation.n_seeds;

  // ---------------------------------------------------------------------------
  // Mode Toggle (Simple <-> Advanced) — Preserves 100% of State
  // ---------------------------------------------------------------------------
  const toggleConfigMode = (mode: 'simple' | 'advanced') => {
    setFormState((prev) => ({ ...prev, configMode: mode }));
  };

  // ---------------------------------------------------------------------------
  // Heuristic Rule-Based Recommendation Handler
  // ---------------------------------------------------------------------------
  const applyRecommendedBaselines = useCallback(() => {
    setFormState((prev) => ({
      ...prev,
      comparison_mode: 'matched_reduced',
      selectedModels: {
        dummy: true,
        svm: true,
        mlp: false,
        random_forest: true,
        vqc: true,
        qksvm: false,
      },
      vqc: {
        ...prev.vqc,
        n_qubits: 4,
        circuit_depth: 2,
        optimizer: 'adam',
        learning_rate: 0.01,
      },
      svm: {
        ...prev.svm,
        kernel: 'rbf',
        C: 1.0,
      },
      preprocessing: {
        ...prev.preprocessing,
        scaling: 'standard',
        feature_selection_method: 'none',
      },
      evaluation: {
        ...prev.evaluation,
        n_seeds: 5,
        test_size: 0.2,
      },
    }));
    setApiFeedback({
      type: 'success',
      message: 'Applied transparent baseline recommendation: Dummy (Stratified) + SVM (RBF) + Random Forest + VQC (4Q, 2L).',
    });
  }, []);

  // ---------------------------------------------------------------------------
  // API Pre-Submission Parameter Verification
  // ---------------------------------------------------------------------------
  const handleVerifyApi = async () => {
    if (!validation.isValid) {
      setApiFeedback({
        type: 'error',
        message: 'Please resolve client-side validation errors before verifying with server.',
      });
      return;
    }

    try {
      setValidatingApi(true);
      setApiFeedback(null);
      const payload = serializeFormToPayload(formState);
      const res = await experimentService.validateConfig(payload);
      setApiFeedback({
        type: 'success',
        message: res.message || 'Server verified: All parameters and analytical limits are valid.',
      });
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Configuration verification failed on backend.';
      setApiFeedback({ type: 'error', message: msg });
    } finally {
      setValidatingApi(false);
    }
  };

  // ---------------------------------------------------------------------------
  // Experiment Submission
  // ---------------------------------------------------------------------------
  const handleSubmit = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    if (submitting) return;
    if (!validation.isValid) {
      setApiFeedback({
        type: 'error',
        message: 'Cannot submit: Please correct invalid configuration fields.',
      });
      return;
    }

    try {
      setSubmitting(true);
      setApiFeedback(null);
      const payload = serializeFormToPayload(formState);
      const response = await experimentService.submitExperiment(payload);

      setActiveExperimentId(response.experiment_id);
      setApiFeedback({
        type: 'success',
        message: `Experiment accepted (ID: ${response.experiment_id}). Redirecting to live runner...`,
      });

      // Brief transition before navigation
      setTimeout(() => {
        navigate(`/experiments/runner?id=${response.experiment_id}`);
      }, 750);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Experiment submission failed. Please try again.';
      setApiFeedback({ type: 'error', message: msg });
      setSubmitting(false);
    }
  };

  // Helper for toggle checkboxes
  const handleModelToggle = (modelKey: keyof ExperimentFormState['selectedModels']) => {
    setFormState((prev) => ({
      ...prev,
      selectedModels: {
        ...prev.selectedModels,
        [modelKey]: !prev.selectedModels[modelKey],
      },
    }));
  };

  return (
    <div data-testid="page-experiment-configuration" className="pb-5">
      {/* Page Header */}
      <div className="d-flex flex-wrap align-items-center justify-content-between gap-3 mb-4">
        <PageHeader
          title="Experiment Configuration"
          subtitle="Configure classical models, parameterised quantum circuits, feature pipelines, and evaluation protocols"
          icon="bi-sliders"
        />

        {/* Simple vs Advanced Mode Switch */}
        <div className="d-flex align-items-center gap-2 bg-light border rounded-pill p-1 shadow-sm">
          <button
            type="button"
            className={`btn btn-sm rounded-pill px-3 fw-medium ${
              formState.configMode === 'simple'
                ? 'btn-primary shadow-sm'
                : 'btn-outline-light text-muted border-0'
            }`}
            onClick={() => toggleConfigMode('simple')}
            data-testid="mode-simple-btn"
          >
            <i className="bi bi-lightning-charge me-1" />
            Simple Mode
          </button>
          <button
            type="button"
            className={`btn btn-sm rounded-pill px-3 fw-medium ${
              formState.configMode === 'advanced'
                ? 'btn-primary shadow-sm'
                : 'btn-outline-light text-muted border-0'
            }`}
            onClick={() => toggleConfigMode('advanced')}
            data-testid="mode-advanced-btn"
          >
            <i className="bi bi-gear me-1" />
            Advanced Mode
          </button>
        </div>
      </div>

      {/* Backend Offline Advisory */}
      {health.status === 'disconnected' && (
        <div className="alert alert-danger d-flex align-items-center gap-2 mb-4" role="alert">
          <i className="bi bi-exclamation-triangle-fill" />
          <div>
            <strong>Backend Offline:</strong> Unable to connect to FastAPI server at{' '}
            <code>http://127.0.0.1:8000</code>. Submissions will be blocked until the server is running.
          </div>
        </div>
      )}

      {/* Global API Feedback Alert */}
      {apiFeedback && (
        <div
          className={`alert ${
            apiFeedback.type === 'success' ? 'alert-success' : 'alert-danger'
          } alert-dismissible fade show d-flex align-items-center gap-2 mb-4`}
          role="alert"
        >
          <i
            className={`bi ${
              apiFeedback.type === 'success' ? 'bi-check-circle-fill' : 'bi-x-octagon-fill'
            } fs-5`}
          />
          <div>{apiFeedback.message}</div>
          <button
            type="button"
            className="btn-close"
            onClick={() => setApiFeedback(null)}
            aria-label="Close"
          />
        </div>
      )}

      <form onSubmit={handleSubmit}>
        <div className="row g-4">
          {/* ================================================================= */}
          {/* Main Configuration Panels (Left Column, 8 cols)                   */}
          {/* ================================================================= */}
          <div className="col-lg-8">
            {/* Section 1: Experiment Details & Dataset */}
            <div className="qml-card p-4 mb-4">
              <div className="d-flex align-items-center justify-content-between mb-3 border-bottom pb-2">
                <h3 className="h6 fw-bold mb-0 text-dark d-flex align-items-center gap-2">
                  <i className="bi bi-info-circle text-primary" />
                  1. Experiment Details & Dataset Selection
                </h3>
                <span className="badge bg-light text-dark border small">Required</span>
              </div>

              <div className="mb-3">
                <label htmlFor="exp-name" className="form-label small fw-semibold">
                  Experiment Name <span className="text-danger">*</span>
                </label>
                <input
                  id="exp-name"
                  type="text"
                  className={`form-control ${validation.errors.experiment_name ? 'is-invalid' : ''}`}
                  value={formState.experiment_name}
                  onChange={(e) =>
                    setFormState((prev) => ({ ...prev, experiment_name: e.target.value }))
                  }
                  placeholder="e.g. VQC vs Classical Baselines on Breast Cancer"
                  data-testid="input-experiment-name"
                />
                {validation.errors.experiment_name && (
                  <div className="invalid-feedback">{validation.errors.experiment_name}</div>
                )}
              </div>

              {formState.configMode === 'advanced' && (
                <div className="mb-3">
                  <label htmlFor="exp-desc" className="form-label small fw-semibold">
                    Description & Research Notes
                  </label>
                  <textarea
                    id="exp-desc"
                    className="form-control"
                    rows={2}
                    value={formState.description}
                    onChange={(e) =>
                      setFormState((prev) => ({ ...prev, description: e.target.value }))
                    }
                    placeholder="Document scientific hypothesis, hyperparameter rationale, or benchmark targets"
                  />
                </div>
              )}

              <div className="row g-3">
                <div className="col-md-6">
                  <label htmlFor="exp-dataset" className="form-label small fw-semibold">
                    Benchmark Dataset <span className="text-danger">*</span>
                  </label>
                  {loadingDatasets ? (
                    <div className="p-2 border rounded bg-light text-center small text-muted">
                      <span className="spinner-border spinner-border-sm me-2 text-primary" role="status" />
                      Loading datasets...
                    </div>
                  ) : (
                    <select
                      id="exp-dataset"
                      className={`form-select ${validation.errors.dataset_id ? 'is-invalid' : ''}`}
                      value={formState.dataset_id}
                      onChange={(e) =>
                        setFormState((prev) => ({ ...prev, dataset_id: e.target.value }))
                      }
                      data-testid="select-dataset"
                    >
                      {datasets.map((d, idx) => (
                        <option key={`${d.dataset_id || 'ds'}-${idx}`} value={d.dataset_id}>
                          {d.display_name} ({d.sample_count} samples, {d.feature_count} features,{' '}
                          {d.class_count} classes)
                        </option>
                      ))}
                    </select>
                  )}
                  {activeDatasetMeta && (
                    <small className="text-muted d-block mt-1">
                      Target: <code>{activeDatasetMeta.target_column || 'Target column'}</code> |{' '}
                      Classes: {activeDatasetMeta.class_labels?.join(', ') || 'N/A'}
                    </small>
                  )}
                </div>

                <div className="col-md-6">
                  <label htmlFor="exp-comp-mode" className="form-label small fw-semibold">
                    Comparison Mode <span className="text-danger">*</span>
                  </label>
                  <select
                    id="exp-comp-mode"
                    className="form-select"
                    value={formState.comparison_mode}
                    onChange={(e) =>
                      setFormState((prev) => ({
                        ...prev,
                        comparison_mode: e.target.value as ComparisonMode,
                      }))
                    }
                    data-testid="select-comparison-mode"
                  >
                    <option value="matched_reduced">Mode A: Matched Reduced Features (Fair Primary)</option>
                    <option value="quantum_limited">Mode B: Quantum-Limited Features</option>
                    <option value="best_practical">Mode C: Best Practical Configuration</option>
                  </select>
                  <small className="text-muted d-block mt-1">
                    {formState.comparison_mode === 'matched_reduced' &&
                      'Both classical and quantum models evaluate identical reduced inputs.'}
                    {formState.comparison_mode === 'quantum_limited' &&
                      'Feature dimension strictly bounded by quantum qubit capacity.'}
                    {formState.comparison_mode === 'best_practical' &&
                      'Classical models use original dimensions; quantum models use reduced.'}
                  </small>
                </div>
              </div>

              {validation.warnings.comparison_mode && (
                <div className="alert alert-warning py-2 px-3 mt-3 mb-0 small d-flex align-items-center gap-2">
                  <i className="bi bi-exclamation-triangle" />
                  <span>{validation.warnings.comparison_mode}</span>
                </div>
              )}
            </div>

            {/* Section 2: Model Selection & Baselines */}
            <div className="qml-card p-4 mb-4">
              <div className="d-flex flex-wrap align-items-center justify-content-between mb-3 border-bottom pb-2 gap-2">
                <div>
                  <h3 className="h6 fw-bold mb-0 text-dark d-flex align-items-center gap-2">
                    <i className="bi bi-cpu text-primary" />
                    2. Benchmark Model Selection
                  </h3>
                  <small className="text-muted">
                    Select multiple models to evaluate side-by-side under identical random splits
                  </small>
                </div>
                <button
                  type="button"
                  className="btn btn-sm btn-outline-primary"
                  onClick={applyRecommendedBaselines}
                  title="Apply rule-based baseline recommendations for structured tabular classification"
                  data-testid="apply-recommendations-btn"
                >
                  <i className="bi bi-magic me-1" />
                  Apply Recommended Baselines
                </button>
              </div>

              {validation.errors.models && (
                <div className="alert alert-danger py-2 small mb-3">
                  <i className="bi bi-x-circle me-1" />
                  {validation.errors.models}
                </div>
              )}

              <div className="row g-3">
                {/* Classical Baselines */}
                <div className="col-md-6">
                  <div className="border rounded-3 p-3 bg-light h-100">
                    <span className="fw-semibold text-dark small d-block mb-2">
                      <i className="bi bi-pc-display me-1 text-secondary" />
                      Classical Baselines (Scikit-Learn)
                    </span>

                    <div className="form-check mb-2">
                      <input
                        className="form-check-input"
                        type="checkbox"
                        id="check-dummy"
                        checked={formState.selectedModels.dummy}
                        onChange={() => handleModelToggle('dummy')}
                        data-testid="checkbox-model-dummy"
                      />
                      <label className="form-check-label small" htmlFor="check-dummy">
                        <strong>DummyClassifier</strong> — Empirical chance / majority baseline
                      </label>
                    </div>

                    <div className="form-check mb-2">
                      <input
                        className="form-check-input"
                        type="checkbox"
                        id="check-svm"
                        checked={formState.selectedModels.svm}
                        onChange={() => handleModelToggle('svm')}
                        data-testid="checkbox-model-svm"
                      />
                      <label className="form-check-label small" htmlFor="check-svm">
                        <strong>Support Vector Classifier (SVM)</strong> — Kernel max-margin
                      </label>
                    </div>

                    <div className="form-check mb-2">
                      <input
                        className="form-check-input"
                        type="checkbox"
                        id="check-mlp"
                        checked={formState.selectedModels.mlp}
                        onChange={() => handleModelToggle('mlp')}
                        data-testid="checkbox-model-mlp"
                      />
                      <label className="form-check-label small" htmlFor="check-mlp">
                        <strong>Multi-Layer Perceptron (MLP)</strong> — Fully connected neural net
                      </label>
                    </div>

                    <div className="form-check">
                      <input
                        className="form-check-input"
                        type="checkbox"
                        id="check-rf"
                        checked={formState.selectedModels.random_forest}
                        onChange={() => handleModelToggle('random_forest')}
                        data-testid="checkbox-model-random_forest"
                      />
                      <label className="form-check-label small" htmlFor="check-rf">
                        <strong>Random Forest</strong> — Bagged decision tree ensemble
                      </label>
                    </div>
                  </div>
                </div>

                {/* Quantum Models */}
                <div className="col-md-6">
                  <div className="border rounded-3 p-3 bg-light h-100">
                    <span className="fw-semibold text-dark small d-block mb-2">
                      <i className="bi bi-activity me-1 text-primary" />
                      Quantum Models (PennyLane Simulator)
                    </span>

                    <div className="form-check mb-2">
                      <input
                        className="form-check-input"
                        type="checkbox"
                        id="check-vqc"
                        checked={formState.selectedModels.vqc}
                        onChange={() => handleModelToggle('vqc')}
                        data-testid="checkbox-model-vqc"
                      />
                      <label className="form-check-label small" htmlFor="check-vqc">
                        <strong>Variational Quantum Classifier (VQC)</strong> — Parameterised circuit
                      </label>
                    </div>

                    <div className="form-check mb-3">
                      <input
                        className="form-check-input"
                        type="checkbox"
                        id="check-qksvm"
                        checked={formState.selectedModels.qksvm}
                        onChange={() => handleModelToggle('qksvm')}
                        data-testid="checkbox-model-qksvm"
                      />
                      <label className="form-check-label small" htmlFor="check-qksvm">
                        <strong>Quantum Kernel SVM (QKSVM)</strong> — Quantum fidelity kernel
                      </label>
                    </div>

                    <div className="p-2 border rounded bg-white small text-muted">
                      <i className="bi bi-shield-check text-success me-1" />
                      Analytical Limits: <strong>2–10 Qubits</strong> | Depth <strong>1–4 Layers</strong>
                    </div>
                  </div>
                </div>
              </div>
            </div>

            {/* Section 3: Model Configuration Panels (Dynamic Dependencies) */}
            <AnimatePresence>
              {/* Dummy Configuration */}
              {formState.selectedModels.dummy && (
                <motion.div
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: 'auto' }}
                  exit={{ opacity: 0, height: 0 }}
                  className="qml-card p-4 mb-4"
                  data-testid="panel-dummy"
                >
                  <h4 className="h6 fw-bold text-dark mb-3 d-flex align-items-center gap-2">
                    <i className="bi bi-slash-circle text-secondary" />
                    Dummy Baseline Configuration
                  </h4>
                  <div className="row g-3">
                    <div className="col-md-6">
                      <label className="form-label small fw-semibold">Prediction Strategy</label>
                      <select
                        className="form-select form-select-sm"
                        value={formState.dummy.strategy}
                        onChange={(e) =>
                          setFormState((prev) => ({
                            ...prev,
                            dummy: { ...prev.dummy, strategy: e.target.value as DummyStrategy },
                          }))
                        }
                      >
                        <option value="most_frequent">Most Frequent (Majority Class)</option>
                        <option value="stratified">Stratified (Preserve Class Proportions)</option>
                        <option value="uniform">Uniform (Equal Class Probability)</option>
                      </select>
                    </div>
                  </div>
                </motion.div>
              )}

              {/* SVM Configuration */}
              {formState.selectedModels.svm && (
                <motion.div
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: 'auto' }}
                  exit={{ opacity: 0, height: 0 }}
                  className="qml-card p-4 mb-4"
                  data-testid="panel-svm"
                >
                  <h4 className="h6 fw-bold text-dark mb-3 d-flex align-items-center gap-2">
                    <i className="bi bi-graph-up text-primary" />
                    Support Vector Machine (SVM) Configuration
                  </h4>
                  <div className="row g-3">
                    <div className="col-md-4">
                      <label className="form-label small fw-semibold">Kernel Type</label>
                      <select
                        className="form-select form-select-sm"
                        value={formState.svm.kernel}
                        onChange={(e) =>
                          setFormState((prev) => ({
                            ...prev,
                            svm: { ...prev.svm, kernel: e.target.value as SVMKernel },
                          }))
                        }
                      >
                        <option value="rbf">Radial Basis Function (RBF)</option>
                        <option value="linear">Linear Kernel</option>
                      </select>
                    </div>

                    <div className="col-md-4">
                      <label className="form-label small fw-semibold">Regularization (C)</label>
                      <input
                        type="number"
                        step="0.1"
                        min="0.01"
                        max="1000"
                        className={`form-control form-control-sm ${
                          validation.errors['svm.C'] ? 'is-invalid' : ''
                        }`}
                        value={formState.svm.C}
                        onChange={(e) =>
                          setFormState((prev) => ({
                            ...prev,
                            svm: { ...prev.svm, C: parseFloat(e.target.value) || 1.0 },
                          }))
                        }
                      />
                      {validation.errors['svm.C'] && (
                        <div className="invalid-feedback">{validation.errors['svm.C']}</div>
                      )}
                    </div>

                    <div className="col-md-4">
                      <label className="form-label small fw-semibold">Gamma (RBF)</label>
                      <select
                        className="form-select form-select-sm"
                        disabled={formState.svm.kernel !== 'rbf'}
                        value={String(formState.svm.gamma)}
                        onChange={(e) =>
                          setFormState((prev) => ({
                            ...prev,
                            svm: {
                              ...prev.svm,
                              gamma: e.target.value as 'scale' | 'auto',
                            },
                          }))
                        }
                      >
                        <option value="scale">Scale (1 / (n_features * X.var()))</option>
                        <option value="auto">Auto (1 / n_features)</option>
                      </select>
                    </div>
                  </div>
                </motion.div>
              )}

              {/* MLP Configuration */}
              {formState.selectedModels.mlp && (
                <motion.div
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: 'auto' }}
                  exit={{ opacity: 0, height: 0 }}
                  className="qml-card p-4 mb-4"
                  data-testid="panel-mlp"
                >
                  <h4 className="h6 fw-bold text-dark mb-3 d-flex align-items-center gap-2">
                    <i className="bi bi-diagram-3 text-info" />
                    Multi-Layer Perceptron (MLP) Configuration
                  </h4>
                  <div className="row g-3">
                    <div className="col-md-4">
                      <label className="form-label small fw-semibold">Hidden Layer Neurons</label>
                      <input
                        type="text"
                        className="form-control form-control-sm"
                        value={formState.mlp.hidden_layer_sizes.join(', ')}
                        onChange={(e) => {
                          const parts = e.target.value
                            .split(',')
                            .map((s) => parseInt(s.trim(), 10))
                            .filter((n) => !isNaN(n));
                          setFormState((prev) => ({
                            ...prev,
                            mlp: { ...prev.mlp, hidden_layer_sizes: parts.length > 0 ? parts : [100] },
                          }));
                        }}
                        placeholder="e.g. 100 or 50, 25"
                      />
                      <small className="text-muted">Comma-separated layers</small>
                    </div>

                    <div className="col-md-4">
                      <label className="form-label small fw-semibold">Activation Function</label>
                      <select
                        className="form-select form-select-sm"
                        value={formState.mlp.activation}
                        onChange={(e) =>
                          setFormState((prev) => ({
                            ...prev,
                            mlp: { ...prev.mlp, activation: e.target.value as MLPActivation },
                          }))
                        }
                      >
                        <option value="relu">ReLU</option>
                        <option value="tanh">Tanh</option>
                        <option value="logistic">Logistic (Sigmoid)</option>
                      </select>
                    </div>

                    <div className="col-md-4">
                      <label className="form-label small fw-semibold">Optimizer (Solver)</label>
                      <select
                        className="form-select form-select-sm"
                        value={formState.mlp.solver}
                        onChange={(e) =>
                          setFormState((prev) => ({
                            ...prev,
                            mlp: { ...prev.mlp, solver: e.target.value as MLPSolver },
                          }))
                        }
                      >
                        <option value="adam">Adam</option>
                        <option value="sgd">SGD</option>
                        <option value="lbfgs">L-BFGS</option>
                      </select>
                    </div>

                    <div className="col-md-6">
                      <label className="form-label small fw-semibold">Max Iterations (Epochs)</label>
                      <input
                        type="number"
                        min="10"
                        max="2000"
                        className="form-control form-control-sm"
                        value={formState.mlp.max_iter}
                        onChange={(e) =>
                          setFormState((prev) => ({
                            ...prev,
                            mlp: { ...prev.mlp, max_iter: parseInt(e.target.value, 10) || 200 },
                          }))
                        }
                      />
                    </div>

                    <div className="col-md-6">
                      <label className="form-label small fw-semibold">Initial Learning Rate</label>
                      <input
                        type="number"
                        step="0.0005"
                        min="0.0001"
                        max="1.0"
                        className="form-control form-control-sm"
                        value={formState.mlp.learning_rate_init}
                        onChange={(e) =>
                          setFormState((prev) => ({
                            ...prev,
                            mlp: {
                              ...prev.mlp,
                              learning_rate_init: parseFloat(e.target.value) || 0.001,
                            },
                          }))
                        }
                      />
                    </div>
                  </div>
                </motion.div>
              )}

              {/* Random Forest Configuration */}
              {formState.selectedModels.random_forest && (
                <motion.div
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: 'auto' }}
                  exit={{ opacity: 0, height: 0 }}
                  className="qml-card p-4 mb-4"
                  data-testid="panel-random_forest"
                >
                  <h4 className="h6 fw-bold text-dark mb-3 d-flex align-items-center gap-2">
                    <i className="bi bi-tree text-success" />
                    Random Forest Ensemble Configuration
                  </h4>
                  <div className="row g-3">
                    <div className="col-md-4">
                      <label className="form-label small fw-semibold">Estimators (Trees)</label>
                      <input
                        type="number"
                        min="1"
                        max="1000"
                        className="form-control form-control-sm"
                        value={formState.random_forest.n_estimators}
                        onChange={(e) =>
                          setFormState((prev) => ({
                            ...prev,
                            random_forest: {
                              ...prev.random_forest,
                              n_estimators: parseInt(e.target.value, 10) || 100,
                            },
                          }))
                        }
                      />
                    </div>

                    <div className="col-md-4">
                      <label className="form-label small fw-semibold">Criterion</label>
                      <select
                        className="form-select form-select-sm"
                        value={formState.random_forest.criterion}
                        onChange={(e) =>
                          setFormState((prev) => ({
                            ...prev,
                            random_forest: {
                              ...prev.random_forest,
                              criterion: e.target.value as RFCriterion,
                            },
                          }))
                        }
                      >
                        <option value="gini">Gini Impurity</option>
                        <option value="entropy">Log Loss / Entropy</option>
                      </select>
                    </div>

                    <div className="col-md-4">
                      <label className="form-label small fw-semibold">Min Samples Split</label>
                      <input
                        type="number"
                        min="2"
                        className="form-control form-control-sm"
                        value={formState.random_forest.min_samples_split}
                        onChange={(e) =>
                          setFormState((prev) => ({
                            ...prev,
                            random_forest: {
                              ...prev.random_forest,
                              min_samples_split: parseInt(e.target.value, 10) || 2,
                            },
                          }))
                        }
                      />
                    </div>
                  </div>
                </motion.div>
              )}

              {/* VQC Configuration Panel */}
              {formState.selectedModels.vqc && (
                <motion.div
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: 'auto' }}
                  exit={{ opacity: 0, height: 0 }}
                  className="qml-card p-4 mb-4 border-primary"
                  data-testid="panel-vqc"
                >
                  <div className="d-flex align-items-center justify-content-between mb-3 border-bottom pb-2">
                    <h4 className="h6 fw-bold text-primary mb-0 d-flex align-items-center gap-2">
                      <i className="bi bi-lightning text-primary" />
                      Variational Quantum Classifier (VQC) Circuit & Training
                    </h4>
                    <span className="badge bg-primary text-white small">Quantum Circuit</span>
                  </div>

                  <div className="row g-3">
                    {/* Qubits & Depth */}
                    <div className="col-md-6">
                      <label className="form-label small fw-semibold d-flex justify-content-between">
                        <span>Number of Qubits: <strong>{formState.vqc.n_qubits}</strong></span>
                        <span className="text-muted">(2–10)</span>
                      </label>
                      <input
                        type="range"
                        className="form-range"
                        min="2"
                        max="10"
                        step="1"
                        value={formState.vqc.n_qubits}
                        onChange={(e) =>
                          setFormState((prev) => ({
                            ...prev,
                            vqc: { ...prev.vqc, n_qubits: parseInt(e.target.value, 10) },
                          }))
                        }
                        data-testid="vqc-qubits-slider"
                      />
                      {validation.errors['vqc.n_qubits'] && (
                        <div className="text-danger small">{validation.errors['vqc.n_qubits']}</div>
                      )}
                    </div>

                    <div className="col-md-6">
                      <label className="form-label small fw-semibold d-flex justify-content-between">
                        <span>Circuit Depth (Layers): <strong>{formState.vqc.circuit_depth}</strong></span>
                        <span className="text-muted">(1–4)</span>
                      </label>
                      <input
                        type="range"
                        className="form-range"
                        min="1"
                        max="4"
                        step="1"
                        value={formState.vqc.circuit_depth}
                        onChange={(e) =>
                          setFormState((prev) => ({
                            ...prev,
                            vqc: { ...prev.vqc, circuit_depth: parseInt(e.target.value, 10) },
                          }))
                        }
                        data-testid="vqc-depth-slider"
                      />
                      {validation.errors['vqc.circuit_depth'] && (
                        <div className="text-danger small">{validation.errors['vqc.circuit_depth']}</div>
                      )}
                    </div>

                    {/* Entanglement & Rotation Gates */}
                    <div className="col-md-6">
                      <label className="form-label small fw-semibold">Entanglement Topology</label>
                      <select
                        className="form-select form-select-sm"
                        value={formState.vqc.entanglement}
                        onChange={(e) =>
                          setFormState((prev) => ({
                            ...prev,
                            vqc: { ...prev.vqc, entanglement: e.target.value as EntanglementTopology },
                          }))
                        }
                      >
                        <option value="linear">Linear CNOT Ladder (Nearest Neighbor)</option>
                        <option value="circular">Circular CNOT Ring (Periodic Boundaries)</option>
                      </select>
                    </div>

                    <div className="col-md-6">
                      <label className="form-label small fw-semibold">Rotation Gates Sequence</label>
                      <input
                        type="text"
                        className="form-control form-control-sm"
                        value={formState.vqc.rotation_gates}
                        onChange={(e) =>
                          setFormState((prev) => ({
                            ...prev,
                            vqc: { ...prev.vqc, rotation_gates: e.target.value },
                          }))
                        }
                        placeholder="RX+RY+RZ"
                      />
                    </div>

                    {/* Optimizer & Learning Rate */}
                    <div className="col-md-4">
                      <label className="form-label small fw-semibold">Quantum Optimizer</label>
                      <select
                        className="form-select form-select-sm"
                        value={formState.vqc.optimizer}
                        onChange={(e) =>
                          setFormState((prev) => ({
                            ...prev,
                            vqc: { ...prev.vqc, optimizer: e.target.value as QuantumOptimizer },
                          }))
                        }
                      >
                        <option value="adam">Adam (Gradient-Based Parameter Shift)</option>
                        <option value="cobyla">COBYLA (Derivative-Free Simplex)</option>
                      </select>
                    </div>

                    <div className="col-md-4">
                      <label className="form-label small fw-semibold">Learning Rate</label>
                      <input
                        type="number"
                        step="0.005"
                        min="0.001"
                        max="1.0"
                        disabled={formState.vqc.optimizer === 'cobyla'}
                        className={`form-control form-control-sm ${
                          validation.errors['vqc.learning_rate'] ? 'is-invalid' : ''
                        }`}
                        value={formState.vqc.learning_rate}
                        onChange={(e) =>
                          setFormState((prev) => ({
                            ...prev,
                            vqc: { ...prev.vqc, learning_rate: parseFloat(e.target.value) || 0.01 },
                          }))
                        }
                      />
                      {formState.vqc.optimizer === 'cobyla' && (
                        <small className="text-muted">COBYLA is gradient-free; learning rate disabled.</small>
                      )}
                    </div>

                    <div className="col-md-4">
                      <label className="form-label small fw-semibold">Training Epochs</label>
                      <input
                        type="number"
                        min="1"
                        max="200"
                        className="form-control form-control-sm"
                        value={formState.vqc.epochs}
                        onChange={(e) =>
                          setFormState((prev) => ({
                            ...prev,
                            vqc: { ...prev.vqc, epochs: parseInt(e.target.value, 10) || 50 },
                          }))
                        }
                      />
                    </div>
                  </div>

                  <div className="mt-3 p-2 border rounded bg-light small text-muted">
                    <i className="bi bi-info-circle me-1 text-primary" />
                    <strong>Simulator Transparency:</strong> Circuit executed on PennyLane{' '}
                    <code>default.qubit</code> statevector backend. Classical hardware simulation limits apply.
                  </div>
                </motion.div>
              )}

              {/* QKSVM Configuration Panel */}
              {formState.selectedModels.qksvm && (
                <motion.div
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: 'auto' }}
                  exit={{ opacity: 0, height: 0 }}
                  className="qml-card p-4 mb-4 border-info"
                  data-testid="panel-qksvm"
                >
                  <div className="d-flex align-items-center justify-content-between mb-3 border-bottom pb-2">
                    <h4 className="h6 fw-bold text-info mb-0 d-flex align-items-center gap-2">
                      <i className="bi bi-grid-3x3 text-info" />
                      Quantum Kernel SVM (QKSVM) Configuration
                    </h4>
                    <span className="badge bg-info text-white small">Kernel Method</span>
                  </div>

                  <div className="row g-3">
                    <div className="col-md-6">
                      <label className="form-label small fw-semibold d-flex justify-content-between">
                        <span>Number of Qubits: <strong>{formState.qksvm.n_qubits}</strong></span>
                        <span className="text-muted">(2–10)</span>
                      </label>
                      <input
                        type="range"
                        className="form-range"
                        min="2"
                        max="10"
                        step="1"
                        value={formState.qksvm.n_qubits}
                        onChange={(e) =>
                          setFormState((prev) => ({
                            ...prev,
                            qksvm: { ...prev.qksvm, n_qubits: parseInt(e.target.value, 10) },
                          }))
                        }
                        data-testid="qksvm-qubits-slider"
                      />
                    </div>

                    <div className="col-md-6">
                      <label className="form-label small fw-semibold">Feature Map Architecture</label>
                      <select
                        className="form-select form-select-sm"
                        value={formState.qksvm.feature_encoding}
                        onChange={(e) =>
                          setFormState((prev) => ({
                            ...prev,
                            qksvm: { ...prev.qksvm, feature_encoding: e.target.value as FeatureEncoding },
                          }))
                        }
                      >
                        <option value="zz">ZZ Feature Map (Entangled 2-Qubit Interactions)</option>
                        <option value="angle">Angle Embedding (Single-Qubit Rotations)</option>
                      </select>
                    </div>

                    <div className="col-md-6">
                      <label className="form-label small fw-semibold">Kernel SVM Regularization (C)</label>
                      <input
                        type="number"
                        step="0.1"
                        min="0.1"
                        max="100.0"
                        className="form-control form-control-sm"
                        value={formState.qksvm.regularization_c}
                        onChange={(e) =>
                          setFormState((prev) => ({
                            ...prev,
                            qksvm: {
                              ...prev.qksvm,
                              regularization_c: parseFloat(e.target.value) || 1.0,
                            },
                          }))
                        }
                      />
                    </div>

                    <div className="col-md-6">
                      <label className="form-label small fw-semibold">Max Training Samples (Subsampling Cap)</label>
                      <input
                        type="number"
                        min="10"
                        max="500"
                        className="form-control form-control-sm"
                        value={formState.qksvm.max_samples}
                        onChange={(e) =>
                          setFormState((prev) => ({
                            ...prev,
                            qksvm: {
                              ...prev.qksvm,
                              max_samples: parseInt(e.target.value, 10) || 200,
                            },
                          }))
                        }
                      />
                      <small className="text-muted">Protects against O(N²) Gram matrix memory explosion.</small>
                    </div>
                  </div>

                  {validation.warnings['qksvm.cost'] && (
                    <div className="alert alert-warning py-2 px-3 mt-3 mb-0 small">
                      <i className="bi bi-cpu me-1" />
                      {validation.warnings['qksvm.cost']}
                    </div>
                  )}
                </motion.div>
              )}
            </AnimatePresence>

            {/* Section 4: Preprocessing and Feature Selection */}
            <div className="qml-card p-4 mb-4">
              <div className="d-flex align-items-center justify-content-between mb-3 border-bottom pb-2">
                <h3 className="h6 fw-bold mb-0 text-dark d-flex align-items-center gap-2">
                  <i className="bi bi-funnel text-primary" />
                  3. Preprocessing & Feature Selection
                </h3>
                <span className="badge bg-light text-dark border small">Leakage-Safe</span>
              </div>

              <div className="row g-3">
                <div className="col-md-6">
                  <label className="form-label small fw-semibold">Feature Scaling</label>
                  <select
                    className="form-select form-select-sm"
                    value={formState.preprocessing.scaling}
                    onChange={(e) =>
                      setFormState((prev) => ({
                        ...prev,
                        preprocessing: {
                          ...prev.preprocessing,
                          scaling: e.target.value as ScalingMethod,
                        },
                      }))
                    }
                  >
                    <option value="standard">StandardScaler (Zero mean, unit variance)</option>
                    <option value="minmax">MinMaxScaler (Bounded [0, 1])</option>
                    <option value="robust">RobustScaler (Median / IQR outlier-resistant)</option>
                    <option value="none">No Scaling (Identity)</option>
                  </select>
                </div>

                <div className="col-md-6">
                  <label className="form-label small fw-semibold">Missing Value Imputation</label>
                  <select
                    className="form-select form-select-sm"
                    value={formState.preprocessing.imputation}
                    onChange={(e) =>
                      setFormState((prev) => ({
                        ...prev,
                        preprocessing: {
                          ...prev.preprocessing,
                          imputation: e.target.value as ImputationMethod,
                        },
                      }))
                    }
                  >
                    <option value="mean">Mean Imputation (Numerical)</option>
                    <option value="median">Median Imputation</option>
                    <option value="most_frequent">Most Frequent (Mode)</option>
                    <option value="none">None / Error on Missing</option>
                  </select>
                </div>

                <div className="col-md-6">
                  <label className="form-label small fw-semibold">Feature Selection / Reduction</label>
                  <select
                    className="form-select form-select-sm"
                    value={formState.preprocessing.feature_selection_method}
                    onChange={(e) =>
                      setFormState((prev) => ({
                        ...prev,
                        preprocessing: {
                          ...prev.preprocessing,
                          feature_selection_method: e.target.value as FeatureSelectionMethod,
                        },
                      }))
                    }
                    data-testid="select-feature-selection"
                  >
                    <option value="none">None (Retain all preprocessed features)</option>
                    <option value="mutual_info">Mutual Information (Select k features)</option>
                    <option value="anova_f">ANOVA F-Test (Select k features)</option>
                    <option value="correlation">Pearson Collinearity Filter</option>
                    <option value="pca">Principal Component Analysis (PCA)</option>
                  </select>
                </div>

                {/* Dependent Preprocessing Inputs */}
                {(formState.preprocessing.feature_selection_method === 'mutual_info' ||
                  formState.preprocessing.feature_selection_method === 'anova_f') && (
                  <div className="col-md-6">
                    <label className="form-label small fw-semibold">
                      Features to Select (k) <span className="text-danger">*</span>
                    </label>
                    <input
                      type="number"
                      min="2"
                      max={activeDatasetMeta?.feature_count || 30}
                      className={`form-control form-control-sm ${
                        validation.errors['preprocessing.k_features'] ? 'is-invalid' : ''
                      }`}
                      value={formState.preprocessing.k_features}
                      onChange={(e) =>
                        setFormState((prev) => ({
                          ...prev,
                          preprocessing: {
                            ...prev.preprocessing,
                            k_features: parseInt(e.target.value, 10) || 4,
                          },
                        }))
                      }
                      data-testid="input-k-features"
                    />
                    {validation.errors['preprocessing.k_features'] && (
                      <div className="invalid-feedback">
                        {validation.errors['preprocessing.k_features']}
                      </div>
                    )}
                  </div>
                )}

                {formState.preprocessing.feature_selection_method === 'correlation' && (
                  <div className="col-md-6">
                    <label className="form-label small fw-semibold">
                      Collinearity Correlation Threshold <span className="text-danger">*</span>
                    </label>
                    <input
                      type="number"
                      step="0.01"
                      min="0.50"
                      max="0.99"
                      className={`form-control form-control-sm ${
                        validation.errors['preprocessing.correlation_threshold'] ? 'is-invalid' : ''
                      }`}
                      value={formState.preprocessing.correlation_threshold}
                      onChange={(e) =>
                        setFormState((prev) => ({
                          ...prev,
                          preprocessing: {
                            ...prev.preprocessing,
                            correlation_threshold: parseFloat(e.target.value) || 0.95,
                          },
                        }))
                      }
                    />
                    {validation.errors['preprocessing.correlation_threshold'] && (
                      <div className="invalid-feedback">
                        {validation.errors['preprocessing.correlation_threshold']}
                      </div>
                    )}
                  </div>
                )}

                {formState.preprocessing.feature_selection_method === 'pca' && (
                  <>
                    <div className="col-md-3">
                      <label className="form-label small fw-semibold">Components (k)</label>
                      <input
                        type="number"
                        min="2"
                        max="30"
                        className="form-control form-control-sm"
                        value={formState.preprocessing.k_features}
                        onChange={(e) =>
                          setFormState((prev) => ({
                            ...prev,
                            preprocessing: {
                              ...prev.preprocessing,
                              k_features: parseInt(e.target.value, 10) || 4,
                            },
                          }))
                        }
                      />
                    </div>
                    <div className="col-md-3">
                      <label className="form-label small fw-semibold">Explained Variance Ratio</label>
                      <input
                        type="number"
                        step="0.01"
                        min="0.50"
                        max="0.99"
                        className="form-control form-control-sm"
                        value={formState.preprocessing.pca_variance_ratio}
                        onChange={(e) =>
                          setFormState((prev) => ({
                            ...prev,
                            preprocessing: {
                              ...prev.preprocessing,
                              pca_variance_ratio: parseFloat(e.target.value) || 0.95,
                            },
                          }))
                        }
                      />
                    </div>
                  </>
                )}
              </div>
            </div>

            {/* Section 5: Evaluation and Reproducibility */}
            <div className="qml-card p-4 mb-4">
              <div className="d-flex align-items-center justify-content-between mb-3 border-bottom pb-2">
                <h3 className="h6 fw-bold mb-0 text-dark d-flex align-items-center gap-2">
                  <i className="bi bi-shield-lock text-primary" />
                  4. Evaluation & Reproducibility Settings
                </h3>
                <span className="badge bg-light text-dark border small">Multi-Seed Protocol</span>
              </div>

              <div className="row g-3">
                <div className="col-md-4">
                  <label className="form-label small fw-semibold">Repeated Evaluation Runs</label>
                  <input
                    type="number"
                    min="1"
                    max="10"
                    className="form-control form-control-sm"
                    value={formState.evaluation.n_seeds}
                    onChange={(e) =>
                      setFormState((prev) => ({
                        ...prev,
                        evaluation: {
                          ...prev.evaluation,
                          n_seeds: parseInt(e.target.value, 10) || 5,
                        },
                      }))
                    }
                    data-testid="input-n-seeds"
                  />
                  <small className="text-muted">
                    Seeds:{' '}
                    <code>
                      [{resolveEvaluationSeeds(formState.evaluation.n_seeds).join(', ')}]
                    </code>
                  </small>
                </div>

                <div className="col-md-4">
                  <label className="form-label small fw-semibold">Test Partition Ratio</label>
                  <input
                    type="number"
                    step="0.05"
                    min="0.10"
                    max="0.50"
                    className="form-control form-control-sm"
                    value={formState.evaluation.test_size}
                    onChange={(e) =>
                      setFormState((prev) => ({
                        ...prev,
                        evaluation: {
                          ...prev.evaluation,
                          test_size: parseFloat(e.target.value) || 0.2,
                        },
                      }))
                    }
                  />
                  <small className="text-muted">Held-out test set size (e.g. 20%)</small>
                </div>

                <div className="col-md-4">
                  <label className="form-label small fw-semibold">Stratified Splitting</label>
                  <div className="form-check mt-1">
                    <input
                      className="form-check-input"
                      type="checkbox"
                      id="eval-stratified"
                      checked={formState.evaluation.stratified}
                      onChange={(e) =>
                        setFormState((prev) => ({
                          ...prev,
                          evaluation: {
                            ...prev.evaluation,
                            stratified: e.target.checked,
                          },
                        }))
                      }
                    />
                    <label className="form-check-label small" htmlFor="eval-stratified">
                      Preserve class balance across splits
                    </label>
                  </div>
                </div>

                {formState.configMode === 'advanced' && (
                  <div className="col-md-12 pt-2 border-top">
                    <label className="form-label small fw-semibold d-block">
                      Reported Performance Metrics
                    </label>
                    <div className="d-flex flex-wrap gap-3">
                      {[
                        { id: 'accuracy', label: 'Accuracy' },
                        { id: 'balanced_accuracy', label: 'Balanced Accuracy' },
                        { id: 'f1_macro', label: 'F1 Macro (Unweighted)' },
                        { id: 'f1_weighted', label: 'F1 Weighted' },
                        { id: 'precision_macro', label: 'Precision Macro' },
                        { id: 'recall_macro', label: 'Recall Macro' },
                      ].map((m) => (
                        <div key={m.id} className="form-check form-check-inline">
                          <input
                            className="form-check-input"
                            type="checkbox"
                            id={`metric-${m.id}`}
                            checked={formState.evaluation.metrics.includes(m.id)}
                            onChange={(e) => {
                              const checked = e.target.checked;
                              setFormState((prev) => {
                                const current = prev.evaluation.metrics;
                                const nextMetrics = checked
                                  ? [...current, m.id]
                                  : current.filter((x) => x !== m.id);
                                return {
                                  ...prev,
                                  evaluation: { ...prev.evaluation, metrics: nextMetrics },
                                };
                              });
                            }}
                          />
                          <label className="form-check-label small" htmlFor={`metric-${m.id}`}>
                            {m.label}
                          </label>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* ================================================================= */}
          {/* Right Column: Execution Summary & Submission (4 cols)             */}
          {/* ================================================================= */}
          <div className="col-lg-4">
            <div className="sticky-top" style={{ top: '1.5rem' }}>
              <div className="qml-card p-4 shadow-sm">
                <div className="d-flex align-items-center justify-content-between mb-3 border-bottom pb-2">
                  <h3 className="h6 fw-bold mb-0 text-dark">Configuration Summary</h3>
                  <span
                    className={`badge ${
                      validation.isValid ? 'bg-success text-white' : 'bg-warning text-dark'
                    }`}
                  >
                    {validation.isValid ? 'Valid' : 'Incomplete'}
                  </span>
                </div>

                {/* Summary Metrics List */}
                <ul className="list-unstyled small mb-3">
                  <li className="d-flex justify-content-between py-1 border-bottom">
                    <span className="text-muted">Dataset:</span>
                    <strong className="text-dark text-truncate ms-2" style={{ maxWidth: '180px' }}>
                      {formState.dataset_id}
                    </strong>
                  </li>
                  <li className="d-flex justify-content-between py-1 border-bottom">
                    <span className="text-muted">Comparison Mode:</span>
                    <span className="badge bg-light text-primary border">
                      {formState.comparison_mode === 'matched_reduced'
                        ? 'Mode A (Matched)'
                        : formState.comparison_mode === 'quantum_limited'
                        ? 'Mode B (Q-Limited)'
                        : 'Mode C (Practical)'}
                    </span>
                  </li>
                  <li className="d-flex justify-content-between py-1 border-bottom">
                    <span className="text-muted">Classical Models:</span>
                    <strong className="text-dark">{classicalCount} selected</strong>
                  </li>
                  <li className="d-flex justify-content-between py-1 border-bottom">
                    <span className="text-muted">Quantum Models:</span>
                    <strong className="text-dark">{quantumCount} selected</strong>
                  </li>
                  {quantumCount > 0 && (
                    <>
                      <li className="d-flex justify-content-between py-1 border-bottom">
                        <span className="text-muted">Simulated Qubits:</span>
                        <strong className="text-primary">
                          {formState.selectedModels.vqc
                            ? formState.vqc.n_qubits
                            : formState.qksvm.n_qubits}{' '}
                          Qubits
                        </strong>
                      </li>
                      <li className="d-flex justify-content-between py-1 border-bottom">
                        <span className="text-muted">Circuit Depth:</span>
                        <strong className="text-primary">
                          {formState.selectedModels.vqc
                            ? formState.vqc.circuit_depth
                            : formState.qksvm.circuit_depth}{' '}
                          Layers
                        </strong>
                      </li>
                    </>
                  )}
                  <li className="d-flex justify-content-between py-1 border-bottom">
                    <span className="text-muted">Repeated Seeds:</span>
                    <strong className="text-dark">{formState.evaluation.n_seeds} Runs</strong>
                  </li>
                  <li className="d-flex justify-content-between py-1 bg-light px-2 rounded mt-2">
                    <span className="text-dark fw-semibold">Estimated Workload:</span>
                    <strong className="text-primary">{totalEvaluations} planned runs</strong>
                  </li>
                  <li className="px-2 pb-1 text-end">
                    <span className="text-muted" style={{ fontSize: '0.72rem' }}>
                      Estimate based on {totalModels} models &times; {formState.evaluation.n_seeds} seeds
                    </span>
                  </li>
                </ul>

                {/* Validation Errors Box */}
                {!validation.isValid && (
                  <div className="alert alert-danger py-2 px-3 small mb-3">
                    <div className="fw-semibold mb-1">
                      <i className="bi bi-exclamation-circle me-1" />
                      Configuration Issues:
                    </div>
                    <ul className="mb-0 ps-3">
                      {Object.entries(validation.errors).map(([field, err]) => (
                        <li key={field}>{err}</li>
                      ))}
                    </ul>
                  </div>
                )}

                {/* Warnings Box */}
                {Object.keys(validation.warnings).length > 0 && (
                  <div className="alert alert-warning py-2 px-3 small mb-3">
                    <div className="fw-semibold mb-1">
                      <i className="bi bi-info-circle me-1" />
                      Advisories:
                    </div>
                    <ul className="mb-0 ps-3">
                      {Object.entries(validation.warnings).map(([k, w]) => (
                        <li key={k}>{w}</li>
                      ))}
                    </ul>
                  </div>
                )}

                {/* Actions */}
                <div className="d-grid gap-2">
                  <button
                    type="submit"
                    className="btn btn-primary py-2 fw-semibold shadow-sm"
                    disabled={!validation.isValid || submitting}
                    onClick={handleSubmit}
                    data-testid="submit-experiment-btn"
                  >
                    {submitting ? (
                      <>
                        <span className="spinner-border spinner-border-sm me-2" role="status" />
                        Submitting...
                      </>
                    ) : (
                      <>
                        <i className="bi bi-play-circle me-2" />
                        Submit to Background Worker
                      </>
                    )}
                  </button>

                  <button
                    type="button"
                    className="btn btn-sm btn-outline-secondary"
                    onClick={handleVerifyApi}
                    disabled={!validation.isValid || validatingApi}
                    data-testid="verify-api-btn"
                  >
                    {validatingApi ? (
                      <>
                        <span className="spinner-border spinner-border-sm me-2" role="status" />
                        Checking with API...
                      </>
                    ) : (
                      <>
                        <i className="bi bi-check2-circle me-1" />
                        Verify Parameters (API)
                      </>
                    )}
                  </button>
                </div>
              </div>
            </div>
          </div>
        </div>
      </form>
    </div>
  );
};
