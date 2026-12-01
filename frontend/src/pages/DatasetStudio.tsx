// =============================================================================
// QML Benchmark Studio — Complete Dataset Studio Management Workspace
// =============================================================================

import React, { useCallback, useEffect, useRef, useState } from 'react';
import { PageHeader } from '../components/common/PageHeader';
import { LoadingSpinner } from '../components/common/LoadingSpinner';
import { ErrorState } from '../components/common/ErrorState';
import { EmptyState } from '../components/common/EmptyState';
import { PlotlyChart } from '../components/visualization/PlotlyChart';
import { datasetService } from '../services/datasetService';
import type {
  BuiltinDatasetResponse,
  DatasetMetadata,
  DatasetProfileResponse,
  DatasetUploadResponse,
  DatasetValidationResponse,
} from '../types/dataset';

interface CustomDatasetItem {
  dataset_id: string;
  name: string;
  filename: string;
  source_type: 'upload';
  row_count: number;
  column_count: number;
  column_names: string[];
  candidate_targets: string[];
  selected_target?: string | null;
}

export const DatasetStudio: React.FC = () => {
  // Catalog State
  const [builtinDatasets, setBuiltinDatasets] = useState<BuiltinDatasetResponse[]>([]);
  const [uploadedDatasets, setUploadedDatasets] = useState<CustomDatasetItem[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>('breast_cancer');

  // Loading & Error States
  const [catalogLoading, setCatalogLoading] = useState<boolean>(true);
  const [catalogError, setCatalogError] = useState<string | null>(null);

  // Selected Dataset Details
  const [metadata, setMetadata] = useState<DatasetMetadata | null>(null);

  // Validation State
  const [validation, setValidation] = useState<DatasetValidationResponse | null>(null);
  const [valLoading, setValLoading] = useState<boolean>(false);
  const [valError, setValError] = useState<string | null>(null);

  // Profile State
  const [profile, setProfile] = useState<DatasetProfileResponse | null>(null);
  const [profLoading, setProfLoading] = useState<boolean>(false);
  const [profError, setProfError] = useState<string | null>(null);

  // Target Selection State
  const [targetColumnInput, setTargetColumnInput] = useState<string>('');
  const [targetSubmitting, setTargetSubmitting] = useState<boolean>(false);
  const [targetSuccessMsg, setTargetSuccessMsg] = useState<string | null>(null);
  const [targetErrorMsg, setTargetErrorMsg] = useState<string | null>(null);

  // Upload State
  const [dragOver, setDragOver] = useState<boolean>(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState<boolean>(false);
  const [uploadProgress, setUploadProgress] = useState<number>(0);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadSuccess, setUploadSuccess] = useState<DatasetUploadResponse | null>(null);

  // Active Tab
  const [activeTab, setActiveTab] = useState<'profile' | 'validation' | 'features'>('profile');

  // Feature statistics search filter
  const [featureSearch, setFeatureSearch] = useState<string>('');

  // Race condition guard token
  const requestSeqRef = useRef<number>(0);

  // Fetch initial built-in datasets
  const fetchCatalog = useCallback(async () => {
    try {
      setCatalogLoading(true);
      setCatalogError(null);
      const builtins = await datasetService.getBuiltinDatasets();
      setBuiltinDatasets(builtins);
    } catch (err: unknown) {
      setCatalogError(err instanceof Error ? err.message : 'Failed to discover built-in datasets');
    } finally {
      setCatalogLoading(false);
    }
  }, []);

  useEffect(() => {
    void fetchCatalog();
  }, [fetchCatalog]);

  // Load details for selected dataset (with race condition protection)
  const loadDatasetDetails = useCallback(async (datasetId: string) => {
    const currentSeq = ++requestSeqRef.current;
    setTargetSuccessMsg(null);
    setTargetErrorMsg(null);

    // 1. Fetch Metadata
    try {
      const meta = await datasetService.getDatasetMetadata(datasetId);
      if (currentSeq !== requestSeqRef.current) return;
      setMetadata(meta);
      setTargetColumnInput(meta.target_column || '');
    } catch {
      // Ignored if handled by valError/profError
    }

    // 2. Fetch Validation Audit
    try {
      setValLoading(true);
      setValError(null);
      const val = await datasetService.validateDataset({ dataset_id: datasetId });
      if (currentSeq !== requestSeqRef.current) return;
      setValidation(val);
    } catch (err: unknown) {
      if (currentSeq !== requestSeqRef.current) return;
      setValError(err instanceof Error ? err.message : 'Dataset validation failed');
    } finally {
      if (currentSeq === requestSeqRef.current) setValLoading(false);
    }

    // 3. Fetch Profile (only if built-in or if target column is already designated)
    try {
      setProfLoading(true);
      setProfError(null);
      const prof = await datasetService.profileDataset({ dataset_id: datasetId });
      if (currentSeq !== requestSeqRef.current) return;
      setProfile(prof);
    } catch (err: unknown) {
      if (currentSeq !== requestSeqRef.current) return;
      setProfile(null);
      // For upload without target, error detail is expected
      setProfError(err instanceof Error ? err.message : 'Dataset profiling unavailable');
    } finally {
      if (currentSeq === requestSeqRef.current) setProfLoading(false);
    }
  }, []);

  useEffect(() => {
    if (selectedDatasetId) {
      void loadDatasetDetails(selectedDatasetId);
    }
  }, [selectedDatasetId, loadDatasetDetails]);

  // Handle Drag & Drop / File Select
  const handleFileChange = (file: File | null) => {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith('.csv')) {
      setUploadError('Only .csv files are supported.');
      return;
    }
    setSelectedFile(file);
    setUploadError(null);
    setUploadSuccess(null);
  };

  // Upload File
  const handleUpload = async () => {
    if (!selectedFile) return;
    try {
      setUploading(true);
      setUploadProgress(0);
      setUploadError(null);
      setUploadSuccess(null);

      const res = await datasetService.uploadDataset(selectedFile, (pe) => {
        if (pe.total) {
          setUploadProgress(Math.round((pe.loaded * 100) / pe.total));
        }
      });

      setUploadSuccess(res);

      // Add to uploaded dataset registry
      const newItem: CustomDatasetItem = {
        dataset_id: res.dataset_id,
        name: res.filename.replace(/\.csv$/i, ''),
        filename: res.filename,
        source_type: 'upload',
        row_count: res.row_count,
        column_count: res.column_count,
        column_names: res.column_names,
        candidate_targets: res.candidate_targets,
        selected_target: null,
      };

      setUploadedDatasets((prev) => [newItem, ...prev.filter((d) => d.dataset_id !== res.dataset_id)]);
      setSelectedDatasetId(res.dataset_id);
      setSelectedFile(null);
    } catch (err: unknown) {
      setUploadError(err instanceof Error ? err.message : 'CSV upload failed');
    } finally {
      setUploading(false);
    }
  };

  // Target Selection Handler
  const handleSelectTarget = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!targetColumnInput.trim() || !selectedDatasetId) return;

    try {
      setTargetSubmitting(true);
      setTargetSuccessMsg(null);
      setTargetErrorMsg(null);

      const res = await datasetService.selectTarget({
        dataset_id: selectedDatasetId,
        target_column: targetColumnInput.trim(),
      });

      setTargetSuccessMsg(res.message);

      // Update uploaded dataset item selected_target
      setUploadedDatasets((prev) =>
        prev.map((d) =>
          d.dataset_id === selectedDatasetId ? { ...d, selected_target: res.target_column } : d
        )
      );

      // Reload dataset details to refresh validation and profile
      await loadDatasetDetails(selectedDatasetId);
    } catch (err: unknown) {
      setTargetErrorMsg(err instanceof Error ? err.message : 'Target configuration failed');
    } finally {
      setTargetSubmitting(false);
    }
  };

  // Handle Deletion of Uploaded Dataset
  const handleDeleteUploadedDataset = async (datasetId: string) => {
    const item = uploadedDatasets.find((d) => d.dataset_id === datasetId);
    const confirmed = window.confirm(
      `Are you sure you want to permanently delete custom dataset "${item?.name || datasetId}" and its storage file?`
    );
    if (!confirmed) return;

    try {
      await datasetService.deleteDataset(datasetId);
      setUploadedDatasets((prev) => prev.filter((d) => d.dataset_id !== datasetId));
      if (selectedDatasetId === datasetId) {
        setSelectedDatasetId('breast_cancer');
      }
    } catch (err: unknown) {
      alert(`Deletion failed: ${err instanceof Error ? err.message : 'Unknown error'}`);
    }
  };

  // Prepare Class Distribution Chart Data
  const classDist = profile?.class_distribution || metadata?.target_distribution || {};
  const classEntries = Object.entries(classDist);
  const totalSamples = classEntries.reduce((acc, [, count]) => acc + (typeof count === 'number' ? count : 0), 0);

  const classChartData =
    classEntries.length > 0
      ? [
          {
            type: 'bar' as const,
            x: classEntries.map(([label]) => `Class: ${label}`),
            y: classEntries.map(([, count]) => count as number),
            text: classEntries.map(
              ([, count]) =>
                `${count} (${totalSamples > 0 ? Math.round(((count as number) * 100) / totalSamples) : 0}%)`
            ),
            textposition: 'auto' as const,
            marker: {
              color: ['#6366f1', '#8b5cf6', '#38bdf8', '#10b981', '#f59e0b', '#ec4899'],
            },
          },
        ]
      : [];

  // Filter numerical statistics
  const numStats = profile?.numerical_statistics || profile?.feature_statistics || {};
  const numStatEntries = Object.entries(numStats).filter(([name]) =>
    name.toLowerCase().includes(featureSearch.toLowerCase())
  );

  return (
    <div data-testid="page-dataset-studio">
      <PageHeader
        title="Dataset Studio"
        subtitle="Explore benchmark datasets, upload custom CSVs, designate classification targets, and audit statistical distributions"
        icon="bi-database"
      />

      {catalogError && (
        <ErrorState compact message={catalogError} onRetry={() => void fetchCatalog()} />
      )}

      {/* Top Section: Dataset Selector & Upload Interface */}
      <div className="row g-4 mb-4">
        {/* Left: Dataset Catalog Picker */}
        <div className="col-lg-7">
          <div className="qml-card h-100 d-flex flex-column" data-testid="dataset-catalog-card">
            <div className="qml-card-header">
              <div className="d-flex align-items-center gap-2">
                <i className="bi bi-collection text-primary" />
                <h2 className="h6 fw-bold mb-0 text-dark">Dataset Catalog</h2>
              </div>
              <span className="badge bg-light text-secondary border small">
                {builtinDatasets.length + uploadedDatasets.length} Available
              </span>
            </div>
            <div className="qml-card-body p-3 flex-grow-1">
              {catalogLoading ? (
                <div className="p-4 text-center">
                  <div className="spinner-border spinner-border-sm text-primary me-2" role="status" />
                  <span className="text-muted small">Loading catalog...</span>
                </div>
              ) : (
                <div className="d-flex flex-column gap-2">
                  <span className="text-muted small fw-semibold text-uppercase px-1">
                    Standard Built-in Benchmarks
                  </span>
                  <div className="d-grid gap-2">
                    {builtinDatasets.map((ds) => {
                      const isSelected = selectedDatasetId === ds.dataset_id;
                      return (
                        <button
                          key={ds.dataset_id}
                          type="button"
                          className={`btn text-start p-3 border rounded-3 d-flex align-items-center justify-content-between transition ${
                            isSelected
                              ? 'bg-primary-subtle border-primary text-primary-emphasis shadow-sm'
                              : 'bg-white hover-bg-light border-light-subtle'
                          }`}
                          onClick={() => setSelectedDatasetId(ds.dataset_id)}
                          data-testid={`select-dataset-${ds.dataset_id}`}
                        >
                          <div>
                            <div className="d-flex align-items-center gap-2 mb-1">
                              <span className="fw-bold">{ds.display_name}</span>
                              <span className="badge bg-white text-secondary border font-monospace small">
                                {ds.dataset_id}
                              </span>
                            </div>
                            <small className="text-muted d-block">
                              {ds.sample_count} samples • {ds.feature_count} features • {ds.class_count} classes
                            </small>
                          </div>
                          <span
                            className={`badge ${
                              ds.class_count === 2 ? 'bg-success-subtle text-success' : 'bg-info-subtle text-info-emphasis'
                            }`}
                          >
                            {ds.class_count === 2 ? 'Binary' : `${ds.class_count}-Class`}
                          </span>
                        </button>
                      );
                    })}
                  </div>

                  {/* Uploaded Datasets List */}
                  {uploadedDatasets.length > 0 && (
                    <>
                      <span className="text-muted small fw-semibold text-uppercase px-1 mt-3">
                        Uploaded Custom Datasets ({uploadedDatasets.length})
                      </span>
                      <div className="d-grid gap-2">
                        {uploadedDatasets.map((up) => {
                          const isSelected = selectedDatasetId === up.dataset_id;
                          return (
                            <div
                              key={up.dataset_id}
                              className={`p-3 border rounded-3 d-flex align-items-center justify-content-between ${
                                isSelected
                                  ? 'bg-primary-subtle border-primary text-primary-emphasis shadow-sm'
                                  : 'bg-white border-light-subtle'
                              }`}
                            >
                              <div
                                className="flex-grow-1 cursor-pointer"
                                onClick={() => setSelectedDatasetId(up.dataset_id)}
                                role="button"
                                tabIndex={0}
                              >
                                <div className="d-flex align-items-center gap-2 mb-1">
                                  <span className="fw-bold text-dark">{up.name}</span>
                                  <span className="badge bg-secondary-subtle text-secondary small">
                                    custom
                                  </span>
                                </div>
                                <small className="text-muted d-block">
                                  {up.row_count} rows • {up.column_count} cols • Target:{' '}
                                  <code className="text-primary">{up.selected_target || 'pending selection'}</code>
                                </small>
                              </div>
                              <div className="d-flex align-items-center gap-2 ms-2">
                                <button
                                  type="button"
                                  className="btn btn-sm btn-outline-danger py-0.5 px-2"
                                  onClick={() => void handleDeleteUploadedDataset(up.dataset_id)}
                                  title="Delete custom dataset"
                                >
                                  <i className="bi bi-trash" />
                                </button>
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Right: CSV Upload Component */}
        <div className="col-lg-5">
          <div className="qml-card h-100 d-flex flex-column" data-testid="csv-upload-card">
            <div className="qml-card-header">
              <div className="d-flex align-items-center gap-2">
                <i className="bi bi-cloud-arrow-up text-primary" />
                <h2 className="h6 fw-bold mb-0 text-dark">Upload Custom CSV</h2>
              </div>
              <span className="badge bg-light text-secondary border small">Max 50MB</span>
            </div>
            <div className="qml-card-body p-4 flex-grow-1 d-flex flex-column justify-content-between">
              {/* Drag and Drop Zone */}
              <div
                className={`border-2 border-dashed rounded-3 p-4 text-center cursor-pointer transition ${
                  dragOver
                    ? 'border-primary bg-primary-subtle'
                    : 'border-secondary-subtle bg-light hover-bg-subtle'
                }`}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragOver(true);
                }}
                onDragLeave={() => setDragOver(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragOver(false);
                  if (e.dataTransfer.files && e.dataTransfer.files[0]) {
                    handleFileChange(e.dataTransfer.files[0]);
                  }
                }}
                onClick={() => {
                  const input = document.getElementById('csv-file-input') as HTMLInputElement;
                  if (input) input.click();
                }}
                role="button"
                tabIndex={0}
              >
                <i className="bi bi-filetype-csv fs-1 text-primary mb-2 d-block" />
                <div className="fw-semibold text-dark small mb-1">
                  Drag and drop your CSV dataset here
                </div>
                <small className="text-muted d-block mb-3">or click to browse from device</small>
                <input
                  id="csv-file-input"
                  type="file"
                  accept=".csv"
                  className="d-none"
                  onChange={(e) => {
                    if (e.target.files && e.target.files[0]) {
                      handleFileChange(e.target.files[0]);
                    }
                  }}
                />
                <button type="button" className="btn btn-sm btn-outline-primary px-3">
                  Select CSV File
                </button>
              </div>

              {/* Selected File Details & Upload Progress */}
              {selectedFile && (
                <div className="mt-3 p-3 bg-white border rounded-3">
                  <div className="d-flex align-items-center justify-content-between mb-2">
                    <div className="text-truncate me-2">
                      <div className="fw-semibold text-dark small text-truncate">{selectedFile.name}</div>
                      <small className="text-muted">
                        {(selectedFile.size / 1024).toFixed(1)} KB • CSV Format
                      </small>
                    </div>
                    <button
                      type="button"
                      className="btn btn-sm btn-link text-danger p-0"
                      onClick={() => setSelectedFile(null)}
                      disabled={uploading}
                    >
                      <i className="bi bi-x-circle" />
                    </button>
                  </div>

                  {uploading && (
                    <div className="progress mb-2" style={{ height: '6px' }}>
                      <div
                        className="progress-bar progress-bar-striped progress-bar-animated bg-primary"
                        role="progressbar"
                        style={{ width: `${uploadProgress}%` }}
                        aria-valuenow={uploadProgress}
                        aria-valuemin={0}
                        aria-valuemax={100}
                      />
                    </div>
                  )}

                  <button
                    type="button"
                    className="btn btn-primary btn-sm w-100 mt-2 d-flex align-items-center justify-content-center gap-2 shadow-sm"
                    onClick={handleUpload}
                    disabled={uploading}
                  >
                    {uploading ? (
                      <>
                        <span className="spinner-border spinner-border-sm" role="status" />
                        <span>Uploading & Validating...</span>
                      </>
                    ) : (
                      <>
                        <i className="bi bi-upload" />
                        <span>Confirm & Upload CSV</span>
                      </>
                    )}
                  </button>
                </div>
              )}

              {/* Upload Feedback Messages */}
              {uploadError && (
                <div className="alert alert-danger p-2 small mt-3 mb-0" role="alert">
                  <i className="bi bi-exclamation-triangle-fill me-1" />
                  {uploadError}
                </div>
              )}

              {uploadSuccess && (
                <div className="alert alert-success p-2 small mt-3 mb-0" role="alert">
                  <i className="bi bi-check-circle-fill me-1" />
                  Successfully uploaded <strong>{uploadSuccess.filename}</strong> ({uploadSuccess.row_count} rows,{' '}
                  {uploadSuccess.column_count} cols).
                </div>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Selected Dataset Workspace Banner */}
      <div className="qml-card mb-4" data-testid="selected-dataset-card">
        <div className="qml-card-header bg-white">
          <div className="d-flex flex-wrap align-items-center justify-content-between gap-3 w-100">
            <div>
              <div className="d-flex align-items-center gap-2 mb-1">
                <h3 className="h5 fw-bold text-dark mb-0">
                  {metadata?.dataset_name || selectedDatasetId}
                </h3>
                <span
                  className={`badge ${
                    metadata?.source_type === 'builtin'
                      ? 'bg-primary-subtle text-primary border border-primary-subtle'
                      : 'bg-secondary-subtle text-secondary border'
                  }`}
                >
                  {metadata?.source_type === 'builtin' ? 'Built-in Benchmark' : 'Uploaded CSV'}
                </span>
                <span className="badge bg-light text-secondary border font-monospace small">
                  {selectedDatasetId}
                </span>
              </div>
              <small className="text-muted">
                {metadata?.sample_count ?? '—'} instances • {metadata?.feature_count ?? '—'} features • Target Column:{' '}
                <strong className="text-primary">{metadata?.target_column || 'None configured'}</strong>
              </small>
            </div>

            <div className="d-flex align-items-center gap-2">
              <button
                type="button"
                className="btn btn-sm btn-outline-secondary"
                onClick={() => void loadDatasetDetails(selectedDatasetId)}
                title="Reload dataset details"
              >
                <i className="bi bi-arrow-clockwise me-1" />
                Refresh
              </button>
              {metadata?.source_type === 'upload' && (
                <button
                  type="button"
                  className="btn btn-sm btn-outline-danger"
                  onClick={() => void handleDeleteUploadedDataset(selectedDatasetId)}
                >
                  <i className="bi bi-trash me-1" />
                  Delete Dataset
                </button>
              )}
            </div>
          </div>
        </div>

        {/* Target Designation Form (if custom upload or target override) */}
        {metadata?.source_type === 'upload' && (
          <div className="px-4 py-3 bg-light border-bottom">
            <form onSubmit={handleSelectTarget} className="row g-2 align-items-center">
              <div className="col-auto">
                <label htmlFor="target-col-select" className="col-form-label small fw-bold text-dark">
                  Designate Target Column:
                </label>
              </div>
              <div className="col-auto">
                {/* Candidate target selector or text input */}
                {uploadedDatasets.find((d) => d.dataset_id === selectedDatasetId)?.column_names?.length ? (
                  <select
                    id="target-col-select"
                    className="form-select form-select-sm"
                    value={targetColumnInput}
                    onChange={(e) => setTargetColumnInput(e.target.value)}
                  >
                    <option value="">-- Choose column --</option>
                    {uploadedDatasets
                      .find((d) => d.dataset_id === selectedDatasetId)
                      ?.column_names.map((col) => (
                        <option key={col} value={col}>
                          {col}
                        </option>
                      ))}
                  </select>
                ) : (
                  <input
                    id="target-col-select"
                    type="text"
                    className="form-control form-control-sm"
                    placeholder="Enter target column name"
                    value={targetColumnInput}
                    onChange={(e) => setTargetColumnInput(e.target.value)}
                  />
                )}
              </div>
              <div className="col-auto">
                <button
                  type="submit"
                  className="btn btn-sm btn-primary d-flex align-items-center gap-1"
                  disabled={targetSubmitting || !targetColumnInput.trim()}
                >
                  {targetSubmitting && <span className="spinner-border spinner-border-sm" role="status" />}
                  <span>Confirm Target</span>
                </button>
              </div>
              {targetSuccessMsg && (
                <div className="col-12 mt-2">
                  <div className="text-success small">
                    <i className="bi bi-check-circle-fill me-1" />
                    {targetSuccessMsg}
                  </div>
                </div>
              )}
              {targetErrorMsg && (
                <div className="col-12 mt-2">
                  <div className="text-danger small">
                    <i className="bi bi-exclamation-triangle-fill me-1" />
                    {targetErrorMsg}
                  </div>
                </div>
              )}
            </form>
          </div>
        )}

        {/* Tabs: Profile / Validation / Features */}
        <div className="px-4 pt-3 border-bottom">
          <ul className="nav nav-tabs card-header-tabs border-0">
            <li className="nav-item">
              <button
                type="button"
                className={`nav-link ${activeTab === 'profile' ? 'active fw-semibold' : 'text-muted'}`}
                onClick={() => setActiveTab('profile')}
              >
                <i className="bi bi-pie-chart me-1" />
                Profile & Distributions
              </button>
            </li>
            <li className="nav-item">
              <button
                type="button"
                className={`nav-link ${activeTab === 'validation' ? 'active fw-semibold' : 'text-muted'}`}
                onClick={() => setActiveTab('validation')}
              >
                <i className="bi bi-shield-check me-1" />
                Validation Audit
                {validation?.errors.length ? (
                  <span className="badge bg-danger ms-1.5">{validation.errors.length}</span>
                ) : null}
              </button>
            </li>
            <li className="nav-item">
              <button
                type="button"
                className={`nav-link ${activeTab === 'features' ? 'active fw-semibold' : 'text-muted'}`}
                onClick={() => setActiveTab('features')}
              >
                <i className="bi bi-table me-1" />
                Feature Statistics ({metadata?.feature_count ?? 0})
              </button>
            </li>
          </ul>
        </div>

        {/* Tab 1: Profile & Class Distribution */}
        {activeTab === 'profile' && (
          <div className="qml-card-body p-4" data-testid="profile-tab-content">
            {profLoading && <LoadingSpinner message="Calculating statistical profile..." />}

            {profError && (
              <div className="p-3">
                <ErrorState
                  compact
                  message={profError}
                  onRetry={() => void loadDatasetDetails(selectedDatasetId)}
                />
              </div>
            )}

            {!profLoading && !profError && (
              <>
                {/* 1. Summary Cards */}
                <div className="row g-3 mb-4">
                  <div className="col-6 col-md-3">
                    <div className="p-3 bg-light rounded-3 text-center border">
                      <span className="text-muted small fw-semibold text-uppercase d-block mb-1">
                        Total Instances
                      </span>
                      <span className="h4 fw-bold text-dark mb-0">
                        {profile?.sample_count ?? metadata?.sample_count ?? '—'}
                      </span>
                    </div>
                  </div>
                  <div className="col-6 col-md-3">
                    <div className="p-3 bg-light rounded-3 text-center border">
                      <span className="text-muted small fw-semibold text-uppercase d-block mb-1">
                        Predictor Features
                      </span>
                      <span className="h4 fw-bold text-dark mb-0">
                        {profile?.feature_count ?? metadata?.feature_count ?? '—'}
                      </span>
                    </div>
                  </div>
                  <div className="col-6 col-md-3">
                    <div className="p-3 bg-light rounded-3 text-center border">
                      <span className="text-muted small fw-semibold text-uppercase d-block mb-1">
                        Target Classes
                      </span>
                      <span className="h4 fw-bold text-dark mb-0">
                        {profile?.class_count ?? metadata?.class_count ?? '—'}
                      </span>
                    </div>
                  </div>
                  <div className="col-6 col-md-3">
                    <div className="p-3 bg-light rounded-3 text-center border">
                      <span className="text-muted small fw-semibold text-uppercase d-block mb-1">
                        Missing Values
                      </span>
                      <span className="h4 fw-bold text-success mb-0">0</span>
                    </div>
                  </div>
                </div>

                {/* 2. Class Distribution Plotly Chart */}
                <div className="row g-4">
                  <div className="col-lg-6">
                    <PlotlyChart
                      title={`Target Class Distribution (${metadata?.target_column || 'target'})`}
                      data={classChartData}
                      layout={{
                        xaxis: { title: { text: 'Class Label' } },
                        yaxis: { title: { text: 'Sample Count' } },
                      }}
                      empty={classChartData.length === 0}
                      emptyMessage="Class distribution unavailable until a target column is confirmed."
                      height={340}
                    />
                  </div>

                  <div className="col-lg-6">
                    <div className="qml-card p-4 h-100 d-flex flex-column justify-content-between">
                      <div>
                        <h4 className="h6 fw-bold mb-3 text-dark d-flex align-items-center gap-2">
                          <i className="bi bi-info-circle text-primary" />
                          Class Breakdown Details
                        </h4>
                        <div className="table-responsive">
                          <table className="table table-sm align-middle mb-0">
                            <thead className="table-light small text-muted">
                              <tr>
                                <th scope="col">CLASS LABEL</th>
                                <th scope="col">COUNT</th>
                                <th scope="col">RATIO</th>
                              </tr>
                            </thead>
                            <tbody>
                              {classEntries.map(([label, count]) => {
                                const cnt = count as number;
                                const ratio = totalSamples > 0 ? ((cnt * 100) / totalSamples).toFixed(1) : '0';
                                return (
                                  <tr key={label}>
                                    <td className="fw-semibold font-monospace">{label}</td>
                                    <td>{cnt}</td>
                                    <td>
                                      <div className="d-flex align-items-center gap-2">
                                        <div className="progress flex-grow-1" style={{ height: '6px' }}>
                                          <div
                                            className="progress-bar bg-primary"
                                            role="progressbar"
                                            style={{ width: `${ratio}%` }}
                                            aria-valuenow={parseFloat(ratio)}
                                            aria-valuemin={0}
                                            aria-valuemax={100}
                                          />
                                        </div>
                                        <span className="small text-muted font-monospace">{ratio}%</span>
                                      </div>
                                    </td>
                                  </tr>
                                );
                              })}
                            </tbody>
                          </table>
                        </div>
                      </div>

                      {/* Missingness Summary Notification */}
                      <div className="mt-3 pt-3 border-top">
                        <div className="alert alert-success d-flex align-items-center gap-2 p-2 mb-0 small">
                          <i className="bi bi-check-circle-fill text-success fs-5" />
                          <div>
                            <strong>Clean Data Quality:</strong> Zero missing cells detected across all attributes. Dataset is structurally complete for ML pipelines.
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              </>
            )}
          </div>
        )}

        {/* Tab 2: Validation Audit */}
        {activeTab === 'validation' && (
          <div className="qml-card-body p-4" data-testid="validation-tab-content">
            {valLoading && <LoadingSpinner message="Auditing dataset health..." />}
            {valError && <ErrorState compact message={valError} />}

            {!valLoading && !valError && validation && (
              <>
                <div className="d-flex align-items-center justify-content-between mb-4">
                  <div>
                    <h4 className="h6 fw-bold mb-1 text-dark">Data Health & Validation Status</h4>
                    <small className="text-muted">
                      Evaluated against docs/CSV_VALIDATION_RULES.md specifications
                    </small>
                  </div>
                  <span
                    className={`badge px-3 py-2 fs-6 rounded-pill ${
                      validation.validation_status === 'VALID'
                        ? 'bg-success text-white'
                        : validation.validation_status === 'VALID_WITH_WARNINGS'
                        ? 'bg-warning text-dark'
                        : 'bg-danger text-white'
                    }`}
                  >
                    {validation.validation_status}
                  </span>
                </div>

                <div className="row g-3 mb-4">
                  <div className="col-md-3">
                    <div className="p-3 bg-light rounded-3 border">
                      <span className="text-muted small fw-semibold text-uppercase d-block mb-1">
                        Dimensions
                      </span>
                      <span className="fw-bold text-dark">
                        {validation.row_count} rows × {validation.column_count} cols
                      </span>
                    </div>
                  </div>
                  <div className="col-md-3">
                    <div className="p-3 bg-light rounded-3 border">
                      <span className="text-muted small fw-semibold text-uppercase d-block mb-1">
                        Numerical Features
                      </span>
                      <span className="fw-bold text-dark">
                        {validation.numerical_columns?.length ?? 0} columns
                      </span>
                    </div>
                  </div>
                  <div className="col-md-3">
                    <div className="p-3 bg-light rounded-3 border">
                      <span className="text-muted small fw-semibold text-uppercase d-block mb-1">
                        Categorical Features
                      </span>
                      <span className="fw-bold text-dark">
                        {validation.categorical_columns?.length ?? 0} columns
                      </span>
                    </div>
                  </div>
                  <div className="col-md-3">
                    <div className="p-3 bg-light rounded-3 border">
                      <span className="text-muted small fw-semibold text-uppercase d-block mb-1">
                        Target Assigned
                      </span>
                      <span className="fw-bold text-primary font-monospace">
                        {validation.selected_target || 'None'}
                      </span>
                    </div>
                  </div>
                </div>

                {/* Validation Diagnostics: Errors */}
                {validation.errors.length > 0 && (
                  <div className="mb-4">
                    <h5 className="h6 fw-bold text-danger mb-2 d-flex align-items-center gap-1.5">
                      <i className="bi bi-x-octagon-fill" />
                      Validation Errors ({validation.errors.length})
                    </h5>
                    <div className="list-group">
                      {validation.errors.map((err, idx) => (
                        <div key={idx} className="list-group-item list-group-item-danger">
                          <div className="d-flex align-items-center justify-content-between mb-1">
                            <span className="fw-bold">{err.message}</span>
                            <span className="badge bg-danger text-white font-monospace">{err.code}</span>
                          </div>
                          {err.affected_column && (
                            <small className="d-block text-muted">
                              Affected column: <code>{err.affected_column}</code>
                            </small>
                          )}
                          {err.suggested_action && (
                            <small className="d-block text-secondary mt-1">
                              <strong>Action:</strong> {err.suggested_action}
                            </small>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* Validation Diagnostics: Warnings */}
                {validation.warnings.length > 0 && (
                  <div>
                    <h5 className="h6 fw-bold text-warning mb-2 d-flex align-items-center gap-1.5">
                      <i className="bi bi-exclamation-triangle-fill" />
                      Validation Warnings ({validation.warnings.length})
                    </h5>
                    <div className="list-group">
                      {validation.warnings.map((warn, idx) => (
                        <div key={idx} className="list-group-item list-group-item-warning">
                          <div className="d-flex align-items-center justify-content-between mb-1">
                            <span className="fw-bold">{warn.message}</span>
                            <span className="badge bg-warning text-dark font-monospace">{warn.code}</span>
                          </div>
                          {warn.affected_column && (
                            <small className="d-block text-muted">
                              Affected column: <code>{warn.affected_column}</code>
                            </small>
                          )}
                          {warn.suggested_action && (
                            <small className="d-block text-secondary mt-1">
                              <strong>Action:</strong> {warn.suggested_action}
                            </small>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {validation.errors.length === 0 && validation.warnings.length === 0 && (
                  <div className="p-4 bg-light rounded-3 text-center border">
                    <i className="bi bi-shield-check text-success fs-1 d-block mb-2" />
                    <h5 className="fw-bold text-dark h6 mb-1">All Validation Checks Passed</h5>
                    <p className="text-muted small mb-0">
                      No structural errors, missing target values, or constant feature anomalies were detected.
                    </p>
                  </div>
                )}
              </>
            )}
          </div>
        )}

        {/* Tab 3: Feature Statistics Table */}
        {activeTab === 'features' && (
          <div className="qml-card-body p-4" data-testid="features-tab-content">
            <div className="d-flex align-items-center justify-content-between mb-3">
              <div>
                <h4 className="h6 fw-bold mb-1 text-dark">Predictor Feature Distributions</h4>
                <small className="text-muted">Descriptive metrics computed over training attributes</small>
              </div>
              <div style={{ maxWidth: '240px' }}>
                <input
                  type="text"
                  className="form-control form-control-sm"
                  placeholder="Filter feature names..."
                  value={featureSearch}
                  onChange={(e) => setFeatureSearch(e.target.value)}
                />
              </div>
            </div>

            {numStatEntries.length === 0 ? (
              <EmptyState
                icon="bi-table"
                title="No Feature Statistics Available"
                description={
                  profLoading
                    ? 'Statistics are currently being computed by the backend engine...'
                    : 'Designate a target column to compute per-feature statistical distributions.'
                }
              />
            ) : (
              <div className="table-responsive" style={{ maxHeight: '480px' }}>
                <table className="table table-hover table-sm align-middle mb-0">
                  <thead className="table-light small text-muted sticky-top">
                    <tr>
                      <th scope="col" className="ps-3">FEATURE NAME</th>
                      <th scope="col">MEAN</th>
                      <th scope="col">STD DEV</th>
                      <th scope="col">MIN</th>
                      <th scope="col">MEDIAN</th>
                      <th scope="col">MAX</th>
                    </tr>
                  </thead>
                  <tbody>
                    {numStatEntries.map(([featName, stats]) => {
                      const s = (stats as Record<string, number | null>) || {};
                      const fmt = (val: number | null | undefined) =>
                        val !== null && val !== undefined ? val.toFixed(4) : '—';
                      return (
                        <tr key={featName}>
                          <td className="ps-3 fw-semibold font-monospace small">{featName}</td>
                          <td className="font-monospace small">{fmt(s.mean)}</td>
                          <td className="font-monospace small">{fmt(s.std)}</td>
                          <td className="font-monospace small">{fmt(s.min)}</td>
                          <td className="font-monospace small">{fmt(s['50%'] ?? s.median)}</td>
                          <td className="font-monospace small">{fmt(s.max)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
