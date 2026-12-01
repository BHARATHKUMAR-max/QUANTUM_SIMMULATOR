import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, waitFor, fireEvent } from '@testing-library/react';
import React from 'react';
import { DatasetStudio } from '../pages/DatasetStudio';
import { datasetService } from '../services/datasetService';
import type {
  BuiltinDatasetResponse,
  DatasetMetadata,
  DatasetProfileResponse,
  DatasetUploadResponse,
  DatasetValidationResponse,
} from '../types/dataset';

describe('DatasetStudio Workspace Page', () => {
  const mockBuiltins: BuiltinDatasetResponse[] = [
    {
      dataset_id: 'breast_cancer',
      display_name: 'Breast Cancer Wisconsin (Diagnostic)',
      description: 'Binary classification benchmark',
      sample_count: 569,
      feature_count: 30,
      class_count: 2,
      target_name: 'target',
      target_classes: ['malignant', 'benign'],
      feature_names: ['mean_radius', 'mean_texture'],
      feature_types: { mean_radius: 'numerical', mean_texture: 'numerical' },
      source_type: 'builtin',
      status: 'available',
    },
    {
      dataset_id: 'wine',
      display_name: 'Wine Recognition Dataset',
      description: 'Multiclass classification benchmark',
      sample_count: 178,
      feature_count: 13,
      class_count: 3,
      target_name: 'target',
      target_classes: ['class_0', 'class_1', 'class_2'],
      feature_names: ['alcohol', 'malic_acid'],
      feature_types: { alcohol: 'numerical', malic_acid: 'numerical' },
      source_type: 'builtin',
      status: 'available',
    },
  ];

  const mockMeta: DatasetMetadata = {
    dataset_id: 'breast_cancer',
    dataset_name: 'Breast Cancer Wisconsin (Diagnostic)',
    source_type: 'builtin',
    sample_count: 569,
    feature_count: 30,
    class_count: 2,
    feature_names: ['mean_radius', 'mean_texture'],
    class_labels: ['malignant', 'benign'],
    target_column: 'target',
    target_distribution: { '0': 212, '1': 357 },
    is_valid: true,
  };

  const mockValidation: DatasetValidationResponse = {
    dataset_id: 'breast_cancer',
    validation_status: 'VALID',
    is_valid: true,
    row_count: 569,
    column_count: 31,
    selected_target: 'target',
    feature_columns: ['mean_radius', 'mean_texture'],
    numerical_columns: ['mean_radius', 'mean_texture'],
    categorical_columns: [],
    target_class_distribution: { '0': 212, '1': 357 },
    missing_value_summary: { total_missing_values: 0, columns_with_missing: [] },
    duplicate_summary: { duplicate_row_count: 0, duplicate_feature_groups: [] },
    constant_feature_summary: { zero_variance_features: [], low_variance_features: [] },
    errors: [],
    warnings: [],
  };

  const mockProfile: DatasetProfileResponse = {
    dataset_id: 'breast_cancer',
    sample_count: 569,
    feature_count: 30,
    class_count: 2,
    target_column: 'target',
    class_distribution: { '0': 212, '1': 357 },
    numerical_statistics: {
      mean_radius: { mean: 14.1273, std: 3.524, min: 6.981, '50%': 13.37, max: 28.11 },
      mean_texture: { mean: 19.2896, std: 4.301, min: 9.71, '50%': 18.84, max: 39.28 },
    },
  };

  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(datasetService, 'getBuiltinDatasets').mockResolvedValue(mockBuiltins);
    vi.spyOn(datasetService, 'getDatasetMetadata').mockResolvedValue(mockMeta);
    vi.spyOn(datasetService, 'validateDataset').mockResolvedValue(mockValidation);
    vi.spyOn(datasetService, 'profileDataset').mockResolvedValue(mockProfile);
  });

  it('renders dataset catalog and selected dataset details', async () => {
    render(<DatasetStudio />);

    expect(screen.getByRole('heading', { name: 'Dataset Studio' })).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByTestId('dataset-catalog-card')).toBeInTheDocument();
      expect(screen.getByTestId('selected-dataset-card')).toBeInTheDocument();
      expect(screen.getByText('569 instances • 30 features • Target Column:')).toBeInTheDocument();
    });
  });

  it('switches selected dataset and triggers fresh metadata/profile fetch', async () => {
    render(<DatasetStudio />);

    await waitFor(() => {
      expect(screen.getByTestId('select-dataset-wine')).toBeInTheDocument();
    });

    const wineBtn = screen.getByTestId('select-dataset-wine');
    fireEvent.click(wineBtn);

    await waitFor(() => {
      expect(datasetService.getDatasetMetadata).toHaveBeenCalledWith('wine');
      expect(datasetService.validateDataset).toHaveBeenCalledWith({ dataset_id: 'wine' });
      expect(datasetService.profileDataset).toHaveBeenCalledWith({ dataset_id: 'wine' });
    });
  });

  it('renders validation audit tab with VALID status', async () => {
    render(<DatasetStudio />);

    await waitFor(() => {
      expect(screen.getByRole('button', { name: /validation audit/i })).toBeInTheDocument();
    });

    const valTab = screen.getByRole('button', { name: /validation audit/i });
    fireEvent.click(valTab);

    await waitFor(() => {
      expect(screen.getByTestId('validation-tab-content')).toBeInTheDocument();
      expect(screen.getByText('All Validation Checks Passed')).toBeInTheDocument();
      expect(screen.getByText('569 rows × 31 cols')).toBeInTheDocument();
    });
  });

  it('renders feature statistics table and filters by feature name', async () => {
    render(<DatasetStudio />);

    await waitFor(() => {
      expect(screen.getByRole('button', { name: /feature statistics/i })).toBeInTheDocument();
    });

    const featTab = screen.getByRole('button', { name: /feature statistics/i });
    fireEvent.click(featTab);

    await waitFor(() => {
      expect(screen.getByTestId('features-tab-content')).toBeInTheDocument();
      expect(screen.getByText('mean_radius')).toBeInTheDocument();
      expect(screen.getByText('mean_texture')).toBeInTheDocument();
    });

    // Filter feature names
    const filterInput = screen.getByPlaceholderText('Filter feature names...');
    fireEvent.change(filterInput, { target: { value: 'radius' } });

    expect(screen.getByText('mean_radius')).toBeInTheDocument();
    expect(screen.queryByText('mean_texture')).not.toBeInTheDocument();
  });

  it('handles CSV upload and updates custom dataset list', async () => {
    const mockUploadResponse: DatasetUploadResponse = {
      upload_id: 'custom-csv-uuid',
      dataset_id: 'custom-csv-uuid',
      filename: 'my_benchmark_data.csv',
      row_count: 100,
      column_count: 5,
      column_names: ['feat1', 'feat2', 'feat3', 'feat4', 'label'],
      column_types: { feat1: 'float64', label: 'int64' },
      preview_rows: 5,
      preview_data: [],
      candidate_targets: ['label'],
      validation_status: 'VALID',
      message: 'Uploaded successfully',
    };

    vi.spyOn(datasetService, 'uploadDataset').mockResolvedValue(mockUploadResponse);

    render(<DatasetStudio />);

    // Select file in input
    const file = new File(['feat1,feat2,label\n1,2,0\n3,4,1'], 'my_benchmark_data.csv', {
      type: 'text/csv',
    });
    const input = document.getElementById('csv-file-input') as HTMLInputElement;
    fireEvent.change(input, { target: { files: [file] } });

    await waitFor(() => {
      expect(screen.getByText('my_benchmark_data.csv')).toBeInTheDocument();
    });

    const uploadBtn = screen.getByRole('button', { name: /confirm & upload csv/i });
    fireEvent.click(uploadBtn);

    await waitFor(() => {
      expect(datasetService.uploadDataset).toHaveBeenCalled();
      expect(screen.getByText(/successfully uploaded/i)).toBeInTheDocument();
    });
  });
});
