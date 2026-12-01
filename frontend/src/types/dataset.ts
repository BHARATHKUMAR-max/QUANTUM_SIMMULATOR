// =============================================================================
// QML Benchmark Studio — Dataset Schemas & Types
// =============================================================================

export interface BuiltinDatasetResponse {
  dataset_id: 'breast_cancer' | 'wine' | string;
  display_name: string;
  dataset_name?: string;
  description: string;
  sample_count: number;
  feature_count: number;
  class_count: number;
  target_name: string;
  target_column?: string;
  target_classes: string[];
  feature_names: string[];
  feature_types: Record<string, string>;
  source_type: 'builtin';
  status: string;
}

export interface DatasetSourceRequest {
  source_type: 'builtin' | 'upload';
  dataset_name: string;
  file_path?: string | null;
  target_column?: string | null;
}

export interface DatasetMetadata {
  dataset_id: string;
  dataset_name: string;
  source_type: 'builtin' | 'upload' | string;
  sample_count: number;
  feature_count: number;
  class_count?: number | null;
  feature_names: string[];
  class_labels?: string[] | null;
  target_column?: string | null;
  target_distribution?: Record<string, number> | null;
  is_valid: boolean;
}

export interface DatasetUploadResponse {
  upload_id: string;
  dataset_id: string;
  filename: string;
  row_count: number;
  column_count: number;
  column_names: string[];
  column_types: Record<string, string>;
  preview_rows: number;
  preview_data: Record<string, unknown>[];
  candidate_targets: string[];
  validation_status: 'VALID' | 'VALID_WITH_WARNINGS' | 'INVALID' | string;
  message: string;
}

export interface TargetSelectionRequest {
  dataset_id: string;
  target_column: string;
}

export interface TargetSelectionResponse {
  dataset_id: string;
  target_column: string;
  class_labels: string[];
  class_counts: Record<string, number>;
  sample_count: number;
  feature_count: number;
  feature_names: string[];
  message: string;
  class_count?: number | null;
  target_classes?: string[] | null;
  target_distribution?: Record<string, number> | null;
}

export interface ValidationIssueItem {
  code: string;
  severity: 'ERROR' | 'WARNING' | string;
  message: string;
  affected_column?: string | null;
  suggested_action?: string;
}

export interface DatasetValidationRequest {
  dataset_id: string;
  target_column?: string | null;
}

export interface DatasetValidationResponse {
  dataset_id: string;
  validation_status: 'VALID' | 'VALID_WITH_WARNINGS' | 'INVALID' | string;
  is_valid: boolean;
  row_count: number;
  column_count: number;
  selected_target?: string | null;
  feature_columns: string[];
  numerical_columns: string[];
  categorical_columns: string[];
  target_class_distribution: Record<string, unknown>;
  missing_value_summary: Record<string, unknown>;
  duplicate_summary: Record<string, unknown>;
  constant_feature_summary: Record<string, unknown>;
  errors: ValidationIssueItem[];
  warnings: ValidationIssueItem[];
  feature_count?: number | null;
}

export interface DatasetProfileRequest {
  dataset_id?: string | null;
  source_type?: string | null;
  dataset_name?: string | null;
  correlation_threshold?: number;
}

export interface DatasetProfileResponse {
  dataset_id: string;
  dataset_name?: string;
  sample_count: number;
  feature_count: number;
  class_count: number;
  target_column: string;
  feature_names?: string[];
  class_labels?: string[];
  target_classes?: string[];
  class_distribution?: Record<string, number>;
  target_distribution?: Record<string, number>;
  missing_values?: Record<string, unknown>;
  numerical_features?: string[];
  categorical_features?: string[];
  descriptive_statistics?: Record<string, unknown> | null;
  numerical_statistics?: Record<string, Record<string, number | null>> | null;
  feature_statistics?: Record<string, Record<string, number | null>> | null;
  correlation?: Record<string, unknown> | null;
  correlation_matrix?: Record<string, Record<string, number>> | null;
  validation_status?: string;
}

export interface DatasetDeleteResponse {
  dataset_id: string;
  success: boolean;
  deleted?: boolean;
  message: string;
}
