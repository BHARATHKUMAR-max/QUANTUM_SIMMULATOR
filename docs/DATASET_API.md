# QML Benchmark Studio — Dataset API Specification & Architecture

**Milestone:** Day 44 — Implement Dataset API  
**Status:** Complete & Production Ready  
**Workspace:** `D:\QUANTUM_PROJECT\`  
**Module:** `backend/api/routes/datasets.py`  
**Manager:** `backend/api/dataset_manager.py`  
**Storage:** `backend/storage/uploads/`  
**Schemas:** `backend/api/schemas/datasets.py`  
**Test Suites:** `tests/test_api_datasets.py`, `tests/test_api.py`

---

## 1. Architectural Overview

The **Dataset API** provides a secure, high-performance RESTful bridge connecting the React + TypeScript frontend dashboard to the existing Python dataset ingestion and validation engines.

Crucially, **no loading, validation, or profiling logic is duplicated**. The API delegates all domain operations directly to the audited research engines built in Days 4–12:
- `backend/data/dataset_loader.py`: In-memory bundle generation (`DatasetBundle`).
- `backend/data/csv_validator.py`: Comprehensive data health and compliance auditing (`validate_csv_dataset`).
- `backend/data/dataset_profiler.py`: Statistical summarization, missing value detection, and collinearity assessment (`profile_dataset`).
- `backend/api/dataset_manager.py`: Central registry and lifecycle manager orchestrating storage, streaming uploads, security controls, and bundle caching.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                       React + TypeScript Web Frontend                       │
│                        (Dataset Management UI Module)                       │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │ HTTP / JSON / multipart
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          FastAPI Dataset Router                             │
│                         `backend/api/routes/datasets.py`                    │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           Dataset Manager Engine                            │
│                       `backend/api/dataset_manager.py`                      │
│                                                                             │
│  - Streaming file receiver (chunked 64 KB, 10 MB hard cap)                  │
│  - UUID storage generator (backend/storage/uploads/<uuid>.csv)              │
│  - In-memory dataset registry & metadata cache                              │
│  - Physical disk cleanup on deletion or upload failure                      │
└──────┬───────────────────────┬───────────────────────┬──────────────────────┘
       │                       │                       │
       ▼                       ▼                       ▼
┌──────────────┐       ┌──────────────┐       ┌──────────────┐
│  Built-ins   │       │ CSVValidator │       │   Profiler   │
│ Breast Cancer│       │  Audit Rules │       │ Correlations │
│ Wine Dataset │       │ (15+ checks) │       │ Statistics   │
└──────────────┘       └──────────────┘       └──────────────┘
```

---

## 2. Security Architecture & Safeguards

The Dataset API implements rigorous enterprise and research guardrails to prevent denial-of-service, arbitrary file upload, and filesystem traversal:

1. **Upload Size Ceiling (10 MB):**
   - Files are received as async streams in 64 KB chunks.
   - A running byte counter monitors transfer volume.
   - If total bytes exceed `settings.MAX_UPLOAD_SIZE_BYTES` (10,485,760 bytes), transfer halts immediately, the partial file is removed from disk, and an HTTP `413 Payload Too Large` error is returned.
2. **File Extension & Content Type Verification:**
   - Only `.csv` extensions (case-insensitive) are accepted.
   - Non-CSV files (`.txt`, `.json`, `.xlsx`, `.exe`, `.tsv`) are rejected immediately with HTTP `415 Unsupported Media Type`.
3. **Server-Generated Storage Paths:**
   - Original client filenames are **never** used to construct filesystem paths.
   - Uploads are saved as `backend/storage/uploads/{uuid4}.csv`.
   - Client filenames are sanitized using `Path(filename).name` (stripping directory traversal sequences such as `../../`) and stored purely for display metadata.
4. **Encoding & Structure Verification:**
   - Files must decode under standard `UTF-8` or `UTF-8 with BOM` (`utf-8-sig`).
   - Files containing non-UTF-8 binary data or null bytes trigger HTTP `422 Unprocessable Entity`.
   - Empty files (0 bytes) and files containing only whitespace or headers without data rows trigger HTTP `422 Unprocessable Entity`.
5. **No Exposure of Host Paths:**
   - Absolute filesystem paths are strictly withheld from all client responses. Responses return canonical `dataset_id` UUIDs.

---

## 3. Dataset Lifecycle & State Machine

Every dataset in the QML Benchmark Studio transitions through a deterministic lifecycle:

```
[ Built-in Dataset ] ──────────────────────────────────────────┐
  (breast_cancer, wine)                                        │
                                                               ▼
[ CSV File Upload ] ───► [ Registered (Unconfigured) ] ───► [ Validated & Target Selected ] ───► [ Profiled / Ready ]
   (POST /upload)            (Candidate targets detected)        (POST /select-target)              (POST /profile)
                                                                       │                                   │
                                                                       ▼                                   ▼
                                                             [ Available for ML ]                [ Available for QML ]
                                                             (Classical Models)                  (PennyLane Circuits)
```

1. **Discovery:** Built-in benchmarks (`breast_cancer`, `wine`) are pre-registered and permanently accessible.
2. **Ingestion (`POST /upload`):** User uploads a CSV. It is streamed to disk, verified, assigned a UUID, and inspected for candidate targets.
3. **Configuration (`POST /select-target`):** User chooses a target column. The engine verifies classification validity:
   - Must exist in columns.
   - Must contain zero missing values.
   - Must possess at least 2 distinct classes.
   - Must not have 100% unique values (rejecting identifier/index columns).
   - Must meet minimum observation counts ($\ge 15$ rows for benchmark partitioning).
4. **Validation (`POST /validate`):** Audits feature columns for missing values, zero-variance/constant features, and duplicate headers.
5. **Profiling (`POST /profile`):** Generates full statistical distributions, Pearson correlation matrices, and collinearity alerts.
6. **Deletion (`DELETE /{dataset_id}`):** Deletes managed CSV files from disk and purges registry records. Built-in datasets cannot be deleted (HTTP 400).

---

## 4. Endpoint Specifications

### 4.1 Discovery: `GET /api/v1/datasets/builtin`
Returns metadata summaries for built-in benchmark datasets.

**Response `200 OK`:**
```json
[
  {
    "dataset_id": "breast_cancer",
    "display_name": "Breast Cancer Wisconsin (Diagnostic)",
    "description": "Binary classification benchmark predicting malignant vs. benign tissue...",
    "sample_count": 569,
    "feature_count": 30,
    "class_count": 2,
    "target_name": "target",
    "target_classes": ["malignant", "benign"],
    "feature_names": ["mean radius", "mean texture", "..."],
    "feature_types": {"mean radius": "numerical", "...": "..."},
    "source_type": "builtin",
    "status": "available"
  },
  {
    "dataset_id": "wine",
    "display_name": "Wine Recognition Dataset",
    "sample_count": 178,
    "feature_count": 13,
    "class_count": 3,
    "target_name": "target",
    "target_classes": ["class_0", "class_1", "class_2"],
    "source_type": "builtin",
    "status": "available"
  }
]
```

---

### 4.2 Ingestion: `POST /api/v1/datasets/upload`
Uploads and registers a new CSV dataset.

**Form Data:** `file` (multipart/form-data)

**Response `201 Created`:**
```json
{
  "upload_id": "ab549344-9670-4bf0-86d0-509ee44e389b",
  "dataset_id": "ab549344-9670-4bf0-86d0-509ee44e389b",
  "filename": "clinical_samples.csv",
  "row_count": 120,
  "column_count": 6,
  "column_names": ["age", "blood_pressure", "cholesterol", "bmi", "smoker", "outcome"],
  "column_types": {"age": "int64", "blood_pressure": "float64", "outcome": "str"},
  "preview_rows": 5,
  "preview_data": [
    {"age": 45, "blood_pressure": 120.5, "outcome": "benign"}
  ],
  "candidate_targets": ["smoker", "outcome"],
  "validation_status": "VALID_WITH_WARNINGS",
  "message": "Successfully uploaded 'clinical_samples' (120 rows, 6 columns). Please designate the target column via POST /select-target."
}
```

---

### 4.3 Target Designation: `POST /api/v1/datasets/select-target`
Configures and validates the ground-truth target column.

**Request Body:**
```json
{
  "dataset_id": "ab549344-9670-4bf0-86d0-509ee44e389b",
  "target_column": "outcome"
}
```

**Response `200 OK`:**
```json
{
  "dataset_id": "ab549344-9670-4bf0-86d0-509ee44e389b",
  "target_column": "outcome",
  "class_labels": ["benign", "malignant"],
  "class_counts": {"benign": 75, "malignant": 45},
  "sample_count": 120,
  "feature_count": 5,
  "feature_names": ["age", "blood_pressure", "cholesterol", "bmi", "smoker"],
  "message": "Target column 'outcome' successfully validated and configured with 2 classes."
}
```

---

### 4.4 Data Health Audit: `POST /api/v1/datasets/validate`
Audits dataset health using `backend/data/csv_validator.py`.

**Request Body:**
```json
{
  "dataset_id": "ab549344-9670-4bf0-86d0-509ee44e389b"
}
```

**Response `200 OK`:**
```json
{
  "dataset_id": "ab549344-9670-4bf0-86d0-509ee44e389b",
  "validation_status": "VALID",
  "is_valid": true,
  "row_count": 120,
  "column_count": 6,
  "selected_target": "outcome",
  "feature_columns": ["age", "blood_pressure", "cholesterol", "bmi", "smoker"],
  "numerical_columns": ["age", "blood_pressure", "cholesterol", "bmi"],
  "categorical_columns": ["smoker"],
  "errors": [],
  "warnings": []
}
```

---

### 4.5 Exploratory Profiling: `POST /api/v1/datasets/profile`
Computes detailed descriptive statistics and collinearity matrices.

**Request Body:**
```json
{
  "dataset_id": "breast_cancer",
  "correlation_threshold": 0.95
}
```

**Response `200 OK`:**
```json
{
  "dataset_id": "breast_cancer",
  "dataset_name": "Breast Cancer Wisconsin (Diagnostic)",
  "sample_count": 569,
  "feature_count": 30,
  "class_count": 2,
  "feature_names": ["mean radius", "mean texture", "..."],
  "class_labels": ["malignant", "benign"],
  "target_column": "target",
  "class_distribution": {"malignant": 212, "benign": 357},
  "missing_values": {"total_missing": 0},
  "numerical_features": ["mean radius", "..."],
  "categorical_features": [],
  "descriptive_statistics": {
    "features": {
      "mean radius": {
        "mean": 14.127,
        "std": 3.524,
        "min": 6.981,
        "max": 28.110
      }
    }
  },
  "correlation": {
    "highly_correlated_pairs": [
      {"feature_1": "mean radius", "feature_2": "mean perimeter", "correlation": 0.9978}
    ]
  },
  "validation_status": "VALID"
}
```

---

### 4.6 Inspection & Deletion: `GET /{dataset_id}` and `DELETE /{dataset_id}`

- `GET /api/v1/datasets/{dataset_id}`: Returns complete structural metadata (`DatasetMetadata`).
- `DELETE /api/v1/datasets/{dataset_id}`: Permanently removes the managed dataset and purges its stored CSV file from `backend/storage/uploads/`.
  - Built-in datasets (`breast_cancer`, `wine`) reject deletion with `400 Bad Request`.
  - Non-existent IDs return `404 Not Found`.

---

## 5. Verification & Testing

The dataset API is validated through:
1. **Automated Unit & Integration Tests (`tests/test_api_datasets.py`, `tests/test_api.py`):**
   - 87 targeted tests covering discovery, valid uploads, mixed data types, UTF-8 BOM, empty/whitespace files, malformed rows, binary non-UTF8 rejection, extension rejection (415), size limit rejection (413), path traversal sanitization, target selection validation, profiling, and deletion lifecycle.
2. **Live Uvicorn HTTP Smoke Test (`scripts/smoke_test_dataset_api.py`):**
   - Tests live HTTP socket communication over Uvicorn, verifying multipart upload, JSON payloads, headers, and 404 validation after physical deletion.
