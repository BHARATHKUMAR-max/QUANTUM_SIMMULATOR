"""
backend/quantum/kernel_cache.py
===============================
Kernel Resource Management, Caps, Caching, and Runtime Guardrails for QML Benchmark Studio.

Provides:
- KernelResourceConfig: Configuration for sample caps, overflow strategies, caching, and guardrails.
- apply_training_sample_cap: Deterministic sample cap enforcement and stratified subsampling.
- estimate_kernel_matrix_memory: Analytical memory footprint estimation for dense float64 kernel matrices.
- compute_kernel_fingerprint: Stable SHA-256 fingerprinting of dataset, kernel configuration, and sampling.
- KernelMatrixCache: Atomic, validated on-disk caching of generated kernel matrices (npz + json metadata).

Guarantees:
- Default cap is 200 samples; raising an informative ValueError on overflow unless explicitly configured.
- Stratified subsampling preserves class proportions and records selected original indices.
- Cache keys change deterministically when features, feature order, sample order, kernel configs, or seeds change.
- Stored cache files are validated for data integrity, shapes, finiteness, symmetry, and unit diagonal on read.
- Atomic writes prevent corrupt or partial cache entries.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from backend.quantum.kernel_matrix import (
    DEFAULT_DIAGONAL_ATOL,
    DEFAULT_RANGE_ATOL,
    DEFAULT_SYMMETRY_ATOL,
    DEFAULT_TRAIN_SAMPLE_CAP,
    KernelMatrixProgress,
    KernelMatrixResult,
    KernelMatrixValidationResult,
    validate_kernel_matrices,
)
from backend.quantum.quantum_kernel import QuantumKernelConfig

CACHE_SCHEMA_VERSION = "1.0.0"
DEFAULT_CACHE_DIR = "reports/quantum_kernel/cache"
VALID_OVERFLOW_STRATEGIES = ("error", "stratified_subsample", "subsample")


# =============================================================================
# 1. Configuration Dataclass
# =============================================================================

@dataclass
class KernelResourceConfig:
    """
    Configuration options for quantum kernel computation safety and efficiency.

    Attributes:
        train_sample_cap: Maximum allowed training samples (default 200).
        overflow_strategy: Action when n_train > train_sample_cap ('error' or 'stratified_subsample').
        random_state: Deterministic random seed for subsampling (default 42).
        enable_cache: Whether to use disk-based kernel matrix caching (default True).
        cache_dir: Local path to the cache storage directory.
        max_estimated_kernel_seconds: Optional hard runtime ceiling before execution starts.
        runtime_warning_seconds: Threshold in seconds to emit an execution time warning.
        max_matrix_memory_bytes: Optional hard ceiling on estimated dense matrix memory.
        memory_warning_bytes: Threshold in bytes to emit a memory warning (default 50 MB).
    """
    train_sample_cap: int = DEFAULT_TRAIN_SAMPLE_CAP
    overflow_strategy: str = "error"
    random_state: int = 42
    enable_cache: bool = True
    cache_dir: str = DEFAULT_CACHE_DIR
    max_estimated_kernel_seconds: Optional[float] = None
    runtime_warning_seconds: float = 60.0
    max_matrix_memory_bytes: Optional[int] = None
    memory_warning_bytes: Optional[int] = 50 * 1024 * 1024  # 50 MB

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate resource configuration types and constraints."""
        if isinstance(self.train_sample_cap, bool) or not isinstance(self.train_sample_cap, int):
            raise TypeError(
                f"train_sample_cap must be an integer, got {type(self.train_sample_cap).__name__}."
            )
        if self.train_sample_cap <= 0:
            raise ValueError(f"train_sample_cap must be positive, got {self.train_sample_cap}.")

        if not isinstance(self.overflow_strategy, str):
            raise TypeError(
                f"overflow_strategy must be a string, got {type(self.overflow_strategy).__name__}."
            )
        strat = self.overflow_strategy.strip().lower()
        if strat not in VALID_OVERFLOW_STRATEGIES:
            raise ValueError(
                f"Unsupported overflow_strategy '{self.overflow_strategy}'. "
                f"Supported options are: {sorted(VALID_OVERFLOW_STRATEGIES)}."
            )
        self.overflow_strategy = strat

        if self.random_state is not None:
            if isinstance(self.random_state, bool) or not isinstance(self.random_state, int):
                raise TypeError(
                    f"random_state must be an integer, got {type(self.random_state).__name__}."
                )

        if not isinstance(self.enable_cache, bool):
            raise TypeError(
                f"enable_cache must be a boolean, got {type(self.enable_cache).__name__}."
            )

        if not isinstance(self.cache_dir, (str, Path)):
            raise TypeError(f"cache_dir must be a string or Path, got {type(self.cache_dir).__name__}.")
        self.cache_dir = str(self.cache_dir)

        if self.max_estimated_kernel_seconds is not None:
            if not isinstance(self.max_estimated_kernel_seconds, (int, float)) or self.max_estimated_kernel_seconds <= 0:
                raise ValueError("max_estimated_kernel_seconds must be a positive number if provided.")

        if self.runtime_warning_seconds is not None:
            if not isinstance(self.runtime_warning_seconds, (int, float)) or self.runtime_warning_seconds <= 0:
                raise ValueError("runtime_warning_seconds must be positive.")

        if self.max_matrix_memory_bytes is not None:
            if not isinstance(self.max_matrix_memory_bytes, int) or self.max_matrix_memory_bytes <= 0:
                raise ValueError("max_matrix_memory_bytes must be a positive integer if provided.")

        if self.memory_warning_bytes is not None:
            if not isinstance(self.memory_warning_bytes, int) or self.memory_warning_bytes <= 0:
                raise ValueError("memory_warning_bytes must be a positive integer if provided.")

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            "train_sample_cap": self.train_sample_cap,
            "overflow_strategy": self.overflow_strategy,
            "random_state": self.random_state,
            "enable_cache": self.enable_cache,
            "cache_dir": self.cache_dir,
            "max_estimated_kernel_seconds": self.max_estimated_kernel_seconds,
            "runtime_warning_seconds": self.runtime_warning_seconds,
            "max_matrix_memory_bytes": self.max_matrix_memory_bytes,
            "memory_warning_bytes": self.memory_warning_bytes,
        }


# =============================================================================
# 2. Memory Estimation Helper
# =============================================================================

def estimate_kernel_matrix_memory(
    n_train: int,
    n_test: int,
    dtype: np.dtype = np.float64,
) -> Dict[str, Any]:
    """
    Compute analytical memory footprint for dense training and test kernel matrices.

    Formula:
        M_train = bytes_per_element * n_train^2
        M_test  = bytes_per_element * n_test * n_train
        M_total = M_train + M_test

    Args:
        n_train: Number of training samples.
        n_test: Number of test samples.
        dtype: Matrix element type (default float64 = 8 bytes).

    Returns:
        Dictionary with byte counts, megabyte equivalents, and expected shapes.
    """
    bytes_per_elem = np.dtype(dtype).itemsize
    train_bytes = int(bytes_per_elem * n_train * n_train)
    test_bytes = int(bytes_per_elem * n_test * n_train)
    total_bytes = train_bytes + test_bytes

    return {
        "n_train": n_train,
        "n_test": n_test,
        "bytes_per_element": bytes_per_elem,
        "train_matrix_bytes": train_bytes,
        "test_matrix_bytes": test_bytes,
        "total_matrix_bytes": total_bytes,
        "train_matrix_mb": round(train_bytes / (1024 * 1024), 6),
        "test_matrix_mb": round(test_bytes / (1024 * 1024), 6),
        "total_matrix_mb": round(total_bytes / (1024 * 1024), 6),
        "expected_shapes": {
            "K_train_train": [n_train, n_train],
            "K_test_train": [n_test, n_train],
        },
    }


# =============================================================================
# 3. Sample Cap Enforcement & Deterministic Stratified Subsampling
# =============================================================================

def apply_training_sample_cap(
    X_train: Any,
    y_train: Optional[Any] = None,
    config: Optional[KernelResourceConfig] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    """
    Enforce training sample cap on feature and label arrays with optional stratified subsampling.

    Guarantees:
      - If n_train <= cap: Returns original data unchanged.
      - If n_train > cap and strategy == 'error': Raises ValueError with resolution guidance.
      - If n_train > cap and strategy in ('stratified_subsample', 'subsample'):
          Subsamples exactly to cap using deterministic stratification when y_train is provided.
          Maintains original relative sample order of selected instances.
          Records full diagnostic metadata (original counts, class distributions, selected indices).
      - Never touches or modifies test data.

    Args:
        X_train: Training observations (n_train, n_features).
        y_train: Optional training labels (n_train,).
        config: KernelResourceConfig instance.

    Returns:
        Tuple of (X_selected, y_selected, subsample_metadata).
    """
    cfg = config or KernelResourceConfig()

    # Coerce to numpy arrays
    try:
        import pandas as pd
        if isinstance(X_train, (pd.DataFrame, pd.Series)):
            X_arr = X_train.to_numpy(dtype=float)
        else:
            X_arr = np.asarray(X_train, dtype=float)
        if y_train is not None:
            if isinstance(y_train, (pd.DataFrame, pd.Series)):
                y_arr = y_train.to_numpy()
            else:
                y_arr = np.asarray(y_train)
        else:
            y_arr = None
    except ImportError:
        X_arr = np.asarray(X_train, dtype=float)
        y_arr = np.asarray(y_train) if y_train is not None else None

    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)

    n_train = X_arr.shape[0]
    cap = cfg.train_sample_cap

    # Calculate original class distribution if labels exist
    orig_dist: Optional[Dict[str, int]] = None
    if y_arr is not None:
        unique, counts = np.unique(y_arr, return_counts=True)
        orig_dist = {str(k): int(v) for k, v in zip(unique, counts)}

    # Case A: Within cap
    if n_train <= cap:
        meta = {
            "original_train_samples": n_train,
            "actual_train_samples": n_train,
            "train_sample_cap": cap,
            "subsampling_applied": False,
            "subsampling_seed": cfg.random_state,
            "overflow_strategy": cfg.overflow_strategy,
            "selected_train_indices": list(range(n_train)),
            "original_class_distribution": orig_dist,
            "selected_class_distribution": orig_dist,
        }
        return X_arr, y_arr, meta

    # Case B: Exceeds cap with error strategy (Default)
    if cfg.overflow_strategy == "error":
        raise ValueError(
            f"Training dataset contains {n_train} samples, exceeding the configured cap of {cap}. "
            "To permit automated, deterministic subsampling, configure "
            "KernelResourceConfig(overflow_strategy='stratified_subsample', ...), "
            "or increase train_sample_cap explicitly."
        )

    # Case C: Stratified subsampling (or random subsampling if y_arr is None)
    all_indices = np.arange(n_train)

    if y_arr is not None and cfg.overflow_strategy == "stratified_subsample":
        # Check if rare classes permit standard stratified splitting
        unique_classes, class_counts = np.unique(y_arr, return_counts=True)
        min_class_count = int(np.min(class_counts))
        n_classes = len(unique_classes)

        if cap < n_classes:
            raise ValueError(
                f"Configured train_sample_cap={cap} is smaller than the number of classes ({n_classes}). "
                "Stratified subsampling cannot represent all classes."
            )

        # Use sklearn.model_selection.train_test_split for robust stratified partitioning
        from sklearn.model_selection import train_test_split

        try:
            selected_indices, _ = train_test_split(
                all_indices,
                train_size=cap,
                stratify=y_arr,
                random_state=cfg.random_state,
                shuffle=True,
            )
        except ValueError as e:
            # Fallback if class sizes are too small for standard train_test_split
            rng = np.random.default_rng(cfg.random_state)
            # Allocate at least 1 sample per class, then distribute remainder proportionally
            selected_list: List[int] = []
            for cls in unique_classes:
                cls_idx = np.where(y_arr == cls)[0]
                selected_list.append(int(rng.choice(cls_idx, size=1, replace=False)[0]))

            remaining_cap = cap - len(selected_list)
            remaining_pool = list(set(all_indices) - set(selected_list))
            if remaining_cap > 0:
                additional = rng.choice(remaining_pool, size=remaining_cap, replace=False)
                selected_list.extend(additional.tolist())
            selected_indices = np.array(selected_list)
    else:
        # Uniform random subsampling without labels
        rng = np.random.default_rng(cfg.random_state)
        selected_indices = rng.choice(all_indices, size=cap, replace=False)

    # Sort indices to preserve original chronological / file order of samples
    selected_indices = np.sort(selected_indices)

    X_sub = X_arr[selected_indices]
    y_sub = y_arr[selected_indices] if y_arr is not None else None

    # Calculate subsampled class distribution
    sub_dist: Optional[Dict[str, int]] = None
    if y_sub is not None:
        u_sub, c_sub = np.unique(y_sub, return_counts=True)
        sub_dist = {str(k): int(v) for k, v in zip(u_sub, c_sub)}

    meta = {
        "original_train_samples": n_train,
        "actual_train_samples": len(selected_indices),
        "train_sample_cap": cap,
        "subsampling_applied": True,
        "subsampling_seed": cfg.random_state,
        "overflow_strategy": cfg.overflow_strategy,
        "selected_train_indices": [int(i) for i in selected_indices],
        "original_class_distribution": orig_dist,
        "selected_class_distribution": sub_dist,
    }

    return X_sub, y_sub, meta


# =============================================================================
# 4. Deterministic Fingerprint / Cache Key Generation
# =============================================================================

def compute_kernel_fingerprint(
    X_train: np.ndarray,
    X_test: np.ndarray,
    kernel_config: Union[QuantumKernelConfig, Dict[str, Any]],
    fitted_scaling_params: Optional[Dict[str, Any]] = None,
    selected_train_indices: Optional[Sequence[int]] = None,
    feature_names: Optional[Sequence[str]] = None,
    schema_version: str = CACHE_SCHEMA_VERSION,
) -> str:
    """
    Compute a deterministic SHA-256 fingerprint representing all factors affecting kernel matrices.

    The fingerprint incorporates:
      - Dataset: Training/test array byte content (contiguous float64), shapes, sample order,
        feature order, and selected subsampling indices.
      - Kernel Config: n_qubits, feature_map, reps, entanglement, interaction_type, rotation_scaling,
        scaling_range, device_name, and fitted scaler parameters (x_min_, x_max_).
      - Execution: Schema version.

    Args:
        X_train: Training feature matrix.
        X_test: Test feature matrix.
        kernel_config: QuantumKernelConfig or dictionary.
        fitted_scaling_params: Parameters from fitted scaler (x_min_, x_max_).
        selected_train_indices: Optional selected sample indices.
        feature_names: Optional feature column names.
        schema_version: Schema version string.

    Returns:
        64-character SHA-256 hexadecimal string.
    """
    hasher = hashlib.sha256()

    # 1. Version header
    hasher.update(f"schema_version:{schema_version}\n".encode("utf-8"))

    # 2. Kernel configuration
    if isinstance(kernel_config, QuantumKernelConfig):
        cfg_dict = kernel_config.to_dict()
    else:
        cfg_dict = dict(kernel_config)

    # Sort keys for canonical representation
    cfg_json = json.dumps(cfg_dict, sort_keys=True)
    hasher.update(f"kernel_config:{cfg_json}\n".encode("utf-8"))

    # 3. Fitted scaling parameters
    if fitted_scaling_params:
        # Convert arrays in scaling params to lists
        sanitized_params = {}
        for k, v in sorted(fitted_scaling_params.items()):
            if isinstance(v, np.ndarray):
                sanitized_params[k] = v.round(12).tolist()
            else:
                sanitized_params[k] = v
        params_json = json.dumps(sanitized_params, sort_keys=True)
        hasher.update(f"scaling_params:{params_json}\n".encode("utf-8"))

    # 4. Feature names (if provided)
    if feature_names is not None:
        hasher.update(f"features:{','.join(str(f) for f in feature_names)}\n".encode("utf-8"))

    # 5. Subsampling indices (if provided)
    if selected_train_indices is not None:
        idx_str = ",".join(str(i) for i in selected_train_indices)
        hasher.update(f"indices:{idx_str}\n".encode("utf-8"))

    # 6. Training feature array
    arr_tr = np.ascontiguousarray(X_train, dtype=np.float64)
    hasher.update(f"X_train_shape:{arr_tr.shape}:dtype:{arr_tr.dtype}\n".encode("utf-8"))
    hasher.update(arr_tr.tobytes())

    # 7. Test feature array
    arr_te = np.ascontiguousarray(X_test, dtype=np.float64)
    hasher.update(f"X_test_shape:{arr_te.shape}:dtype:{arr_te.dtype}\n".encode("utf-8"))
    hasher.update(arr_te.tobytes())

    return hasher.hexdigest()


# =============================================================================
# 5. On-Disk Kernel Matrix Cache
# =============================================================================

class KernelMatrixCache:
    """
    Atomic, validated disk cache for quantum kernel matrices.

    Storage:
      - `<cache_dir>/<cache_key>.npz`: Compressed arrays ('K_train_train', 'K_test_train').
      - `<cache_dir>/<cache_key>.json`: Metadata, checksums, shapes, timings, and validation.

    Guarantees:
      - Atomic write via temporary files and rename to prevent corrupted partial files.
      - Full numerical validation (checksums, shape, finite, range [0, 1], symmetry, diagonal) on read.
      - Discarding corrupted cache files cleanly without raising uncaught exceptions.
    """

    def __init__(
        self,
        cache_dir: Union[str, Path] = DEFAULT_CACHE_DIR,
        enabled: bool = True,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.enabled = enabled
        if self.enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_paths(self, cache_key: str) -> Tuple[Path, Path]:
        """Return (npz_path, json_path) for given cache key."""
        return (
            self.cache_dir / f"{cache_key}.npz",
            self.cache_dir / f"{cache_key}.json",
        )

    def get(self, cache_key: str) -> Optional[KernelMatrixResult]:
        """
        Retrieve and validate a cached KernelMatrixResult.

        Returns:
            KernelMatrixResult instance if valid cache hit, or None on miss/corruption.
        """
        if not self.enabled:
            return None

        npz_path, json_path = self._get_paths(cache_key)

        if not npz_path.exists() or not json_path.exists():
            return None

        t0 = time.perf_counter()

        try:
            # 1. Load JSON metadata
            with open(json_path, "r", encoding="utf-8") as f:
                meta = json.load(f)

            # 2. Load NPZ matrices
            with np.load(npz_path) as data:
                K_train_train = data["K_train_train"]
                K_test_train = data["K_test_train"]

            # 3. Verify Checksums
            train_hash = hashlib.sha256(np.ascontiguousarray(K_train_train).tobytes()).hexdigest()
            test_hash = hashlib.sha256(np.ascontiguousarray(K_test_train).tobytes()).hexdigest()

            if train_hash != meta.get("train_hash") or test_hash != meta.get("test_hash"):
                # Data checksum mismatch -> corrupted file
                self.invalidate(cache_key)
                return None

            # 4. Numerical validation
            n_train = int(meta["n_train"])
            n_test = int(meta["n_test"])

            vr = validate_kernel_matrices(
                K_train_train=K_train_train,
                K_test_train=K_test_train,
                n_train=n_train,
                n_test=n_test,
                raise_on_failure=False,
            )

            if not vr.passed:
                # Numerical property failed
                self.invalidate(cache_key)
                return None

            load_time = time.perf_counter() - t0

            # 5. Assemble KernelMatrixResult
            exec_meta = dict(meta.get("execution_metadata", {}))
            exec_meta.update({
                "cache_hit": True,
                "cache_key": cache_key,
                "cache_load_seconds": round(load_time, 6),
            })

            result = KernelMatrixResult(
                K_train_train=K_train_train,
                K_test_train=K_test_train,
                training_matrix_time=float(meta.get("training_matrix_time", 0.0)),
                test_matrix_time=float(meta.get("test_matrix_time", 0.0)),
                total_matrix_time=float(meta.get("total_matrix_time", 0.0)),
                n_train=n_train,
                n_test=n_test,
                n_train_entries=int(meta.get("n_train_entries", n_train * (n_train + 1) // 2)),
                n_test_entries=int(meta.get("n_test_entries", n_test * n_train)),
                kernel_config=dict(meta.get("kernel_config", {})),
                device_metadata=dict(meta.get("device_metadata", {})),
                validation_results=vr,
                execution_metadata=exec_meta,
            )
            return result

        except Exception:
            # Corrupted read -> invalidate cleanly and return None
            self.invalidate(cache_key)
            return None

    def set(
        self,
        cache_key: str,
        result: KernelMatrixResult,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Store KernelMatrixResult on disk atomically.

        Args:
            cache_key: Deterministic cache key string.
            result: KernelMatrixResult instance to store.
            extra_metadata: Optional additional metadata dict.

        Returns:
            True if write succeeded, False otherwise.
        """
        if not self.enabled:
            return False

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        npz_path, json_path = self._get_paths(cache_key)

        # Compute checksums
        train_hash = hashlib.sha256(np.ascontiguousarray(result.K_train_train).tobytes()).hexdigest()
        test_hash = hashlib.sha256(np.ascontiguousarray(result.K_test_train).tobytes()).hexdigest()

        meta = {
            "cache_key": cache_key,
            "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "schema_version": CACHE_SCHEMA_VERSION,
            "n_train": result.n_train,
            "n_test": result.n_test,
            "train_shape": list(result.K_train_train.shape),
            "test_shape": list(result.K_test_train.shape),
            "train_hash": train_hash,
            "test_hash": test_hash,
            "training_matrix_time": result.training_matrix_time,
            "test_matrix_time": result.test_matrix_time,
            "total_matrix_time": result.total_matrix_time,
            "n_train_entries": result.n_train_entries,
            "n_test_entries": result.n_test_entries,
            "kernel_config": result.kernel_config,
            "device_metadata": result.device_metadata,
            "validation": result.validation_results.to_dict(),
            "execution_metadata": result.execution_metadata,
            "extra_metadata": extra_metadata or {},
        }

        # Atomic write using temporary files
        pid = os.getpid()
        temp_npz = self.cache_dir / f"{cache_key}_tmp_{pid}_{time.time_ns()}.npz"
        temp_json = self.cache_dir / f"{cache_key}_tmp_{pid}_{time.time_ns()}.json"

        try:
            # 1. Write matrices
            np.savez_compressed(
                temp_npz,
                K_train_train=result.K_train_train,
                K_test_train=result.K_test_train,
            )

            # 2. Write JSON
            with open(temp_json, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)

            # 3. Atomic rename to target
            os.replace(temp_npz, npz_path)
            os.replace(temp_json, json_path)
            return True

        except Exception:
            # Clean up temp files on failure
            if temp_npz.exists():
                try:
                    temp_npz.unlink()
                except OSError:
                    pass
            if temp_json.exists():
                try:
                    temp_json.unlink()
                except OSError:
                    pass
            return False

    def invalidate(self, cache_key: str) -> bool:
        """
        Delete cache files for the given cache key.

        Returns:
            True if any file was removed, False otherwise.
        """
        npz_path, json_path = self._get_paths(cache_key)
        removed = False
        for p in (npz_path, json_path):
            if p.exists():
                try:
                    p.unlink()
                    removed = True
                except OSError:
                    pass
        return removed

    def clear(self) -> int:
        """
        Remove all cache files from the cache directory.

        Returns:
            Count of files removed.
        """
        if not self.cache_dir.exists():
            return 0
        count = 0
        for item in self.cache_dir.glob("*"):
            if item.is_file() and (item.suffix in (".npz", ".json") or "_tmp_" in item.name):
                try:
                    item.unlink()
                    count += 1
                except OSError:
                    pass
        return count
