"""
backend/quantum/vqc_trainer.py
==============================
VQC Training, Optimizer Loop, Reproducibility, and Numerical Safety for QML Benchmark Studio.

Implements a complete, reusable training subsystem for the VQCClassifier using:
  - Adam optimizer (default): PennyLane AdamOptimizer with autograd gradient flow.
  - COBYLA optimizer: SciPy gradient-free optimization, full-batch only.

Key Architecture & Safety Standards (Day 25 + Day 26):
------------------------------------------------------
1. Reproducibility & Independent Streams:
   - Master seed (random_state) deterministically derives 3 independent seeds via SeedSequence:
     * initialization_seed: parameter tensor & multiclass head initialization
     * shuffle_seed: per-epoch batch index shuffling
     * validation_seed: stratified train/validation partitioning
   - Preserves deterministic behavior independent of unrelated global random state.
2. Numerical Safety Checks:
   - Forward pass, loss computation, parameter gradients, and updated weights are strictly
     validated for NaN and Inf values.
   - Failures raise VQCNumericalError with failure_stage, failed_epoch, failed_batch,
     and partial loss history preserved.
3. Explicit Batching:
   - Minibatch (default: 16) and full-batch (None or 'full') modes.
   - Non-divisible sample counts retain the final incomplete batch (no samples dropped).
   - COBYLA strictly enforces full-batch execution.
4. Leakage-Safe Validation & Checkpointing:
   - Validation samples never participate in gradient updates.
   - Early stopping restores the best-validation checkpoint.
5. Structured Serializable Metadata:
   - Every run records complete provenance, batch modes, seeds, and failure diagnostics.
"""

from dataclasses import asdict, dataclass, field
import math
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from scipy.optimize import minimize
from sklearn.model_selection import train_test_split

from backend.quantum.vqc import ParameterizedVQC


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SUPPORTED_OPTIMIZERS = ("adam", "cobyla")
DEFAULT_OPTIMIZER = "adam"
DEFAULT_LEARNING_RATE = 0.01
DEFAULT_EPOCHS = 100
DEFAULT_BATCH_SIZE = 16
DEFAULT_VALIDATION_SPLIT = 0.2
DEFAULT_PATIENCE = 10
DEFAULT_MIN_DELTA = 0.0001
_CLIP_EPS = 1e-7  # Numerical clip for log(0) prevention


# ---------------------------------------------------------------------------
# Exceptions & Failure Diagnostics
# ---------------------------------------------------------------------------

class VQCTrainingError(Exception):
    """Base exception for all VQC training and optimizer errors."""

    def __init__(
        self,
        message: str,
        seed: Optional[int] = None,
        failure_stage: Optional[str] = None,
        failure_type: Optional[str] = None,
        failed_epoch: Optional[int] = None,
        failed_batch: Optional[int] = None,
        partial_history: Optional[List[float]] = None,
        result: Optional["VQCTrainingResult"] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.seed = seed
        self.failure_stage = failure_stage
        self.failure_type = failure_type
        self.failed_epoch = failed_epoch
        self.failed_batch = failed_batch
        self.partial_history = list(partial_history) if partial_history is not None else []
        self.result = result


class VQCNumericalError(VQCTrainingError):
    """Raised when NaN or infinite losses, gradients, or parameters occur."""
    pass


# ---------------------------------------------------------------------------
# Seed Derivation Utility
# ---------------------------------------------------------------------------

def derive_reproducible_seeds(
    master_seed: Optional[int],
) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    """
    Derive 3 independent, deterministic 32-bit seeds from a master experiment seed.

    Streams:
      1. initialization_seed: parameter tensor and head weights
      2. shuffle_seed: epoch-level sample index shuffling
      3. validation_seed: stratified train/validation partitioning

    If master_seed is None, returns (None, None, None).
    """
    if master_seed is None:
        return None, None, None
    ss = np.random.SeedSequence(master_seed)
    s_init, s_shuffle, s_val = [int(s) for s in ss.generate_state(3)]
    return s_init, s_shuffle, s_val


# ---------------------------------------------------------------------------
# 1. Training Configuration
# ---------------------------------------------------------------------------

@dataclass
class VQCTrainingConfig:
    """
    Configuration for the VQC training loop.

    Attributes:
        optimizer:          Optimizer name ('adam' or 'cobyla').
        learning_rate:      Step size for Adam (ignored for COBYLA).
        epochs:             Maximum training epochs for Adam; max iterations for COBYLA.
        batch_size:         Mini-batch size for Adam. None or 'full' for full-batch.
        random_state:       Master seed for shuffling and reproducibility.
        shuffle:            Whether to shuffle training data each epoch (Adam only).
        validation_split:   Fraction of training data reserved for validation.
                            Ignored if explicit X_val/y_val are provided.
        early_stopping:     Enable early stopping on validation loss.
        patience:           Epochs without improvement before stopping (early_stopping=True).
        min_delta:          Minimum absolute improvement required to reset patience counter.
        cobyla_rhobeg:      Initial trust-region radius for COBYLA (default 0.1).
        cobyla_catol:       Constraint tolerance for COBYLA (default 0.0002).
    """
    optimizer: str = DEFAULT_OPTIMIZER
    learning_rate: float = DEFAULT_LEARNING_RATE
    epochs: int = DEFAULT_EPOCHS
    batch_size: Optional[Union[int, str]] = DEFAULT_BATCH_SIZE
    random_state: Optional[int] = 42
    shuffle: bool = True
    validation_split: float = DEFAULT_VALIDATION_SPLIT
    early_stopping: bool = False
    patience: int = DEFAULT_PATIENCE
    min_delta: float = DEFAULT_MIN_DELTA
    cobyla_rhobeg: float = 0.1
    cobyla_catol: float = 0.0002

    def __post_init__(self) -> None:
        """Normalize and validate all configuration parameters."""
        # Normalize optimizer name
        if isinstance(self.optimizer, str):
            self.optimizer = self.optimizer.strip().lower()

        # Normalize batch_size
        if isinstance(self.batch_size, str):
            if self.batch_size.strip().lower() == "full":
                self.batch_size = None
            else:
                raise ValueError(
                    f"batch_size string must be 'full', got '{self.batch_size}'."
                )

        self.validate()

    def validate(self) -> None:
        """
        Validate all training configuration parameters.

        Raises:
            TypeError: For incorrect parameter types.
            ValueError: For out-of-range or incompatible values.
        """
        if self.optimizer not in SUPPORTED_OPTIMIZERS:
            raise ValueError(
                f"Unsupported optimizer '{self.optimizer}'. "
                f"Supported optimizers are: {sorted(SUPPORTED_OPTIMIZERS)}."
            )

        if not isinstance(self.learning_rate, (int, float)) or isinstance(self.learning_rate, bool):
            raise TypeError(f"learning_rate must be a number, got {type(self.learning_rate).__name__}.")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}.")

        if isinstance(self.epochs, bool) or not isinstance(self.epochs, int):
            raise TypeError(f"epochs must be an integer, got {type(self.epochs).__name__}.")
        if self.epochs <= 0:
            raise ValueError(f"epochs must be a positive integer, got {self.epochs}.")

        if self.batch_size is not None:
            if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int):
                raise TypeError(f"batch_size must be a positive integer or None, got {type(self.batch_size).__name__}.")
            if self.batch_size <= 0:
                raise ValueError(f"batch_size must be positive, got {self.batch_size}.")

        if not isinstance(self.validation_split, (int, float)) or isinstance(self.validation_split, bool):
            raise TypeError(f"validation_split must be a float, got {type(self.validation_split).__name__}.")
        if not (0.0 <= self.validation_split < 1.0):
            raise ValueError(
                f"validation_split must be in [0.0, 1.0), got {self.validation_split}."
            )

        if isinstance(self.patience, bool) or not isinstance(self.patience, int):
            raise TypeError(f"patience must be an integer, got {type(self.patience).__name__}.")
        if self.patience <= 0:
            raise ValueError(f"patience must be a positive integer, got {self.patience}.")

        if not isinstance(self.min_delta, (int, float)) or isinstance(self.min_delta, bool):
            raise TypeError(f"min_delta must be a float, got {type(self.min_delta).__name__}.")
        if self.min_delta < 0:
            raise ValueError(f"min_delta must be non-negative, got {self.min_delta}.")

        # COBYLA is full-batch only
        if self.optimizer == "cobyla" and self.batch_size is not None:
            raise ValueError(
                "COBYLA optimizer requires full-batch evaluation. "
                "Mini-batch COBYLA is not supported. Set batch_size=None (or 'full') when using COBYLA."
            )

    @property
    def batch_mode(self) -> str:
        """Return human-readable batch mode string."""
        return "full_batch" if self.batch_size is None else "minibatch"

    def effective_batch_size(self, n_samples: int) -> int:
        """Return the effective batch size (clamped to dataset size)."""
        if self.batch_size is None:
            return n_samples
        return min(self.batch_size, n_samples)

    def to_dict(self) -> Dict[str, Any]:
        """Return serializable configuration dictionary."""
        d = asdict(self)
        d["batch_size"] = self.batch_size  # None is JSON-serializable
        d["batch_mode"] = self.batch_mode
        return d


# ---------------------------------------------------------------------------
# 2. Loss Functions
# ---------------------------------------------------------------------------

def binary_cross_entropy_loss(
    z_expectations: np.ndarray,
    y_encoded: np.ndarray,
    readout_wire: int = 0,
) -> float:
    """
    Compute binary cross-entropy loss from Pauli-Z expectations.

    Uses the Day 24 probability convention:
      P(y=1|x) = (1 - z_r) / 2
      P(y=0|x) = (1 + z_r) / 2

    Args:
        z_expectations: Array of shape (n_samples, n_qubits) with Pauli-Z values.
        y_encoded:      Integer labels array (0 or 1), shape (n_samples,).
        readout_wire:   Wire index used for binary readout.

    Returns:
        float: Mean binary cross-entropy loss.
    """
    z_r = np.clip(np.asarray(z_expectations[:, readout_wire], dtype=np.float64), -1.0, 1.0)
    p1 = np.clip((1.0 - z_r) / 2.0, _CLIP_EPS, 1.0 - _CLIP_EPS)
    p0 = 1.0 - p1

    y = np.asarray(y_encoded, dtype=np.int32)
    log_prob = np.where(y == 1, np.log(p1), np.log(p0))
    loss_val = float(-np.mean(log_prob))
    return loss_val


def multiclass_cross_entropy_loss(
    z_expectations: np.ndarray,
    y_encoded: np.ndarray,
    head_weights: np.ndarray,
    head_bias: np.ndarray,
) -> float:
    """
    Compute multiclass categorical cross-entropy loss.

    Applies a linear head on top of all-qubit expectations, then
    numerically stable log-softmax:
      s(x) = W h(x) + b
      L = -(1/N) sum_i log softmax(s(x_i))[y_i]

    Args:
        z_expectations: Array of shape (n_samples, n_qubits).
        y_encoded:      Integer class indices, shape (n_samples,).
        head_weights:   Linear head weight matrix, shape (n_classes, n_qubits).
        head_bias:      Linear head bias vector, shape (n_classes,).

    Returns:
        float: Mean categorical cross-entropy loss.
    """
    logits = np.asarray(z_expectations, dtype=np.float64) @ np.asarray(head_weights, dtype=np.float64).T
    logits += np.asarray(head_bias, dtype=np.float64)

    # Numerically stable log-softmax
    max_per_sample = np.max(logits, axis=1, keepdims=True)
    shifted = logits - max_per_sample
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1))
    y = np.asarray(y_encoded, dtype=np.int32)
    correct_logits = shifted[np.arange(len(y)), y]
    log_probs = correct_logits - log_sum_exp
    loss_val = float(-np.mean(log_probs))
    return loss_val


# ---------------------------------------------------------------------------
# 3. PennyLane-compatible differentiable loss functions (for autograd)
# ---------------------------------------------------------------------------

def _binary_loss_pnp(
    z_expectations: Any,
    y_encoded: np.ndarray,
    readout_wire: int = 0,
) -> Any:
    """
    PennyLane-autograd-compatible binary cross-entropy.
    """
    z_r = z_expectations[:, readout_wire]
    z_r_clipped = pnp.clip(z_r, -1.0 + _CLIP_EPS, 1.0 - _CLIP_EPS)
    p1 = (1.0 - z_r_clipped) / 2.0
    p0 = 1.0 - p1

    n = len(y_encoded)
    total_loss = pnp.zeros(1)
    for i in range(n):
        if y_encoded[i] == 1:
            total_loss = total_loss - pnp.log(p1[i] + _CLIP_EPS)
        else:
            total_loss = total_loss - pnp.log(p0[i] + _CLIP_EPS)
    return total_loss[0] / n


def _multiclass_loss_pnp(
    z_expectations: Any,
    y_encoded: np.ndarray,
    head_weights: Any,
    head_bias: Any,
) -> Any:
    """
    PennyLane-autograd-compatible multiclass cross-entropy with log-softmax.
    """
    logits = z_expectations @ head_weights.T + head_bias
    max_per = pnp.max(logits, axis=1, keepdims=True)
    shifted = logits - max_per
    log_sum_exp = pnp.log(pnp.sum(pnp.exp(shifted), axis=1))
    n = len(y_encoded)
    total = pnp.zeros(1)
    for i in range(n):
        total = total - (shifted[i, y_encoded[i]] - log_sum_exp[i])
    return total[0] / n


# ---------------------------------------------------------------------------
# 4. Training History & Structured Metadata
# ---------------------------------------------------------------------------

@dataclass
class EpochRecord:
    """Record for a single training epoch."""
    epoch: int
    train_loss: float
    val_loss: Optional[float]
    epoch_duration_seconds: float
    updates_count: int = 0


@dataclass
class VQCTrainingResult:
    """
    Complete training result, history, and audit metadata from a VQC training run.

    All fields are JSON-serializable (no PennyLane tensor objects stored).
    """
    # Configuration snapshot
    optimizer: str
    learning_rate: Optional[float]      # None for COBYLA
    batch_size: Optional[int]           # None = full-batch
    epochs_requested: int
    n_epochs_completed: int
    best_epoch: int
    converged: bool
    status: str = "success"             # "success" or "failed"
    batch_mode: str = "minibatch"       # "minibatch" or "full_batch"
    shuffle: bool = True

    # Seeds
    seed: Optional[int] = None          # master experiment seed
    initialization_seed: Optional[int] = None
    shuffle_seed: Optional[int] = None
    validation_seed: Optional[int] = None
    random_state: Optional[int] = None  # alias for backward compatibility

    # Loss histories
    train_loss_history: List[float] = field(default_factory=list)
    val_loss_history: List[Optional[float]] = field(default_factory=list)
    final_train_loss: Optional[float] = None
    final_val_loss: Optional[float] = None
    partial_history: List[float] = field(default_factory=list)

    # Dataset info
    n_train_samples: int = 0
    n_val_samples: int = 0
    n_features: int = 0
    n_classes: int = 0
    is_binary: bool = True

    # Timing
    total_training_seconds: float = 0.0
    epoch_records: List[Dict[str, Any]] = field(default_factory=list)

    # Failure diagnostics (populated when status == "failed")
    failure_stage: Optional[str] = None
    failure_type: Optional[str] = None
    failure_message: Optional[str] = None
    failed_epoch: Optional[int] = None
    failed_batch: Optional[int] = None

    # Optimizer-specific metadata
    optimizer_metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize result to JSON-compatible dictionary."""
        d = asdict(self)
        return d


# ---------------------------------------------------------------------------
# 5. Validation Splitting
# ---------------------------------------------------------------------------

def _make_validation_split(
    X: np.ndarray,
    y_encoded: np.ndarray,
    validation_split: float,
    random_state: Optional[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split training data into train/validation sets with stratification.

    Falls back to random split if stratification is infeasible (too few samples
    per class for the requested split fraction).

    Returns:
        Tuple (X_train, X_val, y_train, y_val).
    """
    n_samples = len(y_encoded)
    n_classes = len(np.unique(y_encoded))

    if validation_split <= 0.0 or n_samples < 4:
        return X, np.empty((0, X.shape[1]), dtype=X.dtype), y_encoded, np.empty(0, dtype=y_encoded.dtype)

    min_val_samples = max(1, int(np.ceil(n_samples * validation_split)))
    can_stratify = (n_classes >= 2) and (n_samples - min_val_samples >= n_classes)

    try:
        X_tr, X_va, y_tr, y_va = train_test_split(
            X, y_encoded,
            test_size=validation_split,
            random_state=random_state,
            stratify=y_encoded if can_stratify else None,
        )
        if len(np.unique(y_tr)) < n_classes:
            raise ValueError("Not all classes in training split after stratified split.")
        return X_tr, X_va, y_tr, y_va
    except ValueError:
        return train_test_split(
            X, y_encoded,
            test_size=validation_split,
            random_state=random_state,
            stratify=None,
        )


# ---------------------------------------------------------------------------
# 6. Adam Trainer
# ---------------------------------------------------------------------------

class _AdamTrainer:
    """Internal Adam optimizer training loop for VQCClassifier with strict numerical safeguards."""

    def __init__(
        self,
        vqc: ParameterizedVQC,
        is_binary: bool,
        n_classes: int,
        readout_wire: int,
        training_config: VQCTrainingConfig,
        init_seed: Optional[int] = None,
        shuffle_seed: Optional[int] = None,
        val_seed: Optional[int] = None,
    ) -> None:
        self.vqc = vqc
        self.is_binary = is_binary
        self.n_classes = n_classes
        self.readout_wire = readout_wire
        self.cfg = training_config
        self.init_seed = init_seed
        self.shuffle_seed = shuffle_seed
        self.val_seed = val_seed

    def _compute_z_batch(
        self,
        X_angles: np.ndarray,
        weights_pnp: Any,
    ) -> Any:
        """
        Evaluate quantum circuit expectations for a batch.

        Returns a PennyLane-differentiable array of shape (n_samples, n_qubits).
        """
        n_samples = X_angles.shape[0]
        rows = []
        for i in range(n_samples):
            z_i = self.vqc.qnode(X_angles[i], weights_pnp)
            rows.append(pnp.stack(z_i))
        z_batch = pnp.stack(rows)
        return z_batch

    def _make_binary_cost(self, angles_batch: np.ndarray, y_batch: np.ndarray):
        """Return a cost function over VQC weights for binary classification."""
        def cost(weights):
            z = self._compute_z_batch(angles_batch, weights)
            return _binary_loss_pnp(z, y_batch, self.readout_wire)
        return cost

    def _make_multiclass_cost(self, angles_batch: np.ndarray, y_batch: np.ndarray):
        """Return a cost function over (vqc_weights, head_w, head_b) for multiclass."""
        def cost(weights, head_w, head_b):
            z = self._compute_z_batch(angles_batch, weights)
            return _multiclass_loss_pnp(z, y_batch, head_w, head_b)
        return cost

    def train(
        self,
        X_angles_train: np.ndarray,
        y_train: np.ndarray,
        initial_weights: np.ndarray,
        initial_head_w: Optional[np.ndarray],
        initial_head_b: Optional[np.ndarray],
        X_angles_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], VQCTrainingResult]:
        """
        Execute the Adam training loop with deterministic seeds and numerical checks.

        Returns:
            Tuple of (final_weights, final_head_w, final_head_b, training_result).
        """
        cfg = self.cfg
        # Use independent shuffle_seed stream for data shuffling
        shuffle_rng = np.random.default_rng(
            self.shuffle_seed if self.shuffle_seed is not None else cfg.random_state
        )
        n_train = len(y_train)
        eff_bs = cfg.effective_batch_size(n_train)
        batch_mode = "full_batch" if (cfg.batch_size is None or eff_bs >= n_train) else "minibatch"
        has_val = (X_angles_val is not None and len(y_val) > 0)

        # -------------------------------------------------------------------
        # Numerical Safety: Verify initial parameters
        # -------------------------------------------------------------------
        if not np.all(np.isfinite(initial_weights)):
            raise VQCNumericalError(
                "Initial VQC weights contain non-finite (NaN or Inf) values.",
                seed=cfg.random_state,
                failure_stage="initialization",
            )
        if not self.is_binary:
            if initial_head_w is not None and not np.all(np.isfinite(initial_head_w)):
                raise VQCNumericalError(
                    "Initial multiclass head weights contain non-finite (NaN or Inf) values.",
                    seed=cfg.random_state,
                    failure_stage="initialization",
                )
            if initial_head_b is not None and not np.all(np.isfinite(initial_head_b)):
                raise VQCNumericalError(
                    "Initial multiclass head bias contains non-finite (NaN or Inf) values.",
                    seed=cfg.random_state,
                    failure_stage="initialization",
                )

        # Wrap parameters as PennyLane differentiable arrays
        weights_pnp = pnp.array(initial_weights.copy(), requires_grad=True)
        if not self.is_binary:
            head_w_pnp = pnp.array(initial_head_w.copy(), requires_grad=True)
            head_b_pnp = pnp.array(initial_head_b.copy(), requires_grad=True)
        else:
            head_w_pnp = None
            head_b_pnp = None

        opt = qml.optimize.AdamOptimizer(stepsize=cfg.learning_rate)

        train_loss_history: List[float] = []
        val_loss_history: List[Optional[float]] = []

        best_val_loss = float("inf")
        best_weights = np.copy(initial_weights)
        best_head_w = None if self.is_binary else np.copy(initial_head_w)
        best_head_b = None if self.is_binary else np.copy(initial_head_b)
        patience_counter = 0
        best_epoch = 0
        converged = False
        epoch_records: List[Dict[str, Any]] = []

        total_updates = 0
        t_total_start = time.perf_counter()

        for epoch in range(cfg.epochs):
            t_epoch_start = time.perf_counter()

            # Deterministic per-epoch shuffle
            indices = np.arange(n_train)
            if cfg.shuffle:
                shuffle_rng.shuffle(indices)

            epoch_updates = 0
            batch_count = 0

            # Mini-batch loop (includes final incomplete batch)
            for batch_start in range(0, n_train, eff_bs):
                batch_count += 1
                batch_idx = indices[batch_start : batch_start + eff_bs]
                X_b = X_angles_train[batch_idx]
                y_b = y_train[batch_idx]

                if self.is_binary:
                    # Pre-step parameter finite check
                    if not np.all(np.isfinite(np.asarray(weights_pnp))):
                        raise VQCNumericalError(
                            f"Non-finite VQC parameters encountered before optimizer step at epoch {epoch+1}, batch {batch_count}.",
                            seed=cfg.random_state,
                            failure_stage="forward_pass",
                            failed_epoch=epoch + 1,
                            failed_batch=batch_count,
                            partial_history=train_loss_history,
                        )

                    cost_fn = self._make_binary_cost(X_b, y_b)
                    try:
                        grad, cost_val = opt.compute_grad(cost_fn, (weights_pnp,), {})
                    except Exception as exc:
                        if isinstance(exc, VQCTrainingError):
                            raise
                        raise VQCNumericalError(
                            f"Error during forward pass/gradient computation at epoch {epoch+1}, batch {batch_count}: {exc}",
                            seed=cfg.random_state,
                            failure_stage="forward_pass",
                            failed_epoch=epoch + 1,
                            failed_batch=batch_count,
                            partial_history=train_loss_history,
                        ) from exc

                    # 1. Loss finite check
                    cost_f = float(cost_val)
                    if not np.isfinite(cost_f):
                        f_type = "nan_loss" if np.isnan(cost_f) else "inf_loss"
                        raise VQCNumericalError(
                            f"Binary training loss became non-finite ({cost_val}) at epoch {epoch+1}, batch {batch_count}.",
                            seed=cfg.random_state,
                            failure_stage="loss",
                            failure_type=f_type,
                            failed_epoch=epoch + 1,
                            failed_batch=batch_count,
                            partial_history=train_loss_history,
                        )

                    # 2. Gradient finite check
                    g_w = np.asarray(grad[0])
                    if not np.all(np.isfinite(g_w)):
                        has_nan = np.isnan(g_w).any()
                        f_type = "nan_gradient" if has_nan else "inf_gradient"
                        raise VQCNumericalError(
                            f"Non-finite VQC parameter gradients encountered at epoch {epoch+1}, batch {batch_count}.",
                            seed=cfg.random_state,
                            failure_stage="gradient",
                            failure_type=f_type,
                            failed_epoch=epoch + 1,
                            failed_batch=batch_count,
                            partial_history=train_loss_history,
                        )

                    # 3. Apply gradient update
                    (weights_pnp,) = opt.apply_grad(grad, (weights_pnp,))

                    # 4. Post-step parameter finite check
                    if not np.all(np.isfinite(np.asarray(weights_pnp))):
                        raise VQCNumericalError(
                            f"Non-finite VQC parameters after optimizer update at epoch {epoch+1}, batch {batch_count}.",
                            seed=cfg.random_state,
                            failure_stage="parameter_update",
                            failure_type="non_finite_params",
                            failed_epoch=epoch + 1,
                            failed_batch=batch_count,
                            partial_history=train_loss_history,
                        )
                else:
                    # Multiclass mode
                    if not np.all(np.isfinite(np.asarray(weights_pnp))) or \
                       not np.all(np.isfinite(np.asarray(head_w_pnp))) or \
                       not np.all(np.isfinite(np.asarray(head_b_pnp))):
                        raise VQCNumericalError(
                            f"Non-finite parameters before optimizer step at epoch {epoch+1}, batch {batch_count}.",
                            seed=cfg.random_state,
                            failure_stage="forward_pass",
                            failed_epoch=epoch + 1,
                            failed_batch=batch_count,
                            partial_history=train_loss_history,
                        )

                    cost_fn = self._make_multiclass_cost(X_b, y_b)
                    try:
                        grad, cost_val = opt.compute_grad(cost_fn, (weights_pnp, head_w_pnp, head_b_pnp), {})
                    except Exception as exc:
                        if isinstance(exc, VQCTrainingError):
                            raise
                        raise VQCNumericalError(
                            f"Error during multiclass forward pass/gradient computation at epoch {epoch+1}, batch {batch_count}: {exc}",
                            seed=cfg.random_state,
                            failure_stage="forward_pass",
                            failed_epoch=epoch + 1,
                            failed_batch=batch_count,
                            partial_history=train_loss_history,
                        ) from exc

                    # 1. Loss finite check
                    cost_f = float(cost_val)
                    if not np.isfinite(cost_f):
                        f_type = "nan_loss" if np.isnan(cost_f) else "inf_loss"
                        raise VQCNumericalError(
                            f"Multiclass training loss became non-finite ({cost_val}) at epoch {epoch+1}, batch {batch_count}.",
                            seed=cfg.random_state,
                            failure_stage="loss",
                            failure_type=f_type,
                            failed_epoch=epoch + 1,
                            failed_batch=batch_count,
                            partial_history=train_loss_history,
                        )

                    # 2. Gradient finite check
                    g_w, g_hw, g_hb = [np.asarray(g) for g in grad]
                    if not np.all(np.isfinite(g_w)) or not np.all(np.isfinite(g_hw)) or not np.all(np.isfinite(g_hb)):
                        has_nan = np.isnan(g_w).any() or np.isnan(g_hw).any() or np.isnan(g_hb).any()
                        f_type = "nan_gradient" if has_nan else "inf_gradient"
                        raise VQCNumericalError(
                            f"Non-finite multiclass gradients encountered at epoch {epoch+1}, batch {batch_count}.",
                            seed=cfg.random_state,
                            failure_stage="gradient",
                            failure_type=f_type,
                            failed_epoch=epoch + 1,
                            failed_batch=batch_count,
                            partial_history=train_loss_history,
                        )

                    # 3. Apply gradient update
                    weights_pnp, head_w_pnp, head_b_pnp = opt.apply_grad(grad, (weights_pnp, head_w_pnp, head_b_pnp))

                    # 4. Post-step parameter finite check
                    if not np.all(np.isfinite(np.asarray(weights_pnp))) or \
                       not np.all(np.isfinite(np.asarray(head_w_pnp))) or \
                       not np.all(np.isfinite(np.asarray(head_b_pnp))):
                        raise VQCNumericalError(
                            f"Non-finite parameters after optimizer update at epoch {epoch+1}, batch {batch_count}.",
                            seed=cfg.random_state,
                            failure_stage="parameter_update",
                            failure_type="non_finite_params",
                            failed_epoch=epoch + 1,
                            failed_batch=batch_count,
                            partial_history=train_loss_history,
                        )

                epoch_updates += 1
                total_updates += 1

            # Evaluate full training loss (plain numpy, no grad)
            w_np = np.asarray(weights_pnp, dtype=np.float64)
            z_full = self._eval_numpy(X_angles_train, w_np)
            if self.is_binary:
                train_loss = binary_cross_entropy_loss(z_full, y_train, self.readout_wire)
            else:
                hw_np = np.asarray(head_w_pnp, dtype=np.float64)
                hb_np = np.asarray(head_b_pnp, dtype=np.float64)
                train_loss = multiclass_cross_entropy_loss(z_full, y_train, hw_np, hb_np)

            if not np.isfinite(train_loss):
                f_type = "nan_loss" if np.isnan(train_loss) else "inf_loss"
                raise VQCNumericalError(
                    f"Full-batch training loss became non-finite ({train_loss}) at epoch {epoch+1}.",
                    seed=cfg.random_state,
                    failure_stage="loss",
                    failure_type=f_type,
                    failed_epoch=epoch + 1,
                    failed_batch=None,
                    partial_history=train_loss_history,
                )

            train_loss_history.append(train_loss)

            # Evaluate validation loss
            val_loss: Optional[float] = None
            if has_val:
                z_val = self._eval_numpy(X_angles_val, w_np)
                if self.is_binary:
                    val_loss = binary_cross_entropy_loss(z_val, y_val, self.readout_wire)
                else:
                    val_loss = multiclass_cross_entropy_loss(z_val, y_val, hw_np, hb_np)
            val_loss_history.append(val_loss)

            epoch_duration = time.perf_counter() - t_epoch_start
            epoch_records.append({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "epoch_duration_seconds": round(epoch_duration, 4),
                "updates_count": epoch_updates,
            })

            # Early stopping on validation loss
            if cfg.early_stopping and has_val and val_loss is not None:
                if val_loss < best_val_loss - cfg.min_delta:
                    best_val_loss = val_loss
                    best_weights = w_np.copy()
                    if not self.is_binary:
                        best_head_w = hw_np.copy()
                        best_head_b = hb_np.copy()
                    best_epoch = epoch + 1
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= cfg.patience:
                        converged = True
                        break
            else:
                # Track best epoch by training loss
                if val_loss is None:
                    if train_loss < best_val_loss - cfg.min_delta:
                        best_val_loss = train_loss
                        best_weights = w_np.copy()
                        if not self.is_binary:
                            best_head_w = hw_np.copy()
                            best_head_b = hb_np.copy()
                        best_epoch = epoch + 1

        total_seconds = time.perf_counter() - t_total_start

        # Determine final parameters
        if cfg.early_stopping and has_val:
            final_weights = best_weights
            final_head_w = best_head_w
            final_head_b = best_head_b
        else:
            final_weights = np.asarray(weights_pnp, dtype=np.float64)
            final_head_w = None if self.is_binary else np.asarray(head_w_pnp, dtype=np.float64)
            final_head_b = None if self.is_binary else np.asarray(head_b_pnp, dtype=np.float64)
            best_epoch = best_epoch if best_epoch > 0 else len(train_loss_history)

        result = VQCTrainingResult(
            optimizer="adam",
            learning_rate=cfg.learning_rate,
            batch_size=cfg.batch_size,
            batch_mode=batch_mode,
            shuffle=cfg.shuffle,
            epochs_requested=cfg.epochs,
            n_epochs_completed=len(train_loss_history),
            best_epoch=best_epoch,
            converged=converged,
            status="success",
            seed=cfg.random_state,
            initialization_seed=self.init_seed,
            shuffle_seed=self.shuffle_seed,
            validation_seed=self.val_seed,
            random_state=cfg.random_state,
            train_loss_history=train_loss_history,
            val_loss_history=val_loss_history,
            final_train_loss=train_loss_history[-1] if train_loss_history else None,
            final_val_loss=val_loss_history[-1] if val_loss_history and val_loss_history[-1] is not None else None,
            partial_history=train_loss_history,
            n_train_samples=n_train,
            n_val_samples=len(y_val) if has_val else 0,
            n_features=X_angles_train.shape[1],
            n_classes=self.n_classes,
            is_binary=self.is_binary,
            total_training_seconds=round(total_seconds, 4),
            epoch_records=epoch_records,
            optimizer_metadata={
                "optimizer": "AdamOptimizer",
                "stepsize": cfg.learning_rate,
                "pennylane_version": qml.__version__,
                "total_optimizer_updates": total_updates,
            },
        )

        return final_weights, final_head_w, final_head_b, result

    def _eval_numpy(self, X_angles: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Evaluate circuit expectations as plain float64 numpy array."""
        n = X_angles.shape[0]
        n_qubits = self.vqc.config.n_qubits
        out = np.zeros((n, n_qubits), dtype=np.float64)
        for i in range(n):
            raw = self.vqc.qnode(X_angles[i], weights)
            out[i] = np.asarray(raw, dtype=np.float64)
        return out


# ---------------------------------------------------------------------------
# 7. COBYLA Trainer
# ---------------------------------------------------------------------------

class _CobylaTrainer:
    """
    Internal COBYLA (gradient-free) training loop for VQCClassifier with numerical safety.
    """

    def __init__(
        self,
        vqc: ParameterizedVQC,
        is_binary: bool,
        n_classes: int,
        readout_wire: int,
        training_config: VQCTrainingConfig,
        init_seed: Optional[int] = None,
        val_seed: Optional[int] = None,
    ) -> None:
        self.vqc = vqc
        self.is_binary = is_binary
        self.n_classes = n_classes
        self.readout_wire = readout_wire
        self.cfg = training_config
        self.init_seed = init_seed
        self.val_seed = val_seed

    def _eval_numpy(self, X_angles: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Plain numpy circuit evaluation."""
        n = X_angles.shape[0]
        n_qubits = self.vqc.config.n_qubits
        out = np.zeros((n, n_qubits), dtype=np.float64)
        for i in range(n):
            raw = self.vqc.qnode(X_angles[i], weights)
            out[i] = np.asarray(raw, dtype=np.float64)
        return out

    def _pack(
        self,
        weights: np.ndarray,
        head_w: Optional[np.ndarray],
        head_b: Optional[np.ndarray],
    ) -> np.ndarray:
        """Flatten all parameters to a 1D vector for SciPy."""
        arrays = [weights.ravel()]
        if head_w is not None:
            arrays.append(head_w.ravel())
        if head_b is not None:
            arrays.append(head_b.ravel())
        return np.concatenate(arrays)

    def _unpack(
        self,
        flat: np.ndarray,
        weight_shape: tuple,
        head_w_shape: Optional[tuple],
        head_b_shape: Optional[tuple],
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """Reconstruct parameter arrays from flat 1D vector."""
        offset = 0
        n_w = int(np.prod(weight_shape))
        weights = flat[offset: offset + n_w].reshape(weight_shape)
        offset += n_w

        head_w = head_b = None
        if head_w_shape is not None:
            n_hw = int(np.prod(head_w_shape))
            head_w = flat[offset: offset + n_hw].reshape(head_w_shape)
            offset += n_hw
        if head_b_shape is not None:
            n_hb = int(np.prod(head_b_shape))
            head_b = flat[offset: offset + n_hb].reshape(head_b_shape)

        return weights, head_w, head_b

    def train(
        self,
        X_angles_train: np.ndarray,
        y_train: np.ndarray,
        initial_weights: np.ndarray,
        initial_head_w: Optional[np.ndarray],
        initial_head_b: Optional[np.ndarray],
        X_angles_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], VQCTrainingResult]:
        """
        Execute COBYLA optimization with strict numerical checks.

        Returns:
            Tuple of (final_weights, final_head_w, final_head_b, training_result).
        """
        cfg = self.cfg
        weight_shape = initial_weights.shape
        head_w_shape = initial_head_w.shape if initial_head_w is not None else None
        head_b_shape = initial_head_b.shape if initial_head_b is not None else None
        has_val = (X_angles_val is not None and len(y_val) > 0)

        x0 = self._pack(initial_weights, initial_head_w, initial_head_b)

        # -------------------------------------------------------------------
        # Numerical Safety: Verify initial parameters
        # -------------------------------------------------------------------
        if not np.all(np.isfinite(x0)):
            raise VQCNumericalError(
                "Initial parameter vector for COBYLA contains non-finite (NaN or Inf) values.",
                seed=cfg.random_state,
                failure_stage="initialization",
                failure_type="non_finite_params",
            )

        eval_count = [0]
        loss_history: List[float] = []

        def objective(flat: np.ndarray) -> float:
            # Check proposed parameter values
            if not np.all(np.isfinite(flat)):
                raise VQCNumericalError(
                    "COBYLA proposed non-finite parameter values during optimization.",
                    seed=cfg.random_state,
                    failure_stage="parameter_update",
                    failure_type="non_finite_params",
                    failed_epoch=eval_count[0] + 1,
                    partial_history=loss_history,
                )

            w, hw, hb = self._unpack(flat, weight_shape, head_w_shape, head_b_shape)
            z = self._eval_numpy(X_angles_train, w)
            if self.is_binary:
                loss = binary_cross_entropy_loss(z, y_train, self.readout_wire)
            else:
                loss = multiclass_cross_entropy_loss(z, y_train, hw, hb)

            # Check objective value
            cost_f = float(loss)
            if not np.isfinite(cost_f):
                f_type = "nan_loss" if np.isnan(cost_f) else "inf_loss"
                raise VQCNumericalError(
                    f"COBYLA objective evaluation produced non-finite loss ({loss}) at evaluation {eval_count[0] + 1}.",
                    seed=cfg.random_state,
                    failure_stage="loss",
                    failure_type=f_type,
                    failed_epoch=eval_count[0] + 1,
                    partial_history=loss_history,
                )

            eval_count[0] += 1
            loss_history.append(float(loss))
            return loss

        t_start = time.perf_counter()
        scipy_result = minimize(
            objective,
            x0,
            method="COBYLA",
            options={
                "maxiter": cfg.epochs,
                "rhobeg": cfg.cobyla_rhobeg,
                "catol": cfg.cobyla_catol,
                "disp": False,
            },
        )
        total_seconds = time.perf_counter() - t_start

        # Post-optimization parameter checks
        if not np.all(np.isfinite(scipy_result.x)):
            raise VQCNumericalError(
                "COBYLA returned non-finite optimized parameters.",
                seed=cfg.random_state,
                failure_stage="parameter_update",
                failure_type="non_finite_params",
                partial_history=loss_history,
            )

        final_loss = float(scipy_result.fun)
        if not np.isfinite(final_loss):
            f_type = "nan_loss" if np.isnan(final_loss) else "inf_loss"
            raise VQCNumericalError(
                f"COBYLA final objective value is non-finite ({final_loss}).",
                seed=cfg.random_state,
                failure_stage="loss",
                failure_type=f_type,
                partial_history=loss_history,
            )

        final_w, final_hw, final_hb = self._unpack(
            scipy_result.x, weight_shape, head_w_shape, head_b_shape
        )

        final_val_loss = None
        if has_val:
            z_val = self._eval_numpy(X_angles_val, final_w)
            if self.is_binary:
                final_val_loss = binary_cross_entropy_loss(z_val, y_val, self.readout_wire)
            else:
                final_val_loss = multiclass_cross_entropy_loss(z_val, y_val, final_hw, final_hb)

        result = VQCTrainingResult(
            optimizer="cobyla",
            learning_rate=None,
            batch_size=None,
            batch_mode="full_batch",
            shuffle=False,
            epochs_requested=cfg.epochs,
            n_epochs_completed=eval_count[0],
            best_epoch=eval_count[0],
            converged=bool(scipy_result.success),
            status="success",
            seed=cfg.random_state,
            initialization_seed=self.init_seed,
            shuffle_seed=None,
            validation_seed=self.val_seed,
            random_state=cfg.random_state,
            train_loss_history=loss_history,
            val_loss_history=[final_val_loss] if final_val_loss is not None else [],
            final_train_loss=final_loss,
            final_val_loss=final_val_loss,
            partial_history=loss_history,
            n_train_samples=len(y_train),
            n_val_samples=len(y_val) if has_val else 0,
            n_features=X_angles_train.shape[1],
            n_classes=self.n_classes,
            is_binary=self.is_binary,
            total_training_seconds=round(total_seconds, 4),
            epoch_records=[],
            optimizer_metadata={
                "optimizer": "COBYLA",
                "scipy_message": str(scipy_result.message),
                "scipy_success": bool(scipy_result.success),
                "nfev": int(scipy_result.nfev),
                "max_iterations": cfg.epochs,
                "rhobeg": cfg.cobyla_rhobeg,
                "catol": cfg.cobyla_catol,
                "note": (
                    "COBYLA is gradient-free. Each iteration evaluates the full training "
                    "dataset. Mini-batch training is not supported. Runtime scales with "
                    "circuit size, dataset size, and number of parameters."
                ),
            },
        )

        return final_w, final_hw, final_hb, result


# ---------------------------------------------------------------------------
# 8. Public VQCTrainer Interface
# ---------------------------------------------------------------------------

class VQCTrainer:
    """
    Reusable VQC training orchestrator with deterministic seeding and numerical failure diagnostics.
    """

    def __init__(
        self,
        vqc: ParameterizedVQC,
        is_binary: bool,
        n_classes: int,
        readout_wire: int,
        training_config: Optional[VQCTrainingConfig] = None,
        init_seed: Optional[int] = None,
        shuffle_seed: Optional[int] = None,
        val_seed: Optional[int] = None,
    ) -> None:
        self.vqc = vqc
        self.is_binary = is_binary
        self.n_classes = n_classes
        self.readout_wire = readout_wire
        self.training_config = training_config or VQCTrainingConfig()

        # Deterministic independent seeds
        if init_seed is None or shuffle_seed is None or val_seed is None:
            s_init, s_shuffle, s_val = derive_reproducible_seeds(self.training_config.random_state)
            self.init_seed = init_seed if init_seed is not None else s_init
            self.shuffle_seed = shuffle_seed if shuffle_seed is not None else s_shuffle
            self.val_seed = val_seed if val_seed is not None else s_val
        else:
            self.init_seed = init_seed
            self.shuffle_seed = shuffle_seed
            self.val_seed = val_seed

    def fit(
        self,
        X_train: np.ndarray,
        y_encoded: np.ndarray,
        initial_weights: np.ndarray,
        initial_head_w: Optional[np.ndarray] = None,
        initial_head_b: Optional[np.ndarray] = None,
        X_val: Optional[np.ndarray] = None,
        y_val_encoded: Optional[np.ndarray] = None,
        init_seed: Optional[int] = None,
        shuffle_seed: Optional[int] = None,
        val_seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], VQCTrainingResult]:
        """
        Run the training loop. Catches numerical failures and attaches diagnostics.

        Args:
            X_train:        Pre-encoded angles array (n_samples, n_qubits).
            y_encoded:      Integer class indices (n_samples,).
            initial_weights: Initial VQC rotation weights.
            initial_head_w: Initial multiclass head weights (or None for binary).
            initial_head_b: Initial multiclass head bias (or None for binary).
            X_val:          Optional explicit validation angles.
            y_val_encoded:  Optional explicit validation labels.
            init_seed:      Optional seed overriding self.init_seed.
            shuffle_seed:   Optional seed overriding self.shuffle_seed.
            val_seed:       Optional seed overriding self.val_seed.

        Returns:
            Tuple (final_weights, final_head_w, final_head_b, VQCTrainingResult).

        Raises:
            VQCNumericalError: If NaN/Inf loss, gradient, or parameter values occur.
        """
        if init_seed is not None:
            self.init_seed = init_seed
        if shuffle_seed is not None:
            self.shuffle_seed = shuffle_seed
        if val_seed is not None:
            self.val_seed = val_seed

        t0 = time.perf_counter()
        cfg = self.training_config

        # Determine validation data
        if X_val is not None and y_val_encoded is not None:
            X_tr_angles = X_train
            y_tr = y_encoded
            X_va_angles = X_val
            y_va = y_val_encoded
        elif cfg.validation_split > 0.0:
            X_tr_angles, X_va_angles, y_tr, y_va = _make_validation_split(
                X_train, y_encoded, cfg.validation_split, self.val_seed
            )
        else:
            X_tr_angles = X_train
            y_tr = y_encoded
            X_va_angles = None
            y_va = None

        if X_va_angles is not None and len(X_va_angles) == 0:
            X_va_angles = None
            y_va = None

        # Route to optimizer
        if cfg.optimizer == "adam":
            trainer = _AdamTrainer(
                self.vqc,
                self.is_binary,
                self.n_classes,
                self.readout_wire,
                cfg,
                init_seed=self.init_seed,
                shuffle_seed=self.shuffle_seed,
                val_seed=self.val_seed,
            )
        elif cfg.optimizer == "cobyla":
            trainer = _CobylaTrainer(
                self.vqc,
                self.is_binary,
                self.n_classes,
                self.readout_wire,
                cfg,
                init_seed=self.init_seed,
                val_seed=self.val_seed,
            )
        else:
            raise ValueError(f"Unknown optimizer '{cfg.optimizer}'.")

        try:
            return trainer.train(
                X_tr_angles,
                y_tr,
                initial_weights,
                initial_head_w,
                initial_head_b,
                X_va_angles,
                y_va,
            )
        except VQCTrainingError as err:
            t_elapsed = time.perf_counter() - t0
            # Construct comprehensive failed result and attach to exception
            err.result = VQCTrainingResult(
                optimizer=cfg.optimizer,
                learning_rate=cfg.learning_rate if cfg.optimizer == "adam" else None,
                batch_size=cfg.batch_size,
                batch_mode="full_batch" if (cfg.batch_size is None or cfg.effective_batch_size(len(y_tr)) >= len(y_tr)) else "minibatch",
                shuffle=cfg.shuffle,
                epochs_requested=cfg.epochs,
                n_epochs_completed=len(err.partial_history),
                best_epoch=0,
                converged=False,
                status="failed",
                seed=cfg.random_state,
                initialization_seed=self.init_seed,
                shuffle_seed=self.shuffle_seed,
                validation_seed=self.val_seed,
                random_state=cfg.random_state,
                train_loss_history=list(err.partial_history),
                val_loss_history=[],
                final_train_loss=err.partial_history[-1] if err.partial_history else None,
                final_val_loss=None,
                partial_history=list(err.partial_history),
                n_train_samples=len(y_tr),
                n_val_samples=len(y_va) if y_va is not None else 0,
                n_features=X_tr_angles.shape[1],
                n_classes=self.n_classes,
                is_binary=self.is_binary,
                total_training_seconds=round(t_elapsed, 4),
                failure_stage=err.failure_stage,
                failure_type=err.failure_type or type(err).__name__,
                failure_message=err.message,
                failed_epoch=err.failed_epoch,
                failed_batch=err.failed_batch,
                optimizer_metadata={"error": err.message},
            )
            raise
