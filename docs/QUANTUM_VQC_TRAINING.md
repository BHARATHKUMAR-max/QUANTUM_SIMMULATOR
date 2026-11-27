# Quantum VQC Training

## 1. Overview

`backend/quantum/vqc_trainer.py` implements the Day 25 VQC training subsystem.
It makes `VQCClassifier` genuinely trainable via gradient-based (Adam) or gradient-free (COBYLA) optimization, minimizing cross-entropy loss on binary and multiclass classification problems.

---

## 2. Cross-Entropy Objectives

### 2.1 Binary Cross-Entropy

For binary classification, the readout wire $r$ provides $z = \langle Z_r \rangle \in [-1, 1]$.

Using the Day 24 probability mapping:
$$P(y=1 \mid x) = \frac{1 - z}{2}, \qquad P(y=0 \mid x) = \frac{1 + z}{2}$$

Binary cross-entropy:
$$L_{\text{binary}} = -\frac{1}{N} \sum_{i=1}^{N} \log P(y = y_i \mid x_i)$$

Probabilities are clipped to $[\varepsilon, 1-\varepsilon]$ with $\varepsilon = 10^{-7}$ to prevent $\log(0)$.

### 2.2 Multiclass Categorical Cross-Entropy

For $K \geq 3$ classes, all $n$ qubit expectations form the feature vector:
$$h(x) = [\langle Z_0 \rangle, \dots, \langle Z_{n-1} \rangle]^T \in [-1, 1]^n$$

Linear head: $s(x) = W h(x) + b \in \mathbb{R}^K$

Numerically stable log-softmax (max subtraction):
$$\log P(y=k \mid x) = s_k(x) - \max_j s_j(x) - \log \sum_j \exp(s_j(x) - \max_j s_j(x))$$

Categorical cross-entropy:
$$L_{\text{multiclass}} = -\frac{1}{N} \sum_{i=1}^{N} \log P(y = y_i \mid x_i)$$

> [!NOTE] Cross-entropy is the only training objective. Accuracy is never used for gradient computation.

---

## 3. Binary Expectation Mapping and Readout Convention

The binary probability mapping $P(y=1) = \frac{1 - z}{2}$ satisfies:

| Quantum state | $\langle Z_r \rangle$ | $P(y=1)$ |
|---|---|---|
| $\|1\rangle$ | −1.0 | 1.000 |
| $\|0\rangle$ | +1.0 | 0.000 |
| Equal superposition | 0.0 | 0.500 |

There is **no additional trainable head** for binary classification. The readout wire is configured via `VQCClassifierConfig.readout_wire` and is fixed throughout training.

---

## 4. Multiclass Softmax Training

For multiclass problems, Adam jointly trains:
1. **VQC rotation weights** $\theta \in \mathbb{R}^{d \times n \times g}$ — the parameterized circuit angles.
2. **Linear head weights** $W \in \mathbb{R}^{K \times n}$ — projects qubit expectations to class logits.
3. **Linear head bias** $b \in \mathbb{R}^K$ — per-class bias term.

Gradients flow through PennyLane's autograd interface (parameter-shift rule) into the classical head via standard NumPy autodiff.

---

## 5. Adam vs COBYLA

| Property | Adam | COBYLA |
|---|---|---|
| Gradient type | Gradient-based (parameter-shift) | Gradient-free (function evaluations) |
| Batch support | Mini-batch and full-batch | Full-batch only |
| Multiclass head | Jointly trained | Jointly optimized (flattened parameters) |
| Typical speed | Faster on small datasets | Slower; cost scales with parameter count |
| Configuration | `learning_rate`, `epochs`, `batch_size` | `epochs` (= max iterations), `cobyla_rhobeg`, `cobyla_catol` |
| Implementation | `pennylane.optimize.AdamOptimizer` | `scipy.optimize.minimize(method='COBYLA')` |

> [!WARNING] COBYLA evaluates the full dataset objective on **every** function evaluation. Mini-batch COBYLA is explicitly rejected by `VQCTrainingConfig` validation. Use COBYLA only for small circuits and small datasets.

---

## 6. Parameter Groups and Gradient Flow

### Binary (Adam)
```
Trainable: VQC rotation weights θ  shape (depth, n_qubits, n_gates)
Fixed:     Readout wire index r
Gradient:  qml.grad via parameter-shift rule
```

### Multiclass (Adam)
```
Trainable: VQC rotation weights θ  shape (depth, n_qubits, n_gates)
           Head weights W           shape (n_classes, n_qubits)
           Head bias b              shape (n_classes,)
Gradient:  qml.grad jointly over all three parameter groups
```

### COBYLA (All Modes)
```
Flattened: [θ.ravel(), W.ravel(), b.ravel()] → 1D vector → SciPy minimize
Unflattened at each evaluation and reconstructed after convergence.
```

---

## 7. Minibatch and Full-Batch Training

| Setting | Behavior |
|---|---|
| `batch_size=16` (default) | 16 samples per gradient step, shuffled each epoch |
| `batch_size=None` | Full dataset per gradient step (full-batch) |
| `batch_size="full"` | Equivalent to `batch_size=None` |
| `shuffle=True` | Indices shuffled at each epoch start (seeded) |
| `shuffle=False` | Fixed ordering across epochs |

> [!TIP] For very small datasets (< 20 samples), full-batch training (`batch_size=None`) is recommended to avoid stochastic gradient variance.

---

## 8. Validation and Early Stopping

### Validation Split

If `validation_split > 0.0` and no explicit `X_val/y_val` are provided, training data is split internally using stratified train/test partitioning.

- Stratified split is attempted when feasible (all classes have enough samples).
- Falls back to random split when stratification is infeasible (too few samples per class).
- Validation samples are **never used for gradient updates**.

### Early Stopping

Enabled with `early_stopping=True`. Monitors validation loss after each epoch.

```
If val_loss < best_val_loss - min_delta:
    reset patience counter
    save checkpoint (best_weights, best_head)
Else:
    increment patience counter
    if patience_counter >= patience:
        stop training
        restore best checkpoint
```

| Parameter | Default | Meaning |
|---|---|---|
| `patience` | 10 | Epochs without sufficient improvement |
| `min_delta` | 0.0001 | Minimum absolute improvement required |

> [!IMPORTANT] Early stopping is disabled by default (`early_stopping=False`). Enable it explicitly when using validation data to prevent overfitting.

---

## 9. Training History and Reproducibility

After training, the following attributes are available on `VQCClassifier`:

| Attribute | Type | Description |
|---|---|---|
| `history_` | `VQCTrainingResult` | Full training result object |
| `training_loss_` | `List[float]` | Per-epoch training loss |
| `validation_loss_` | `List[Optional[float]]` | Per-epoch validation loss (None if no val set) |
| `n_epochs_` | `int` | Number of epochs completed |
| `best_epoch_` | `int` | Epoch index of best validation checkpoint |
| `converged_` | `bool` | True if early stopping triggered |
| `optimizer_metadata_` | `dict` | Optimizer-specific info (nfev, learning rate, etc.) |

Call `clf.get_training_history()` for a JSON-serializable dictionary.

### Reproducibility

| Seed | Controls |
|---|---|
| `VQCClassifierConfig.random_state` | Weight initialization |
| `VQCTrainingConfig.random_state` | Batch shuffling |
| `VQCClassifierConfig.head_seed` | Multiclass head initialization |

Identical seeds → identical weight initialization → identical gradient trajectories → identical results.

---

## 10. Classical Simulation Cost Limitations

> [!CAUTION] PennyLane's `default.qubit` statevector simulator has exponential memory scaling: $2^n$ amplitudes for $n$ qubits. Training evaluates the quantum circuit once per sample per step. Training cost scales as:
> $$O(N \cdot \text{epochs} \cdot 2^n \cdot p)$$
> where $N$ = training samples, $p$ = number of parameters (for parameter-shift gradient computation, the actual factor is $2p$ circuit evaluations per gradient).

Practical limits on this project (CPU simulator):

| Qubits | Manageable samples | Approx training time |
|---|---|---|
| 2 | up to 50 | seconds per epoch |
| 4 | up to 30 | 10–30s per epoch |
| 6 | up to 15 | minutes per epoch |
| 8+ | very slow | hours per run |

No quantum speedup is claimed. The quantum circuit simulation executes entirely on classical hardware.

---

## 11. Usage

```python
from backend.quantum.vqc_classifier import VQCClassifier, VQCClassifierConfig
from backend.quantum.vqc_trainer import VQCTrainingConfig

# Configure the classifier
clf = VQCClassifier(VQCClassifierConfig(
    n_qubits=4,
    depth=2,
    random_state=42,
))

# Train with Adam optimizer
clf.fit(
    X_train, y_train,
    training_config=VQCTrainingConfig(
        optimizer="adam",
        learning_rate=0.01,
        epochs=100,
        batch_size=16,
        validation_split=0.2,
        early_stopping=True,
        patience=10,
        random_state=42,
    )
)

# Inspect training history
print(f"Epochs completed: {clf.n_epochs_}")
print(f"Final train loss: {clf.training_loss_[-1]:.4f}")
print(f"Final val loss:   {clf.validation_loss_[-1]:.4f}")

# Predict
y_pred  = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)
```

### COBYLA

```python
clf.fit(
    X_train, y_train,
    training_config=VQCTrainingConfig(
        optimizer="cobyla",
        epochs=200,         # max function evaluations
        batch_size=None,    # full-batch only
        validation_split=0.0,
        random_state=42,
    )
)
print("nfev:", clf.optimizer_metadata_["nfev"])
print("success:", clf.optimizer_metadata_["scipy_success"])
```
