"""Pydantic Schemas for Classical Machine Learning Models.

Validates model types and hyperparameter ranges against backend/classical/model_configs.py.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, Field, field_validator, model_validator


class DummyHyperparameters(BaseModel):
    """Hyperparameters for DummyBaseline classifier."""
    strategy: Literal["most_frequent", "prior", "stratified", "uniform", "constant"] = Field(
        "most_frequent", description="Baseline prediction strategy"
    )
    random_state: Optional[int] = Field(42, description="Random seed")
    constant: Optional[Union[str, int]] = Field(None, description="Constant value when strategy='constant'")


class SVMHyperparameters(BaseModel):
    """Hyperparameters for Support Vector Machine."""
    kernel: Literal["linear", "rbf"] = Field("rbf", description="Kernel type: 'linear' or 'rbf'")
    C: float = Field(1.0, gt=0.0, le=1000.0, description="Regularization parameter C")
    gamma: Union[Literal["scale", "auto"], float] = Field(
        "scale", description="Kernel coefficient for 'rbf' ('scale', 'auto', or float > 0)"
    )
    probability: bool = Field(False, description="Enable probability estimation via Platt scaling")
    random_state: Optional[int] = Field(42, description="Random seed")

    @field_validator("gamma")
    @classmethod
    def validate_gamma(cls, v: Union[str, float]) -> Union[str, float]:
        if isinstance(v, (int, float)):
            if float(v) <= 0.0:
                raise ValueError(f"Numeric gamma must be positive, got {v}.")
            return float(v)
        if isinstance(v, str) and v not in ("scale", "auto"):
            raise ValueError(f"String gamma must be 'scale' or 'auto', got '{v}'.")
        return v


class MLPHyperparameters(BaseModel):
    """Hyperparameters for Multi-Layer Perceptron neural network."""
    hidden_layer_sizes: List[int] = Field(
        default_factory=lambda: [100],
        description="List of neuron counts for each hidden layer (e.g., [100] or [50, 25])",
    )
    activation: Literal["relu", "tanh", "logistic", "identity"] = Field(
        "relu", description="Activation function for hidden layers"
    )
    solver: Literal["adam", "sgd", "lbfgs"] = Field(
        "adam", description="Weight optimization algorithm"
    )
    alpha: float = Field(0.0001, ge=0.0, le=1.0, description="L2 penalty (regularization term) parameter")
    max_iter: int = Field(200, ge=10, le=2000, description="Maximum number of training iterations")
    learning_rate_init: float = Field(0.001, gt=0.0, le=1.0, description="Initial learning rate")
    random_state: Optional[int] = Field(42, description="Random seed")

    @field_validator("hidden_layer_sizes")
    @classmethod
    def validate_layers(cls, v: List[int]) -> List[int]:
        if not v or len(v) == 0:
            raise ValueError("hidden_layer_sizes must contain at least one hidden layer.")
        for size in v:
            if not isinstance(size, int) or size <= 0:
                raise ValueError(f"Layer size must be a positive integer, got {size}.")
        return v


class RandomForestHyperparameters(BaseModel):
    """Hyperparameters for Random Forest ensemble."""
    n_estimators: int = Field(100, ge=1, le=1000, description="Number of decision trees in the forest")
    criterion: Literal["gini", "entropy", "log_loss"] = Field(
        "gini", description="Split evaluation criterion"
    )
    max_depth: Optional[int] = Field(None, ge=1, le=100, description="Maximum tree depth (None for unlimited)")
    min_samples_split: int = Field(2, ge=2, description="Minimum samples required to split an internal node")
    min_samples_leaf: int = Field(1, ge=1, description="Minimum samples required at a leaf node")
    random_state: Optional[int] = Field(42, description="Random seed")


class ClassicalModelItem(BaseModel):
    """Configured classical model specification in an experiment."""
    model_id: Literal["dummy", "svm", "mlp", "random_forest"] = Field(
        ..., description="Canonical classical model identifier"
    )
    model_name: Optional[str] = Field(None, description="Alias for model_id")
    enabled: bool = Field(True, description="Whether this model is scheduled for execution")
    hyperparameters: Dict[str, Any] = Field(
        default_factory=dict, description="Model-specific hyperparameters"
    )

    @model_validator(mode="before")
    @classmethod
    def resolve_model_alias(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "model_id" not in data and "model_name" in data:
                data["model_id"] = data["model_name"]
            elif "model_name" not in data and "model_id" in data:
                data["model_name"] = data["model_id"]
        return data

    @model_validator(mode="after")
    def validate_hyperparameters(self) -> "ClassicalModelItem":
        if self.model_name is None:
            self.model_name = self.model_id
        # Validate hyperparameters through specific typed model
        hp = self.hyperparameters
        if self.model_id == "dummy":
            DummyHyperparameters(**hp)
        elif self.model_id == "svm":
            SVMHyperparameters(**hp)
        elif self.model_id == "mlp":
            MLPHyperparameters(**hp)
        elif self.model_id == "random_forest":
            RandomForestHyperparameters(**hp)
        return self
