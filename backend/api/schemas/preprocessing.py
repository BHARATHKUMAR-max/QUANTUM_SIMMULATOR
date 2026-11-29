"""Pydantic Schemas for Data Preprocessing and Feature Selection.

Validates feature scaling, missing value imputation, collinearity filtering,
and dimensionality reduction according to project configuration rules.
"""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator

ScalingType = Literal["standard", "minmax", "none", "identity"]
ImputationType = Literal["mean", "median", "most_frequent", "none"]
FeatureSelectionType = Literal["none", "mutual_info", "anova_f", "correlation", "pca"]


class PreprocessingConfigRequest(BaseModel):
    """Configuration schema for data preprocessing and dimensionality reduction."""
    scaling: ScalingType = Field(
        "standard", description="Feature scaling strategy applied on training partition only"
    )
    imputation: ImputationType = Field(
        "mean", description="Missing-value imputation strategy applied on training partition only"
    )
    feature_selection_method: FeatureSelectionType = Field(
        "none", description="Feature selection / dimensionality reduction algorithm"
    )
    k_features: Optional[int] = Field(
        None, ge=2, le=30, description="Target feature count for MI, ANOVA, or PCA (2 to 30)"
    )
    correlation_threshold: Optional[float] = Field(
        0.95, ge=0.5, le=0.99, description="Pearson collinearity threshold for dropping redundant features"
    )
    pca_variance_ratio: Optional[float] = Field(
        None, ge=0.5, le=0.99, description="Cumulative explained variance ratio for PCA"
    )

    @model_validator(mode="after")
    def validate_method_parameters(self) -> "PreprocessingConfigRequest":
        method = self.feature_selection_method

        # When supervised feature selection (MI or ANOVA) is selected, k_features is required
        if method in ("mutual_info", "anova_f"):
            if self.k_features is None:
                raise ValueError(
                    f"k_features must be specified when feature_selection_method is '{method}'."
                )

        # For PCA, either k_features or pca_variance_ratio must be provided
        if method == "pca":
            if self.k_features is None and self.pca_variance_ratio is None:
                raise ValueError(
                    "PCA requires either 'k_features' (integer components) or 'pca_variance_ratio' (explained variance)."
                )

        # Correlation filtering requires correlation_threshold
        if method == "correlation":
            if self.correlation_threshold is None:
                raise ValueError("correlation_threshold must be provided when method is 'correlation'.")

        return self
