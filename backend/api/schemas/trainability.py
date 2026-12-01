"""Pydantic Schemas for Trainability & Gradient Analysis API.

Defines typed response models for Day 36-42 trainability experiments,
including qubit scaling, causal cone audits, depth & entanglement comparisons,
repeated initialization statistics, and VQC convergence histories.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class TrainabilityExperimentGroupItem(BaseModel):
    """Metadata describing a trainability experiment group."""
    group_id: str = Field(..., description="Unique identifier for experiment group")
    title: str = Field(..., description="Human-readable title")
    description: str = Field(..., description="Summary of experiment objectives")
    milestone: str = Field(..., description="Day milestone where experiment was conducted")
    trials_count: int = Field(..., description="Number of independent trials conducted")
    qubit_counts: List[int] = Field(..., description="Qubit register sizes tested")
    circuit_depths: List[int] = Field(..., description="Circuit depth layers tested")
    entanglement_types: List[str] = Field(..., description="Entanglement topologies tested")
    initialization_methods: List[str] = Field(..., description="Parameter initialization distributions")
    objective: str = Field(..., description="Loss function or cost definition")
    observable: str = Field(..., description="Quantum observable measured")
    artifact_path: str = Field(..., description="Path to primary research artifact directory")
    created_date: str = Field(..., description="Date when experiments were executed")


class TrainabilityExperimentsResponse(BaseModel):
    """Response containing all available trainability experiment groups."""
    total_groups: int = Field(..., description="Count of available experiment groups")
    total_trials: int = Field(..., description="Total trials across all groups")
    total_unique_trials: Optional[int] = Field(396, description="Total unique physical trials (390 gradient trials + 6 VQC runs)")
    groups: List[TrainabilityExperimentGroupItem] = Field(..., description="List of experiment groups")


class GradientTrialItem(BaseModel):
    """Single initialization gradient trial record."""
    experiment_id: str
    configuration_id: str
    n_qubits: int
    depth: int
    entanglement: str
    initialization_index: int
    initialization_seed: int
    n_parameters: int
    causally_active_count: Optional[int] = None
    structural_zero_count: Optional[int] = None
    structural_zero_fraction: Optional[float] = None
    gradient_l2_norm: float
    gradient_mean: Optional[float] = None
    gradient_mean_abs: float
    gradient_variance: float
    gradient_std: Optional[float] = None
    near_zero_fraction: float
    active_l2_norm: Optional[float] = None
    active_mean_abs: Optional[float] = None
    active_variance: Optional[float] = None
    active_near_zero_fraction: Optional[float] = None
    objective: Optional[str] = None
    observable: Optional[str] = None
    initialization_distribution: Optional[str] = None
    calculation_duration_s: Optional[float] = None


class GradientTrialsResponse(BaseModel):
    """Response containing filtered gradient trial records."""
    total_matching: int
    trials: List[GradientTrialItem]


class QubitScalingPerQubitData(BaseModel):
    """Per-qubit causal cone and structural dilution metrics."""
    n_qubits: int
    total_parameters: int
    causally_active_parameters: int
    structural_zero_parameters: int
    structural_zero_fraction: float
    full_gradient_metrics: Dict[str, Any]
    causally_active_metrics: Dict[str, Any]


class QubitScalingResponse(BaseModel):
    """Response containing Day 39 Qubit Scaling audit results."""
    audit_metadata: Dict[str, Any]
    per_qubit_comparison: Dict[str, QubitScalingPerQubitData]
    aggregate_statistics: Optional[Dict[str, Any]] = None


class DepthEntanglementMatchedItem(BaseModel):
    """Matched-parameter comparison for a specific depth."""
    depth: int
    total_parameters: int
    linear_active_count: int
    circular_active_count: int
    common_active_count: int
    linear_matched_metrics: Optional[Dict[str, Any]] = None
    circular_matched_metrics: Optional[Dict[str, Any]] = None
    variance_ratio_linear_to_circular: Optional[float] = None
    note: Optional[str] = None


class DepthEntanglementResponse(BaseModel):
    """Response containing Day 40 Depth & Entanglement audit results."""
    audit_metadata: Dict[str, Any]
    matched_comparisons_by_depth: Dict[str, DepthEntanglementMatchedItem]
    configurations: Dict[str, Any]


class ConfigInitializationStats(BaseModel):
    """Aggregated initialization distribution for a specific configuration."""
    config_id: str
    n_qubits: int
    depth: int
    entanglement: str
    n_trials: int
    l2_norm_values: List[float]
    variance_values: List[float]
    active_variance_values: List[float]
    mean_abs_values: List[float]
    mean_l2_norm: float
    std_l2_norm: float
    mean_variance: float
    std_variance: float
    mean_active_variance: Optional[float] = None
    std_active_variance: Optional[float] = None


class InitializationAnalysisResponse(BaseModel):
    """Response containing repeated initialization distributions across configurations."""
    total_configurations: int
    total_initializations: int
    configurations: List[ConfigInitializationStats]


class VQCEpochLossRun(BaseModel):
    """Single VQC training convergence history."""
    run_id: str
    dataset_name: str
    seed: int
    n_qubits: int
    circuit_depth: int
    entanglement: str
    optimizer: str
    learning_rate: float
    epochs: int
    batch_size: int
    train_loss_history: List[float]
    val_loss_history: List[float]
    best_epoch: Optional[int] = None
    converged: Optional[bool] = None
    training_duration_s: Optional[float] = None
    final_train_loss: Optional[float] = None
    final_val_loss: Optional[float] = None


class VQCConvergenceResponse(BaseModel):
    """Response containing VQC loss convergence runs across datasets."""
    total_runs: int
    datasets: List[str]
    runs: List[VQCEpochLossRun]
