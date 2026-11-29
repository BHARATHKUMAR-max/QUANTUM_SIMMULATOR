"""Pydantic Schemas for Quantum Machine Learning Configurations.

Enforces strict server-side scientific and computational constraints on VQC
and Quantum Kernel SVM parameters, including qubit bounds (2 to 10 qubits),
circuit depth (1 to 4 layers), supported topologies, and simulator devices.
"""

from __future__ import annotations

import re
from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator, model_validator

QuantumModelType = Literal["vqc", "qksvm"]
EntanglementType = Literal["linear", "circular"]
QuantumOptimizerType = Literal["adam", "cobyla"]
EncodingType = Literal["angle", "zz"]


class QuantumConfigRequest(BaseModel):
    """Configuration schema for quantum circuit architectures and training routines.

    Enforces server-side guardrails: 2 <= n_qubits <= 10, 1 <= depth <= 4.
    """
    model_id: QuantumModelType = Field(
        "vqc", description="Quantum model family: 'vqc' (Variational Quantum Classifier) or 'qksvm' (Quantum Kernel SVM)"
    )
    enabled: bool = Field(True, description="Whether this model is scheduled for execution")
    n_qubits: int = Field(
        4,
        description="Number of simulated qubits (strictly bounded between 2 and 10)",
    )
    circuit_depth: int = Field(
        2,
        description="Variational layer repetitions (strictly bounded between 1 and 4)",
    )
    entanglement: EntanglementType = Field(
        "linear", description="CNOT entangling topology: 'linear' or 'circular'"
    )
    rotation_gates: str = Field(
        "RX+RY+RZ", description="Single-qubit rotation gates sequence (e.g. 'RX+RY+RZ', 'RY', 'RX+RZ')"
    )
    feature_encoding: EncodingType = Field(
        "angle", description="Quantum feature map: 'angle' (Angle Encoding) or 'zz' (ZZ Feature Map)"
    )
    optimizer: QuantumOptimizerType = Field(
        "adam", description="Classical optimizer for VQC: 'adam' or 'cobyla'"
    )
    learning_rate: float = Field(
        0.01,
        gt=0.0,
        le=1.0,
        description="Learning rate for gradient-based VQC optimization",
    )
    epochs: int = Field(
        50,
        ge=1,
        le=200,
        description="Maximum training epochs for VQC",
    )
    batch_size: int = Field(
        16,
        ge=1,
        le=128,
        description="Minibatch size for VQC gradient updates",
    )
    random_seed: Optional[int] = Field(
        42,
        ge=0,
        description="Deterministic random seed for circuit initialization",
    )
    device_name: str = Field(
        "default.qubit",
        description="PennyLane simulation backend device ('default.qubit' or 'lightning.qubit')",
    )
    regularization_c: float = Field(
        1.0,
        gt=0.0,
        le=100.0,
        description="Regularization parameter C for Quantum Kernel SVM",
    )

    # -----------------------------------------------------------------------
    # Critical Server-Side Validators
    # -----------------------------------------------------------------------

    @field_validator("n_qubits")
    @classmethod
    def validate_qubits_bounds(cls, v: int) -> int:
        """Enforce strict 2-10 qubit constraint on the backend."""
        if v < 2 or v > 10:
            raise ValueError(
                f"n_qubits must be between 2 and 10 (got {v}). "
                "Simulations with 1 qubit are degenerate, and >10 qubits are restricted "
                "due to classical statevector memory limits (2^n)."
            )
        return v

    @field_validator("circuit_depth")
    @classmethod
    def validate_depth_bounds(cls, v: int) -> int:
        """Enforce 1-4 depth layers on the backend."""
        if v < 1 or v > 4:
            raise ValueError(
                f"circuit_depth must be between 1 and 4 (got {v}). "
                "Depths >4 suffer from barren plateau gradient decay in unmitigated circuits."
            )
        return v

    @field_validator("device_name")
    @classmethod
    def validate_device_name(cls, v: str) -> str:
        """Enforce supported PennyLane devices."""
        allowed = ("default.qubit", "lightning.qubit")
        if v not in allowed:
            raise ValueError(
                f"Unsupported quantum device '{v}'. Supported devices are: {allowed}."
            )
        return v

    @field_validator("rotation_gates")
    @classmethod
    def validate_rotation_gates(cls, v: str) -> str:
        """Verify that single-qubit rotation string contains valid Pauli axes."""
        if not v or not v.strip():
            raise ValueError("rotation_gates cannot be empty.")
        # Normalize delimiters (split by '+', ',', or spaces)
        parts = re.split(r"[+,\s]+", v.strip().upper())
        valid_gates = {"RX", "RY", "RZ"}
        for p in parts:
            if p not in valid_gates:
                raise ValueError(
                    f"Unsupported rotation gate '{p}' in '{v}'. Allowed gates are: {sorted(list(valid_gates))}."
                )
        return v

    @model_validator(mode="after")
    def validate_model_specific_settings(self) -> "QuantumConfigRequest":
        """Cross-validate settings based on quantum model family."""
        if self.model_id == "qksvm":
            if self.regularization_c <= 0:
                raise ValueError("regularization_c must be strictly positive for Quantum Kernel SVM.")
        elif self.model_id == "vqc":
            if self.learning_rate <= 0:
                raise ValueError("learning_rate must be strictly positive for VQC training.")
        return self
