"""
backend/quantum/__init__.py
===========================
Quantum simulation, encoding, and circuit foundation package for QML Benchmark Studio.

Provides verified quantum simulator devices (default.qubit, lightning.qubit),
quantum feature encoders (AngleEncoder), circuit factories, analytical expectation
value validators, and autodiff gradient utilities.

Public API:
    - Device Management:
        create_quantum_device, DeviceConfig, get_available_devices,
        get_device_capabilities, SUPPORTED_DEVICES, DEFAULT_DEVICE
    - Quantum Feature Encoding:
        AngleEncoder, AngleEncodingConfig, apply_angle_encoding,
        build_angle_encoding_circuit, DEFAULT_ROTATION,
        DEFAULT_ANGLE_RANGE, VALID_ROTATIONS
    - Circuits & Verification:
        build_ry_rotation_circuit, build_single_qubit_rotation_circuit,
        build_two_qubit_entanglement_circuit, build_bell_state_circuit,
        build_parameterized_circuit, compute_circuit_gradient,
        finite_difference_gradient, verify_gradient_correctness,
        verify_circuit_determinism
"""

from backend.quantum.circuits import (
    build_bell_state_circuit,
    build_parameterized_circuit,
    build_ry_rotation_circuit,
    build_single_qubit_rotation_circuit,
    build_two_qubit_entanglement_circuit,
    compute_circuit_gradient,
    finite_difference_gradient,
    verify_circuit_determinism,
    verify_gradient_correctness,
)
from backend.quantum.device import (
    DEFAULT_DEVICE,
    SUPPORTED_DEVICES,
    DeviceConfig,
    create_quantum_device,
    get_available_devices,
    get_device_capabilities,
)
from backend.quantum.encoding import (
    DEFAULT_ANGLE_RANGE,
    DEFAULT_ROTATION,
    VALID_ROTATIONS,
    AngleEncoder,
    AngleEncodingConfig,
    apply_angle_encoding,
    build_angle_encoding_circuit,
    build_rz_noncommuting_diagnostic_circuit,
    build_rz_phase_diagnostic_circuit,
)
from backend.quantum.vqc import (
    DEFAULT_ENTANGLEMENT,
    DEFAULT_ROTATION_GATES,
    MAX_DEPTH,
    MIN_DEPTH,
    SUPPORTED_ROTATION_SEQUENCES,
    VALID_ENTANGLEMENTS,
    ParameterizedVQC,
    VQCConfig,
    build_vqc_circuit,
    draw_vqc_circuit,
    get_vqc_expectations,
    save_circuit_visualization,
)
from backend.quantum.vqc_classifier import (
    VQCClassifier,
    VQCClassifierConfig,
    expectation_to_binary_proba,
    softmax,
)
from backend.quantum.vqc_evaluation import (
    VQCExperimentResult,
    VQCRepeatedExperimentResult,
    calculate_vqc_parameter_count,
    compute_dataset_fingerprint,
    evaluate_vqc_experiment,
    evaluate_vqc_repeated_experiment,
    validate_matched_inputs,
)
from backend.quantum.feature_maps import (
    ZZFeatureMap,
    ZZFeatureMapConfig,
)
from backend.quantum.quantum_kernel import (
    DEFAULT_FEATURE_MAP,
    DEFAULT_INTERACTION,
    VALID_FEATURE_MAPS,
    VALID_INTERACTIONS,
    QuantumFidelityKernel,
    QuantumKernelConfig,
    build_z_feature_map,
    build_zz_feature_map,
    get_entanglement_pairs,
)
from backend.quantum.kernel_cache import (
    DEFAULT_CACHE_DIR,
    KernelMatrixCache,
    KernelResourceConfig,
    apply_training_sample_cap,
    compute_kernel_fingerprint,
    estimate_kernel_matrix_memory,
)
from backend.quantum.quantum_svm import (
    QuantumSVMClassifier,
    QuantumSVMConfig,
    QuantumSVMResult,
)
from backend.quantum.kernel_matrix import (
    DEFAULT_TRAIN_SAMPLE_CAP,
    KernelMatrixProgress,
    KernelMatrixResult,
    KernelMatrixValidationResult,
    fit_and_generate_kernel_matrices,
    generate_kernel_matrices,
    validate_kernel_matrices,
)
from backend.quantum.vqc_repeated_runs import (
    VQCRunRecord,
    VQCRepeatedRunResult,
    run_vqc_repeated,
)
from backend.quantum.vqc_trainer import (
    VQCNumericalError,
    VQCTrainer,
    VQCTrainingConfig,
    VQCTrainingError,
    VQCTrainingResult,
    binary_cross_entropy_loss,
    derive_reproducible_seeds,
    multiclass_cross_entropy_loss,
)
from backend.quantum.gradient_measurement import (
    GradientMeasurementConfig,
    GradientMeasurementResult,
    GradientStatistics,
    LayerGradientStatistics,
    measure_vqc_gradients,
    calculate_gradient_statistics,
    calculate_layer_gradient_statistics,
    validate_gradient_values,
    measure_track_a_gradients,
)
from backend.quantum.trainability_repeated_runs import (
    RepeatedInitializationConfig,
    InitializationRunResult,
    RepeatedInitializationResult,
    run_repeated_gradient_measurements,
    aggregate_gradient_measurements,
    validate_initialization_seeds,
    aggregate_per_layer_measurements,
)

__all__ = [
    # Devices
    "DeviceConfig",
    "create_quantum_device",
    "get_available_devices",
    "get_device_capabilities",
    "SUPPORTED_DEVICES",
    "DEFAULT_DEVICE",
    # Quantum Feature Encoding
    "AngleEncoder",
    "AngleEncodingConfig",
    "apply_angle_encoding",
    "build_angle_encoding_circuit",
    "build_rz_phase_diagnostic_circuit",
    "build_rz_noncommuting_diagnostic_circuit",
    "DEFAULT_ROTATION",
    "DEFAULT_ANGLE_RANGE",
    "VALID_ROTATIONS",
    # Parameterized VQC
    "VQCConfig",
    "ParameterizedVQC",
    "build_vqc_circuit",
    "get_vqc_expectations",
    "draw_vqc_circuit",
    "save_circuit_visualization",
    "MIN_DEPTH",
    "MAX_DEPTH",
    "VALID_ENTANGLEMENTS",
    "DEFAULT_ENTANGLEMENT",
    "SUPPORTED_ROTATION_SEQUENCES",
    "DEFAULT_ROTATION_GATES",
    # VQC Classifier Interface
    "VQCClassifier",
    "VQCClassifierConfig",
    "expectation_to_binary_proba",
    "softmax",
    # VQC Training Interface (Day 25 & 26)
    "VQCTrainer",
    "VQCTrainingConfig",
    "VQCTrainingResult",
    "VQCTrainingError",
    "VQCNumericalError",
    "derive_reproducible_seeds",
    "binary_cross_entropy_loss",
    "multiclass_cross_entropy_loss",
    # VQC Repeated Runs (Day 26)
    "run_vqc_repeated",
    "VQCRunRecord",
    "VQCRepeatedRunResult",
    # VQC Evaluation & Timing (Day 27)
    "VQCExperimentResult",
    "VQCRepeatedExperimentResult",
    "calculate_vqc_parameter_count",
    "compute_dataset_fingerprint",
    "evaluate_vqc_experiment",
    "evaluate_vqc_repeated_experiment",
    "validate_matched_inputs",
    # Quantum Fidelity Kernel & Feature Maps (Day 29 & 30)
    "QuantumKernelConfig",
    "QuantumFidelityKernel",
    "ZZFeatureMap",
    "ZZFeatureMapConfig",
    "build_zz_feature_map",
    "build_z_feature_map",
    "get_entanglement_pairs",
    "DEFAULT_FEATURE_MAP",
    "VALID_FEATURE_MAPS",
    "DEFAULT_INTERACTION",
    "VALID_INTERACTIONS",
    # Quantum Kernel SVM (Day 32)
    "QuantumSVMClassifier",
    "QuantumSVMConfig",
    "QuantumSVMResult",
    # Kernel Caps, Caching & Guardrails (Day 33)
    "KernelResourceConfig",
    "KernelMatrixCache",
    "estimate_kernel_matrix_memory",
    "apply_training_sample_cap",
    "compute_kernel_fingerprint",
    "DEFAULT_CACHE_DIR",
    # Kernel Matrix Generation (Day 31)
    "DEFAULT_TRAIN_SAMPLE_CAP",
    "KernelMatrixProgress",
    "KernelMatrixResult",
    "KernelMatrixValidationResult",
    "fit_and_generate_kernel_matrices",
    "generate_kernel_matrices",
    "validate_kernel_matrices",
    # Gradient Measurement (Day 37)
    "GradientMeasurementConfig",
    "GradientMeasurementResult",
    "GradientStatistics",
    "LayerGradientStatistics",
    "measure_vqc_gradients",
    "calculate_gradient_statistics",
    "calculate_layer_gradient_statistics",
    "validate_gradient_values",
    "measure_track_a_gradients",
    # Repeated Initializations (Day 38)
    "RepeatedInitializationConfig",
    "InitializationRunResult",
    "RepeatedInitializationResult",
    "run_repeated_gradient_measurements",
    "aggregate_gradient_measurements",
    "validate_initialization_seeds",
    "aggregate_per_layer_measurements",
    # Circuits & Verification
    "build_ry_rotation_circuit",
    "build_single_qubit_rotation_circuit",
    "build_two_qubit_entanglement_circuit",
    "build_bell_state_circuit",
    "build_parameterized_circuit",
    "compute_circuit_gradient",
    "finite_difference_gradient",
    "verify_gradient_correctness",
    "verify_circuit_determinism",
]
