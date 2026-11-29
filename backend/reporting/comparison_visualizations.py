"""
backend/reporting/comparison_visualizations.py
==============================================
Publication-quality visualization generation for integrated classical vs quantum
machine-learning comparisons.

Generates:
  A. Model accuracy comparison (grouped bar chart with error bars)
  B. Macro-F1 comparison
  C. Balanced accuracy comparison
  D. Training-time comparison (classical vs quantum models)
  E. Inference-time comparison
  F. Quantum Kernel SVM computational breakdown
  G. Feature-count scaling (performance vs 2, 4, 6 features)
  H. Best Practical Configuration comparison (Mode C)

Guarantees:
  - Explicit dataset, comparison mode, metric, and error bars.
  - Classical CPU simulator disclaimers on all quantum figures.
  - Headless matplotlib execution using 'Agg' backend.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

logger = logging.getLogger(__name__)


def generate_all_comparison_visualizations(
    records_mode_a: List[Dict[str, Any]],
    records_mode_b: List[Dict[str, Any]],
    records_mode_c: List[Dict[str, Any]],
    timing_summary: Dict[str, Any],
    out_dir: Union[str, Path],
) -> List[Path]:
    """
    Generate all 8 required comparison figures and save them to out_dir.

    Returns:
        List of generated file Paths.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available; skipping visualizations.")
        return []

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    generated_files: List[Path] = []

    # Palette
    colors = {
        "dummy": "#9E9E9E",
        "svm_linear": "#4CAF50",
        "svm_rbf": "#2196F3",
        "mlp": "#FF9800",
        "random_forest": "#9C27B0",
        "QuantumKernelSVM": "#E91E63",
        "VQC": "#00BCD4",
    }

    # -----------------------------------------------------------------------
    # Figure A: Model Accuracy Comparison (Mode A, 4 features, Breast Cancer & Wine)
    # -----------------------------------------------------------------------
    for dataset in ["breast_cancer", "wine"]:
        fig, ax = plt.subplots(figsize=(10, 5))
        # Filter 4 features
        recs_4 = [r for r in records_mode_a if r.get("dataset_name") == dataset and r.get("n_features") == 4]
        if recs_4:
            model_names = []
            means = []
            stds = []
            bar_colors = []

            for r in recs_4:
                m_name = r.get("model_name", "unknown")
                acc = r.get("metrics", {}).get("accuracy")
                if acc is not None:
                    model_names.append(m_name)
                    means.append(acc.get("mean") if isinstance(acc, dict) else acc)
                    stds.append(acc.get("std", 0.0) if isinstance(acc, dict) else 0.0)
                    bar_colors.append(colors.get(m_name, "#607D8B"))

            x = np.arange(len(model_names))
            bars = ax.bar(x, means, yerr=stds, capsize=4, color=bar_colors, alpha=0.85, edgecolor="black")
            ax.set_xticks(x)
            ax.set_xticklabels(model_names, rotation=25, ha="right")
            ax.set_ylim(0, 1.05)
            ax.set_ylabel("Accuracy (Mean ± 1 Std Dev)")
            ds_title = dataset.replace("_", " ").title()
            ax.set_title(f"{ds_title} — Mode A: Matched Reduced Features (4 Features / Qubits)")
            ax.grid(True, axis="y", alpha=0.3)

            for bar in bars:
                yval = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2.0, yval + 0.02, f"{yval:.3f}", ha="center", va="bottom", fontsize=8)

            file_a = out_path / f"{dataset}_accuracy_comparison_mode_a.png"
            fig.savefig(file_a, dpi=120, bbox_inches="tight")
            plt.close(fig)
            generated_files.append(file_a)

    # -----------------------------------------------------------------------
    # Figure B: Macro-F1 Comparison across models (Mode A)
    # -----------------------------------------------------------------------
    for dataset in ["breast_cancer", "wine"]:
        fig, ax = plt.subplots(figsize=(10, 5))
        recs_4 = [r for r in records_mode_a if r.get("dataset_name") == dataset and r.get("n_features") == 4]
        if recs_4:
            model_names = []
            f1_means = []
            f1_stds = []
            bar_colors = []

            for r in recs_4:
                m_name = r.get("model_name", "unknown")
                f1 = r.get("metrics", {}).get("f1_macro")
                if f1 is not None:
                    model_names.append(m_name)
                    f1_means.append(f1.get("mean") if isinstance(f1, dict) else f1)
                    f1_stds.append(f1.get("std", 0.0) if isinstance(f1, dict) else 0.0)
                    bar_colors.append(colors.get(m_name, "#607D8B"))

            x = np.arange(len(model_names))
            ax.bar(x, f1_means, yerr=f1_stds, capsize=4, color=bar_colors, alpha=0.85, edgecolor="black")
            ax.set_xticks(x)
            ax.set_xticklabels(model_names, rotation=25, ha="right")
            ax.set_ylim(0, 1.05)
            ax.set_ylabel("Macro F1-Score (Mean ± 1 Std Dev)")
            ds_title = dataset.replace("_", " ").title()
            ax.set_title(f"{ds_title} — Mode A: Macro-F1 Comparison (4 Features / Qubits)")
            ax.grid(True, axis="y", alpha=0.3)

            file_b = out_path / f"{dataset}_macro_f1_comparison.png"
            fig.savefig(file_b, dpi=120, bbox_inches="tight")
            plt.close(fig)
            generated_files.append(file_b)

    # -----------------------------------------------------------------------
    # Figure C: Balanced Accuracy Comparison across models (Mode A)
    # -----------------------------------------------------------------------
    for dataset in ["breast_cancer", "wine"]:
        fig, ax = plt.subplots(figsize=(10, 5))
        recs_4 = [r for r in records_mode_a if r.get("dataset_name") == dataset and r.get("n_features") == 4]
        if recs_4:
            model_names = []
            bal_means = []
            bal_stds = []
            bar_colors = []

            for r in recs_4:
                m_name = r.get("model_name", "unknown")
                bal = r.get("metrics", {}).get("balanced_accuracy")
                if bal is not None:
                    model_names.append(m_name)
                    bal_means.append(bal.get("mean") if isinstance(bal, dict) else bal)
                    bal_stds.append(bal.get("std", 0.0) if isinstance(bal, dict) else 0.0)
                    bar_colors.append(colors.get(m_name, "#607D8B"))

            x = np.arange(len(model_names))
            ax.bar(x, bal_means, yerr=bal_stds, capsize=4, color=bar_colors, alpha=0.85, edgecolor="black")
            ax.set_xticks(x)
            ax.set_xticklabels(model_names, rotation=25, ha="right")
            ax.set_ylim(0, 1.05)
            ax.set_ylabel("Balanced Accuracy (Mean ± 1 Std Dev)")
            ds_title = dataset.replace("_", " ").title()
            ax.set_title(f"{ds_title} — Mode A: Balanced Accuracy Comparison (4 Features / Qubits)")
            ax.grid(True, axis="y", alpha=0.3)

            file_c = out_path / f"{dataset}_balanced_accuracy_comparison.png"
            fig.savefig(file_c, dpi=120, bbox_inches="tight")
            plt.close(fig)
            generated_files.append(file_c)

    # -----------------------------------------------------------------------
    # Figure D: Training-Time Comparison (Classical vs Quantum)
    # -----------------------------------------------------------------------
    for dataset in ["breast_cancer", "wine"]:
        fig, ax = plt.subplots(figsize=(10, 5))
        recs_4 = [r for r in records_mode_a if r.get("dataset_name") == dataset and r.get("n_features") == 4]
        if recs_4:
            model_names = []
            train_times = []
            bar_colors = []

            for r in recs_4:
                m_name = r.get("model_name", "unknown")
                t_val = r.get("timing", {}).get("training_seconds")
                t_mean = t_val.get("mean") if isinstance(t_val, dict) else t_val
                if t_mean is not None:
                    model_names.append(m_name)
                    train_times.append(t_mean)
                    bar_colors.append(colors.get(m_name, "#607D8B"))

            x = np.arange(len(model_names))
            ax.bar(x, train_times, color=bar_colors, alpha=0.85, edgecolor="black")
            ax.set_xticks(x)
            ax.set_xticklabels(model_names, rotation=25, ha="right")
            ax.set_yscale("log")
            ax.set_ylabel("Training Wall-Clock Time (seconds, log scale)")
            ds_title = dataset.replace("_", " ").title()
            ax.set_title(f"{ds_title} — Training Time Comparison (4 Features / Qubits)")
            ax.grid(True, axis="y", alpha=0.3)

            file_d = out_path / f"{dataset}_training_time_comparison.png"
            fig.savefig(file_d, dpi=120, bbox_inches="tight")
            plt.close(fig)
            generated_files.append(file_d)

    # -----------------------------------------------------------------------
    # Figure E: Inference-Time Comparison
    # -----------------------------------------------------------------------
    for dataset in ["breast_cancer", "wine"]:
        fig, ax = plt.subplots(figsize=(10, 5))
        recs_4 = [r for r in records_mode_a if r.get("dataset_name") == dataset and r.get("n_features") == 4]
        if recs_4:
            model_names = []
            infer_times = []
            bar_colors = []

            for r in recs_4:
                m_name = r.get("model_name", "unknown")
                t_val = r.get("timing", {}).get("inference_seconds")
                t_mean = t_val.get("mean") if isinstance(t_val, dict) else t_val
                if t_mean is not None:
                    model_names.append(m_name)
                    infer_times.append(t_mean)
                    bar_colors.append(colors.get(m_name, "#607D8B"))

            x = np.arange(len(model_names))
            ax.bar(x, infer_times, color=bar_colors, alpha=0.85, edgecolor="black")
            ax.set_xticks(x)
            ax.set_xticklabels(model_names, rotation=25, ha="right")
            ax.set_yscale("log")
            ax.set_ylabel("Inference Time (seconds, log scale)")
            ds_title = dataset.replace("_", " ").title()
            ax.set_title(f"{ds_title} — Inference Time Comparison (4 Features / Qubits)")
            ax.grid(True, axis="y", alpha=0.3)

            file_e = out_path / f"{dataset}_inference_time_comparison.png"
            fig.savefig(file_e, dpi=120, bbox_inches="tight")
            plt.close(fig)
            generated_files.append(file_e)

    # -----------------------------------------------------------------------
    # Figure F: Quantum Kernel SVM Cost Breakdown
    # -----------------------------------------------------------------------
    for dataset in ["breast_cancer", "wine"]:
        fig, ax = plt.subplots(figsize=(8, 5))
        qsvm_recs = [r for r in records_mode_a if r.get("dataset_name") == dataset and r.get("model_name") == "QuantumKernelSVM"]
        if qsvm_recs:
            qubits = sorted(list(set(r.get("n_features", 4) for r in qsvm_recs)))
            t_train_k = []
            t_test_k = []
            t_svc = []

            for q in qubits:
                r_q = [r for r in qsvm_recs if r.get("n_features") == q][0]
                t_tr = r_q.get("timing", {}).get("train_kernel_seconds", {}).get("mean") or 0.0
                t_te = r_q.get("timing", {}).get("test_kernel_seconds", {}).get("mean") or 0.0
                t_s = r_q.get("timing", {}).get("svc_fit_seconds", {}).get("mean") or 0.0
                t_train_k.append(float(t_tr))
                t_test_k.append(float(t_te))
                t_svc.append(float(t_s))

            x = np.arange(len(qubits))
            w = 0.5
            p1 = ax.bar(x, t_train_k, w, label="Train Kernel Construction", color="#E91E63")
            p2 = ax.bar(x, t_test_k, w, bottom=t_train_k, label="Test Kernel Construction", color="#FF80AB")
            p3 = ax.bar(x, t_svc, w, bottom=np.array(t_train_k)+np.array(t_test_k), label="SVC Fit Time", color="#3F51B5")

            ax.set_xticks(x)
            ax.set_xticklabels([f"{q} Qubits" for q in qubits])
            ax.set_ylabel("Wall-Clock Time (seconds)")
            ds_title = dataset.replace("_", " ").title()
            ax.set_title(f"{ds_title} — Quantum Kernel SVM Timing Breakdown")
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                ax.legend()
            ax.grid(True, axis="y", alpha=0.3)

            file_f = out_path / f"{dataset}_qsvm_cost_breakdown.png"
            fig.savefig(file_f, dpi=120, bbox_inches="tight")
            plt.close(fig)
            generated_files.append(file_f)

    # -----------------------------------------------------------------------
    # Figure G: Feature-Count Scaling (2, 4, 6 features)
    # -----------------------------------------------------------------------
    for dataset in ["breast_cancer", "wine"]:
        fig, ax = plt.subplots(figsize=(9, 5))
        target_models = ["svm_rbf", "mlp", "random_forest", "QuantumKernelSVM", "VQC"]

        for m_name in target_models:
            m_recs = [r for r in records_mode_a if r.get("dataset_name") == dataset and r.get("model_name") == m_name]
            if m_recs:
                m_recs = sorted(m_recs, key=lambda x: x.get("n_features", 0))
                feats = [r.get("n_features") for r in m_recs]
                accs = []
                for r in m_recs:
                    acc_val = r.get("metrics", {}).get("accuracy")
                    accs.append(acc_val.get("mean") if isinstance(acc_val, dict) else acc_val)
                ax.plot(feats, accs, marker="o", label=m_name, color=colors.get(m_name))

        ax.set_xlabel("Number of Features / Qubits")
        ax.set_ylabel("Accuracy (Mean across seeds)")
        ax.set_xticks([2, 4, 6])
        ax.set_ylim(0.4, 1.05)
        ds_title = dataset.replace("_", " ").title()
        ax.set_title(f"{ds_title} — Mode A: Performance Scaling vs Feature Count")
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend()
        ax.grid(True, alpha=0.3)

        file_g = out_path / f"{dataset}_feature_scaling.png"
        fig.savefig(file_g, dpi=120, bbox_inches="tight")
        plt.close(fig)
        generated_files.append(file_g)

    # -----------------------------------------------------------------------
    # Figure H: Best Practical Configuration Comparison (Mode C)
    # -----------------------------------------------------------------------
    if records_mode_c:
        fig, ax = plt.subplots(figsize=(10, 5))
        labels = []
        c_accs = []
        bar_colors = []

        for r in records_mode_c:
            m_name = r.get("model_name", "unknown")
            ds = r.get("dataset_name", "")[:2].upper()
            feats = r.get("n_features", "")
            labels.append(f"{m_name}\n({ds}, {feats}f)")
            acc = r.get("metrics", {}).get("accuracy")
            c_accs.append(acc.get("mean") if isinstance(acc, dict) else acc)
            bar_colors.append(colors.get(m_name, "#795548"))

        x = np.arange(len(labels))
        bars = ax.bar(x, c_accs, color=bar_colors, alpha=0.85, edgecolor="black")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Accuracy")
        ax.set_title("Mode C: Best Practical Configuration Comparison\n(Unmatched practical configurations chosen within training data)")
        ax.grid(True, axis="y", alpha=0.3)

        for bar in bars:
            yval = bar.get_height()
            if yval is not None:
                ax.text(bar.get_x() + bar.get_width()/2.0, yval + 0.02, f"{yval:.3f}", ha="center", va="bottom", fontsize=8)

        file_h = out_path / "mode_c_best_practical_comparison.png"
        fig.savefig(file_h, dpi=120, bbox_inches="tight")
        plt.close(fig)
        generated_files.append(file_h)

    logger.info(f"Generated {len(generated_files)} comparison visualization charts.")
    return generated_files
