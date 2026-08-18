"""Plotting helpers for the demo notebook."""
from __future__ import annotations

from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve

from src.evaluation.metrics import ModelEvaluation


def plot_pr_curves(y_true: np.ndarray, scores_by_model: Dict[str, np.ndarray], ax=None):
    ax = ax or plt.gca()
    for name, scores in scores_by_model.items():
        precision, recall, _ = precision_recall_curve(y_true, scores)
        ax.plot(recall, precision, label=name, linewidth=2)
    baseline = float(np.mean(y_true))
    ax.axhline(baseline, color="gray", linestyle="--", linewidth=1, label=f"random baseline ({baseline:.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curves (test set)")
    ax.legend()
    return ax


def plot_model_comparison_bar(evaluations: List[ModelEvaluation], ax=None):
    ax = ax or plt.gca()
    names = [e.name for e in evaluations]
    ap = [e.average_precision for e in evaluations]
    roc = [e.roc_auc for e in evaluations]

    x = np.arange(len(names))
    width = 0.35
    ax.bar(x - width / 2, ap, width, label="Average Precision (PR-AUC)")
    ax.bar(x + width / 2, roc, width, label="ROC-AUC")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.05)
    ax.set_title("Model comparison on held-out test set")
    ax.legend()
    return ax


def plot_confusion_matrix(evaluation: ModelEvaluation, ax=None):
    ax = ax or plt.gca()
    m = evaluation.at_best_f1
    matrix = np.array([[m.true_negatives, m.false_positives], [m.false_negatives, m.true_positives]])
    im = ax.imshow(matrix, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{matrix[i, j]:,}", ha="center", va="center", fontsize=12)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Predicted: genuine", "Predicted: fraud"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Actual: genuine", "Actual: fraud"])
    ax.set_title(f"{evaluation.name} @ threshold={m.threshold:.3f}")
    return ax
