"""
Evaluation for imbalanced binary classification.

Plain accuracy is close to meaningless here: with fraud at ~0.17% of
transactions, a model that always predicts "not fraud" scores 99.8% accuracy
while catching zero fraud. So this module centers on metrics that are
meaningful under heavy class imbalance:

  - Average precision (area under the precision-recall curve): the primary
    metric for ranking models here, since it summarizes performance across
    all thresholds without being dominated by the huge number of true
    negatives the way ROC-AUC can be.
  - ROC-AUC: reported alongside for comparability with other work, with the
    caveat above.
  - Precision/recall/F1 at a *chosen* operating threshold, plus a small
    sweep to show the precision-recall tradeoff explicitly -- in a real
    deployment this threshold is a business decision (cost of a missed fraud
    vs. cost of a false alarm blocking a genuine customer), not just
    "whichever number looks best."
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class ThresholdMetrics:
    threshold: float
    precision: float
    recall: float
    f1: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int


@dataclass
class ModelEvaluation:
    name: str
    average_precision: float
    roc_auc: float
    best_f1_threshold: float
    at_best_f1: ThresholdMetrics
    threshold_sweep: List[ThresholdMetrics]


def _metrics_at_threshold(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> ThresholdMetrics:
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    return ThresholdMetrics(
        threshold=threshold,
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        true_positives=int(tp),
        false_positives=int(fp),
        true_negatives=int(tn),
        false_negatives=int(fn),
    )


def evaluate_model(name: str, y_true: np.ndarray, y_score: np.ndarray) -> ModelEvaluation:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    avg_precision = float(average_precision_score(y_true, y_score))
    roc_auc = float(roc_auc_score(y_true, y_score))

    precisions, recalls, thresholds = precision_recall_curve(y_true, y_score)
    # precision_recall_curve returns one more precision/recall point than
    # thresholds; align them and skip the last (threshold=inf) point.
    f1s = np.where(
        (precisions[:-1] + recalls[:-1]) > 0,
        2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1] + 1e-12),
        0.0,
    )
    best_idx = int(np.argmax(f1s)) if len(f1s) else 0
    best_threshold = float(thresholds[best_idx]) if len(thresholds) else 0.5

    sweep_thresholds = np.unique(
        np.concatenate([np.linspace(0.1, 0.9, 9), [best_threshold]])
    )
    sweep = [_metrics_at_threshold(y_true, y_score, t) for t in sweep_thresholds]

    return ModelEvaluation(
        name=name,
        average_precision=avg_precision,
        roc_auc=roc_auc,
        best_f1_threshold=best_threshold,
        at_best_f1=_metrics_at_threshold(y_true, y_score, best_threshold),
        threshold_sweep=sweep,
    )
