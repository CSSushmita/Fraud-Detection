"""Unit tests for the imbalanced-classification evaluation metrics."""
import numpy as np
import pytest

from src.evaluation.metrics import evaluate_model, _metrics_at_threshold


def test_perfect_classifier_gets_perfect_scores():
    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_score = np.array([0.01, 0.02, 0.03, 0.04, 0.9, 0.95])

    result = evaluate_model("perfect", y_true, y_score)

    assert result.average_precision == pytest.approx(1.0)
    assert result.roc_auc == pytest.approx(1.0)
    assert result.at_best_f1.f1 == pytest.approx(1.0)


def test_random_classifier_scores_near_baseline_average_precision():
    rng = np.random.default_rng(0)
    n = 5000
    y_true = (rng.random(n) < 0.02).astype(int)  # ~2% positive rate
    y_score = rng.random(n)  # uninformative scores

    result = evaluate_model("random", y_true, y_score)

    # For a random/uninformative classifier, average precision should sit
    # close to the base positive rate (~0.02), not near 1.0.
    assert result.average_precision < 0.10


def test_metrics_at_threshold_counts_are_consistent():
    y_true = np.array([0, 0, 1, 1, 1])
    y_score = np.array([0.1, 0.6, 0.2, 0.7, 0.8])
    m = _metrics_at_threshold(y_true, y_score, threshold=0.5)

    # threshold 0.5 -> predicted positive: indices 1, 3, 4 (scores 0.6, 0.7, 0.8)
    # true labels there: 0, 1, 1 -> TP=2, FP=1, and the missed positive (idx 2) -> FN=1
    assert m.true_positives == 2
    assert m.false_positives == 1
    assert m.false_negatives == 1
    assert m.true_negatives == 1
    total = m.true_positives + m.false_positives + m.true_negatives + m.false_negatives
    assert total == len(y_true)


def test_precision_recall_tradeoff_direction():
    """Raising the threshold should never decrease precision-at-worst on
    average and should not increase recall, for a well-behaved score."""
    rng = np.random.default_rng(1)
    n = 2000
    y_true = (rng.random(n) < 0.05).astype(int)
    # scores correlated with the label so the trend is meaningful
    y_score = y_true * 0.6 + rng.random(n) * 0.4

    low = _metrics_at_threshold(y_true, y_score, threshold=0.2)
    high = _metrics_at_threshold(y_true, y_score, threshold=0.8)

    assert high.recall <= low.recall
