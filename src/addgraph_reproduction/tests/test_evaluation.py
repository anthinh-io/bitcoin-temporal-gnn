import numpy as np
import pytest
from addgraph_reproduction.evaluation import auc_metrics, fpr_at_recall


def test_auc_per_snapshot_mean_and_pooled():
    """Hand-computed; the pooled AUC differs from the mean of the snapshots."""
    metrics = auc_metrics(
        [
            (np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])),
            (np.array([0.6, 0.2, 0.7]), np.array([1, 0, 0])),
        ]
    )
    assert metrics["auc_per_snapshot"] == pytest.approx([0.75, 0.5])
    assert metrics["auc_mean"] == pytest.approx(0.625)
    assert metrics["auc_pooled"] == pytest.approx(0.75)


def test_fpr_at_recall_counts_label_0_above_the_threshold():
    """Recall 0.8 is reached at the 4th of 5 label-1 scores; 3 of 5 label-0 scores are above it."""
    scores = np.array([0.9, 0.85, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
    assert fpr_at_recall(scores, np.array([1, 0] * 5)) == 0.6


def test_fpr_at_recall_takes_tied_scores_together():
    """The tie at 0.5 jumps the ROC from (0, 0.4) to (0.4, 1.0); interpolating would give 0.267."""
    scores = np.array([0.9, 0.8, 0.5, 0.5, 0.5, 0.5, 0.5, 0.2, 0.1, 0.05])
    assert fpr_at_recall(scores, np.array([1] * 5 + [0] * 5)) == 0.4


def test_fpr_at_recall_is_0_for_a_perfect_ranking():
    assert fpr_at_recall(np.array([0.9, 0.8, 0.2, 0.1]), np.array([1, 1, 0, 0])) == 0.0
