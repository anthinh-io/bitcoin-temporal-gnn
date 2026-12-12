"""Metrics over scored test snapshots, [(scores, labels)]; independent of the model."""

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def pool_scored(scored):
    """Scores and labels of every test Edge, all test snapshots concatenated."""
    scores = np.concatenate([scores for scores, _ in scored])
    labels = np.concatenate([labels for _, labels in scored])
    return scores, labels


def auc_metrics(scored):
    """ROC-AUC of each test snapshot, their mean, and the AUC pooled over every test Edge."""
    per_snapshot = [float(roc_auc_score(labels, scores)) for scores, labels in scored]
    all_scores, all_labels = pool_scored(scored)
    return {
        "auc_per_snapshot": per_snapshot,
        "auc_mean": float(np.mean(per_snapshot)),
        "auc_pooled": float(roc_auc_score(all_labels, all_scores)),
    }


def fpr_at_recall(scores, labels):
    """RQ2: FPR at the first ROC point whose TPR reaches 0.8, without interpolation.

    Threshold rule of the research design (issue #1, §6). The ROC has one point per distinct
    score, from the highest down; tied scores enter together.
    """
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    return float(fpr[np.argmax(tpr >= 0.8)])
