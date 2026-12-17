"""Diagnosis of the test AUC below 0.5, with and without the Injected anomalies in the GCN input."""

import copy
from typing import NamedTuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from bitcointgnn.config import set_seed
from bitcointgnn.data import DATA_DIR, Stream, load_stream
from bitcointgnn.experiments import deterministic_algorithms
from bitcointgnn.models.addgraph import AddGraph, advance_window, snapshot_edge_index
from bitcointgnn.training import (
    EdgeHistory,
    make_optimizer,
    negative_samples,
    score_snapshot,
    train_epoch,
)


def history_degree(history):
    """Distinct neighbours of each node in the cumulative graph of an EdgeHistory."""
    pairs = np.array(sorted(history.edges), dtype=np.int64).reshape(-1, 2)
    return np.bincount(pairs.ravel(), minlength=len(history.seen))


def unseen_endpoint_count(pairs, seen):
    """Baseline anomaly score: how many endpoints of each pair (k, 2) are not marked in `seen`."""
    return (~seen[pairs]).sum(axis=1)


def endpoint_profile(pairs, seen, degree):
    """Share of the endpoints of pairs (k, 2) not marked in `seen`, and their mean `degree`."""
    return {
        "unseen_fraction": float((~seen[pairs]).mean()),
        "mean_degree": float(degree[pairs].mean()),
    }


def mean_or_nan(values):
    """Mean of `values`, NaN when there are none."""
    return float(np.mean(values)) if len(values) else float("nan")


def auc_second_above_first(first, second):
    """ROC-AUC of telling `second` (label 1) from `first` (label 0) by score."""
    labels = np.concatenate([np.zeros(len(first)), np.ones(len(second))])
    return float(roc_auc_score(labels, np.concatenate([first, second])))


class TrainedState(NamedTuple):
    """Model, stream, window and EdgeHistory after the train epochs of one config.

    train_loss: mean loss per train snapshot in the last epoch.
    """

    model: AddGraph
    stream: Stream
    window: list
    history: EdgeHistory
    train_loss: float


@deterministic_algorithms()
def trained_state(config, device=None, data_dir=DATA_DIR):
    """Train `config.epochs` epochs with the seeding and RNG order of run_experiment.

    The window and EdgeHistory are those its test phase at epoch `config.epochs` starts from.
    Deterministic as in run_experiment, so on a GPU the same config and seed give the same state.
    """
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    stream = load_stream(config.dataset, config.p, config.seed, data_dir)
    set_seed(config.seed)
    model = AddGraph(stream.n_nodes, config).to(device)
    optimizer = make_optimizer(model, config)
    train_rng = np.random.default_rng(config.seed)
    for _ in range(config.epochs):
        window, history, losses = train_epoch(model, optimizer, stream, config, train_rng)
    return TrainedState(model, stream, window, history, float(np.mean(losses)))


def frozen_test_snapshot(model, window, edges, labels, history, rng, train_mode=False):
    """Scores of one test snapshot under a frozen model; `history` gets its Edges.

    Eval mode unless `train_mode` (dropout on).
    Scores the Edges, one Negative sample per Edge (drawn as test_phase draws them), and the
    Edges again under H^t built from the real Edges only. Returns H^t of the full snapshot and
    the arrays of the snapshot.
    """
    device = model.h0.device
    history.add(edges)
    negatives = negative_samples(edges, history, rng)
    model.train(train_mode)
    with torch.no_grad():
        h, scores, negative_scores = score_snapshot(model, window, edges, negatives)
        real_only = snapshot_edge_index(edges[labels == 0], model.n_nodes, device)
        h_real_only = model(window, real_only)
        scores_real_only = model.score(h_real_only, torch.as_tensor(edges.copy(), device=device))
    norms = h.norm(dim=1).cpu().numpy()
    endpoints = np.unique(edges)
    return h, {
        "edges": edges,
        "labels": labels,
        "negatives": negatives,
        "scores": scores.cpu().numpy(),
        "negative_scores": negative_scores.cpu().numpy(),
        "scores_real_only": scores_real_only.cpu().numpy(),
        "endpoints": endpoints,
        "endpoint_norms": norms[endpoints],
        "node_norms": norms,
    }


def summarize_test_snapshots(frames, train_seen, train_degree):
    """Measurements over the pooled Edges of the snapshots in `frames`.

    Groups: "real" (label 0), "anomaly" (label 1, Injected anomaly), "negative" (the Negative
    samples of the real Edges). "Seen" and "degree" (distinct neighbours) refer to the cumulative
    train graph. ||h|| is taken from H^t of each full snapshot.
    """
    pooled = {key: np.concatenate([frame[key] for frame in frames]) for key in frames[0]}
    labels = pooled["labels"]
    is_real = labels == 0
    pairs = {
        "real": pooled["edges"][is_real],
        "anomaly": pooled["edges"][~is_real],
        "negative": pooled["negatives"][is_real],
    }
    group_scores = {
        "real": pooled["scores"][is_real],
        "anomaly": pooled["scores"][~is_real],
        "negative": pooled["negative_scores"][is_real],
    }
    endpoint_seen = train_seen[pooled["endpoints"]]
    node_seen = np.tile(train_seen, len(frames))
    return {
        "snapshots": len(frames),
        "groups": {
            group: {
                "count": len(pairs[group]),
                "mean_score": mean_or_nan(group_scores[group]),
                **endpoint_profile(pairs[group], train_seen, train_degree),
            }
            for group in pairs
        },
        "auc_anomaly_vs_real": float(roc_auc_score(labels, pooled["scores"])),
        "auc_negative_vs_real": auc_second_above_first(
            group_scores["real"], group_scores["negative"]
        ),
        "auc_anomaly_vs_real_without_anomalies_in_gcn": float(
            roc_auc_score(labels, pooled["scores_real_only"])
        ),
        "auc_unseen_endpoint_baseline": float(
            roc_auc_score(labels, unseen_endpoint_count(pooled["edges"], train_seen))
        ),
        "mean_h_norm": {
            "snapshot_endpoints_seen": mean_or_nan(pooled["endpoint_norms"][endpoint_seen]),
            "snapshot_endpoints_unseen": mean_or_nan(pooled["endpoint_norms"][~endpoint_seen]),
            "all_nodes_seen": mean_or_nan(pooled["node_norms"][node_seen]),
            "all_nodes_unseen": mean_or_nan(pooled["node_norms"][~node_seen]),
        },
    }


@deterministic_algorithms()
def diagnose_test_snapshots(state, config, n_snapshots=None, train_mode=False):
    """Diagnosis on the first `n_snapshots` test snapshots (None: all), model frozen.

    No test-phase step is taken; the window advances with H^t of each full snapshot. Eval mode
    unless `train_mode` (dropout on, inside a fork of the torch RNG). Returns the pooled
    measurements and the AUC of Injected anomaly vs real Edge in each snapshot. The rescoring
    without Injected anomalies drops only those of the scored snapshot: H^t of earlier snapshots,
    in the window, was built with theirs. Deterministic, so a GPU repeats the same numbers.
    """
    device = state.model.h0.device
    cuda_devices = [torch.cuda.current_device()] if device.type == "cuda" else []
    history = copy.deepcopy(state.history)
    train_seen = history.seen.copy()
    train_degree = history_degree(history)
    rng = np.random.default_rng([config.seed, config.epochs])
    window = state.window
    frames = []
    with torch.random.fork_rng(devices=cuda_devices):
        for edges, labels in state.stream.test_snapshots[:n_snapshots]:
            labels = np.asarray(labels).astype(int)
            h, frame = frozen_test_snapshot(
                state.model, window, edges, labels, history, rng, train_mode
            )
            frames.append(frame)
            window = advance_window(window, h)
    state.model.eval()
    per_snapshot = [float(roc_auc_score(f["labels"], f["scores"])) for f in frames]
    return {
        **summarize_test_snapshots(frames, train_seen, train_degree),
        "auc_anomaly_vs_real_per_snapshot": per_snapshot,
        "auc_anomaly_vs_real_snapshot_mean": float(np.mean(per_snapshot)),
    }
