"""Diagnosis of the test AUC below 0.5 (issue #18), the evidence for dropout 0."""

import copy
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from addgraph_reproduction.config import Config, set_seed
from addgraph_reproduction.data import DATA_DIR, Stream, load_stream
from addgraph_reproduction.evaluation import auc_metrics
from addgraph_reproduction.experiments import deterministic_algorithms, run_experiment
from addgraph_reproduction.models.addgraph import AddGraph, advance_window, snapshot_edge_index
from addgraph_reproduction.training import (
    EdgeHistory,
    make_optimizer,
    negative_samples,
    score_snapshot,
    test_phase,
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
    """Measurements of issue #18 over the pooled Edges of the snapshots in `frames`.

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
    """Diagnosis of issue #18 on the first `n_snapshots` test snapshots (None: all), model frozen.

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


def diagnose_first_test_snapshot(config, device=None, data_dir=DATA_DIR):
    """Measurements of issue #18 on the first test snapshot after `config.epochs` train epochs."""
    return diagnose_test_snapshots(trained_state(config, device, data_dir), config, n_snapshots=1)


@deterministic_algorithms()
def train_separation(state, config):
    """How well the frozen trained model tells Negative samples from real Edges on train data.

    Replays the train snapshots from H^0 without any step, in eval mode and in train mode
    (dropout on, inside a fork of the torch RNG). Per mode: AUC of Negative sample vs real Edge
    and mean f(negative) - f(real), averaged over the train snapshots and on the last one; then
    the AUC pooled over every train snapshot, split by whether the node that replaced an endpoint
    has an Edge in snapshot t ("present") or not ("absent"), and the share of "absent".
    Deterministic, so a GPU repeats the same numbers.
    """
    model = state.model
    device = model.h0.device
    cuda_devices = [torch.cuda.current_device()] if device.type == "cuda" else []
    result = {}
    for mode in ("eval", "train"):
        model.train(mode == "train")
        rng = np.random.default_rng([config.seed, config.epochs, 1])
        history = EdgeHistory(model.n_nodes)
        window = model.initial_window()
        aucs, gaps, positives, negatives_scored, absent = [], [], [], [], []
        with torch.no_grad(), torch.random.fork_rng(devices=cuda_devices):
            for edges in state.stream.train_snapshots:
                history.add(edges)
                negatives = negative_samples(edges, history, rng)
                h, positive, negative = score_snapshot(model, window, edges, negatives)
                positive, negative = positive.cpu().numpy(), negative.cpu().numpy()
                aucs.append(auc_second_above_first(positive, negative))
                gaps.append(float(np.mean(negative - positive)))
                replaced = np.where(
                    negatives[:, 0] != edges[:, 0], negatives[:, 0], negatives[:, 1]
                )
                in_snapshot = np.isin(replaced, edges)
                positives.append(positive)
                negatives_scored.append(negative)
                absent.append(~in_snapshot)
                window = advance_window(window, h)
        positive, negative = np.concatenate(positives), np.concatenate(negatives_scored)
        absent = np.concatenate(absent)
        result[mode] = {
            "auc_negative_vs_real_mean": float(np.mean(aucs)),
            "auc_negative_vs_real_last": aucs[-1],
            "score_gap_mean": float(np.mean(gaps)),
            "score_gap_last": gaps[-1],
            "auc_replaced_absent": auc_second_above_first(positive[absent], negative[absent]),
            "auc_replaced_present": auc_second_above_first(positive[~absent], negative[~absent]),
            "share_replaced_absent": float(absent.mean()),
        }
    model.eval()
    return result


def dropout_evidence(state, config):
    """Train loss and AUCs of one trained state, as a Series: one column of the dropout table.

    The model is frozen and scores in eval mode, or with dropout left on in the rows that end in
    "dropout on". Train rows are averaged over the train snapshots; test rows pool the Edges of
    every test snapshot, except the one for the first test snapshot.
    """
    test = diagnose_test_snapshots(state, config)
    test_dropout_on = diagnose_test_snapshots(state, config, train_mode=True)
    train = train_separation(state, config)
    negative_on_train = "train, Negative sample vs real Edge"
    negative_on_test = "test, Negative sample vs real Edge"
    anomaly_on_test = "test, Injected anomaly vs real Edge"
    return pd.Series(
        {
            "train loss, last epoch": state.train_loss,
            negative_on_train: train["eval"]["auc_negative_vs_real_mean"],
            f"{negative_on_train}, dropout on": train["train"]["auc_negative_vs_real_mean"],
            negative_on_test: test["auc_negative_vs_real"],
            f"{negative_on_test}, dropout on": test_dropout_on["auc_negative_vs_real"],
            anomaly_on_test: test["auc_anomaly_vs_real"],
            f"{anomaly_on_test}, dropout on": test_dropout_on["auc_anomaly_vs_real"],
            "first test snapshot, Injected anomaly vs real Edge": test[
                "auc_anomaly_vs_real_per_snapshot"
            ][0],
            "test, unseen endpoint baseline": test["auc_unseen_endpoint_baseline"],
        }
    )


def repeat_runs(config, repeats, deterministic=True, device=None, data_dir=DATA_DIR):
    """`repeats` runs of one config and seed; per run the AUC mean and pooled of each checkpoint.

    The same config and seed give the same initial weights and Negative samples, so a spread
    between the runs comes from the order in which the device adds floats.
    """
    runs = []
    for _ in range(repeats):
        row = run_experiment(config, device, deterministic=deterministic, data_dir=data_dir)
        runs.append(
            {
                "epochs": [point["epoch"] for point in row["checkpoints"]],
                "auc_mean": [point["auc_mean"] for point in row["checkpoints"]],
                "auc_pooled": [point["auc_pooled"] for point in row["checkpoints"]],
                "device": row["device"],
                "gpu": row["env"]["device"],
                "runtime_seconds": row["runtime_seconds"],
            }
        )
    return runs


def repeat_spread(runs):
    """Per checkpoint epoch: AUC mean over the runs: mean, std (ddof 1), min, max, range."""
    values = np.array([run["auc_mean"] for run in runs])
    std = values.std(axis=0, ddof=1) if len(runs) > 1 else np.zeros(values.shape[1])
    return pd.DataFrame(
        {
            "mean": values.mean(axis=0),
            "std": std,
            "min": values.min(axis=0),
            "max": values.max(axis=0),
            "range": values.max(axis=0) - values.min(axis=0),
        },
        index=pd.Index(runs[0]["epochs"], name="epoch"),
    )


def at_epoch(config, epoch):
    """`config` cut to `epoch` train epochs, with its one test phase at the end."""
    return Config(**{**config.to_dict(), "epochs": epoch, "test_interval": epoch})


@deterministic_algorithms()
def epoch_trace(config, every=10, device=None, data_dir=DATA_DIR):
    """One training of `config`, measured every `every` epochs; one row per measured epoch.

    Seeding and RNG order are those of run_experiment: the model at epoch e is the one of
    trained_state(at_epoch(config, e)), and test_auc_* equal the run_experiment checkpoint at e.
    Per row:
    - train_loss: mean loss per train snapshot in epoch e;
    - test_auc_mean, test_auc_pooled: the test phase as run_experiment runs it;
    - frozen_*: the frozen model on every test snapshot (diagnose_test_snapshots), AUC of
      Injected anomaly vs real Edge pooled, the same without the Injected anomalies of each
      scored snapshot in the GCN input, and AUC of Negative sample vs real Edge;
    - unseen_endpoint_baseline: AUC of scoring an Edge by its endpoints unseen in train;
    - train_auc_negative_vs_real: eval-mode AUC of Negative sample vs real Edge on train data.
    The extra measurements leave the model, the optimizer and the train RNG untouched.
    Deterministic as in run_experiment, so on a GPU the same config and seed give the same rows.
    """
    if config.epochs % every != 0:
        raise ValueError(f"epochs {config.epochs} must be a multiple of every {every}")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    stream = load_stream(config.dataset, config.p, config.seed, data_dir)
    set_seed(config.seed)
    model = AddGraph(stream.n_nodes, config).to(device)
    optimizer = make_optimizer(model, config)
    train_rng = np.random.default_rng(config.seed)
    rows = []
    for epoch in range(1, config.epochs + 1):
        window, history, losses = train_epoch(model, optimizer, stream, config, train_rng)
        if epoch % every != 0:
            continue
        test_rng = np.random.default_rng([config.seed, epoch])
        test = auc_metrics(test_phase(model, optimizer, window, history, stream, config, test_rng))
        measured = at_epoch(config, epoch)
        state = TrainedState(model, stream, window, history, float(np.mean(losses)))
        frozen = diagnose_test_snapshots(state, measured)
        separation = train_separation(state, measured)
        rows.append(
            {
                "epoch": epoch,
                "train_loss": state.train_loss,
                "test_auc_mean": test["auc_mean"],
                "test_auc_pooled": test["auc_pooled"],
                "frozen_auc": frozen["auc_anomaly_vs_real"],
                "frozen_auc_without_anomalies_in_gcn": frozen[
                    "auc_anomaly_vs_real_without_anomalies_in_gcn"
                ],
                "frozen_auc_negative_vs_real": frozen["auc_negative_vs_real"],
                "unseen_endpoint_baseline": frozen["auc_unseen_endpoint_baseline"],
                "train_auc_negative_vs_real": separation["eval"]["auc_negative_vs_real_mean"],
            }
        )
    return rows


def trace_table(traces):
    """One row per (dataset, p, seed, epoch) from {(dataset, p, seed): epoch_trace rows}."""
    return pd.DataFrame(
        [
            {"dataset": dataset, "p": p, "seed": seed, **row}
            for (dataset, p, seed), rows in traces.items()
            for row in rows
        ]
    )
