"""Negative samples, margin loss, and the train and test phases."""

import copy

import numpy as np
import torch

from bitcointgnn.models.addgraph import advance_window, snapshot_edge_index

MAX_RESAMPLE_ROUNDS = 100


def undirected_pairs(pairs):
    """Pairs (k, 2) as (min, max) tuples, the key of an undirected Edge."""
    return map(tuple, np.sort(pairs, axis=1).tolist())


class EdgeHistory:
    """Nodes seen and Edges (min, max) of the cumulative graph, from the first snapshot to t."""

    def __init__(self, n_nodes):
        self.seen = np.zeros(n_nodes, dtype=bool)
        self.edges = set()

    def add(self, edges):
        """Add the Edges (k, 2) of the next snapshot."""
        self.seen[edges.ravel()] = True
        self.edges.update(undirected_pairs(edges))

    def contains(self, pairs):
        """Whether each pair (k, 2), in either order, is an Edge of the cumulative graph."""
        return np.array([pair in self.edges for pair in undirected_pairs(pairs)], dtype=bool)


def negative_samples(edges, history, rng):
    """One Negative sample per Edge (k, 2) of snapshot t; `history` must already include t.

    The kept endpoint stays in its column, so f(i', j) and f(i, j') line up with f(i, j).
    Node i (column 0) is replaced with probability d_i / (d_i + d_j), degrees counted in
    snapshot t.
    """
    degree = np.bincount(edges.ravel(), minlength=len(history.seen))
    d_i, d_j = degree[edges[:, 0]], degree[edges[:, 1]]
    column = np.where(rng.random(len(edges)) < d_i / (d_i + d_j), 0, 1)
    candidates = np.flatnonzero(history.seen)

    negatives = edges.copy()
    pending = np.arange(len(edges))
    for _ in range(MAX_RESAMPLE_ROUNDS):
        negatives[pending, column[pending]] = rng.choice(candidates, len(pending))
        rows = negatives[pending]
        pending = pending[(rows[:, 0] == rows[:, 1]) | history.contains(rows)]
        if len(pending) == 0:
            return negatives
    raise RuntimeError(f"{len(pending)} Negative samples still invalid after resampling")


def margin_loss(positive_scores, negative_scores, model, gamma, l2_lambda):
    """Eq. 17–19: sum of max(0, gamma + f(real) - f(negative)) + lambda * squared L2 of weights.

    H^0 is a buffer, so it is left out of the L2 term.
    """
    margin = torch.clamp(gamma + positive_scores - negative_scores, min=0).sum()
    l2 = sum(param.pow(2).sum() for param in model.parameters())
    return margin + l2_lambda * l2


def make_optimizer(model, config):
    if config.optimizer != "adam":
        raise ValueError(f"only the Adam optimizer is implemented, got {config.optimizer!r}")
    return torch.optim.Adam(model.parameters(), lr=config.lr)


def clone_trainer(model, optimizer, config):
    """Independent copies of the model and of its optimizer state."""
    twin = copy.deepcopy(model)
    twin_optimizer = make_optimizer(twin, config)
    twin_optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    return twin, twin_optimizer


def score_snapshot(model, window, edges, negatives):
    """H^t of snapshot t, and the scores of its Edges and of their Negative samples."""
    device = model.h0.device
    h = model(window, snapshot_edge_index(edges, model.n_nodes, device))
    positive = model.score(h, torch.as_tensor(edges.copy(), device=device))
    negative = model.score(h, torch.as_tensor(negatives, device=device))
    return h, positive, negative


def snapshot_update(model, optimizer, window, edges, negatives, config, keep=None):
    """One optimizer step on snapshot t: margin loss over its Edges and their Negative samples.

    `keep` (test phase only) is the selective-sampling mask over the pairs.
    Returns H^t as computed before the step, and the loss.
    """
    h, positive, negative = score_snapshot(model, window, edges, negatives)
    if keep is not None:
        positive, negative = positive[keep], negative[keep]
    loss = margin_loss(positive, negative, model, config.gamma, config.l2_lambda)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return h, loss.item()


def train_epoch(model, optimizer, stream, config, rng):
    """One epoch over every train snapshot from H^0, one step each, no selective sampling.

    Returns the window and EdgeHistory after the last train snapshot (the test phase continues
    from them) and the loss of each snapshot.
    """
    model.train()
    window = model.initial_window()
    history = EdgeHistory(model.n_nodes)
    losses = []
    for edges in stream.train_snapshots:
        history.add(edges)
        negatives = negative_samples(edges, history, rng)
        h, loss = snapshot_update(model, optimizer, window, edges, negatives, config)
        window = advance_window(window, h)
        losses.append(loss)
    return window, history, losses


def test_phase(model, optimizer, window, history, stream, config, rng, attention_weights=None):
    """Score every test snapshot on a copy of the model and optimizer; returns [(scores, labels)].

    Per snapshot: H^t scores every Edge and its Negative sample (eval mode, no dropout); then one
    step with selective sampling, dropping the pairs where f(real) > f(negative) in that scoring.
    The H^t used for scoring is passed on. Labels are only recorded, never used by the model.
    The model, optimizer, history and torch RNG of the caller are left untouched.

    If `attention_weights` is a list, the weights (n, ω) behind the scores of each snapshot are
    appended to it. Reading them draws no random number and does not change the scores.
    """
    test_model, test_optimizer = clone_trainer(model, optimizer, config)
    history = copy.deepcopy(history)
    device = model.h0.device
    cuda_devices = [torch.cuda.current_device()] if device.type == "cuda" else []

    scored = []
    with torch.random.fork_rng(devices=cuda_devices):
        for edges, labels in stream.test_snapshots:
            history.add(edges)
            negatives = negative_samples(edges, history, rng)
            test_model.eval()
            with torch.no_grad():
                h, scores, negative_scores = score_snapshot(test_model, window, edges, negatives)
                if attention_weights is not None:
                    attention_weights.append(test_model.pool.weights(window).cpu().numpy())
            scored.append((scores.cpu().numpy(), np.array(labels)))
            keep = scores <= negative_scores
            test_model.train()
            snapshot_update(test_model, test_optimizer, window, edges, negatives, config, keep=keep)
            window = advance_window(window, h)
    return scored
