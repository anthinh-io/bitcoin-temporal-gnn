import copy

import numpy as np
import pytest
import torch
from torch import nn

from bitcointgnn.config import DIAGNOSIS_DROPOUT, set_seed
from bitcointgnn.models.addgraph import AddGraph, snapshot_edge_index
from bitcointgnn.training import (
    EdgeHistory,
    clone_trainer,
    make_optimizer,
    margin_loss,
    negative_samples,
    train_epoch,
)
from bitcointgnn.training import test_phase as run_test_phase


def tensors_equal(a, b):
    """Deep equality of nested dicts and lists that hold tensors."""
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(tensors_equal(a[key], b[key]) for key in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(tensors_equal(x, y) for x, y in zip(a, b))
    return a == b


@pytest.fixture
def history(toy_stream):
    """History after the first two train snapshots."""
    history = EdgeHistory(toy_stream.n_nodes)
    history.add(toy_stream.train_snapshots[0])
    history.add(toy_stream.train_snapshots[1])
    return history


@pytest.fixture
def config(toy_config):
    """Dropout is on: at 0 no mask is drawn, so the torch RNG checks would hold trivially."""
    return toy_config(dropout=DIAGNOSIS_DROPOUT)


@pytest.fixture
def trainer(toy_stream, config):
    """Model, optimizer and numpy RNG before the first epoch."""
    set_seed(config.seed)
    model = AddGraph(toy_stream.n_nodes, config)
    return model, make_optimizer(model, config), np.random.default_rng(config.seed)


def test_history_accumulates_nodes_and_edges():
    history = EdgeHistory(5)
    history.add(np.array([[0, 1], [1, 2]]))
    assert history.seen.tolist() == [True, True, True, False, False]
    history.add(np.array([[2, 3]]))
    assert history.seen.tolist() == [True, True, True, True, False]
    assert history.edges == {(0, 1), (1, 2), (2, 3)}
    assert history.contains(np.array([[1, 0], [3, 2], [0, 3]])).tolist() == [True, True, False]


def test_a_negative_sample_replaces_one_endpoint_by_a_seen_node(toy_stream, history):
    edges = toy_stream.train_snapshots[1]
    negatives = negative_samples(edges, history, np.random.default_rng(1))
    assert negatives.shape == edges.shape
    kept = negatives == edges
    assert (kept.sum(axis=1) == 1).all()
    assert history.seen[negatives[~kept]].all()


def test_a_negative_sample_is_neither_a_self_loop_nor_a_known_edge(toy_stream, history):
    edges = toy_stream.train_snapshots[1]
    negatives = negative_samples(edges, history, np.random.default_rng(1))
    known = {tuple(edge) for block in toy_stream.train_snapshots[:2] for edge in block.tolist()}
    assert (negatives[:, 0] != negatives[:, 1]).all()
    assert known.isdisjoint(map(tuple, np.sort(negatives, axis=1).tolist()))


def test_the_endpoint_of_higher_degree_is_replaced_more_often():
    """100 stars of 9 leaves: the hub (column 0) is replaced with probability 9 / (9 + 1)."""
    edges = np.stack([np.repeat(np.arange(100), 9), np.arange(100, 1000)], axis=1)
    history = EdgeHistory(1000)
    history.add(edges)
    negatives = negative_samples(edges, history, np.random.default_rng(1))
    assert np.mean(negatives[:, 0] != edges[:, 0]) == pytest.approx(0.9, abs=0.04)


def test_negative_samples_depend_only_on_the_rng_seed(toy_stream, history):
    first, again, other = (
        negative_samples(toy_stream.train_snapshots[1], history, np.random.default_rng(seed))
        for seed in (1, 1, 2)
    )
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


def test_margin_loss_adds_the_margins_and_the_l2_term():
    """Margins 0.6 + 0.2 - 0.9 < 0 -> 0 and 0.6 + 0.5 - 0.4 = 0.7; L2 0.1 * (1 + 4) = 0.5."""
    model = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.0, 2.0]]))
    loss = margin_loss(
        torch.tensor([0.2, 0.5]), torch.tensor([0.9, 0.4]), model, gamma=0.6, l2_lambda=0.1
    )
    assert loss.item() == pytest.approx(1.2)


def test_the_loss_reaches_every_weight_but_not_h0(toy_stream, trainer, config):
    """Without the L2 term, so the gradients come from the scores alone."""
    model, _, rng = trainer
    edges = toy_stream.train_snapshots[0]
    history = EdgeHistory(toy_stream.n_nodes)
    history.add(edges)
    negatives = negative_samples(edges, history, rng)
    h1 = model(model.initial_window(), snapshot_edge_index(edges, toy_stream.n_nodes))
    positive, negative = (model.score(h1, torch.as_tensor(pairs)) for pairs in (edges, negatives))
    loss = margin_loss(positive, negative, model, config.gamma, l2_lambda=0.0)
    loss.backward()
    assert torch.isfinite(loss)
    assert [name for name, param in model.named_parameters() if param.grad is None] == []
    assert model.h0.grad is None


def test_a_train_epoch_updates_every_weight_and_keeps_h0(toy_stream, trainer, config):
    model, optimizer, rng = trainer
    before = copy.deepcopy(model.state_dict())
    window, history, losses = train_epoch(model, optimizer, toy_stream, config, rng)
    after = model.state_dict()
    assert [name for name in after if torch.equal(after[name], before[name])] == ["h0"]
    assert len(losses) == 3 and np.isfinite(losses).all()
    assert len(history.edges) == 150
    assert len(window) == 3 and not any(state.requires_grad for state in window)


def test_the_test_phase_scores_every_test_edge(toy_stream, trainer, config):
    model, optimizer, rng = trainer
    window, history, _ = train_epoch(model, optimizer, toy_stream, config, rng)
    scored = run_test_phase(
        model, optimizer, window, history, toy_stream, config, np.random.default_rng(0)
    )
    assert len(scored) == 2
    for (scores, labels), (edges, true_labels) in zip(scored, toy_stream.test_snapshots):
        assert scores.shape == (len(edges),)
        assert ((scores > 0) & (scores < 1)).all()
        assert np.array_equal(labels, true_labels)


def test_the_test_phase_leaves_training_untouched(toy_stream, trainer, config, single_thread):
    """Same state after the test phase, and the same next epoch as a twin that skipped it."""
    model, optimizer, rng = trainer
    window, history, _ = train_epoch(model, optimizer, toy_stream, config, rng)
    twin, twin_optimizer = clone_trainer(model, optimizer, config)
    twin_rng = copy.deepcopy(rng)
    model_before = copy.deepcopy(model.state_dict())
    optimizer_before = copy.deepcopy(optimizer.state_dict())
    seen_before, edges_before = history.seen.copy(), set(history.edges)
    torch_rng_before = torch.get_rng_state()

    run_test_phase(model, optimizer, window, history, toy_stream, config, np.random.default_rng(0))
    assert tensors_equal(model.state_dict(), model_before)
    assert tensors_equal(optimizer.state_dict(), optimizer_before)
    assert np.array_equal(history.seen, seen_before) and history.edges == edges_before
    assert torch.equal(torch.get_rng_state(), torch_rng_before)

    train_epoch(model, optimizer, toy_stream, config, rng)
    torch.set_rng_state(torch_rng_before)
    train_epoch(twin, twin_optimizer, toy_stream, config, twin_rng)
    assert tensors_equal(model.state_dict(), twin.state_dict())


def test_the_attention_weights_are_read_before_the_update_on_their_snapshot(
    toy_stream, trainer, config
):
    """At the first test snapshot the scoring model is still the trained one."""
    model, optimizer, rng = trainer
    window, history, _ = train_epoch(model, optimizer, toy_stream, config, rng)
    with torch.no_grad():
        trained_weights = model.pool.weights(window).numpy()

    read = []
    run_test_phase(
        model,
        optimizer,
        window,
        history,
        toy_stream,
        config,
        np.random.default_rng(0),
        attention_weights=read,
    )

    assert len(read) == 2
    assert np.array_equal(read[0], trained_weights)
