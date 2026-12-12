import numpy as np
import pytest
import torch
from addgraph_reproduction.config import BRANCHES, set_seed
from addgraph_reproduction.models.addgraph import (
    AddGraph,
    MeanPooling,
    advance_window,
    snapshot_edge_index,
)


def build(stream, config):
    """The model built right after seeding, and the torch RNG state it leaves behind."""
    set_seed(config.seed)
    return AddGraph(stream.n_nodes, config), torch.get_rng_state()


def test_edge_index_holds_both_directions_without_duplicates():
    edge_index = snapshot_edge_index(np.array([[0, 2], [1, 2], [2, 0]]), n_nodes=3)
    assert sorted(edge_index.T.tolist()) == [[0, 2], [1, 2], [2, 0], [2, 1]]


def test_h0_is_a_bounded_buffer_and_not_learned(toy_stream, toy_config):
    """The bound is 1 / sqrt(hidden_dim) = 1 / sqrt(4)."""
    model, _ = build(toy_stream, toy_config(hidden_dim=4))
    assert "h0" in dict(model.named_buffers())
    assert all(param is not model.h0 for param in model.parameters())
    assert not model.h0.requires_grad
    assert model.h0.abs().max() <= 0.5


def test_h0_depends_only_on_the_config_seed(toy_stream, toy_config):
    h0 = AddGraph(toy_stream.n_nodes, toy_config(seed=1)).h0
    assert torch.equal(h0, AddGraph(toy_stream.n_nodes, toy_config(seed=1)).h0)
    assert not torch.equal(h0, AddGraph(toy_stream.n_nodes, toy_config(seed=2)).h0)


def test_the_window_starts_with_copies_of_h0(toy_stream, toy_config):
    model, _ = build(toy_stream, toy_config())
    window = model.initial_window()
    assert len(window) == 3
    assert all(state is model.h0 for state in window)


def test_advancing_the_window_drops_the_oldest_state_and_detaches_the_new_one():
    oldest, middle, newest = torch.zeros(1, 2), torch.ones(1, 2), torch.full((1, 2), 2.0)
    h = torch.full((1, 2), 3.0, requires_grad=True) * 2
    window = advance_window([oldest, middle, newest], h)
    assert len(window) == 3
    assert window[0] is middle and window[1] is newest
    assert torch.equal(window[2], h)
    assert h.requires_grad and not window[2].requires_grad


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_snapshot_gives_finite_states_and_one_score_per_edge(toy_stream, toy_config, branch):
    model, _ = build(toy_stream, toy_config(branch=branch))
    edges = toy_stream.train_snapshots[0]
    h1 = model(model.initial_window(), snapshot_edge_index(edges, toy_stream.n_nodes))
    assert h1.shape == (40, 8)
    assert torch.isfinite(h1).all()
    scores = model.score(h1, torch.as_tensor(edges))
    assert scores.shape == (50,)
    assert ((scores > 0) & (scores < 1)).all()


def test_mean_pooling_averages_the_window():
    """[(1 + 3 + 5) / 3, (2 + 4 + 9) / 3] = [3, 5]."""
    window = [torch.tensor([[1.0, 2.0]]), torch.tensor([[3.0, 4.0]]), torch.tensor([[5.0, 9.0]])]
    assert torch.equal(MeanPooling()(window), torch.tensor([[3.0, 5.0]]))


def test_both_branches_start_from_the_same_weights_h0_and_rng(toy_stream, toy_config):
    attention, attention_rng = build(toy_stream, toy_config(branch="attention"))
    mean, mean_rng = build(toy_stream, toy_config(branch="mean"))
    attention_params = dict(attention.named_parameters())
    mean_params = dict(mean.named_parameters())
    assert attention_params.keys() - mean_params.keys() == {"pool.q_h.weight", "pool.r.weight"}
    assert mean_params.keys() <= attention_params.keys()
    assert all(torch.equal(param, attention_params[name]) for name, param in mean_params.items())
    assert torch.equal(mean.h0, attention.h0)
    assert torch.equal(mean_rng, attention_rng)


def test_both_branches_agree_on_the_first_snapshot(toy_stream, toy_config):
    """The first window is copies of H^0, so attention and the mean both give H^0."""
    edge_index = snapshot_edge_index(toy_stream.train_snapshots[0], toy_stream.n_nodes)
    states = []
    for branch in BRANCHES:
        model, _ = build(toy_stream, toy_config(branch=branch))
        model.eval()
        with torch.no_grad():
            states.append(model(model.initial_window(), edge_index))
    assert torch.allclose(*states, atol=1e-6)
