"""Toy data shared by the tests: a raw SNAP file, a Stream, and a small Config."""

import gzip

import numpy as np
import pytest
import torch
from addgraph_reproduction.config import Config
from addgraph_reproduction.data import Stream

N_NODES = 200
N_EDGES = 2000


@pytest.fixture(scope="session")
def toy_data_dir(tmp_path_factory):
    """A data directory whose btc_alpha file is a random graph in the raw SNAP format.

    2000 Edges give one train and one test snapshot of 1000, the btc_alpha snapshot size.
    """
    rng = np.random.default_rng(0)
    pairs = np.stack(np.triu_indices(N_NODES, k=1), axis=1) + 1
    edges = rng.permutation(pairs)[:N_EDGES]
    data_dir = tmp_path_factory.mktemp("data")
    with gzip.open(data_dir / "soc-sign-bitcoinalpha.csv.gz", "wt") as f:
        for time, (source, target) in enumerate(edges):
            f.write(f"{source},{target},1,{time}\n")
    return data_dir


@pytest.fixture
def toy_stream():
    """3 train and 2 test snapshots of 50 distinct Edges; nodes 30..39 never appear."""
    pairs = np.stack(np.triu_indices(30, k=1), axis=1)
    blocks = np.random.default_rng(0).permutation(pairs)[:250].reshape(5, 50, 2)
    labels = (np.arange(50) % 5 == 0).astype(int)
    return Stream(
        n_nodes=40,
        train_snapshots=list(blocks[:3]),
        test_snapshots=[(block, labels) for block in blocks[3:]],
    )


@pytest.fixture
def toy_config():
    """Factory of Configs with 8 hidden dimensions."""

    def make(**overrides):
        fields = {"dataset": "btc_alpha", "p": 0.01, "seed": 1, "branch": "attention"}
        return Config(**{**fields, "hidden_dim": 8, **overrides})

    return make


@pytest.fixture
def single_thread():
    """One CPU thread for the whole test, so float sums always add in the same order."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)
