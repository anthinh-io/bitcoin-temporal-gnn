"""Toy data shared by the tests: a raw SNAP file, a Stream, and a small Config."""

import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from bitcointgnn.config import Config
from bitcointgnn.data import Stream
from bitcointgnn.report import load_results, report_runs

RESULTS = Path(__file__).resolve().parents[1] / "results"
N_NODES = 200
N_EDGES = 2000


def write_raw_btc_alpha(data_dir, n_nodes, n_edges):
    """Write a random graph of this size as the btc_alpha file in the raw SNAP format."""
    rng = np.random.default_rng(0)
    pairs = np.stack(np.triu_indices(n_nodes, k=1), axis=1) + 1
    edges = rng.permutation(pairs)[:n_edges]
    with gzip.open(data_dir / "soc-sign-bitcoinalpha.csv.gz", "wt") as f:
        for time, (source, target) in enumerate(edges):
            f.write(f"{source},{target},1,{time}\n")
    return data_dir


@pytest.fixture(scope="session")
def toy_data_dir(tmp_path_factory):
    """A data directory whose btc_alpha file is a random graph in the raw SNAP format.

    2000 Edges give one train and one test snapshot of 1000, the btc_alpha snapshot size.
    """
    return write_raw_btc_alpha(tmp_path_factory.mktemp("data"), N_NODES, N_EDGES)


@pytest.fixture(scope="session")
def longer_toy_data_dir(tmp_path_factory):
    """Like toy_data_dir with two train and two test snapshots, and sparser.

    As in the real data, each snapshot misses some of the nodes.
    """
    return write_raw_btc_alpha(tmp_path_factory.mktemp("longer_data"), 5 * N_NODES, 2 * N_EDGES)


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


@pytest.fixture(scope="session")
def shipped_runs():
    """The 60 runs saved in the repo."""
    return report_runs(load_results(RESULTS / "grid.jsonl.gz"))


@pytest.fixture(scope="session")
def shipped_clusters():
    """The cluster statistics saved in the repo."""
    content = json.loads((RESULTS / "clusters.json").read_text(encoding="utf-8"))
    return {
        dataset: {int(seed): stats for seed, stats in summary.items()}
        for dataset, summary in content["clusters"].items()
    }
