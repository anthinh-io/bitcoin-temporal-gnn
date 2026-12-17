import gzip
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from bitcointgnn.config import DATASETS
from bitcointgnn.data import (
    anomaly_generation,
    cut_snapshots,
    download_raw,
    load_stream,
    preprocess,
    split_train_test,
)

P = 0.05
N_INJECTED = 50


@pytest.mark.network
@pytest.mark.parametrize("dataset", DATASETS)
def test_download_fetches_the_snap_file_once(dataset, tmp_path):
    path = download_raw(dataset, tmp_path)
    modified = path.stat().st_mtime_ns
    assert path.stat().st_size > 0
    assert download_raw(dataset, tmp_path) == path
    assert path.stat().st_mtime_ns == modified
    assert list(tmp_path.iterdir()) == [path]


def test_a_file_already_present_is_not_downloaded_again(tmp_path):
    present = tmp_path / "soc-sign-bitcoinalpha.csv.gz"
    present.write_bytes(b"already here")
    assert download_raw("btc_alpha", tmp_path) == present
    assert present.read_bytes() == b"already here"


def test_preprocess_gives_distinct_undirected_edges_in_order_of_first_rating(tmp_path):
    """User 5 only rates themselves, so users 3, 7, 9 become nodes 0, 1, 2."""
    ratings = ["7,3,5,30", "3,7,1,20", "5,5,1,5", "9,3,-2,10", "7,9,1,40"]
    with gzip.open(tmp_path / "soc-sign-bitcoinalpha.csv.gz", "wt") as f:
        f.write("\n".join(ratings))
    assert preprocess("btc_alpha", tmp_path).tolist() == [[0, 2], [0, 1], [1, 2]]


def test_split_puts_the_first_half_rounded_down_in_train():
    train, test = split_train_test(np.arange(10).reshape(5, 2))
    assert train.tolist() == [[0, 1], [2, 3]]
    assert test.tolist() == [[4, 5], [6, 7], [8, 9]]


def test_injection_adds_labelled_anomalies_and_keeps_every_real_edge_in_order(toy_data_dir):
    edges = preprocess("btc_alpha", toy_data_dir)
    train, test_stream = anomaly_generation("btc_alpha", P, 1, toy_data_dir)
    labels = test_stream[:, 2]
    assert np.array_equal(train, edges[:1000])
    assert np.array_equal(test_stream[labels == 0, :2], edges[1000:])
    assert len(test_stream) == 1000 + N_INJECTED
    assert labels.sum() == N_INJECTED


def test_injected_anomalies_are_neither_self_loops_nor_real_edges(toy_data_dir):
    real = set(map(tuple, preprocess("btc_alpha", toy_data_dir).tolist()))
    _, test_stream = anomaly_generation("btc_alpha", P, 1, toy_data_dir)
    anomalies = test_stream[test_stream[:, 2] == 1, :2]
    assert (anomalies[:, 0] != anomalies[:, 1]).all()
    assert real.isdisjoint(map(tuple, np.sort(anomalies, axis=1).tolist()))


def test_injection_depends_only_on_the_seed(toy_data_dir):
    """`__wrapped__` skips the cache, so every call injects anew."""
    inject = anomaly_generation.__wrapped__
    _, first = inject("btc_alpha", P, 1, toy_data_dir)
    _, again = inject("btc_alpha", P, 1, toy_data_dir)
    _, other = inject("btc_alpha", P, 2, toy_data_dir)
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


@pytest.mark.parametrize(
    ("n_rows", "sizes"), [(24, [10, 10]), (25, [10, 10, 5]), (30, [10, 10, 10]), (4, [])]
)
def test_a_remainder_is_kept_only_from_half_a_snapshot_up(n_rows, sizes):
    snapshots = cut_snapshots(np.arange(n_rows), 10)
    assert [len(snapshot) for snapshot in snapshots] == sizes
    assert [row for snapshot in snapshots for row in snapshot] == list(range(sum(sizes)))


def test_load_stream_cuts_both_parts_and_gives_one_label_per_test_edge(toy_data_dir):
    train, test_stream = anomaly_generation("btc_alpha", P, 1, toy_data_dir)
    n_nodes, train_snapshots, test_snapshots = load_stream("btc_alpha", P, 1, toy_data_dir)
    assert n_nodes == 200
    (train_edges,) = train_snapshots
    ((test_edges, test_labels),) = test_snapshots
    assert np.array_equal(train_edges, train)
    assert np.array_equal(test_edges, test_stream[:1000, :2])
    assert np.array_equal(test_labels, test_stream[:1000, 2])


def test_a_failed_download_names_the_url_and_leaves_no_file(tmp_path, monkeypatch):
    def fail(url, target):
        Path(target).write_bytes(b"cut")
        raise urllib.error.URLError("down")

    monkeypatch.setattr(urllib.request, "urlretrieve", fail)
    with pytest.raises(RuntimeError, match="snap.stanford.edu.*soc-sign-bitcoinalpha"):
        download_raw("btc_alpha", tmp_path)
    assert list(tmp_path.iterdir()) == []
