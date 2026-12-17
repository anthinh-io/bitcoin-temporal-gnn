"""Edge streams of Bitcoin-Alpha and Bitcoin-OTC with Injected anomalies, cut into snapshots.

Preprocessing, anomaly injection and snapshot cutting are ported from TADDY @ dfe15dd (MIT).
"""

import urllib.request
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
from sklearn.cluster import SpectralClustering

DATA_DIR = Path("data")
SNAP_FILES = {
    "btc_alpha": "soc-sign-bitcoinalpha.csv.gz",
    "btc_otc": "soc-sign-bitcoinotc.csv.gz",
}
SNAP_URL = "https://snap.stanford.edu/data/"


def download_raw(dataset, data_dir=DATA_DIR):
    """Return the path of the raw SNAP file, downloading it first if missing.

    Writes to a temporary file, then renames it, so a partial download never looks complete.
    """
    path = data_dir / SNAP_FILES[dataset]
    if not path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        url = SNAP_URL + SNAP_FILES[dataset]
        try:
            urllib.request.urlretrieve(url, tmp)
        except OSError as error:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(
                f"cannot download {url} ({error}). Download it by hand and put it at "
                f"{path.resolve()}"
            ) from error
        tmp.rename(path)
    return path


TRAIN_FRACTION = 0.5


@cache
def preprocess(dataset, data_dir=DATA_DIR):
    """Edge stream of `dataset` as an int array (m, 2) of (min, max) pairs, nodes 0..N-1, in time order.

    Port of TADDY `0_prepare_data.py::preprocessDataset` @ dfe15dd (MIT). Steps, as in TADDY: read
    SOURCE,TARGET,RATING,TIME; sort by TIME (quirk: the default argsort is not stable); drop RATING
    and TIME; make undirected as (min, max); drop self-loops; drop duplicates, keeping the first
    occurrence; reindex nodes to 0..N-1. The result is cached, so it is read-only.
    """
    ratings = np.loadtxt(download_raw(dataset, data_dir), dtype=float, delimiter=",")
    ratings = ratings[ratings[:, 3].argsort()]
    edges = ratings[:, 0:2].astype(int)

    edges = np.sort(edges, axis=1)
    edges = edges[edges[:, 0] != edges[:, 1]]
    _, first = np.unique(edges, return_index=True, axis=0)
    edges = edges[np.sort(first)]

    _, edges = np.unique(edges, return_inverse=True)
    edges = edges.reshape(-1, 2)
    edges.setflags(write=False)
    return edges


def split_train_test(edges, train_fraction=TRAIN_FRACTION):
    """First floor(train_fraction * m) Edges are train, the rest test (TADDY `anomaly_generation`)."""
    train_num = int(np.floor(train_fraction * len(edges)))
    return edges[:train_num], edges[train_num:]


NUM_CLUSTERS = 42


def edge_list_to_adjacency(edges):
    """Dense symmetric adjacency (max_id x max_id) at index id - 1.

    Port of TADDY `edgeList2Adj`. Quirk: node 0 lands at index -1 and shares a row/column with node N-1.
    """
    size = int(edges.max())
    adjacency = np.zeros((size, size))
    adjacency[edges[:, 0] - 1, edges[:, 1] - 1] = 1
    adjacency[edges[:, 1] - 1, edges[:, 0] - 1] = 1
    return adjacency


def process_edges(fake_edges, edges):
    """Order pairs as (min, max), drop self-loops and pairs that are real Edges.

    Port of TADDY `processEdges`. Quirk: duplicates among the generated pairs are kept.
    """
    fake_edges = np.sort(fake_edges, axis=1)
    fake_edges = fake_edges[fake_edges[:, 0] < fake_edges[:, 1]]
    real = set(map(tuple, edges.tolist()))
    keep = np.array([tuple(e) not in real for e in fake_edges.tolist()], dtype=bool)
    return fake_edges[keep]


@cache
def anomaly_generation(dataset, p, seed, data_dir=DATA_DIR):
    """Train Edges and the test stream with Injected anomalies.

    Returns (train, test_stream): train is (floor(m/2), 2); test_stream is (N_test + injected, 3)
    with columns u, v, label (1 = Injected anomaly, 0 = real Edge).
    Port of TADDY `anomaly_generation` @ dfe15dd (MIT); `seed` replaces the fixed seed=1.
    Seeds the legacy global numpy RNG, which SpectralClustering also draws from. Quirk: clusters
    are looked up at node id - 1, as in TADDY. The result is cached, so it is read-only.
    """
    edges = preprocess(dataset, data_dir)
    n, m = int(edges.max()) + 1, len(edges)

    np.random.seed(seed)
    train, test = split_train_test(edges)

    adjacency = edge_list_to_adjacency(edges)
    clustering = SpectralClustering(
        NUM_CLUSTERS, affinity="precomputed", n_init=10, assign_labels="discretize", n_jobs=-1
    )
    cluster = clustering.fit_predict(adjacency)

    idx_1 = np.random.choice(n, m)
    idx_2 = np.random.choice(n, m)
    generated = np.stack([idx_1, idx_2], axis=1)
    generated = generated[cluster[generated[:, 0] - 1] != cluster[generated[:, 1] - 1]]
    fake_edges = process_edges(generated, edges)

    anomaly_num = int(np.floor(p * len(test)))
    assert len(fake_edges) >= anomaly_num, (dataset, p, seed, len(fake_edges))
    anomalies = fake_edges[:anomaly_num]

    label = np.zeros(len(test) + anomaly_num, dtype=int)
    label[np.random.choice(len(label), anomaly_num, replace=False)] = 1
    test_stream = np.zeros((len(label), 3), dtype=int)
    test_stream[:, 2] = label
    test_stream[label == 1, :2] = anomalies
    test_stream[label == 0, :2] = test

    test_stream.setflags(write=False)
    return train, test_stream


SNAPSHOT_SIZE = {"btc_alpha": 1000, "btc_otc": 2000}


class Stream(NamedTuple):
    """train_snapshots: [edges (k, 2)]; test_snapshots: [(edges (k, 2), labels (k,))].

    Label 1 = Injected anomaly.
    """

    n_nodes: int
    train_snapshots: list
    test_snapshots: list


def cut_snapshots(stream, snapshot_size):
    """Consecutive blocks of `snapshot_size` rows; the count is rounded as in TADDY `generateDataset`.

    Quirk: int(len / size + 0.5) drops a remainder below size / 2 and keeps a larger one as a shorter
    last snapshot.
    """
    count = int(len(stream) / snapshot_size + 0.5)
    return [stream[i * snapshot_size : (i + 1) * snapshot_size] for i in range(count)]


def load_stream(dataset, p, seed, data_dir=DATA_DIR):
    """Seam 1: number of nodes, train snapshots, and test snapshots with one label per Edge.

    Snapshot sizes come from TADDY `snap_size_dict`.
    """
    train, test_stream = anomaly_generation(dataset, p, seed, data_dir)
    size = SNAPSHOT_SIZE[dataset]
    return Stream(
        n_nodes=int(preprocess(dataset, data_dir).max()) + 1,
        train_snapshots=cut_snapshots(train, size),
        test_snapshots=[(block[:, :2], block[:, 2]) for block in cut_snapshots(test_stream, size)],
    )
