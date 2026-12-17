"""Statistics of the raw Bitcoin-Alpha and Bitcoin-OTC Ratings, section 1 of the notebook.

Imports no torch, so it also runs in an environment without it.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import SpectralClustering

from bitcointgnn.data import DATA_DIR, NUM_CLUSTERS, download_raw

CLUSTER_SEEDS = (1, 2, 3, 4, 5)


def load_ratings(dataset, data_dir=DATA_DIR):
    """Raw Ratings of `dataset` as a DataFrame (source, target, rating, time), in file order."""
    return pd.read_csv(
        download_raw(dataset, data_dir), header=None, names=["source", "target", "rating", "time"]
    )


def undirected_edges(ratings):
    """Distinct undirected pairs (min, max) of the Ratings, without self-loops."""
    ends = ratings[["source", "target"]]
    pairs = pd.DataFrame({"u": ends.min(axis=1), "v": ends.max(axis=1)})
    return pairs[pairs["u"] != pairs["v"]].drop_duplicates()


def basic_stats(ratings):
    """Nodes, Ratings, Edges, density of the Edge graph, and the time span of the Ratings (UTC)."""
    nodes = int(pd.concat([ratings["source"], ratings["target"]]).nunique())
    edges = len(undirected_edges(ratings))
    times = pd.to_datetime(ratings["time"], unit="s", utc=True)
    return {
        "nodes": nodes,
        "ratings": len(ratings),
        "edges": edges,
        "density": 2 * edges / (nodes * (nodes - 1)),
        "first": times.min().date(),
        "last": times.max().date(),
        "days": (times.max() - times.min()).days,
    }


def edge_stream(ratings):
    """Distinct undirected Edges (u, v, time) in time order, each at the time of its first Rating.

    Equal times follow the default argsort of NumPy, the same order as data.preprocess.
    """
    ordered = ratings.iloc[ratings["time"].to_numpy(dtype=float).argsort()]
    edges = undirected_edges(ordered)
    return edges.assign(time=pd.to_datetime(ordered.loc[edges.index, "time"], unit="s", utc=True))


def cut_blocks(stream, size):
    """Consecutive blocks of `size` Edges; a remainder of at least half a block is kept."""
    count = int(len(stream) / size + 0.5)
    return [stream.iloc[i * size : (i + 1) * size] for i in range(count)]


def snapshot_stats(ratings, size):
    """One row per snapshot of real Edges: the first half is train, the second half is test.

    Injected anomalies are not part of this table.
    """
    stream = edge_stream(ratings)
    half = len(stream) // 2
    rows = []
    for part, block in (("train", stream.iloc[:half]), ("test", stream.iloc[half:])):
        for snapshot in cut_blocks(block, size):
            first, last = snapshot["time"].iloc[0], snapshot["time"].iloc[-1]
            rows.append(
                {
                    "part": part,
                    "edges": len(snapshot),
                    "nodes": int(pd.concat([snapshot["u"], snapshot["v"]]).nunique()),
                    "first": first.date(),
                    "last": last.date(),
                    "days": (last - first).total_seconds() / 86400,
                }
            )
    return pd.DataFrame(rows, index=pd.RangeIndex(1, len(rows) + 1, name="snapshot"))


def degrees(ratings):
    """In-degree (Ratings received) and out-degree (Ratings given) of every node, 0 included."""
    nodes = pd.Index(pd.concat([ratings["source"], ratings["target"]]).unique())
    return pd.DataFrame(
        {
            "in": ratings["target"].value_counts().reindex(nodes, fill_value=0),
            "out": ratings["source"].value_counts().reindex(nodes, fill_value=0),
        }
    )


def share_at_least(degree):
    """Share of the nodes whose degree is at least k, for each k >= 1 that occurs."""
    counts = degree.value_counts().sort_index(ascending=False).cumsum().sort_index()
    return counts[counts.index >= 1] / len(degree)


def monthly_activity(ratings):
    """Ratings given and nodes seen for the first time in each calendar month, 0 for idle months."""
    month = pd.to_datetime(ratings["time"], unit="s").dt.to_period("M")
    months = pd.period_range(month.min(), month.max(), freq="M")
    first_seen = (
        pd.concat([ratings["source"], ratings["target"]])
        .to_frame("node")
        .assign(month=pd.concat([month, month]))
        .groupby("node")["month"]
        .min()
    )
    return pd.DataFrame(
        {
            "ratings": month.value_counts().reindex(months, fill_value=0),
            "new_nodes": first_seen.value_counts().reindex(months, fill_value=0),
        }
    )


def monthly_edges(ratings):
    """Edges that appear for the first time in each calendar month, 0 for idle months."""
    month = edge_stream(ratings)["time"].dt.tz_localize(None).dt.to_period("M")
    months = pd.period_range(month.min(), month.max(), freq="M")
    return month.value_counts().reindex(months, fill_value=0)


def spectral_clusters(edges, n_nodes, seed):
    """Cluster of every node, from the unweighted adjacency matrix of the Edges.

    The graph has a few small components apart from the main one; scikit-learn warns about it and
    still returns a cluster for every node, so that warning is silenced.
    """
    adjacency = np.zeros((n_nodes, n_nodes))
    adjacency[edges[:, 0], edges[:, 1]] = 1
    adjacency[edges[:, 1], edges[:, 0]] = 1
    model = SpectralClustering(
        NUM_CLUSTERS,
        affinity="precomputed",
        n_init=10,
        assign_labels="discretize",
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Graph is not fully connected")
        return model.fit_predict(adjacency)


def cluster_stats(edges, clusters):
    """Sizes in descending order, and the share of pairs across two clusters.

    `cross_edges` is the share among the real Edges, `cross_pairs` among all pairs of distinct
    nodes, which is what a pair of nodes drawn at random gives.
    """
    sizes = np.sort(np.bincount(clusters, minlength=NUM_CLUSTERS))[::-1]
    n_nodes = len(clusters)
    return {
        "sizes": sizes.tolist(),
        "cross_edges": float((clusters[edges[:, 0]] != clusters[edges[:, 1]]).mean()),
        "cross_pairs": float(1 - (sizes * (sizes - 1)).sum() / (n_nodes * (n_nodes - 1))),
    }


def cluster_summary(ratings):
    """cluster_stats of the Edge graph for each seed in CLUSTER_SEEDS, keyed by seed."""
    nodes, index = np.unique(undirected_edges(ratings).to_numpy(), return_inverse=True)
    edges = index.reshape(-1, 2)
    return {
        seed: cluster_stats(edges, spectral_clusters(edges, len(nodes), seed))
        for seed in CLUSTER_SEEDS
    }
