"""Data statistics of section 1, against the numbers of the report."""

import pytest

from bitcointgnn.bitcoin_stats import (
    basic_stats,
    cluster_stats,
    degrees,
    load_ratings,
    monthly_activity,
    monthly_edges,
    snapshot_stats,
)
from bitcointgnn.data import SNAPSHOT_SIZE


@pytest.mark.network
@pytest.mark.parametrize(
    ("dataset", "nodes", "ratings", "edges", "days"),
    [("btc_alpha", 3783, 24186, 14124, 1901), ("btc_otc", 5881, 35592, 21492, 1903)],
)
def test_basic_stats_match_the_report(dataset, nodes, ratings, edges, days):
    stats = basic_stats(load_ratings(dataset))
    assert (stats["nodes"], stats["ratings"], stats["edges"], stats["days"]) == (
        nodes,
        ratings,
        edges,
        days,
    )


@pytest.mark.network
@pytest.mark.parametrize(
    ("dataset", "max_in", "june_2011", "train", "test"),
    [("btc_alpha", 398, 2424, 7, 7), ("btc_otc", 535, 2433, 5, 5)],
)
def test_degrees_months_and_snapshots_match_the_report(dataset, max_in, june_2011, train, test):
    ratings = load_ratings(dataset)
    assert degrees(ratings)["in"].max() == max_in
    assert degrees(ratings)["in"].median() <= 2
    activity = monthly_activity(ratings)
    assert str(activity["ratings"].idxmax()) == "2011-06"
    assert activity["ratings"].max() == june_2011
    assert activity["new_nodes"].sum() == basic_stats(ratings)["nodes"]
    assert monthly_edges(ratings).sum() == basic_stats(ratings)["edges"]
    parts = snapshot_stats(ratings, SNAPSHOT_SIZE[dataset])["part"].value_counts()
    assert (parts["train"], parts["test"]) == (train, test)


def test_cluster_stats_count_the_pairs_across_clusters():
    import numpy as np

    stats = cluster_stats(np.array([[0, 1], [1, 2]]), np.array([0, 0, 1]))
    assert stats["sizes"][:3] == [2, 1, 0]
    assert len(stats["sizes"]) == 42
    assert stats["cross_edges"] == 0.5
    assert stats["cross_pairs"] == pytest.approx(2 / 3)
