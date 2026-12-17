"""Snapshot AUC, node ranks and cases of the report, on a stream small enough to work by hand."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from bitcointgnn.data import Stream
from bitcointgnn.environment import environment_info
from bitcointgnn.report import (
    ATTENTION,
    case_attention,
    case_candidates,
    case_history,
    draw_rank_heatmap,
    jumping_nodes,
    node_ranks,
    pick_cases,
    report_runs,
    scored_edges,
    snapshot_auc,
)

matplotlib.use("Agg")


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def auc_row(seed, per_snapshot, dataset="btc_otc"):
    """A result row whose AUC per test snapshot at epoch 100 is `per_snapshot`."""
    return {
        "config": {"dataset": dataset, "p": 0.10, "seed": seed, "branch": ATTENTION},
        "deterministic": True,
        "checkpoints": [
            {"epoch": 90, "auc_per_snapshot": [0.0] * len(per_snapshot)},
            {"epoch": 100, "auc_per_snapshot": per_snapshot},
        ],
        "final": {"epoch": 100},
    }


def small_stream():
    """2 train and 2 test snapshots of 4 Edges; (0, 4) and (1, 3) are Injected anomalies."""
    return Stream(
        n_nodes=6,
        train_snapshots=[
            np.array([[0, 1], [0, 2], [3, 4], [4, 5]]),
            np.array([[1, 2], [0, 3], [3, 5], [2, 5]]),
        ],
        test_snapshots=[
            (np.array([[0, 5], [1, 4], [0, 4], [2, 3]]), np.array([0, 0, 1, 0])),
            (np.array([[2, 4], [1, 5], [1, 3], [0, 2]]), np.array([0, 0, 1, 0])),
        ],
    )


def small_row():
    """The result row of a run on small_stream, in the environment of this session."""
    return {
        "env": environment_info(),
        "final": {
            "test_labels": [0, 0, 1, 0, 0, 0, 1, 0],
            "test_scores": [0.1, 0.2, 0.9, 0.2, 0.5, 0.1, 0.3, 0.8],
        },
    }


def test_snapshot_auc_has_the_mean_and_spread_of_the_seeds_at_the_last_epoch():
    runs = report_runs([auc_row(1, [0.5, 0.9]), auc_row(2, [0.7, 0.9])])

    table = snapshot_auc(runs, "btc_otc", 0.10, ATTENTION)

    assert list(table.index) == [6, 7]
    assert list(table["seeds"]) == [2, 2]
    assert list(table["auc_mean"]) == pytest.approx([0.6, 0.9])
    assert list(table["auc_std"]) == pytest.approx([0.1414214, 0.0], abs=1e-6)


def test_snapshots_of_bitcoin_alpha_are_numbered_after_its_seven_train_snapshots():
    runs = report_runs([auc_row(1, [0.5, 0.6], dataset="btc_alpha")])

    assert list(snapshot_auc(runs, "btc_alpha", 0.10, ATTENTION).index) == [8, 9]


def test_every_test_edge_gets_its_snapshot_score_and_rank():
    """Rank: the share of the Edges of the same snapshot with a lower score; ties share a rank."""
    stream, row = small_stream(), small_row()

    edges = scored_edges(row, stream)

    assert list(edges.columns) == ["snapshot", "u", "v", "label", "score", "rank"]
    assert list(edges["snapshot"]) == [3, 3, 3, 3, 4, 4, 4, 4]
    assert edges.loc[2, ["u", "v", "label"]].tolist() == [0, 4, 1]
    assert list(edges["rank"]) == [0.0, 0.25, 0.75, 0.25, 0.5, 0.0, 0.25, 0.75]


def test_labels_that_do_not_match_the_stream_are_refused():
    row = small_row()
    row["final"]["test_labels"][0] = 1

    with pytest.raises(ValueError, match="labels"):
        scored_edges(row, small_stream())


def test_a_stream_of_another_length_is_refused():
    row = small_row()
    row["final"]["test_labels"].pop()
    row["final"]["test_scores"].pop()

    with pytest.raises(ValueError, match="labels"):
        scored_edges(row, small_stream())


def test_a_node_takes_the_highest_rank_of_its_edges_and_is_blank_without_any():
    ranks = node_ranks(scored_edges(small_row(), small_stream()))

    assert list(ranks.columns) == [3, 4]
    assert ranks.loc[0].tolist() == [0.75, 0.75]
    assert ranks.loc[1].tolist() == [0.25, 0.25]
    without_node_5 = small_stream()
    without_node_5.test_snapshots[1][0][1] = [1, 2]
    ranks = node_ranks(scored_edges(small_row(), without_node_5))
    assert ranks.loc[5, 3] == 0.0
    assert np.isnan(ranks.loc[5, 4])


def test_jumping_nodes_rise_most_above_the_mean_of_their_own_earlier_ranks():
    """Node 1 rises by 0.5 at snapshot 8; node 2 only falls; node 3 misses a snapshot."""
    ranks = pd.DataFrame(
        {
            6: [0.5, 0.2, 0.9, 0.0, 0.1],
            7: [0.5, 0.4, 0.1, np.nan, 0.6],
            8: [0.6, 0.8, 0.1, 1.0, 0.2],
        },
        index=[0, 1, 2, 3, 4],
    )

    jumps = jumping_nodes(ranks, count=3)

    assert list(jumps.index) == [1, 4, 0]
    assert list(jumps) == pytest.approx([0.5, 0.5, 0.1])


def test_candidates_are_injected_anomalies_whose_endpoints_both_have_earlier_real_edges():
    """Before snapshot 4 node 4 has 3 real Edges: (0, 4) of snapshot 3 is injected, not counted."""
    edges = scored_edges(small_row(), small_stream())

    candidates = case_candidates(edges, small_stream(), min_real_edges=2)

    assert candidates[["snapshot", "u", "v"]].values.tolist() == [[3, 0, 4], [4, 1, 3]]
    assert candidates[["real_edges_u", "real_edges_v"]].values.tolist() == [[3, 2], [3, 4]]
    assert candidates["common_neighbors"].tolist() == [1, 3]
    assert len(case_candidates(edges, small_stream(), min_real_edges=3)) == 1


def test_the_hit_is_the_highest_ranked_candidate_and_the_miss_the_lowest():
    edges = scored_edges(small_row(), small_stream())

    cases = pick_cases(case_candidates(edges, small_stream(), min_real_edges=2))

    assert list(cases.index) == ["hit", "miss"]
    assert cases[["u", "v"]].values.tolist() == [[0, 4], [1, 3]]


def test_cases_need_a_candidate():
    edges = scored_edges(small_row(), small_stream())

    with pytest.raises(ValueError, match="no candidate"):
        pick_cases(case_candidates(edges, small_stream(), min_real_edges=99))


def test_case_history_counts_the_real_edges_of_both_nodes_up_to_the_snapshot_of_the_case():
    edges = scored_edges(small_row(), small_stream())
    hit = pick_cases(case_candidates(edges, small_stream(), min_real_edges=2)).loc["hit"]

    history = case_history(hit, small_stream())

    assert list(history.columns) == [1, 2, 3]
    assert history.loc[0].tolist() == [2, 1, 1]
    assert history.loc[4].tolist() == [2, 0, 1]


def test_case_attention_reads_the_weights_the_model_used_at_the_snapshot_of_the_case():
    """Window of 2: at snapshot 4, the second test snapshot, the weights are over 2 and 3."""
    weights = [np.full((6, 2), 0.5), np.array([[0.1 * node, 1 - 0.1 * node] for node in range(6)])]
    miss = pd.Series({"snapshot": 4, "u": 1, "v": 3})

    table = case_attention(miss, weights, first_test_snapshot=3)

    assert list(table.columns) == [2, 3]
    assert table.loc[1].tolist() == pytest.approx([0.1, 0.9])
    assert table.loc[3].tolist() == pytest.approx([0.3, 0.7])


def test_the_heatmap_leaves_missing_cells_blank_and_puts_the_case_nodes_last():
    ranks = pd.DataFrame({6: [0.5, 0.2, 0.9], 7: [0.5, np.nan, 0.1]}, index=[10, 11, 12])
    _, ax = plt.subplots()

    mesh = draw_rank_heatmap(ax, ranks, nodes=[12, 10], last_nodes=[11, 99])

    assert [tick.get_text() for tick in ax.get_yticklabels()] == ["12", "10", "11", "99"]
    cells = np.ma.filled(mesh.get_array().reshape(-1, 2), np.nan)
    rows = [row for row in cells.tolist() if not np.isnan(row).all()]
    assert rows[0] == [0.9, 0.1]
    assert rows[1] == [0.5, 0.5]
    assert rows[2][0] == 0.2 and np.isnan(rows[2][1])
