"""The text on every figure of the notebook."""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pytest

from bitcointgnn import figures
from bitcointgnn.artifacts import load_report_data, load_snapshots
from bitcointgnn.bitcoin_stats import load_ratings

matplotlib.use("Agg")

RESULTS = Path(__file__).resolve().parents[1] / "results"


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def texts(fig):
    """Axis titles, x labels, y labels and legend entries of `fig`, empty ones left out."""
    legends = [*fig.legends, *(ax.get_legend() for ax in fig.axes)]
    return {
        "titles": [ax.get_title(loc="left") for ax in fig.axes if ax.get_title(loc="left")],
        "x": sorted({ax.get_xlabel() for ax in fig.axes} - {""}),
        "y": sorted({ax.get_ylabel() for ax in fig.axes} - {""}),
        "legend": [text.get_text() for legend in legends if legend for text in legend.get_texts()],
    }


BOTH = ["Bitcoin-Alpha", "Bitcoin-OTC"]
CELLS = [f"{name}, {percent}" for name in BOTH for percent in ("1%", "5%", "10%")]


@pytest.mark.network
@pytest.mark.parametrize(
    ("draw", "x", "y", "legend"),
    [
        (
            figures.degree_figure,
            ["Degree k"],
            ["Share of nodes with degree ≥ k (%)"],
            ["In-degree", "Out-degree"],
        ),
        (figures.monthly_activity_figure, [], ["Count"], ["Ratings", "New nodes"]),
        (
            lambda ratings: figures.new_edges_figure(ratings, load_snapshots(RESULTS)),
            [],
            ["New edges"],
            ["Snapshot start", "Test set start"],
        ),
    ],
)
def test_the_data_figures_carry_their_labels(draw, x, y, legend):
    ratings = {dataset: load_ratings(dataset) for dataset in ("btc_alpha", "btc_otc")}
    assert texts(draw(ratings)) == {"titles": BOTH, "x": x, "y": y, "legend": legend}


def test_the_cluster_figure_carries_its_labels(shipped_clusters):
    assert texts(figures.cluster_figure(shipped_clusters)) == {
        "titles": BOTH,
        "x": ["Cluster (largest to smallest)"],
        "y": ["Nodes"],
        "legend": [],
    }


@pytest.mark.parametrize(
    ("draw", "x", "y", "legend", "lines"),
    [
        (
            figures.auc_figure,
            "Epoch",
            "AUC",
            ["Each seed", "Mean", "AddGraph (reported by TADDY)", "Random"],
            8,
        ),
        (
            figures.snapshot_auc_figure,
            "Snapshot",
            "AUC",
            ["Contextual attention", "Mean pooling", "Random"],
            3,
        ),
        (
            figures.roc_figure,
            "FPR",
            "TPR",
            ["Contextual attention", "Mean pooling", "Random", "TPR = 0.8"],
            12,
        ),
    ],
)
def test_the_result_figures_carry_their_labels(shipped_runs, draw, x, y, legend, lines):
    fig = draw(shipped_runs)
    assert texts(fig) == {"titles": CELLS, "x": [x], "y": [y], "legend": legend}
    assert [len(ax.get_lines()) for ax in fig.axes] == [lines] * 6


def test_the_heatmap_shows_25_nodes_and_the_four_nodes_of_the_cases():
    data = load_report_data(RESULTS)
    fig = figures.heatmap_figure(data.runs, data.streams)
    assert texts(fig) == {"titles": BOTH, "x": ["Snapshot"], "y": ["Node", "Rank"], "legend": []}
    alpha, otc = ([label.get_text() for label in ax.get_yticklabels()] for ax in fig.axes[:2])
    assert (len(alpha), alpha[0]) == (25, "1")
    assert (len(otc), otc[-4:]) == (29, ["1909", "3623", "60", "2255"])
