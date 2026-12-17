"""Figures 1 to 8 of the notebook. Every function returns the matplotlib Figure."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import roc_curve

from bitcointgnn.bitcoin_stats import (
    CLUSTER_SEEDS,
    degrees,
    monthly_activity,
    monthly_edges,
    share_at_least,
)
from bitcointgnn.report import (
    ATTENTION,
    CASE_DATASET,
    MEAN_POOLING,
    RECALL_TARGET,
    REPORT_DATASETS,
    REPORT_PERCENTS,
    TADDY_AUC,
    auc_curve,
    case_nodes,
    case_study,
    cell_runs,
    draw_rank_heatmap,
    jumping_nodes,
    node_ranks,
    snapshot_auc,
)
from bitcointgnn.tables import BRANCH_LABELS, DATASET_LABELS

BLUE, ORANGE, RED = "#257de0", "#f47230", "#ec4647"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BRANCH_COLORS = {ATTENTION: BLUE, MEAN_POOLING: ORANGE}
STYLE = {
    "axes.axisbelow": True,
    "axes.edgecolor": GRID,
    "axes.grid": True,
    "axes.labelcolor": MUTED,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.titlecolor": INK,
    "axes.titlelocation": "left",
    "font.size": 10,
    "grid.color": GRID,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
}


def styled(draw):
    """Run `draw` with STYLE, leaving the matplotlib settings of the session alone."""

    def wrapper(*args):
        with plt.rc_context(STYLE):
            return draw(*args)

    wrapper.__name__, wrapper.__doc__ = draw.__name__, draw.__doc__
    return wrapper


def thousands(value, _=None):
    return f"{value:,.0f}"


def plain(value, _=None):
    return f"{value:g}"


def dataset_axes(rows=1, columns=2, figsize=(9, 3.4), **options):
    """Figure with one axes per dataset, titled with its name, as (figure, {dataset: axes})."""
    fig, axes = plt.subplots(rows, columns, figsize=figsize, layout="constrained", **options)
    panels = dict(zip(REPORT_DATASETS, axes, strict=True))
    for dataset, ax in panels.items():
        ax.set_title(DATASET_LABELS[dataset])
    return fig, panels


@styled
def degree_figure(ratings):
    """Figure 1: share of the nodes with at least k Ratings received or given, log axes."""
    fig, panels = dataset_axes(sharex=True, sharey=True)
    for dataset, ax in panels.items():
        degree = degrees(ratings[dataset])
        for kind, label, color, line in (
            ("in", "In-degree", BLUE, "-"),
            ("out", "Out-degree", ORANGE, "--"),
        ):
            share = 100 * share_at_least(degree[kind])
            ax.plot(share.index, share, color=color, linestyle=line, linewidth=2, label=label)
        ax.set(xscale="log", yscale="log", xlabel="Degree k")
        ax.xaxis.set_major_formatter(thousands)
        ax.yaxis.set_major_formatter(plain)
    first = panels[REPORT_DATASETS[0]]
    first.set_ylabel("Share of nodes with degree ≥ k (%)")
    first.legend(frameon=False, loc="lower left", labelcolor=MUTED)
    return fig


@styled
def monthly_activity_figure(ratings):
    """Figure 2: Ratings and new nodes of each month."""
    fig, panels = dataset_axes(sharex=True, sharey=True)
    for dataset, ax in panels.items():
        activity = monthly_activity(ratings[dataset])
        for kind, label, color, line in (
            ("ratings", "Ratings", BLUE, "-"),
            ("new_nodes", "New nodes", ORANGE, "--"),
        ):
            ax.plot(
                activity.index.to_timestamp(),
                activity[kind],
                color=color,
                linestyle=line,
                linewidth=1.8,
                label=label,
            )
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(thousands)
        ax.grid(False, axis="x")
    panels[REPORT_DATASETS[0]].set_ylabel("Count")
    panels[REPORT_DATASETS[-1]].legend(frameon=False, loc="upper right", labelcolor=MUTED)
    return fig


@styled
def new_edges_figure(ratings, snapshots):
    """Figure 3: new Edges of each month, with the day each snapshot starts."""
    fig, panels = dataset_axes(2, 1, figsize=(9, 5.6), sharex=True, sharey=True)
    for dataset, ax in panels.items():
        new_edges = monthly_edges(ratings[dataset])
        ax.bar(new_edges.index.to_timestamp(), new_edges, width=26, align="edge", color=BLUE)
        stats = snapshots[dataset]
        starts = pd.to_datetime(stats["first"])
        first_test = stats.index[stats["part"] == "test"][0]
        for label, days, color, line in (
            ("Snapshot start", starts.drop([1, first_test]), MUTED, ":"),
            ("Test set start", starts.loc[[first_test]], RED, "-"),
        ):
            for position, day in enumerate(days):
                ax.axvline(
                    day,
                    color=color,
                    linestyle=line,
                    linewidth=1.3,
                    label=label if position == 0 else None,
                )
        ax.set_ylabel("New edges")
        ax.yaxis.set_major_formatter(thousands)
        ax.grid(False, axis="x")
    panels[REPORT_DATASETS[0]].legend(frameon=False, loc="upper right", labelcolor=MUTED)
    return fig


@styled
def cluster_figure(clusters):
    """Figure 4: nodes of each of the 42 clusters for the first seed, log axis."""
    fig, panels = dataset_axes(sharex=True, sharey=True)
    for dataset, ax in panels.items():
        sizes = clusters[dataset][CLUSTER_SEEDS[0]]["sizes"]
        ax.bar(range(1, len(sizes) + 1), sizes, width=0.8, color=BLUE)
        ax.set(yscale="log", xlabel="Cluster (largest to smallest)")
        ax.set_xticks([1, 10, 20, 30, len(sizes)])
        ax.yaxis.set_major_formatter(thousands)
        ax.grid(False, axis="x")
    panels[REPORT_DATASETS[0]].set_ylabel("Nodes")
    return fig


def draw_cells(draw_cell, xlabel, ylabel, sharex=True):
    """2 × 3 figure, datasets by percents of Injected anomalies, with one legend for all axes.

    `draw_cell(ax, dataset, p)` draws the curves of one cell.
    """
    fig, axes = plt.subplots(
        len(REPORT_DATASETS),
        len(REPORT_PERCENTS),
        figsize=(9, 6),
        sharex=sharex,
        sharey=True,
        layout="constrained",
    )
    for row, dataset in zip(axes, REPORT_DATASETS, strict=True):
        for ax, p in zip(row, REPORT_PERCENTS, strict=True):
            draw_cell(ax, dataset, p)
            ax.set_title(f"{DATASET_LABELS[dataset]}, {p:.0%}")
            ax.set_ylim(0, 1.02)
        row[0].set_ylabel(ylabel)
    for ax in axes[-1]:
        ax.set_xlabel(xlabel)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncols=len(labels),
        frameon=False,
        labelcolor=MUTED,
    )
    return fig


@styled
def auc_figure(runs):
    """Figure 5: AUC of the attention branch by epoch, every seed and their mean."""

    def draw_cell(ax, dataset, p):
        curve = auc_curve(cell_runs(runs, dataset, p, ATTENTION))
        for position, seed in enumerate(curve.columns):
            ax.plot(
                curve.index,
                curve[seed],
                color=BLUE,
                linewidth=0.8,
                alpha=0.45,
                label="Each seed" if position == 0 else None,
            )
        ax.plot(curve.index, curve.mean(axis=1), color=BLUE, linewidth=2.2, label="Mean")
        ax.axhline(
            TADDY_AUC[(dataset, p)],
            color=RED,
            linestyle="--",
            linewidth=1.4,
            label="AddGraph (reported by TADDY)",
        )
        ax.axhline(0.5, color=MUTED, linestyle=":", linewidth=1.2, label="Random")

    return draw_cells(draw_cell, "Epoch", "AUC")


@styled
def snapshot_auc_figure(runs):
    """Figure 6: AUC of each test snapshot at the last epoch, seed mean and one std band."""

    def draw_cell(ax, dataset, p):
        for branch, label in BRANCH_LABELS.items():
            table, color = snapshot_auc(runs, dataset, p, branch), BRANCH_COLORS[branch]
            low, high = (table["auc_mean"] + side * table["auc_std"] for side in (-1, 1))
            ax.fill_between(table.index, low, high, color=color, alpha=0.18, linewidth=0)
            ax.plot(
                table.index,
                table["auc_mean"],
                color=color,
                linewidth=2,
                marker="o",
                markersize=5,
                label=label,
            )
        ax.axhline(0.5, color=MUTED, linestyle=":", linewidth=1.2, label="Random")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    return draw_cells(draw_cell, "Snapshot", "AUC", sharex="row")


@styled
def roc_figure(runs):
    """Figure 7: ROC curve of every seed at the last epoch, over all test Edges of the run."""

    def draw_cell(ax, dataset, p):
        for branch, label in BRANCH_LABELS.items():
            for position, row in enumerate(cell_runs(runs, dataset, p, branch).values()):
                fpr, tpr, _ = roc_curve(row["final"]["test_labels"], row["final"]["test_scores"])
                ax.plot(
                    fpr,
                    tpr,
                    color=BRANCH_COLORS[branch],
                    linewidth=0.9,
                    alpha=0.7,
                    label=label if position == 0 else None,
                )
        ax.plot([0, 1], [0, 1], color=MUTED, linestyle=":", linewidth=1.2, label="Random")
        ax.axhline(
            RECALL_TARGET,
            color=MUTED,
            linestyle="--",
            linewidth=1,
            label=f"TPR = {RECALL_TARGET}",
        )

    return draw_cells(draw_cell, "FPR", "TPR")


@styled
def heatmap_figure(runs, streams):
    """Figure 8: highest rank of the Edges at each node by test snapshot.

    Rows are the 25 nodes with the largest jump, then the nodes of the two cases on Bitcoin-OTC.
    """
    study = case_study(runs, streams)
    fig, panels = dataset_axes(figsize=(9, 7.5))
    for dataset, ax in panels.items():
        ranks = node_ranks(study.edges[dataset])
        last_nodes = case_nodes(study.cases) if dataset == CASE_DATASET else []
        mesh = draw_rank_heatmap(ax, ranks, list(jumping_nodes(ranks).index), last_nodes)
        ax.set_xlabel("Snapshot")
    panels[REPORT_DATASETS[0]].set_ylabel("Node")
    bar = fig.colorbar(mesh, ax=np.array(list(panels.values())), aspect=40)
    bar.set_label("Rank")
    bar.outline.set_visible(False)
    return fig
