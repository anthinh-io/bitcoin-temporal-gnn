"""Draw the result figures of the report, with Vietnamese labels, from the result file of the grid.

Same curves as `plot_auc_curves` and `plot_roc` of addgraph_reproduction.report, which label them in
English for the notebook. Nothing is trained or scored.

Usage: uv run python tools/plot_report_figures.py GRID.jsonl [OUTPUT_DIR]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from addgraph_reproduction.report import (
    ATTENTION,
    MEAN_POOLING,
    RECALL_TARGET,
    REPORT_BRANCHES,
    REPORT_DATASETS,
    REPORT_PERCENTS,
    REPORT_SEED_COUNT,
    TADDY_AUC,
    auc_curve,
    cell_runs,
    load_results,
    report_runs,
)
from sklearn.metrics import roc_curve

FIGURE_DIR = Path(__file__).resolve().parents[1] / "docs" / "figures"
BLUE, ORANGE, RED = "#257de0", "#f47230", "#ec4647"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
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
DATASET_LABELS = {"btc_alpha": "Bitcoin-Alpha", "btc_otc": "Bitcoin-OTC"}
BRANCH_STYLES = {ATTENTION: ("Contextual attention", BLUE), MEAN_POOLING: ("Mean pooling", ORANGE)}


def decimal_comma(value, _=None):
    return f"{value:g}".replace(".", ",")


def check_complete(runs):
    """Raise ValueError unless every cell has all its seeds, as the labels of the figures say."""
    for dataset in REPORT_DATASETS:
        for p in REPORT_PERCENTS:
            for branch in REPORT_BRANCHES:
                count = len(cell_runs(runs, dataset, p, branch))
                if count != REPORT_SEED_COUNT:
                    raise ValueError(f"{dataset} {p} {branch}: {count} of {REPORT_SEED_COUNT} seeds")


def draw_cells(draw_cell, xlabel, ylabel):
    """2 × 3 figure, datasets by percents of Injected anomalies, with one legend for all axes.

    `draw_cell(ax, dataset, p)` draws the curves of one cell.
    """
    fig, axes = plt.subplots(
        len(REPORT_DATASETS),
        len(REPORT_PERCENTS),
        figsize=(9, 6),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    for row, dataset in zip(axes, REPORT_DATASETS):
        for ax, p in zip(row, REPORT_PERCENTS):
            draw_cell(ax, dataset, p)
            ax.set_title(f"{DATASET_LABELS[dataset]}, {p:.0%}")
            ax.set_ylim(0, 1.02)
            ax.xaxis.set_major_formatter(decimal_comma)
            ax.yaxis.set_major_formatter(decimal_comma)
        row[0].set_ylabel(ylabel)
    for ax in axes[-1]:
        ax.set_xlabel(xlabel)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside lower center", ncols=len(labels), frameon=False,
        labelcolor=MUTED,
    )
    return fig


def auc_figure(runs):
    """AUC of the contextual attention version by epoch: every seed, their mean, two references."""

    def draw_cell(ax, dataset, p):
        curve = auc_curve(cell_runs(runs, dataset, p, ATTENTION))
        for number, seed in enumerate(curve.columns):
            ax.plot(
                curve.index, curve[seed], color=BLUE, linewidth=0.8, alpha=0.45,
                label="Từng seed" if number == 0 else None,
            )
        ax.plot(
            curve.index, curve.mean(axis=1), color=BLUE, linewidth=2.2,
            label=f"Trung bình {REPORT_SEED_COUNT} seed",
        )
        ax.axhline(
            TADDY_AUC[(dataset, p)], color=RED, linestyle="--", linewidth=1.4,
            label="AddGraph, bài TADDY công bố",
        )
        ax.axhline(0.5, color=MUTED, linestyle=":", linewidth=1.2, label="Mức ngẫu nhiên")

    return draw_cells(draw_cell, "Epoch", "AUC")


def roc_figure(runs):
    """ROC curve of every seed at the last epoch, both versions, over all test Edges of the run."""

    def draw_cell(ax, dataset, p):
        for branch, (label, color) in BRANCH_STYLES.items():
            for number, row in enumerate(cell_runs(runs, dataset, p, branch).values()):
                fpr, tpr, _ = roc_curve(row["final"]["test_labels"], row["final"]["test_scores"])
                ax.plot(
                    fpr, tpr, color=color, linewidth=0.9, alpha=0.7,
                    label=label if number == 0 else None,
                )
        ax.plot([0, 1], [0, 1], color=MUTED, linestyle=":", linewidth=1.2, label="Mức ngẫu nhiên")
        ax.axhline(
            RECALL_TARGET, color=MUTED, linestyle="--", linewidth=1,
            label=f"Recall {decimal_comma(RECALL_TARGET)}",
        )

    return draw_cells(draw_cell, "FPR", "TPR (recall)")


def main(argv=None):
    """Write both figures; returns the exit code, 2 when the arguments are wrong."""
    arguments = sys.argv[1:] if argv is None else argv
    if len(arguments) not in (1, 2):
        print("usage: plot_report_figures.py GRID.jsonl [OUTPUT_DIR]", file=sys.stderr)
        return 2
    runs = report_runs(load_results(arguments[0]))
    check_complete(runs)
    output = Path(arguments[1]) if len(arguments) == 2 else FIGURE_DIR
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for name, draw in (("auc-by-epoch.png", auc_figure), ("roc-curves.png", roc_figure)):
            fig = draw(runs)
            fig.savefig(output / name, dpi=200, facecolor="white", bbox_inches="tight")
            plt.close(fig)
            print(output / name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
