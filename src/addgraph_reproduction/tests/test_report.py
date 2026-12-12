"""The report on stand-in rows: cells with 5, 3, 1 and 0 seeds, and seeds that do not pair up."""

import json

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from addgraph_reproduction.report import (
    ATTENTION,
    MEAN_POOLING,
    format_rq1,
    format_rq2,
    is_reproduced,
    load_results,
    plot_auc_curves,
    plot_roc,
    report_runs,
    rq1_table,
    rq2_table,
)

matplotlib.use("Agg")

ALL_SEEDS = (1, 2, 3, 4, 5)
ALPHA_1_AUC = {1: 0.8865, 2: 0.8965, 3: 0.8965, 4: 0.8965, 5: 0.9065}


def stand_in_row(dataset, p, seed, branch, auc=0.8, fpr=0.5, epochs=100, curve=None):
    """Minimal result row in the schema of run_experiment.

    AUC per snapshot is `auc` at the last epoch and `auc` - 0.05 at the epochs before it, every
    10 epochs, unless `curve` maps an epoch to another value; pooled AUC is 0.01 below it.
    """
    values = {epoch: auc - 0.05 for epoch in range(10, epochs, 10)} | {epochs: auc} | (curve or {})
    return {
        "config": {
            "dataset": dataset,
            "p": p,
            "seed": seed,
            "branch": branch,
            "epochs": epochs,
            "test_interval": 10,
        },
        "checkpoints": [
            {
                "epoch": epoch,
                "train_loss": 0.0,
                "auc_per_snapshot": [value],
                "auc_mean": value,
                "auc_pooled": value - 0.01,
            }
            for epoch, value in sorted(values.items())
        ],
        "final": {
            "epoch": epochs,
            "fpr_at_recall_0.8": fpr,
            "test_scores": [0.1, 0.4, 0.35, 0.8, 0.3],
            "test_labels": [0, 0, 0, 1, 1],
        },
        "deterministic": True,
        "runtime_seconds": 0.0,
    }


def stand_in_rows():
    """28 rows; on btc_alpha 1% the seed-mean curve peaks at epoch 50, seed 1 alone at epoch 20."""
    rows = []
    for seed, auc in ALPHA_1_AUC.items():
        curve = {50: auc + 0.01} | ({20: 0.99} if seed == 1 else {})
        rows.append(stand_in_row("btc_alpha", 0.01, seed, ATTENTION, auc, fpr=0.2, curve=curve))
    for seed in ALL_SEEDS:
        rows.append(stand_in_row("btc_alpha", 0.01, seed, MEAN_POOLING, fpr=0.3))
        rows.append(stand_in_row("btc_alpha", 0.05, seed, ATTENTION, 0.8403 - 0.0301))
        rows.append(stand_in_row("btc_otc", 0.01, seed, MEAN_POOLING))
    rows.append(stand_in_row("btc_alpha", 0.10, 1, ATTENTION, 0.8498, fpr=0.25))
    rows.append(stand_in_row("btc_alpha", 0.10, 1, MEAN_POOLING, fpr=0.25))
    for seed, fpr in {1: 0.9, 2: 0.3, 3: 0.5}.items():
        rows.append(stand_in_row("btc_otc", 0.05, seed, ATTENTION, fpr=fpr))
    for seed, fpr in {2: 0.4, 3: 0.5, 4: 0.1}.items():
        rows.append(stand_in_row("btc_otc", 0.05, seed, MEAN_POOLING, fpr=fpr))
    return rows


@pytest.fixture
def runs():
    return report_runs(stand_in_rows())


@pytest.fixture
def short_runs():
    """One run per branch that stopped at epoch 4, before the report epoch."""
    return report_runs(
        [
            stand_in_row("btc_alpha", 0.01, 1, branch, epochs=4)
            for branch in (ATTENTION, MEAN_POOLING)
        ]
    )


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_results_load_past_a_cut_line(tmp_path):
    path = tmp_path / "grid.jsonl"
    lines = "".join(json.dumps(row) + "\n" for row in stand_in_rows())
    path.write_text(lines + '{"config": {"dataset"', encoding="utf-8")
    assert len(report_runs(load_results(path))) == 28


def without_mode(row):
    return {name: value for name, value in row.items() if name != "deterministic"}


EXTRA_ROW = stand_in_row("btc_otc", 0.10, 1, ATTENTION)


@pytest.mark.parametrize(
    ("bad_row", "message"),
    [
        (stand_in_row("btc_otc", 0.10, 1, ATTENTION, epochs=50), "2 hyperparameter settings"),
        (stand_in_rows()[0], "two rows for run"),
        (EXTRA_ROW | {"deterministic": False}, "1 of 29 rows not run in deterministic mode"),
        (without_mode(EXTRA_ROW), "1 of 29 rows not run in deterministic mode"),
    ],
    ids=["other-hyperparameters", "duplicate-run", "not-deterministic", "mode-missing"],
)
def test_rows_that_do_not_belong_together_are_rejected(bad_row, message):
    with pytest.raises(ValueError, match=message):
        report_runs([*stand_in_rows(), bad_row])


@pytest.mark.parametrize(
    ("deviation", "reproduced"),
    [(0.03, True), (-0.03, True), (0.8965 - 0.8665, True), (0.0301, False), (-0.030001, False)],
)
def test_reproduced_means_within_0_03_of_taddy(deviation, reproduced):
    assert is_reproduced(deviation) == reproduced


def test_rq1_compares_each_cell_with_taddy_table_3(runs):
    rq1 = rq1_table(runs)
    assert rq1["taddy"].tolist() == [0.8665, 0.8403, 0.8498, 0.8352, 0.8455, 0.8592]
    assert rq1["seeds"].tolist() == [5, 5, 1, 0, 3, 0]
    assert rq1["reproduced"].tolist() == [True, False, True, None, False, None]


def test_rq1_averages_over_seeds_and_takes_the_peak_of_the_mean_curve(runs):
    """Seed 1 alone peaks at 0.99 at epoch 20; the mean over seeds peaks at epoch 50.

    Squared deviations 0.01² + 0.01² over n - 1 = 4 give a std of √0.00005.
    """
    rq1 = rq1_table(runs)
    cell = rq1.loc[("btc_alpha", 0.01)]
    assert cell["auc_mean"] == pytest.approx(0.8965)
    assert cell["auc_std"] == pytest.approx(0.00005**0.5)
    assert cell["deviation"] == pytest.approx(0.03)
    assert cell["peak_epoch"] == 50
    assert cell["peak_mean"] == pytest.approx(0.9065)
    assert cell["pooled_mean"] == pytest.approx(0.8865)
    assert np.isnan(rq1.loc[("btc_alpha", 0.10), "auc_std"])


def test_rq2_compares_only_the_seeds_both_branches_have(runs):
    """btc_otc 5%: seeds 2 and 3 pair up, with differences -0.1 and 0."""
    rq2 = rq2_table(runs)
    assert rq2["pairs"].tolist() == [5, 0, 1, 0, 2, 0]
    cell = rq2.loc[("btc_otc", 0.05)]
    assert (cell["attention_seeds"], cell["mean_pooling_seeds"]) == (3, 3)
    assert cell["paired_seeds"] == [2, 3]
    assert cell["difference_mean"] == pytest.approx(-0.05)
    assert cell["difference_std"] == pytest.approx(0.005**0.5)
    assert (cell["attention_wins"], cell["ties"], cell["mean_pooling_wins"]) == (1, 1, 0)
    assert rq2.loc[("btc_alpha", 0.01), "attention_wins"] == 5


def test_rq1_text_gives_the_verdict_and_the_seeds_behind_it(runs):
    text = format_rq1(rq1_table(runs))
    assert text.iloc[:, -1].tolist() == [
        "reproduced",
        "not reproduced",
        "reproduced (1 of 5 seeds)",
        "—",
        "not reproduced (3 of 5 seeds)",
        "—",
    ]
    assert "±" not in text.loc["btc_alpha 10%"].iloc[1]


def test_cells_without_runs_show_dashes(runs):
    rq1 = format_rq1(rq1_table(runs)).loc["btc_otc 10%"]
    assert rq1["seeds"] == 0 and rq1["TADDY Table 3"] == "0.8592"
    assert set(rq1.drop(["seeds", "TADDY Table 3"])) == {"—"}
    rq2 = format_rq2(rq2_table(runs)).loc["btc_otc 10%"]
    assert rq2.tolist() == ["0 / 0 / 0", "—", "—", "—", "—", "—"]


def seed_lines(fig):
    """Number of seed lines (lines with a gid) in each axes of `fig`."""
    return [sum(line.get_gid() is not None for line in ax.get_lines()) for ax in fig.axes]


def notes(fig):
    """Number of text notes in each axes of `fig`."""
    return [len(ax.texts) for ax in fig.axes]


def test_figures_draw_one_line_per_seed_and_note_the_empty_cells(runs):
    curves, roc = plot_auc_curves(runs), plot_roc(runs)
    assert seed_lines(curves) == [5, 5, 1, 0, 3, 0]
    assert seed_lines(roc) == [10, 5, 2, 5, 6, 0]
    assert notes(curves) == [0, 0, 0, 1, 0, 1]
    assert notes(roc) == [0, 0, 0, 0, 0, 1]


def test_runs_that_stop_before_the_report_epoch_count_as_missing(short_runs):
    assert rq1_table(short_runs)["seeds"].sum() == 0
    assert rq2_table(short_runs)["pairs"].sum() == 0
    assert sum(notes(plot_auc_curves(short_runs))) == 6
    assert sum(notes(plot_roc(short_runs))) == 6
