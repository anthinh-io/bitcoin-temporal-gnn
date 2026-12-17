"""Every table of the notebook against the numbers of the report; table_6.csv is its Table 5.6."""

from pathlib import Path

import pandas as pd
import pytest

from bitcointgnn import tables
from bitcointgnn.artifacts import load_report_data, load_snapshots
from bitcointgnn.bitcoin_stats import load_ratings
from bitcointgnn.report import (
    ATTENTION,
    INTERPRETATION_PERCENT,
    INTERPRETATION_SEED,
    case_study,
    checkpoint_at,
)

EXPECTED = Path(__file__).parent / "expected"
RESULTS = Path(__file__).resolve().parents[1] / "results"


def assert_matches_the_report(table, number):
    expected = pd.read_csv(EXPECTED / f"table_{number}.csv", dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(table, expected, check_dtype=False)


@pytest.mark.network
def test_the_dataset_table_matches_the_report():
    ratings = {dataset: load_ratings(dataset) for dataset in ("btc_alpha", "btc_otc")}
    assert_matches_the_report(tables.dataset_table(ratings), 1)


def test_the_snapshot_tables_match_the_report_on_any_machine():
    """From the saved statistics: the order of Ratings with equal times depends on the CPU."""
    snapshots = load_snapshots(RESULTS)
    assert_matches_the_report(tables.snapshot_table(snapshots["btc_alpha"]), 2)
    assert_matches_the_report(tables.snapshot_table(snapshots["btc_otc"]), 3)


def test_the_cluster_and_hyperparameter_tables_match_the_report(shipped_clusters):
    assert_matches_the_report(tables.cluster_table(shipped_clusters), 4)
    assert_matches_the_report(tables.hyperparameter_table(), 5)


def test_the_result_tables_match_the_report(shipped_runs):
    assert_matches_the_report(tables.auc_table(shipped_runs), 6)
    assert_matches_the_report(tables.fpr_table(shipped_runs), 7)


@pytest.fixture(scope="module")
def data():
    return load_report_data(RESULTS)


def test_the_discussion_tables_match_the_report(data):
    cases = case_study(data.runs, data.streams).cases
    assert_matches_the_report(tables.case_table(cases), 8)
    assert_matches_the_report(tables.case_history_table(cases, data.streams["btc_otc"]), 9)
    assert_matches_the_report(tables.case_attention_table(cases, data.attention_weights), 10)
    assert_matches_the_report(tables.gcn_input_table(data.diagnosis), 11)


def test_the_numbers_in_the_text_match_the_report(data):
    assert f"{data.dropout_auc:.2f}" == "0.43"
    study = case_study(data.runs, data.streams)
    auc, candidates = {}, {}
    for dataset in data.streams:
        run = data.runs[(dataset, INTERPRETATION_PERCENT, INTERPRETATION_SEED, ATTENTION)]
        auc[dataset] = f"{checkpoint_at(run, 100)['auc_mean']:.4f}"
        ranks = study.candidates[dataset]["rank"]
        candidates[dataset] = (len(ranks), int((ranks >= 0.95).sum()))
    assert auc == {"btc_alpha": "0.6985", "btc_otc": "0.7924"}
    assert candidates == {"btc_alpha": (42, 4), "btc_otc": (41, 4)}
