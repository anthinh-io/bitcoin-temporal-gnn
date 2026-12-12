import json
import os

import numpy as np
import pytest
import torch
from addgraph_reproduction.config import DIAGNOSIS_DROPOUT, Config
from addgraph_reproduction.data import load_stream
from addgraph_reproduction.diagnosis import (
    at_epoch,
    diagnose_first_test_snapshot,
    diagnose_test_snapshots,
    dropout_evidence,
    endpoint_profile,
    epoch_trace,
    history_degree,
    repeat_runs,
    repeat_spread,
    trace_table,
    train_separation,
    trained_state,
    unseen_endpoint_count,
)
from addgraph_reproduction.environment import CUBLAS_WORKSPACE_ENV
from addgraph_reproduction.experiments import run_experiment
from addgraph_reproduction.training import EdgeHistory

P = 0.05
SEEN = np.array([True, True, False, True, False])
PAIRS = np.array([[0, 1], [0, 2], [2, 4]])


@pytest.fixture
def replay_config(toy_config):
    """Two epochs with the dropout of the diagnosis and one test phase at the end."""
    return toy_config(p=P, epochs=2, test_interval=2, dropout=DIAGNOSIS_DROPOUT)


@pytest.fixture
def trace_config(toy_config):
    """Four epochs with a test phase at epochs 2 and 4."""
    return toy_config(p=P, epochs=4, test_interval=2)


@pytest.fixture
def replay_state(replay_config, longer_toy_data_dir, single_thread):
    return trained_state(replay_config, "cpu", longer_toy_data_dir)


def test_the_baseline_score_counts_the_unseen_endpoints():
    assert unseen_endpoint_count(PAIRS, SEEN).tolist() == [0, 1, 2]


def test_the_endpoint_profile_averages_over_every_endpoint():
    """3 of the 6 endpoints are unseen; their degrees are 2, 1, 2, 0, 0, 0."""
    profile = endpoint_profile(PAIRS, SEEN, np.array([2, 1, 0, 3, 0]))
    assert profile == pytest.approx({"unseen_fraction": 0.5, "mean_degree": 5 / 6})


def test_the_degree_counts_distinct_neighbours():
    """The four rows hold two Edges, 0-1 and 1-2."""
    history = EdgeHistory(4)
    history.add(np.array([[0, 1], [1, 0], [1, 2], [0, 1]]))
    assert history_degree(history).tolist() == [1, 2, 1, 0]
    assert history_degree(EdgeHistory(3)).tolist() == [0, 0, 0]


def test_the_diagnosis_starts_from_the_test_phase_state_of_the_run(
    replay_config, replay_state, longer_toy_data_dir
):
    """Only snapshot 1 is comparable: the run trains on each test snapshot after scoring it."""
    run = run_experiment(replay_config, device="cpu", data_dir=longer_toy_data_dir)
    checkpoint = run["checkpoints"][-1]
    first = diagnose_first_test_snapshot(replay_config, "cpu", longer_toy_data_dir)
    every = diagnose_test_snapshots(replay_state, replay_config)
    assert first["auc_anomaly_vs_real"] == checkpoint["auc_per_snapshot"][0]
    assert every["auc_anomaly_vs_real_per_snapshot"][0] == checkpoint["auc_per_snapshot"][0]
    assert replay_state.train_loss == pytest.approx(checkpoint["train_loss"])


@pytest.mark.parametrize(("limit", "expected"), [({"n_snapshots": 1}, 1), ({}, 2)])
def test_the_groups_cover_every_edge_of_the_diagnosed_snapshots(
    replay_config, replay_state, longer_toy_data_dir, limit, expected
):
    stream = load_stream("btc_alpha", P, replay_config.seed, longer_toy_data_dir)
    assert len(stream.test_snapshots) == 2
    labels = np.concatenate([labels for _, labels in stream.test_snapshots[:expected]])
    diagnosis = diagnose_test_snapshots(replay_state, replay_config, **limit)
    counts = {group: values["count"] for group, values in diagnosis["groups"].items()}
    assert diagnosis["snapshots"] == expected
    assert len(diagnosis["auc_anomaly_vs_real_per_snapshot"]) == expected
    assert counts["anomaly"] == int(np.sum(labels)) > 0
    assert counts["real"] == counts["negative"] == len(labels) - counts["anomaly"]


def test_a_train_mode_pass_changes_the_scores_and_not_the_state(replay_config, replay_state):
    before = diagnose_test_snapshots(replay_state, replay_config)
    with_dropout = diagnose_test_snapshots(replay_state, replay_config, train_mode=True)
    after = diagnose_test_snapshots(replay_state, replay_config)
    assert with_dropout["auc_anomaly_vs_real"] != before["auc_anomaly_vs_real"]
    assert json.dumps(after) == json.dumps(before)


def test_the_dropout_evidence_puts_each_measurement_in_its_row(replay_config, replay_state):
    evidence = dropout_evidence(replay_state, replay_config)
    test = diagnose_test_snapshots(replay_state, replay_config)
    dropout_on = diagnose_test_snapshots(replay_state, replay_config, train_mode=True)
    train = train_separation(replay_state, replay_config)
    assert evidence.to_dict() == {
        "train loss, last epoch": replay_state.train_loss,
        "train, Negative sample vs real Edge": train["eval"]["auc_negative_vs_real_mean"],
        "train, Negative sample vs real Edge, dropout on": train["train"][
            "auc_negative_vs_real_mean"
        ],
        "test, Negative sample vs real Edge": test["auc_negative_vs_real"],
        "test, Negative sample vs real Edge, dropout on": dropout_on["auc_negative_vs_real"],
        "test, Injected anomaly vs real Edge": test["auc_anomaly_vs_real"],
        "test, Injected anomaly vs real Edge, dropout on": dropout_on["auc_anomaly_vs_real"],
        "first test snapshot, Injected anomaly vs real Edge": test[
            "auc_anomaly_vs_real_per_snapshot"
        ][0],
        "test, unseen endpoint baseline": test["auc_unseen_endpoint_baseline"],
    }


def test_without_dropout_the_evidence_is_the_same_in_both_modes(
    toy_config, longer_toy_data_dir, single_thread
):
    """With dropout 0 there is nothing to switch on, so each "dropout on" row repeats its pair."""
    config = toy_config(p=P, epochs=2, test_interval=2, dropout=0.0)
    evidence = dropout_evidence(trained_state(config, "cpu", longer_toy_data_dir), config)
    pairs = [name for name in evidence.index if name.endswith(", dropout on")]
    assert len(pairs) == 3
    for name in pairs:
        assert evidence[name] == evidence[name.removesuffix(", dropout on")]


@pytest.mark.parametrize("train_mode", [False, True])
def test_every_auc_is_between_0_and_1(replay_config, replay_state, train_mode):
    diagnosis = diagnose_test_snapshots(replay_state, replay_config, train_mode=train_mode)
    aucs = [value for key, value in diagnosis.items() if key.startswith("auc_")]
    assert all(0 <= auc <= 1 for auc in np.hstack(aucs))


def test_repeated_cpu_runs_have_no_spread(trace_config, longer_toy_data_dir, single_thread):
    runs = repeat_runs(
        trace_config, 2, deterministic=False, device="cpu", data_dir=longer_toy_data_dir
    )
    assert runs[0]["epochs"] == [2, 4]
    assert runs[0]["auc_mean"] == runs[1]["auc_mean"]
    assert (repeat_spread(runs)["range"] == 0).all()


def test_the_spread_is_taken_over_the_runs_at_each_epoch():
    """Epoch 2 has AUC 0.4 and 0.6: mean 0.5, sample std sqrt(0.02), range 0.2."""
    runs = [{"epochs": [2, 4], "auc_mean": [0.4, 0.7]}, {"epochs": [2, 4], "auc_mean": [0.6, 0.7]}]
    spread = repeat_spread(runs)
    assert spread.index.tolist() == [2, 4]
    assert spread.loc[2].to_dict() == pytest.approx(
        {"mean": 0.5, "std": 0.02**0.5, "min": 0.4, "max": 0.6, "range": 0.2}
    )
    assert spread.loc[4, "range"] == 0


def test_deterministic_cpu_runs_stay_close_and_restore_the_settings(
    trace_config, longer_toy_data_dir, single_thread
):
    workspace = os.environ.get(CUBLAS_WORKSPACE_ENV)
    default, deterministic = (
        repeat_runs(trace_config, 1, mode, "cpu", longer_toy_data_dir)[0] for mode in (False, True)
    )
    assert deterministic["auc_mean"] == pytest.approx(default["auc_mean"], abs=1e-3)
    assert not torch.are_deterministic_algorithms_enabled()
    assert os.environ.get(CUBLAS_WORKSPACE_ENV) == workspace


def test_the_trace_has_the_test_auc_of_the_run_at_each_epoch(
    trace_config, longer_toy_data_dir, single_thread
):
    run = run_experiment(trace_config, "cpu", data_dir=longer_toy_data_dir)
    trace = epoch_trace(trace_config, every=2, device="cpu", data_dir=longer_toy_data_dir)
    assert [row["epoch"] for row in trace] == [2, 4]
    for row, point in zip(trace, run["checkpoints"], strict=True):
        assert row["test_auc_mean"] == point["auc_mean"]
        assert row["test_auc_pooled"] == point["auc_pooled"]


def test_the_last_trace_row_equals_a_separate_diagnosis_at_that_epoch(
    trace_config, longer_toy_data_dir, single_thread
):
    """So measuring at epoch 2 left the training that follows untouched."""
    last = epoch_trace(trace_config, every=2, device="cpu", data_dir=longer_toy_data_dir)[-1]
    config = at_epoch(trace_config, 4)
    state = trained_state(config, "cpu", longer_toy_data_dir)
    frozen = diagnose_test_snapshots(state, config)
    separation = train_separation(state, config)
    assert last["frozen_auc"] == frozen["auc_anomaly_vs_real"]
    assert (
        last["frozen_auc_without_anomalies_in_gcn"]
        == frozen["auc_anomaly_vs_real_without_anomalies_in_gcn"]
    )
    assert last["train_auc_negative_vs_real"] == separation["eval"]["auc_negative_vs_real_mean"]
    assert last["train_loss"] == pytest.approx(state.train_loss)


def test_the_trace_rejects_epochs_that_are_not_a_multiple_of_every(trace_config):
    with pytest.raises(ValueError, match="multiple"):
        epoch_trace(trace_config, every=3)


@pytest.mark.gpu
@pytest.mark.network
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_the_trained_state_repeats_exactly_on_the_gpu(tmp_path):
    """On the real btc_alpha: a toy graph could hide nondeterministic GPU kernels."""
    config = Config(dataset="btc_alpha", p=0.01, seed=1, branch="attention", epochs=30)
    first, second = (trained_state(config, "cuda", tmp_path) for _ in range(2))
    assert first.train_loss == second.train_loss
    second_weights = second.model.state_dict()
    for name, weight in first.model.state_dict().items():
        assert torch.equal(weight, second_weights[name]), name


@pytest.mark.gpu
@pytest.mark.network
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_the_scoring_of_a_trained_state_repeats_exactly_on_the_gpu(tmp_path):
    config = Config(
        dataset="btc_alpha",
        p=0.01,
        seed=1,
        branch="attention",
        epochs=30,
        dropout=DIAGNOSIS_DROPOUT,
    )
    state = trained_state(config, "cuda", tmp_path)
    for train_mode in (False, True):
        first, *others = (
            diagnose_test_snapshots(state, config, train_mode=train_mode) for _ in range(4)
        )
        assert all(other == first for other in others), f"train_mode={train_mode}"
    first, *others = (train_separation(state, config) for _ in range(4))
    assert all(other == first for other in others)


@pytest.mark.gpu
@pytest.mark.network
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_the_epoch_trace_repeats_exactly_on_the_gpu(tmp_path):
    config = Config(dataset="btc_alpha", p=0.01, seed=1, branch="attention", epochs=30)
    first, second = (epoch_trace(config, device="cuda", data_dir=tmp_path) for _ in range(2))
    assert first == second


def test_the_trace_table_has_one_row_per_run_and_epoch():
    traces = {
        ("btc_alpha", 0.01, 1): [{"epoch": 2, "frozen_auc": 0.4}, {"epoch": 4, "frozen_auc": 0.5}],
        ("btc_otc", 0.1, 2): [{"epoch": 2, "frozen_auc": 0.6}],
    }
    assert trace_table(traces).to_dict(orient="records") == [
        {"dataset": "btc_alpha", "p": 0.01, "seed": 1, "epoch": 2, "frozen_auc": 0.4},
        {"dataset": "btc_alpha", "p": 0.01, "seed": 1, "epoch": 4, "frozen_auc": 0.5},
        {"dataset": "btc_otc", "p": 0.1, "seed": 2, "epoch": 2, "frozen_auc": 0.6},
    ]
