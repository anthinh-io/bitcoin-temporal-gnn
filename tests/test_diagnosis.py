import json

import numpy as np
import pytest
import torch

from bitcointgnn.config import DIAGNOSIS_DROPOUT, Config
from bitcointgnn.data import load_stream
from bitcointgnn.diagnosis import (
    diagnose_test_snapshots,
    endpoint_profile,
    history_degree,
    trained_state,
    unseen_endpoint_count,
)
from bitcointgnn.experiments import run_experiment
from bitcointgnn.training import EdgeHistory

P = 0.05
SEEN = np.array([True, True, False, True, False])
PAIRS = np.array([[0, 1], [0, 2], [2, 4]])


@pytest.fixture
def replay_config(toy_config):
    """Two epochs with the dropout of the diagnosis and one test phase at the end."""
    return toy_config(p=P, epochs=2, test_interval=2, dropout=DIAGNOSIS_DROPOUT)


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
    every = diagnose_test_snapshots(replay_state, replay_config)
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


@pytest.mark.parametrize("train_mode", [False, True])
def test_every_auc_is_between_0_and_1(replay_config, replay_state, train_mode):
    diagnosis = diagnose_test_snapshots(replay_state, replay_config, train_mode=train_mode)
    aucs = [value for key, value in diagnosis.items() if key.startswith("auc_")]
    assert all(0 <= auc <= 1 for auc in np.hstack(aucs))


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
