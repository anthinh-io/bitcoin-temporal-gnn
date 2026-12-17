import json
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

from bitcointgnn.config import BRANCHES, Config
from bitcointgnn.data import anomaly_generation
from bitcointgnn.evaluation import fpr_at_recall
from bitcointgnn.experiments import (
    config_key,
    grid_configs,
    read_rows,
    results_path,
    run_experiment,
    run_grid,
)

P = 0.05
GRID = grid_configs(datasets=("btc_alpha",), seeds=(1, 2, 3), percents={"attention": (0.01,)})


def smoke_config(branch, **overrides):
    fields = {"hidden_dim": 8, "epochs": 4, "test_interval": 2, **overrides}
    return Config(dataset="btc_alpha", p=P, seed=1, branch=branch, **fields)


@pytest.fixture(scope="module")
def smoke_rows(toy_data_dir):
    """One result row per branch, after a JSON round trip."""
    rows = {
        branch: run_experiment(smoke_config(branch), device="cpu", data_dir=toy_data_dir)
        for branch in BRANCHES
    }
    return json.loads(json.dumps(rows))


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_row_holds_the_config_checkpoints_and_final_scores(smoke_rows, branch):
    row = smoke_rows[branch]
    assert set(row) == {
        "config",
        "checkpoints",
        "final",
        "env",
        "deterministic",
        "device",
        "runtime_seconds",
    }
    assert row["config"] == smoke_config(branch).to_dict()
    assert [point["epoch"] for point in row["checkpoints"]] == [2, 4]
    for point in row["checkpoints"]:
        assert set(point) == {"epoch", "train_loss", "auc_per_snapshot", "auc_mean", "auc_pooled"}
        assert len(point["auc_per_snapshot"]) == 1
        aucs = [*point["auc_per_snapshot"], point["auc_mean"], point["auc_pooled"]]
        assert all(0 <= auc <= 1 for auc in aucs)
    final = row["final"]
    assert set(final) == {"epoch", "fpr_at_recall_0.8", "test_scores", "test_labels"}
    assert final["epoch"] == 4
    assert len(final["test_scores"]) == len(final["test_labels"]) == 1000


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_metrics_can_be_recomputed_from_the_row(smoke_rows, branch):
    row = smoke_rows[branch]
    scores = np.array(row["final"]["test_scores"])
    labels = np.array(row["final"]["test_labels"])
    assert 0 <= row["final"]["fpr_at_recall_0.8"] <= 1
    assert fpr_at_recall(scores, labels) == row["final"]["fpr_at_recall_0.8"]
    assert roc_auc_score(labels, scores) == pytest.approx(row["checkpoints"][-1]["auc_pooled"])


def test_both_branches_see_the_same_injection_and_score_it_differently(smoke_rows, toy_data_dir):
    """`__wrapped__` skips the cache, so the injection is generated anew."""
    _, fresh = anomaly_generation.__wrapped__("btc_alpha", P, 1, toy_data_dir)
    attention, mean = (smoke_rows[branch]["final"] for branch in ("attention", "mean"))
    assert attention["test_labels"] == mean["test_labels"] == fresh[:1000, 2].tolist()
    assert attention["test_scores"] != mean["test_scores"]


@pytest.mark.parametrize("deterministic", [True, False])
def test_the_row_records_the_mode_and_the_torch_flag_is_restored(toy_data_dir, deterministic):
    config = smoke_config("attention", epochs=2)
    row = run_experiment(config, "cpu", deterministic=deterministic, data_dir=toy_data_dir)
    assert row["deterministic"] is deterministic
    assert not torch.are_deterministic_algorithms_enabled()


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_run_repeats_exactly_on_the_cpu(toy_data_dir, single_thread, branch):
    first, second = (
        run_experiment(smoke_config(branch), device="cpu", data_dir=toy_data_dir) for _ in range(2)
    )
    assert first["checkpoints"] == second["checkpoints"]
    assert first["final"] == second["final"]


@pytest.mark.gpu
@pytest.mark.network
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_a_deterministic_run_repeats_exactly_on_the_gpu(tmp_path):
    """A full run on the real btc_alpha: a toy graph could hide nondeterministic GPU kernels."""
    config = Config(dataset="btc_alpha", p=0.01, seed=1, branch="attention")
    first, second = (run_experiment(config, device="cuda", data_dir=tmp_path) for _ in range(2))
    assert first["deterministic"] and second["deterministic"]
    assert first["checkpoints"] == second["checkpoints"]
    assert first["final"] == second["final"]


def test_the_default_grid_is_every_cell_once_with_seed_1_first():
    grid = grid_configs()
    assert len(grid) == len({config_key(config) for config in grid}) == 60
    assert {(c.dataset, c.p, c.seed, c.branch) for c in grid} == {
        (dataset, p, seed, branch)
        for dataset in ("btc_alpha", "btc_otc")
        for p in (0.01, 0.05, 0.10)
        for seed in (1, 2, 3, 4, 5)
        for branch in ("attention", "mean")
    }
    assert all(c.epochs == 100 and c.test_interval == 10 for c in grid)
    assert [c.seed for c in grid[:12]] == [1] * 12


def test_the_grid_shrinks_from_arguments_alone():
    """2 datasets × 3 seeds × (3 percents for attention + 2 for mean pooling)."""
    grid = grid_configs(
        seeds=(1, 2, 3), percents={"attention": (0.01, 0.05, 0.10), "mean": (0.01, 0.10)}
    )
    assert len(grid) == 30
    assert {c.p for c in grid if c.branch == "mean"} == {0.01, 0.10}


def stand_in_run(stop_at=None):
    """Stand-in for run_experiment: a minimal row per config, KeyboardInterrupt on call `stop_at`.

    Returns the run function and the list of configs it was called with.
    """
    calls = []

    def run(config):
        calls.append(config)
        if len(calls) == stop_at:
            raise KeyboardInterrupt
        return {"config": config.to_dict(), "deterministic": True, "runtime_seconds": 0.0}

    return run, calls


def configs_in(path):
    return [row["config"] for row in read_rows(path)]


def dicts(configs):
    return [config.to_dict() for config in configs]


@pytest.fixture
def grid_path(tmp_path):
    return tmp_path / "grid.jsonl"


def test_the_grid_writes_one_line_per_run_and_a_second_pass_runs_nothing(grid_path):
    run, calls = stand_in_run()
    assert run_grid(GRID, grid_path, run=run) == calls == GRID
    written = grid_path.read_text(encoding="utf-8")
    assert len(written.splitlines()) == 3
    assert configs_in(grid_path) == dicts(GRID)

    assert run_grid(GRID, grid_path, run=run) == []
    assert grid_path.read_text(encoding="utf-8") == written


def test_only_the_run_whose_row_was_deleted_runs_again(grid_path):
    run, _ = stand_in_run()
    run_grid(GRID, grid_path, run=run)
    kept = grid_path.read_text(encoding="utf-8").splitlines(keepends=True)[1:]
    grid_path.write_text("".join(kept), encoding="utf-8")
    assert run_grid(GRID, grid_path, run=run) == GRID[:1]
    assert configs_in(grid_path) == dicts([GRID[1], GRID[2], GRID[0]])


def test_the_grid_runs_experiments_by_default(grid_path, toy_data_dir, monkeypatch):
    on_toy_data = partial(run_experiment, device="cpu", data_dir=toy_data_dir)
    monkeypatch.setattr("bitcointgnn.experiments.run_experiment", on_toy_data)
    configs = [smoke_config(branch, epochs=2) for branch in BRANCHES]
    assert run_grid(configs, grid_path) == configs
    assert configs_in(grid_path) == dicts(configs)
    assert all(len(row["final"]["test_scores"]) == 1000 for row in read_rows(grid_path))


def test_an_interrupted_grid_resumes_after_a_cut_line(grid_path):
    run, calls = stand_in_run(stop_at=2)
    with pytest.raises(KeyboardInterrupt):
        run_grid(GRID, grid_path, run=run)
    assert calls == GRID[:2]
    assert configs_in(grid_path) == dicts(GRID[:1])

    cut_line = json.dumps({"config": GRID[1].to_dict()})[:40]
    with open(grid_path, "a", encoding="utf-8") as f:
        f.write(cut_line)
    assert configs_in(grid_path) == dicts(GRID[:1])

    run, calls = stand_in_run()
    assert run_grid(GRID, grid_path, run=run) == calls == GRID[1:]
    lines = grid_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4 and lines[1] == cut_line
    assert configs_in(grid_path) == dicts(GRID)


@pytest.mark.parametrize("mode", [{}, {"deterministic": False}], ids=["missing", "false"])
def test_a_row_not_run_in_deterministic_mode_stops_the_grid(grid_path, mode):
    row = {"config": GRID[0].to_dict(), "runtime_seconds": 0.0, **mode}
    grid_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    run, calls = stand_in_run()
    with pytest.raises(ValueError, match="not run in deterministic mode"):
        run_grid(GRID, grid_path, run=run)
    assert calls == []


@pytest.fixture
def drive_mounts(monkeypatch):
    """A stand-in for a Colab session; returns the list of directories Google Drive is mounted at.

    Sets the IN_COLAB flag too, which is worked out on import, so before this stand-in exists.
    """
    mounts = []
    colab = SimpleNamespace(drive=SimpleNamespace(mount=mounts.append))
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setattr("bitcointgnn.experiments.IN_COLAB", True, raising=False)
    monkeypatch.delenv("BITCOINTGNN_RESULTS_DIR", raising=False)
    results_path.cache_clear()
    yield mounts
    results_path.cache_clear()


def test_results_stay_in_the_colab_session_by_default(drive_mounts):
    assert results_path() == Path("results/grid.jsonl")
    assert drive_mounts == []


def test_results_go_to_google_drive_on_request_and_mount_it_once(drive_mounts):
    on_drive = Path("/content/drive/MyDrive/bitcointgnn/results/grid.jsonl")
    assert results_path(save_to_drive=True) == on_drive
    assert results_path(save_to_drive=True) == on_drive
    assert drive_mounts == [str(Path("/content/drive"))]


@pytest.mark.parametrize("save_to_drive", [False, True])
def test_the_environment_variable_overrides_both_modes(
    drive_mounts, monkeypatch, tmp_path, save_to_drive
):
    monkeypatch.setenv("BITCOINTGNN_RESULTS_DIR", str(tmp_path))
    assert results_path(save_to_drive=save_to_drive) == tmp_path / "grid.jsonl"
    assert drive_mounts == []


def test_the_attention_weights_are_those_of_the_last_test_phase_and_leave_the_row_alone(
    longer_toy_data_dir, single_thread
):
    config = smoke_config("attention")
    weights = []

    plain = run_experiment(config, "cpu", data_dir=longer_toy_data_dir)
    logged = run_experiment(config, "cpu", data_dir=longer_toy_data_dir, attention_weights=weights)

    assert logged["final"] == plain["final"]
    assert logged["checkpoints"] == plain["checkpoints"]
    assert len(weights) == len(plain["checkpoints"][-1]["auc_per_snapshot"]) == 2
    for per_node in weights:
        assert per_node.shape[1] == config.window
        assert per_node.sum(axis=1) == pytest.approx(1, abs=1e-5)
        assert (per_node >= 0).all()


def test_mean_pooling_has_no_attention_weights_to_read(toy_data_dir):
    with pytest.raises(ValueError, match="mean"):
        run_experiment(smoke_config("mean"), "cpu", data_dir=toy_data_dir, attention_weights=[])
