"""Saved results: what is written loads back equal, and a wrong or missing file is refused."""

import copy
import gzip
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bitcointgnn import artifacts
from bitcointgnn.artifacts import (
    Interpretation,
    check_rerun,
    load_interpretation,
    load_report_data,
    retrain_report_data,
    save_interpretation,
)
from bitcointgnn.experiments import run_experiment
from bitcointgnn.report import load_results, report_runs

RESULTS = Path(__file__).resolve().parents[1] / "results"


@pytest.fixture
def interpretation(toy_stream):
    return Interpretation(
        streams={"btc_alpha": toy_stream, "btc_otc": toy_stream},
        attention_weights=[np.full((40, 3), 1 / 3, dtype=np.float32) for _ in range(2)],
        diagnosis=pd.DataFrame(
            [
                {
                    "dataset": "btc_alpha",
                    "p": 0.01,
                    "seed": 1,
                    "with_anomalies": 0.6325,
                    "without_anomalies": 0.9195,
                }
            ]
        ),
        dropout_auc=0.4321,
    )


def test_saved_values_load_back_equal(interpretation, tmp_path):
    save_interpretation(interpretation, tmp_path)
    loaded = load_interpretation(tmp_path)
    for dataset, stream in interpretation.streams.items():
        other = loaded.streams[dataset]
        assert other.n_nodes == stream.n_nodes
        assert len(other.train_snapshots) == len(stream.train_snapshots)
        assert len(other.test_snapshots) == len(stream.test_snapshots)
        for left, right in zip(stream.train_snapshots, other.train_snapshots, strict=True):
            np.testing.assert_array_equal(left, right)
        for left, right in zip(stream.test_snapshots, other.test_snapshots, strict=True):
            np.testing.assert_array_equal(left[0], right[0])
            np.testing.assert_array_equal(left[1], right[1])
    np.testing.assert_array_equal(loaded.attention_weights, interpretation.attention_weights)
    pd.testing.assert_frame_equal(loaded.diagnosis, interpretation.diagnosis)
    assert loaded.dropout_auc == interpretation.dropout_auc


@pytest.fixture
def saved_results(interpretation, tmp_path):
    """A complete results directory with the shipped grid and clusters."""
    save_interpretation(interpretation, tmp_path)
    for name in ("grid.jsonl.gz", "clusters.json", "snapshots.json"):
        shutil.copy(RESULTS / name, tmp_path / name)
    return tmp_path


def test_a_complete_directory_loads(saved_results):
    data = load_report_data(saved_results)
    assert len(data.runs) == 60
    assert data.clusters["btc_otc"][1]["sizes"][0] == 2460
    assert data.snapshots["btc_alpha"].loc[1, "nodes"] == 423


@pytest.mark.parametrize("name", artifacts.RESULT_FILES)
def test_a_missing_file_is_named(saved_results, name):
    (saved_results / name).unlink()
    with pytest.raises(FileNotFoundError, match=name):
        load_report_data(saved_results)


@pytest.mark.parametrize("name", artifacts.RESULT_FILES)
def test_a_damaged_file_is_named(saved_results, name):
    content = (saved_results / name).read_bytes()
    (saved_results / name).write_bytes(content[: len(content) // 2])
    with pytest.raises(ValueError, match=name):
        load_report_data(saved_results)


def test_a_rerun_with_other_scores_is_refused(toy_config, toy_data_dir):
    saved = run_experiment(toy_config(epochs=1, test_interval=1), "cpu", data_dir=toy_data_dir)
    check_rerun(copy.deepcopy(saved), saved)
    changed = copy.deepcopy(saved)
    changed["final"]["test_scores"][3] += 1e-6
    with pytest.raises(ValueError, match="1 of 1000 scores"):
        check_rerun(changed, saved)
    other = copy.deepcopy(saved)
    other["config"]["seed"] = 2
    with pytest.raises(ValueError, match="config"):
        check_rerun(other, saved)


def test_retrain_ignores_the_shipped_results(interpretation, tmp_path, monkeypatch):
    """The 60 runs go to a file of their own, where run_grid finds nothing to skip."""
    shipped = load_results(RESULTS / "grid.jsonl.gz")
    seen = []

    def fake_grid(configs, path, run):
        seen.append((len(configs), Path(path), Path(path).exists()))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in shipped), encoding="utf-8")

    monkeypatch.setattr(artifacts, "run_grid", fake_grid)
    monkeypatch.setattr(artifacts, "compute_interpretation", lambda runs, data_dir: interpretation)
    monkeypatch.setattr(artifacts, "load_ratings", lambda dataset, data_dir: dataset)
    monkeypatch.setattr(artifacts, "cluster_summary", lambda ratings: {1: ratings})
    monkeypatch.setattr(artifacts, "snapshot_stats", lambda ratings, size: (ratings, size))
    data = retrain_report_data(tmp_path / "retrain")
    assert data.snapshots == {"btc_alpha": ("btc_alpha", 1000), "btc_otc": ("btc_otc", 2000)}
    assert seen == [(60, tmp_path / "retrain" / "grid.jsonl", False)]
    assert len(data.runs) == 60
    assert data.clusters == {"btc_alpha": {1: "btc_alpha"}, "btc_otc": {1: "btc_otc"}}


def test_the_shipped_grid_holds_60_runs():
    assert len(report_runs(load_results(RESULTS / "grid.jsonl.gz"))) == 60


@pytest.mark.parametrize("kept", [0, 30, 59])
def test_a_grid_without_all_60_runs_is_refused(saved_results, kept):
    path = saved_results / "grid.jsonl.gz"
    lines = gzip.decompress(path.read_bytes()).splitlines(keepends=True)
    path.write_bytes(gzip.compress(b"".join(lines[:kept])))
    with pytest.raises(ValueError, match=f"grid.jsonl.gz: {60 - kept} of 60 runs missing"):
        load_report_data(saved_results)


@pytest.mark.parametrize("name", ["clusters.json", "snapshots.json", "diagnosis.json"])
@pytest.mark.parametrize("content", ["{}", '{"clusters": {}, "snapshots": {}, "diagnosis": []}'])
def test_a_json_file_without_its_content_is_named(saved_results, name, content):
    (saved_results / name).write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=name):
        load_report_data(saved_results)
