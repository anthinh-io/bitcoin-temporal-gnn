"""The whole pipeline on toy data: Dữ liệu → Mô hình → Huấn luyện → Đánh giá → Lưới → Báo cáo."""

import gzip
from functools import partial

import numpy as np
import pytest
from addgraph_reproduction.experiments import grid_configs, run_experiment, run_grid
from addgraph_reproduction.report import load_results, report_runs, rq1_table, rq2_table
from sklearn.metrics import roc_auc_score

N_NODES = 200
N_EDGES = 2000
P = 0.05
UNTRAINED_LOSS = 0.6 * 1000


@pytest.fixture
def toy_data_dir(tmp_path):
    """A data directory whose btc_alpha file is a random graph in the raw SNAP format.

    2000 Edges give one train and one test snapshot of 1000, the btc_alpha snapshot size.
    """
    rng = np.random.default_rng(0)
    pairs = np.stack(np.triu_indices(N_NODES, k=1), axis=1) + 1
    edges = rng.permutation(pairs)[:N_EDGES]
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    with gzip.open(data_dir / "soc-sign-bitcoinalpha.csv.gz", "wt") as f:
        for time, (source, target) in enumerate(edges):
            f.write(f"{source},{target},1,{time}\n")
    return data_dir


def test_grid_on_toy_data_fills_the_rq1_and_rq2_tables(toy_data_dir, tmp_path):
    """UNTRAINED_LOSS is gamma per train Edge: each scores the same as its Negative sample."""
    configs = grid_configs(
        datasets=("btc_alpha",),
        seeds=(1,),
        percents={"attention": (P,), "mean": (P,)},
        hidden_dim=8,
        lr=0.01,
        epochs=100,
        test_interval=100,
    )
    path = tmp_path / "results" / "grid.jsonl"
    run = partial(run_experiment, device="cpu", data_dir=toy_data_dir)

    assert run_grid(configs, path, run=run) == configs
    assert run_grid(configs, path, run=run) == []

    rows = load_results(path)
    assert [row["config"] for row in rows] == [config.to_dict() for config in configs]
    attention, mean_pooling = (row["final"] for row in rows)
    assert len(attention["test_scores"]) == 1000
    assert attention["test_scores"] != mean_pooling["test_scores"]
    for row in rows:
        assert row["checkpoints"][-1]["train_loss"] < 0.95 * UNTRAINED_LOSS

    runs = report_runs(rows)
    rq1 = rq1_table(runs)
    assert rq1["seeds"].tolist() == [0, 1, 0, 0, 0, 0]
    cell = rq1.loc[("btc_alpha", P)]
    pooled = roc_auc_score(attention["test_labels"], attention["test_scores"])
    assert cell["pooled_mean"] == pytest.approx(pooled)
    assert cell["auc_mean"] == pytest.approx(pooled)

    rq2 = rq2_table(runs)
    assert rq2["pairs"].tolist() == [0, 1, 0, 0, 0, 0]
    difference = attention["fpr_at_recall_0.8"] - mean_pooling["fpr_at_recall_0.8"]
    assert rq2.loc[("btc_alpha", P), "difference_mean"] == pytest.approx(difference)
