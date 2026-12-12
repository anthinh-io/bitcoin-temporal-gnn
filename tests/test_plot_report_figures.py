import json

import matplotlib
import pytest

matplotlib.use("Agg")

from plot_report_figures import main

DATASETS = ("btc_alpha", "btc_otc")
PERCENTS = (0.01, 0.05, 0.10)
BRANCHES = ("attention", "mean")
SEEDS = (1, 2, 3, 4, 5)


def grid_row(dataset, p, seed, branch):
    """One finished run in the format of grid.jsonl, with four test Edges."""
    return {
        "config": {"dataset": dataset, "p": p, "seed": seed, "branch": branch, "epochs": 100},
        "deterministic": True,
        "checkpoints": [{"epoch": epoch, "auc_mean": 0.6} for epoch in range(10, 101, 10)],
        "final": {"epoch": 100, "test_labels": [0, 0, 1, 1], "test_scores": [0.1, 0.4, 0.3, 0.9]},
    }


def full_grid():
    return [
        grid_row(dataset, p, seed, branch)
        for dataset in DATASETS
        for p in PERCENTS
        for seed in SEEDS
        for branch in BRANCHES
    ]


def write_grid(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return str(path)


def test_both_result_figures_are_written_to_the_output_directory(tmp_path):
    grid = write_grid(tmp_path / "grid.jsonl", full_grid())

    assert main([grid, str(tmp_path / "figures")]) == 0

    for name in ("auc-by-epoch.png", "roc-curves.png"):
        assert (tmp_path / "figures" / name).read_bytes().startswith(b"\x89PNG")


def test_grid_with_a_missing_run_is_refused(tmp_path):
    grid = write_grid(tmp_path / "grid.jsonl", full_grid()[:-1])

    with pytest.raises(ValueError, match=r"btc_otc.*0\.1.*mean.*4 of 5"):
        main([grid, str(tmp_path / "figures")])

    assert not (tmp_path / "figures").exists()
