"""One run of a `Config`, and the grid of runs with its result file."""

import json
import os
import time
from contextlib import contextmanager
from functools import cache
from pathlib import Path

import numpy as np
import torch

from bitcointgnn.config import ANOMALY_PERCENTS, DATASETS, Config, set_seed
from bitcointgnn.data import DATA_DIR, load_stream
from bitcointgnn.environment import environment_info
from bitcointgnn.evaluation import auc_metrics, fpr_at_recall, pool_scored
from bitcointgnn.models.addgraph import AddGraph
from bitcointgnn.training import make_optimizer, test_phase, train_epoch

DRIVE_MOUNT = Path("/content/drive")
DRIVE_RESULTS_DIR = DRIVE_MOUNT / "MyDrive" / "bitcointgnn" / "results"
LOCAL_RESULTS_DIR = Path("results")
RESULTS_DIR_ENV = "BITCOINTGNN_RESULTS_DIR"
GRID_FILE = "grid.jsonl"

GRID_DATASETS = DATASETS
GRID_SEEDS = (1, 2, 3, 4, 5)
GRID_PERCENTS = {"attention": ANOMALY_PERCENTS, "mean": ANOMALY_PERCENTS}
HEAVIEST_CFG = Config(dataset="btc_otc", p=0.10, seed=1, branch="attention")


@cache
def results_path(*, save_to_drive=False):
    """Path of the result file, worked out once per session and mode.

    Under the directory in the environment variable BITCOINTGNN_RESULTS_DIR if set; otherwise
    ./results, which on Colab ends with the session. With `save_to_drive` (Colab only) it is
    DRIVE_RESULTS_DIR on Google Drive, mounted here, so Colab asks for access to the Drive.
    """
    override = os.environ.get(RESULTS_DIR_ENV)
    if override:
        return Path(override) / GRID_FILE
    if save_to_drive:
        from google.colab import drive

        drive.mount(str(DRIVE_MOUNT))
        return DRIVE_RESULTS_DIR / GRID_FILE
    return LOCAL_RESULTS_DIR / GRID_FILE


def grid_configs(datasets=None, seeds=None, percents=None, **overrides):
    """Configs of the grid: datasets × seeds × (branch, p) pairs, with `overrides` on each.

    Arguments left out take GRID_DATASETS, GRID_SEEDS and GRID_PERCENTS as they are at call
    time. `percents` maps each branch to its anomaly percents, so the mean pooling branch can
    run fewer percents. Seed is the outer loop: a grid stopped early has whole seeds done first.
    """
    datasets = GRID_DATASETS if datasets is None else datasets
    seeds = GRID_SEEDS if seeds is None else seeds
    percents = GRID_PERCENTS if percents is None else percents
    return [
        Config(dataset=dataset, p=p, seed=seed, branch=branch, **overrides)
        for seed in seeds
        for dataset in datasets
        for branch, branch_percents in percents.items()
        for p in branch_percents
    ]


def config_key(config):
    """Key of a run: its whole config, as a Config or the dict of a row.

    Rows from other hyperparameters never match.
    """
    if isinstance(config, Config):
        config = config.to_dict()
    return json.dumps(config, sort_keys=True)


def read_rows(path):
    """Result rows of the JSON Lines file at `path`; [] if it does not exist.

    A run interrupted while appending can leave a cut line. Lines that are not valid JSON are
    skipped with a warning, so the rows written before stay readable.
    """
    if not path.exists():
        return []
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            print(f"warning: skipping line {number} of {path}, not valid JSON (cut write?)")
    return rows


def append_row(path, row):
    """Append `row` as one JSON line to `path` and flush it to disk.

    If the file does not end with a newline (a cut write), the row starts on a new line.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(row) + "\n").encode("utf-8")
    with open(path, "a+b") as f:
        f.seek(0, os.SEEK_END)
        if f.tell() > 0:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                line = b"\n" + line
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def pending_configs(configs, path):
    """Configs without a row in `path`, in order and without duplicates.

    Raises ValueError if `path` holds a row not run in deterministic mode (no `deterministic`
    field, or False): such a row is no result of this grid, and counting it as done would mix
    the two modes. Rename that file first.
    """
    rows = read_rows(path)
    not_deterministic = sum(row.get("deterministic") is not True for row in rows)
    if not_deterministic:
        raise ValueError(
            f"{path}: {not_deterministic} of {len(rows)} rows not run in deterministic mode; "
            "rename the file to keep them and start the grid on a new one"
        )
    done = {config_key(row["config"]) for row in rows}
    pending = {}
    for config in configs:
        key = config_key(config)
        if key not in done:
            pending.setdefault(key, config)
    return list(pending.values())


def run_grid(configs, path, run=None):
    """Run every config without a row in `path`; append each row as soon as its run ends.

    `run` defaults to run_experiment, looked up at call time. Returns the configs it ran.
    No model checkpoint is saved: an interrupted run starts over.
    """
    run = run or run_experiment
    pending = pending_configs(configs, path)
    n_runs = len({config_key(config) for config in configs})
    print(f"{path}: {n_runs - len(pending)} of {n_runs} runs done, {len(pending)} to run")
    for number, config in enumerate(pending, 1):
        row = run(config)
        append_row(path, row)
        print(
            f"  [{number}/{len(pending)}] {config.dataset} p={config.p} seed={config.seed} "
            f"{config.branch}: {row['runtime_seconds']:.0f} s"
        )
    return pending


@contextmanager
def deterministic_algorithms(enabled=True):
    """Inside the block torch picks only deterministic kernels; a no-op when not `enabled`.

    Restores the previous flag on exit. Deterministic cuBLAS also needs CUBLAS_WORKSPACE_CONFIG,
    which the environment module sets when imported, so the block leaves the environment alone.
    """
    if not enabled:
        yield
        return
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous)


def run_experiment(
    config, device=None, deterministic=True, data_dir=DATA_DIR, attention_weights=None
):
    """One run of `config`; returns a JSON-serializable result row.

    Trains `config.epochs` epochs and runs the test phase every `config.test_interval` epochs.
    `final` keeps the last test phase: FPR@recall 0.8 and the score and label of every test Edge.
    Config makes `epochs` a multiple of `test_interval`, so that phase is at the last epoch.
    Reseeds after load_stream, which reseeds the global numpy RNG; each test phase draws its
    Negative samples from its own RNG, seeded by (seed, epoch).

    With `deterministic` (the default) torch picks only deterministic kernels, so on a GPU the
    same config and seed give the same row; `deterministic` in the row records
    whether that mode was on. The diagnosis passes False to measure the GPU spread without it.

    If `attention_weights` is a list, the last test phase appends its attention weights to it, one
    (n_nodes, window) array per test snapshot. The row is the same with or without it.
    """
    if attention_weights is not None and config.branch != "attention":
        raise ValueError(f"the {config.branch} branch has no attention weights")
    if config.neg_per_edge != 1:
        raise NotImplementedError(f"only 1 Negative sample per Edge, got {config.neg_per_edge}")
    with deterministic_algorithms(deterministic):
        start = time.perf_counter()
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        stream = load_stream(config.dataset, config.p, config.seed, data_dir)
        set_seed(config.seed)
        model = AddGraph(stream.n_nodes, config).to(device)
        optimizer = make_optimizer(model, config)
        train_rng = np.random.default_rng(config.seed)

        checkpoints = []
        for epoch in range(1, config.epochs + 1):
            window, history, losses = train_epoch(model, optimizer, stream, config, train_rng)
            if epoch % config.test_interval == 0:
                test_rng = np.random.default_rng([config.seed, epoch])
                scored = test_phase(
                    model,
                    optimizer,
                    window,
                    history,
                    stream,
                    config,
                    test_rng,
                    attention_weights=attention_weights if epoch == config.epochs else None,
                )
                checkpoints.append(
                    {"epoch": epoch, "train_loss": float(np.mean(losses)), **auc_metrics(scored)}
                )
        test_scores, test_labels = pool_scored(scored)
        return {
            "config": config.to_dict(),
            "checkpoints": checkpoints,
            "final": {
                "epoch": checkpoints[-1]["epoch"],
                "fpr_at_recall_0.8": fpr_at_recall(test_scores, test_labels),
                "test_scores": test_scores.tolist(),
                "test_labels": test_labels.astype(int).tolist(),
            },
            "env": environment_info(),
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "device": str(device),
            "runtime_seconds": time.perf_counter() - start,
        }
