"""The results behind the report: computed once where the grid ran, saved, and loaded anywhere.

The saved files matter because three steps give other numbers in another environment: the order of
Ratings with equal times, the spectral clustering that places the Injected anomalies, and training
on another device. So the tables and
figures read these files and never rebuild a stream, unless the caller asks to retrain.
"""

import json
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch

from bitcointgnn.bitcoin_stats import cluster_summary, load_ratings, snapshot_stats
from bitcointgnn.config import DATASETS, DIAGNOSIS_DROPOUT, Config
from bitcointgnn.data import DATA_DIR, SNAPSHOT_SIZE, Stream, load_stream
from bitcointgnn.diagnosis import diagnose_test_snapshots, trained_state
from bitcointgnn.environment import environment_info
from bitcointgnn.experiments import (
    HEAVIEST_CFG,
    grid_configs,
    run_experiment,
    run_grid,
)
from bitcointgnn.report import (
    ATTENTION,
    INTERPRETATION_PERCENT,
    INTERPRETATION_SEED,
    load_results,
    report_runs,
)

GRID_FILE = "grid.jsonl.gz"
CLUSTERS_FILE = "clusters.json"
SNAPSHOTS_FILE = "snapshots.json"
STREAMS_FILE = "streams.npz"
WEIGHTS_FILE = "attention_weights.npz"
DIAGNOSIS_FILE = "diagnosis.json"
RESULT_FILES = (
    GRID_FILE,
    CLUSTERS_FILE,
    SNAPSHOTS_FILE,
    STREAMS_FILE,
    WEIGHTS_FILE,
    DIAGNOSIS_FILE,
)

DIAGNOSIS_CELLS = (("btc_alpha", 0.01), ("btc_alpha", 0.05), ("btc_otc", 0.01), ("btc_otc", 0.10))
DIAGNOSIS_SEEDS = (1, 2, 3)
DROPOUT_CFG = Config(
    dataset="btc_alpha",
    p=0.01,
    seed=1,
    branch=ATTENTION,
    epochs=30,
    test_interval=30,
    dropout=DIAGNOSIS_DROPOUT,
)


class Interpretation(NamedTuple):
    """What the report needs beyond the 60 runs.

    streams: dataset -> Stream at INTERPRETATION_PERCENT and INTERPRETATION_SEED.
    attention_weights: those of HEAVIEST_CFG, one (n_nodes, window) array per test snapshot.
    diagnosis: one row per DIAGNOSIS_CELLS and DIAGNOSIS_SEEDS, the pooled test AUC with and
    without the Injected anomalies in the GCN input.
    dropout_auc: AUC mean of DROPOUT_CFG at its last epoch.
    """

    streams: dict
    attention_weights: list
    diagnosis: pd.DataFrame
    dropout_auc: float


class ReportData(NamedTuple):
    """Everything the tables and figures of sections 1.4 to 4 read.

    runs: as from report_runs. clusters: dataset -> cluster_summary. snapshots: dataset ->
    snapshot_stats. The rest: Interpretation.
    """

    runs: dict
    clusters: dict
    snapshots: dict
    streams: dict
    attention_weights: list
    diagnosis: pd.DataFrame
    dropout_auc: float


def check_rerun(row, saved):
    """Raise ValueError unless `row` has the config and exactly the test scores of `saved`.

    Equal scores for every test Edge show that the stream, the endpoints of the Injected anomalies
    included, and the trained model are those of the saved run.
    """
    if row["config"] != saved["config"]:
        raise ValueError("the rerun has another config than the saved run")
    here, there = (np.array(run["final"]["test_scores"]) for run in (row, saved))
    if here.shape != there.shape:
        raise ValueError(f"the rerun has {len(here)} scores, the saved run {len(there)}")
    differ = int((here != there).sum())
    if differ:
        raise ValueError(
            f"{differ} of {len(there)} scores differ from the saved run {saved['config']}, by up "
            f"to {np.abs(here - there).max():.2e}. Saved in {saved['env']}, rerun in {row['env']}"
        )


def compute_interpretation(runs, data_dir=DATA_DIR):
    """Interpretation for `runs` (report_runs), trained here.

    First reruns the interpreted run of each dataset and stops with check_rerun if a score is not
    the saved one, so nothing is computed in an environment that gives other numbers.
    """
    attention_weights = []
    for dataset in DATASETS:
        key = (dataset, INTERPRETATION_PERCENT, INTERPRETATION_SEED, ATTENTION)
        config = Config(*key)
        weights = attention_weights if config == HEAVIEST_CFG else None
        check_rerun(run_experiment(config, data_dir=data_dir, attention_weights=weights), runs[key])
        print(f"{dataset}: the rerun gives every score of the saved run")
    records = []
    for dataset, p in DIAGNOSIS_CELLS:
        for seed in DIAGNOSIS_SEEDS:
            config = Config(dataset, p, seed, ATTENTION)
            measured = diagnose_test_snapshots(trained_state(config, data_dir=data_dir), config)
            records.append(
                {
                    "dataset": dataset,
                    "p": p,
                    "seed": seed,
                    "with_anomalies": measured["auc_anomaly_vs_real"],
                    "without_anomalies": measured["auc_anomaly_vs_real_without_anomalies_in_gcn"],
                }
            )
    return Interpretation(
        streams={
            dataset: load_stream(dataset, INTERPRETATION_PERCENT, INTERPRETATION_SEED, data_dir)
            for dataset in DATASETS
        },
        attention_weights=attention_weights,
        diagnosis=pd.DataFrame(records),
        dropout_auc=run_experiment(DROPOUT_CFG, data_dir=data_dir)["checkpoints"][-1]["auc_mean"],
    )


def save_interpretation(values, results_dir):
    """Write STREAMS_FILE, WEIGHTS_FILE and DIAGNOSIS_FILE to `results_dir`."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for dataset, stream in values.streams.items():
        arrays[f"{dataset}_n_nodes"] = np.array(stream.n_nodes)
        for number, edges in enumerate(stream.train_snapshots):
            arrays[f"{dataset}_train_{number}"] = edges
        for number, (edges, labels) in enumerate(stream.test_snapshots):
            arrays[f"{dataset}_test_{number}"] = edges
            arrays[f"{dataset}_labels_{number}"] = labels
    np.savez_compressed(results_dir / STREAMS_FILE, **arrays)
    np.savez_compressed(results_dir / WEIGHTS_FILE, weights=np.stack(values.attention_weights))
    content = {
        "env": environment_info(),
        "dropout_auc": values.dropout_auc,
        "diagnosis": values.diagnosis.to_dict("records"),
    }
    (results_dir / DIAGNOSIS_FILE).write_text(
        json.dumps(content, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def read_streams(path):
    """dataset -> Stream from the file written by save_interpretation."""
    with np.load(path) as arrays:

        def numbered(prefix):
            count = sum(name.startswith(prefix) for name in arrays.files)
            return [arrays[f"{prefix}{number}"] for number in range(count)]

        return {
            dataset: Stream(
                n_nodes=int(arrays[f"{dataset}_n_nodes"]),
                train_snapshots=numbered(f"{dataset}_train_"),
                test_snapshots=list(
                    zip(numbered(f"{dataset}_test_"), numbered(f"{dataset}_labels_"), strict=True)
                ),
            )
            for dataset in DATASETS
        }


def read_weights(path):
    """The attention weights written by save_interpretation, as a list."""
    with np.load(path) as arrays:
        return list(arrays["weights"])


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_file(path, read):
    """`read(path)`, with the file named in the error when it is missing or damaged."""
    if not path.exists():
        raise FileNotFoundError(f"missing result file {path}")
    try:
        return read(path)
    except Exception as error:
        raise ValueError(f"cannot read result file {path}: {error}") from error


def read_runs(path):
    """report_runs of the file, which must hold every run of grid_configs."""
    runs = report_runs(load_results(path))
    wanted = {(c.dataset, c.p, c.seed, c.branch) for c in grid_configs()}
    missing = wanted - runs.keys()
    if missing:
        raise ValueError(f"{len(missing)} of {len(wanted)} runs missing")
    return runs


def read_clusters(path):
    """dataset -> cluster_summary from the saved file."""
    clusters = read_json(path)["clusters"]
    return {
        dataset: {int(seed): stats for seed, stats in clusters[dataset].items()}
        for dataset in DATASETS
    }


def read_diagnosis(path):
    """The diagnosis rows and the AUC of the dropout test written by save_interpretation."""
    content = read_json(path)
    if not content["diagnosis"]:
        raise ValueError("no diagnosis rows")
    return pd.DataFrame(content["diagnosis"]), content["dropout_auc"]


def load_interpretation(results_dir):
    """The Interpretation saved in `results_dir`."""
    results_dir = Path(results_dir)
    diagnosis, dropout_auc = read_file(results_dir / DIAGNOSIS_FILE, read_diagnosis)
    return Interpretation(
        streams=read_file(results_dir / STREAMS_FILE, read_streams),
        attention_weights=read_file(results_dir / WEIGHTS_FILE, read_weights),
        diagnosis=diagnosis,
        dropout_auc=dropout_auc,
    )


def read_snapshots(path):
    """dataset -> snapshot_stats from the saved file."""
    snapshots = read_json(path)["snapshots"]
    return {dataset: pd.DataFrame(snapshots[dataset]).set_index("snapshot") for dataset in DATASETS}


def load_snapshots(results_dir):
    """dataset -> the saved snapshot_stats of the real Edges."""
    return read_file(Path(results_dir) / SNAPSHOTS_FILE, read_snapshots)


def load_report_data(results_dir):
    """The saved ReportData; trains nothing. Names the file when one is missing or damaged."""
    results_dir = Path(results_dir)
    return ReportData(
        runs=read_file(results_dir / GRID_FILE, read_runs),
        clusters=read_file(results_dir / CLUSTERS_FILE, read_clusters),
        snapshots=load_snapshots(results_dir),
        **load_interpretation(results_dir)._asdict(),
    )


def retrain_report_data(work_dir, data_dir=DATA_DIR):
    """ReportData computed here from scratch: the 60 runs, the clusters, the interpretation.

    The runs go to `work_dir`/grid.jsonl, never to the shipped file, where run_grid would find
    every run done. A stopped call resumes from that file.
    """
    if not torch.cuda.is_available():
        print("warning: no GPU, the 60 runs can take hours on a CPU")
    path = Path(work_dir) / "grid.jsonl"
    run_grid(grid_configs(), path, run=partial(run_experiment, data_dir=data_dir))
    runs = report_runs(load_results(path))
    ratings = {dataset: load_ratings(dataset, data_dir) for dataset in DATASETS}
    return ReportData(
        runs=runs,
        clusters={dataset: cluster_summary(ratings[dataset]) for dataset in DATASETS},
        snapshots={
            dataset: snapshot_stats(ratings[dataset], SNAPSHOT_SIZE[dataset])
            for dataset in DATASETS
        },
        **compute_interpretation(runs, data_dir)._asdict(),
    )
