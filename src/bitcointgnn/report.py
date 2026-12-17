"""RQ1 and RQ2 tables and plots from the result file of the grid, without the training code."""

import gzip
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

REPORT_DATASETS = ("btc_alpha", "btc_otc")
REPORT_PERCENTS = (0.01, 0.05, 0.10)
ATTENTION = "attention"
MEAN_POOLING = "mean"
REPORT_BRANCHES = (ATTENTION, MEAN_POOLING)
REPORT_SEED_COUNT = 5
REPORT_EPOCH = 100
CURVE_EPOCHS = (10, 100)
RECALL_TARGET = 0.8
FPR_KEY = f"fpr_at_recall_{RECALL_TARGET}"
TADDY_AUC = {
    ("btc_alpha", 0.01): 0.8665,
    ("btc_alpha", 0.05): 0.8403,
    ("btc_alpha", 0.10): 0.8498,
    ("btc_otc", 0.01): 0.8352,
    ("btc_otc", 0.05): 0.8455,
    ("btc_otc", 0.10): 0.8592,
}
TRAIN_SNAPSHOT_COUNT = {"btc_alpha": 7, "btc_otc": 5}
HEATMAP_NODE_COUNT = 25
JUMP_DECIMALS = 12
CASE_MIN_REAL_EDGES = 5
INTERPRETATION_PERCENT = 0.10
INTERPRETATION_SEED = 1
CASE_DATASET = "btc_otc"
RANK_CMAP = LinearSegmentedColormap.from_list("rank", ["#dbe9fb", "#257de0", "#08264f"])
RUN_FIELDS = ("dataset", "p", "seed", "branch")
REPORT_RESULTS_ENV = "BITCOINTGNN_RESULTS_DIR"
REPORT_FILE = "grid.jsonl"


def load_results(path):
    """Result rows of the JSON Lines file at `path`, gzipped if its name ends in .gz.

    Lines that are not valid JSON (a cut write) are skipped with a warning, as in read_rows.
    A missing file raises FileNotFoundError: a report of no file would only show empty cells.
    """
    rows = []
    content = Path(path).read_bytes()
    if Path(path).suffix == ".gz":
        content = gzip.decompress(content)
    for number, line in enumerate(content.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            print(f"warning: skipping line {number} of {path}, not valid JSON (cut write?)")
    return rows


def report_runs(rows):
    """Rows keyed by run (dataset, p, seed, branch), all of one hyperparameter setting.

    The setting is every config field outside RUN_FIELDS. Raises ValueError if the rows hold
    more than one setting, listing each with its number of rows, or two rows of the same run.
    Raises ValueError too if a row was not run in deterministic mode (no `deterministic` field,
    or False): its seed spread holds GPU noise, so it is not mixed into the report.
    """
    not_deterministic = sum(row.get("deterministic") is not True for row in rows)
    if not_deterministic:
        raise ValueError(
            f"{not_deterministic} of {len(rows)} rows not run in deterministic mode. "
            f"Point {REPORT_RESULTS_ENV} at a directory whose {REPORT_FILE} holds only "
            "deterministic rows."
        )
    settings = {}
    for row in rows:
        setting = json.dumps(
            {name: value for name, value in row["config"].items() if name not in RUN_FIELDS},
            sort_keys=True,
        )
        settings[setting] = settings.get(setting, 0) + 1
    if len(settings) > 1:
        listed = "; ".join(f"{count} rows with {setting}" for setting, count in settings.items())
        raise ValueError(
            f"rows of {len(settings)} hyperparameter settings: {listed}. "
            f"Point {REPORT_RESULTS_ENV} at a directory whose {REPORT_FILE} holds one setting."
        )
    runs = {}
    for row in rows:
        config = row["config"]
        key = (config["dataset"], config["p"], config["seed"], config["branch"])
        if key in runs:
            raise ValueError(f"two rows for run {key}")
        runs[key] = row
    return runs


def cell_runs(runs, dataset, p, branch):
    """Rows of one cell and branch whose last test phase is at REPORT_EPOCH, keyed by seed.

    A row that stops at another epoch counts as missing: every number of the report is read at
    REPORT_EPOCH.
    """
    return {
        seed: row
        for (run_dataset, run_p, seed, run_branch), row in sorted(runs.items())
        if (run_dataset, run_p, run_branch) == (dataset, p, branch)
        and row["final"]["epoch"] == REPORT_EPOCH
    }


def checkpoint_at(row, epoch):
    """The checkpoint of `row` at `epoch`."""
    return next(checkpoint for checkpoint in row["checkpoints"] if checkpoint["epoch"] == epoch)


def mean_std(values):
    """Count, mean and sample standard deviation (ddof 1) of `values`; NaN where undefined."""
    values = np.asarray(values, dtype=float)
    mean = values.mean() if len(values) else np.nan
    std = values.std(ddof=1) if len(values) > 1 else np.nan
    return len(values), mean, std


def auc_curve(seed_runs):
    """AUC per snapshot at each epoch in CURVE_EPOCHS, one column per seed."""
    low, high = CURVE_EPOCHS
    return pd.DataFrame(
        {
            seed: {
                checkpoint["epoch"]: checkpoint["auc_mean"]
                for checkpoint in row["checkpoints"]
                if low <= checkpoint["epoch"] <= high
            }
            for seed, row in seed_runs.items()
        },
        dtype=float,
    ).sort_index()


def snapshot_auc(runs, dataset, p, branch):
    """AUC of each test snapshot at REPORT_EPOCH: seeds, mean and std over them.

    Indexed by snapshot number, counted from the first train snapshot.
    """
    per_seed = [
        checkpoint_at(row, REPORT_EPOCH)["auc_per_snapshot"]
        for row in cell_runs(runs, dataset, p, branch).values()
    ]
    first = TRAIN_SNAPSHOT_COUNT[dataset] + 1
    return pd.DataFrame(
        [mean_std(values) for values in zip(*per_seed, strict=True)],
        columns=["seeds", "auc_mean", "auc_std"],
    ).rename(index=lambda position: first + position)


def scored_edges(row, stream):
    """Every test Edge of a run with its score, one row per Edge in stream order.

    `row` does not hold the endpoints, so they come from `stream`, which has the same dataset,
    percent and seed. Use the saved stream of the run (artifacts.load_report_data), or one rebuilt
    with load_stream where check_rerun passed: in another environment the spectral clustering can
    join the Injected anomalies to other nodes with the labels unchanged. Raises ValueError unless
    the labels of `stream` equal those of `row`.
    rank: the share of the Edges of the same snapshot with a lower score.
    """
    labels = np.concatenate([labels for _, labels in stream.test_snapshots])
    if not np.array_equal(labels, row["final"]["test_labels"]):
        raise ValueError("the labels of the stream are not the test labels of the run")
    endpoints = np.concatenate([edges for edges, _ in stream.test_snapshots])
    first = len(stream.train_snapshots) + 1
    sizes = [len(edges) for edges, _ in stream.test_snapshots]
    table = pd.DataFrame(
        {
            "snapshot": np.repeat(np.arange(first, first + len(sizes)), sizes),
            "u": endpoints[:, 0],
            "v": endpoints[:, 1],
            "label": labels,
            "score": row["final"]["test_scores"],
        }
    )
    scores = table.groupby("snapshot")["score"]
    table["rank"] = (scores.rank(method="min") - 1) / scores.transform("size")
    return table


def node_ranks(edges):
    """Node × snapshot: the highest rank of the Edges of `edges` (scored_edges) at the node.

    NaN where the node has no Edge in the snapshot.
    """
    ends = pd.concat([edges.rename(columns={end: "node"}) for end in ("u", "v")])
    return ends.pivot_table(index="node", columns="snapshot", values="rank", aggfunc="max")


def jumping_nodes(ranks, count=HEATMAP_NODE_COUNT):
    """The `count` nodes of `ranks` (node_ranks) with the largest jump, as node -> jump.

    The jump is the largest rise of the rank at one test snapshot above the mean rank of the same
    node over the test snapshots before it. Only nodes with an Edge in every test snapshot count.
    Equal jumps go by node index. No label is used.
    """
    active = ranks.dropna().sort_index()
    earlier_mean = active.T.expanding().mean().T.shift(axis=1)
    jumps = (active - earlier_mean).max(axis=1).round(JUMP_DECIMALS)
    return jumps.sort_values(ascending=False, kind="stable").head(count)


def real_snapshots(stream):
    """The real Edges of every snapshot of `stream`, train then test."""
    return [
        *stream.train_snapshots,
        *(edges[labels == 0] for edges, labels in stream.test_snapshots),
    ]


def edges_at(edges, node):
    """The rows of `edges` (k, 2) with `node` at either end."""
    return edges[(edges == node).any(axis=1)]


def neighbors(snapshots, node):
    """Nodes with an Edge to `node` in any of `snapshots`."""
    touching = np.concatenate([edges_at(edges, node) for edges in snapshots])
    return set(touching.ravel().tolist()) - {node}


def case_candidates(edges, stream, min_real_edges=CASE_MIN_REAL_EDGES):
    """Injected anomalies of `edges` (scored_edges) whose endpoints both have a past.

    Each endpoint must have at least `min_real_edges` real Edges in the snapshots before the one
    of the anomaly. Adds those two counts and the number of neighbors the endpoints had in common.
    """
    snapshots = real_snapshots(stream)
    records = []
    for anomaly in edges[edges["label"] == 1].to_dict("records"):
        before = snapshots[: anomaly["snapshot"] - 1]
        counts = [sum(len(edges_at(block, anomaly[end])) for block in before) for end in ("u", "v")]
        if min(counts) >= min_real_edges:
            common = neighbors(before, anomaly["u"]) & neighbors(before, anomaly["v"])
            records.append(
                anomaly
                | {
                    "real_edges_u": counts[0],
                    "real_edges_v": counts[1],
                    "common_neighbors": len(common),
                }
            )
    columns = [*edges.columns, "real_edges_u", "real_edges_v", "common_neighbors"]
    return pd.DataFrame(records, columns=columns)


def pick_cases(candidates):
    """The two cases of the report: "hit", the candidate of highest rank, and "miss", of lowest.

    Equal ranks go to the first in stream order. Raises ValueError without any candidate.
    """
    if candidates.empty:
        raise ValueError("no candidate to pick the cases from")
    picked = [candidates["rank"].idxmax(), candidates["rank"].idxmin()]
    return candidates.loc[picked].set_axis(["hit", "miss"])


def case_nodes(cases):
    """The nodes of `cases` (pick_cases), u then v of each case, without repeats."""
    return list(dict.fromkeys(cases[["u", "v"]].to_numpy().ravel().tolist()))


def case_position(case):
    """Snapshot number and the two nodes of `case` as ints; a row of mixed dtypes holds floats."""
    return int(case["snapshot"]), (int(case["u"]), int(case["v"]))


def case_history(case, stream):
    """Real Edges of the two nodes of `case` in each snapshot, up to the snapshot of the case."""
    last, nodes = case_position(case)
    return pd.DataFrame(
        {
            number: {node: len(edges_at(edges, node)) for node in nodes}
            for number, edges in enumerate(real_snapshots(stream)[:last], start=1)
        }
    )


def case_attention(case, weights, first_test_snapshot):
    """Attention weights of the two nodes of `case` when the model scored its snapshot.

    `weights` holds one (n_nodes, window) array per test snapshot, oldest snapshot first, as
    filled by run_experiment. Columns are the numbers of the snapshots the weights are on.
    """
    number, nodes = case_position(case)
    at_case = weights[number - first_test_snapshot]
    window = range(number - at_case.shape[1], number)
    return pd.DataFrame(at_case[list(nodes)], index=nodes, columns=window)


def rq1_table(runs):
    """RQ1 numbers of the attention branch, one row per cell (dataset × percent).

    auc: AUC per snapshot at REPORT_EPOCH, mean and std over seeds. peak: the highest point of
    the seed-mean AUC curve over CURVE_EPOCHS, with the mean and std of the seeds at that epoch;
    optimistic, since the epoch is picked on the test data. pooled: AUC over every test Edge at
    REPORT_EPOCH. deviation: auc_mean minus TADDY Table 3.
    """
    records = []
    for dataset in REPORT_DATASETS:
        for p in REPORT_PERCENTS:
            seed_runs = cell_runs(runs, dataset, p, ATTENTION)
            at_epoch = [checkpoint_at(row, REPORT_EPOCH) for row in seed_runs.values()]
            n_seeds, auc_mean, auc_std = mean_std(
                [checkpoint["auc_mean"] for checkpoint in at_epoch]
            )
            _, pooled_mean, pooled_std = mean_std(
                [checkpoint["auc_pooled"] for checkpoint in at_epoch]
            )
            curve = auc_curve(seed_runs)
            peak_epoch = curve.mean(axis=1).idxmax() if n_seeds else np.nan
            _, peak_mean, peak_std = mean_std(curve.loc[peak_epoch].dropna() if n_seeds else [])
            deviation = auc_mean - TADDY_AUC[(dataset, p)]
            records.append(
                {
                    "dataset": dataset,
                    "p": p,
                    "seeds": n_seeds,
                    "seed_list": list(seed_runs),
                    "auc_mean": auc_mean,
                    "auc_std": auc_std,
                    "peak_epoch": peak_epoch,
                    "peak_mean": peak_mean,
                    "peak_std": peak_std,
                    "pooled_mean": pooled_mean,
                    "pooled_std": pooled_std,
                    "taddy": TADDY_AUC[(dataset, p)],
                    "deviation": deviation,
                }
            )
    return pd.DataFrame(records).set_index(["dataset", "p"])


def rq2_table(runs):
    """RQ2 numbers, one row per cell: FPR@recall 0.8 at REPORT_EPOCH, attention minus mean pooling.

    Only seeds with a run of both branches form a pair; the FPRs and the difference are over
    pairs. A pair is a win for attention when its FPR is lower, a tie when the two are equal.
    """
    records = []
    for dataset in REPORT_DATASETS:
        for p in REPORT_PERCENTS:
            attention = cell_runs(runs, dataset, p, ATTENTION)
            mean_pooling = cell_runs(runs, dataset, p, MEAN_POOLING)
            pairs = sorted(attention.keys() & mean_pooling.keys())
            fpr_attention = np.array(
                [attention[seed]["final"][FPR_KEY] for seed in pairs], dtype=float
            )
            fpr_mean_pooling = np.array(
                [mean_pooling[seed]["final"][FPR_KEY] for seed in pairs], dtype=float
            )
            differences = fpr_attention - fpr_mean_pooling
            n_pairs, difference_mean, difference_std = mean_std(differences)
            _, fpr_attention_mean, _ = mean_std(fpr_attention)
            _, fpr_mean_pooling_mean, _ = mean_std(fpr_mean_pooling)
            records.append(
                {
                    "dataset": dataset,
                    "p": p,
                    "attention_seeds": len(attention),
                    "mean_pooling_seeds": len(mean_pooling),
                    "pairs": n_pairs,
                    "paired_seeds": pairs,
                    "fpr_attention": fpr_attention_mean,
                    "fpr_mean_pooling": fpr_mean_pooling_mean,
                    "difference_mean": difference_mean,
                    "difference_std": difference_std,
                    "attention_wins": int((differences < 0).sum()),
                    "ties": int((differences == 0).sum()),
                    "mean_pooling_wins": int((differences > 0).sum()),
                }
            )
    return pd.DataFrame(records).set_index(["dataset", "p"])


def draw_rank_heatmap(ax, ranks, nodes, last_nodes=()):
    """Heatmap of `ranks` (node_ranks) on `ax`, one row per node; returns the mesh.

    `nodes` from top to bottom, then `last_nodes` as a group of their own below a gap. A cell is
    blank where the node has no Edge in the snapshot.
    """
    gap = 0.6 if len(last_nodes) else 0
    tops = [*range(len(nodes)), *(len(nodes) + gap + row for row in range(len(last_nodes)))]
    values = ranks.reindex([*nodes, *last_nodes]).to_numpy()
    bounds = [*range(len(nodes) + 1)]
    if gap:
        values = np.insert(values, len(nodes), np.nan, axis=0)
        bounds += [len(nodes) + gap + row for row in range(len(last_nodes) + 1)]
    mesh = ax.pcolormesh(
        np.append(ranks.columns, ranks.columns[-1] + 1) - 0.5,
        bounds,
        np.ma.masked_invalid(values),
        cmap=RANK_CMAP,
        vmin=0,
        vmax=1,
        edgecolors="white",
        linewidth=1.5,
    )
    ax.set_xticks(ranks.columns)
    ax.set_yticks([top + 0.5 for top in tops], [str(node) for node in [*nodes, *last_nodes]])
    ax.tick_params(length=0)
    ax.grid(False)
    ax.spines[:].set_visible(False)
    ax.invert_yaxis()
    return mesh


class CaseStudy(NamedTuple):
    """The interpreted runs, seed INTERPRETATION_SEED at INTERPRETATION_PERCENT, attention branch.

    edges: dataset -> scored_edges. candidates: dataset -> case_candidates. cases: pick_cases of
    CASE_DATASET.
    """

    edges: dict
    candidates: dict
    cases: pd.DataFrame


def case_study(runs, streams):
    """CaseStudy from the runs (report_runs) and the stream of the interpreted run per dataset."""
    edges = {
        dataset: scored_edges(
            runs[(dataset, INTERPRETATION_PERCENT, INTERPRETATION_SEED, ATTENTION)], stream
        )
        for dataset, stream in streams.items()
    }
    candidates = {
        dataset: case_candidates(edges[dataset], stream) for dataset, stream in streams.items()
    }
    return CaseStudy(edges, candidates, pick_cases(candidates[CASE_DATASET]))
