"""RQ1 and RQ2 tables and plots from the result file of the grid, without the training code."""

import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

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
REPRODUCE_TOLERANCE = 0.03
TADDY_AUC = {
    ("btc_alpha", 0.01): 0.8665,
    ("btc_alpha", 0.05): 0.8403,
    ("btc_alpha", 0.10): 0.8498,
    ("btc_otc", 0.01): 0.8352,
    ("btc_otc", 0.05): 0.8455,
    ("btc_otc", 0.10): 0.8592,
}
RUN_FIELDS = ("dataset", "p", "seed", "branch")
REPORT_RESULTS_ENV = "ADDGRAPH_RESULTS_DIR"
REPORT_DRIVE_MOUNT = Path("/content/drive")
REPORT_DRIVE_DIR = REPORT_DRIVE_MOUNT / "MyDrive" / "addgraph_reproduction" / "results"
REPORT_LOCAL_DIR = Path("results")
REPORT_FILE = "grid.jsonl"


def report_results_path(drive_dir=REPORT_DRIVE_DIR):
    """Path of the result file of section 9, found without the training code.

    Under the directory in ADDGRAPH_RESULTS_DIR if set; otherwise `drive_dir` on
    Google Drive (mounted here) on Colab, and ./results elsewhere.
    """
    override = os.environ.get(REPORT_RESULTS_ENV)
    if override:
        return Path(override) / REPORT_FILE
    if "google.colab" in sys.modules:
        from google.colab import drive

        drive.mount(str(REPORT_DRIVE_MOUNT))
        return Path(drive_dir) / REPORT_FILE
    return REPORT_LOCAL_DIR / REPORT_FILE


def load_results(path):
    """Result rows of the JSON Lines file at `path`.

    Lines that are not valid JSON (a cut write) are skipped with a warning, as in read_rows.
    A missing file raises FileNotFoundError: a report of no file would only show empty cells.
    """
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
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
    or False): its seed spread holds GPU noise (issue #20), so it is not mixed into the report.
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


def is_reproduced(deviation):
    """Reproduction criterion of issue #1, §6: |deviation| ≤ REPRODUCE_TOLERANCE, boundary included.

    Rounds to 12 decimals first, so a deviation of 0.03 that floating point gives as
    0.030000000000000027 still counts.
    """
    return bool(round(abs(deviation), 12) <= REPRODUCE_TOLERANCE)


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


def rq1_table(runs):
    """RQ1 numbers of the attention branch, one row per cell (dataset × percent).

    auc: AUC per snapshot at REPORT_EPOCH, mean and std over seeds. peak: the highest point of
    the seed-mean AUC curve over CURVE_EPOCHS, with the mean and std of the seeds at that epoch;
    optimistic, since the epoch is picked on the test data. pooled: AUC over every test Edge at
    REPORT_EPOCH. deviation: auc_mean minus TADDY Table 3. reproduced is None without runs.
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
                    "reproduced": is_reproduced(deviation) if n_seeds else None,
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


def format_mean_std(mean, std):
    """`mean ± std` to 4 decimals; the mean alone if std is undefined; "—" if mean is."""
    if np.isnan(mean):
        return "—"
    if np.isnan(std):
        return f"{mean:.4f}"
    return f"{mean:.4f} ± {std:.4f}"


def cell_label(dataset, p):
    """Label of a cell, such as "btc_alpha 1%"."""
    return f"{dataset} {p:.0%}"


def format_verdict(reproduced, seeds):
    """Verdict of a cell; flagged with the seed count when fewer than REPORT_SEED_COUNT ran.

    Issue #1, §6 defines the criterion on REPORT_SEED_COUNT seeds, so a verdict on fewer seeds
    is provisional.
    """
    if reproduced is None:
        return "—"
    verdict = "reproduced" if reproduced else "not reproduced"
    if seeds < REPORT_SEED_COUNT:
        return f"{verdict} ({seeds} of {REPORT_SEED_COUNT} seeds)"
    return verdict


def format_rq1(table):
    """RQ1 table for the thesis, one row per cell; "—" where a cell has no run."""
    low, high = CURVE_EPOCHS
    return pd.DataFrame(
        {
            "seeds": table["seeds"].tolist(),
            f"AUC per snapshot, epoch {REPORT_EPOCH}": [
                format_mean_std(mean, std) for mean, std in zip(table["auc_mean"], table["auc_std"])
            ],
            f"peak AUC, epochs {low}–{high} (optimistic)": [
                "—" if np.isnan(epoch) else f"{format_mean_std(mean, std)} @ epoch {int(epoch)}"
                for epoch, mean, std in zip(
                    table["peak_epoch"], table["peak_mean"], table["peak_std"]
                )
            ],
            f"pooled AUC, epoch {REPORT_EPOCH}": [
                format_mean_std(mean, std)
                for mean, std in zip(table["pooled_mean"], table["pooled_std"])
            ],
            "TADDY Table 3": [f"{taddy:.4f}" for taddy in table["taddy"]],
            "deviation": [
                "—" if np.isnan(value) else f"{value:+.4f}" for value in table["deviation"]
            ],
            f"verdict (|deviation| ≤ {REPRODUCE_TOLERANCE})": [
                format_verdict(reproduced, seeds)
                for reproduced, seeds in zip(table["reproduced"], table["seeds"])
            ],
        },
        index=[cell_label(dataset, p) for dataset, p in table.index],
    )


def format_rq2(table):
    """RQ2 table for the thesis, one row per cell; "—" where a cell has no pair."""
    return pd.DataFrame(
        {
            "seeds (attention / mean pooling / pairs)": [
                f"{attention} / {mean_pooling} / {pairs}"
                for attention, mean_pooling, pairs in zip(
                    table["attention_seeds"], table["mean_pooling_seeds"], table["pairs"]
                )
            ],
            "paired seeds": [", ".join(map(str, seeds)) or "—" for seeds in table["paired_seeds"]],
            f"FPR@recall {RECALL_TARGET}, attention": [
                format_mean_std(value, np.nan) for value in table["fpr_attention"]
            ],
            f"FPR@recall {RECALL_TARGET}, mean pooling": [
                format_mean_std(value, np.nan) for value in table["fpr_mean_pooling"]
            ],
            "difference (attention − mean pooling)": [
                format_mean_std(mean, std)
                for mean, std in zip(table["difference_mean"], table["difference_std"])
            ],
            "attention wins / ties / mean pooling wins": [
                f"{wins} / {ties} / {losses}" if pairs else "—"
                for wins, ties, losses, pairs in zip(
                    table["attention_wins"],
                    table["ties"],
                    table["mean_pooling_wins"],
                    table["pairs"],
                )
            ],
        },
        index=[cell_label(dataset, p) for dataset, p in table.index],
    )


def cell_axes(title):
    """Figure with a 2 × 3 grid of axes, rows datasets and columns percents, titled `title`."""
    fig, axes = plt.subplots(
        len(REPORT_DATASETS),
        len(REPORT_PERCENTS),
        figsize=(15, 8),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    fig.suptitle(title)
    return fig, axes


def plot_auc_curves(runs):
    """RQ1 curves: AUC per snapshot of the attention branch at each epoch, one axes per cell.

    A thin line per seed (gid "seed N"), their mean in bold, TADDY Table 3 dashed, chance dotted.
    """
    fig, axes = cell_axes("RQ1: AUC per snapshot by epoch, attention branch")
    for row_axes, dataset in zip(axes, REPORT_DATASETS):
        for ax, p in zip(row_axes, REPORT_PERCENTS):
            curve = auc_curve(cell_runs(runs, dataset, p, ATTENTION))
            for seed in curve.columns:
                ax.plot(
                    curve.index,
                    curve[seed],
                    color="C0",
                    linewidth=0.8,
                    alpha=0.4,
                    gid=f"seed {seed}",
                )
            if curve.empty:
                ax.text(
                    0.5,
                    0.5,
                    f"no run reaching epoch {REPORT_EPOCH}",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
            else:
                ax.plot(
                    curve.index,
                    curve.mean(axis=1),
                    color="C0",
                    linewidth=2,
                    label="mean over seeds",
                )
            ax.axhline(TADDY_AUC[(dataset, p)], color="C3", linestyle="--", label="TADDY Table 3")
            ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.8, label="chance")
            ax.set_title(f"{cell_label(dataset, p)}, {curve.shape[1]} seeds")
            ax.set_xlabel("epoch")
            ax.set_ylabel("AUC")
            ax.set_ylim(0, 1)
            ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def plot_roc(runs):
    """RQ2 ROC at REPORT_EPOCH over every test Edge of a run, both branches, one axes per cell.

    A thin line per seed (gid "branch seed N") from its own scores, colored by branch; seeds are
    not pooled, since their scores come from different models. Dashed at TPR RECALL_TARGET.
    """
    fig, axes = cell_axes(f"RQ2: ROC over every test Edge, epoch {REPORT_EPOCH}")
    for row_axes, dataset in zip(axes, REPORT_DATASETS):
        for ax, p in zip(row_axes, REPORT_PERCENTS):
            counts = []
            for branch, color in ((ATTENTION, "C0"), (MEAN_POOLING, "C1")):
                seed_runs = cell_runs(runs, dataset, p, branch)
                counts.append(f"{branch} {len(seed_runs)}")
                for number, (seed, row) in enumerate(seed_runs.items()):
                    fpr, tpr, _ = roc_curve(
                        row["final"]["test_labels"], row["final"]["test_scores"]
                    )
                    ax.plot(
                        fpr,
                        tpr,
                        color=color,
                        linewidth=0.8,
                        alpha=0.6,
                        label=f"{branch}, {len(seed_runs)} seeds" if number == 0 else None,
                        gid=f"{branch} seed {seed}",
                    )
            if not ax.get_lines():
                ax.text(
                    0.5,
                    0.5,
                    f"no run reaching epoch {REPORT_EPOCH}",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
            ax.plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=0.8)
            ax.axhline(RECALL_TARGET, color="gray", linestyle="--", linewidth=0.8)
            ax.set_title(f"{cell_label(dataset, p)}, seeds: {', '.join(counts)}")
            ax.set_xlabel("FPR")
            ax.set_ylabel("TPR")
            if ax.get_legend_handles_labels()[0]:
                ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig
