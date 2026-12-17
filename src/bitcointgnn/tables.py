"""Tables 1 to 11 of the notebook, as DataFrames of ready-to-read text."""

import pandas as pd

from bitcointgnn.bitcoin_stats import basic_stats
from bitcointgnn.config import Config
from bitcointgnn.report import (
    ATTENTION,
    CASE_DATASET,
    MEAN_POOLING,
    REPORT_DATASETS,
    REPORT_PERCENTS,
    TRAIN_SNAPSHOT_COUNT,
    case_attention,
    case_history,
    case_position,
    rq1_table,
    rq2_table,
)

DATASET_LABELS = {"btc_alpha": "Bitcoin-Alpha", "btc_otc": "Bitcoin-OTC"}
BRANCH_LABELS = {ATTENTION: "Contextual attention", MEAN_POOLING: "Mean pooling"}
PART_LABELS = {"train": "Train", "test": "Test"}
CASE_LABELS = {"hit": "Hit", "miss": "Miss"}
CELLS = tuple((dataset, p) for dataset in REPORT_DATASETS for p in REPORT_PERCENTS)
# Reported by the StrGNN paper (Cai et al., 2021), not run here; copied from the report.
NETWALK_AUC = dict(zip(CELLS, (0.8385, 0.8357, 0.8350, 0.7785, 0.7694, 0.7534), strict=True))
STRGNN_AUC = dict(zip(CELLS, (0.8574, 0.8667, 0.8627, 0.9012, 0.8775, 0.8836), strict=True))


def number(value):
    """`value` to 4 decimals, with a true minus sign."""
    return f"{value:.4f}".replace("-", "−")


def spread(mean, std):
    """`mean ± std` to 4 decimals."""
    return f"{number(mean)} ± {number(std)}"


def cell_columns(cells):
    """The two leading columns of a table with one row per (dataset, percent) in `cells`."""
    return {
        "Dataset": [DATASET_LABELS[dataset] for dataset, _ in cells],
        "Injection rate": [f"{p:.0%}" for _, p in cells],
    }


def dataset_table(ratings):
    """Table 1 from dataset -> load_ratings."""
    rows = {
        "nodes": ("Nodes", "{:,}"),
        "ratings": ("Ratings", "{:,}"),
        "edges": ("Edges", "{:,}"),
        "density": ("Density", "{:.5f}"),
        "first": ("First rating", "{}"),
        "last": ("Last rating", "{}"),
        "days": ("Days", "{:,}"),
    }
    stats = {dataset: basic_stats(ratings[dataset]) for dataset in REPORT_DATASETS}
    return pd.DataFrame(
        {
            "Statistic": [label for label, _ in rows.values()],
            **{
                DATASET_LABELS[dataset]: [
                    form.format(values[key]) for key, (_, form) in rows.items()
                ]
                for dataset, values in stats.items()
            },
        }
    )


def snapshot_table(stats):
    """Table 2 or 3 from the snapshot_stats of btc_alpha or btc_otc."""
    return pd.DataFrame(
        {
            "Snapshot": stats.index.map(str),
            "Split": stats["part"].map(PART_LABELS).to_numpy(),
            "Nodes": [f"{nodes:,}" for nodes in stats["nodes"]],
            "From": stats["first"].map(str).to_numpy(),
            "To": stats["last"].map(str).to_numpy(),
            "Days": [f"{round(days):,}" for days in stats["days"]],
        }
    )


def cluster_table(clusters):
    """Table 4: lowest and highest share over the seeds, from dataset -> cluster_summary."""
    rows = {"cross_edges": "Real edges", "cross_pairs": "All node pairs"}

    def extent(summary, key):
        shares = [stats[key] for stats in summary.values()]
        return f"{min(shares):.1%} to {max(shares):.1%}"

    return pd.DataFrame(
        {
            "Pair type": list(rows.values()),
            **{
                DATASET_LABELS[dataset]: [extent(clusters[dataset], key) for key in rows]
                for dataset in REPORT_DATASETS
            },
        }
    )


def hyperparameter_table():
    """Table 5, read from the defaults of Config."""
    config = Config(REPORT_DATASETS[0], REPORT_PERCENTS[0], 1, ATTENTION)
    rows = {
        "GCN layers, L": config.num_layers,
        "Hidden state size, d": config.hidden_dim,
        "Window size, ω": config.window,
        "Score function, β and μ": f"{config.beta} and {config.mu}",
        "Margin, γ": config.gamma,
        "L2 regularization, λ": config.l2_lambda,
        "Dropout": f"{config.dropout:g}",
        "Negative samples per real edge": config.neg_per_edge,
        "Optimizer": config.optimizer.capitalize(),
        "Learning rate": config.lr,
        "Epochs": config.epochs,
    }
    return pd.DataFrame({"Hyperparameter": list(rows), "Value": [str(v) for v in rows.values()]})


def auc_table(runs):
    """Table 6: AUC of the attention branch next to the published NetWalk and StrGNN."""
    table = rq1_table(runs)
    return pd.DataFrame(
        {
            **cell_columns(CELLS),
            "This work": [
                spread(*table.loc[cell, ["auc_mean", "auc_std"]].astype(float)) for cell in CELLS
            ],
            "NetWalk": [number(NETWALK_AUC[cell]) for cell in CELLS],
            "StrGNN": [number(STRGNN_AUC[cell]) for cell in CELLS],
        }
    )


def fpr_table(runs):
    """Table 7: FPR@recall 0.8 of both branches, paired by seed."""
    table = rq2_table(runs)
    return pd.DataFrame(
        {
            **cell_columns(CELLS),
            BRANCH_LABELS[ATTENTION]: [number(value) for value in table["fpr_attention"]],
            BRANCH_LABELS[MEAN_POOLING]: [number(value) for value in table["fpr_mean_pooling"]],
            "Paired difference": [
                spread(mean, std)
                for mean, std in zip(table["difference_mean"], table["difference_std"], strict=True)
            ],
            "Seeds won": [
                f"{wins}/{pairs}"
                for wins, pairs in zip(table["attention_wins"], table["pairs"], strict=True)
            ],
        }
    )


def case_table(cases):
    """Table 8 from report.pick_cases."""
    rows = []
    for name, case in cases.iterrows():
        snapshot, nodes = case_position(case)
        rows.append(
            {
                "Case": CASE_LABELS[name],
                "Edge": str(nodes),
                "Snapshot": str(snapshot),
                "Rank in snapshot": number(case["rank"]),
                "Earlier real edges": f"{case['real_edges_u']:.0f} and {case['real_edges_v']:.0f}",
                "Common neighbors": f"{case['common_neighbors']:.0f}",
            }
        )
    return pd.DataFrame(rows)


def case_history_table(cases, stream):
    """Table 9: real Edges of the four nodes; blank after the snapshot of their case."""
    histories = pd.concat([case_history(case, stream) for _, case in cases.iterrows()])
    histories = histories[sorted(histories.columns)]
    table = histories.map(lambda count: "" if pd.isna(count) else f"{count:.0f}")
    table.columns = [str(column) for column in table.columns]
    table.insert(0, "Node", [str(node) for node in table.index])
    return table.reset_index(drop=True)


def case_attention_table(cases, weights):
    """Table 10: weights of the window when the model scored each case."""
    rows = []
    for name, case in cases.iterrows():
        snapshot, _ = case_position(case)
        table = case_attention(case, weights, TRAIN_SNAPSHOT_COUNT[CASE_DATASET] + 1)
        for node, values in table.iterrows():
            rows.append(
                {
                    "Case": f"{CASE_LABELS[name]} (t = {snapshot})",
                    "Node": str(node),
                    **{f"t-{snapshot - past}": number(value) for past, value in values.items()},
                }
            )
    return pd.DataFrame(rows)


def gcn_input_table(diagnosis):
    """Table 11: seed mean of the test AUC, Injected anomalies kept in or left out of the GCN."""
    means = diagnosis.groupby(["dataset", "p"])[["with_anomalies", "without_anomalies"]].mean()
    return pd.DataFrame(
        {
            **cell_columns(means.index),
            "Anomalies kept in GCN": [number(value) for value in means["with_anomalies"]],
            "Anomalies removed from GCN": [number(value) for value in means["without_anomalies"]],
        }
    )
