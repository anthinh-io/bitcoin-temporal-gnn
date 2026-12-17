"""Helpers of the notebook: the live run, the comparisons with the saved runs, and display."""

import inspect
from dataclasses import replace

import pandas as pd

from bitcointgnn.experiments import HEAVIEST_CFG
from bitcointgnn.tables import auc_table

CPU_EPOCHS = 10

# Part of every table, because Colab shows each output in a frame of its own. The selectors are
# the dark themes of VS Code, Colab and JupyterLab.
TABLE_STYLE = """<style>
:root {
  --table-text: #1f1f1f;
  --table-background: #ffffff;
  --table-header: #eceff3;
  --table-stripe: #f6f7f9;
  --table-line: #d0d4da;
}
body.vscode-dark, html[theme=dark], body[data-jp-theme-light="false"] {
  --table-text: #e3e3e3;
  --table-background: #1f1f1f;
  --table-header: #33373d;
  --table-stripe: #282a2e;
  --table-line: #4a4f57;
}
table.dataframe.report-table {
  border: 1px solid var(--table-line);
  border-collapse: collapse;
}
table.dataframe.report-table tr {
  color: var(--table-text);
  background: var(--table-background);
}
table.dataframe.report-table tbody tr:nth-child(even) {
  background: var(--table-stripe);
}
table.dataframe.report-table thead tr {
  background: var(--table-header);
}
table.dataframe.report-table :is(th, td) {
  color: inherit;
  background: inherit;
  border: 1px solid var(--table-line);
  padding: 6px 12px;
  text-align: right;
}
table.dataframe.report-table :is(th, td):first-child {
  text-align: left;
}
</style>
"""


def live_config(has_gpu):
    """The run trained in front of the reader: HEAVIEST_CFG, cut to CPU_EPOCHS without a GPU."""
    return HEAVIEST_CFG if has_gpu else replace(HEAVIEST_CFG, epochs=CPU_EPOCHS)


def compare_live_run(row, saved_runs):
    """AUC of the live run next to the saved run of the same config, at every epoch they share."""
    config = HEAVIEST_CFG
    saved = saved_runs[(config.dataset, config.p, config.seed, config.branch)]
    saved_auc = {point["epoch"]: point["auc_mean"] for point in saved["checkpoints"]}
    return pd.DataFrame(
        [
            {
                "Epoch": str(point["epoch"]),
                "AUC, this session": f"{point['auc_mean']:.4f}",
                "AUC, saved run": f"{saved_auc[point['epoch']]:.4f}",
            }
            for point in row["checkpoints"]
        ]
    )


def compare_auc(runs, saved_runs):
    """Table 6 of retrained `runs` next to the saved ones."""
    table = auc_table(runs)[["Dataset", "Injection rate"]]
    return table.assign(
        **{
            "AUC, retrained": auc_table(runs)["This work"],
            "AUC, saved runs": auc_table(saved_runs)["This work"],
        }
    )


def table_html(table):
    """HTML of a DataFrame without its index, readable in light and dark themes."""
    return TABLE_STYLE + table.to_html(index=False, border=0, classes="report-table")


def show_table(table):
    """Display a DataFrame without its index."""
    from IPython.display import HTML, display

    display(HTML(table_html(table)))


def show_source(*objects):
    """Display the source code of classes or functions of the package."""
    from IPython.display import Code, display

    display(Code("\n\n".join(inspect.getsource(item) for item in objects), language="python"))
