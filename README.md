# Bitcoin Temporal GNN: Graph Neural Networks in Anomaly Detection

Temporal GNN with attention for edge and node anomaly detection with motif-aware modeling on the Bitcoin Alpha and OTC trust networks.

## Datasets

- **Bitcoin OTC** and **Bitcoin Alpha** signed trust networks, from [SNAP](http://snap.stanford.edu/data).

## Requirements

- Python 3.14 for local work (see `.python-version`); the `addgraph-reproduction` package supports Python 3.12 or later, so it also installs on Colab.
- Run `uv sync` at the repo root. It installs `addgraph-reproduction` in editable mode, plus torch and torch_geometric for the tests and the notebook.

## Notebooks

| Notebook | Contents |
| --- | --- |
| [`addgraph_reproduction.ipynb`](notebooks/addgraph_reproduction.ipynb) | The experiments behind the [report](docs/attention-temporal-gcn.md) (in Vietnamese): data, model, training, all 60 runs, and the result tables and figures. Its reading guide maps the result tables and figures of the report to their sections. Appendix A shows why dropout is 0, Appendix B how stable the results are |
| [`bitcoin_preprocessing.ipynb`](notebooks/bitcoin_preprocessing.ipynb) | The data analysis of the report |

The outputs are saved in the notebooks, so reading them needs no run. On a Colab T4, the 60 runs take about 17 minutes and the appendices about 9 more.

## Install on Colab

`addgraph_reproduction.ipynb` installs the package itself: open it on a GPU runtime and choose Run all. Two constants in the first code cell control the run:

- `REF` pins the version the package is installed from, the tag `addgraph-v0.1.0`. To use another version of the code, push it and set `REF` to its full commit hash or a tag.
- `SAVE_TO_DRIVE` is `False`, so results stay in the Colab session and are lost when it ends. Set it to `True` to keep them on Google Drive.

The same install by hand:

```bash
pip install torch_geometric==2.8.1 "git+https://github.com/anthinh-io/bitcoin-temporal-gnn@<REF>#subdirectory=src/addgraph_reproduction"
```

`torch` is not a dependency of the package, so Colab keeps its own build.

## Tests

| Command | Runs |
| --- | --- |
| `uv run pytest -m "not network and not gpu"` | Offline tests on the CPU |
| `uv run pytest -m network` | Tests that download the datasets from SNAP |
| `uv run pytest -m gpu` | Tests that need a CUDA device; skipped without one |
| `uv run pytest` | Everything |

The `gpu` tests also carry the `network` marker, because they train on the real data. To run everything on a Colab GPU runtime, clone the repo there, install the package as above plus `pytest`, and run `python -m pytest` at the repo root.

## License

MIT — see [LICENSE](LICENSE).
