# Bitcoin Temporal GNN: Graph Neural Networks in Anomaly Detection

Temporal GNN with attention for edge and node anomaly detection with motif-aware modeling on the Bitcoin Alpha and OTC trust networks.

## Datasets

- **Bitcoin OTC** and **Bitcoin Alpha** signed trust networks, from [SNAP](http://snap.stanford.edu/data).

## Requirements

- Python 3.14 for local work (see `.python-version`); the `addgraph-reproduction` package supports Python 3.12 or later, so it also installs on Colab.
- Run `uv sync` at the repo root. It installs `addgraph-reproduction` in editable mode, plus torch and torch_geometric for the tests and the notebook.
- Run the offline tests with `uv run pytest -m "not network and not gpu"`.

## License

MIT — see [LICENSE](LICENSE).
