# Bitcoin Temporal GNN: Graph Neural Networks in Anomaly Detection

Temporal GNN with attention for edge and node anomaly detection with motif-aware modeling on the Bitcoin Alpha and OTC trust networks.

## Datasets

- **Bitcoin OTC** and **Bitcoin Alpha** signed trust networks, from [SNAP](http://snap.stanford.edu/data).

## Requirements

- Python 3.14 for local work (see `.python-version`); the `addgraph-reproduction` package supports Python 3.12 or later, so it also installs on Colab.
- Run `uv sync` at the repo root. It installs `addgraph-reproduction` in editable mode, plus torch and torch_geometric for the tests and the notebook.

## Install on Colab

The notebooks in `notebooks/` install the package themselves: open one on a GPU runtime and choose Run all. The constant `REF` in the first code cell pins the commit the package is installed from. To use another version of the code, push it and set `REF` to its full commit hash or a tag. The same install by hand:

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
