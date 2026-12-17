# Bitcoin Temporal GNN: Anomaly Detection in Dynamic Graphs

Temporal GNN for anomaly detection with motif-aware modeling on the Bitcoin Alpha and OTC trust networks.

## Datasets

- **Bitcoin OTC** and **Bitcoin Alpha** signed trust networks, from [SNAP](http://snap.stanford.edu/data).

## Requirements

- Python 3.13.18 (see `.python-version`)

## Development

Run `uv sync`, then:

| Command | Runs |
| --- | --- |
| `uv run pytest -m "not network and not gpu"` | Offline tests on the CPU |
| `uv run pytest` | Everything; `gpu` tests are skipped without a CUDA device |

## Credits

- Data preprocessing, anomaly injection and snapshot cutting are ported from [TADDY](https://github.com/yixinliu233/TADDY_pytorch) (MIT).
- The AUC of NetWalk and StrGNN is reported by the StrGNN paper, not run here.

## License

MIT — see [LICENSE](LICENSE).
