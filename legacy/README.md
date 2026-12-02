# legacy

Earlier work, kept for reference and parity checks. Frozen: do not edit anything here.

| Folder | What it is |
|---|---|
| `v1/` | The original code (`src/`: data, models, training, portfolio, broker) and `metrics.ipynb`. |
| `v2/` | The previous config-driven qam platform as of commit `94f5d74`, with its own tests. Its parity tests compare against `v1/src`. See `v2/README.md`. |
| `notebooks/` | Hiếu's Kaggle experiment notebooks. `noshuffle.ipynb` (cell 0) is the reference of the `turnover_control` strategy. |

The gate: `legacy/v2/run_tests.sh` stays at 51 passed plus the two known failures in `v2/README.md`.
