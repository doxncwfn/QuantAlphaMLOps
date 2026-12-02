# QuantAlphaMLOps

Cross-sectional stock ranking for a long–short strategy (HCMUT thesis). At each decision date a universe of liquid stocks is drawn from a survivorship-free Russell 1000 master list. A market-gated LSTM–Transformer ranks them, the ranking is evaluated with purged walk-forward validation, and portfolio strategies turn the scores into daily weights and PnL after costs.

The package `qam` (`src/qam/`) reproduces the v27 research code bit for bit on synthetic data, in three steps that each read one experiment YAML:

```bash
pip install -e '.[dev]'          # Python >= 3.11; add ,tracking for W&B
# download the warehouse: data/README.md
pytest -m "not slow"             # synthetic data only
qam data v27_raw_t1              # feature and target tables
qam train v27_raw_t1             # train, predict the test blocks, evaluate
qam portfolio v27_suite          # strategies, PnL with costs, statistics (needs all three model experiments trained)
```

Each command writes a new run dir `runs/<task>/<UTC>_<experiment>_<hash6>/` with the resolved experiment, `meta.json` and a log.

## Layout

| Path | Content |
|---|---|
| `src/qam/common/` | Settings, experiment loading, the variant registry, run dirs, table store |
| `src/qam/data_processing/` | `qam data`: universe, feature sets, market states, targets |
| `src/qam/model/` | `qam train`: architectures, losses, selection, calibration, evaluation; model experiments |
| `src/qam/portfolio/` | `qam portfolio`: simulator, strategies, statistics; portfolio experiments |
| `tests/` | Unit and parity tests on a synthetic warehouse |
| `oracles/v27_a5ad0d9/` | Frozen v27 code, the parity reference |
| `docs/ONBOARDING.md` | Start here: setup, data download, first run, making a change |
| `docs/PLATFORM.md` | Architecture, experiments, settings, outputs, testing, parity |
| `context/` | Thesis context: stage methods and decisions, validity and known issues, quarantined v27 results, open questions |
| `reports/` | Proposal, Phase 1 report, thesis (LaTeX) |
| `legacy/` | Earlier work, frozen: `v1/` the original code, `v2/` the previous platform, `notebooks/` Kaggle experiment notebooks |

## Data

Prices come from the project warehouse `data/warehouse/russell1000.duckdb` (CRSP via WRDS). It is not in git: copy it from MotherDuck as described in [data/README.md](data/README.md). CRSP data is licensed: never commit data or outputs.
