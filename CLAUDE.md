# CLAUDE.md

Context for AI coding agents working in this repository. Read this first, then the two linked documents:

- @context/README.md: thesis context: problem, data (universe, targets, features), model and training, portfolio, evaluation (metrics, validity and known issues, quarantined v27 results), open questions
- @docs/PLATFORM.md: how the code works (layout, module pattern, experiments, settings, outputs, testing, parity)
- docs/ONBOARDING.md: step-by-step guide for new team members (setup, data, first run, making a change)

## Project

**QuantAlphaMLOps**: HCMUT thesis by Hào, Cường and Hiếu. Cross-sectional ranking of US stocks for a long–short strategy. At each decision date t, a universe of top-k liquid stocks is drawn from a survivorship-free Russell 1000 master list (2000–2024, CRSP via WRDS). A market-gated LSTM per stock plus a Transformer across stocks scores them; scores are judged by per-date rank IC, and portfolio strategies turn them into weights and PnL after costs.

The package `qam` (`src/qam/`) reproduces v27 (Cường's PR #2, frozen in `oracles/v27_a5ad0d9/`) bit for bit, bugs included. As separate variants and experiments (`v27pit_*`), it also reproduces Cường's "v27 fixed" notebook (PR #2 at commit 298035e, frozen in `oracles/nb_v27_fixed_298035e/`), its defects included. The `v28_*` experiments (`v28_raw_t1`, `v28_risk_t1`, `v28_risk_t5`) port `notebooks/v28_fixed.ipynb`: `data.universe.russell_pit: true` gates eligibility against `silver.russell` using June reconstitution (`d.month >= 7 -> d.year` else `d.year - 1`) and July-1 era refreshes, adds lag-1 PIT sectors (`valid_from <= t - 1`), uses 9 constituent-era `splits.fold_windows`, and runs `hybrid_lstm_peer_graph` (`HybridLstmPeerGraph`) with anti-sink entropy regularization. Parity is proved on synthetic data, on CPU, with `PARITY_THREADS` torch threads and the library versions of the dev venv (docs/PLATFORM.md §10). Layout:
- `qam data|train|portfolio <experiment>`; each task has one executor (`DataProcessor`, `Trainer`, `Simulator`) with a fixed flow.
- Modules: `common/` (utilities), `data_processing/`, `model/` (evaluation inside), `portfolio/`. Research changes go into **variant folders** (`feature_sets/`, `market_states/`, `architectures/`, `losses/`, `selection/`, `calibration/`, `strategies/`): one file per variant, registered by its `name`.
- Experiments: `src/qam/model/experiments/*.yaml` and `src/qam/portfolio/experiments/*.yaml` only.
- Frozen, do not edit: `oracles/v27_a5ad0d9/`, the notebook `oracles/nb_v27_fixed_298035e/QH_v27_fixed_colab.ipynb` and its cell extract `nb.py` (what `# parity: NB:L` cites), `legacy/` (`v1/` the original code, `v2/` the previous config-driven platform, `notebooks/` Hiếu's Kaggle notebooks). Reports (LaTeX) are in `reports/`.

## Invariants (do not change silently)

- **Point-in-time:** at decision date t, only data strictly before t. Feature row t uses prices up to t and the model window ends at t − 1; market-state row t uses data up to t − 1; a strategy's `W[t]` uses returns up to t − 1.
  - Exceptions kept on purpose for v27 parity (docs/PLATFORM.md §10.1): `v27_f34` computes `r_mkt` over all universe ids, future members included, so `beta_60` and `idio_vol_20` are neither point-in-time nor append-stable; portfolio sectors come from each id's latest `security_history` row (`load_inputs` in `portfolio/inputs.py`), which Method G and the cost-resilient sector limits use; the `oos_selected` sleeves of `v27_suite` are picked on the out-of-sample period.
  - The v27pit chain (the "v27 fixed" notebook, docs/PLATFORM.md §10.2) holds the invariant in its data stage (`v27_f34_pit`: a point-in-time `r_mkt`; in value only: its mean and the market state's run over columns that include later ids, so their low bits can move with the end date) and its portfolio stage, with one exception kept for parity: point-in-time sectors use `valid_from ≤ t`, so a SIC change applies on its own day. `load_inputs_pit` sets `PortfolioInputs.sectors_pit` ([T, N], the codes in force on each date). A PIT strategy must read `sectors_pit`, never the 1-D `sectors`, which on PIT inputs holds the last date's labels only (a look-ahead; `pit_recipes` refuses 1-D sectors). Most of its sleeves' constants were chosen on 2011–2024 results: those sleeves are flagged `oos_tuned`, not `oos_selected` (fixed before the run, no pick during it).
  - New variants must hold the invariant. Look-ahead tests (perturb future data, check the past is unchanged) cover strategies, in `tests/test_strategy_*.py` (v27_suite, cost_resilient, turnover_control, v27pit_cost_resilient, v27pit_pca_admm); the v27_suite one excludes the `oos_selected` sleeves, the v27pit ones cover every sleeve but perturb scores and returns only, not σ, β, ADV or sectors (docs/PLATFORM.md §10.2). Feature sets and market states have no look-ahead test; `tests/test_feature_set_v27_f34_pit.py` has an append-stability test (a later end leaves the past bit-equal; `v27_f34` fails it).
- **Cross-sectional:** losses and metrics are computed within one date, then averaged. Never pool stocks across dates.
- **Order-free stock slots:** no positional or identity encoding for stocks. The stock-ID embedding in `legacy/v1/src/models/hybrid_embedded.py` was dropped for memorization.
- **Masking:** a slot is masked when it is padding (fewer than k eligible) or its window has more than `inputs.max_missing` rows with a missing feature. Masked slots score 0 (`Model.forward`), are left out of the loss, the metrics and `predictions.parquet`; a missing target also masks the slot out of the loss and the metrics.
- **Walk-forward only:** expanding folds; purge = longest target horizon in use + 1 (`model/dataloader.purge_rows`: 2 for 1-day targets, 6 for `risk_t5`). Each fold drops `purge` rows between train and validation and `purge + splits.embargo` rows between validation and test. `embargo` and `val_days` count decision rows, not calendar days. `training.shuffle` only reorders training dates inside a fold. Never shuffle across time.
- **Use `security_id`** (= CRSP PERMNO), never ticker, as the key.
- **v27 parity:** the parity tests (`tests/oracle/` runs `oracles/v27_a5ad0d9/` in a subprocess; `tests/test_*` compare bit for bit) must keep passing. A behaviour change to a parity-covered part is a new variant file plus a new experiment, never an edit; the reproduced v27 bugs are listed in docs/PLATFORM.md §10.1.
- **Notebook parity:** the same holds for the v27pit variants against `oracles/nb_v27_fixed_298035e/` (driver `tests/oracle/nb298_driver.py`); what they fix and what they keep is in docs/PLATFORM.md §10.2.
- **`legacy/v2` gate:** `legacy/v2/run_tests.sh` stays at 51 passed plus the two known failures in `legacy/v2/README.md`.

## Running

```bash
# Python ≥ 3.11. During development the sibling venv is used: ../.venv
pip install -e '.[dev]'                  # add ,tracking for W&B
../.venv/bin/python -m pytest -q         # synthetic data only; about 25 min; -m "not slow" skips the slow tests
qam data v27_raw_t1 [--start YYYY-MM-DD] [--end YYYY-MM-DD]   # then v27_risk_t1, v27_risk_t5
qam train v27_raw_t1                                         # then v27_risk_t1, v27_risk_t5
qam portfolio v27_suite        # needs a finished train run of all three model experiments (its roles)
# the "v27 fixed" notebook: qam data / qam train v27pit_raw_t1, v27pit_risk_t1, v27pit_risk_t5, then
qam portfolio v27pit_cost_resilient   # and v27pit_pca_admm
# v28_fixed (Russell-PIT + HybridLstmPeerGraph):
qam data v28_raw_t1 && qam train v28_raw_t1   # also v28_risk_t1, v28_risk_t5
```

- The CLI flags are only those in `src/qam/cli.py`: `--start`/`--end` on `qam data`, nothing else. Check that file before writing a command.
- Paths and switches come from environment variables read only in `src/qam/common/settings.py`: `QAM_WAREHOUSE` (default `data/warehouse/russell1000.duckdb`), `QAM_DATA_ROOT` (`data/`), `QAM_RUNS_ROOT` (`runs/`), `QAM_WANDB`, `QAM_DEVICE`, `QAM_THREADS`. There is no `configs/env`, and qam reads no `.env` file.
- The warehouse is git-ignored; it is copied from MotherDuck `md:stock_data` (see `data/README.md`).
- Bit-exact reproduction needs CPU, the same torch thread count (`QAM_DEVICE=cpu`, `QAM_THREADS`) and the same library versions.

## Rules for this repo

- **Never commit data.** CRSP/WRDS data is licensed: no warehouse files, tables, parquet or run outputs in git (`data/`, `runs/` are ignored). Tests use synthetic data only (`tests/fixtures/synth_warehouse.py`).
- **Secrets:** API keys (MotherDuck, W&B, Alpaca) come from the environment or Modal secrets. Never read `.env*` files and never hardcode keys.
- **Remote is read-only from this machine.** The repo was cloned with a read-only deploy key (SSH alias `github-thesis`). Claude does not run `git pull`/`push`; the user does. Local commits are fine.
- **Ask before installing packages.**
- **Parameters live only in experiment YAMLs** (`model/experiments/`, `portfolio/experiments/`). Do not add command-line overrides or environment variables for parameters; the only command-line values are `qam data --start/--end`, which win over the file and log a warning. Environment variables hold paths and machine switches only.
- **YAML is block style:** no inline `{...}` mappings.
- **Never edit** `oracles/v27_a5ad0d9/`, `oracles/nb_v27_fixed_298035e/QH_v27_fixed_colab.ipynb` and `nb.py`, or anything under `legacy/`. If v27 or the notebook misbehaves on test data, change the test data or the test config.
- A new variant needs a test; a new configuration is a new experiment YAML with a header comment saying what differs.
- Keep `context/` in sync when a decision changes. Record open decisions in `context/open_questions.md`.
