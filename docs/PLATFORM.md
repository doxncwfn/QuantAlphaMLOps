# Platform guide

How the package `qam` (`src/qam/`) is organised, what each part must provide, what a run writes, and how it is tested against v27. New to the repo? Start with [ONBOARDING.md](ONBOARDING.md). Thesis decisions (what to build and why) live in [../context/](../context/README.md).

## 1. Flow

Three commands, one per task. Tasks talk to each other only through files on disk.

```
model/experiments/<exp>.yaml                          portfolio/experiments/<pexp>.yaml
        │                                                        │
        ▼                                                        ▼
qam data <exp>  ──► data/features/<key>/            qam portfolio <pexp>
  DataProcessor     data/targets/<key>/                Simulator
  runs/data/<id>/        │                               ▲   reads the latest done train run of each role
        │                │ named in the data run's        │   (or a pinned run id) and the warehouse
        ▼                ▼ meta.json                      │
qam train <exp>  ── reads the latest done data run of <exp>
  Trainer → Predictor → Evaluator
  runs/train/<id>/ (model.json, models/, predictions.parquet, evaluation/)
```

`qam data` and `qam train` read the same model experiment. `qam portfolio` reads a portfolio experiment that names the model experiments it uses, one per role.

The code reproduces v27 (Cường's PR #2, frozen in `oracles/v27_a5ad0d9/`) bit for bit on synthetic data, bugs included (§10.1). It also reproduces, as separate variants and experiments, Cường's "v27 fixed" notebook (PR #2 at commit 298035e, frozen in `oracles/nb_v27_fixed_298035e/`), its own defects included: the `v27pit_*` experiments and the `v27pit_cost_resilient` and `v27pit_pca_admm` strategies (§10.2).

## 2. Layout

```
src/qam/
  cli.py                      `qam data|train|portfolio <experiment>`
  common/                     utilities, no orchestration
    settings.py                 the only reader of environment variables (§5)
    config.py                   read, check and freeze an experiment; Strict, VariantSpec, content_hash
    variant.py                  Variant: per-family registry by `name`, load/check, discover
    runs.py                     Run: one run dir per command; latest_done
    cache.py                    TableStore: hashed feature/target tables
    types.py                    data passed between modules (Prices, Universe, Batch, PortfolioInputs, Sleeve, ...)
    io.py, versions.py, errors.py
  data_processing/            `qam data`
    processor.py                DataProcessor (executor)
    prices.py universe.py transforms.py targets.py      shared helpers
    feature_sets/               FeatureSet variants (v27_f34, v27_f34_pit)
    market_states/              MarketState variants (v27_mkt7)
  model/                      `qam train`; evaluation lives here too
    experiment.py               ModelExperiment schema
    experiments/                model experiments (v27_raw_t1, v27_risk_t1, v27_risk_t5; v27pit_raw_t1,
                                v27pit_risk_t1, v27pit_risk_t5; v28_raw_t1, v28_risk_t1, v28_risk_t5)
    trainer.py                  Trainer (executor)
    dataloader.py predictor.py evaluator.py metrics.py runtime.py      shared helpers
    architectures/              Model variants (gated_lstm_transformer, hybrid_lstm_peer_graph)
    losses/                     Loss variants (soft_rank_spearman)
    selection/                  Selector variants (ic_plus_tail, val_ic)
    calibration/                Calibrator variants (cs_zscore, identity)
  portfolio/                  `qam portfolio`
    experiment.py               PortfolioExperiment schema
    experiments/                portfolio experiments (v27_suite, cost_resilient, turnover_control,
                                v27pit_cost_resilient, v27pit_pca_admm)
    simulator.py                Simulator (executor) and the shared `simulate`
    inputs.py construction.py allocation.py performance.py      shared helpers (inputs.py: load_inputs for v27's
                                panel, load_inputs_pit for the notebook's)
    strategies/                 Strategy variants (v27_suite, cost_resilient, turnover_control, v27pit_cost_resilient,
                                v27pit_pca_admm); recipes.py and pit_recipes.py are shared
oracles/v27_a5ad0d9/          frozen v27 source and config: the parity reference. Do not edit (ORACLE.md)
oracles/nb_v27_fixed_298035e/ the frozen "v27 fixed" notebook: the reference of the v27pit variants. Do not edit
                              (ORACLE.md)
tests/                        pytest on synthetic data
  fixtures/                     synthetic warehouse built from the real schema
  oracle/                       runs v27 in a subprocess and compares (runner.py, driver.py, parity.py); runs the
                                notebook the same way (nb298.py, nb298_driver.py)
legacy/                       earlier work, frozen (legacy/README.md)
  v1/                           the original code
  v2/                           the previous config-driven qam (registry + components), with its own tests
  notebooks/                    Hiếu's Kaggle experiment notebooks (turnover_control's reference)
```

## 3. The module pattern

Each of `data_processing/`, `model/` and `portfolio/` has the same three kinds of file:

1. **One executor class** with a fixed flow: `DataProcessor`, `Trainer`, `Simulator`. It declares its experiment schema as `Config`, takes `(exp, resolved, name)` and has `run() -> Path` (the run dir). `cli.py` maps a task to its executor (`EXECUTORS`).
2. **Shared helper files**, named by content (`universe.py`, `dataloader.py`, `allocation.py`, ...). Plain functions and classes. Not selected by name.
3. **Variant folders**, where research choices go. Each holds a `base.py` with an ABC family class and one file per variant. The file name equals the variant's `name` (a test checks this).

How variants work (`common/variant.py`):

- A direct subclass of `Variant` is a family: `FeatureSet`, `MarketState`, `Model`, `Loss`, `Selector`, `Calibrator`, `Strategy`. Each family has its own registry.
- A subclass that sets `name = "..."` registers itself under that name. A name defined twice raises `ConfigError`.
- Each folder's `__init__.py` calls `discover(__name__, __path__)`, which imports every module of the folder. Adding a variant is adding a file; nothing else is edited.
- `Family.load(name, params, /, **runtime)` checks the params and builds the variant. `Family.check(name, params)` checks without building; the experiment schema calls it at load time.
- The check uses the variant's `__init__` signature: every param must be listed by name (`*args`/`**kwargs` are refused), unknown params and missing required params raise `ConfigError` with the accepted list.
- `RUNTIME_ARGS` are values that exist only at run time, passed by the executor, never written in YAML: `Model` gets `inputs` (a `ModelInputs` with the feature and market sizes); `Strategy` gets `warmup` and `purge` (from the experiment's `walk_forward`). The other families have none.
- A variant gets only its own params. The executor gets the whole experiment and hands each part down.

`tests/test_variant_contracts.py` runs for every registered variant: abstract methods implemented, file named like the variant, family constants declared.

## 4. Experiments

Only two folders hold experiments: `src/qam/model/experiments/` (read by `qam data` and `qam train`) and `src/qam/portfolio/experiments/` (read by `qam portfolio`). The CLI argument is the file name without `.yaml`. One file is one experiment; there is no inheritance and no environment overlay.

Rules:

- **Parameters live only in experiment YAMLs.** The only command-line values are `qam data --start/--end` (§6).
- **Block-style YAML.** Nested mappings are written as indented blocks, never inline `{...}`. Short lists of numbers may be inline (`windows: [1, 5, 20, 60]`).
- **Strict and frozen.** Every schema derives from `common.config.Strict` (pydantic, `extra="forbid"`, `frozen=True`). An unknown key fails at load and the error lists the allowed keys. A key given twice in one mapping is refused. Variant params are frozen deep (`FrozenDict`), so a run cannot drift from its resolved file.
- **Variant choices are `{name, params}`** (`VariantSpec`), checked against the variant's `__init__` (§3).
- **Derived values are not keys**: the walk-forward purge, the model input sizes, the market-state width and the test end are computed. A file that declares one is rejected.
- What a value is: a value people change, sweep or ablate goes in YAML with no default; a value whose change makes a different named thing is a constant of the variant file (for example `v27_f34.WARMUP_CALENDAR_DAYS = 550`); epsilons, clips and dtypes are module constants, marked `# parity` where they decide parity.

### 4.1 Model experiment (`ModelExperiment`, `model/experiment.py`)

| Section | Holds | Used by |
|---|---|---|
| `data.period` | `start` (first universe refresh), `end` (last panel row, also the test end) | data |
| `data.universe` | `top_k`, `buffer`, `refresh_days`, `dv_window`, `history_window`, `burn_in_rows` (required, ≥ 0: how far before the first refresh the burn-in refreshes start; 0 for v27/v28, 300 for v27pit), `russell_pit` (bool, default false: gate by `silver.russell` June reconstitution and July-1 boundaries) | data |
| `data.features` | the feature set, `{name, params}` | data |
| `data.market_state` | the market state, `{name, params}` | data |
| `data.normalizer` | `name`: `rankgauss`, `robust` or `rankgauss_mid` (functions in `transforms.NORMALIZERS`) | data |
| `inputs` | `lookback`, `max_missing` | train |
| `splits` | `test_start`, `n_folds`, `val_days`, `embargo`, optional `fold_windows` (explicit `[start, end]` pairs per fold; used by `v28_*`) | train |
| `architecture`, `loss`, `selection`, `calibration` | variants, `{name, params}` | train |
| `training` | `target`, `seed`, `n_seeds`, `max_epochs`, `patience`, `lr`, `weight_decay`, `grad_clip`, `batch_dates`, `shuffle`, `subsample_stocks`, `time_decay_halflife` | train |
| `evaluation` | `target`, `tail_q` | train |

The feature set is declared inside the model experiment's `data:`; there is no separate data experiment. The training sections are optional in the schema (an experiment with only `data:` can build tables), but `qam train` refuses an experiment that lacks one. Targets are one of `raw_1d`, `risk_1d`, `raw_5d`, `risk_5d` (`targets.TARGET_NAMES`); all four are always built.

The shipped model experiments come in three trios. Within a trio the `data:` section is the same, so the three share one features table and one targets table; they differ in `training.target` (`raw_1d`, `risk_1d`, `risk_5d`) and `evaluation.target`.

- `v27_raw_t1`, `v27_risk_t1`, `v27_risk_t5`: v27 (`burn_in_rows: 0`, `v27_f34`, `rankgauss`).
- `v27pit_raw_t1`, `v27pit_risk_t1`, `v27pit_risk_t5`: the "v27 fixed" notebook's data stage. They differ from the v27 trio in three keys only: `burn_in_rows: 300`, `v27_f34_pit` and `rankgauss_mid` (§10.2). `burn_in_rows` is part of `universe`, so both of their tables have their own keys.
- `v28_raw_t1`, `v28_risk_t1`, `v28_risk_t5`: port of `notebooks/v28_fixed.ipynb`. Sets `burn_in_rows: 0`, `russell_pit: true`, `v27_f34_pit`, `rankgauss_mid`, `hybrid_lstm_peer_graph`, `subsample_stocks: 1000`, and 9 July-1 constituent-era `fold_windows` (`2007-07-01`..`2024-12-31`).

**Burn-in** (`universe.burn_in_rows`). With 0, refreshes start on the first row on or after `period.start` (`first_idx`), as in v27. With b > 0, extra refreshes run every `refresh_days` rows from `max(history_window + 1, first_idx - b)` up to `first_idx` (`universe.select`). Their holdings carry into the first main refresh through the retention buffer. They add no ids, slots or membership of their own: the features table stores them apart (§7.2), and only `panel_membership` and the point-in-time `r_mkt` read them.

### 4.2 Portfolio experiment (`PortfolioExperiment`, `portfolio/experiment.py`)

| Section | Holds |
|---|---|
| `models` | role → a model experiment name (its latest done train run is used), or a block with `run_id: <train run id>`. Must name exactly the strategy's `ROLES` |
| `walk_forward` | `warmup_days` (rows before the first walk-forward fit; the out-of-sample period starts there), `purge_days` |
| `costs` | `baseline_bps`, `grid_bps` (cost-sensitivity sweep), `book_size`, `borrow_ann`, `impact_eta`, `financing_spread_ann` |
| `strategy` | the strategy, `{name, params}` |

Role checks, before any run dir is created: every role's train run must use the same tables and period, and its `training.target` must match the role (`raw_t1` ↔ `raw_1d`, `risk_t1` ↔ `risk_1d`, `risk_t5` ↔ `risk_5d`, `strategies/base.KNOWN_ROLE_TARGETS`).

**Frozen values.** v27 hard-codes some values and ignores its YAML for them. A strategy that reproduces such a recipe lists them in `Strategy.FROZEN`, and the experiment check rejects any other value, naming the key and the frozen value. Otherwise a run would claim to be v27's recipe while charging something else.

- `v27_suite`: `costs.book_size` 20000000.0, `costs.borrow_ann` 0.005, `costs.impact_eta` 0.10 (v27's Method B charges the simulator's own defaults). `hold_days` and `overlay` are free: v27 reads them from its YAML.
- `cost_resilient`: the same three, plus `costs.baseline_bps` 2.0 and `costs.grid_bps` `[0, 2, 5, 7.5, 10, 15]`. It takes no params; its P3C ensembles walk forward 252 / 6 rows whatever `walk_forward` says.
- `v27pit_cost_resilient` and `v27pit_pca_admm`: the same five keys as `cost_resilient`, at the notebook's hard-coded values. They take no params. Unlike `cost_resilient`, they honour `walk_forward` as the notebook honours its `WARMUP_DAYS` / `PURGE_DAYS`: the ERC schedules, the tables' out-of-sample rows and the fold table. `v27pit_pca_admm` also raises `ConfigError` before any book is built (the run is recorded as failed) when the out-of-sample rows lack `fold_07`, `fold_08` or `fold_09`, whose Sharpes its fold table averages by name (the notebook stops there with a `KeyError`).
- Every strategy: `costs.financing_spread_ann` 0.005, because the shared simulator hard-codes it (`simulator.FINANCING_SPREAD_ANN`).

## 5. Settings (environment variables)

Machine-specific paths and switches. They are read only in `common/settings.py`, on every call, and never enter an experiment, a hash or a resolved file. There is no `.env` file and no environment YAML: set them in the shell, or leave them unset.

| Variable | Default | Meaning |
|---|---|---|
| `QAM_WAREHOUSE` | `<repo>/data/warehouse/russell1000.duckdb` | the warehouse file |
| `QAM_DATA_ROOT` | `<repo>/data` | holds `features/` and `targets/` |
| `QAM_RUNS_ROOT` | `<repo>/runs` | holds `data/`, `train/`, `portfolio/` run dirs |
| `QAM_WANDB` | unset | `1` logs params and metrics to W&B (needs the `tracking` extra) |
| `QAM_DEVICE` | `auto` | `auto` (CUDA if torch sees one, else CPU), `cpu` or `cuda` |
| `QAM_THREADS` | unset | torch CPU threads for train and predict; unset keeps torch's default |

Defaults hang off the repo root, not the working directory. A relative value set in the environment follows the working directory. The device and the thread count decide the trained bits (§10), so they are recorded in `meta.json` and `model.json`.

## 6. Command line

```
qam data <experiment> [--start YYYY-MM-DD] [--end YYYY-MM-DD]   # file in model/experiments/
qam train <experiment>                                         # file in model/experiments/
qam portfolio <experiment>                                     # file in portfolio/experiments/
```

- `--start` / `--end` exist only on `qam data`. They replace `data.period.start` / `data.period.end`, log a warning when they differ from the file, and the resolved file records the values used. `qam train` then uses the data run's period, with a warning if it differs from the YAML.
- Expected failures (`ConfigError`: a bad experiment, a missing data run, a missing warehouse; `NotBuiltError`: a stage not built yet) print the message without a traceback and exit with code 1. These checks run before the run dir is created, so they leave no failed run behind. Any other exception is a bug and keeps its traceback.
- `python -m qam.cli ...` is the same as `qam ...`.

## 7. Runs and tables

### 7.1 Run dirs

Every command creates a new directory, never overwritten:

```
runs/<task>/<UTC>_<experiment>_<hash6>/      e.g. runs/train/20261130T101500Z_v27_raw_t1_3fa2c1/
  experiment.resolved.yaml    the experiment after overrides; enough to rerun it
  meta.json                   run_id, task, experiment, status (running | done | failed), started, finished,
                              git (sha, dirty), data, inputs, env, error
  run.log                     DEBUG log; the console gets INFO
```

`<hash6>` is the start of the hash of the resolved experiment. If that name is already taken (two runs started in the same second), the dir gets a `_2`, `_3`, ... suffix. A failed run keeps its dir with `status: failed` and the traceback in `error`. "Latest run" (`runs.latest_done`) always means the newest run with `status: done`. Numbers are written to parquet or JSON, never parsed back from `run.log`.

`meta.json` `env` depends on the task: library versions and device `cpu` for data (tables are always built on CPU); library versions, device and threads for train; library versions only for portfolio.

### 7.2 Data: tables

`qam data` writes two tables under `QAM_DATA_ROOT`, each `<kind>/<key>/` with one `.npy` per array and a `manifest.json`:

- `features/<key>/`: calendar, ids, raw and normalized features, market state, universe slots and membership, the refreshes (`refresh_row`, `until_row`, `refresh_sid`), and three arrays added for the notebook's data stage:
  - `burn_refresh_row` [Rb] and `burn_refresh_sid` [Rb, K]: the burn-in refreshes (§4.1), empty (Rb = 0) without burn-in;
  - `r_mkt` [D] f32: the point-in-time market return a feature set computed from the panel (`v27_f34_pit`); all NaN for `v27_f34`, which computes none;
  - `sectors` [D, N] i8 (present when `data.universe.russell_pit` is true): lag-1 point-in-time Fama-French 12 sector index (`valid_from <= t - 1`) for `hybrid_lstm_peer_graph`.

  The key hashes the whole `data:` section, the warehouse identity and the bytes of the code that builds it: `prices.py`, `universe.py`, `transforms.py`, `processor.py`, the market-state file, and every feature-set file of the set's class hierarchy (MRO) below `FeatureSet` (`processor._feature_set_sources`). So an edit to `v27_f34.py` rekeys the `v27_f34_pit` tables, which inherit its formulas. `feature_sets/base.py` is not hashed, although it holds the default `FeatureSet.build_with_panel` (which calls `build`), and neither is `common/types.py`: a behaviour change in either does not rekey any table, so a table built before it is reused as is. The notebook port edited `universe.py`, `transforms.py` and `processor.py`, so every v27 table key changed once: a v27 table built before the port is rebuilt, with the same arrays (the v27 parity tests are unchanged) plus the three new ones.
- `targets/<key>/`: the four targets. The key hashes `period`, `universe`, the feature set's warmup and the warehouse identity, plus the shared code and `targets.py`. A different feature set (same warmup), market state or normalizer reuses the targets table.

The warehouse identity is the file's size and mtime, not its path. Same inputs give the same key, so a table is built once and reused; editing the code that builds it gives a new key. A table appears only when complete (temp dir, then rename). The manifest records the producing run, the `spec` and `code` hashes that make the key, the warehouse identity and the library versions. Library versions are not hashed; reusing a table built under other versions logs a warning. Tables are stored uncut (every panel row); the dataloader applies `lookback`.

The data run's `meta.json` names the two table keys under `data`.

### 7.3 Train

`qam train <exp>` finds its tables through the latest done `qam data <exp>` run: its `data:` section must equal the experiment's (except `period`), and both tables must exist. Run `qam data <exp>` first. Inside `runs/train/<id>/`:

| File | Content |
|---|---|
| `models/<fold>/seed_<s>.pt` | state_dict of the selected epoch, per fold and seed |
| `model.json` | what rebuilds the model and cuts the same batches: architecture, calibration, inputs, feature names, `market_dims`, `batch_dates`, `lookback`, `max_missing`, table keys, data run id, folds and their date bounds, seeds, period, runtime (device, threads) |
| `history.parquet` | every epoch of every (fold, seed): losses, validation IC and score, LR, `selected` |
| `predictions.parquet` | one row per scored slot: `date`, `security_id`, `score`, `label` (raw_1d realized on `date`), `fold` |
| `gate_alpha.parquet` | the model's feature weights per date, when it has them |
| `evaluation/metrics.json` | rank IC and tail IC on `evaluation.target`, overall and per fold |
| `evaluation/metrics_per_date.parquet` | the same per test date |

`meta.json` adds the data run, its table keys and period, the device and threads, and the selected epoch of each (fold, seed). The Predictor reloads the saved weights (it never reuses the in-memory model) and refuses folds whose date bounds differ from `model.json`.

### 7.4 Portfolio

Inside `runs/portfolio/<id>/`:

| File | Content |
|---|---|
| `weights/<strategy>.parquet` | every nonzero weight of every sleeve, long: `sleeve`, `date`, `security_id`, `weight` (f64) |
| `pnl.parquet` | long: one row per (sleeve, date) with the 13 simulator series at the baseline cost (`simulator.BT_SERIES`) |
| `leaderboard.parquet` | the leaderboard unrounded, in v27's order, with `oos_selected`, and `oos_tuned` when the strategy flags any sleeve |
| `leaderboard.csv` | the same rows rounded as v27 rounds them |
| `tables/*.parquet` | the tab08 tables, `cost_grid_all_sleeves`, and every table the strategy returns |
| `plots/nav.parquet` | the data of the PnL figures (NAV and drawdown per sleeve); figures are not drawn |
| `extras.json` | the strategy's picks and lists, and `evaluation`: origin, best individual, top names, under `oos_selected` what rests on a choice made on the out-of-sample period, and under `oos_tuned` (when present) what rests on constants fixed after reading out-of-sample results |

Two flags warn a reader off treating a row as a causal result:

- **`oos_selected`** marks rows picked by out-of-sample performance during the run, as v27 picks them: v27_suite's G sleeves built on the best OOS ensembles, and the best individual of every strategy (the `IR_vs_BestInd` reference).
- **`oos_tuned`** (the v27pit strategies) marks sleeves whose recipe constants (pools, members, caps, multipliers, L1 costs, blend weights) were fixed after reading 2011–2024 out-of-sample results. Nothing is picked during the run and no book reads the future, but the out-of-sample statistics are optimistic. The strategy returns `extras["oos_tuned"] = {"sleeves": {name: reason}, "tables": [...], "columns": [...]}` (checked by `simulator.oos_tuned_block`). The executor writes a boolean `oos_tuned` column after `oos_selected` in both leaderboard files, and the block, with the reasons, under `evaluation.oos_tuned` in `extras.json`. A strategy that returns no such extra (v27_suite, cost_resilient, turnover_control) gets no column, so v27's leaderboards are unchanged. `v27pit_cost_resilient` flags 12 sleeves and no table; `v27pit_pca_admm` flags all 15 sleeves, its five tables (the frontier leaderboard, the fold table, the three forensics tables: they read the literal eras or the stall folds) and the columns `Pre_N5`, `Stall_N5`, `Post_N5`, `Stall(07-09)`.

`meta.json` records `models` (the train run id of each role), `data` (period, table keys, and `warehouse`: the path and identity read for FF6, rf and sectors), `env`, and `evaluation` with `origin`. `origin: v27` means the leaderboard and tab08 files are v27's own evaluation (only `v27_suite`, parity-tested). `origin: qam` means they are qam's evaluation in v27's shape with no v27 counterpart (`cost_resilient`, whose own v27 tables are `tables/tab01`–`tab07`, and `turnover_control`), or with no notebook counterpart (`v27pit_cost_resilient` and `v27pit_pca_admm`, whose notebook tables are their extras under `tables/`, named after the notebook's CSV files).

`qam portfolio` refuses to start when the warehouse is missing, or is not the file the roles' tables were built from (size and mtime compared with the manifests).

## 8. Adding a variant

Write one file in the family's folder, named like the variant; add a test; use it from a new experiment YAML. Templates are the existing variants.

| Family | Folder | Implement | Notes |
|---|---|---|---|
| `FeatureSet` | `data_processing/feature_sets/` | `build(prices) -> RawFeatures` ([D, N, F], row t uses data up to t); optional `build_with_panel(prices, panel)` for a set that also reads the whole price panel and its point-in-time membership (`PanelContext`; the processor always calls this one, and the default calls `build`) | constants `WARMUP_CALENDAR_DAYS`, `NAMES`, `MIN_PANEL_ROWS`. A different window or formula is a new set. `v27_f34` breaks point-in-time on purpose: `r_mkt` averages over all universe ids, future members included, so `beta_60` and `idio_vol_20` are neither point-in-time nor append-stable (§10.1). `v27_f34_pit` subclasses it and overrides `build_with_panel` with the point-in-time `r_mkt`; its `build` raises, since it needs the panel (§10.2) |
| `MarketState` | `data_processing/market_states/` | `build(raw, membership) -> [D, M]` (row t uses data up to t − 1), `dims()` | constant `REQUIRES`: raw feature names it reads; checked against the feature set before any work |
| `Model` | `model/architectures/` | `__init__(self, inputs, <params>)` calling `super().__init__(inputs)`; `score(batch) -> [B, K]` | `forward` zeroes padding slots; optional `feature_weights(batch)` for `gate_alpha.parquet` |
| `Loss` | `model/losses/` | `__call__(scores, y, valid, weight) -> scalar` | per date, then averaged; must return a finite tensor attached to `scores` even when no date counts |
| `Selector` | `model/selection/` | `__call__(scores, y, valid) -> {"score": ..., ...}` | higher `score` is better; the other entries go to `history.parquet` |
| `Calibrator` | `model/calibration/` | `__call__(scores, mask) -> scores`; optional `fit(val_scores, val_y, mask)` | applied per seed, before the seeds are averaged |
| `Strategy` | `portfolio/strategies/` | `build(inp: PortfolioInputs) -> StrategyResult` (sleeves `{name: Sleeve(W, group, schedule)}` and extras) | constants `ROLES`, `BASE_ROLE`, optional `ROLE_TARGETS`, `INPUTS` (which panel: `"v27"` → `load_inputs`, `"pit_nb298"` → `load_inputs_pit`; `inputs.INPUT_LOADERS`), `CANDIDATE_GROUPS`, `EVAL_REFERENCE`, `V27_EVALUATION` (decides `origin`), `FROZEN`, `FROZEN_NOTE`. `W[t]` may use returns up to t − 1 only. Exceptions kept for v27 parity: `inp.sectors` come from each id's latest `security_history` row (a look-ahead, used by Method G and the cost-resilient sector limits), and the `oos_selected` sleeves of `v27_suite` are picked on the out-of-sample period. A strategy on the point-in-time panel reads `inp.sectors_pit` ([T, N] codes in force on each date), never the 1-D `inp.sectors`, which `load_inputs_pit` fills with the last date's labels only; `pit_recipes` refuses 1-D sectors. Optional extras `oos_selected` and `oos_tuned` (§7.4). `inp.simulate` gives PnL with the experiment's costs |

Steps:

1. **Write** `<folder>/<name>.py` with a class that subclasses the family and sets `name = "<name>"`. List every param in `__init__` by name.
2. **Test** it in `tests/` on synthetic data (`tests/fixtures/synth_warehouse.py`, or small arrays). Check values and point-in-time: changing data at t or later must not change outputs before t. The contract tests pick the new variant up automatically.
3. **Use** it in a new experiment file: copy a shipped one, change the section, and say in a header comment what differs.
4. **Run** `qam data` (only if `data:` changed; tables are reused otherwise), `qam train`, `qam portfolio` as needed.

**Point-in-time.** A new variant must use only data before the decision date, whatever the v27 variants do. The exceptions above are reproduced v27 bugs, not a pattern to follow. Look-ahead tests (perturb data after t0, check rows up to t0 are unchanged) exist for strategies, in `tests/test_strategy_*.py`: v27_suite (without its `oos_selected` sleeves), cost_resilient, turnover_control, and the two v27pit strategies (every sleeve, the `oos_tuned` ones included: their constants are fixed before the run). Feature sets and market states have no look-ahead test. `v27_f34_pit` has an append-stability test instead (`tests/test_feature_set_v27_f34_pit.py::test_append_stable`: a later period end leaves `r_mkt`, `raw` and `normalized` bit-equal on the shared rows and ids; the market state is checked to `rtol` 1e-4), and the same check fails on `v27_f34` (`test_v27_f34_is_not_append_stable`). Add one for a new variant.

Not variants: the normalizer (add a function to `transforms.NORMALIZERS` and its name to `NormalizerSpec` in `model/experiment.py`; `rankgauss_mid` is the notebook's) and the targets (`targets.py`, with its horizon in `TARGET_HORIZONS`). A behaviour change to an existing variant that v27 parity covers must be a new variant file, never an edit (§10).

## 9. Testing

```bash
../.venv/bin/python -m pytest -q            # the whole suite, about 25 minutes
../.venv/bin/python -m pytest -q -m "not slow"   # without the tests marked slow (the CLI chains among them)
```

- **Synthetic warehouse.** `tests/fixtures/synth_warehouse.py` builds a DuckDB file with the schema of the real warehouse (`tests/fixtures/warehouse_schema.json`) and none of its data: late listings, delistings, gaps, zero-volume days, SIC codes that change. Fixtures `synth_warehouse` and `synth_warehouse_wide` (150 stocks) in `tests/conftest.py`. Tests never read the real warehouse.
- **Test environment.** `tests/qam_model_env.py:set_env` points `QAM_WAREHOUSE`, `QAM_DATA_ROOT`, `QAM_RUNS_ROOT` and the experiment folders at a temp dir.
- **The oracle subprocess.** v27 reads its config at import time, so it never runs in the test process. `tests/oracle/runner.py:run_oracle` writes a config (`oracles/v27_a5ad0d9/config/v27.yaml`, then `tests/oracle/v27_synth.yaml`, then per-test overrides) and runs `tests/oracle/driver.py` in a fresh interpreter with `PYTHONPATH=oracles/v27_a5ad0d9` and `V27_CONFIG`. The driver refuses to run without a config. The parity configs are in `tests/oracle/parity.py` (`TRACE_CONFIGS`, `TRAIN_CONFIGS`, `PORTFOLIO_CONFIGS`); session fixtures run each once.
- **Bit-exact.** Parity tests compare with `np.array_equal(..., equal_nan=True)` and the same dtype, `torch.equal` for weights, and `DataFrame.equals` plus the schema for parquet. Nothing trained has a tolerance.
- **`PARITY_THREADS`** (`tests/oracle/parity.py`, 4): torch CPU kernels give different bits with a different thread count, so the oracle subprocess and every model parity test pin this count.
- **The notebook oracle subprocess.** The "v27 fixed" notebook runs the same way, never in the test process: `tests/oracle/nb298.py:run_nb_stage` copies the synthetic warehouse into a work dir and runs `tests/oracle/nb298_driver.py <stage>` there in a fresh interpreter. The driver checks the notebook's sha256, stubs matplotlib, loads the cells by AST (definitions only where a cell also does work), pins the device to CPU and the threads to `PARITY_THREADS`, refuses a warehouse outside the work dir, and dumps every intermediate. Stages `nb_data`, `nb_train`, `nb_portfolio` (cells 14–24, run twice: as written, and with `round` shadowed for the unrounded tables) and `nb_units` (single functions on crafted inputs). The setups are in `tests/oracle/nb298.py` (`NB_SETUPS`), and `oracles/nb_v27_fixed_298035e/ORACLE.md` describes them; session fixtures `nb_aligned`, `nb_unaligned`, `nb_pf_crafted`, `nb_pf_long` and `nb_train3` run each once, on the warehouses `synth_warehouse_nb298` (the wide warehouse plus a low-vol id and SIC-history cases: a same-day `valid_from` tie, an id with no history, unparsable codes) and `synth_warehouse_long` (100 stocks from 2008, for `nb_pf_long`, whose test period 2010–2024 holds every era and all 14 folds).
- **The slow chain tests.** `tests/test_portfolio_end_to_end.py::test_cli_chain_data_train3_portfolio` (marker `slow`, a few minutes) runs `qam data` and `qam train` for three roles and then `qam portfolio` through the CLI, and compares with v27's portfolio stage on v27's own trainings. `tests/test_chain_v27pit.py` (marker `slow`) does the same for the v27pit trio and both v27pit strategies against the notebook's own chain (`nb_train`'s predictions feeding `nb_portfolio`).
- **The `legacy/v2` gate.** `legacy/v2/run_tests.sh` runs the frozen previous platform's suite. It must stay at 51 passed with exactly the two known failures listed in [../legacy/v2/README.md](../legacy/v2/README.md).

## 10. Parity with v27

Two frozen oracles: v27 itself (§10.1) and the "v27 fixed" notebook (§10.2). Each runs in a subprocess on synthetic data and is compared bit for bit. The notebook's port is additive: its shared-code changes keep v27's defaults, and the v27 parity tests kept their expected values.

### 10.1 v27 (`oracles/v27_a5ad0d9/`)

**Scope.** Bit-exact equality with `oracles/v27_a5ad0d9/` is proved on synthetic warehouses only, on CPU, with `PARITY_THREADS` threads, and with the library versions of the development venv (Python 3.12, torch 2.14, numpy 2.5, pandas 3.0, polars 2.1, duckdb 1.5, scipy 1.18). Other versions, thread counts or CUDA can change low bits; CUDA runs v27's fp16 autocast and are not reproducible. A full run on the real warehouse has not been compared with v27 yet.

Covered: the data stage (universe, 34 raw features, normalized features, market state, 4 targets) on six configs (`TRACE_CONFIGS`: default, padding, robust, mkt15, wide, earlier_end); training (per-epoch history, selected epoch, every weight tensor), predictions and gate alpha on two configs; the portfolio stage (`v27_suite`: leaderboard, tables, PnL and weights of every sleeve; `cost_resilient`: 59 entries and tab01–tab07) on two configs; and the chain through the CLI.

**v27 bugs reproduced on purpose** (lead decision: parity first; each fix comes later as a new variant):

- SIC sectors come from the latest `security_history` row: a look-ahead.
- `searchsorted` on dates without an exact-match check.
- ADMM leaves an empty book on a day with fewer than 20 finite scores (tail L1) or 15 active names (turnover projection).
- Impact is charged on day 0 from an empty book; `inception_zero_trade` zeroes only the linear cost.
- RankGauss: asymmetric clamp `u = rank / n` and unstable tie order. Membership zeros inside windows.
- `r_mkt` averages over every universe id, future members included, and feeds `beta_60` and `idio_vol_20`; prices are cast to float32; the 5-day target is NaN across gaps.
- Not append-stable: extending the end date changes past `beta_60` and RankGauss values.
- `sigma` uses `np.maximum` in the portfolio inputs but `fmax` in the targets.
- "Best" sleeves are picked on out-of-sample Sharpe (flagged `oos_selected`, §7.4).

`oracles/v27_a5ad0d9/ORACLE.md` gives most of these with v27 source lines (not the `sigma` mismatch or the OOS picks); the reproduced quirks are commented `# parity` in the code.

**Where qam is stricter than v27** (valid v27 configs give the same output): a fold with no training row, or one v27 would slice with a negative end, raises `ConfigError`; a missing warehouse raises `ConfigError` (v27 silently skipped FF6 and sectors); `splits.val_days >= 1` and `evaluation.tail_q <= 0.5`; frozen recipe values are enforced (§4.2).

### 10.2 The "v27 fixed" notebook (`oracles/nb_v27_fixed_298035e/`)

The second oracle is Cường's `QH_v27_fixed_colab.ipynb` (`kaggle_notebook/` in PR #2 at commit 298035e), frozen byte for byte; the driver checks its sha256 before every run. Its `ORACLE.md` holds the cell map, how the driver runs it, and the defects kept. Next to it, `nb.py` is the frozen extract of its cells in order (`test_code_cells_equal_research_extract` keeps the code equal to the notebook's); a `# parity: NB:L` comment cites line L of `nb.py`. qam reproduces its method as new variants and experiments next to v27's, never as edits of them:

| Notebook | qam |
|---|---|
| cell 4, data stage | `universe.burn_in_rows` and `universe.panel_membership`, the feature set `v27_f34_pit`, the normalizer `rankgauss_mid`; experiments `v27pit_raw_t1`, `v27pit_risk_t1`, `v27pit_risk_t5` |
| cell 6, training | unchanged: the notebook's `run_experiment` on v27's dataset gives v27's predictions bit for bit, so the v27pit experiments use v27's architecture, loss, selection and calibration |
| cell 14, `_load_eval_context` | `inputs.load_inputs_pit`, picked by `Strategy.INPUTS = "pit_nb298"` |
| cell 14 and 20 helpers | `strategies/pit_recipes.py` (ported where qam's helpers differ in any bit or in memory layout, reused where they are equal) |
| cells 16–18 | the strategy `v27pit_cost_resilient` |
| cells 20–24 | the strategy `v27pit_pca_admm` |

Out of scope: cell 10 (`evaluate_suite`; no later cell reads it), cell 12 (a local model loader) and cell 8's final production model and inference manifest.

**Scope.** As in §10.1: synthetic warehouses, CPU, `PARITY_THREADS` threads, the dev venv's library versions. The driver forces CPU and turns AMP off. As written, the notebook trains on CUDA when it finds one, with fp16 autocast and `cudnn.benchmark`; such a run is not reproducible bit for bit, neither by qam nor by the notebook. Its own results come from such a run (it is written for Colab), and no run on the real warehouse has been compared with it.

Covered, bit for bit (dumps of the notebook against `qam` runs on the same warehouse):

- the oracle itself: `tests/test_oracle_nb298.py` (frozen bytes, loader, stages);
- the data stage on `nb_aligned` and `nb_unaligned` (an aligned burn-in grid, and one clamped at `history_window + 1`): the refreshes with the burn-in ones, `panel_membership`, `r_mkt`, the 34 raw features, the normalized features, the market state, the slots, the `bad_cs` windows, the targets and the decision rows, on the rows the notebook keeps (`tests/test_universe_burn_in.py`, `test_feature_set_v27_f34_pit.py`, `test_normalizers.py`, `test_data_v27pit.py`);
- training on `nb_train3`: the history, the selected epochs, every weight tensor, the predictions and the gate alpha (`tests/test_train_v27pit.py`);
- the portfolio inputs on `nb_pf_crafted` and `nb_pf_long` (`tests/test_portfolio_inputs_pit.py`), the ported helpers on crafted edge cases (`tests/test_pit_recipes.py`), and both strategies on both setups: every book, schedule and backtest series, every table rounded and unrounded, and the chart data (`tests/test_strategy_v27pit_cost_resilient.py`, `test_strategy_v27pit_pca_admm.py`);
- the chain through the CLI (`tests/test_chain_v27pit.py`).

The look-ahead tests of both strategies change scores and returns from t0 on and check every sleeve before t0, the `oos_tuned` ones included. They do not change σ, β, ADV or sectors.

**What the v27pit variants fix**, against the v27 issues of §10.1:

| v27 | v27pit |
|---|---|
| `r_mkt` averages every universe id, future members included (`beta_60`, `idio_vol_20` read the future) | `v27_f34_pit`: `r_mkt` on row t averages the ids that hold a slot on row t, burn-in refreshes included, over every panel id. `beta_60` and `idio_vol_20` are point-in-time, and `r_mkt`, the raw and the normalized features are append-stable bit for bit (`test_append_stable`) as long as a later end adds no panel id: one more column changes the low bits of the mean |
| Sectors from each id's latest `security_history` row | `sectors_pit` [T, N]: the code in force on each date (`load_inputs_pit`), read by every sector step of both strategies and by the generic sector table |
| RankGauss: asymmetric `u = rank / n`, an unstable tie order that depends on the whole row, zeros for non-member days | `rankgauss_mid`: the midrank against the sorted member values, so `u` is symmetric, tied values share one value, and the row length does not matter; a non-member cell is ranked against the day's members instead of set to 0 |
| The loader keeps a scored row only if its label (the return realized on t) exists, and counts a date's cross-section on those rows | `load_inputs_pit` keeps every scored row (a missing return earns 0) and counts scores only |
| The ADMMs leave an empty book on a thin day (fewer than 20 finite scores, or 15 active names) | every notebook solver holds the drifted book on a thin day |
| σ: a NaN-propagating `maximum` in the portfolio, `fmax` in the targets | `load_inputs_pit` reads the targets table's `sigma_prev` (`fmax`), fills a missing cell with its row's median, then 0.02, and floors at 0.005 |

**What they keep**, on purpose:

- **D1, the burn-in hysteresis.** Burn-in refreshes start up to 300 rows before the first refresh and carry their holdings into it through the buffer, so the slots, the active ids, the targets and the market state differ from v27's in the first years.
- **D2, rows before the start and lone members.** `rankgauss_mid` floors the member count at 2. A row with no member (every row before the first refresh; the last `lookback` of them form the first decision date's window, so they reach training) maps every finite cell to `sqrt(2)·erfinv(-0.5)` = -0.674; a lone member gets the same value.
- **Sectors `valid_from ≤ t`.** A SIC change applies on its own `valid_from` day, not strictly before t. `valid_to` is ignored, a same-day tie takes the last row DuckDB returns, an id before its first row or with no history is `Other_Services`, and codes are parsed with `int(float(x))` (`"12345"` and `"2834A"` are `Other_Services`; v27 reads 1234 and 2834).
- **The out-of-sample choices.** The recipe constants reuse v27's out-of-sample-chosen ones and add the notebook's own; their sleeves are flagged `oos_tuned` (§7.4). The era dates and the stall folds of `v27pit_pca_admm` were read off 2011–2024 results, and its era masks select from the full series, not the out-of-sample rows: on a test period that starts after 2010, warmup rows would fall inside an era. No multiple-testing correction; the 14-fold table counts every fold whatever its number of out-of-sample days.
- **Everything else v27 does**: float32 prices, the 5-day target over gaps, the training-stage quirks, the shared simulator (day-0 impact, the two drift floors, the hard-coded financing spread), the fixed ADMM iteration counts, the market state `v27_mkt7` (right in value but not bit append-stable), and `searchsorted` on dates without a match check (exact here: prediction dates are calendar rows).

**Ported, not reused.** Bit-exactness needs the notebook's own operations. `pit_recipes.py` therefore ports, among others, the constraints (sector sum order), both cost-resilient ADMMs, Method G, the ERC solver and schedule (SLSQP `maxiter` 160 where v27 runs 180), and three helpers that qam already had but that differ in the last bits or the memory layout: `ledoit_wolf_cov_nb`, `lo_hac_sharpe_nb` and `consolidate_nb`.

**Where qam is stricter than the notebook** (valid layouts give the same output): `v27pit_pca_admm` raises `ConfigError` before any book is built (the run is recorded as failed) when the out-of-sample rows lack `fold_07`–`fold_09` (the notebook raises `KeyError` after building every book); folds the notebook clamps with `max(0, …)` raise `ConfigError`; a missing warehouse raises (the notebook falls back to relative paths and zero FF6 factors); the notebook's fallback branches (a cached `.pt` dataset, `outputs/v27_fixed`) are not ported.

## 11. Not ported yet

- The diagnostics, under `oracles/v27_a5ad0d9/v27/`: `signal_analysis/` (alpha decay, decile monotonicity, horizon audit, score persistence), `explainability/` (gate attribution and clusters, factor exposure, regime analysis, risk contribution) and `eda/`.
- The figures: plots are written as data only (`plots/nav.parquet`); matplotlib is not a dependency.
- The cost-resilient Markdown report and its figures (`fig01`–`fig06`); its tables tab01–tab07 are ported.
- From the "v27 fixed" notebook: cell 10 (`evaluate_suite`), cell 12 (the local model loader) and cell 8's final production model and inference manifest. Its figures are written as data tables only (`cost_decay`, `nav5`, `ladder`).
- A Modal wrapper for the new package. `requirements.txt` mirrors the runtime dependencies and is kept for that future image; nothing installs it today.
