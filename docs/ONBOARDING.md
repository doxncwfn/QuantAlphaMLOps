# Onboarding

From a fresh clone to your own experiment. Read this first, then [PLATFORM.md](PLATFORM.md) for how the code works and [../context/](../context/README.md) for the thesis decisions.

## 1. Set up (once)

Needs Python 3.11 or newer.

```bash
git clone <repo URL> && cd <repo folder>
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'          # for W&B: pip install -e '.[dev,tracking]'
pytest -m "not slow"             # synthetic data only; must pass before you change anything
```

`pytest` needs no real data. If it fails on a clean clone, fix that first.

**Settings.** qam reads a few environment variables (full table: [PLATFORM.md §5](PLATFORM.md#5-settings-environment-variables)). On a laptop you need none of them: the warehouse, the tables and the runs default to `data/warehouse/russell1000.duckdb`, `data/` and `runs/` in the repo. Set them in your shell only to move things or change the device:

```bash
export QAM_WAREHOUSE=/path/to/russell1000.duckdb   # another warehouse file
export QAM_DATA_ROOT=/path/to/data                 # where features/ and targets/ go
export QAM_RUNS_ROOT=/path/to/runs                 # where run dirs go
export QAM_DEVICE=cpu                              # auto (default), cpu or cuda
export QAM_THREADS=4                               # pin torch CPU threads (reproducible bits)
export QAM_WANDB=1                                 # log to W&B (needs the tracking extra)
```

qam reads no `.env` file and no config file for paths. Secrets (MotherDuck token, W&B key) stay in your shell environment, never in a file in the repo.

## 2. Get the warehouse (once)

The warehouse is not in git (CRSP data, licensed through WRDS). Copy the MotherDuck database `md:stock_data` into `data/warehouse/russell1000.duckdb` by following [../data/README.md](../data/README.md). You need access to the share first; ask Hào.

## 3. First run: data → train → portfolio

The shipped experiments are v27's three models, two v27 portfolio recipes, Hiếu's turnover-control strategy, and the "v27 fixed" notebook's three models and two portfolio recipes (the `v27pit_*` experiments):

| Experiment | Folder | What it is |
|---|---|---|
| `v27_raw_t1`, `v27_risk_t1`, `v27_risk_t5` | `src/qam/model/experiments/` | same data; trained on `raw_1d`, `risk_1d`, `risk_5d` |
| `v27_suite` | `src/qam/portfolio/experiments/` | v27's portfolio suite: 24 candidates, methods A–G, leaderboard |
| `cost_resilient` | `src/qam/portfolio/experiments/` | v27's turnover-reduction and cost-resilient suite |
| `turnover_control` | `src/qam/portfolio/experiments/` | Hiếu's score-to-position schemes and turnover controls |
| `v27pit_raw_t1`, `v27pit_risk_t1`, `v27pit_risk_t5` | `src/qam/model/experiments/` | the notebook's data stage (burn-in, point-in-time market return, midrank RankGauss), otherwise as the v27 trio |
| `v27pit_cost_resilient` | `src/qam/portfolio/experiments/` | the notebook's cells 14–18 on point-in-time inputs: 24 bases, v27 baselines, cost-resilient pool and ensembles |
| `v27pit_pca_admm` | `src/qam/portfolio/experiments/` | the notebook's cells 20–24: PCA factor-risk ADMM frontier, ERC ensembles, regime forensics |
| `v28_raw_t1`, `v28_risk_t1`, `v28_risk_t5` | `src/qam/model/experiments/` | `v28_fixed` Russell-PIT universe (`russell_pit: true`, lag-1 sectors), 9 July-1 `fold_windows`, `hybrid_lstm_peer_graph` |

They run the full period (2000-07-01 to 2024-12-31) with 1,000 stocks, 14 folds and up to 20 epochs per fold: run them on a machine with a GPU, or see §5 for a smaller copy.

```bash
qam data v27_raw_t1            # builds the feature and target tables (CPU)
qam data v27_risk_t1           # same data section: reuses both tables, only records a data run
qam data v27_risk_t5
qam train v27_raw_t1           # needs the data run of the same experiment
qam train v27_risk_t1
qam train v27_risk_t5
qam portfolio v27_suite        # reads the latest finished train run of each role
```

`qam train <exp>` reads the tables of the latest finished `qam data <exp>` run, so run `qam data` once per model experiment even when the tables already exist. `qam portfolio` names its model experiments under `models:`; each role uses that experiment's latest finished train run.

The "v27 fixed" notebook's chain is the same, on its own trio. Its tables are not v27's (the `data:` sections differ), so `qam data v27pit_raw_t1` builds them once and the other two reuse them:

```bash
qam data v27pit_raw_t1
qam data v27pit_risk_t1
qam data v27pit_risk_t5
qam train v27pit_raw_t1
qam train v27pit_risk_t1
qam train v27pit_risk_t5
qam portfolio v27pit_cost_resilient
qam portfolio v27pit_pca_admm       # needs fold_07..fold_09 among the out-of-sample rows (the shipped splits have them)
```

Most of their sleeves are flagged `oos_tuned` in the leaderboard: their constants were chosen on 2011–2024 results, so their out-of-sample numbers are optimistic ([../context/05_evaluation/validity_and_known_issues.md](../context/05_evaluation/validity_and_known_issues.md)).

The console log prints the run id at the start and at the end.

## 4. Where the outputs land

```
data/features/<key>/, data/targets/<key>/   tables (npy arrays + manifest.json), reused across runs
runs/data/<run id>/                         which tables this data run used or built
runs/train/<run id>/                        the trained models and their predictions
runs/portfolio/<run id>/                    weights, PnL, leaderboard, tables
```

A run id is `<UTC time>_<experiment>_<hash6>`. Every run dir has `experiment.resolved.yaml`, `meta.json` and `run.log`. What to look at first:

| File | What to check |
|---|---|
| `meta.json` | `status: done`; the git sha; `data` (table keys, data run, period); `env` (device, threads, versions) |
| `runs/train/<id>/evaluation/metrics.json` | test rank IC and tail IC, overall and per fold |
| `runs/train/<id>/predictions.parquet` | one score per stock and test date |
| `runs/portfolio/<id>/leaderboard.csv` | one row per sleeve; `oos_selected` rows were picked on the test period; `oos_tuned` rows (v27pit strategies) rest on constants chosen on it |
| `runs/portfolio/<id>/pnl.parquet` | daily PnL series per sleeve |
| `run.log` | what happened, step by step |

Every output file is described in [PLATFORM.md §7](PLATFORM.md#7-runs-and-tables).

## 5. Make a change

Every run is described by a file, so a change is always a new experiment file. Parameters are never passed on the command line, except the data period.

### a. Try different values

1. Copy a shipped experiment: `cp src/qam/model/experiments/v27_raw_t1.yaml src/qam/model/experiments/<name>.yaml`.
2. Change the values. Add a header comment that says what differs and why. Keep YAML in block style (no inline `{...}`).
3. Run `qam data <name>` and `qam train <name>`. Tables are rebuilt only if `data:`, the code that builds them, or the warehouse file changed; otherwise they are reused.

A smaller copy for a quick look: shorten `data.period`, lower `data.universe.top_k`, `splits.n_folds` and `training.max_epochs`, and move `splits.test_start` so every fold keeps training rows (the error says what to change). For a portfolio on your own models, copy a portfolio experiment and point its `models:` roles at your model experiments, one per role with the matching target, or pin a run:

```yaml
models:
  raw_t1:
    run_id: <train run id>
  risk_t1: my_risk_t1
  risk_t5: my_risk_t5
```

`qam data <name> --start 2005-01-01 --end 2015-12-31` overrides the period for one data run and logs a warning; the run records the period it used, and `qam train` follows it.

### b. A new variant (feature set, market state, architecture, loss, selection, calibration, strategy)

Example: a new loss.

1. **Write it** as `src/qam/model/losses/<name>.py`. The file name is the variant name:
   ```python
   from torch import Tensor

   from qam.model.losses.base import Loss


   class MyLoss(Loss):
       name = "my_loss"

       def __init__(self, tau: float):   # every param by name; checked against the YAML
           self.tau = tau

       def __call__(self, scores: Tensor, y: Tensor, valid: Tensor, weight: Tensor) -> Tensor:
           ...   # per date, then averaged; finite and attached to `scores` even when no date counts
   ```
   No registration call: the folder imports every file and the class registers itself by `name`.
2. **Test it** in `tests/test_loss_<name>.py` on small synthetic tensors: check the values, the masking and the point-in-time rule. `tests/test_variant_contracts.py` checks the contract automatically.
3. **Use it** in a new experiment:
   ```yaml
   loss:
     name: my_loss
     params:
       tau: 0.1
   ```
4. **Run** `pytest -m "not slow"`, then `qam data <name>` and `qam train <name>`.

The same steps apply to every family; the base class and its contract are in each folder's `base.py` and in [PLATFORM.md §8](PLATFORM.md#8-adding-a-variant). Do not edit a variant that v27 parity covers: write a new one next to it.

## 6. Run the tests

```bash
pytest -m "not slow"     # everything except the slow tests (the CLI chains among them)
pytest                   # the whole suite, including the slow tests (about 25 minutes)
legacy/v2/run_tests.sh   # the frozen previous platform: 51 passed + 2 known failures (legacy/v2/README.md)
```

`legacy/v2/run_tests.sh` changes into `legacy/v2/` first, so `PY` must be an absolute path; by default it uses the venv beside the repo folder. With the venv from §1: `PY="$PWD/.venv/bin/python" legacy/v2/run_tests.sh`. The 51 + 2 count was taken in the development venv (polars 2.1.0); `test_gappy_stock_is_masked_when_window_has_too_many_missing_days` depends on the environment, so another venv may differ (`legacy/v2/README.md`).

All tests use synthetic data. Parity tests run v27 from `oracles/v27_a5ad0d9/`, or the "v27 fixed" notebook from `oracles/nb_v27_fixed_298035e/`, in a subprocess and compare bit for bit; see [PLATFORM.md §9](PLATFORM.md#9-testing).

## 7. Rules

- **Never commit data:** no warehouse, tables, parquet or run outputs. `data/` and `runs/` are git-ignored. Tests use synthetic data only.
- **Point-in-time:** at decision date t, use only data from before t.
- **A decision changed?** Update the matching file in `context/`. Record open decisions in [../context/open_questions.md](../context/open_questions.md).
