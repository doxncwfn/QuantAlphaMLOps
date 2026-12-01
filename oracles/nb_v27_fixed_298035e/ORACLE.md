# Oracle: the "v27 fixed" notebook @ 298035e

`QH_v27_fixed_colab.ipynb` is Cường's notebook from PR #2, commit `298035e`, path
`kaggle_notebook/QH_v27_fixed_colab.ipynb`, byte for byte:

```bash
git show 298035e:kaggle_notebook/QH_v27_fixed_colab.ipynb > oracles/nb_v27_fixed_298035e/QH_v27_fixed_colab.ipynb
```

sha256 `d053e1beb1fde1d351c4634ef166550e348760b755cfb5171d1af58d91729dba` (checked by the driver before every run and by
`tests/test_oracle_nb298.py`).

**Do not edit the notebook.** qam reproduces it bit for bit on CPU, defects included. If it misbehaves on test data,
change the test data or the test config. Its behaviour is captured only through the driver: stubs, namespace
overrides, a line tracer, a shadowed `round`.

`nb.py` is the notebook's cells extracted in order, each headed `# %%%% [i] <kind> (<n> lines)`: the code cells
verbatim, the markdown cells as their text. It is a reading aid, not a runnable script (the markdown is not Python),
and it is frozen too: sha256 `bd93c7e3a037f6502d093d25bf043427297656a10d2c95f40798f4a8fe830479`. Its code text equals
this notebook's cell by cell (test `test_code_cells_equal_research_extract`).

**`NB:L` means line L of `nb.py`.** The `# parity: NB:L` comments in `src/qam`, the tests and the research notes
(`../plans/notes-p5-nb-v27-fixed.md`) all cite it; editing `nb.py` would shift every citation.

## How it is run

`tests/oracle/nb298.py::run_nb_stage(stage, workdir, args)` copies the synthetic warehouse into `workdir`, writes
`workdir/<stage>_args.json` and runs `python -I tests/oracle/nb298_driver.py <stage> <workdir>` from inside `workdir`.
The driver (notes-p5 §1.3):

1. checks the sha256 and installs a recording matplotlib stub (no matplotlib is installed);
2. executes cell 2 filtered to its imports, defs and constants (NB:128-192), then the overrides (cell-2 constants
   only) and the environment: `WAREHOUSE` (refused unless it lies inside the workdir), `OUT_DIR`, `CKPT_DIR`,
   `CACHE_FILE` under `workdir/nb_out/<stage>/`, `DEVICE=cpu`, `USE_AMP=False`, `N_THREADS` and
   `torch.set_num_threads` = `PARITY_THREADS`, `IN_COLAB=False`. These come before cells 4 and 6 because their
   default arguments bind when the `def` runs;
3. executes cells 4 and 6 as definitions only, cell 14 whole, and cells 16-24 verbatim;
4. dumps to `workdir/out/<stage>/` (emptied first). The layout is in the driver's docstring.

Stages: `nb_data` (build + setup, with the line tracer for the intermediates the function deletes), `nb_train`
(`run_experiment` per role), `nb_portfolio` (cells 14-24 twice: as written, then with `round` shadowed for the
unrounded tables), `nb_units` (single functions on crafted inputs). Session fixtures: `nb_aligned`, `nb_unaligned`,
`nb_pf_crafted`, `nb_pf_long`, `nb_train3` (tests/conftest.py).

**Predictions route.** `nb_portfolio` follows the unbroken notebook (notes-p5 §1.3 step 7): cell 8 hands
`run_experiment`'s in-memory frames to cell 16 through `PREDS_MAP`. The driver reads the crafted or `nb_train`
`predictions_<role>.parquet`, casts `date` to `datetime64[s]` (the in-memory dtype; parquet stores no seconds unit and
reads back as `[ms]`) and sets `PREDS_MAP` before cell 16. So `CTX.dates` and every frame index of the portfolio dump
are `datetime64[s]`, and **qam's point-in-time portfolio loader must produce `datetime64[s]` dates** to compare
frames exactly.

**Warehouses.** Every short setup (`nb_aligned`, `nb_unaligned`, `nb_pf_crafted`, `nb_train3`) runs on the
`synth_warehouse_nb298` fixture: `synth_warehouse_wide` (150 stocks, 2015-01-02 + 1100 business days) plus the opt-in
sector cases and the low-vol id of `build_synth_warehouse(sector_cases=True, low_vol=True)`. `nb_pf_long` runs on
`synth_warehouse_long` (100 stocks, 2008-01-02 + 4430 days). Later tasks must run qam on the same warehouse: the
fixture name is `tests.oracle.nb298.NB_SETUPS[<setup>].warehouse`, its build kwargs `NB_SETUPS[<setup>].warehouse_kwargs`,
and the case ids `tests.oracle.nb298.setup_case_ids(<setup>)`.

## Cell map (notes-p5 §1.1)

| Cell | NB lines | What it holds | In scope |
|---|---|---|---|
| 2 | 17-214 | environment (install, Drive, warehouse search, mkdir, device, threads), `find_repo_root`, `seed_all`, constants 128-192 | constants and defs only |
| 4 | 222-703 | `sic_to_sector12_idx`, the `_gpu_*` rolling helpers, `build_or_load_dataset`, `cs_normalize`, `build_market_features`, `setup_dataset`; builds `DS` at import (700-703) | definitions (A); the driver builds `DS` |
| 6 | 711-1087 | batches, `HybridLstmTfm`, loss and metrics, `build_walk_forward_folds`, `train_one`, `predict_with_alpha`, `save_checkpoint`, `run_experiment`, `train_and_save_final_prod_model` | definitions (A) |
| 8 | 1095-1118 | `run_experiment` per role, final production model, manifest | the driver calls `run_experiment` itself; the rest is out |
| 10 | 1126-1387 | `evaluate_suite` and its helpers; no later cell reads any of its names | **out** (P5-5) |
| 12 | 1395-1419 | `load_saved_model`, a reload of the final model | **out** (P5-4) |
| 14 | 1428-2004 | `_load_eval_context` and the portfolio helpers | B |
| 16 | 2010-2203 | 24 base sleeves, v27 baselines, the cost-resilient pool, ERC ensembles, tables | B |
| 18 | 2209-2286 | 2x2 figure (data only) | B, plot data |
| 20 | 2294-2679 | EWMA-PCA cache, `solve_factor_risk_admm`, `solve_closed_form_l2_pca`, forensics 1A/1B/1C | C |
| 22 | 2687-2790 | frontier, R6 ensembles, leaderboard, 14-fold table | C |
| 24 | 2798-2904 | figures A and B (data only) | C, plot data |

Out of scope: cell 8's extras (`train_and_save_final_prod_model`, the inference manifest), cell 10 and cell 12.

## Defects kept for parity

- **D1, burn-in hysteresis.** `pit_start_idx = max(Y_WIN + 1, first_idx - 300)`; the refreshes from there carry
  `prev_set` into the first refresh at or after START (NB:395-415), so `slots`, `active_ids` and the targets differ
  from v27's in the first years.
- **D2, rows before START and lone members.** `cs_normalize` clamps `n_ref` to 2 (NB:604): rows `cut ..
  first_idx - 1` have no member and every finite cell becomes `sqrt(2)·erfinv(-0.5)` = -0.6743 in f16; a lone member
  gets the same; non-members are ranked against the members.
- **Sector `≤ t`.** `searchsorted(valid_from, calendar, side="right") - 1` (NB:566): a SIC change applies on its own
  `valid_from` day. `valid_to` is ignored, a same-day `valid_from` tie takes the last row DuckDB returns (no
  tie-breaker in the `ORDER BY`, NB:359-364), ids before their first row or without history get 11 (Other_Services),
  and the parse is `int(float(siccd))` (so `"12345"` and `"2834A"` are 11).
- **The F07-F09 KeyError.** Cell 22's fold table reads `rd["F07"]`, `rd["F08"]`, `rd["F09"]` (NB:2783): a run whose
  out-of-sample rows (after `WARMUP_DAYS`) hold none of those folds stops with a KeyError. The synthetic portfolio
  setups start the test period early enough to hold them.
- **Fallback paths.** `_load_eval_context` falls back to the relative `outputs/v27_fixed` when `OUT_DIR` does not
  exist or lacks `predictions_raw_t1.parquet` (NB:1438-1440), to `data/warehouse/russell1000.duckdb` when `WAREHOUSE`
  does not exist (NB:1442), reads `predictions_<role>.parquet` from disk when `PREDS_MAP` lacks a role, rebuilds the
  risk panels from the first `dataset_top1000_f34*cache*.pt` when `DS` is missing (sectors all 11 when the cache has
  none, NB:1495), and uses zero FF6 factors when the warehouse file is missing (NB:1500). The driver runs with `cwd`
  = workdir so no relative fallback can reach a real file. `build_or_load_dataset` loads any cache whose `cfg_tag`
  matches (NB:339-344), so the driver refuses to run with a cache file present.
- **`weights_only=False`.** `torch.load` of the dataset cache (NB:341, NB:1482) and of checkpoints (NB:1406)
  unpickles arbitrary objects. That is safe only on files the run wrote itself, which is all the driver ever loads.
