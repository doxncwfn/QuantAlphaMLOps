# Validity risks and known issues

**Status:** open. qam reproduces v27 bit for bit, bugs included (lead decision: parity first). Each fix comes later as a **new variant** with a new experiment, never as an edit of a parity-covered part. This page lists what a reader of any v27 result, or of qam's v27 runs, must keep in mind, and, in §6, what changes for the `v27pit_*` runs that reproduce Cường's "v27 fixed" notebook (commit 298035e). Sources: [../../docs/PLATFORM.md](../../docs/PLATFORM.md#10-parity-with-v27) (§10.1 for v27, §10.2 for the notebook), `oracles/v27_a5ad0d9/ORACLE.md`, `oracles/nb_v27_fixed_298035e/ORACLE.md`, and the research notes made while porting both.

**There is no "zero look-ahead" and no "all decided and verified".** PR #2's context claimed both. Neither holds.

## 1. Look-ahead kept for parity

| # | What | Effect | Where |
|---|---|---|---|
| L1 | $r_{\text{mkt}}$ is the mean log return over **every id ever selected in the run**, future members included | `beta_60` and `idio_vol_20` (model inputs) are not point-in-time. Extending `data.period.end` changes their past values. Fixed in the v27pit experiments (`v27_f34_pit`) | [features](../02_data/features.md), [universe filter](../02_data/universe_filter.md) |
| L2 | SIC sectors come from each id's **latest** `security_history` row (`oracles/v27_a5ad0d9/v27/data/bundle.py:263`) | The G5 sector limit, the cost-resilient ADMM sector neutrality, the sector tables. A stock that later changed industry is classified by its final SIC. Fixed in the v27pit strategies, up to L6 | [strategies](../04_portfolio/strategies.md), [combining](../04_portfolio/combining_methods.md), [cost-resilient](../04_portfolio/cost_resilient.md) |
| L3 | The orthogonal core and the A8 pair are chosen on the warmup, and the warmup-period equal-weight schedules already use that set | Look-ahead inside the warmup only; out-of-sample rows are causal | [combining](../04_portfolio/combining_methods.md) |
| L4 | v27's regime analysis uses full-sample tercile thresholds | Diagnostic only, not ported | [metrics](metrics.md) |
| L5 | `tab05_dynamic_persistence_precheck` reads forward Sharpe ratios | Diagnostic by design; not a sleeve | [combining](../04_portfolio/combining_methods.md) |
| L6 | The v27pit point-in-time sectors use the last `security_history` row with `valid_from` $\le t$ (the notebook's rule) | A SIC change already applies on its own `valid_from` day, not strictly before $t$. Same-day ties take the last row DuckDB returns. `v28_*` (`russell_pit: true`) uses strictly lag-1 (`valid_from <= t - 1`) sectors and gates universe eligibility by `silver.russell` June reconstitution | [cost-resilient](../04_portfolio/cost_resilient.md#inputs-the-point-in-time-panel), [PCA frontier](../04_portfolio/pca_admm.md), [universe filter](../02_data/universe_filter.md#russell-1000-pit-gate-v28_-russell_pit-true) |

The look-ahead tests (perturb data after $t_0$, check that nothing before $t_0$ changes) exist only for strategies. The `v27_suite` one excludes the `oos_selected` sleeves; the two v27pit ones cover every sleeve, the `oos_tuned` ones included, but perturb only scores and returns (not $\sigma$, $\beta$, ADV or sectors). Feature sets and market states have none, and one written against `v27_f34` would fail (L1). `v27_f34_pit` has an append-stability test instead: a later end leaves its past features bit-equal, and `v27_f34` fails the same check.

## 2. Selection on the out-of-sample period

| # | What | Effect |
|---|---|---|
| S1 | `G_HierBest_*`, `G_ScoreBest_*` and `G_DynBest_*` are built on the F, B and E ensembles with the best **out-of-sample** net Sharpe. That makes 18 sleeves, the flagship `G_HierBest_G5_FullConstrainedOverlay` among them | qam flags them `oos_selected`. They are not causal results |
| S2 | The "best individual" candidate, the rows that get significance, cost, fold and FF6 tables, and the exported weights are all picked by leaderboard order | Every comparison against them inherits the pick |
| S3 | The cost-resilient baselines F4 and B5 were chosen from the full v27 run. The pillar parameters appear to have been tuned against out-of-sample leaderboards. The v27pit strategies reuse v27's out-of-sample-tuned constants and add their own (L1 costs, deadzone, blend weights, pool members, ERC caps, multipliers, the PCA frontier, the eras and stall folds) | The cost-resilient comparisons are not causal either. qam flags the v27pit sleeves built on such constants `oos_tuned` (12 of 37 in `v27pit_cost_resilient`, all 15 in `v27pit_pca_admm`), with the reason, plus the tables and columns built on the eras and stall folds. Unlike `oos_selected`, nothing is picked during the run and no book reads the future, but the out-of-sample statistics are optimistic |
| S4 | **No multiple-testing correction.** The leaderboard has 112 rows and the cost-resilient suite 59 entries, before counting parameter choices. v27's Ledoit–Wolf $p$-values (for example the flagship against EW-24, [reported_v27_results.md](reported_v27_results.md)) ignore both the selection and the number of trials | Read them as descriptive, not as significance |
| S5 | Fold stability counts a fold when it has more than 10 out-of-sample days. fold_01 has about 270 test rows, 252 of them in the warmup, so about 18 days. The notebook's 14-fold table (`v27pit_pca_admm`) has no minimum at all | "14/14 positive folds" is weaker evidence than it sounds |

A causal version would pick the bases on the warmup or by walk-forward, and would deflate the Sharpe ratios for the number of trials. Both are open ([../open_questions.md](../open_questions.md)).

## 3. Reproduced v27 bugs

**Data stage**
- Prices are cast to float32 in the SQL. Dollar volume is a float32 product, and a missing day counts as 0 in the liquidity sum.
- RankGauss: the asymmetric $u = r/n$ (only the lower clip binds) and an unstable tie order that depends on the whole row; non-member days inside a window are 0 ([features](../02_data/features.md)).
- Not append-stable: a later end date changes past `beta_60`, `idio_vol_20` and RankGauss tie values.
- The 5-day target is missing over every 5-day span that touches a gap ([targets](../02_data/targets.md)).
- Rolling sums depend on the panel's first row (float64 cumulative sums), so the panel must start exactly where v27 starts (550 calendar days of warmup).

**Training stage**
- A batch with no counting date still takes an optimizer step (weight decay applies).
- Both Transformer layers start with identical weights.
- Ranks for the loss target, the rank IC and the tail IC come from an unstable `argsort` (`masked_rank`): tied values get distinct, arbitrary ranks instead of average ranks, so these are not average-rank Spearman correlations. This matters for tied returns such as zeros.
- On CUDA, v27 is not reproducible (fp16 autocast, `cudnn.benchmark`); on CPU, the thread count changes the trained bits ([training](../03_model/training.md)).

**Portfolio stage**
- The row $t-1$ lookup uses `searchsorted` on dates without an exact-match check (`oracles/v27_a5ad0d9/v27/data/bundle.py:192-193`). A date missing from the calendar takes the wrong row, and index 0 wraps to the last row.
- $\sigma$ uses a NaN-propagating `maximum` in the portfolio inputs and the NaN-ignoring `fmax` in the targets.
- **Held names with no `raw_t1` row earn 0**, including on their delisting day, so delisting returns are not fully included ([backtest](../04_portfolio/backtest_costs.md)).
- Impact is charged on day 0 from an empty book; `inception_zero_trade` zeroes only the linear cost.
- The ADMM leaves an **empty book** (sells everything) on a day with fewer than 20 finite scores (tail L1, `oracles/v27_a5ad0d9/v27/cost_resilient/optimizers.py:223`) or fewer than 15 active names (turnover projection, `:358`). Neither happened on the synthetic test data. On real data it can happen on thin days.
- The ADMM runs a fixed 35 or 25 iterations with no convergence check.
- Two drift floors: 0.25 on the construction side, $10^{-6}$ in the simulator.
- Method B and the cost-resilient backtests charge the simulator's own defaults, not the experiment's; qam freezes the keys so a run cannot claim v27's recipe with other costs.

**Where qam is stricter than v27** (valid v27 configs give the same output): a fold with no training row, or a negative slice, raises an error; a missing warehouse raises an error (v27 silently skipped FF6 and the sectors, so `rf` became 0 and every sector `Other_Services`); `splits.val_days >= 1` and `evaluation.tail_q <= 0.5` are enforced; the frozen recipe values are enforced ([../../docs/PLATFORM.md](../../docs/PLATFORM.md), §4.2).

## 4. The reported numbers are not reproduced

- PR #2's portfolio numbers are one run by the author. `grand_summary_v7.csv`, which the PR says its candidates match, is not in the PR.
- **Provenance is unclear.** v27's trainer writes to `outputs/v27/alpha/`, but the portfolio stage reads `outputs/QH_v7/`. Stage 2 does not chain into stage 3 without copying files, so which training run produced the predictions behind the numbers is not recorded.
- qam's parity is proved on synthetic warehouses, on CPU, with a fixed thread count and fixed library versions. **No run on the real warehouse has been compared with v27.** A GPU run, or a different thread count, gives different trained weights, and then different portfolios.
- Hence every number in [reported_v27_results.md](reported_v27_results.md) is unverified.

## 5. Report drift

The phase-1 report describes an earlier version (v5, 20 features). v27 uses 34 features and a different model and portfolio. The report must be updated, or the difference stated, before any v27 result is cited ([../open_questions.md](../open_questions.md)).

## 6. The "v27 fixed" notebook (`v27pit_*`)

The notebook fixes several v27 issues and adds defects of its own. qam reproduces it as written, in separate experiments ([../../docs/PLATFORM.md](../../docs/PLATFORM.md#10-parity-with-v27), §10.2).

**Fixed relative to v27**
- L1: $r_{\text{mkt}}$ averages the point-in-time members of each row ([features](../02_data/features.md)).
- L2: the sectors in force on each date, up to L6 ([cost-resilient](../04_portfolio/cost_resilient.md#inputs-the-point-in-time-panel)).
- RankGauss: `rankgauss_mid` uses midranks, so it is symmetric, ties are stable and the row length does not matter. Non-member days are ranked instead of zeroed.
- The portfolio inputs keep a scored row whose label is missing (v27 dropped it, so its cross-section at $t$ depended on the return realized on $t$), and count a date's cross-section on scores only.
- $\sigma$ in the portfolio is the targets' `fmax` version, with a row-median fill.
- The ADMMs hold the drifted book on a thin day instead of selling everything.

**Defects kept on purpose**
- **D1, burn-in hysteresis.** Refreshes before the start carry their holdings into the first refresh ([universe filter](../02_data/universe_filter.md)).
- **D2, rows without members.** The midrank normalizer floors the member count at 2: every finite cell of a row with no member (the window of the first decision date) becomes $-0.674$, and so does a lone member ([features](../02_data/features.md)).
- **L6** (above), and the notebook's SIC parse `int(float(x))`: `"12345"` and `"2834A"` are `Other_Services` (v27 reads 1234 and 2834).
- The era masks of `v27pit_pca_admm` are literal dates that select from the full series, not the out-of-sample rows: on a test period that starts after 2010, warmup rows would fall inside an era.
- The notebook stops with a `KeyError` when the out-of-sample rows lack folds 07–09; qam raises `ConfigError` before any book is built (the run is recorded as failed).
- Everything else in §3 that the notebook does not touch stays as in v27: float32 prices, the 5-day gap rule, the training-stage quirks, the simulator's day-0 impact and drift floors, the fixed ADMM iteration counts.

**Not reproducible as published.** The notebook is written for Colab and trains on a GPU when it finds one, with fp16 autocast and `cudnn.benchmark`. A run made that way cannot be reproduced bit for bit, by qam or by the notebook. qam's parity with it holds on CPU only (§4). No performance number of the notebook is recorded in these pages.
