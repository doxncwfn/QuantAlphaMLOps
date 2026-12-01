# Problem statement

**Status:** decided.

## Goal

Rank US stocks cross-sectionally to drive a **balanced long–short portfolio**, and maximize its Sharpe ratio after costs while keeping drawdowns under control.

At each decision date $t$:
1. Select $K$ stocks from the universe (the filter, [../02_data/universe_filter.md](../02_data/universe_filter.md)).
2. Score each of them for the next $h$ days with one model ([../03_model/model.md](../03_model/model.md)).
3. Turn the scores into weights: long the top of the ranking, short the bottom ([../04_portfolio/](../04_portfolio/README.md)).
4. Charge the trades and the positions their costs, and measure the PnL ([../04_portfolio/backtest_costs.md](../04_portfolio/backtest_costs.md)).

## What the model must do

For each real slot, output a score $s_{i,t}$. Sorting the scores gives the ranking. The training objective rewards only the **order** of the scores within a date (a rank correlation, [../03_model/training.md](../03_model/training.md)). After training, the scores are z-scored per date (`calibration.name: cs_zscore`). Some portfolio rules then use the z-score's size, not only its rank: the Method B z blends, the cost-resilient signals and the ADMM optimizer ([../04_portfolio/combining_methods.md](../04_portfolio/combining_methods.md), [../04_portfolio/cost_resilient.md](../04_portfolio/cost_resilient.md)).

## What counts as good

- **Signal.** Stocks ranked higher earn higher returns over $t \to t+h$. Measured by the per-date Spearman rank IC between the scores and the realized target, averaged over dates, and by the tail IC on the top and bottom 5% ([../05_evaluation/metrics.md](../05_evaluation/metrics.md)).
- **Portfolio.** Net Sharpe after costs (2 bp per side as the baseline, then the cost grid), compounded maximum drawdown, and turnover. These are measured out of sample, only on dates after the portfolio warmup.
- A result counts only if it was obtained causally. A row picked by its out-of-sample performance is flagged `oos_selected` and is not evidence on its own ([../05_evaluation/validity_and_known_issues.md](../05_evaluation/validity_and_known_issues.md)).

## Book and cost conventions

The values are in the `costs:` section of each portfolio experiment (`src/qam/portfolio/experiments/`).

| Item | Value | Key |
|---|---|---|
| Book size | \$20,000,000 | `costs.book_size` |
| Gross exposure of a candidate book | 2: long leg $+1$, short leg $-1$ | fixed by the construction rules |
| Linear cost, baseline | 2 bp per side, on the traded amount | `costs.baseline_bps` |
| Cost grid (sensitivity) | `v27_suite` and `turnover_control`: 0, 2, 5, 10, 15 bp; `cost_resilient`: 0, 2, 5, 7.5, 10, 15 bp | `costs.grid_bps` |
| Short borrow | 50 bp per year on the short leg | `costs.borrow_ann` |
| Financing | risk-free rate + 50 bp per year on the long leg above 1 | `costs.financing_spread_ann` |
| Market impact | square root of participation, $\eta = 0.10$ | `costs.impact_eta` |

Some values are frozen at v27's, because v27 hard-codes them: `financing_spread_ann` for every strategy; book size, borrow and impact for `v27_suite` and `cost_resilient`; the baseline and the grid for `cost_resilient` ([../../docs/PLATFORM.md](../../docs/PLATFORM.md), §4.2).

## Evaluation windows

| Window | Dates | Key |
|---|---|---|
| Data period (first universe refresh to last panel row) | 2000-07-01 to 2024-12-31, plus 550 calendar days of feature warmup before the start | `data.period` |
| Model test period (walk-forward folds) | 2010-01-01 to 2024-12-31, 14 folds | `splits.test_start`, `splits.n_folds` |
| Portfolio warmup (causal fits only, no reported statistics) | first 252 rows of the test calendar, about 2010 | `walk_forward.warmup_days` |
| Portfolio out-of-sample | from row 252, about 2011-01-03, to 2024-12-31 | |

From the v27 author's run, unverified: the out-of-sample period has 3,522 trading days and 1,894 distinct ids.

## Scope

In scope: data, universe, features, targets, model, training, portfolio construction, combining, risk overlays, cost modelling and evaluation.

Out of scope: execution and broker integration, live trading, and data after 2024-12-31 (not yet joined, [../02_data/data.md](../02_data/data.md)).
