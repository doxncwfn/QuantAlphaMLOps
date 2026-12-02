# Open questions

All open decisions in one place. Remove an item once it is decided, and record the decision on its topic page. Numbers up to 12 are kept from the earlier list (it had no items 1 and 5). Items 2 (partly), 4, 6, 7 (horizon), 8, 9, 10 and 12 were decided by v27 and are recorded on their pages: the filter values ([02_data/universe_filter.md](02_data/universe_filter.md)), the target ([02_data/targets.md](02_data/targets.md)), the loss ([03_model/training.md](03_model/training.md)), the model ([03_model/model.md](03_model/model.md)), the features ([02_data/features.md](02_data/features.md)) and the portfolio layer ([04_portfolio/](04_portfolio/README.md)).

| # | Question | Topic |
|---|---|---|
| 2 | Should the universe refresh follow the Russell reconstitution dates instead of a fixed 60-row cycle? | [universe_filter](02_data/universe_filter.md) |
| 3 | A selected stock stops trading inside the TTL: keep its id in the slot until the next refresh (v27: masked once its window has more than 2 bad rows), or refill the slot from the ranking? | [universe_filter](02_data/universe_filter.md) |
| 7 | Label offset: v27 uses 0 (enter at the close the features end on). Add an offset-1 variant (enter one day later, more conservative)? | [formulation](01_problem/formulation.md) |
| 11 | Join the 2025–2026 data with CRSP (return-based stitching recommended) | [data](02_data/data.md) |
| 13 | Reconcile the warehouse counts: count `silver.v_prices` over 2000-07-03 to 2024-12-31 and compare with the author's 2,927 ids and 10.16M rows. The warehouse's 2,931 securities and 18.7M `prices_daily` rows cover 1925–2024, so they are not directly comparable | [data](02_data/data.md) |
| 14 | Fix the reproduced v27 bugs as new variants and experiments: $r_{\text{mkt}}$ over future members, the SIC look-ahead, `searchsorted` without a match check, the ADMM empty book, day-0 impact, the RankGauss asymmetry and ties, the 5-day gap rule. Which ones, in which order? The `v27pit_*` chain (the "v27 fixed" notebook) already fixes $r_{\text{mkt}}$, the SIC look-ahead (up to `valid_from` $\le t$), RankGauss, the empty book, the $\sigma$ mismatch and the label filter of the portfolio inputs; the others remain | [validity](05_evaluation/validity_and_known_issues.md) |
| 15 | Include delisting returns for held names with no `raw_t1` row (today they earn 0) | [backtest_costs](04_portfolio/backtest_costs.md) |
| 16 | Run the full chain on the real warehouse (CPU, fixed threads) and compare with v27's reported numbers | [reported results](05_evaluation/reported_v27_results.md) |
| 17 | A causal flagship: pick the G bases on the warmup or by walk-forward instead of the best out-of-sample Sharpe | [combining_methods](04_portfolio/combining_methods.md) |
| 18 | Multiple-testing correction for the leaderboards (deflated Sharpe or a similar method) and for the Ledoit–Wolf tests | [metrics](05_evaluation/metrics.md) |
| 19 | Fold stability: drop or merge folds with too few out-of-sample days (fold_01 has about 18) | [metrics](05_evaluation/metrics.md) |
| 20 | Phase-1 report drift: the report describes v5 with 20 features; v27 uses 34. Update the report or state the difference | [validity](05_evaluation/validity_and_known_issues.md) |
| 21 | Port v27's diagnostics (signal analysis, explainability, regimes with expanding thresholds)? | [metrics](05_evaluation/metrics.md) |
| 22 | Fill rule for the 17 delistings with no numeric `dlret` (for example Shumway 1997, as the warehouse `SPEC.md` suggests) | [data](02_data/data.md) |
| 23 | The "v27 fixed" notebook's own results come from a Colab run, on a GPU with fp16 autocast, which cannot be reproduced bit for bit. Run the `v27pit_*` chain on the real warehouse on CPU (fixed threads) to get reproducible numbers, and decide whether the notebook's published numbers are cited at all | [validity](05_evaluation/validity_and_known_issues.md) |
| 24 | Keep the notebook's defects D1 (burn-in hysteresis into the first refresh) and D2 (rows without members, and lone members, mapped to $-0.674$) in a fixed variant, or drop them? | [universe_filter](02_data/universe_filter.md), [features](02_data/features.md) |
| 25 | Point-in-time sectors: keep `valid_from` $\le t$ (a SIC change applies on its own day) or require $< t$; use `valid_to`; add a tie-breaker for same-day rows? | [validity](05_evaluation/validity_and_known_issues.md) |
| 26 | The v27pit strategies' constants (L1 costs, deadzone, blends, pools, ERC caps, PCA sizes, the 4% vol target, the eras and stall folds) were chosen on 2011–2024 results (`oos_tuned`). Re-tune them causally (warmup or walk-forward), or report them only as flagged? | [pca_admm](04_portfolio/pca_admm.md), [cost_resilient](04_portfolio/cost_resilient.md) |
| 27 | The era masks of `v27pit_pca_admm` select from the whole series; restrict them to the out-of-sample rows in a fixed variant? | [pca_admm](04_portfolio/pca_admm.md) |
