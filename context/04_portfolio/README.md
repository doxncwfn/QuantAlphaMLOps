# 04 · Portfolio

Scores to weights to PnL. Each portfolio experiment names one strategy (`strategy.name`) and the model experiment behind each role (`raw_t1`, `risk_t1`, `risk_t5`).

| File | What it covers | Status |
|---|---|---|
| [strategies.md](strategies.md) | Portfolio inputs, leg renormalization, beta neutralization, the 8 construction rules × 3 roles = 24 candidates, overlapping tranches, the benchmark | reproduced-as-v27 |
| [combining_methods.md](combining_methods.md) | `v27_suite` ensembles: consolidation, the orthogonal core, Methods A, B, D, E, F, the G overlays, the OOS picks, the ablations | reproduced-as-v27 |
| [cost_resilient.md](cost_resilient.md) | `cost_resilient`: the cost slope κ, signal smoothing, rebalancing mechanics, the ADMM optimizer, the cost-aware ensembles; and its point-in-time variant `v27pit_cost_resilient` (the "v27 fixed" notebook's cells 14–18) | reproduced-as-v27; the variant reproduced-as-notebook |
| [pca_admm.md](pca_admm.md) | `v27pit_pca_admm` (the notebook's cells 20–24): causal EWMA-PCA risk factors, the factor-risk L1 ADMM with an in-optimizer vol target and size neutrality, the closed-form L2 book, the upgrade ladder, the ERC ensembles, the era and fold forensics | reproduced-as-notebook |
| [turnover_control.md](turnover_control.md) | `turnover_control`: Hiếu's schemes, score decay and turnover control, and how they differ from v27 | decided (port of Hiếu's notebook, not v27) |
| [backtest_costs.md](backtest_costs.md) | The shared simulator: drift, traded amount, the three cost layers, the `costs:` keys, the simulator quirks | reproduced-as-v27 |

No performance numbers here: see [../05_evaluation/reported_v27_results.md](../05_evaluation/reported_v27_results.md).

Back to [../README.md](../README.md).
