# Metrics

**Status:** reproduced-as-v27 for the metric functions (selection) and the portfolio leaderboard; the test-period evaluator file is qam's own; v27's signal and explainability diagnostics are **not ported**.

Code: `src/qam/model/metrics.py`, `model/evaluator.py`, `portfolio/performance.py` ([../../docs/PLATFORM.md](../../docs/PLATFORM.md)). Every metric is computed within a date, then averaged over dates. Stocks are never pooled across dates.

## Signal metrics (train runs)

Computed on `evaluation.target` over the real slots with a target, on dates with at least 20 such names.

- **Rank IC:** $\text{IC}_t = \text{Spearman}(s_t, y_t)$, the Pearson correlation of the ranks. The ranks come from v27's unstable `argsort` (`masked_rank`), so ties get distinct, arbitrary ranks, not average ranks.
- **Tail IC** (`evaluation.tail_q` = 0.05): the rank IC within the names whose predicted percentile $(\text{rank} + 0.5)/n$ is in the top or bottom 5%. A date needs at least 6 tail names.

`evaluation/metrics.json` is qam's own output (v27 computed no test-period metric at this stage). It holds, overall and per fold, the mean rank IC, its ICIR (mean / std over days, ddof 1, not annualized), the hit share (share of days with rank IC > 0), the mean tail IC and the day counts. `evaluation/metrics_per_date.parquet` holds the daily values. The same metric functions, which are v27's, drive model selection ([../03_model/training.md](../03_model/training.md)). v27's top/bottom 10% hit rate (Hit@10%) exists only in v27's tests.

## Portfolio metrics (`v27_suite` leaderboard)

All on rows from `walk_forward.warmup_days` (252) on, at `costs.baseline_bps` unless the name says otherwise. One row per sleeve, plus the benchmark. Sorted by Net2 Sharpe; the `oos_selected` column flags rows built on an out-of-sample pick.

| Metric | Definition |
|---|---|
| Sharpe | $\bar{r} / (\text{std}(r) + 10^{-12}) \cdot \sqrt{252}$ on daily returns |
| Gross / Net2 / All-In Sharpe | on $g$, on `net` (linear cost at 2 bp), on `net_allin` (all costs) ([../04_portfolio/backtest_costs.md](../04_portfolio/backtest_costs.md)) |
| HAC Sharpe (Lo 2002) | $\text{SR}_{\text{HAC}} = \dfrac{\text{SR}}{\sqrt{\max\big(1 + 2\sum_{k=1}^{5}(1 - k/6)\hat{\rho}_k,\ 0.25\big)}}$; 0 if fewer than 20 days |
| CAGR, compounded MaxDD | $\text{NAV}_t = \prod_{s \le t}(1 + r_s)$, $\text{DD}_t = \text{NAV}_t / \max_{s \le t} \text{NAV}_s - 1$; also the longest underwater spell, the recovery time and the Ulcer index |
| Sortino, Calmar, Omega, VaR/CVaR 95/99, skew, excess kurtosis, worst 5d/20d | standard |
| Positive months / years | share of calendar months / years with a positive return |
| IR vs EW market, vs best individual | information ratio against the benchmark and against the best candidate (an out-of-sample pick) |
| Turnover | `DailyTurn` = mean traded; `AnnTurn_1Way(%)` $= 0.5 \cdot \overline{\text{traded}} \cdot 252 \cdot 100$ |
| Effective N | mean over days of $(\sum_i |w_i|)^2 / \sum_i w_i^2$ |
| `Port_Beta60` | portfolio beta on the lagged `beta_60` (missing beta counted as 1) |
| `Alloc_TO_Ann` | annual turnover of the allocation schedule |

**Significance and robustness** (`tab08_*`), for a short list of names picked from the leaderboard (an out-of-sample choice):
- **Ledoit–Wolf (2008) Sharpe difference test:** $H_0: \text{SR}_A = \text{SR}_B$, HAC (Bartlett, 5 lags) on the four moments $(r_A, r_B, r_A^2, r_B^2)$, giving $\Delta\text{SR}$, $z$, $p$. It compares against `A1_EW_All24` and the best individual. **No correction** for multiple testing or for the out-of-sample selection of the compared rows.
- **Circular block bootstrap:** 1,000 draws, blocks of 21 days, seed 42; 95% intervals for Sharpe, CAGR, MaxDD and $P(\text{SR} > 0)$.
- **Cost sensitivity:** the Sharpe at each `costs.grid_bps`, and the all-in Sharpe at 2 and 5 bp.
- **Fold stability:** the Sharpe per walk-forward fold, kept when the fold has **more than 10 out-of-sample days**. fold_01 has about 270 test rows, of which the first 252 are the portfolio warmup, so it contributes only about 18 days. "Positive in 14 of 14 folds" therefore rests partly on one fold of about a month.
- **FF6 attribution:** Newey–West OLS (5 lags) of $r_t - r_{f,t}$ on MKT, SMB, HML, RMW, CMA, UMD from `silver.market_factor`.
- **Sector exposure, allocation weights:** mean net sector weight (look-ahead sectors), schedule statistics.

## Cost-resilient leaderboard (`cost_resilient`)

A different schema, from v27's `cost_resilient/reporting.py`, with every entry backtested at 2 and 5 bp:
- `Net2_Sharpe`, `Net5_Sharpe`, `AllIn2_Sharpe`, `AllIn5_Sharpe`, the HAC versions, `CAGR2/5`, `MaxDD2/5`, and the H1/H2 half-period Sharpe;
- `Daily1Way(%)` $= 0.5 \cdot \overline{\text{traded}} \cdot 100$;
- `BreakEven_bps` $= \text{SR}_g \big/ \frac{\text{SR}_g - \text{SR}_5}{5}$, a linear extrapolation from the gross Sharpe and the 5 bp Sharpe (0 if $\text{SR}_g \le 0$);
- `GoalPass` = `Daily1Way(%)` $< 30$ and `Net2_Sharpe` $> 1.5$ and `Net5_Sharpe` $> 1.0$ and `MaxDD2(%)` $\le 15$; the rows are sorted by (`GoalPass`, Net5, Net2).

These are v27's own tables `tab01`–`tab07`. The run also writes qam's `v27_suite`-shaped leaderboard of the same sleeves (`origin: qam`).

## v27 diagnostics not ported

The following live in `oracles/v27_a5ad0d9/v27/` and are not in qam ([../../docs/PLATFORM.md](../../docs/PLATFORM.md#11-not-ported-yet)):
- **Signal analysis:** daily ICIR ($\overline{\text{IC}} / \sigma(\text{IC}) \cdot \sqrt{252}$, or $\sqrt{252/5}$ for 5-day targets), decile monotonicity (the Spearman correlation of decile rank with decile return, the share of increasing steps, the D10 − D1 spread), the 1d vs 5d horizon audit, alpha decay, score persistence.
- **Explainability:** gate attribution by feature cluster (Price/ShortMom, Volatility, Price-Volume, SlowMom/Quality, Risk/Tail/Micro); complementarity of the 24 candidates (conditional correlations, position overlap, 5% lower-tail dependence); risk contribution of the EW-24 book ($\text{MCR}_k = (\Sigma w)_k / \sqrt{w^\top \Sigma w}$); FF6 exposure.
- **Regimes:** bull/bear (market NAV below its 200-day mean and a negative 63-day return, lagged), vol and breadth terciles, momentum by the sign of the 63-day MOM factor sum, plus five event windows. **The vol and breadth tercile thresholds are quantiles of the full sample** (`oracles/v27_a5ad0d9/v27/explainability/regime_analysis.py:44-47`), a look-ahead. A second, small one: the lagged NAV, its 200-day mean, vol and breadth series are back-filled (`bfill()`, `:20-36`), so their first rows take later values. A port must use expanding thresholds and no back-fill.
- The cost-resilient Markdown report and the figures (qam writes plot data only).
