# Targets

**Status:** reproduced-as-v27. Decided: the target is the raw return or the return scaled by the lagged volatility $\sigma_{\text{prev}}$, at $h \in \{1, 5\}$. There is no excess-over-market or factor-residual target.

`qam data` always builds all four targets (`targets.TARGET_NAMES`) in one targets table; each model experiment picks one for training and one for evaluation. Code: `src/qam/data_processing/targets.py`, see [../../docs/PLATFORM.md](../../docs/PLATFORM.md).

## Definitions

Let $R_{i,t}$ be `ret_total` of stock $i$ on day $t$ ([data.md](data.md)).

**1-day raw return** (`raw_1d`, also written $Y$):

$$Y_{i,t} = \begin{cases} R_{i,t} & \text{if } \text{close}_{i,t-1} \text{ exists} \\ \text{missing} & \text{otherwise} \end{cases}$$

It is the return realized **on** day $t$, from the close of $t-1$ to the close of $t$. The model at $t$ sees feature rows up to $t-1$ (offset 0, [../01_problem/formulation.md](../01_problem/formulation.md)).

**5-day raw return** (`raw_5d`), compounded in float64:

$$Y^{(5)}_{i,t} = \prod_{k=0}^{4} \left(1 + Y_{i,t+k}\right) - 1$$

It is missing if any of the five days is missing, and on the last 4 rows of the panel.

**Lagged risk** (floor 0.005, `targets.VOL_FLOOR`):

$$\sigma_{\text{prev},i,t} = \max\Big(\text{fmax}\big(\text{vol}_{20,i,t-1},\ \text{vol}_{60,i,t-1}\big),\ 0.005\Big)$$

$\text{vol}_n$ is the sample standard deviation of the raw daily log return over $n$ rows ([features.md](features.md)). $\text{fmax}$ ignores a missing value: if `vol_60` is missing, `vol_20` is used. $\sigma_{\text{prev}}$ is daily, not annualized.

**Risk-scaled targets:**

$$Y^{\text{risk}}_{i,t} = \frac{Y_{i,t}}{\sigma_{\text{prev},i,t}} \quad (\texttt{risk\_1d}), \qquad Y^{\text{risk},(5)}_{i,t} = \frac{Y^{(5)}_{i,t}}{\sigma_{\text{prev},i,t}\sqrt{5}} \quad (\texttt{risk\_5d})$$

Each is missing where its numerator or $\sigma_{\text{prev}}$ is missing.

## The three model experiments

| Experiment | `training.target` | `evaluation.target` | $h$ | Purge |
|---|---|---|---:|---:|
| `v27_raw_t1` | `raw_1d` | `raw_1d` | 1 | 2 |
| `v27_risk_t1` | `risk_1d` | `raw_1d` | 1 | 2 |
| `v27_risk_t5` | `risk_5d` | `raw_5d` | 5 | 6 |

The v27pit trio (`v27pit_raw_t1`, `v27pit_risk_t1`, `v27pit_risk_t5`) has the same targets, horizons and purges. Its targets are built by the same code, but on its own universe: the burn-in (D1, [universe_filter.md](universe_filter.md)) changes the first refreshes, so the targets table differs from v27's in the first years.

The purge is derived, not a key: the longest horizon among the training and evaluation targets, plus 1 ([../03_model/training.md](../03_model/training.md)). The portfolio stage calls the three models by role: `raw_t1`, `risk_t1`, `risk_t5`.

Whatever the training target, the predictions carry `label` = `raw_1d` of the scored date. The portfolio stage uses that label as its daily return ([../04_portfolio/strategies.md](../04_portfolio/strategies.md)).

## Gaps

A one-day hole in a stock's prices at row $g$ makes $Y_g$ missing (no row) and $Y_{g+1}$ missing (no close at $g$). So `raw_5d` and `risk_5d` are missing for every $t \in [g-4, g+1]$. This is v27's rule, reproduced. It is not a look-ahead, but it drops more 5-day rows than a compounding over the available days would ([../05_evaluation/validity_and_known_issues.md](../05_evaluation/validity_and_known_issues.md)).

v27 also built a lagged `beta_prev` and `mom60_prev` next to $\sigma_{\text{prev}}$. Nothing downstream read them, and qam does not build them. The portfolio stage reads the raw `beta_60`, `vol_20` and `vol_60` at row $t-1$ from the features table and recombines $\sigma$ with a NaN-propagating `maximum` ([../04_portfolio/strategies.md](../04_portfolio/strategies.md)).

The v27pit strategies read $\sigma_{\text{prev}}$ itself from the targets table (the `fmax` above, so the mismatch is gone), then fill a missing cell with the median of its date's row, then 0.02, and floor the result at 0.005 ([../04_portfolio/cost_resilient.md](../04_portfolio/cost_resilient.md#the-point-in-time-variant-v27pit_cost_resilient)).

## Stocks with no value at $t + h$

A stock selected at $t$ can have no target. Two cases:

| Case | What happened | Can it still be traded? | Is its ranking meaningful? |
|---|---|---|---|
| 1. Temporary gap | The stock still trades; a price row is missing | Yes | Yes |
| 2. Delisting | The stock stopped trading at or before $t + h$ | No | — (rare) |

**Training: score only the stocks that have a target.** If $K$ slots are real at $t$ and only $j$ of them have a target, the rank correlation of date $t$ uses those $j$ stocks only, both scores and targets. A correlation does not depend on the number of elements, so this is consistent. The other slots are ignored, like masked slots.

**Inference: score every real slot.** No special handling. The risk that some of them delist before $t + h$ is accepted.

Consequences:
- **Delisting returns reach the 1-day targets (`raw_1d`, `risk_1d`) on the delisting day, and the 5-day targets only through the window that ends exactly on it** (the target at $t = d-4$ for delisting day $d$). `ret_total` folds the delisting return into the last trading day. Windows that run past the last price are missing. Within each horizon the objective sees mostly survivors; the effect is small because $h$ is short and delistings are rare. The 17 delistings without a numeric `dlret` carry no delisting return at all ([data.md](data.md)).
- **Backtests should include delisting returns.** v27 does not fully meet this. The portfolio's returns come from the `raw_t1` predictions, so a held name with no `raw_t1` row on a day earns 0 that day, including its delisting day if the slot was masked or the name had left the universe ([../04_portfolio/backtest_costs.md](../04_portfolio/backtest_costs.md), [../05_evaluation/validity_and_known_issues.md](../05_evaluation/validity_and_known_issues.md)).
- Case 1 rarely leaves a real gap in CRSP: when a stock does not trade for a few days, the return over the gap is usually still recorded. A stock drops out only when its target cannot be computed.
