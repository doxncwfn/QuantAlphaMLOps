# Candidate strategies: 8 rules × 3 roles

**Status:** reproduced-as-v27 (`strategy.name: v27_suite`, also reused by `cost_resilient`).

Three model roles, one per model experiment: `raw_t1` (`v27_raw_t1`), `risk_t1` (`v27_risk_t1`), `risk_t5` (`v27_risk_t5`), set under `models:` in the portfolio experiment. The 8 construction rules are applied to each role's scores, giving **24 candidate books** named `{role}__{rule}` (for example `risk_t5__top10_BetaNeu_InvVol_Buf`). Each candidate has gross 2: long leg $+1$, short leg $-1$. Code: `src/qam/portfolio/` (`inputs.py`, `construction.py`, `strategies/v27_suite.py`), see [../../docs/PLATFORM.md](../../docs/PLATFORM.md).

## Portfolio inputs

`raw_t1` is the **base role**: its predictions decide the dates, the ids, the folds and the returns of every strategy.

The table below is v27's panel. The v27pit strategies read the "v27 fixed" notebook's point-in-time panel instead (score-only rows, $\sigma$ with a median fill, float32 ADV, sectors in force on each date): see [cost_resilient.md](cost_resilient.md#inputs-the-point-in-time-panel).

| Input | Rule |
|---|---|
| Dates | the `raw_t1` prediction dates with at least 20 scored names |
| Ids | every id that `raw_t1` ever scored |
| Daily return $R_{i,t}$ | `raw_t1`'s `label` (`raw_1d` of date $t$). Where `raw_t1` has no row, the return is missing, and the simulator and every drift treat it as **0** |
| Scores | each role's calibrated score on those dates and ids; rows outside them are dropped |
| $\sigma_{i,t}$ | $\max\big(\max(\text{vol}_{20}, \text{vol}_{60}),\ 0.005\big)$ of row $t-1$, raw features. NaN-propagating here, unlike $\text{fmax}$ in the targets ([../02_data/targets.md](../02_data/targets.md)) |
| $\beta_{i,t}$ | `beta_60` of row $t-1$ (raw) |
| Momentum | `mom_252_20` of row $t-1$ |
| ADV | $\max\big(\exp(\text{clip}(\texttt{log\_dollar\_volume\_20}, 0, 28)) - 1,\ 10^6\big)$ of row $t-1$ |
| Factors, $r_f$ | FF6 and `rf` from `silver.market_factor`, forward-filled |
| Sectors | 12 SIC sectors from each id's **latest** `security_history` row: a look-ahead |

Reproduced bugs at this step: the sectors' look-ahead; the lookup of row $t-1$ uses a sorted search on dates without checking for an exact match; the NaN-propagating $\sigma$. See [../05_evaluation/validity_and_known_issues.md](../05_evaluation/validity_and_known_issues.md).

**Timing.** $W[t]$ uses the scores of date $t$ (features up to $t-1$) and returns up to $t-1$. It earns $R_{i,t}$ on day $t$ ([backtest_costs.md](backtest_costs.md)).

## Leg renormalization and beta neutralization

**`renorm_legs`.** With $w^+ = \max(w, 0)$ and $w^- = \max(-w, 0)$:

$$W_{i,t} = \frac{w^+_{i,t}}{\sum_j w^+_{j,t}} - \frac{w^-_{i,t}}{\sum_j w^-_{j,t}}, \qquad \sum_i W_{i,t} = 0,\quad \sum_i |W_{i,t}| = 2$$

A row is zeroed unless **both** legs are non-empty.

**`neutralize_beta`.** Per date, over the names with a finite score and beta (at least 20, else the row is left unchanged), remove the linear dependence of the score on the lagged beta:

$$\tilde{s}_{i,t} = s_{i,t} - \frac{\widehat{\text{cov}}_t(s, \beta)}{\widehat{\text{var}}_t(\beta)}\,\big(\beta_{i,t} - \bar{\beta}_t\big)$$

## The 8 construction rules

$p_{i,t}$ is the cross-sectional percentile rank of the score (average ties). "InvVol" multiplies by $1/\sigma_{i,t}$ (0 where missing).

| # | Rule | Construction |
|---|---|---|
| 1 | `rank_RAW` | weight $\propto \text{rank}(s_{i,t}) - \overline{\text{rank}}_t$, then `renorm_legs` |
| 2 | `top10_RAW` | $+1$ if $p > 0.9$, $-1$ if $p \le 0.1$, equal weights, `renorm_legs` |
| 3 | `top10_InvVol` | rule 2 × $1/\sigma$, then `renorm_legs` |
| 4 | `top10_Buf10_20` | hysteresis: enter the long leg at $p > 0.9$, stay while $p > 0.8$; enter the short leg at $p \le 0.1$, stay while $p \le 0.2$; equal weights, each leg scaled to 1 |
| 5 | `top10_InvVol_Buf` | rule 4 with $1/\sigma$ weights |
| 6 | `top10_BetaNeu_InvVol_Buf` | rule 5 on the beta-neutralized score |
| 7 | `top10_HOLD5` | rule 2 held as 5 overlapping tranches |
| 8 | `top10_InvVol_HOLD5` | rule 3 held as 5 overlapping tranches |

The buffered rules (4–6) scale each leg on its own, so **a day can hold one leg only**, unlike `renorm_legs`. A name that is not scored on a day counts as $p = 0.5$ (it leaves both legs). The quantiles 0.10 and 0.20 are constants.

### Overlapping tranches (`strategy.params.hold_days` = 5)

The book keeps $H = 5$ tranches $T^{(0)}, \dots, T^{(H-1)}$. Each day $t > 0$:

1. Every tranche drifts with the previous day's return:
$$T^{(k)}_t = \frac{T^{(k)}_{t-1} \odot (1 + R_{t-1})}{\max\big(1 + \langle T^{(k)}_{t-1}, R_{t-1}\rangle,\ 0.25\big)}$$
2. The tranche $k^* = t \bmod H$ is replaced by the day's target book.
3. $W^{\text{HOLD}}_t = \text{renorm\_legs}\Big(\frac{1}{\min(t+1, H)} \sum_{k < \min(t+1, H)} T^{(k)}_t\Big)$.

The drift floor here is 0.25, while the simulator uses $10^{-6}$ ([backtest_costs.md](backtest_costs.md)).

## Benchmark

`Bench_EW_Russell1000`: each day, the equal-weight mean of the returns of the names that `raw_t1` scored that day. This is not all of $U_t$, and not the Russell 1000 index. It is treated as a long-only book with gross 1 and no costs.

## The "best single" strategy

v27 names a best individual candidate by its **out-of-sample** net Sharpe. It is used as a reference in the leaderboard and in the significance tests. It is a leaderboard pick, not a causal choice ([../05_evaluation/validity_and_known_issues.md](../05_evaluation/validity_and_known_issues.md)). v27 claims its 24 candidates match a `grand_summary_v7.csv`; that file is not in the PR, so the claim cannot be checked.
