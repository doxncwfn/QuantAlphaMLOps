# Turnover control (`turnover_control`)

**Status:** decided. It ports Hiếu's notebook (`legacy/notebooks/noshuffle.ipynb`, cell 0), not v27, so there is no oracle: the weight construction is tested against a test-side copy of the notebook's code.

Experiment: `src/qam/portfolio/experiments/turnover_control.yaml`. Code: `src/qam/portfolio/strategies/turnover_control.py`. The PnL comes from the shared v27 simulator ([backtest_costs.md](backtest_costs.md)). The run's leaderboard and tables are qam's evaluation (`origin: qam`).

## Parameters (`strategy.params`)

| Key | Value | Meaning |
|---|---|---|
| `roles` | `[raw_t1, risk_t1, risk_t5]` | Roles to build books for; the first is the base role (dates and returns) |
| `schemes` | `[rank, norm11, top10]` | Score-to-weight schemes |
| `q` | 0.10 | Tail fraction of `top10` |
| `score_decay_window` | 5 | Linear decay window of the scores |
| `position_ema` | 0.45 | Weight on the drifted book in the position EMA |
| `hump_bps` | 1.5 | Trades smaller than this (in bp of weight) are skipped |
| `target_turnover` | 0.30 | Cap on the one-way turnover per step |

For each role and scheme there are two sleeves: `{role}__{scheme}_RAW` (the scheme on the day's scores) and `{role}__{scheme}_DECAY` (the scheme on decayed scores, then the turnover control).

## Schemes

`rank` and `top10` give a gross-2 book, long leg $+1$ and short leg $-1$, when both legs exist, and keep a lone leg at gross 1 on a one-leg day. `norm11` always has gross 2, with unbalanced legs. The turnover control's normalization rescales a one-leg book to gross 2.
- `rank`: the cross-sectional rank, demeaned, each leg scaled to 1.
- `norm11`: the demeaned score divided by its largest absolute value (so in $[-1, 1]$), scaled so that $\sum_i |w_i| = 2$. It is proportional to the score, and the legs are **not** balanced. There is no v27 equivalent.
- `top10`: equal weights on the top and bottom `q` of the rank.

## Score decay

$$\tilde{s}_{i,t} = \frac{\sum_{k=0}^{n-1} (n-k)\, s_{i,t-k}}{\sum_{k=0}^{n-1} (n-k)\, \mathbb{1}[s_{i,t-k}\ \text{present}]}, \qquad n = 5$$

over the present values only. $\tilde{s}_{i,t}$ is missing where $s_{i,t}$ is missing.

## Turnover control (DECAY sleeves)

Day 0 is the target book, normalized on the day's active names. For $t \ge 1$, with $W^{\text{drift}}_t = W_{t-1} \odot (1 + R_{t-1}) / \max(1 + \langle W_{t-1}, R_{t-1}\rangle,\ 10^{-6})$:

1. **Position EMA:** $w = (1 - 0.45)\, W^{\text{tar}}_t + 0.45\, W^{\text{drift}}_t$.
2. **Hump:** a name whose change $|w_i - W^{\text{drift}}_{i,t}|$ is below $1.5 \cdot 10^{-4}$ keeps its drifted weight. Then normalize on the day's active names: legs to $\pm 1$, or a single leg to gross 2. Names no longer active are zeroed, i.e. liquidated that day.
3. **Turnover cap:** with $d$ the drifted book normalized the same way, if $\tfrac{1}{2}\sum_i |w_i - d_i| > 0.30$, blend $w \leftarrow (1-\eta)\, d + \eta\, w$ with $\eta = 0.30 / \text{step}$, and normalize again.

Each $W[t]$ reads scores up to $t$ and returns up to $t-1$, and nothing is fitted or picked on the out-of-sample period, so every sleeve is causal given the scores. The scores themselves carry the $r_{\text{mkt}}$ look-ahead through `beta_60` and `idio_vol_20` ([../05_evaluation/validity_and_known_issues.md](../05_evaluation/validity_and_known_issues.md)).

## Differences from v27 (decided in the port)

| # | Hiếu's notebook (kept) | v27 |
|---|---|---|
| 1 | A one-leg day keeps its leg: at gross 1 in the `rank` and `top10` schemes, rescaled to gross 2 by the turnover control's normalization | `renorm_legs` zeroes the row (the buffer rules keep one leg) |
| 2 | Drift floor $10^{-6}$ on $1 + \text{gross}$ | 0.25 in every construction-side drift ($10^{-6}$ only in the simulator) |
| 3 | EMA on positions, a hard hump and a proportional cap, renormalized each step | partial rebalance, a soft no-trade band, an L1 throttle ([cost_resilient.md](cost_resilient.md)) |
| 4 | Linear score decay | EMA or Kalman smoothing |
| 5 | Names leaving the active set are liquidated the same day | positions drift until the rule removes them |
| 6 | `norm11` (score-proportional) | no equivalent |

## Differences from the notebook (decided in the port)

- **Dates and returns.** The notebook scores each experiment on its own dates and labels. qam puts every role on the base role's dates, as v27 does. A role's day with fewer than 20 scores is masked (no book that day), where the notebook would drop the date and let its book drift through it.
- **Costs.** The notebook charges a linear cost only, reports a gross Sharpe and has no warmup slice. qam charges v27's full costs (linear, borrow, financing, impact) through the shared simulator. The leaderboard headline is v27's Net2 Sharpe from row `warmup` on. The notebook's own statistics ("brain stats", with a per-year table) are kept in the extras, computed on the simulator's gross PnL and traded series.
