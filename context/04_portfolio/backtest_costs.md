# Backtest and costs

**Status:** reproduced-as-v27 (v27's `backtest_weights_daily`; qam's shared `simulate`).

Every strategy's books go through one simulator (`src/qam/portfolio/simulator.py`), with the costs of the portfolio experiment ([../../docs/PLATFORM.md](../../docs/PLATFORM.md), §4.2). The simulator is a daily mark-to-market of a weight matrix $W$ [dates × ids].

## The `costs:` keys

| Key | v27 value | Use |
|---|---|---|
| `baseline_bps` | 2.0 | the headline linear cost per side ("Net2") |
| `grid_bps` | `v27_suite`: 0, 2, 5, 10, 15; `cost_resilient`: 0, 2, 5, 7.5, 10, 15 | cost sensitivity |
| `book_size` | 20,000,000 | dollars, for the impact participation and the ADV limits |
| `borrow_ann` | 0.005 | short borrow per year |
| `impact_eta` | 0.10 | impact coefficient $\eta$ |
| `financing_spread_ann` | 0.005 | spread over `rf` on the long leg above 1; frozen for every strategy because the simulator hard-codes it |

## Mark-to-market

Inputs: $W$, the daily returns $R$ (the base role's `label`, **missing set to 0**), the lagged $\sigma$ and ADV, and `rf` ([strategies.md](strategies.md)).

- Gross return: $g_t = \sum_i W_{i,t} R_{i,t}$.
- Drifted book: $W^{\text{drift}}_{i,0} = 0$ and
$$W^{\text{drift}}_{i,t} = \frac{W_{i,t-1}(1 + R_{i,t-1})}{\max(1 + g_{t-1},\ 10^{-6})}$$
- Traded (two-way, gross-2 convention): $\text{traded}_t = \sum_i |W_{i,t} - W^{\text{drift}}_{i,t}|$. Day 0 trades the whole first book: $\sum_i |W_{i,0}| = 2$ for a full book.
- Exposures: long $= \sum_i \max(W_{i,t}, 0)$, short $= \sum_i \max(-W_{i,t}, 0)$.

## The three cost layers

1. **Linear cost:** $\text{tc}_t = \text{traded}_t \cdot c \cdot 10^{-4}$, $c$ in bp per side. `net` $= g - \text{tc}$ (the linear cost only).
2. **Borrow and financing:** $\text{borrow}_t = \text{short}_t \cdot 0.005 / 252$; $\;\text{fin}_t = \max(\text{long}_t - 1, 0) \cdot \big(\max(r_{f,t}, 0) + 0.005/252\big)$. Financing is 0 for a candidate (long leg 1). It bites when an overlay scales a book above 1 (Method G up to 1.35, P3C 1.5×).
3. **Square-root impact:** with $\Delta W = W - W^{\text{drift}}$, book $B$,
$$\text{impact}_t = \sum_i |\Delta W_{i,t}|\; \eta\; \sigma_{i,t} \sqrt{\min\!\left(\frac{|\Delta W_{i,t}|\, B}{\text{ADV}_{i,t}},\ 1\right)}$$
with ADV missing → $50 \cdot 10^6$, floored at $10^6$, and $\sigma$ missing → 0.02, clipped to $[0.003, 0.25]$ (daily).

`net_allin` $= g - \text{tc} - \text{borrow} - \text{fin} - \text{impact}$. The simulator returns 13 daily series (`pnl.parquet`). The leaderboard's statistics use only rows from `walk_forward.warmup_days` on.

## Quirks reproduced from v27

- **Impact on day 0 from an empty book.** The first day trades the whole book from 0, and its impact is charged. The `inception_zero_trade` flag zeroes only the linear cost of day 0, not the impact, and every v27 caller leaves it off.
- **Held names with no `raw_t1` row earn 0.** The returns are the base role's labels, filled with 0. A name held through a buffer, a HOLD tranche or a drift, but not scored that day (masked slot, out of the universe), earns 0. This includes its delisting day, so **delisting returns are not fully included** for held names. On synthetic data, 77 of 6,323 held cells of one HOLD5 sleeve were affected.
- **Two drift floors.** $10^{-6}$ here, 0.25 in every construction-side drift (tranches, constraints, the five-day rebalance, the ADMM).
- **Different defaults per caller.** Method B and the cost-resilient backtests charge the simulator's own default book, borrow and impact, not the experiment's. qam enforces equality through the frozen keys.

All four are listed in [../05_evaluation/validity_and_known_issues.md](../05_evaluation/validity_and_known_issues.md).
