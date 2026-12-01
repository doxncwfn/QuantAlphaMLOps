# Formulation and the flow at date t

**Status:** decided; the offset is open. Notation: [../README.md](../README.md).

## The flow at date t (v27, as qam runs it)

```
silver.v_prices (daily prices, total returns)
   │
   ▼
Universe filter, refreshed every 60 rows ──► K = 1000 slots at t (padding and gappy windows masked)
   │
   ├── per slot: 34 raw features, rows [t − 60, t) ── RankGauss per date ──► X_t   [K, L, F]
   └── market state M[t]: 28 values built from data up to t − 1 ───────────► gate α_t over the F features
                                                                                    │
   X_t ⊙ α_t ──► LSTM per slot ──► Transformer across the K slots ──► score s_i,t ──► z-score per date
                                                                                    │
   portfolio rules: W[t] from scores at t and returns up to t − 1 ◄─────────────────┘
   │
   ▼
simulator: PnL_t = Σ_i W_i,t · R_i,t, minus costs
```

1. **Universe.** The filter keeps $K$ slots, refreshed every TTL rows ([../02_data/universe_filter.md](../02_data/universe_filter.md)).
2. **Stock inputs.** Each slot gets its window of 34 normalized features over rows $[t-L, t)$ ([../02_data/features.md](../02_data/features.md)).
3. **Market state.** One vector $M[t] \in \mathbb{R}^{28}$ per date. It does not become tokens: it gates the features, giving the same weight vector to every stock on that date ([../03_model/model.md](../03_model/model.md)).
4. **Model.** One score per real slot. Scores are comparable only within the date.
5. **Portfolio.** Rules turn the scores into weights $W[t]$, and the simulator charges costs ([../04_portfolio/](../04_portfolio/README.md)).

v27 has no stock-level static features: the sector is not a model input. SIC sectors are used only in the portfolio stage, for sector limits.

## Timing

| Quantity at row $t$ | Uses data up to | Where |
|---|---|---|
| Raw feature row $X[t]$ | the close of day $t$ | [features](../02_data/features.md) |
| Model window | feature rows $t-L, \dots, t-1$ | [model](../03_model/model.md) |
| Market state $M[t]$ | day $t-1$ (every series is shifted by one row) | [features](../02_data/features.md) |
| $\sigma_{\text{prev}}[t]$ (risk scaling) | day $t-1$ | [targets](../02_data/targets.md) |
| Target $Y[t]$ = `raw_1d` | day $t$: $R_t$, from the close of $t-1$ to the close of $t$ | [targets](../02_data/targets.md) |
| Target `raw_5d` | days $t, \dots, t+4$ | [targets](../02_data/targets.md) |
| Portfolio weight $W[t]$ | scores at $t$, returns up to $t-1$ | [strategies](../04_portfolio/strategies.md) |
| PnL of day $t$ | $\sum_i W_{i,t} R_{i,t}$ | [backtest](../04_portfolio/backtest_costs.md) |

**Offset.** The target starts at the close of $t-1$, the same close the last input row ends on: offset 0. In practice the position is entered at the close the features were computed from, which assumes the scores can be computed and traded at that close. Offset 1 (enter at the close of $t$) would be more conservative. v27 has no offset setting, and qam does not implement one. Whether to add an offset-1 variant is open ([../open_questions.md](../open_questions.md)).

## Training signal

At training time the target over $t \to t+h$ is known. The score vector of date $t$ is judged by the rank correlation between the scores and the target over the real slots of that date that have a target ([../03_model/training.md](../03_model/training.md)).

## Rules that follow from the formulation

- **Point-in-time.** Everything used at date $t$ (the universe, the features, the market state, the risk scaling, the portfolio weights) must use only information before $t$. v27 breaks this in a few places that qam reproduces on purpose: $r_{\text{mkt}}$ over future members (feeds `beta_60` and `idio_vol_20`), RankGauss tie values that depend on the full id row (future members included), SIC sectors from the latest record, the orthogonal core used inside the warmup that chose it, and picks made on the out-of-sample period. New variants must not ([../05_evaluation/validity_and_known_issues.md](../05_evaluation/validity_and_known_issues.md)).
- **Cross-sectional.** Losses and metrics are computed within one date, then averaged. Scores from different dates are not comparable and are never pooled.
- **Order-free slots.** A stock's slot position carries no meaning. The model has no positional or identity encoding for stocks (a stock-ID embedding was dropped in the legacy code because it led to memorization). Padding and masked slots are excluded through a mask.
- **Walk-forward only.** Expanding folds with a purge of $h+1$ rows and an embargo; portfolio allocators fit on returns up to $t - \text{purge}$. Nothing is shuffled across time.
