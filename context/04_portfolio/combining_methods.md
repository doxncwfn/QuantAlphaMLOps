# Combining methods (`v27_suite`)

**Status:** reproduced-as-v27.

After the 24 candidates ([strategies.md](strategies.md)), `v27_suite` builds 87 ensembles: Method A 16, B 20, D 16, E 7, F 4, G 24. With the 24 candidates and the benchmark, the leaderboard has 112 rows. Every recipe constant is hard-coded as in v27. Only `strategy.params.hold_days`, `strategy.params.overlay`, `walk_forward` and `costs` come from the experiment. Code: `src/qam/portfolio/strategies/v27_suite.py`, `allocation.py`, `construction.py`.

## Shared machinery

**Consolidation (netting).** An ensemble allocates $a_{k,t}$ to each candidate $k$ and trades the netted book

$$W_{p,i,t} = \sum_k a_{k,t}\, W_{k,i,t}$$

so opposite trades of different sleeves cancel before they reach the market. A single-name clip at 5% is then applied (a v27 default argument, `CONSOLIDATED_MAX_W`).

**Walk-forward schedule.** The allocation weights $a$ are refit on candidate **net** returns (after the baseline cost):
- before `walk_forward.warmup_days` (252 rows), equal weights;
- at $t = 252 + 21k$, refit on returns in rows $[\cdot,\ t - \text{purge})$, with `walk_forward.purge_days` = 6, and with at least 20 rows;
- the history is expanding, or a rolling window for Method E;
- the weights are clipped to $[0, 1]$ and normalized; optional EMA smoothing and an L1 hysteresis.

**Estimators.** Ledoit–Wolf shrinkage covariance; a correlation-shrink covariance; the Jorion Bayes–Stein mean, with shrinkage clipped to $[0.15, 0.92]$.

**Solvers** (weights on the simplex with a per-candidate cap):

| Solver | Rule |
|---|---|
| InvVol | $a_k \propto 1 / \max(\text{std}_k, 10^{-5})$, capped. **Not an optimization** |
| ERC | SLSQP on $\min_a \sum_k \Big(\frac{a_k (\Sigma a)_k}{a^\top \Sigma a} - \frac{1}{N}\Big)^2$, started at InvVol |
| MinVar | SLSQP on $\min_a a^\top \Sigma a + \lambda\, \frac{\text{tr}\,\Sigma}{N} \lVert a \rVert_2^2$ |
| MaxSharpe | SLSQP on the Sharpe ratio, Bayes–Stein $\mu$, started at ERC |
| Mean-CVaR | Rockafellar–Uryasev linear program at 95% (HiGHS), on the last 504 rows; falls back to MinVar |
| RegRetRisk | $-\mu^\top a + 1.25\, a^\top \Sigma a + \frac{\text{tr}}{N}\lVert a\rVert^2 + 0.02 \sum \lvert a - a_{\text{prev}} \rvert + 0.25\, \sigma^\top a$ (annualized) |

A failed SLSQP keeps its starting point.

## Orthogonal core ("Ortho-8")

On the warmup rows only: order the 24 candidates by warmup Sharpe and keep each candidate whose $|\rho|$ with every already-kept one is below 0.88. Then add the best candidate of any role still missing. The size is an **outcome**, not a target: v27 reports 8 on the real data, and the synthetic test data gives 12. The selection is causal after the warmup. The warmup-period equal-weight schedule of D and E, however, already uses this warmup-chosen set, a look-ahead inside the warmup ([../05_evaluation/validity_and_known_issues.md](../05_evaluation/validity_and_known_issues.md)).

## Methods

**A, static (16).** `A1_EW_All24` ($a_k = 1/24$); `A2_EW_1d16` (the 16 one-day candidates); equal weight per role (3) and per rule family across roles (6); three fixed 50/50 pairs; `A8`, the best cross-role pair on the warmup (score = mean Sharpe − 1.5 · corr); `A9_Corr5dRebal_Pair_t5_t1`, 50/50 of risk_t5 HOLD5 and risk_t1 BetaNeu, rebalanced every 5 days without overlap.

**B, score blending (20).** Blend the roles' scores **before** construction, then apply a rule. $z$ is the per-date z-score, $\text{rk}$ the percentile rank minus 0.5. Blends: B1 rank EW of the two 1-day roles; B2 z EW 1-day; B3 walk-forward $\lambda z_{\text{raw}} + (1-\lambda) z_{r1}$, with $\lambda$ picked every 63 rows from $\{0, .25, .4, .5, .6, .75, 1\}$ on past backtests; B4 z EW of the 3 roles; B5 rank EW of the 3 roles:

$$s^{\text{B5}}_{i,t} = \tfrac{1}{3}\Big(\text{rk}^{\text{raw\_t1}}_{i,t} + \text{rk}^{\text{risk\_t1}}_{i,t} + \text{rk}^{\text{risk\_t5}}_{i,t}\Big)$$

Each blend is crossed with 4 rules (`top10_InvVol`, `top10_InvVol_Buf`, `top10_BetaNeu_InvVol_Buf`, `top10_InvVol_HOLD5`). Method B's backtests charge the simulator's own default book, borrow and impact. That is why `v27_suite` freezes those `costs` keys.

**D, walk-forward optimizers (16).** Pools: the 16 one-day candidates (cap 0.25), all 24 (cap 0.22), the orthogonal core (cap 0.35). D1 InvVol and D2 ERC on every pool; on the 1-day pool and the core also D3 MinVar (LW), D4 MinVar (correlation shrink 0.30), D5 MaxSharpe (Bayes–Stein), D6 Mean-CVaR, D7 RegRetRisk. Expanding window, refit every 21 rows.

**E, dynamic (7)**, over the orthogonal core with rolling windows of 63 or 126 rows, EMA smoothing $a \leftarrow \alpha a_{\text{target}} + (1-\alpha) a_{\text{curr}}$ and an L1 hysteresis (no trade if $\lVert a_{\text{target}} - a_{\text{curr}}\rVert_1 < 0.015$, or 0.02 for E4). E1 InvVol (63); E2 ERC (126); E3 MinVar (126); E4 performance tilt $\exp(0.35 \cdot \text{clip}(\text{Sh} - \text{median}, \pm 2))$; E5 drawdown-aware $\exp(-8 \cdot \text{clip}(\text{dd}, 0, 0.25))$; E6 regime tilt (market vol and dispersion at $t-1$ against their history); E7 correlation penalty $\exp(-0.75 \max(\bar\rho, 0))$.

**F, two-level hierarchical (4).** Level 2: ERC (LW, cap 0.45, EMA 0.5) inside each group; level 1: equal weight (F1) or ERC (cap 0.60, EMA 0.5) across groups. The groups are the roles (F1, F2), the 8 rule families (F3), or the two horizons (F4: the 16 one-day candidates and the 8 `risk_t5` candidates, `F4_Hier_Dual1d5d_ERC`).

## Method G: risk overlays (24)

Applied to a base ensemble's book $W^0$, with scales from its cost-free return $p_t = \sum_i W^0_{i,t} R_{i,t}$, lagged so that day $t$ uses data up to $t-1$:

- **Vol target** (`overlay.target_vol` 0.09): $\hat{v} = \max\big(v_{20},\ \tfrac{1}{2}v_{20} + \tfrac{1}{2}v_{63}\big)$ annualized (0.10 if unknown), and $s^{\text{vol}} = \text{clip}\big(0.09 / \max(\hat{v}, 0.025),\ 0.35,\ 1.35\big)$ (`overlay.vol_scale`). It is 1 for the first 25 rows.
- **Drawdown brake:** $s^{\text{dd}} = \text{clip}\big(1 - \max(\text{DD}_{t-1} - 0.035, 0)/0.085,\ 0.45,\ 1\big)$ on the NAV of $\text{clip}(p, -0.5, 1)$.
- **CVaR scale:** from $t \ge 65$, $\text{CVaR}_t$ is the expected shortfall of $p$ over $[t-63, t)$: minus the mean of the days at or below its 5th percentile, floored at $10^{-4}$ (0.01 before $t = 65$). Then $s^{\text{cvar}} = \text{clip}\big(0.0125 / \max(\text{CVaR}, 0.005),\ 0.5,\ 1\big)$. This is a **scale clipped to $[0.5, 1]$**, not a hard cap on expected shortfall.

| Level | Book |
|---|---|
| G0 | the base |
| G1 | vol target, then a single-name clip at 3.5% |
| G2 | G1 + gross cap 1.80 (`overlay.max_gross`) |
| G3 | G2 + drawdown brake |
| G4 | G3 + CVaR scale |
| G5 | $s^{\text{vol}} \cdot s^{\text{dd}} \cdot s^{\text{cvar}}$, then the full constraints |

**Full constraints**, in this order: single name $|w_i| \le 2.5\%$ (`overlay.max_single_w`); net sector exposure $\le 15\%$ (`overlay.max_sector_net`), the excess taken pro rata from one side; portfolio beta $|\beta_p| \le 0.08$ (`overlay.max_abs_beta`), corrected along the centred betas of the active names (at least 10) and rescaled to the old gross; the single-name clip again; gross $\le 1.80$; trade size $|\Delta w_i| \le 0.05 \cdot \text{ADV}_i / \text{book}$ (`overlay.max_adv_frac`), relative to the drifted book. The **sector limit uses the look-ahead SIC sectors** ([strategies.md](strategies.md)).

**The four bases**, six levels each: `G_HierBest` (the best F), `G_ScoreBest` (the best B), `G_DynBest` (the best E), and `G_ERCOrtho` (`D2_ExpERC_LW_Ortho`, by name). "Best" means the **highest net Sharpe over the whole out-of-sample period**. So the 18 G sleeves on F, B and E are built on an out-of-sample pick, and so is the flagship `G_HierBest_G5_FullConstrainedOverlay`. qam lists these 18 under `oos_selected` in `extras.json`; the leaderboard's `oos_selected` column marks them and also the best individual candidate ([strategies.md](strategies.md)). They are not causal results, and any test against them (v27's Ledoit–Wolf $p$-values) ignores the selection ([../05_evaluation/validity_and_known_issues.md](../05_evaluation/validity_and_known_issues.md)).

## Ablations and pre-check (extras, not sleeves)

- `tab10_ablation_study`: an ERC over all 24 as the reference, then the same with one component dropped (BetaNeu, InvVol, Buffer, HOLD5, each role), equal weight instead of ERC, and the flagship. It reports the deltas against the reference.
- `tab05_dynamic_persistence_precheck`: rank correlation between past and future sleeve Sharpe ratios (21 to 252 days back, 21 or 63 ahead). It reads forward returns by design. It is a diagnostic, not a sleeve.
- `tab05_methodB_score_vs_construction_decomposition`: Method B's $\lambda$ grid.
