# Cost-resilient suite (`cost_resilient`)

**Status:** reproduced-as-v27 (v27's `cost_resilient/` module). The point-in-time variant `v27pit_cost_resilient` (last section) is reproduced-as-notebook.

v27's second portfolio stage aims to cut turnover while keeping the Sharpe ratio at 5 bp. Its own targets are: daily one-way turnover below 30%, Net2 Sharpe above 1.5, Net5 Sharpe above 1.0, and compounded drawdown at most 15% (`GoalPass`, [../05_evaluation/metrics.md](../05_evaluation/metrics.md)). It builds 59 entries: 6 v27 baselines and 53 pillar entries. Code: `src/qam/portfolio/strategies/cost_resilient.py`.

**A frozen recipe.** `strategy.name: cost_resilient` takes no params. The experiment check rejects any `costs` value other than v27's: book \$20M, borrow 0.005, $\eta$ 0.10, financing spread 0.005, baseline 2 bp, grid $\{0, 2, 5, 7.5, 10, 15\}$ ([../../docs/PLATFORM.md](../../docs/PLATFORM.md), §4.2). Every entry is backtested at **2 and 5 bp**, whatever the experiment says. The P3C ensembles walk forward with 252 / 6 rows, whatever `walk_forward` says. The run's `leaderboard.*` and `tab08_*` files are qam's evaluation (`origin: qam`); v27's own tables are `tables/tab01`–`tab07`.

## 1. Why turnover sets the cost slope

Let $T$ be the daily one-way turnover as a fraction ($T = \tfrac{1}{2}\overline{\text{traded}}$, so 0.30 means 30% per day) and $\sigma_{\text{ann}}$ the annualized volatility of the daily returns. A linear cost of $c$ bp per side costs $2T c \cdot 10^{-4}$ per day. The annualized Sharpe therefore drops by $\kappa$ per bp:

$$\kappa = \frac{252 \cdot 2 \cdot 10^{-4}\, T}{\sigma_{\text{ann}}} \approx 0.0504\, \frac{T}{\sigma_{\text{ann}}} \qquad \Big(= 2 \cdot 10^{-4} \sqrt{252}\, \frac{T}{\sigma_{\text{daily}}}\Big)$$

(v27's text mixes the two forms: it divides by $\sqrt{252}$ and also calls $\sigma$ annual.)

$T / \sigma$ does not change with leverage, so scaling the gross down does not help the Net5 Sharpe. What helps is more **alpha per unit of turnover**. The three pillars below try to get it.

## 2. Pillar 1: smooth the signal (P1, 7 entries)

The signal library is built per role, on the calibrated scores:
- `xs_zscore`: per-date z-score (sample std), clipped to $\pm 3$; `xs_rank`: percentile rank $- 0.5$. (`xs_rankgauss` exists in v27 but is never used.)
- **Causal EMA** per stock, $\alpha = 2/(\text{span} + 1)$, span 3 or 5. It restarts from the raw value after any missing day.
- **Adaptive scalar Kalman filter** per stock, with the latent alpha following $x_{i,t} = \phi_t x_{i,t-1} + \eta_{i,t}$ and the observation $z_{i,t} = x_{i,t} + \epsilon_{i,t}$ (measurement noise 1). The variance ratio $q$ is 0.30 for `raw_t1` and `risk_t1`, 0.25 for `risk_t5`. $\phi$ starts at 0.88 (0.92 for `risk_t5`). From $t = 2$, $\phi_t$ is the mean of the last 63 cross-sectional lag-1 autocorrelations of $z$ between rows $t-2$ and $t-1$, each clipped to $[0.25, 0.96]$ and computed only when at least 30 names are present on both rows; the mean is clipped to $[0.50, 0.95]$.
- **Blends**, for example `z_all3_ema3` $= 0.50\, z_{r5} + 0.35\, \text{EMA}_3(z_{r1}) + 0.15\, \text{EMA}_3(z_{\text{raw}})$, and `z_all3_kal` (the same weights on Kalman-filtered 1-day scores). 22 panels in all, plus a persistence and decay table (rank autocorrelation at lags 1, 2, 5; the IC of the score $k$ days back against the day's return for $k = 0, \dots, 5$ and 9).

P1 applies beta neutralization and the 10/20 inverse-vol buffer to 7 of these signals.

## 3. Pillar 2: rebalancing mechanics (P2, 10 entries)

All on `z_all3_ema3`:
1. **Wider buffers:** exit bands 10/25, 10/30, 15/30 (enter at the top/bottom 10% or 15%, stay until 25% or 30%).
2. **Beta-neutral InvVol held 3 or 5 days** in overlapping tranches.
3. **L1 no-trade band** around the drifted book (10 or 20 bp):
$$\Delta w_{i,t} = \text{sign}\big(W^{\text{tar}}_{i,t} - W^{\text{drift}}_{i,t}\big)\,\max\big(\lvert W^{\text{tar}}_{i,t} - W^{\text{drift}}_{i,t}\rvert - \text{band},\ 0\big)$$
4. **Partial rebalance** (Gârleanu–Pedersen style): $w_t = (1-\gamma) W^{\text{drift}}_t + \gamma W^{\text{tar}}_t$, $\gamma = 0.40$.
5. **Turnover throttle:** project the trade onto an L1 ball of radius $2 \times 0.20$ (20% one-way per day), filling the largest trades first.
6. A smoothed G5 overlay with a 10 bp post no-trade band.

## 4. Pillar 3: the tail-alpha ADMM optimizer and cost-aware ensembles

### 4A. `P3A`: tail-alpha L1 ADMM (23 entries)

Each day, on the names with a finite score:

$$\min_{w,z}\; -\alpha_t^\top w + \frac{\gamma_t}{2}\sum_i \sigma_{i,t}^2 w_i^2 + \lambda_1 \lVert z - W^{\text{drift}}_t \rVert_1 + \frac{\lambda_2}{2}\lVert z - W^{\text{drift}}_t \rVert_2^2$$
$$\text{s.t.}\quad C_t w = 0,\quad w = z,\quad |z_i| \le 0.025,\quad |z_i - W^{\text{drift}}_{i,t}| \le \frac{0.05\, \text{ADV}_{i,t}}{\text{book}},\quad \lVert z \rVert_1 \le 2.0$$

- **Tail deadzone.** Standardize the day's scores to $z$ (population std), then $\text{ts}_i = \text{sign}(z_i)\max(|z_i| - \text{dz}, 0)$ with $\text{dz} = 0.80$ by default, re-standardized. Then $\alpha_i = 0.025\, \sigma_i\, \text{ts}_i$, with $\sigma$ clipped to $[0.005, 0.20]$.
- **Gamma** is calibrated so the unconstrained book has gross 1.80: $\gamma_t = \max\big(0.025 \sum_i |\text{ts}_i| / \sigma_i \,/\, \max(G_{\text{tgt}}, 0.15),\ 1\big)$ with $G_{\text{tgt}} = 1.80$. Then $\lambda_1 = \text{l1\_bps} / 10^4$ is in real cost units.
- **Neutrality** $C_t w = 0$: dollar (one row, or one row per sector), centred beta, the vol z-score (on by default; only some ablations turn it off), and optionally the momentum z-score. The sector rows use the **look-ahead SIC sectors**.
- **Solver:** **a fixed 35 iterations, with no convergence tolerance.** The $w$ step uses a Cholesky factorization of $C D^{-1} C^\top$; the $z$ step soft-thresholds around the drift (exact zeros: a no-trade region).
- **Empty book.** On a day with fewer than 20 finite scores, the day is skipped: $W[t] = 0$, which **sells the whole book**, and the next day starts from 0. On a day with a flat signal, the drift is held. Both reproduced ([../05_evaluation/validity_and_known_issues.md](../05_evaluation/validity_and_known_issues.md)).
- Entries: an L1 sweep $\{0, 2, 3, 4, 5, 8\}$ bp on `z_all3_ema3`; ablations (beta only, beta + sector, + momentum, no deadzone, an inner vol target 0.08 with a drawdown brake); other signals (`z_ew3`, `z_all3_kal`, `z_r5r1_ema3`) at 3–5 bp; single-role sleeves.

### 4B. `P3B`: smoothing Method G on F4 (6 entries)

- **Smooth G overlay** (`apply_smooth_method_g_overlay`): Method G's vol × drawdown × CVaR scale ([combining_methods.md](combining_methods.md)), moved from $t = 25$ only when it changes by more than 10% (relative deadband), with EMA 0.30. Then the full constraints, then an optional post no-trade band of 0, 4, 8 or 12 bp.
- **Turnover projection** (`solve_admm_turnover_projection`): $\min_w \tfrac{1}{2}\lVert w - W^{\text{tar}}_t \rVert^2 + \lambda_1 \lVert w - W^{\text{drift}}_t \rVert_1$ subject to sector and beta neutrality, box 2.5%, ADV and gross 1.8. It runs **a fixed 25 iterations**, and leaves an empty book on a day with fewer than 15 active names. Applied to F4 scaled by a smoothed vol scale, with $\lambda_1 = 10$ or 15 bp.

### 4C. `P3C`: cost-aware ensembles (7 entries)

The allocation weights are fitted on each entry's **5 bp net returns**, with the same causal walk-forward as Method D (warmup 252, purge 6, refit every 21 rows). Mixes use ERC, a regularized mean-variance and a rolling MinVar. They are consolidated without the 5% clip.
- `P3C_ENS_Cross_Hier_DualParadigm`: a two-level ERC. One group holds four ADMM sleeves (`Kal3_L1_4bp`, `All3Sm_L1_3bp`, `SLV_r5_L1_5bp`, `EW3_L1_4bp`), the other two upgraded F4 sleeves (`P3B_F4_G5_Sm_NTB8bp`, `P3B_F4_ADMM_Proj_L1_15`).
- `P3C_ENS_ReturnOriented_150x`: the same book at 1.5×, single names clipped to 3%, gross 2.4, ADV 5%.
- Also `P3C_ENS_Cross_ERC_ADMM_F4`, `P3C_ENS_UltraLowTurn_Sub10` and three Net5 mixes.

## The six baselines

`v27_A1_EW_All24`, `v27_F4_Hier_Dual1d5d`, `v27_G_HierBest_G5`, `v27_G_ScoreBest_G1`, `v27_B5_ScoreEW3`, `v27_risk_t5_BetaNeu_Buf`. The code builds them by name, so nothing is picked on the out-of-sample period inside the run. **But the names themselves were chosen from the full v27 run:** F4 and B5 are the out-of-sample winners of `v27_suite`. The P2, P3 and P3C parameter values (bands, L1 costs, deadzone, blend weights) appear to have been tuned against the same out-of-sample leaderboards; the PR records no causal tuning protocol. So comparisons against these baselines carry a selection bias ([../05_evaluation/validity_and_known_issues.md](../05_evaluation/validity_and_known_issues.md)).

## The point-in-time variant (`v27pit_cost_resilient`)

**Status:** reproduced-as-notebook. It ports cells 14–18 of Cường's "v27 fixed" notebook (PR #2 at commit 298035e, frozen in `oracles/nb_v27_fixed_298035e/`), defects included. Experiment: `src/qam/portfolio/experiments/v27pit_cost_resilient.yaml`, on the three `v27pit_*` model roles. Code: `src/qam/portfolio/strategies/v27pit_cost_resilient.py` and the shared `pit_recipes.py`.

It is a smaller suite than v27's: the 24 candidates, the v27 baselines, and the pillar-3 entries the notebook kept. There is no P1, no P2, no L1 sweep and only one ablation.

### Inputs: the point-in-time panel

The strategy reads the notebook's panel (`load_inputs_pit`) instead of v27's ([strategies.md](strategies.md)):
- **Rows.** A prediction row is kept when it has a score, whatever its label; a missing return earns 0. A date is kept when the `raw_t1` role has at least 20 scores on it. v27 also drops a row whose label (the return realized on $t$) is missing, so its cross-section at $t$ depended on an outcome.
- **$\sigma$.** The targets table's $\sigma_{\text{prev}}$ ($\text{fmax}$ of `vol_20` and `vol_60` at $t-1$, [../02_data/targets.md](../02_data/targets.md)). A missing cell takes the median of its date's row, then 0.02; the result is floored at 0.005.
- **$\beta$** is `beta_60` at $t-1$, built on the point-in-time $r_{\text{mkt}}$. **ADV** is $\exp(\text{clip}(\texttt{log\_dollar\_volume\_20}, 0, 28)) - 1$ at $t-1$, computed in float32, then floored at $10^6$.
- **Sectors** are point-in-time: on each date, the SIC code of the last `security_history` row with `valid_from` $\le t$, mapped to the 12 sectors. `valid_to` is ignored, and an id before its first row or with no history is `Other_Services`. A SIC change therefore applies on its own `valid_from` day ([../05_evaluation/validity_and_known_issues.md](../05_evaluation/validity_and_known_issues.md)). Every sector step reads this [dates × stocks] panel, never a single code per stock.

### What it builds

1. **The 24 bases** (group `Base_24`): the 8 constructions × 3 roles of [strategies.md](strategies.md), on the point-in-time inputs.
2. **The v27 baselines.** `v27_A1_EW_All24` (the 24 books summed, divided by 24, single names clipped at 5%); F4, the two-level dual-horizon ERC of Method F, and G5 on it (`v27_G_HierBest_G5`); `v27_G_ScoreBest_G1`, the vol-target-only Method G overlay on B5 (the three-role rank blend, beta-neutralized, in the inverse-vol 10/20 buffer); `v27_risk_t5_BetaNeu_Buf`, one of the 24 books. F4 and B5 themselves are built but not reported.
3. **The pool.** Five tail-deadzone L1 ADMMs (§4A, deadzone 0.80) on `z_all3_kal` (4 bp), `z_all3_ema3` (3 bp), `z_r5` (5 bp), `z_ew3` (4 bp) and `z_r5r1_ema3` (4 bp), plus a no-deadzone ablation on `z_all3_ema3` (4 bp; reported, not in the pool). F4 under the smoothed Method G with an 8 bp post no-trade band (`P3B_F4_G5_Sm_NTB8bp`), and F4 projected by the turnover ADMM at 15 bp (§4B). The EW3, R5R1 and projection books are in the pool but not reported.
4. **Four ERC ensembles** of the pool, fitted on its 5 bp net returns with the walk-forward of `walk_forward` (warmup 252, purge 6 in the shipped file): `P3C_ENS_Cross_ERC_ADMM_F4`, `P3C_ENS_Cross_Hier_DualParadigm` (two ADMM / F4 groups under a second ERC level), `P3C_ENS_UltraLowTurn_Sub10`, and `P3C_ENS_ReturnOriented_150x` (the dual-paradigm book at 1.5×, single names clipped at 3%, gross 2.40, ADV 5%).

The reported sleeves are the 24 bases and these 13 entries, in the notebook's order.

### How it differs from `cost_resilient`

Beyond the inputs, every notebook helper is ported as written, not taken from v27's code:
- **Thin days.** On a day with fewer than 20 finite scores (tail L1 ADMM) or 15 active names (projection), the ADMMs **hold the drifted book**, where v27 leaves an empty book.
- **Sectors.** The constraints, both ADMMs and Method G read the 2-D sectors, and the ADMMs' sector rows are in numeric sector-code order.
- **ERC.** The solver clips and renormalizes instead of projecting on the simplex, runs SLSQP for at most 160 iterations (v27: 180), and ends each fit's history at $\max(t - \text{purge}, 0)$. When $N \cdot w_{\max} < 1$ the cap cannot be met and is exceeded.
- **A1** sums the 24 books and divides by 24, where v27 adds $\tfrac{1}{24} W_k$: the same in exact arithmetic, other rounding.

### Evaluation and flags

Its own tables are the notebook's, named after its CSV files: `full_24_sleeves_oos`, `cost_resilient_full_metrics_oos` and `ledoit_wolf_significance_oos` (each entry against G5 at 2 and 5 bp and against `v27_risk_t5_BetaNeu_Buf` at 5 bp), plus the chart data `cost_decay` and `nav5`. Every table backtests at the notebook's hard-coded 2 and 5 bp; the costs are frozen as for `cost_resilient`. The run's `leaderboard.*` and `tab08_*` files are qam's evaluation (`origin: qam`).

**`oos_tuned`.** The notebook reuses v27's out-of-sample-chosen names and constants (F4 and B5, see the six baselines above) and adds its own (L1 costs, the deadzone 0.80, the blend weights, the pool membership, the ERC caps, ×1.5 and gross 2.40). Nothing is picked during the run, so no book reads the future, and the look-ahead test covers every sleeve. But the out-of-sample statistics of these sleeves are optimistic. qam flags 12 of the 37 sleeves `oos_tuned`, with the reason: G5, G1, `v27_risk_t5_BetaNeu_Buf` (a name read off v27's results), the four P3A, the P3B and the four P3C entries. The 24 bases and A1 are not flagged ([../05_evaluation/validity_and_known_issues.md](../05_evaluation/validity_and_known_issues.md), S3).
