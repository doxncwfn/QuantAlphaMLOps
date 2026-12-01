# PCA factor-risk frontier (`v27pit_pca_admm`)

**Status:** reproduced-as-notebook. It ports cells 20–24 of Cường's "v27 fixed" notebook (PR #2 at commit 298035e, frozen in `oracles/nb_v27_fixed_298035e/`), defects included. Experiment: `src/qam/portfolio/experiments/v27pit_pca_admm.yaml`, on the three `v27pit_*` model roles. Code: `src/qam/portfolio/strategies/v27pit_pca_admm.py` and the shared `pit_recipes.py`.

The notebook's second portfolio stage replaces the diagonal risk of the cost-resilient ADMM with a causal PCA factor model, targets volatility inside the optimizer, and neutralizes size. It builds a frontier of single sleeves, adds one feature at a time (the "upgrade ladder"), and combines four of them with ERC. It reports 15 sleeves, compares them with two reference books from [cost_resilient.md](cost_resilient.md#the-point-in-time-variant-v27pit_cost_resilient), and dissects the results by era and by fold.

**A frozen recipe.** `strategy.name: v27pit_pca_admm` takes no params: every constant below is fixed in code (`v27pit_pca_admm.py` and `pit_recipes.py`). The `costs` keys are frozen at the notebook's values, as for `cost_resilient` ([../../docs/PLATFORM.md](../../docs/PLATFORM.md), §4.2). Every table backtests at the hard-coded 2 and 5 bp. `walk_forward` (warmup 252, purge 6 in the shipped file) sets the ERC schedules, the out-of-sample rows of the tables and the fold table. When the out-of-sample rows lack the folds `fold_07`, `fold_08` or `fold_09`, which the fold table averages by name, the strategy raises `ConfigError` before any book is built (the run is recorded as failed). The run's `leaderboard.*` and `tab08_*` files are qam's evaluation (`origin: qam`).

## Inputs

The point-in-time panel of `v27pit_cost_resilient`: score-only rows, $\sigma_{\text{prev}}$ with the median fill, float32 ADV, and the sectors in force on each date ([cost_resilient.md](cost_resilient.md#inputs-the-point-in-time-panel)). Two more series are derived:
- **Signals.** $z_{\text{raw}}, z_{r1}, z_{r5}$: the per-date z-scores of the three roles. Blends: `z_ew3_f` $= (z_{\text{raw}} + z_{r1} + z_{r5})/3$; `z_kal3_f` $= 0.50\, z_{r5} + 0.35\, \text{Kal}(z_{r1}) + 0.15\, \text{Kal}(z_{\text{raw}})$ with the adaptive Kalman filter of [cost_resilient.md](cost_resilient.md) ($q = 0.30$, $\phi_0 = 0.88$); `z_r1r5_f` $= 0.55\, z_{r1} + 0.45\, z_{r5}$.
- **Size.** $\text{ldv}_{i,t} = \ln(1 + \max(\text{ADV}_{i,t}, 10^6))$, with a missing ADV taken as $5 \cdot 10^7$.

## 1. Causal EWMA-PCA risk factors

From row 252 on, and again every 21 rows, the factors are re-estimated on the returns of the last 252 rows $[t-252, t)$, so the last row used is day $t-1$:
1. returns missing → 0, clipped to $\pm 0.25$;
2. exponential weights $w_a \propto 2^{-a/126}$ over the age $a = 0, \dots, 251$ (half-life 126 rows), normalized to sum 1;
3. the weighted mean $\mu$ is removed, and the SVD of $(R - \mu)\sqrt{w}$ gives the loadings $V$ [N × k] and the eigenvalues $\lambda_j = s_j^2$ of the top $k = \min(n_{\text{pca}}, \text{rank})$ factors.

The factors are held until the next refresh. Rows before 252 have none, which means a diagonal risk model. The loadings span every stock of the panel, with missing returns as 0, so a new entrant gets shrunk loadings.

## 2. The factor-risk L1 ADMM

Each day, on the names with a finite score, starting from the drifted book $W^{\text{drift}}_t$:

$$\min_{w,z}\; -\alpha_t^\top w + \frac{\gamma_t}{2}\, w^\top \Sigma_t w + \lambda_1 \lVert z - W^{\text{drift}}_t \rVert_1$$
$$\text{s.t.}\quad C_t w = 0,\quad w = z,\quad |z_i| \le 0.025,\quad |z_i - W^{\text{drift}}_{i,t}| \le \frac{0.05\, \text{ADV}_{i,t}}{\text{book}},\quad \lVert z \rVert_1 \le G_t$$

- **Alpha.** $\alpha_i = 0.025\, \sigma_i\, \text{ts}_i$, with $\text{ts}$ the day's z-score (population std) and $\sigma$ clipped to $[0.005, 0.20]$ (missing: 0.02). The deadzone is 0 in every frontier entry.
- **Risk.** $\Sigma_t = f\, \text{diag}(\sigma^2) + U U^\top$ with $U = V_{:,1:k} \sqrt{m\, \lambda_{1:k}}$ and $k = \min(n_{\text{pca}}, \text{columns})$, when the entry uses PCA and the day has factors; else $f\, \text{diag}(\sigma^2)$. $f$ is the idiosyncratic share (`idio_var_frac`) and $m$ the factor multiplier (`pca_risk_mult`).
- **Gamma** is calibrated so the unconstrained book has the target gross: $\gamma_t = \max\big(\lVert \Sigma_t^{-1} \alpha_t \rVert_1 / \max(G^{\text{tgt}}_t, 0.15),\ 1\big)$, by the Woodbury identity when PCA is on.
- **Neutrality** $C_t w = 0$: one dollar row per sector present that day (the **point-in-time** sectors), the centred beta, the vol z-score, and each extra panel (here `ldv`, size) standardized on the day, skipped when its std is below $10^{-8}$.
- **Vol target** (entries "InVT4"): from $t = 30$, $\hat v = \max\big(\tfrac12 v_{20} + \tfrac12 v_{63},\ 0.012\big)$ from the book's own past daily returns (annualized sample std; $v_{63} = v_{20}$ before $t = 63$). The scale $g$ moves to $0.25\, \text{clip}(0.04/\hat v, 0.50, 1.80) + 0.75\, g$ only when the raw value differs from $g$ by more than 12%. The target gross is $G^{\text{tgt}}_t = 1.80\, g_t$ and the cap $G_t = \min\big(2.40,\ \max(1.25\, G^{\text{tgt}}_t, 2.0)\big)$; without the vol target, $G^{\text{tgt}} = 1.80$ and $G = 2.40$. The scale is updated **before** the thin-day check, so it keeps moving on thin days.
- **Solver.** $\lambda_1$ = the entry's L1 cost in bp $/ 10^4$; ADMM penalty $\rho = \max(1.5\, \text{median}(\gamma f \sigma^2), 10^{-3})$. **A fixed 35 iterations**, no convergence check, the $w$ step through explicit matrix inverses (Woodbury for the factors, then the constraint system with a $10^{-10}$ ridge), the $z$ step a soft threshold around the drift followed by the box and the gross cap.
- **Thin and flat days.** Fewer than 20 finite scores, or a flat score (std below $10^{-12}$): the drifted book is held.

With no PCA, $f = 1$ and no vol target, its $\gamma$ and $w$ step equal those of the cost-resilient tail ADMM in exact arithmetic, but with other float operations, and its gross cap is 2.40 instead of 2.00.

## 3. The closed-form L2 book

The same alpha, risk and gamma (target gross 1.80, no vol target), with no L1 term and no ADV band. Its neutrality has the sector, beta and vol rows only: no extra panel, so no size row, whatever the signal. Instead, an L2 pull towards the drift:

$$\min_w\; -\alpha^\top w + \frac{\gamma}{2}\, w^\top \Sigma w + \frac{1}{2} \sum_i \lambda_{2,i} \big(w_i - W^{\text{drift}}_i\big)^2 \quad \text{s.t. } C w = 0, \qquad \lambda_{2,i} = \texttt{l2\_mult} \cdot \gamma f \sigma_i^2$$

solved in one step (a linear solve of the constraint system), then clipped to $\pm 0.025$ and scaled to gross at most 2.00. With `l2_mult` 0 it is the unconstrained-turnover book: the "structural ceiling" and the aim books of forensics 1B.

## 4. The frontier, the ensembles and the references

| Sleeve | Group | Book | Constants |
|---|---|---|---|
| `REF_v27_G_HierBest_G5` | `Reference_Baseline` | `v27pit_cost_resilient`'s G5 | |
| `REF_P3C_Flagship_HierDP` | `Reference_Baseline` | `v27pit_cost_resilient`'s `P3C_ENS_Cross_Hier_DualParadigm` | |
| `CEIL_PCA40_EW3_L1_0bp` | `Structural_Ceiling` | closed form on `z_ew3_f` | $n_{\text{pca}}$ 40, $m$ 1, $f$ 0.35, `l2_mult` 0 |
| `CF_L2_GP_PCA40_Kal3_m8` | `L2_Comparison` | closed form on `z_kal3_f` | as CEIL, `l2_mult` 8 |
| `R1_DZ0_Kal3_L1_5bp` | `Ablation_Ladder` | factor ADMM on `z_kal3_f` | no PCA, $f$ 1, 5 bp |
| `R2_DZ0_Kal3_InVT4_L1_5bp` | `Ablation_Ladder` | R1 + vol target 4% | |
| `R3_DZ0_Kal3+Sz_InVT4_L1_5bp` | `Ablation_Ladder` | R2 + size neutrality (`ldv`) | |
| `R4_SPCA30_Kal3+Sz_InVT4_L1_5bp` | `Ablation_Ladder` | R3 + "soft" PCA | $n_{\text{pca}}$ 30, $m$ 0.25, $f$ 0.75 |
| `R5_PCA40_Kal3+Sz_InVT4_L1_4.5bp` | `Ablation_Ladder` | R3 + full PCA | $n_{\text{pca}}$ 40, $m$ 1, $f$ 0.35, 4.5 bp |
| `R5_PCA40_Kal3+Sz_InVT4_L1_5bp` | `Single_Sleeve` | the same at 5 bp | |
| `FAST_PCA40_r1r5+Sz_InVT4_L1_3bp`, `..._2bp` | `Fast_Net2_Frontier` | as R5 on `z_r1r5_f` | 3 bp, 2 bp |
| `R6_ENS_Core4_InVT_ERC` | `Champion_Ensemble` | ERC of R2, R3, R4 and R5 at 4.5 bp | $w_{\max}$ 0.45, EMA 0.40, hysteresis 0.02 |
| `R6_ENS_Core4_Return150x` | `Champion_Ensemble` | Core4 × 1.5, single names clipped at 3%, gross 2.80, ADV 5% | |
| `R6_ENS_DualHorizon_Net2Champ_ERC` | `Champion_Ensemble` | ERC of R3, R4, R5 at 5 bp and FAST at 2 bp | as Core4 |

The two references are the notebook's own package-B books, built with the point-in-time constraints, the hold-on-thin-day ADMMs and the notebook's ERC, not v27's `cost_resilient` books. The ERC weights are fitted on each entry's 5 bp net returns (no impact) with the notebook's causal walk-forward (refit every 21 rows, history up to $t - \text{purge}$), and the books are consolidated without a clip.

## 5. Evaluation

The strategy's own tables, under `tables/`:
- `regime_forensics_frontier_leaderboard`: per sleeve, Sharpe gross, net 2 and 5 bp, all-in 5 bp, the Lo HAC Sharpe on net 5 bp, CAGR and compounded drawdown at 5 bp, one-way turnover, the FF6 alpha and its $t$ on net 5 bp, the net 5 bp Sharpe per era (`Pre_N5`, `Stall_N5`, `Post_N5`), and a Ledoit–Wolf test against `REF_P3C_Flagship_HierDP`. Sorted by the rounded net 5 bp Sharpe.
- `fold_net5_stability`: the net 5 bp Sharpe per out-of-sample fold for the three R6 ensembles and the two references, the count of positive folds, and `Stall(07-09)`, the mean of the rounded `F07`–`F09` values.
- `forensics_ic` (1A): per role and era, the mean daily Spearman IC, its ICIR and the lag-1 rank autocorrelation of the scores.
- `forensics_lag` (1B): the closed-form book (PCA 40, `l2_mult` 0) on four signals (`risk_t1`, EW3, Kal3, `risk_t5`), held 0 to 5 days late: gross Sharpe overall and per era.
- `forensics_era_cost` (1C): for the two references' package-B counterparts, per era, gross return, the 5 bp cost drag, gross and net Sharpe, and turnover.
- Chart data: `ladder` (the nine steps of the upgrade ladder with their net 2 and 5 bp Sharpe) and `nav5` (the compounded 5 bp NAV, PnL and drawdown of the three ensembles and the two references).

**Eras** are literal dates: `Pre_11_16` 2011-01-03 to 2016-05-31, `Stall_16_20` 2016-06-01 to 2020-02-28, `Post_20_24` 2020-03-02 to 2024-12-31. They select from the whole series, not the out-of-sample rows: on a test period that starts after 2010, warmup rows would fall inside an era. On synthetic data that ends early, some eras are empty.

**The fold table has no minimum of days**: each fold's Sharpe uses whatever out-of-sample days it has, so the first fold, mostly warmup, rests on few days ([../05_evaluation/validity_and_known_issues.md](../05_evaluation/validity_and_known_issues.md), S5).

## Flags

Every sleeve is flagged `oos_tuned`, with its reason in `extras.json`: the frontier constants (L1 costs, the 4% vol target, size neutrality, the PCA sizes and multipliers), the closed-form settings, the ensemble members, the ERC caps, ×1.5 and gross 2.80 were chosen on 2011–2024 results, and the two references inherit the flags of package B. So are the eras (the stall window was read off those results) and the stall folds: the five tables above, and the columns `Pre_N5`, `Stall_N5`, `Post_N5` and `Stall(07-09)`, are flagged too. Nothing is picked during the run, and the look-ahead test covers every sleeve. The flags warn that the out-of-sample statistics are optimistic ([../05_evaluation/validity_and_known_issues.md](../05_evaluation/validity_and_known_issues.md), S3).
