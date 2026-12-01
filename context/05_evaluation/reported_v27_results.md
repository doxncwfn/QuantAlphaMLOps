# v27's reported results (quarantined)

**Status:** open: unverified, a single run by the author (see the banner).

> **Read this first.** Every number on this page comes from PR #2's context: **a single run by the v27 author, unverified.**
> - Nobody has reproduced it. qam matches v27 bit for bit only on synthetic data; no real-data run has been compared.
> - **Provenance:** the portfolio stage read predictions from `outputs/QH_v7/`, while v27's trainer writes to `outputs/v27/alpha/`. The training run behind these predictions is not recorded, nor are its device, thread count or library versions. `grand_summary_v7.csv`, which the PR says the candidates match, is not in the PR.
> - **Out-of-sample selection:** the flagship and the other `G_HierBest`, `G_ScoreBest` and `G_DynBest` sleeves and the "best single" strategy were picked by out-of-sample performance (qam flags them `oos_selected`). The cost-resilient baselines (F4, B5 and the G sleeves built on them) are not flagged, but their names were chosen from the full v27 run.
> - **No multiple-testing correction:** about 112 + 59 strategies were compared, before counting parameter choices. The $p$-values below ignore both.
> - **Fold counts:** fold_01 has only about 18 out-of-sample days, so "14/14 positive folds" rests partly on one month.
>
> Do not cite these numbers as results of the thesis. See [validity_and_known_issues.md](validity_and_known_issues.md).

Setting as reported: out of sample 2011-01-03 to 2024-12-31 (after a 2010 warmup of 252 days), \$20M book. "Net2" and "Net5" are Sharpe ratios after a linear cost of 2 or 5 bp per side; "All-In" adds borrow, financing and impact; MaxDD is compounded; turnover is one-way per day unless stated otherwise.

## Data counts reported with the results

3,522 out-of-sample days, 14 walk-forward folds, 1,894 ids. The warehouse view `silver.v_prices` had 10,160,300 rows, 2,927 ids and 6,163 days (2000-07-03 to 2024-12-31), with null rates of 0.60% (`close`) and 0.61% (`ret_total`). These are to reconcile on the warehouse ([../02_data/data.md](../02_data/data.md)).

## Benchmark and the 24 candidates (PR #2 context 09 §3, 2 bp)

- `Bench_EW_Russell1000`: CAGR 12.52%, annual vol 20.13%, Sharpe 0.687, compounded MaxDD 41.83%.
- Rule `top10_BetaNeu_InvVol_Buf` per role, Net2 Sharpe: `raw_t1` 0.784; `risk_t1` 1.276; `risk_t5` 1.302.
- "Best single" (an out-of-sample pick): `risk_t5__top10_BetaNeu_InvVol_Buf`, CAGR 13.60%, Net2 Sharpe 1.302, All-In Sharpe 1.121, MaxDD 18.63%, annual one-way turnover 8,718.2%.
- The rank correlation between the 5-day and the 1-day scores was reported as 0.630 / 0.644.
- The 24 candidates were said to match `grand_summary_v7.csv` within $|\Delta \text{Net2 Sharpe}| \le 0.0036$. The file is absent, so this cannot be checked.

## Combining methods (PR #2 context 10 and 13)

| Strategy | Reported |
|---|---|
| `B5_ScoreEW_Rank_All3__top10_BetaNeu_InvVol_Buf` | CAGR 15.65%, Net2 1.430, Net5 0.386, MaxDD 16.69%, 100% positive years |
| `D5_ExpMaxSharpe_BS_Ortho` | Net2 1.355, CAGR 14.96%, 100% positive years |
| `E3_RollMinVar_126d_Hyst` | Net2 1.299, MaxDD 18.91%, allocation turnover 29.0% per year |
| `F4_Hier_Dual1d5d_ERC` | Net2 1.074 (EW-24: 1.002) |
| `G_HierBest_G5_FullConstrainedOverlay` (flagship, `oos_selected`) | Net2 1.531, Net5 0.559, All-In2 1.329, CAGR2 7.76%, annual vol 4.97%, MaxDD 8.24%, turnover 31.94% per day, FF6 alpha 5.55% per year ($t = 4.29$), MKT loading 0.011. Against EW-24: +0.529 Net2 Sharpe, Ledoit–Wolf $z = 2.69$, $p = 0.0072$ |
| `G_ScoreBest_G1_VolTgt09` (`oos_selected`) | Net2 1.512, Net5 0.197, CAGR2 13.93%, MaxDD 15.46%, turnover 77.29% per day |

Persistence pre-check: the rank IC between past 21-day and future 21-day sleeve Sharpe was +0.0793 ($t = 2.44$).

## Cost-resilient suite (PR #2 context 13, 15, 16 §2 and §5)

Signal persistence (`tab01`): the lag-1 rank autocorrelation of the scores is 0.8897 for `risk_t5`, 0.6023 for `raw_t1` and 0.5963 for `risk_t1`. `z_all3_ema3` and `z_all3_kal` reach 0.8876 and 0.8817, and a mean IC over $t+0 \dots t+4$ of 0.0185.

Pillars 1 and 2 alone: turnover 17–29% per day, Net5 0.90–0.96, without passing both Net2 > 1.50 and Net5 > 1.00. The smoothed G overlay alone (`P3B_F4_G5_Sm_NTB8bp`) took the flagship from 31.94% to 14.82% per day and Net5 from 0.559 to 1.041.

23 strategies were reported to pass every goal (`GoalPass`). Selected rows (`tab02`; BE is the break-even cost in bp; PosFolds counts positive folds at 2 / 5 bp):

| Strategy | Net2 | Net5 | AllIn5 | CAGR2 % | MaxDD2 % | 1-way %/day | BE bp | PosFolds |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `P3C_ENS_Cross_Hier_DualParadigm` (cost-resilient flagship) | 1.705 | 1.249 | 1.114 | 7.38 | 4.93 | 12.76 | 13.2 | 11/14, 11/14 |
| `P3C_ENS_Cross_ERC_ADMM_F4` | 1.700 | 1.275 | 1.132 | 7.70 | 5.65 | 12.46 | 14.0 | 12/14, 11/14 |
| `P3C_ENS_ReturnOriented_150x` | 1.704 | 1.249 | 1.096 | 11.19 | 7.33 | 19.14 | 13.2 | 11/14, 11/14 |
| `P3C_ENS_UltraLowTurn_Sub10` | 1.622 | 1.267 | 1.137 | 7.05 | 4.48 | 10.01 | 15.7 | 12/14, 11/14 |
| `P3A_ADMM_Kal3_L1_4bp` | 1.568 | 1.254 | 1.113 | 7.78 | 5.95 | 10.12 | 17.0 | 14/14, 12/14 |
| `P3A_Abl_NoDeadzone_dz0_L1_4bp` | 1.561 | 1.342 | 1.236 | 5.62 | 4.67 | 5.17 | — | — |
| `P3B_F4_G5_Sm_NTB8bp` | 1.501 | 1.041 | 0.912 | 7.43 | 8.16 | 14.82 | 11.8 | 10/14, 9/14 |
| `v27_G_HierBest_G5` (old baseline) | 1.531 | 0.559 | 0.356 | 7.76 | 8.24 | 31.94 | 6.7 | 12/14, 9/14 |

Also reported for the cost-resilient flagship: FF6 alpha 4.86% per year ($t = 4.49$) at 2 bp. Break-even costs across the finalists: 13.2–19.7 bp.

Ledoit–Wolf tests on Net5 Sharpe (`tab03`), not adjusted for selection: `P3C_ENS_Cross_Hier_DualParadigm` beats `v27_G_HierBest_G5` by +0.690 ($z = 4.20$, $p < 0.0001$), `v27_G_ScoreBest_G1` by +1.052 ($z = 5.57$), and `v27_risk_t5_BetaNeu_Buf` by +0.461 ($z = 2.83$, $p = 0.0046$).

Ablations (`tab07`): sector neutrality added +0.07 Net2 and cut MaxDD by 3.25 points; vol neutrality made every fold positive at 2 bp (14/14 for `P3A_ADMM_All3Sm_L1_3bp` and `P3A_ADMM_Kal3_L1_4bp`); momentum neutrality cost 0.20 Net5 Sharpe.

## Limitations the author recorded (PR #2 context 15)

- The original flagship's turnover (31.94% per day) made it break even at about 6.7 bp per side (Net5 0.559). The cost-resilient module reported 5.17–12.76% per day, Net5 1.249–1.342 and break-even 13.2–19.7 bp.
- In multi-factor reversal regimes (fold_07, 2017, and fold_08, 2018), the original ensembles were flat or slightly negative. Vol-factor neutrality in the ADMM sleeves was reported to fix this.
- The data stop at 2024-12-31; a 2025+ extension should stitch to CRSP by returns ([../open_questions.md](../open_questions.md)).

PR #2 also stated that every earlier open question was "decided and verified". That is not so: see [../open_questions.md](../open_questions.md) and [validity_and_known_issues.md](validity_and_known_issues.md).
