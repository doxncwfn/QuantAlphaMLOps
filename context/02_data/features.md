# Features and market state

**Status:** reproduced-as-v27 (`data.features.name: v27_f34`, `data.market_state.name: v27_mkt7`, `data.normalizer.name: rankgauss`). The v27pit experiments' `v27_f34_pit` and `rankgauss_mid` are reproduced-as-notebook (the "v27 fixed" notebook, commit 298035e).

Code: `src/qam/data_processing/feature_sets/v27_f34.py`, `feature_sets/v27_f34_pit.py`, `market_states/v27_mkt7.py`, `transforms.py` ([../../docs/PLATFORM.md](../../docs/PLATFORM.md)).

## Requirements for any feature

- **Point-in-time.** Computed only from data up to the row it belongs to. The model window ends at $t-1$. **`v27_f34` breaks this** for `beta_60` and `idio_vol_20` (see $r_{\text{mkt}}$ below); `v27_f34_pit` fixes it, and a new feature set must not break it.
- **Comparable across stocks.** Stock order and identity carry no meaning, so features are scale-free (returns, ratios, rank-normalized within the date) rather than raw price levels.
- **Available for delisted stocks too.** Computable from the warehouse for the whole history, not only for stocks that still trade.

v27 has no stock-level static features: no sector, no size bucket, no identity.

## Inputs and notation

Daily per stock, from `silver.v_prices`, float32: $O, H, \text{Lo}, C, V$ (open, high, low, close, volume, unadjusted; the low is written $\text{Lo}$ to keep $L$ for the lookback), $P$ = `adj_close`, $R$ = `ret_total`.

Two log returns are used. Both appear in the formulas below, and they are not interchangeable:
- **raw** $\;\ell_t = \ln\big(1 + \max(R_t, -0.9999)\big)$;
- **clipped** $\;\ell^{c}_t = \text{clip}(\ell_t,\ -0.2231,\ 0.1823)$, the bounds being $\ln 0.8$ and $\ln 1.2$. This is the feature `log_ret`.

Rolling windows count **panel rows**: a missing row inside the window makes the value missing, since all $n$ values must be present. $\text{mean}_n$ and $\text{std}_n$ are over the last $n$ rows ending at $t$; std is the sample std (ddof 1). Correlation, beta and skew use population moments. $x[t-n]$ is a row shift.

## The 34 stock features

The order is `V27F34.NAMES`. Row $t$ uses data up to the close of $t$.

**Price / short momentum (12)**

| Feature | Formula |
|---|---|
| `log_ret` | $\ell^{c}_t$ |
| `mom_n`, $n \in \{5, 10, 20, 60\}$ | $P_t / P_{t-n} - 1$ |
| `dist_sma_n`, $n \in \{5, 10, 20, 60\}$ | $P_t / \text{mean}_n(P) - 1$ |
| `dist_high_20`, `dist_low_20` | $P_t / \max_{20}(P) - 1$, $\;P_t / \min_{20}(P) - 1$ |
| `rsi_14` | $100 \cdot \dfrac{\text{mean}_{14}(\Delta P^+)}{\text{mean}_{14}(\Delta P^+) + \text{mean}_{14}(\Delta P^-) + 10^{-12}}$, $\;\Delta P_t = P_t - P_{t-1}$ |

**Volatility (5)**

| Feature | Formula |
|---|---|
| `vol_n`, $n \in \{5, 20, 60\}$ | $\text{std}_n(\ell)$ (raw log return) |
| `vol_ratio_5_60` | $\text{vol}_5 / (\text{vol}_{60} + 10^{-8})$ |
| `parkinson_vol_20` | $\sqrt{\text{mean}_{20}\big(\ln^2 \max(H / \max(\text{Lo}, 10^{-6}),\ 1)\big) / (4 \ln 2)}$; missing unless $H, \text{Lo}$ are present and $\text{Lo} > 0$ |

**Price–volume (6)**

| Feature | Formula |
|---|---|
| `vol_ratio_20` | $V_t / (\text{mean}_{20}(V) + 10^{-9})$ |
| `log_dollar_volume_20` | $\ln\big(1 + \max(\text{mean}_{20}(C \cdot V), 0)\big)$ |
| `amihud_20` | $\ln\Big(1 + \max\big(\text{mean}_{20}\big(\lvert\ell\rvert \,/\, (\max(C V, 1)/10^6)\big), 0\big)\Big)$ (raw log return) |
| `corr_pv_20` | $\text{corr}_{20}\big(P,\ \ln(1 + \max(V, 0))\big)$: the price **level** against log volume |
| `clv` | $\dfrac{(C_t - \text{Lo}_t) - (H_t - C_t)}{H_t - \text{Lo}_t + 10^{-8}}$ |
| `cmf_20` | $\text{clip}\big(\text{mean}_{20}(\text{clv} \cdot V) / (\text{mean}_{20}(V) + 10^{-8}),\ -1,\ 1\big)$ |

**Slow momentum / quality (3)**

| Feature | Formula |
|---|---|
| `mom_120_20` | $P_{t-20} / P_{t-120} - 1$ |
| `mom_252_20` | $P_{t-20} / P_{t-252} - 1$ |
| `sharpe_60` | $\text{mean}_{60}(\ell) / (\text{std}_{60}(\ell) + 10^{-8})$ (raw log return) |

**Risk / tail / microstructure (8)**

| Feature | Formula |
|---|---|
| `beta_60` | $\text{clip}\big(\text{cov}_{60}(\ell_i, r_{\text{mkt}}) / (\text{var}_{60}(r_{\text{mkt}}) + 10^{-12}),\ -5,\ 5\big)$ |
| `idio_vol_20` | $\text{std}_{20}\big(\ell_{i,s} - \beta_{60,i,s}\, r_{\text{mkt},s}\big)$, each residual using the beta of its own row $s$ |
| `max_ret_20` | $\max_{20}(\ell)$ (raw log return) |
| `skew_20` | $\text{clip}\big(m_{3,20}(\ell^{c}) / (\text{var}_{20}(\ell^{c})^{3/2} + 10^{-12}),\ -10,\ 10\big)$: the **clipped** log return |
| `hl_range` | $(H_t - \text{Lo}_t) / (C_t + 10^{-8})$ |
| `close_open` | $C_t / (O_t + 10^{-8}) - 1$ |
| `gap` | $\text{clip}\big(O_t / (C_{t-1} + 10^{-8}) - 1,\ -0.5,\ 0.5\big)$ |
| `overnight_vs_intraday_20` | $\text{mean}_{20}(\text{gap}) - \text{mean}_{20}(\text{close\_open})$ |

Only `log_ret` and `skew_20` use the clipped return. `vol_n`, `vol_ratio_5_60`, `amihud_20`, `sharpe_60`, `beta_60`, `idio_vol_20` and `max_ret_20` use the raw one.

**The market return $r_{\text{mkt}}$** is the equal-weight mean of the raw log return $\ell$ on each row, taken over **every id ever selected in the run**, future members and non-members included. So `beta_60` and `idio_vol_20` use information from after $t$: whether a stock will join the universe later decides whether its return enters $r_{\text{mkt}}$ today. Extending `data.period.end` changes past values of both. This is a reproduced v27 bug ([../05_evaluation/validity_and_known_issues.md](../05_evaluation/validity_and_known_issues.md)). The other 32 features are computed stock by stock and do not depend on the column set.

**The point-in-time market return (`v27_f34_pit`).** The "v27 fixed" notebook's fix. On each row $t$, $r_{\text{mkt},t}$ is the equal-weight mean of $\ell_{i,t}$ over the ids that hold a slot on row $t$, burn-in refreshes included ([universe_filter.md](universe_filter.md)):

$$r_{\text{mkt},t} = \frac{1}{\lvert P_t \rvert} \sum_{i \in P_t} \ell_{i,t}, \qquad P_t = \{\, i : i \text{ holds a slot of a refresh in force on row } t,\ \ell_{i,t} \text{ present} \,\}$$

The ids range over the whole price panel, not only the universe ids, so a stock held only during the burn-in still counts on its rows. Rows before the first burn-in refresh have no member and give a missing value. Every other feature is `v27_f34`'s, op for op. `beta_60` and `idio_vol_20` are now point-in-time, and a later `data.period.end` leaves the past features unchanged, bit for bit, as long as it adds no id to the price panel (an extra column can change the last bits of the mean). The table stores this series as `r_mkt`.

`mom_252_20` needs 252 rows of history. Since a slot is masked when its window has more than 2 rows with any missing feature, a new stock is masked for about a year ([universe_filter.md](universe_filter.md)).

## Normalization: RankGauss (`data.normalizer.name: rankgauss`)

For each date $t$ and feature $f$, over the members of $U_t$ with a finite value ($n$ of them):

1. Sort ascending. Without ties, the lowest value gets $r = 0$ and the highest $r = n-1$. Then $u = r / n$.
2. Clip $u$ to $[0.5/n,\ 1 - 0.5/n]$.
3. $z = \sqrt{2}\, \text{erf}^{-1}(2u - 1) = \Phi^{-1}(u)$.
4. Non-members and missing values get $z = 0$. The result is stored as float16.

**The transform is asymmetric.** Since $u \le (n-1)/n < 1 - 0.5/n$, only the lower clip binds: $z$ runs from $\Phi^{-1}(0.5/n)$ to $\Phi^{-1}((n-1)/n)$. For $n = 1000$ that is $-3.29$ to $+3.09$. A midrank, $u = (r + 0.5)/n$, would be symmetric.

**Ties are unstable.** v27 sorts with an unstable `argsort` over the row of all ids, members or not. Tied members can get different values, not reliably the midrank, and the values depend on the whole row (future members included): ties are common (`dist_high_20 = 0`, equal `mom_5`, `close_open`). A different row length (another end date), torch version or platform can break ties differently.

A non-member day inside a member's window is 0 in the stored table, not its feature value (membership zeros). These quirks are reproduced on purpose ([../05_evaluation/validity_and_known_issues.md](../05_evaluation/validity_and_known_issues.md)).

The alternative normalizer `robust` (median and MAD per date, $z = \text{clip}\big((x - \text{med}) / \max(1.4826 \cdot \text{MAD}, 10^{-8}),\ \pm 3\big)$) exists for experiments; v27's experiments do not use it.

## Normalization: midrank RankGauss (`data.normalizer.name: rankgauss_mid`, v27pit)

The "v27 fixed" notebook's normalizer. For each date $t$ and feature $f$, let $m$ be the sorted values of the members of $U_t$ with a non-missing value, and $n_{\text{ref}} = \max(\lvert m \rvert,\ 2)$. Every non-missing cell $x$ of the row, **member or not**, is ranked against $m$:

$$\text{lo} = \#\{\, v \in m : v < x \,\}, \quad \text{hi} = \#\{\, v \in m : v \le x \,\}, \quad u = \text{clip}\!\left(\frac{\text{lo} + \text{hi}}{2\, n_{\text{ref}}},\ \frac{0.5}{n_{\text{ref}}},\ 1 - \frac{0.5}{n_{\text{ref}}}\right), \quad z = \Phi^{-1}(u)$$

Missing values get $z = 0$; the result is stored as float16. Against v27's `rankgauss`:
- **Symmetric.** A member of rank $r$ without ties gets the midrank $u = (r + 0.5)/n$, so the scale runs from $\Phi^{-1}(0.5/n)$ to $\Phi^{-1}(1 - 0.5/n)$.
- **Stable ties.** Tied values share one $u$, whatever the sort order. Nothing depends on the row length or the other columns, so the transform is append-stable.
- **Non-members are ranked, not zeroed.** A non-member day inside a member's window keeps a value: its rank against that day's members.
- **D2, rows with fewer than two members.** The floor $n_{\text{ref}} \ge 2$ is the notebook's defect D2, reproduced on purpose. Rows before the first refresh have no member, so every non-missing cell gets $u = 0.25$ and $z = \sqrt{2}\,\text{erf}^{-1}(-0.5) = -0.674$. The last $L$ of them make up the window of the first decision date, so they reach training. A lone member gets the same $-0.674$, and a non-member valued above it gets 0.

## Market state (`v27_mkt7`, $M = 28$)

Seven cross-sectional series per date, over **members only** (raw, un-normalized features):

| Series | Definition |
|---|---|
| `mkt_ret` | mean of `log_ret` (clipped) |
| `disp` | std of `log_ret` (population) |
| `breadth` | share of members with `log_ret` $> 0$ |
| `vol20` | mean of `vol_20` |
| `vratio` | mean of `vol_ratio_20` |
| `mom20` | mean of `mom_20` |
| `hl` | mean of `hl_range` |

For each window $w$ in `data.market_state.params.windows` = $[1, 5, 20, 60]$, each series is smoothed by a rolling mean over $w$ rows, then shifted by one row. That gives $7 \times 4 = 28$ columns, in window-major order (`mkt_ret_1, disp_1, …, hl_1, mkt_ret_5, …`). Each column $x$ is then z-scored against its own lagged expanding history:

$$M[t] = \text{clip}\!\left(\frac{x_t - \mu_{t-1}}{\sigma_{t-1} + 10^{-8}},\ -5,\ 5\right)$$

$\mu$ and $\sigma$ are the expanding mean and the sample std, with at least 60 observations. Before that, the value is 0. $M[t]$ therefore uses data up to $t-1$ only. It depends on the universe membership, which is point-in-time ([universe_filter.md](universe_filter.md)). The v27pit experiments use the same `v27_mkt7` on the same membership (the burn-in refreshes do not enter it). Its means run over the universe-id columns, so a later end changes the summation order: the past market state moves by rounding only (up to about $10^{-5}$ on the synthetic test data), but it is not bit-stable.

The model reads only the row $M[t]$ of the decision date, not a window ([../03_model/model.md](../03_model/model.md)).
