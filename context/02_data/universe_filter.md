# Universe filter

**Status:** reproduced-as-v27; the burn-in of the v27pit experiments is reproduced-as-notebook. Still open: what happens to a slot whose stock stops trading inside the TTL, and whether the refresh should follow the Russell reconstitution.

## Purpose

Select $K$ stocks that **represent** the universe at each date. The selection should be **liquid**, so the stocks can actually be traded, and **stable**, so the list does not churn at every refresh. $K$ is fixed for a run because the model takes $K$ slots.

## Parameters (`data.universe`)

| Key | Meaning | v27 value |
|---|---|---|
| `top_k` | $K$, the number of slots | 1000 |
| `buffer` | Retention buffer as a fraction of $K$: $b = \text{int}(K \cdot \text{buffer})$ | 0.10, so $b = 100$ |
| `refresh_days` | TTL: trading rows between two refreshes | 60 |
| `dv_window` | Liquidity window: days of dollar volume summed, **and** the minimum number of days with a price | 20 |
| `history_window` | Recency window for the eligibility count | 30 |
| `burn_in_rows` | Rows before the first refresh where the burn-in refreshes start (below) | 0 (v27, `v28_*`); 300 (`v27pit_*`) |
| `russell_pit` | Gate eligibility by `silver.russell` June reconstitution and align refreshes to July 1 | `false` (v27, `v27pit_*`); `true` (`v28_*`) |

The aggregation is a fixed sum; there is no `agg` key. Refreshes are anchored on the first trading row on or after `data.period.start` (2000-07-01) and repeat every `refresh_days` rows of the panel calendar.

## Definitions

- **Starting universe at refresh $t_j$:** every id of the master list present in `silver.v_prices`, whether or not it is a Russell 1000 member at that date.
- **Dollar volume** of a stock on day $d$: $DV_d = \text{close}_d \times \text{volume}_d$. It uses the unadjusted close, as stored. The product is taken in float32, as in v27.
- **Liquidity score:** $S = \sum_{d \in [t_j - 20,\ t_j)} DV_d$. A day without a price counts as 0.
- **Eligible:** a finite close on the row before $t_j$, **and** at least 20 finite closes among the 30 rows before $t_j$.

## Rule

At each refresh $t_j$:

1. **Eligibility.** Keep the eligible stocks: the set $E_j$.
2. **Rank** $E_j$ by $S$, highest first; ties go to the smaller `security_id`. Let $T_j$ be the top $K + b$ (1100).
3. **Retain incumbents.** $R_j = S_{j-1} \cap T_j$.
4. **Fill by rank.** Add the highest-ranked names of $T_j \setminus R_j$ until the list has $K$ names. This gives $S_j$. At the first refresh there is no previous list, so $S_0$ is the top $K$ (in v27; the v27pit experiments carry a list in from the burn-in, below).
5. **Order the slots.** The chosen names fill the slots **in the current score order**: slot $k$ holds the $k$-th name by score. Slots are not sticky: a retained stock can move to another slot at the next refresh. This does not matter to the model, which is order-free.
6. **Padding.** If fewer than $K$ names are eligible, the missing slots are padding at the end of the list (id $-1$, masked).

$$S_j = R_j \;\cup\; \text{top}_{K - |R_j|}\left(T_j \setminus R_j\right), \qquad R_j = S_{j-1} \cap T_j$$

$S_j$ is valid from the refresh row (inclusive) to the next refresh row (exclusive). Every date in between uses it.

## Burn-in (`v27pit_*`, the notebook's D1)

The "v27 fixed" notebook (commit 298035e) runs extra refreshes before the start. With $i_0$ the first refresh row (the first trading row on or after `data.period.start`) and $B$ = `burn_in_rows`, burn-in refreshes run every TTL rows from

$$\max(\texttt{history\_window} + 1,\ i_0 - B)$$

up to $i_0$ (exclusive), with the same rule as above. The previous list $S_{j-1}$ carries through them, so the first real refresh $S_0$ is no longer the plain top $K$: the incumbents of the last burn-in refresh stay if they rank within the top $K + b$. This is the notebook's defect **D1**, reproduced on purpose. The slots, the set of ids, the targets table and the market state therefore differ from v27's in the first years.

The burn-in refreshes give no slots, ids or membership of their own: no row before $i_0$ is in the universe. They serve two purposes only: the hysteresis into $S_0$, and the point-in-time market return $r_{\text{mkt}}$ of `v27_f34_pit`, which averages the members of every refresh, burn-in included, over all ids of the price panel ([features.md](features.md)). With $B = 300$ and TTL 60 there are five burn-in refreshes, fewer when the clamp at `history_window + 1` binds. With $B = 0$ (v27) there are none.

## Masking at each date

The filter decides which ids occupy the slots. A slot is **masked** at date $t$, and left out of the model's attention, the loss, the metrics and the predictions, when:
- it is padding; or
- its window $[t-L, t)$ has more than `inputs.max_missing` (2) rows where **any** of the 34 raw features is missing.

Because `mom_252_20` needs a price 252 rows back, a newly listed stock stays masked for about a year. A price gap makes the rolling features missing for up to the longest window after it, so the slot is masked for a while.

A slot whose target is missing stays in the model's input but drops out of the loss and the metrics ([targets.md](targets.md)).

## Why the buffer

Without a buffer, a stock ranked around position $K$ would enter and leave the list at every refresh as its volume moves slightly. With the buffer, an incumbent leaves only when it falls **below rank $K + b$**, while a newcomer still has to be good enough to fill a free slot. The trade-off is **liquidity vs stability**, and `buffer` sets the tolerance. Russell uses the same idea ("banding") at its reconstitutions.

Properties:
- The output always has exactly $K$ slots: real stocks if at least $K$ are eligible, otherwise the missing slots are padding.
- An incumbent ranked between $K + 1$ and $K + b$ stays; a non-incumbent at the same rank does not get in.
- Turnover per refresh is limited to stocks that fell out of the top $K + b$, plus slots freed by stocks that became ineligible.

## Notes

- **Prices are not adjusted for splits in the dollar volume.** The actual price and the actual share count of each day give the true traded value of that day, so no adjustment factor is needed.
- **Starting from the master list** (when `russell_pit: false`) includes stocks in years before they joined or after they left the Russell 1000. The liquidity rank decides whether they are selected.

## Russell 1000 PIT gate (`v28_*`, `russell_pit: true`)

When `data.universe.russell_pit` is `true` (`src/qam/data_processing/prices.py:load_russell_pit`, `universe.py`):

1. **June reconstitution:** `silver.russell.year = Y` is active from `Y-07-01` through `(Y+1)-06-30` (`const_year(d) = d.year` if `d.month >= 7` else `d.year - 1`, and `False` before `min_year-07-01` so zero pre-2000-07-01 backfill occurs).
2. **July-1 era refreshes:** refresh indices start on every `YYYY-07-01` boundary in the period and step by `refresh_days` within each era (never crossing July 1).
3. **Eligibility and membership:** each refresh requires `in_russell_pit[idx]` before history/liquidity filtering, and `membership` / `panel_membership` are intersected with `in_russell_pit` so `r_mkt` averages only true point-in-time Russell 1000 members.
- **The filter itself is point-in-time:** each refresh uses only rows before $t_j$. Its by-product is not. qam keeps the set of all ids ever selected over the whole period (v27's `active_ids`, future members included) as the column set of the feature panel. In v27 that set feeds $r_{\text{mkt}}$, so `beta_60` and `idio_vol_20` depend on future members, and it sets the row length that decides RankGauss tie values. Extending `data.period.end` therefore changes past values ([features.md](features.md), [../05_evaluation/validity_and_known_issues.md](../05_evaluation/validity_and_known_issues.md)). The v27pit experiments keep the same column set, but neither their $r_{\text{mkt}}$ (point-in-time members) nor their normalizer (`rankgauss_mid`, ranks against the members) depends on it in value.
- **`dv_window` has two roles:** the score window and the minimum count of days with a price. Changing it changes both.

## Open

- **A selected stock stops trading inside the TTL.** v27 keeps its id in the slot until the next refresh. The slot is scored while its window has at most 2 missing rows, its missing target leaves it out of the loss, and after that it is masked. The alternative is to refill the slot from the ranking. Open ([../open_questions.md](../open_questions.md)).
- **Refresh timing.** Whether `refresh_days` should line up with the Russell reconstitution dates instead of a fixed 60-row cycle. Open.
