# Data collection and the warehouse

**Status:** decided up to 2024-12-31 (the warehouse build's own integrity checks passed, `SPEC.md` §S1–S5); counts to reconcile; 2025–2026 not joined (open).

## Why not the full market

In theory the universe should contain every stock that ever existed. That is not done, for two reasons:
- **Data limits.** Collecting the full history of every stock that ever traded is very hard and expensive.
- **Most stocks are noise.** Among the very large number of listed securities, only some reflect the real economy and trader behaviour. Most of the rest are noise or negligible.

## How the universe is built

1. Each year, take the **Russell 1000** constituents of that year.
2. Union the yearly lists into one **master list** of every stock that was ever a member.
3. Collect the **full lifetime history** of every stock in the master list, including the years before it joined and after it left the index.

Why this works:
- **No survivorship bias.** Stocks that were later acquired, went bankrupt or were delisted stay in the data.
- **Far fewer stocks** than the whole market, while still capturing its main characteristics.

This universe is treated as an **approximation of the true universe**. At each date the filter then picks the 1000 most liquid trading names from it, members of the index or not ([universe_filter.md](universe_filter.md)).

## The warehouse

qam reads one local DuckDB file, `data/warehouse/russell1000.duckdb` (environment variable `QAM_WAREHOUSE`). It is a copy of the MotherDuck database `md:stock_data`, made as described in [../../data/README.md](../../data/README.md). It is git-ignored and never committed. The key is `security_id` (the CRSP PERMNO), never the ticker.

| Table | Read by | What qam takes from it |
|---|---|---|
| `silver.v_prices` | `qam data` | Daily `open`, `high`, `low`, `close`, `volume`, `adj_close`, `ret_total` per `security_id`, cast to float32 as v27 does. `close × volume` drives the filter. `adj_close` drives the price features. `ret_total` drives the returns and the targets. |
| `silver.market_factor` | `qam portfolio` | Fama-French 5 factors plus momentum and the risk-free rate (`mktrf`, `smb`, `hml`, `rmw`, `cma`, `umd`, `rf`). Used for the FF6 regressions and for `rf` in the financing cost. |
| `silver.security_history` | `qam portfolio` | SIC codes, mapped to 12 sectors, for the sector limits. For the v27 strategies qam takes each id's **latest** row, a look-ahead reproduced from v27 ([../05_evaluation/validity_and_known_issues.md](../05_evaluation/validity_and_known_issues.md)). For the v27pit strategies it takes, on each date $t$, the last row with `valid_from` $\le t$ (`valid_to` ignored; `Other_Services` before an id's first row or without history), as the "v27 fixed" notebook does. |

`ret_total` is the total return including dividends. On a stock's last trading day it also folds in the CRSP delisting return: $(1 + \text{ret})(1 + \text{dlret}) - 1$, or `dlret` alone when `ret` is missing (warehouse `SPEC.md`, view `silver.v_prices`).

The SQL loads 550 calendar days before `data.period.start` as feature warmup (`v27_f34.WARMUP_CALENDAR_DAYS`, the same for `v27_f34_pit`). The panel calendar is the union of the dates of all ids.

## Current state

| Item | State |
|---|---|
| Russell 1000 lists | 2000–2026, one per year. **The 2003 file is an exact copy of 2002**, so a real 2003 list is missing. |
| Master list | 2,931 securities (CRSP PERMNO) in the warehouse `security` table. |
| Price history to 2024-12-31 | CRSP via WRDS, full lifetime. The warehouse build reports 18.7M rows in `prices_daily`, delisting returns included, integrity checks passed. |
| 2025–2026 | Prices from yfinance, massive and tiingo, cleaned and mapped; delisting causes looked up by hand for 86 stocks. **Not yet joined with CRSP** and not in the silver layer. |
| Warehouse layers | Bronze (raw) and silver (`security`, `security_history`, `prices_daily`, `delisting`, `russell_constituent`, `market_factor`, view `v_prices`). |

**Counts to reconcile on the warehouse.** From the v27 author's run, unverified: `silver.v_prices` has 10,160,300 rows, 2,927 ids and 6,163 dates (2000-07-03 to 2024-12-31), with 0.60% null `close` and 0.61% null `ret_total`. That does not match the 2,931 securities and 18.7M `prices_daily` rows above, but the windows differ: `prices_daily` holds each security's full CRSP lifetime, from 1925-12-31 to 2024-12-31 (`SPEC.md`), while the author counted from 2000-07-03. The date window is the likely main cause; ids that only traded before 2000-07-03 would also explain the 4 missing ids. To reconcile, count `silver.v_prices` over 2000-07-03 to 2024-12-31 on the current `md:stock_data` copy and record the result here ([../open_questions.md](../open_questions.md)).

## Known limitations

- **Membership by year is approximate.** The lists are yearly snapshots, and the snapshot date varies (2023 looks like a late-2023 snapshot). Russell reconstitutes at the end of June, and twice a year from 2026. The filter does not use membership dates; it ranks the whole master list by liquidity.
- **116 rows of the Russell lists have no matched security:** PDF junk, new 2025–26 listings without a CRSP id, the 2003 copy, and a few stocks missing from CRSP.
- **17 delistings have no numeric `dlret`** in CRSP. Their delisting return is missing from `ret_total`. The warehouse `SPEC.md` suggests choosing a fill rule, for example Shumway (1997); not decided ([../open_questions.md](../open_questions.md)).
- **CRSP data is licensed.** Share it privately, only with team members who have WRDS access, and never commit it to git.

Details on the warehouse build: `warehouse/SPEC.md` and `pipeline/README.md`, next to this repository, outside git.
