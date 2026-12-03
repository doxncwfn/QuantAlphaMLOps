"""Point-in-time universe provenance audit and quarantine filters (Phase 0 Gate 3).

Works strictly within the existing Russell-master-constrained DuckDB warehouse
boundary (never claiming an unrestricted full-CRSP universe):

1. Audits ``bronze.master_list`` provenance buckets:
   - Future-only ``source='C'`` (``russell_list_2025_2026``) records.
   - Unverified ``spepro_*`` records (``membership_unverified=True`` or
     ``membership_basis LIKE 'spepro%'``).
   - Unverified ``source='D'`` spinoff guesses vs confirmed entries.
   - Clean Russell list securities appearing before their first documented
     Russell list year (audited separately; NOT blindly removed without
     provenance analysis).
2. Inspects ``silver.security_history`` for ``SHRCD`` composition, ticker-change
   continuity across permanent ``security_id`` (CRSP PERMNO), and duplicate keys.
3. Verifies delisted securities are retained through ``delist_date`` without
   survivorship deletion.
4. Builds causal PIT eligibility masks quarantining future-only and unverified
   provenance records from historical eligibility (``<= 2024``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# CRSP Share Codes:
# 10, 11 = US ordinary common shares
# 12     = Foreign-incorporated US-listed common shares (often Russell-eligible)
# 18     = REITs (Russell-eligible)
# 31     = ADRs (not Russell-eligible)
# 48     = Closed-end funds / trusts
# 71     = ETFs / units
RUSSELL_CONSISTENT_SHRCDS: tuple[int, ...] = (10, 11, 12, 18)
STRICT_US_COMMON_SHRCDS: tuple[int, ...] = (10, 11)


@dataclass
class UniverseProvenanceAudit:
    """Structured output from Gate 3 universe provenance and PIT integrity audit."""

    security_table: pd.DataFrame
    bucket_summary: pd.DataFrame
    shrcd_summary: pd.DataFrame
    ticker_continuity: dict[str, Any]
    delisting_retention: dict[str, Any]
    quarantined_ids: np.ndarray
    quarantine_reasons: dict[int, str]
    coverage_limitations: list[str]


def classify_master_list_provenance(
    master_df: pd.DataFrame,
    historical_cutoff_year: int = 2024,
) -> pd.DataFrame:
    """Classify each master-list security into causal provenance & quarantine buckets.

    Quarantine policy (Gate 3):
    - ``source == 'C'`` or ``min_russell_year > historical_cutoff_year``:
      ``quarantine_future_only_source_c`` (strictly future lookahead; QUARANTINED).
    - ``membership_unverified == True`` or ``membership_basis`` starting with
      ``'spepro'``: ``quarantine_unverified_spepro`` (no independent Russell
      confirmation; QUARANTINED).
    - ``source == 'D'`` and ``membership_basis != 'list_confirmed'``:
      ``quarantine_unverified_spinoff`` (unverified spinoff heuristic; QUARANTINED).
    - ``in_clean_russell_list == True`` and ``min_russell_year <= historical_cutoff_year``
      (plus ``list_confirmed``): ``eligible_verified_russell`` (ELIGIBLE; pre-first-year
      history flagged separately rather than blindly deleted).
    """
    df = master_df.copy()

    def _min_yr(val: Any) -> float:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return np.nan
        arr = list(val)
        return float(min(arr)) if len(arr) > 0 else np.nan

    def _max_yr(val: Any) -> float:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return np.nan
        arr = list(val)
        return float(max(arr)) if len(arr) > 0 else np.nan

    df["min_russell_year"] = df["russell_list_years"].apply(_min_yr)
    df["max_russell_year"] = df["russell_list_years"].apply(_max_yr)

    buckets = []
    quarantined = []
    reasons = []
    for row in df.itertuples(index=False):
        src = str(row.source or "")
        basis = str(row.membership_basis or "")
        in_clean = bool(row.in_clean_russell_list)
        unver = bool(row.membership_unverified)
        min_yr = row.min_russell_year

        if src == "C" or (
            np.isfinite(min_yr) and int(min_yr) > historical_cutoff_year
        ):
            buckets.append("quarantine_future_only_source_c")
            quarantined.append(True)
            reasons.append(
                f"future_only_source_{src}_first_year_{int(min_yr) if np.isfinite(min_yr) else 'NA'}"
            )
        elif unver or basis.startswith("spepro"):
            buckets.append("quarantine_unverified_spepro")
            quarantined.append(True)
            reasons.append(f"unverified_{basis or 'spepro'}")
        elif src == "D" and basis != "list_confirmed":
            buckets.append("quarantine_unverified_spinoff")
            quarantined.append(True)
            reasons.append(f"unverified_source_D_{basis}")
        elif in_clean or basis == "list_confirmed":
            buckets.append("eligible_verified_russell")
            quarantined.append(False)
            reasons.append("verified_historical_russell_member")
        else:
            buckets.append("quarantine_other_unverified")
            quarantined.append(True)
            reasons.append(f"unverified_{src}_{basis}")

    df["provenance_bucket"] = buckets
    df["is_quarantined"] = quarantined
    df["quarantine_reason"] = reasons
    return df


def audit_warehouse_universe_provenance(
    warehouse_path: Path,
    historical_cutoff_year: int = 2024,
) -> UniverseProvenanceAudit:
    """Run full read-only Gate 3 provenance, SHRCD, ticker continuity, and delisting audit."""
    import duckdb

    con = duckdb.connect(str(warehouse_path), read_only=True)
    try:
        master_df = con.sql(
            """
            SELECT PERMNO::BIGINT AS security_id,
                   source,
                   russell_list_years,
                   spepro_window_years,
                   in_clean_russell_list,
                   membership_unverified,
                   membership_basis,
                   evidence,
                   ticker,
                   comnam,
                   first_date,
                   last_date
            FROM bronze.master_list
            ORDER BY PERMNO
            """
        ).df()

        cls_df = classify_master_list_provenance(
            master_df, historical_cutoff_year=historical_cutoff_year
        )

        # SHRCD breakdown across historical 2000-2024 stock-days
        shrcd_df = con.sql(
            """
            SELECT sh.shrcd,
                   COUNT(DISTINCT sh.security_id) AS n_securities,
                   COUNT(*) AS n_scd2_intervals
            FROM silver.security_history sh
            GROUP BY sh.shrcd
            ORDER BY n_securities DESC
            """
        ).df()

        # Ticker continuity & duplicate-key check
        dup_price_keys = int(
            con.sql(
                """
                SELECT COUNT(*) FROM (
                    SELECT security_id, date
                    FROM silver.prices_daily
                    GROUP BY security_id, date
                    HAVING COUNT(*) > 1
                )
                """
            ).fetchall()[0][0]
        )
        ticker_changes = con.sql(
            """
            SELECT COUNT(*) AS n_securities_with_ticker_change,
                   MAX(n_tickers) AS max_tickers_per_permno
            FROM (
                SELECT security_id, COUNT(DISTINCT ticker) AS n_tickers
                FROM silver.security_history
                WHERE ticker IS NOT NULL
                GROUP BY security_id
                HAVING COUNT(DISTINCT ticker) > 1
            )
            """
        ).fetchall()[0]
        shared_tickers = int(
            con.sql(
                """
                SELECT COUNT(*) FROM (
                    SELECT ticker
                    FROM silver.security_history
                    WHERE ticker IS NOT NULL
                    GROUP BY ticker
                    HAVING COUNT(DISTINCT security_id) > 1
                )
                """
            ).fetchall()[0][0]
        )
        # Check overlapping SCD2 date ranges for same security_id
        scd2_overlaps = int(
            con.sql(
                """
                SELECT COUNT(*) FROM (
                    SELECT security_id, valid_from, valid_to,
                           LEAD(valid_from) OVER (PARTITION BY security_id ORDER BY valid_from) AS next_from
                    FROM silver.security_history
                    WHERE valid_from IS NOT NULL
                )
                WHERE next_from IS NOT NULL AND valid_to IS NOT NULL AND next_from <= valid_to
                """
            ).fetchall()[0][0]
        )

        # Delisted security retention check
        dl_ret = con.sql(
            """
            SELECT COUNT(*) AS total_delist_events,
                   SUM(CASE WHEN p.security_id IS NOT NULL THEN 1 ELSE 0 END) AS present_in_prices_on_delist_date,
                   SUM(CASE WHEN p.ret_total IS NOT NULL THEN 1 ELSE 0 END) AS has_ret_total_on_delist_date,
                   SUM(CASE WHEN d.delist_date BETWEEN DATE '2011-01-01' AND DATE '2024-12-31' THEN 1 ELSE 0 END) AS delists_2011_2024
            FROM silver.delisting d
            LEFT JOIN silver.v_prices p
              ON p.security_id = d.security_id AND p.date = d.delist_date
            """
        ).fetchall()[0]
    finally:
        con.close()

    bucket_summary = (
        cls_df.groupby(
            ["provenance_bucket", "is_quarantined", "source", "membership_basis"],
            dropna=False,
        )
        .agg(
            n_securities=("security_id", "count"),
            min_russell_year=("min_russell_year", "min"),
            max_russell_year=("max_russell_year", "max"),
        )
        .reset_index()
        .sort_values("n_securities", ascending=False)
    )

    q_df = cls_df[cls_df["is_quarantined"]]
    q_ids = np.sort(q_df["security_id"].to_numpy(dtype=np.int64))
    q_reasons = {
        int(r.security_id): str(r.quarantine_reason)
        for r in q_df.itertuples(index=False)
    }

    ticker_continuity = {
        "duplicate_security_date_rows_in_prices_daily": dup_price_keys,
        "securities_with_multiple_tickers_tracked_under_single_permno": int(
            ticker_changes[0]
        ),
        "max_tickers_per_permno": int(ticker_changes[1] or 0),
        "reused_tickers_across_distinct_permnos": shared_tickers,
        "scd2_overlapping_intervals": scd2_overlaps,
        "key_continuity_verdict": (
            "PASS: keyed on permanent CRSP PERMNO (security_id) with zero duplicate (security_id, date) rows"
            if dup_price_keys == 0
            else f"FAIL: {dup_price_keys} duplicate (security_id, date) rows"
        ),
    }

    delisting_retention = {
        "total_delist_events": int(dl_ret[0]),
        "present_in_prices_on_delist_date": int(dl_ret[1]),
        "has_ret_total_on_delist_date": int(dl_ret[2]),
        "delists_2011_2024": int(dl_ret[3]),
        "retention_rate_pct": round(100.0 * float(dl_ret[1]) / max(int(dl_ret[0]), 1), 3),
    }

    coverage_limitations = [
        "Warehouse is Russell-master-constrained (2,931 master PERMNOs), NOT an unrestricted full-CRSP universe.",
        "Non-Russell CRSP equities that were briefly in top-1000 dollar volume historically without entering the master list are absent and cannot be recovered from russell1000.duckdb alone.",
        "Verified Russell securities that traded prior to their first documented Russell list year (pre-entry large-cap history) are preserved when causally selected by trailing dollar volume, but remain subject to master-list inclusion conditioning; strict post-first-Russell-year sensitivity is reported separately.",
        "Non-common share codes (SHRCD 31 ADRs, 48 CEFs, 71 ETFs) exist in security_history and should be filtered when building clean common-equity / Russell-consistent universes.",
    ]

    return UniverseProvenanceAudit(
        security_table=cls_df,
        bucket_summary=bucket_summary,
        shrcd_summary=shrcd_df,
        ticker_continuity=ticker_continuity,
        delisting_retention=delisting_retention,
        quarantined_ids=q_ids,
        quarantine_reasons=q_reasons,
        coverage_limitations=coverage_limitations,
    )


def build_pit_eligibility_mask(
    dates: pd.DatetimeIndex,
    security_ids: np.ndarray,
    provenance_df: pd.DataFrame,
    shrcd_mat: np.ndarray | None = None,
    quarantine_future_source_c: bool = True,
    quarantine_unverified_spepro: bool = True,
    quarantine_unverified_spinoff: bool = True,
    strict_post_first_russell_year: bool = False,
    allowed_shrcds: tuple[int, ...] | None = RUSSELL_CONSISTENT_SHRCDS,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build causal (T, N) eligibility mask enforcing Gate 3 provenance quarantine rules."""
    T = len(dates)
    sec_arr = np.asarray(security_ids, dtype=np.int64)
    N = len(sec_arr)
    elig = np.ones((T, N), dtype=bool)

    prov_idx = provenance_df.set_index("security_id")
    years = dates.year.to_numpy(dtype=np.int32)[:, None]

    excluded_counts = {
        "future_only_source_c": 0,
        "unverified_spepro": 0,
        "unverified_spinoff": 0,
        "missing_from_master_list": 0,
        "pre_first_russell_year_stock_days": 0,
        "disallowed_shrcd_stock_days": 0,
    }

    for j, sid in enumerate(sec_arr):
        if int(sid) not in prov_idx.index:
            elig[:, j] = False
            excluded_counts["missing_from_master_list"] += 1
            continue
        row = prov_idx.loc[int(sid)]
        bkt = str(row["provenance_bucket"])
        if quarantine_future_source_c and bkt == "quarantine_future_only_source_c":
            elig[:, j] = False
            excluded_counts["future_only_source_c"] += 1
            continue
        if quarantine_unverified_spepro and bkt == "quarantine_unverified_spepro":
            elig[:, j] = False
            excluded_counts["unverified_spepro"] += 1
            continue
        if quarantine_unverified_spinoff and bkt in (
            "quarantine_unverified_spinoff",
            "quarantine_other_unverified",
        ):
            elig[:, j] = False
            excluded_counts["unverified_spinoff"] += 1
            continue
        if strict_post_first_russell_year:
            min_yr = row["min_russell_year"]
            if np.isfinite(min_yr):
                pre_m = years[:, 0] < int(min_yr)
                excluded_counts["pre_first_russell_year_stock_days"] += int(pre_m.sum())
                elig[pre_m, j] = False

    if shrcd_mat is not None and allowed_shrcds is not None:
        if shrcd_mat.shape != (T, N):
            raise ValueError(f"shrcd_mat shape {shrcd_mat.shape} != {(T, N)}")
        ok_shr = np.isin(shrcd_mat, list(allowed_shrcds))
        disallowed = elig & (~ok_shr)
        excluded_counts["disallowed_shrcd_stock_days"] = int(disallowed.sum())
        elig = elig & ok_shr

    return elig, excluded_counts
