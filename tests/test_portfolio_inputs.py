"""PortfolioInputs vs v27's V7DataBundle (notes-p3 §2), and the role checks of plan Q3/Q4/Q8.

The oracle bundle is v27's own `load_v7_data_bundle` on the same predictions (oracle_portfolio dumps it); qam reads
them from fabricated train runs (qam_role_runs) and its lagged features from a real `qam data` run's tables.
"""
import json
import logging
import os
import shutil

import numpy as np
import pandas as pd
import polars as pl
import pytest
import yaml

from qam.common.cache import TableStore
from qam.common.errors import ConfigError
from qam.portfolio.inputs import load_inputs
from qam.portfolio.simulator import simulate
from tests.oracle.parity import PORTFOLIO_ROLES, ROLE_TARGETS, assert_bitexact

BASE = "raw_t1"
# PortfolioInputs field -> V7DataBundle field
FRAMES = {
    "ret1d": "ret1d_df",
    "sigma_prev": "sigma_prev_df",
    "beta_prev": "beta60_df",
    "mom252": "mom252_df",
    "adv20": "adv20_df",
    "ret5d_fwd": "ret5d_fwd_df",
    "factors_3f": "factors_3f",
    "ff6": "ff6_df",
}


def _models(rr) -> dict:
    return {role: rr.experiments[role] for role in PORTFOLIO_ROLES}


def _load(rr, monkeypatch, models=None):
    rr.env(monkeypatch)
    return load_inputs(models or _models(rr), BASE, PORTFOLIO_ROLES, role_targets=ROLE_TARGETS)


def _assert_frame(qam: pd.DataFrame, oracle: pd.DataFrame, name: str) -> None:
    pd.testing.assert_frame_equal(qam, oracle, check_exact=True, check_freq=True, obj=name)
    a, b = qam.to_numpy(), oracle.to_numpy()
    assert_bitexact(a, b, name)
    # The layout decides later reductions' bits (notes-p3 §9.2).
    assert (a.flags.c_contiguous, a.flags.f_contiguous) == (b.flags.c_contiguous, b.flags.f_contiguous), name


@pytest.mark.parametrize("config_id", ["portfolio_crafted", "portfolio_wide"])
def test_bundle_vs_oracle(qam_role_runs, oracle_portfolio, monkeypatch, config_id):
    rr = qam_role_runs(config_id)
    oracle = pd.read_pickle(oracle_portfolio(config_id).suite / "bundle.pkl")
    inp = _load(rr, monkeypatch)

    pd.testing.assert_index_equal(inp.dates, oracle["dates"], exact=True)
    assert inp.dates.freq == oracle["dates"].freq
    assert_bitexact(inp.sec_ids, oracle["security_ids"], "sec_ids")
    pd.testing.assert_series_equal(inp.folds, oracle["fold_ser"], check_exact=True)
    pd.testing.assert_series_equal(inp.ew_mkt_1d, oracle["ew_mkt_1d"], check_exact=True)
    assert list(inp.scores) == list(PORTFOLIO_ROLES) == list(oracle["scores"])
    for role in PORTFOLIO_ROLES:
        _assert_frame(inp.scores[role], oracle["scores"][role], f"scores[{role}]")
    for ours, theirs in FRAMES.items():
        _assert_frame(getattr(inp, ours), oracle[theirs], ours)
    assert inp.sectors.dtype == oracle["sectors"].dtype == object
    assert inp.sectors.tolist() == oracle["sectors"].tolist()
    # The setup is not degenerate: real FF6 rows, several sectors, NaN sigma cells (np.maximum propagates NaN).
    assert (inp.ff6["rf"] != 0).any() and len(set(inp.sectors)) > 3
    assert inp.sigma_prev.isna().to_numpy().any() and inp.ret5d_fwd.iloc[-4:].isna().all().all()
    assert inp.simulate is None


def _copy_runs(rr, tmp_path, monkeypatch) -> dict[str, str]:
    """The role runs copied under a fresh QAM_RUNS_ROOT (tables stay where they are); returns {role: run_id}."""
    rr.env(monkeypatch)
    runs = tmp_path / "runs"
    for role in PORTFOLIO_ROLES:
        shutil.copytree(rr.runs[role], runs / "train" / rr.runs[role].name)
    monkeypatch.setenv("QAM_RUNS_ROOT", str(runs))
    return {role: rr.runs[role].name for role in PORTFOLIO_ROLES}


def _edit_json(path, **fields) -> None:
    doc = json.loads(path.read_text())
    doc.update(fields)
    path.write_text(json.dumps(doc))


def test_roles_must_share_data_run_and_period(qam_role_runs, tmp_path, monkeypatch):
    """Review Focus 1: roles on other tables or another period are refused before any work, naming the roles.

    Data run ids may differ (each `qam train` has its own `qam data` run, Task 1 ruling): only the table keys and the
    period are compared, so the fabricated runs, which have three data runs with the same tables, load.
    """
    rr = qam_role_runs("portfolio_crafted")
    assert len(set(rr.data_runs.values())) == 3
    ids = _copy_runs(rr, tmp_path, monkeypatch)
    models = {role: {"run_id": ids[role]} for role in PORTFOLIO_ROLES}
    doc_path = tmp_path / "runs" / "train" / ids["risk_t5"] / "model.json"
    original = doc_path.read_text()

    doc = json.loads(original)
    _edit_json(doc_path, tables={**doc["tables"], "features": "0" * 64})
    with pytest.raises(ConfigError, match=r"(?s)table keys.*raw_t1.*risk_t5"):
        load_inputs(models, BASE, PORTFOLIO_ROLES, role_targets=ROLE_TARGETS)

    doc_path.write_text(original)
    _edit_json(doc_path, period={**doc["period"], "end": "2018-06-29"})
    with pytest.raises(ConfigError, match=r"(?s)period.*raw_t1.*risk_t5"):
        load_inputs(models, BASE, PORTFOLIO_ROLES, role_targets=ROLE_TARGETS)

    doc_path.write_text(original)
    inp = load_inputs(models, BASE, PORTFOLIO_ROLES, role_targets=ROLE_TARGETS)
    assert inp.role_runs == ids


def test_swapped_role_rejected(qam_role_runs, monkeypatch, tmp_path):
    rr = qam_role_runs("portfolio_crafted")
    rr.env(monkeypatch)
    swapped = {**_models(rr), "raw_t1": rr.experiments["risk_t1"], "risk_t1": rr.experiments["raw_t1"]}
    with pytest.raises(ConfigError, match=r"(?s)raw_t1.*risk_1d.*raw_1d"):
        load_inputs(swapped, BASE, PORTFOLIO_ROLES, role_targets=ROLE_TARGETS)

    # The targets are the strategy's (its ROLE_TARGETS): a role it declares no target for is not checked.
    partial = {k: v for k, v in ROLE_TARGETS.items() if k not in ("raw_t1", "risk_t1")}
    load_inputs(swapped, BASE, PORTFOLIO_ROLES, role_targets=partial)
    with pytest.raises(ConfigError, match=r"(?s)risk_t1.*raw_1d.*risk_1d"):
        load_inputs(swapped, BASE, PORTFOLIO_ROLES, role_targets={"risk_t1": "risk_1d"})

    # Missing or extra roles for the strategy, a base role it does not declare, malformed values.
    models = _models(rr)
    with pytest.raises(ConfigError, match=r"missing.*risk_t5"):
        no_t5 = {k: v for k, v in models.items() if k != "risk_t5"}
        load_inputs(no_t5, BASE, PORTFOLIO_ROLES, role_targets=ROLE_TARGETS)
    with pytest.raises(ConfigError, match=r"extra.*raw_t5"):
        load_inputs({**models, "raw_t5": models["raw_t1"]}, BASE, PORTFOLIO_ROLES, role_targets=ROLE_TARGETS)
    with pytest.raises(ConfigError, match="base role"):
        load_inputs(models, "risk_t10", PORTFOLIO_ROLES, role_targets=ROLE_TARGETS)
    for bad in ({"run": "x"}, {"run_id": "../train"}, {"run_id": ".."}, 3):
        with pytest.raises(ConfigError, match="run_id"):
            load_inputs({**models, "risk_t5": bad}, BASE, PORTFOLIO_ROLES, role_targets=ROLE_TARGETS)
    with pytest.raises(ConfigError, match="no finished train run"):
        absent = {"run_id": "20260101T000000Z_nope_abcdef"}
        load_inputs({**models, "risk_t5": absent}, BASE, PORTFOLIO_ROLES, role_targets=ROLE_TARGETS)

    # The target check reads the run's resolved experiment, whatever the run is called.
    ids = _copy_runs(rr, tmp_path, monkeypatch)
    resolved = tmp_path / "runs" / "train" / ids["risk_t5"] / "experiment.resolved.yaml"
    doc = yaml.safe_load(resolved.read_text())
    doc["training"]["target"] = "raw_5d"
    resolved.write_text(yaml.safe_dump(doc))
    with pytest.raises(ConfigError, match=r"(?s)risk_t5.*raw_5d.*risk_5d"):
        by_id = {role: {"run_id": ids[role]} for role in PORTFOLIO_ROLES}
        load_inputs(by_id, BASE, PORTFOLIO_ROLES, role_targets=ROLE_TARGETS)


def test_held_name_without_base_row_earns_zero(qam_role_runs, oracle_portfolio, monkeypatch):
    """Review Focus 2: returns come from the base role's predictions, not from the targets table (notes-p3 §2.2).

    A name scored by another role, or held from an earlier date, with no base-role row on a date has a NaN return
    there, which the simulator turns into 0, as in v27; the targets table has a finite raw_1d for it. A book holding
    that name alone (W = 1 on it every day) earns a gross return of exactly 0 every day.
    """
    rr = qam_role_runs("portfolio_crafted")
    lone = oracle_portfolio("portfolio_crafted").crafted["sparse_only_base_id"]
    inp = _load(rr, monkeypatch)
    assert lone in inp.sec_ids and inp.ret1d[lone].isna().all()
    assert inp.scores["risk_t1"][lone].notna().any()

    targets_key = json.loads((rr.runs[BASE] / "model.json").read_text())["tables"]["targets"]
    targets, _ = TableStore("targets").read(targets_key)
    calendar = np.asarray(targets["calendar"]).astype("datetime64[ns]")
    rows = np.searchsorted(calendar, inp.dates.to_numpy())
    raw_1d = np.asarray(targets["raw_1d"])[rows, int(np.searchsorted(np.asarray(targets["ids"]), lone))]
    # Not vacuous: on the targets table's returns, the book below would earn something.
    assert np.isfinite(raw_1d).sum() > 0.9 * len(rows) and (raw_1d != 0).any()

    held = pd.DataFrame(0.0, index=inp.dates, columns=inp.sec_ids)
    held[lone] = 1.0
    bt = simulate(held, inp, cost_bps=2.0, book_size=2e7, borrow_ann=0.005, impact_eta=0.1)
    assert (bt["gross"] == 0.0).all() and (bt["long_exp"] == 1.0).all()  # held every day, earning nothing
    # On kept dates too: cells scored by another role where the base role has no row have no return.
    other = inp.scores["risk_t5"].notna() & inp.ret1d.isna()
    assert other.to_numpy().sum() > 0


def test_missing_warehouse_raises(qam_role_runs, monkeypatch, tmp_path):
    rr = qam_role_runs("portfolio_crafted")
    rr.env(monkeypatch)
    monkeypatch.setenv("QAM_WAREHOUSE", str(tmp_path / "absent.duckdb"))
    with pytest.raises(ConfigError, match="warehouse"):
        load_inputs(_models(rr), BASE, PORTFOLIO_ROLES, role_targets=ROLE_TARGETS)


def test_role_run_ids_recorded(qam_role_runs, monkeypatch, caplog):
    rr = qam_role_runs("portfolio_crafted")
    with caplog.at_level(logging.WARNING, logger="qam.portfolio.inputs"):
        inp = _load(rr, monkeypatch)
    assert inp.role_runs == {role: rr.runs[role].name for role in PORTFOLIO_ROLES}
    # The crafted roles score different (date, id) rows: v27 aligns them to the base role, qam says so.
    assert any("rows" in r.getMessage() and "risk_t5" in r.getMessage() for r in caplog.records)
    run_ids = {role: {"run_id": run_id} for role, run_id in inp.role_runs.items()}
    by_id = load_inputs(run_ids, BASE, PORTFOLIO_ROLES, role_targets=ROLE_TARGETS)
    assert by_id.role_runs == inp.role_runs
    pd.testing.assert_frame_equal(by_id.scores["risk_t5"], inp.scores["risk_t5"], check_exact=True)


def test_predictions_read_as_written(qam_role_runs, monkeypatch):
    """The base role's usable rows are exactly the non-NaN cells of ret1d (no row lost or added by the scatter)."""
    rr = qam_role_runs("portfolio_crafted")
    inp = _load(rr, monkeypatch)
    p = pl.read_parquet(rr.runs[BASE] / "predictions.parquet")
    p = p.filter(pl.col("score").is_not_nan() & pl.col("label").is_not_nan())
    on_dates = p.filter(pl.col("date").cast(pl.Datetime("ns")).is_in(list(inp.dates)))
    assert int(inp.ret1d.notna().to_numpy().sum()) == on_dates.height


def test_warehouse_must_be_the_tables_one(qam_role_runs, monkeypatch, tmp_path):
    """FF6, rf and sectors come from QAM_WAREHOUSE at portfolio time: it must be the warehouse the roles' tables were
    built from (the identity their manifests record: size and mtime_ns, as hashed into the table keys)."""
    rr = qam_role_runs("portfolio_crafted")
    rr.env(monkeypatch)
    original = rr.warehouse.stat()
    copy = tmp_path / "copy.duckdb"
    shutil.copyfile(rr.warehouse, copy)
    os.utime(copy, ns=(original.st_atime_ns, original.st_mtime_ns + 1_000_000_000))  # same bytes, another mtime
    monkeypatch.setenv("QAM_WAREHOUSE", str(copy))
    recorded = {"size": original.st_size, "mtime_ns": original.st_mtime_ns}
    current = {"size": original.st_size, "mtime_ns": original.st_mtime_ns + 1_000_000_000}
    with pytest.raises(ConfigError) as err:
        load_inputs(_models(rr), BASE, PORTFOLIO_ROLES, role_targets=ROLE_TARGETS)
    msg = str(err.value)
    assert str(copy) in msg and str(recorded) in msg and str(current) in msg, msg

    # The identity, not the path: the same file read through another path is accepted.
    os.utime(copy, ns=(original.st_atime_ns, original.st_mtime_ns))
    from qam.portfolio.inputs import check_warehouse

    tables = json.loads((rr.runs[BASE] / "model.json").read_text())["tables"]
    assert check_warehouse(tables) == {"path": str(copy), "identity": recorded}
    via_copy = load_inputs(_models(rr), BASE, PORTFOLIO_ROLES, role_targets=ROLE_TARGETS)
    assert via_copy.ff6.equals(_load(rr, monkeypatch).ff6)
