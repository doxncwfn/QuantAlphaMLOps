"""PIT portfolio inputs (`load_inputs_pit`, notes-p5 §5.1) vs the notebook's `_load_eval_context` (NB:1435-1515), the
point-in-time sectors (plan R1), the Simulator's `Strategy.INPUTS` dispatch, the 2-D sector table and the `oos_tuned`
flag (plan R2, notes-p5 §9.3).

The oracle is the CTX namespace the notebook's cell 14 builds in the nb_portfolio stage (tests/oracle/nb298.py); qam
reads the same crafted predictions from fabricated v27pit train runs (`qam_nb_role_runs`) and its lagged arrays from a
real `qam data v27pit_<role>` run's tables.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from qam import cli
from qam.common.errors import ConfigError
from qam.common.types import PortfolioInputs, Sleeve, StrategyResult
from qam.portfolio import performance as pf
from qam.portfolio.inputs import (
    SECTOR12_NAMES,
    bundle_date_count,
    bundle_date_count_pit,
    load_inputs,
    load_inputs_pit,
    sic_to_sector12_idx,
    _sectors_pit,
)
from qam.portfolio.simulator import oos_tuned_block
from qam.portfolio.strategies.base import KNOWN_ROLE_TARGETS, Strategy
from tests.oracle.nb298 import NB_ROLES, load_npz, setup_case_ids
from tests.oracle.nb298_driver import read_frame
from tests.oracle.parity import assert_bitexact
from tests.qam_model_env import set_env

BASE = "raw_t1"
# PortfolioInputs field -> the notebook's CTX frame
FRAMES = {
    "ret1d": "ret1d_df",
    "sigma_prev": "sigma_prev_df",
    "beta_prev": "beta60_df",
    "adv20": "adv20_df",
    "ff6": "ff6_df",
}
SETUPS = ["nb_pf_crafted", pytest.param("nb_pf_long", marks=pytest.mark.slow)]


def _load(rr, monkeypatch) -> PortfolioInputs:
    rr.env(monkeypatch)
    models = {role: rr.experiments[role] for role in NB_ROLES}
    return load_inputs_pit(models, BASE, NB_ROLES, role_targets=KNOWN_ROLE_TARGETS)


def _assert_frame(qam: pd.DataFrame | pd.Series, nb: pd.DataFrame | pd.Series, name: str) -> None:
    if isinstance(nb, pd.Series):
        pd.testing.assert_series_equal(qam, nb, check_exact=True, check_freq=True, obj=name)
    else:
        pd.testing.assert_frame_equal(qam, nb, check_exact=True, check_freq=True, obj=name)
    a = qam.to_numpy()
    assert_bitexact(a, nb.to_numpy(), name)
    # The layout decides later reductions' bits (notes-p3 §9.2). The dump cannot carry it (parquet reads back
    # column-major); in the notebook every CTX frame is C-contiguous (notes-p5 §5.1, verified).
    assert a.flags.c_contiguous, name


# --- CTX parity -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("setup_id", SETUPS)
def test_inputs_equal_the_notebooks_ctx(request, qam_nb_role_runs, monkeypatch, setup_id):
    nb = request.getfixturevalue(setup_id)
    out = nb.portfolio
    arrays = load_npz(out / "arrays.npz")
    inp = _load(qam_nb_role_runs(setup_id), monkeypatch)

    # Every index is datetime64[s], named "date" (the pivot's), as the notebook holds them (Task 1 ruling).
    ret = read_frame(out / "frames", "CTX.ret1d_df")
    pd.testing.assert_index_equal(inp.dates, ret.index, exact=True)
    assert inp.dates.dtype == "datetime64[s]" and inp.dates.freq == ret.index.freq
    assert_bitexact(inp.dates.to_numpy(), arrays["CTX.dates"], "dates")
    assert_bitexact(inp.sec_ids, arrays["CTX.security_ids"], "sec_ids")
    _assert_frame(inp.folds, read_frame(out / "frames", "CTX.fold_ser"), "folds")
    assert list(inp.scores) == list(NB_ROLES)
    for role in NB_ROLES:
        _assert_frame(inp.scores[role], read_frame(out / "frames", f"CTX.scores__{role}"), f"scores[{role}]")
    for ours, theirs in FRAMES.items():
        _assert_frame(getattr(inp, ours), read_frame(out / "frames", f"CTX.{theirs}"), ours)
    assert_bitexact(inp.ff6["rf"].to_numpy(), arrays["rf_np"], "rf")
    assert inp.sectors_pit is not None
    assert_bitexact(inp.sectors_pit, arrays["CTX.sectors"], "sectors_pit")
    assert inp.sectors_pit.dtype == np.int8 and inp.sectors_pit.shape == (len(inp.dates), len(inp.sec_ids))

    # Not degenerate: real FF6 rows, several sectors, NaN returns kept, sigma filled (no NaN) and floored.
    assert (inp.ff6["rf"] != 0).any() and len(np.unique(inp.sectors_pit)) > 3
    assert inp.ret1d.isna().to_numpy().any() and not inp.sigma_prev.isna().to_numpy().any()
    assert (inp.sigma_prev.to_numpy() >= 0.005).all()
    # The fields the executor's generic evaluation reads, on the PIT frames: [N] names on the last date.
    assert inp.sectors.tolist() == [SECTOR12_NAMES[c] for c in inp.sectors_pit[-1]]
    for name in ("mom252", "ret5d_fwd"):
        frame = getattr(inp, name)
        assert frame.index.equals(inp.dates) and list(frame.columns) == list(inp.sec_ids), name
    pd.testing.assert_series_equal(inp.ew_mkt_1d, inp.ret1d.mean(axis=1).fillna(0.0), check_exact=True)
    assert list(inp.factors_3f.columns) == ["MKT", "VOL", "MOM"] and inp.simulate is None


def test_crafted_cases_reach_the_inputs(nb_pf_crafted, qam_nb_role_runs, monkeypatch):
    """The edits of notes-p5 §8.3 behave in qam as in the notebook (score-only row and date filters, the median fill,
    the f32 floor)."""
    manifest = nb_pf_crafted.crafted
    inp = _load(qam_nb_role_runs("nb_pf_crafted"), monkeypatch)
    label_day = pd.Timestamp(manifest["label_thin_date"])
    assert label_day in inp.dates and pd.Timestamp(manifest["score_thin_date"]) not in inp.dates
    # The label-thin date is kept with its NaN labels: they earn 0 (the v27 loader drops such rows).
    assert inp.ret1d.loc[label_day].isna().sum() > 0 and inp.scores[BASE].loc[label_day].notna().sum() >= 20
    assert not np.isin(manifest["only_risk_t5_ids"], inp.sec_ids).any()
    t, sid = manifest["nan_sigma_cell"]
    assert np.isfinite(inp.sigma_prev.loc[pd.Timestamp(t), sid])
    assert (inp.sigma_prev[manifest["low_vol_id"]] == 0.005).any()


def test_date_count_counts_scores_only(nb_pf_crafted, qam_nb_role_runs, monkeypatch):
    rr = qam_nb_role_runs("nb_pf_crafted")
    n_ctx = len(load_npz(nb_pf_crafted.portfolio / "arrays.npz")["CTX.dates"])
    rr.env(monkeypatch)
    assert bundle_date_count_pit(rr.runs[BASE], BASE) == n_ctx
    # v27's count needs a label too, so it loses the label-thin date.
    assert bundle_date_count(rr.runs[BASE], BASE) == n_ctx - 1


def test_v27_loader_unchanged_on_pit_runs(qam_nb_role_runs, monkeypatch):
    """The v27 loader still reads v27's way (latest sector names, no sectors_pit) on the same runs."""
    rr = qam_nb_role_runs("nb_pf_crafted")
    rr.env(monkeypatch)
    inp = load_inputs({r: rr.experiments[r] for r in NB_ROLES}, BASE, NB_ROLES, role_targets=KNOWN_ROLE_TARGETS)
    assert inp.sectors_pit is None and inp.sectors.dtype == object


# --- point-in-time sectors (plan R1) -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sic", "code"),
    [
        ("2834", 9),
        ("2834.0", 9),
        (2834, 9),
        (2834.7, 9),
        ("6022", 10),
        ("4911", 7),
        ("12345", 11),  # five digits: 12345 is in no range (v27's [:4] parse reads 1234, Energy)
        ("2834A", 11),  # not a number (v27 reads 2834, Healthcare)
        ("", 11),
        (None, 11),
        ("abc", 11),
        ("0100", 0),
        ("7375", 5),
    ],
)
def test_sic_to_sector12_idx(sic, code):
    assert sic_to_sector12_idx(sic) == code


def test_sector12_names_in_code_order():
    from qam.portfolio.inputs import sic_to_sector12

    # The 12 ranges agree with v27's names on every 4-digit code (notes-p5 §3.1).
    for s in range(10_000):
        assert SECTOR12_NAMES[sic_to_sector12_idx(str(s))] == sic_to_sector12(f"{s:04d}"), s
    assert SECTOR12_NAMES[11] == "Other_Services" and len(SECTOR12_NAMES) == 12


def test_sectors_pit_equals_the_notebooks_table(nb_pf_crafted, synth_warehouse_nb298):
    """`_sectors_pit` over the notebook's whole cut calendar and active ids is its `sectors_pit` [D, N] bit for bit:
    the same-day tie, the id with no history, the change on a trading day and the odd SIC strings included."""
    cache = load_npz(nb_pf_crafted.data / "cache.npz")
    calendar, ids = cache["calendar"], cache["active_ids"]
    ours = _sectors_pit(synth_warehouse_nb298, calendar, ids)
    assert_bitexact(ours, cache["sectors_pit"], "sectors_pit")

    cases = setup_case_ids("nb_pf_crafted")
    col = {name: int(np.searchsorted(ids, sid)) for name, sid in cases.items()}
    assert all(ids[c] == cases[n] for n, c in col.items())
    for name in ("no_history", "sic_12345", "sic_2834A", "sic_empty", "sic_null"):
        assert (ours[:, col[name]] == 11).all(), name
    # The tie: "6022" (10) from the tie day on, "2834" (9) before it (tests/test_oracle_nb298.py pins the order).
    hist = pd.read_parquet(nb_pf_crafted.data / "sec_hist.parquet")
    tie = hist[hist["security_id"] == cases["valid_from_tie"]]
    tie_on = calendar >= np.datetime64(tie.loc[tie["valid_from"].duplicated(), "valid_from"].iloc[0], "D")
    assert tie_on.any() and (~tie_on).any()
    assert (ours[tie_on, col["valid_from_tie"]] == 10).all() and (ours[~tie_on, col["valid_from_tie"]] == 9).all()
    # The change applies on its own valid_from day (valid_from <= t): 3571 (5) before, 1311 (3) from it on.
    change = hist[hist["security_id"] == cases["valid_from_trading_day"]]
    change_on = calendar >= np.datetime64(change["valid_from"].iloc[-1], "D")
    assert change_on.any() and (~change_on).any() and np.datetime64(change["valid_from"].iloc[-1], "D") in calendar
    tr = ours[:, col["valid_from_trading_day"]]
    assert (tr[change_on] == 3).all() and (tr[~change_on] == 5).all()


def test_sectors_pit_without_history_is_other(synth_warehouse_nb298):
    calendar = np.array(["2016-01-04", "2016-01-05"], dtype="datetime64[D]")
    out = _sectors_pit(synth_warehouse_nb298, calendar, np.array([-1, -2], dtype=np.int64))
    assert out.dtype == np.int8 and out.shape == (2, 2) and (out == 11).all()


# --- the 2-D sector table ------------------------------------------------------------------------------------------


def test_sector_exposure_row_pit():
    rng = np.random.default_rng(0)
    T, N, warmup = 12, 5, 4
    W = rng.normal(size=(T, N))
    codes = rng.integers(0, 3, size=(T, N)).astype(np.int8)
    codes[:, 0] = 11  # Other_Services throughout
    row = pf.sector_exposure_row_pit("x", W, codes, warmup)
    names = sorted(SECTOR12_NAMES[c] for c in np.unique(codes))
    assert list(row) == ["Strategy", *names]
    for c in np.unique(codes):
        want = np.where(codes[warmup:] == c, W[warmup:], 0.0).sum(axis=1).mean() * 100.0
        assert row[SECTOR12_NAMES[c]] == round(float(want), 2)
    # Constant codes give v27's 1-D row on the same names.
    const = np.tile(codes[-1], (T, 1))
    names_1d = np.array([SECTOR12_NAMES[c] for c in codes[-1]], dtype=object)
    assert pf.sector_exposure_row_pit("x", W, const, warmup) == pf.sector_exposure_row("x", W, names_1d, warmup)


# --- oos_tuned (plan R2) -------------------------------------------------------------------------------------------


def test_oos_tuned_block_checks_its_names():
    tables = {"t1": pd.DataFrame({"a": [1.0], "Stall": [2.0]})}
    block = oos_tuned_block({"sleeves": {"s2": "why"}, "tables": ["t1"], "columns": ["Stall"]}, ["s1", "s2"], tables)
    assert block == {"sleeves": {"s2": "why"}, "tables": ["t1"], "columns": ["Stall"]}
    assert oos_tuned_block({"sleeves": {}}, ["s1"], tables) == {"sleeves": {}, "tables": [], "columns": []}
    with pytest.raises(ValueError, match="unknown sleeves"):
        oos_tuned_block({"sleeves": {"nope": "why"}}, ["s1"], tables)
    with pytest.raises(ValueError, match="tables"):
        oos_tuned_block({"sleeves": {}, "tables": ["t9"]}, ["s1"], tables)
    with pytest.raises(ValueError, match="columns"):
        oos_tuned_block({"sleeves": {}, "tables": ["t1"], "columns": ["Nope"]}, ["s1"], tables)
    with pytest.raises(ValueError, match="keys"):
        oos_tuned_block({"s1": "a reason"}, ["s1"], tables)
    with pytest.raises(ValueError, match="reason"):
        oos_tuned_block({"sleeves": {"s1": ""}}, ["s1"], tables)


PROBE = "probe_pit_oos_tuned"
PROBE_TABLE = "probe_forensics"


class _Seen:
    inputs: PortfolioInputs | None = None
    sleeves: dict[str, Sleeve] = {}


@pytest.fixture
def probe_strategy():
    """A registered PIT strategy: two score books and an extras table, one sleeve and the table flagged oos_tuned."""

    class Probe(Strategy):
        name = PROBE
        ROLES = NB_ROLES
        BASE_ROLE = BASE
        ROLE_TARGETS = KNOWN_ROLE_TARGETS
        INPUTS = "pit_nb298"

        def __init__(self, warmup: int, purge: int):
            pass

        def build(self, inp: PortfolioInputs) -> StrategyResult:
            _Seen.inputs = inp
            sleeves = _Seen.sleeves = {}
            for role in ("raw_t1", "risk_t5"):
                rank = inp.scores[role].rank(axis=1, pct=True)
                legs = (rank > 0.8).astype(float) - (rank <= 0.2).astype(float)
                W = legs.div(legs.abs().sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0) * 2.0
                sleeves[f"probe_{role}"] = Sleeve(W, "Probe", None)
            table = pd.DataFrame({"Strategy": list(sleeves), "Stall": [0.1, 0.2]})
            tuned = {"sleeves": {"probe_risk_t5": "constants read off 2011-2024"}, "tables": [PROBE_TABLE],
                     "columns": ["Stall"]}  # fmt: skip
            return StrategyResult(sleeves, {"oos_tuned": tuned, PROBE_TABLE: table, "note": "kept"})

    try:
        yield Probe
    finally:
        Strategy._registry.pop(PROBE)


def _portfolio_doc(rr) -> dict:
    return {
        "models": {role: rr.experiments[role] for role in NB_ROLES},
        "walk_forward": {"warmup_days": 252, "purge_days": 6},
        "costs": {
            "baseline_bps": 2.0,
            "grid_bps": [0.0, 2.0, 5.0],
            "book_size": 20000000.0,
            "borrow_ann": 0.005,
            "impact_eta": 0.1,
            "financing_spread_ann": 0.005,
        },
        "strategy": {"name": PROBE, "params": {}},
    }


def _run_cli(root: Path, rr, doc: dict) -> int:
    train = root / "runs" / "train"
    train.mkdir(parents=True)
    for run in rr.runs.values():
        (train / run.name).symlink_to(run, target_is_directory=True)
    with pytest.MonkeyPatch.context() as mp:
        exp_dir = set_env(mp, root, rr.warehouse)
        mp.setenv("QAM_DATA_ROOT", str(rr.root / "data"))
        (exp_dir / "probe.yaml").write_text(yaml.safe_dump(doc, default_flow_style=False, sort_keys=False))
        return cli.main(["portfolio", "probe"])


def test_pit_strategy_run_flags_oos_tuned(probe_strategy, qam_nb_role_runs, tmp_path):
    """The Simulator reads a PIT strategy's inputs with load_inputs_pit, writes the oos_tuned column and block, the
    2-D sector table and the notebook's origin note."""
    rr = qam_nb_role_runs("nb_pf_crafted")
    assert _run_cli(tmp_path, rr, _portfolio_doc(rr)) == 0
    (run,) = (tmp_path / "runs" / "portfolio").iterdir()
    inp = _Seen.inputs
    assert inp is not None and inp.sectors_pit is not None and inp.dates.dtype == "datetime64[s]"

    lb = pd.read_parquet(run / "leaderboard.parquet")
    assert list(lb.columns[-2:]) == ["oos_selected", "oos_tuned"]
    assert set(lb.loc[lb["oos_tuned"], "Strategy"]) == {"probe_risk_t5"}
    csv = pd.read_csv(run / "leaderboard.csv")
    assert list(csv.columns[-2:]) == ["oos_selected", "oos_tuned"]
    assert set(csv.loc[csv["oos_tuned"], "Strategy"]) == {"probe_risk_t5"}

    extras = json.loads((run / "extras.json").read_text())
    assert "oos_tuned" not in extras and extras["note"] == "kept"
    ev = extras["evaluation"]
    assert ev["oos_tuned"] == {
        "sleeves": {"probe_risk_t5": "constants read off 2011-2024"},
        "tables": [PROBE_TABLE],
        "columns": ["Stall"],
    }
    assert ev["origin"] == "qam" and "notebook" in ev["origin_note"] and "v27 tables" not in ev["origin_note"]
    meta = json.loads((run / "meta.json").read_text())
    assert meta["evaluation"] == {"origin": ev["origin"], "origin_note": ev["origin_note"]}
    assert (run / "tables" / f"{PROBE_TABLE}.parquet").is_file()

    # tab08_sector_exposure from the point-in-time codes.
    sec = pd.read_parquet(run / "tables" / "tab08_sector_exposure.parquet").set_index("Strategy")
    want = pd.DataFrame(
        [pf.sector_exposure_row_pit(nm, _Seen.sleeves[nm].W, inp.sectors_pit, 252) for nm in sec.index]
    ).set_index("Strategy")
    pd.testing.assert_frame_equal(sec, want, check_exact=True)
    assert set(sec.columns) == {SECTOR12_NAMES[c] for c in np.unique(inp.sectors_pit)}


def test_unknown_inputs_leave_no_run(probe_strategy, qam_nb_role_runs, tmp_path, caplog, monkeypatch):
    rr = qam_nb_role_runs("nb_pf_crafted")
    monkeypatch.setattr(probe_strategy, "INPUTS", "nope")
    assert _run_cli(tmp_path, rr, _portfolio_doc(rr)) == 1
    assert "INPUTS" in caplog.text and "nope" in caplog.text
    assert not (tmp_path / "runs" / "portfolio").exists()


def test_every_strategy_names_known_inputs():
    from qam.portfolio.inputs import INPUT_LOADERS

    assert set(INPUT_LOADERS) == {"v27", "pit_nb298"}
    for name in Strategy.names():
        assert Strategy._get(name).INPUTS in INPUT_LOADERS, name
    assert Strategy.INPUTS == "v27"


def test_pit_dates_count_raises_without_dates(qam_nb_role_runs, monkeypatch, tmp_path):
    """A base role with no date of 20 scores is a ConfigError, as for the v27 count."""
    import polars as pl

    rr = qam_nb_role_runs("nb_pf_crafted")
    run = tmp_path / "run"
    run.mkdir()
    pl.read_parquet(rr.runs[BASE] / "predictions.parquet").head(10).write_parquet(run / "predictions.parquet")
    with pytest.raises(ConfigError, match="20"):
        bundle_date_count_pit(run, BASE)
