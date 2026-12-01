from pathlib import Path

import pytest

from tests.fixtures.synth_warehouse import build_synth_warehouse


def pytest_configure(config):
    # Labels the one full CLI chain (plan Q12); it runs with the rest of the suite unless deselected (-m "not slow").
    config.addinivalue_line(
        "markers",
        "slow: runs of minutes: the full data -> train x3 -> portfolio chain through the CLI, the long notebook oracle",
    )


@pytest.fixture(scope="session")
def synth_warehouse(tmp_path_factory) -> Path:
    return build_synth_warehouse(tmp_path_factory.mktemp("wh") / "synth.duckdb")


@pytest.fixture(scope="session")
def synth_warehouse_wide(tmp_path_factory) -> Path:
    # More than 100 active ids, so RankGauss sees cross-sections large enough for v27's unstable tie order.
    return build_synth_warehouse(tmp_path_factory.mktemp("wh_wide") / "synth.duckdb", n_stocks=150)


@pytest.fixture(scope="session")
def oracle_trace(request, tmp_path_factory):
    """oracle_trace(config_id) -> out/dataset_trace dir of a v27 run (ids in parity.TRACE_CONFIGS).

    Each config runs once per session; its warehouse fixture is built only when a test asks for it.
    """
    from tests.oracle.parity import TRACE_CONFIGS, trace_overrides
    from tests.oracle.runner import run_oracle

    cache: dict[str, Path] = {}

    def get(config_id: str) -> Path:
        if config_id not in cache:
            warehouse = request.getfixturevalue(TRACE_CONFIGS[config_id].warehouse)
            cache[config_id] = run_oracle(
                "dataset_trace",
                warehouse=warehouse,
                workdir=tmp_path_factory.mktemp(f"trace_{config_id}"),
                overrides=trace_overrides(config_id),
            )
        return cache[config_id]

    return get


@pytest.fixture(scope="session")
def oracle_train(request, tmp_path_factory):
    """oracle_train(config_id) -> out/train dir of a v27 training run (ids in parity.TRAIN_CONFIGS).

    Each config runs once per session (train_wide takes about a minute), pinned to parity.PARITY_THREADS.
    """
    from tests.oracle.parity import TRAIN_CONFIGS, run_train

    cache: dict[str, Path] = {}

    def get(config_id: str) -> Path:
        if config_id not in cache:
            cache[config_id] = run_train(
                config_id,
                warehouse=request.getfixturevalue(TRAIN_CONFIGS[config_id].warehouse),
                workdir=tmp_path_factory.mktemp(config_id),
            )
        return cache[config_id]

    return get


@pytest.fixture(scope="session")
def qam_trained(request, tmp_path_factory):
    """qam_trained(config_id) -> tests.qam_model_env.Trained: `qam data` and Trainer.fit for an oracle train config.

    Each config trains once per session (test_trainer checks the training, test_predictor predicts from it).
    The caller pins torch threads around it (fit leaves PARITY_THREADS set).
    The Trained objects are shared by every test of the session: treat them as read-only (copy before changing
    a run dir, a loader or a doc).
    """
    from tests.oracle.parity import TRAIN_CONFIGS
    from tests.qam_model_env import fit_run

    cache: dict = {}

    def get(config_id: str):
        if config_id not in cache:
            warehouse = request.getfixturevalue(TRAIN_CONFIGS[config_id].warehouse)
            cache[config_id] = fit_run(config_id, tmp_path_factory.mktemp(f"fit_{config_id}"), warehouse)
        return cache[config_id]

    return get


@pytest.fixture(scope="session")
def oracle_portfolio(request, tmp_path_factory, oracle_train):
    """oracle_portfolio(config_id) -> parity.PortfolioOracle: v27's portfolio and cost-resilient stages for a
    parity.PORTFOLIO_CONFIGS id (portfolio_wide: three oracle trainings, about 2 minutes on a cold session;
    portfolio_crafted: the dataset stage and crafted predictions). Each config runs once per session."""
    from tests.oracle.parity import PORTFOLIO_CONFIGS, build_portfolio_oracle

    cache: dict = {}

    def get(config_id: str):
        if config_id not in cache:
            cfg = PORTFOLIO_CONFIGS[config_id]
            train_outs = None
            if cfg.roles is not None:
                train_outs = {role: oracle_train(train_id) for role, train_id in cfg.roles.items()}
            cache[config_id] = build_portfolio_oracle(
                config_id,
                warehouse=request.getfixturevalue(cfg.warehouse),
                workdir=tmp_path_factory.mktemp(config_id),
                train_outs=train_outs,
            )
        return cache[config_id]

    return get


@pytest.fixture(scope="session")
def qam_role_runs(request, tmp_path_factory, oracle_portfolio):
    """qam_role_runs(config_id) -> tests.qam_model_env.RoleRuns: a real `qam data` run on the config's warehouse
    and one fabricated `runs/train/<id>/` per role carrying the oracle's predictions (P3 stage parity, plan Q12).

    Call `.env(monkeypatch)` before reading them (latest_done reads QAM_RUNS_ROOT). Shared by the session: read only.
    """
    from tests.oracle.parity import PORTFOLIO_CONFIGS, PORTFOLIO_ROLES, TRAIN_CONFIGS
    from tests.qam_model_env import fabricate_role_runs

    cache: dict = {}

    def get(config_id: str):
        if config_id not in cache:
            cfg = PORTFOLIO_CONFIGS[config_id]
            qh = oracle_portfolio(config_id).qh
            n_seeds = {r: TRAIN_CONFIGS[t].n_seeds for r, t in cfg.roles.items()} if cfg.roles else None
            cache[config_id] = fabricate_role_runs(
                tmp_path_factory.mktemp(f"roles_{config_id}"),
                request.getfixturevalue(cfg.warehouse),
                dict(cfg.overrides),
                {role: qh / f"predictions_{role}.parquet" for role in PORTFOLIO_ROLES},
                prefix=config_id,
                n_seeds=n_seeds,
            )
        return cache[config_id]

    return get


# --- the "v27 fixed" notebook oracle (tests/oracle/nb298.py; notes-p5 §8.3) ------------------------------------------


@pytest.fixture(scope="session")
def synth_warehouse_nb298(tmp_path_factory) -> Path:
    """synth_warehouse_wide plus the notebook's opt-in cases: a low-vol id and the SIC-history cases."""
    from tests.oracle.nb298 import NB298_WAREHOUSE

    return build_synth_warehouse(tmp_path_factory.mktemp("wh_nb298") / "synth.duckdb", **NB298_WAREHOUSE)


@pytest.fixture(scope="session")
def synth_warehouse_long(tmp_path_factory) -> Path:
    from tests.oracle.nb298 import LONG_WAREHOUSE

    return build_synth_warehouse(tmp_path_factory.mktemp("wh_long") / "synth.duckdb", **LONG_WAREHOUSE)


def _nb_data(request, tmp_path_factory, setup_id: str) -> Path:
    from tests.oracle.nb298 import NB_SETUPS, run_nb_data

    warehouse = request.getfixturevalue(NB_SETUPS[setup_id].warehouse)
    return run_nb_data(setup_id, warehouse, tmp_path_factory.mktemp(setup_id))


@pytest.fixture(scope="session")
def nb_aligned(request, tmp_path_factory) -> Path:
    """out/nb_data of the notebook on the aligned setup (START 2016-07-01: first_idx 390, burn-in from row 90)."""
    return _nb_data(request, tmp_path_factory, "nb_aligned")


@pytest.fixture(scope="session")
def nb_unaligned(request, tmp_path_factory) -> Path:
    """out/nb_data of the notebook with START 2015-11-02 (pit_start_idx = Y_WIN + 1)."""
    return _nb_data(request, tmp_path_factory, "nb_unaligned")


@pytest.fixture(scope="session")
def nb_pf_crafted(request, tmp_path_factory):
    """tests.oracle.nb298.NbPortfolio: cells 14-24 on the nb_aligned data and crafted predictions (about 30 s)."""
    from tests.oracle.nb298 import NB_SETUPS, build_nb_portfolio, setup_case_ids

    setup = NB_SETUPS["nb_pf_crafted"]
    return build_nb_portfolio(
        "nb_pf_crafted",
        request.getfixturevalue(setup.warehouse),
        tmp_path_factory.mktemp("nb_pf_crafted"),
        low_vol_id=setup_case_ids("nb_pf_crafted")["low_vol"],
    )


@pytest.fixture(scope="session")
def nb_pf_long(request, tmp_path_factory):
    """tests.oracle.nb298.NbPortfolio on 15 synthetic years (every era and fold populated; about 2 minutes)."""
    from tests.oracle.nb298 import NB_SETUPS, build_nb_portfolio

    return build_nb_portfolio(
        "nb_pf_long", request.getfixturevalue(NB_SETUPS["nb_pf_long"].warehouse), tmp_path_factory.mktemp("nb_pf_long")
    )


@pytest.fixture(scope="session")
def nb_train3(request, tmp_path_factory) -> Path:
    """out/nb_train of the notebook's run_experiment for the three roles on nb_aligned data (minutes; P5 Task 6)."""
    from tests.oracle.nb298 import NB_SETUPS, NB_TRAIN3_SEEDS, run_nb_train

    return run_nb_train(
        "nb_train3",
        request.getfixturevalue(NB_SETUPS["nb_train3"].warehouse),
        tmp_path_factory.mktemp("nb_train3"),
        NB_TRAIN3_SEEDS,
    )


@pytest.fixture(scope="session")
def qam_nb_role_runs(request, tmp_path_factory):
    """qam_nb_role_runs(setup_id) -> tests.qam_model_env.RoleRuns for "nb_pf_crafted" or "nb_pf_long": per role, a
    real `qam data v27pit_<role>` with the setup's overrides on the setup's warehouse and a fabricated train run
    carrying the predictions the notebook's portfolio stage read (NbPortfolio.preds, converted to qam's schema).

    Call `.env(monkeypatch)` before reading them. Shared by the session: read only."""
    from tests.oracle.nb298 import NB_ROLES, NB_SETUPS
    from tests.qam_model_env import fabricate_nb_role_runs, nb_predictions_as_qam

    cache: dict = {}

    def get(setup_id: str):
        if setup_id not in cache:
            nb = request.getfixturevalue(setup_id)
            root = tmp_path_factory.mktemp(f"nb_roles_{setup_id}")
            preds = {}
            for role in NB_ROLES:
                src = nb.preds / f"predictions_{role}.parquet"
                preds[role] = nb_predictions_as_qam(src, root / "preds" / f"{role}.parquet")
            setup = NB_SETUPS[setup_id]
            cache[setup_id] = fabricate_nb_role_runs(
                root, request.getfixturevalue(setup.warehouse), dict(setup.overrides), preds, prefix=setup_id
            )
        return cache[setup_id]

    return get
