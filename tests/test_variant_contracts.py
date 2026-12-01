"""Contract tests run for every registered variant. Empty in P0; P1–P3 variants join automatically."""
import inspect

import pytest
from torch import nn

from qam.common.errors import ConfigError
from qam.common.types import ModelInputs
from qam.common.variant import Variant
from qam.data_processing.feature_sets.base import FeatureSet
from qam.data_processing.market_states.base import MarketState
from qam.model.architectures.base import Model
from qam.model.calibration.base import Calibrator
from qam.model.losses.base import Loss
from qam.model.selection.base import Selector
from qam.portfolio.strategies.base import KNOWN_ROLE_TARGETS, Strategy, check_roles

FAMILIES = (FeatureSet, MarketState, Model, Loss, Selector, Calibrator, Strategy)
VARIANTS = [(fam, name) for fam in FAMILIES for name in fam.names()]


def test_family_bases_registered():
    for fam in FAMILIES:
        assert Variant in fam.__bases__, fam
    assert len({id(fam._registry) for fam in FAMILIES}) == len(FAMILIES)


ABSTRACT = {
    FeatureSet: {"build"},
    MarketState: {"build", "dims"},
    Model: {"score"},
    Loss: {"__call__"},
    Selector: {"__call__"},
    Calibrator: {"__call__"},
    Strategy: {"build"},
}
IDS = [f"{f.__name__}:{n}" for f, n in VARIANTS]


def test_family_methods_are_abstract():
    for fam, methods in ABSTRACT.items():
        assert fam.__abstractmethods__ == methods, fam


@pytest.mark.parametrize("family,name", VARIANTS, ids=IDS)
def test_one_variant_per_file_named_like_it(family, name):
    cls = family._get(name)
    assert cls.__module__.rsplit(".", 1)[1] == name


@pytest.mark.parametrize("family,name", VARIANTS, ids=IDS)
def test_variant_implements_every_family_method(family, name):
    assert not inspect.isabstract(family._get(name))


def test_model_gets_inputs_at_run_time_and_params_from_yaml():
    class Probe(Model):
        name = "probe_model"

        def __init__(self, inputs: ModelInputs, hidden: int):
            super().__init__(inputs)
            self.hidden = hidden

        def score(self, batch):
            raise AssertionError("not called")

    try:
        Model.check("probe_model", {"hidden": 8})
        with pytest.raises(ConfigError, match="d_modle"):
            Model.check("probe_model", {"hidden": 8, "d_modle": 8})
        model = Model.load("probe_model", {"hidden": 8}, inputs=ModelInputs(3, 2, 5))
        assert isinstance(model, nn.Module) and model.hidden == 8 and model.inputs.n_features == 3
    finally:
        Model._registry.pop("probe_model")


def test_model_without_score_cannot_be_built():
    class NoScore(Model):
        pass

    with pytest.raises(TypeError, match="abstract"):
        NoScore(ModelInputs(3, 2, 5))


FEATURE_SET_CONSTANTS = ("WARMUP_CALENDAR_DAYS", "NAMES", "MIN_PANEL_ROWS")


def test_feature_set_family_declares_its_constants():
    assert set(FEATURE_SET_CONSTANTS) <= set(FeatureSet.__annotations__)
    assert "REQUIRES" in MarketState.__annotations__


@pytest.mark.parametrize("name", FeatureSet.names())
def test_feature_set_declares_constants(name):
    cls = FeatureSet._get(name)
    for attr in FEATURE_SET_CONSTANTS:
        assert attr in vars(cls), f"{name} does not declare {attr}"
    assert isinstance(cls.WARMUP_CALENDAR_DAYS, int) and cls.WARMUP_CALENDAR_DAYS >= 0
    assert isinstance(cls.MIN_PANEL_ROWS, int) and cls.MIN_PANEL_ROWS >= 1
    assert isinstance(cls.NAMES, tuple) and cls.NAMES and all(isinstance(n, str) for n in cls.NAMES)
    assert len(set(cls.NAMES)) == len(cls.NAMES)


@pytest.mark.parametrize("name", MarketState.names())
def test_market_state_requires_known_features(name):
    cls = MarketState._get(name)
    assert "REQUIRES" in vars(cls), f"{name} does not declare REQUIRES"
    assert isinstance(cls.REQUIRES, tuple) and all(isinstance(n, str) for n in cls.REQUIRES)
    known = {n for fs in FeatureSet.names() for n in FeatureSet._get(fs).NAMES}
    assert set(cls.REQUIRES) <= known, set(cls.REQUIRES) - known


@pytest.mark.parametrize("name", Strategy.names())
def test_strategy_declares_its_roles(name):
    # Class-level constants are checked here; a strategy whose roles come from its params sets them in __init__,
    # and the Simulator checks the loaded instance with the same check_roles.
    cls = Strategy._get(name)
    if "ROLES" in vars(cls) or "BASE_ROLE" in vars(cls):
        check_roles(cls)


def test_strategy_roles_may_be_set_on_the_instance():
    class Probe(Strategy):
        name = "probe_strategy"

        def __init__(self, warmup: int, purge: int, roles: list[str]):
            self.ROLES = tuple(roles)
            self.BASE_ROLE = roles[0]
            self.ROLE_TARGETS = {r: KNOWN_ROLE_TARGETS[r] for r in roles if r in KNOWN_ROLE_TARGETS}

        def build(self, inp):
            raise AssertionError("not called")

    try:
        Strategy.check("probe_strategy", {"roles": ["risk_t1", "mine"]})
        probe = Strategy.load("probe_strategy", {"roles": ["risk_t1", "mine"]}, warmup=252, purge=6)
        check_roles(probe)
        assert probe.ROLES == ("risk_t1", "mine") and dict(probe.ROLE_TARGETS) == {"risk_t1": "risk_1d"}
        probe.BASE_ROLE = "raw_t1"
        with pytest.raises(ConfigError, match="BASE_ROLE"):
            check_roles(probe)
        probe.BASE_ROLE, probe.ROLE_TARGETS = "risk_t1", {"raw_t1": "raw_1d"}
        with pytest.raises(ConfigError, match="ROLE_TARGETS"):
            check_roles(probe)
        probe.ROLE_TARGETS, probe.ROLES = {}, ("risk_t1", "risk_t1")
        with pytest.raises(ConfigError, match="ROLES"):
            check_roles(probe)
    finally:
        Strategy._registry.pop("probe_strategy")


def test_strategy_folder_shared_modules_register_nothing():
    """discover imports every module of the strategies folder; the shared ones (base, recipes, pit_recipes) import
    cleanly and register no variant, so every other module is exactly one strategy."""
    import pkgutil
    import sys

    import qam.portfolio.strategies as pkg

    modules = {m.name for m in pkgutil.iter_modules(pkg.__path__)}
    assert {"base", "recipes", "v27_suite", "cost_resilient"} <= modules
    assert all(f"{pkg.__name__}.{m}" in sys.modules for m in modules)
    registered = {cls.__module__.rsplit(".", 1)[1] for cls in Strategy._registry.values()}
    assert registered == modules - {"base", "recipes", "pit_recipes"}
