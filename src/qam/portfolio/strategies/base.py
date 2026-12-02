"""Trading strategies. One file per strategy; everything specific to it lives in that file."""
from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, ClassVar

from qam.common.errors import ConfigError
from qam.common.types import PortfolioInputs, StrategyResult
from qam.common.variant import Variant

# The training target of each role name the strategies share (plan Q3): v27's three experiments.
KNOWN_ROLE_TARGETS: Mapping[str, str] = MappingProxyType(
    {"raw_t1": "raw_1d", "risk_t1": "risk_1d", "risk_t5": "risk_5d"}
)


class Strategy(Variant):
    """A strategy turns the aligned panel of its model roles into sleeves (plan Q4, Q6).

    Role constants, read before any work:
    - `ROLES`: the model roles it needs, by name (the experiment's `models` must name exactly these);
    - `BASE_ROLE`: the role whose predictions give the dates, ids, folds and returns;
    - `ROLE_TARGETS`: role -> the training target its train run must have used (`load_inputs` rejects a run trained
      on another, which catches swapped roles); a role left out is not checked.

    They are class constants when fixed, or set on the instance in `__init__` when they come from the strategy's
    params; either way the Simulator reads them from the loaded instance and checks them with `check_roles`.
    `warmup` and `purge` (rows) are the experiment's `walk_forward` values, given at run time.

    `INPUTS`: which panel the Simulator reads for it (`inputs.INPUT_LOADERS`): "v27" (`load_inputs`, v27's
    V7DataBundle) or "pit_nb298" (`load_inputs_pit`, the "v27 fixed" notebook's point-in-time panel).

    How the Simulator evaluates the sleeves (v27's evaluate_and_export_tables, performance.evaluate_sleeves):
    - `CANDIDATE_GROUPS`: the groups of the strategy's individual sleeves (v27's `Individual_v7`). The best of them by
      OOS net Sharpe is the leaderboard's IR_vs_BestInd reference, their rows come before the benchmark's, and the
      other sleeves are the ensembles the tables pick their top names from. Empty: every sleeve is an ensemble and
      the reference is the best of them all.
    - `EVAL_REFERENCE`: the sleeve the significance table tests the top names against (v27's `A1_EW_All24`); None
      writes no significance table.
    - `V27_EVALUATION`: True only where this evaluation is v27's own (v27_suite: v27 ran evaluate_and_export_tables on
      exactly these sleeves, and the parity tests compare it). Otherwise the leaderboard and tab08 files are qam's
      evaluation with no v27 counterpart, and the run says so (`origin: qam` in meta.json and extras.json).
    - `FROZEN`: experiment values a frozen v27 recipe runs at only (plan Q9), dotted key -> value; the experiment
      check rejects any other value. `FROZEN_NOTE` adds what else the recipe fixes, to the errors of its experiment.
    """

    ROLES: tuple[str, ...]
    BASE_ROLE: str
    ROLE_TARGETS: Mapping[str, str] = MappingProxyType({})
    RUNTIME_ARGS: ClassVar[tuple[str, ...]] = ("warmup", "purge")
    INPUTS: ClassVar[str] = "v27"
    CANDIDATE_GROUPS: ClassVar[tuple[str, ...]] = ()
    EVAL_REFERENCE: ClassVar[str | None] = None
    V27_EVALUATION: ClassVar[bool] = False
    FROZEN: ClassVar[Mapping[str, Any]] = MappingProxyType({})
    FROZEN_NOTE: ClassVar[str] = ""

    @abstractmethod
    def build(self, inp: PortfolioInputs) -> StrategyResult:
        """The sleeves {name: Sleeve(W [dates x security_id], group, schedule | None)}, each W[t] decided on data up
        to t - 1, and the strategy's extras. `inp.simulate` is set: strategies may allocate on simulated PnL."""


def check_roles(strategy: Strategy | type[Strategy]) -> None:
    """ConfigError unless ROLES is a non-empty tuple of distinct names, BASE_ROLE one of them and ROLE_TARGETS keyed
    by them only. Takes the class (class constants) or the loaded instance (values set from params)."""
    label = getattr(strategy, "name", type(strategy).__name__)
    roles = getattr(strategy, "ROLES", None)
    if not isinstance(roles, tuple) or not roles or len(set(roles)) != len(roles):
        raise ConfigError(f"strategy {label}: ROLES must be a non-empty tuple of distinct role names, got {roles!r}")
    base = getattr(strategy, "BASE_ROLE", None)
    if base not in roles:
        raise ConfigError(f"strategy {label}: BASE_ROLE {base!r} is not one of its ROLES {list(roles)}")
    if extra := sorted(set(strategy.ROLE_TARGETS) - set(roles)):
        raise ConfigError(f"strategy {label}: ROLE_TARGETS names roles {extra} that are not in its ROLES")
