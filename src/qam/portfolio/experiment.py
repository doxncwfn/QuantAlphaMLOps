"""The schema of a portfolio experiment (portfolio/experiments/*.yaml), read by `qam portfolio`.

- `models`: role -> the train experiment whose latest finished run gives the role's predictions, or
  `{run_id: <train run id>}`; exactly the strategy's roles (plan Q3).
- `walk_forward`: the warmup and purge rows every walk-forward recipe uses; the strategy's run-time args.
- `costs`: the simulator's costs (the baseline bps every sleeve is charged, the cost grid the tables sweep, the book
  size, borrow and impact) and the financing spread, which the shared simulator hard-codes at v27's 0.005.
- `strategy`: `{name, params}` of a Strategy variant; the params are checked by building the strategy once here, so a
  bad value fails at load, not after the inputs are read.

Frozen recipes (plan Q9): v27_suite and cost_resilient copy v27 where it hard-codes a value and ignores its YAML. A
strategy lists those values in `Strategy.FROZEN`; any other value is rejected, naming the key and the frozen value,
because the run would claim v27's recipe while charging something else. An error on the recipe's params (one it does
not take, or one missing) says what the recipe freezes; an error on a value the experiment may set (v27_suite's
overlay or hold_days) does not.

`costs.grid_bps` must give each cost its own column in the cost tables (`performance.check_cost_grid`, labelled as the
strategy's evaluation labels them).
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import Field, model_validator

from qam.common.config import Strict, VariantSpec
from qam.common.errors import ConfigError
from qam.portfolio.performance import check_cost_grid
from qam.portfolio.simulator import FINANCING_SPREAD_ANN
from qam.portfolio.strategies.base import Strategy, check_roles


class RunRef(Strict):
    run_id: str = Field(min_length=1)


class WalkForwardSpec(Strict):
    warmup_days: int = Field(ge=1)  # rows of the bundle calendar before the first walk-forward fit; OOS starts here
    purge_days: int = Field(ge=0)  # rows between a fit's last history row and the decision row


class CostsSpec(Strict):
    baseline_bps: float = Field(ge=0)  # every sleeve's PnL, leaderboard and tables
    grid_bps: tuple[float, ...] = Field(min_length=1)  # the cost-sensitivity sweep
    book_size: float = Field(gt=0)  # dollars: impact participation and the ADV limits
    borrow_ann: float = Field(ge=0)  # annual borrow rate on the short leg
    impact_eta: float = Field(ge=0)  # square-root impact coefficient
    financing_spread_ann: float = Field(ge=0)  # over rf on the long leg above 1; the simulator's is v27's 0.005

    @model_validator(mode="after")
    def _grid(self) -> CostsSpec:
        if any(b < 0 for b in self.grid_bps):
            raise ValueError(f"costs.grid_bps must be >= 0, got {list(self.grid_bps)}")
        return self


class PortfolioExperiment(Strict):
    models: dict[str, str | RunRef]
    walk_forward: WalkForwardSpec
    costs: CostsSpec
    strategy: VariantSpec

    def role_models(self) -> dict[str, str | dict[str, str]]:
        """`models` as `inputs.load_inputs` takes it: an experiment name or {run_id: <id>} per role."""
        return {role: v if isinstance(v, str) else {"run_id": v.run_id} for role, v in self.models.items()}

    def load_strategy(self) -> Strategy:
        """The strategy built with its params and the walk-forward rows; its roles checked (`check_roles`)."""
        wf = self.walk_forward
        strategy = Strategy.load(self.strategy.name, self.strategy.params, warmup=wf.warmup_days, purge=wf.purge_days)
        check_roles(strategy)
        return strategy

    @model_validator(mode="after")
    def _strategy(self) -> PortfolioExperiment:
        name = self.strategy.name
        klass = Strategy._get(name)  # a ConfigError naming the strategies when unknown
        frozen = dict(klass.FROZEN)
        note = ""
        if frozen:
            extra_note = f"; {klass.FROZEN_NOTE}" if klass.FROZEN_NOTE else ""
            note = f"; {name} is a frozen v27 recipe (plan Q9): {_listed(frozen)}{extra_note}"
        try:
            Strategy.check(name, self.strategy.params)  # the params it takes: what a frozen recipe fixes
        except ConfigError as err:
            raise ValueError(f"{err}{note}") from None
        try:
            strategy = self.load_strategy()  # the values of its params: the experiment's to set
        except ConfigError as err:
            raise ValueError(str(err)) from None
        roles = strategy.ROLES
        missing, extra = [r for r in roles if r not in self.models], [r for r in self.models if r not in roles]
        if missing or extra:
            raise ValueError(
                f"models must name exactly the roles of {name} {list(roles)}: missing {missing}, extra {extra}"
            )
        # The shared simulator charges v27's spread whatever the strategy (simulator.FINANCING_SPREAD_ANN).
        spread = {"costs.financing_spread_ann": FINANCING_SPREAD_ANN}
        _check_frozen("every strategy (the simulator hard-codes it)", spread, self)
        _check_frozen(f"{name} is a frozen v27 recipe (plan Q9) and", frozen, self)
        check_cost_grid(self.costs.grid_bps, v27_labels=klass.V27_EVALUATION)
        return self


def _listed(frozen: Mapping[str, Any]) -> str:
    return ", ".join(f"{k} {_shown(v)}" for k, v in frozen.items())


def _shown(value: Any) -> Any:
    return list(value) if isinstance(value, tuple) else value


def _check_frozen(who: str, frozen: Mapping[str, Any], exp: PortfolioExperiment) -> None:
    for key, want in frozen.items():
        node: Any = exp
        for part in key.split("."):
            node = getattr(node, part)
        same = tuple(map(float, node)) == tuple(map(float, want)) if isinstance(want, tuple) else float(node) == want
        if not same:
            raise ValueError(
                f"{key} must be {_shown(want)}: {who} runs only at this frozen value, got {_shown(node)}"
            )
