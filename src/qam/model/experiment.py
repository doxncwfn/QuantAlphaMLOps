"""The schema of a model experiment (model/experiments/*.yaml), read by `qam data` and `qam train`.

`data` is what `qam data` builds the tables from (P1). The sections after it configure training (P2). They are
optional in the schema, so an experiment with only `data` can build tables; `qam train` refuses an experiment
that lacks one (model/dataloader.py). Derived values (the walk-forward purge, the model's input sizes, the test
end) are not keys: they come from the targets and the data run.
"""
from __future__ import annotations

import datetime as dt
from typing import Annotated, Literal

from pydantic import AfterValidator, Field, model_validator

from qam.common.config import Strict, VariantSpec
from qam.data_processing.feature_sets.base import FeatureSet
from qam.data_processing.market_states.base import MarketState
from qam.data_processing.targets import TARGET_NAMES
from qam.model.architectures.base import Model
from qam.model.calibration.base import Calibrator
from qam.model.losses.base import Loss
from qam.model.selection.base import Selector


class PeriodSpec(Strict):
    start: dt.date  # first universe refresh (v27 start_date)
    end: dt.date  # last panel row of the period (v27 test_end)

    @model_validator(mode="after")
    def _ordered(self) -> PeriodSpec:
        if self.end < self.start:
            raise ValueError(f"period.end {self.end} is before period.start {self.start}")
        return self


class UniverseSpec(Strict):
    top_k: int = Field(ge=1)
    buffer: float = Field(ge=0)
    refresh_days: int = Field(ge=1)  # 0 would stop range() with a bare ValueError; < 0 gives no refresh at all
    dv_window: int = Field(ge=1)
    history_window: int = Field(ge=1)
    # Rows before the period start where refreshes already run, carrying their holdings into it through the buffer
    # (the "v27 fixed" notebook: 300). 0 is v27. Required: no default (PLATFORM §4).
    burn_in_rows: int = Field(ge=0)
    russell_pit: bool = False  # gate universe by silver.russell June-reconstituted PIT membership

    @model_validator(mode="after")
    def _windows(self) -> UniverseSpec:
        # Eligibility needs dv_window finite closes within history_window rows: a longer dv_window admits nobody.
        if self.dv_window > self.history_window:
            raise ValueError(
                f"universe.dv_window {self.dv_window} is longer than universe.history_window {self.history_window}"
            )
        return self


class NormalizerSpec(Strict):
    name: Literal["rankgauss", "robust", "rankgauss_mid"]


class DataSpec(Strict):
    period: PeriodSpec
    universe: UniverseSpec
    features: VariantSpec.of(FeatureSet)
    market_state: VariantSpec.of(MarketState)
    normalizer: NormalizerSpec


def _known_target(name: str) -> str:
    if name not in TARGET_NAMES:
        raise ValueError(f"unknown target {name!r}; choose one of {list(TARGET_NAMES)}")
    return name


Target = Annotated[str, AfterValidator(_known_target)]


class InputsSpec(Strict):
    lookback: int = Field(ge=1)  # rows [t - lookback, t) in each window
    max_missing: int = Field(ge=0)  # rows of a window with a NaN raw feature before the slot is masked


class SplitsSpec(Strict):
    test_start: dt.date  # the test blocks run from here to data.period.end
    n_folds: int = Field(ge=1)
    val_days: int = Field(ge=1)  # decision rows, not calendar days
    embargo: int = Field(ge=0)  # decision rows between validation and test, on top of the purge
    fold_windows: list[tuple[dt.date, dt.date]] | None = None  # optional explicit (start, end) per fold


class TrainingSpec(Strict):
    target: Target
    seed: int = Field(ge=0, lt=2**32)  # numpy's legacy seed is in [0, 2**32); seeds are seed .. seed + n_seeds - 1
    n_seeds: int = Field(ge=1)
    max_epochs: int = Field(ge=1)
    patience: int = Field(ge=1)
    lr: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    grad_clip: float = Field(gt=0)
    batch_dates: int = Field(ge=1)
    shuffle: bool
    subsample_stocks: int | None = Field(ge=1)  # null: every slot, and no random draw (v27 when >= top_k)
    time_decay_halflife: int | None = Field(ge=1)  # null: every training date weighs 1

    @model_validator(mode="after")
    def _last_seed(self) -> TrainingSpec:
        if self.seed + self.n_seeds - 1 >= 2**32:
            raise ValueError(
                f"training.seed {self.seed} + training.n_seeds {self.n_seeds} - 1 is past numpy's last seed 2**32 - 1"
            )
        return self


class EvaluationSpec(Strict):
    target: Target
    tail_q: float = Field(gt=0, le=0.5)


class ModelExperiment(Strict):
    data: DataSpec
    inputs: InputsSpec | None = None
    splits: SplitsSpec | None = None
    architecture: VariantSpec.of(Model) | None = None
    loss: VariantSpec.of(Loss) | None = None
    selection: VariantSpec.of(Selector) | None = None
    calibration: VariantSpec.of(Calibrator) | None = None
    training: TrainingSpec | None = None
    evaluation: EvaluationSpec | None = None
