"""Model architectures. One file per architecture."""
from __future__ import annotations

from abc import abstractmethod

from torch import Tensor, nn

from qam.common.types import Batch, ModelInputs
from qam.common.variant import Variant


class Model(nn.Module, Variant):
    RUNTIME_ARGS = ("inputs",)

    def __init__(self, inputs: ModelInputs):
        """Concrete models list their own params and call ``super().__init__(inputs)``."""
        super().__init__()
        self.inputs = inputs

    @abstractmethod
    def score(self, batch: Batch) -> Tensor:
        """Scores [B, K] for the K stock slots of each of the B dates."""

    def forward(self, batch: Batch) -> Tensor:
        # Padding slots never carry a score, whatever the architecture does.
        return self.score(batch).masked_fill(~batch.mask, 0.0)

    def feature_weights(self, batch: Batch) -> Tensor | None:
        """Per-date feature weights [B, F] the model applies, for explainability; None when it has none.

        Must not draw random numbers or change state: the predictor calls it next to ``forward``.
        """
        return None
