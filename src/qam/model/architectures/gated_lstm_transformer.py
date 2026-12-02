"""Market-gated temporal LSTM + cross-sectional Transformer (v27's HybridLstmTfm with its MASTER feature gate).

Verbatim port of v27 `models/{hybrid_lstm_tfm,master_gate,temporal_encoder,cross_sectional_tfm}.py`: the same
submodule classes, attribute names and construction order, so the state_dict keys and order equal v27's (46 tensors
with 2 LSTM and 2 transformer layers) and the default inits after the same seed are bit-equal (notes-p2 §1 RNG row 2).
Only the outer class and its `score` / `feature_weights` adapters are new.

- Gate: alpha = F * softmax(Linear(M -> F)(market row t) / gate_temp), applied to every slot and window row.
- Temporal: Linear + GELU embedding, LSTM over each slot's window (padding slots too, as zeros), then attention
  pooling against the last step.
- Cross-sectional: Transformer encoder over the slots of each date (pre-norm; one layer deep-copied tfm_layers
  times, so all layers start identical, T19), then an MLP head on [token, context].

Under ``no_grad`` in eval mode PyTorch takes the transformer fast path, about 1e-7 off the slow path (T16); v27 runs
val and test that way, so callers must too.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from qam.common.types import Batch, ModelInputs
from qam.model.architectures.base import Model


class MarketFeatureGate(nn.Module):
    """Map macro market context mkt -> cross-feature importance multipliers alpha_t."""

    def __init__(self, m_dim: int, n_features: int, gate_temp: float = 5.0) -> None:
        super().__init__()
        self.n_features = n_features
        self.gate_temp = gate_temp
        self.proj = nn.Linear(m_dim, n_features)

    def forward(self, mkt: torch.Tensor) -> torch.Tensor:
        return self.n_features * torch.softmax(self.proj(mkt) / self.gate_temp, dim=-1)


class TemporalLstmAttention(nn.Module):
    """Encode per-stock lookback sequence (B, K, L, F) into stock tokens (B, K, hidden)."""

    def __init__(
        self,
        n_features: int,
        hidden: int = 64,
        lstm_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(n_features, hidden), nn.GELU())
        self.lstm = nn.LSTM(
            hidden,
            hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.pool_proj = nn.Linear(2 * hidden, hidden)
        self.pool_ln = nn.LayerNorm(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b_size, k_size, l_size, _ = x.shape
        h_all, _ = self.lstm(self.embed(x).reshape(b_size * k_size, l_size, -1))
        last = h_all[:, -1, :]
        att = torch.softmax(
            (h_all * last[:, None, :]).sum(-1) / math.sqrt(h_all.shape[-1]), dim=1
        )
        pooled = (att[:, :, None] * h_all).sum(1)
        return self.pool_ln(self.pool_proj(torch.cat([last, pooled], dim=-1))).reshape(
            b_size, k_size, -1
        )


class CrossSectionalTransformerHead(nn.Module):
    """Contextualize active stock tokens within each date and project to cross-sectional alpha scores."""

    def __init__(
        self,
        hidden: int = 64,
        heads: int = 4,
        tfm_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            hidden,
            heads,
            dim_feedforward=hidden * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.tfm = nn.TransformerEncoder(
            layer, num_layers=tfm_layers, enable_nested_tensor=False
        )
        self.out_ln = nn.LayerNorm(hidden)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        pad = ~mask
        # An all-padding date would mask every attention key (NaN); v27 un-pads its slot 0 instead (T20).
        empty = pad.all(dim=1)
        if empty.any():
            pad = pad.clone()
            pad[empty, 0] = False
        z = self.out_ln(self.tfm(tokens, src_key_padding_mask=pad))
        return (
            self.head(torch.cat([tokens, z], dim=-1))
            .squeeze(-1)
            .masked_fill(~mask, 0.0)
        )


class GatedLstmTransformer(Model):
    name = "gated_lstm_transformer"

    def __init__(
        self,
        inputs: ModelInputs,
        hidden: int,
        lstm_layers: int,
        tfm_layers: int,
        heads: int,
        dropout: float,
        gate_temp: float,
    ):
        super().__init__(inputs)
        # parity: construction order gate -> temporal -> cs_head is the RNG order of the default inits and the
        # state_dict order (v27 HybridLstmTfm.__init__).
        self.gate = MarketFeatureGate(inputs.market_dims, inputs.n_features, gate_temp=gate_temp)
        self.temporal = TemporalLstmAttention(
            inputs.n_features,
            hidden=hidden,
            lstm_layers=lstm_layers,
            dropout=dropout,
        )
        self.cs_head = CrossSectionalTransformerHead(
            hidden=hidden,
            heads=heads,
            tfm_layers=tfm_layers,
            dropout=dropout,
        )

    def score(self, batch: Batch) -> Tensor:
        alpha = self.gate(batch.market)
        tokens = self.temporal(batch.x * alpha[:, None, None, :])
        return self.cs_head(tokens, batch.mask)

    def feature_weights(self, batch: Batch) -> Tensor:
        """The gate alpha [B, F]. The gate has no dropout, so this equals the alpha `score` applied, bit for bit."""
        return self.gate(batch.market)
