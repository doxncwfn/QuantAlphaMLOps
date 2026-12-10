"""v28 Dual-Branch Cross-Sectional Peer-Graph Transformer (HybridLstmPeerGraph).

- Gate: alpha = F * softmax(Linear(M -> F)(market row t) / gate_temp), applied to every slot and window row.
- Temporal: Linear + GELU embedding, LSTM over each slot's window, then attention pooling against the last step.
- Branch A: Explicit global cross-sectional demeaning & standardization (z_global).
- Branch B: Sparse Sink-Free QK-Norm Peer-Graph Transformer (z_peer) over causal lag-1 peer mask.
- Fusion head: MLP over [tokens, z_global, z_peer].
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as TF
from torch import Tensor, nn

from qam.common.types import Batch, ModelInputs
from qam.model.architectures.base import Model


def build_causal_peer_mask(
    ret_hist: Tensor,
    sectors: Tensor,
    mask: Tensor,
    k_corr: int = 20,
    k_sec: int = 15,
) -> Tensor:
    """Strictly causal lag-1 peer graph mask [B, K, K] (True = allowed peer edge).

    Uses only the lookback return window [t-L, t-1] and point-in-time sectors[t].
    Union of top-k_corr market peers, top-k_sec same-sector peers, and self-loop.
    """
    b_size, k_size, _ = ret_hist.shape
    device = ret_hist.device
    with torch.no_grad():
        r = ret_hist.float()
        r = r - r.mean(dim=-1, keepdim=True)
        r = TF.normalize(r, dim=-1, eps=1e-6)
        corr = torch.bmm(r, r.transpose(1, 2))  # [B, K, K]

        valid_key = mask[:, None, :]  # [B, 1, K]
        eye = torch.eye(k_size, device=device, dtype=torch.bool).unsqueeze(0)

        c_mkt = corr.masked_fill(~valid_key | eye, -2.0)
        kc = min(int(k_corr), max(k_size - 1, 1))
        _, idx_mkt = torch.topk(c_mkt, k=kc, dim=-1)
        peer_mask = torch.zeros((b_size, k_size, k_size), device=device, dtype=torch.bool)
        peer_mask.scatter_(2, idx_mkt, True)

        same_sec = (
            (sectors[:, :, None] == sectors[:, None, :])
            & (sectors[:, :, None] >= 0)
            & valid_key
            & (~eye)
        )
        if k_sec > 0 and same_sec.any():
            c_sec = corr.masked_fill(~same_sec, -2.0)
            ks = min(int(k_sec), max(k_size - 1, 1))
            val_sec, idx_sec = torch.topk(c_sec, k=ks, dim=-1)
            sec_mask = torch.zeros_like(peer_mask)
            sec_mask.scatter_(2, idx_sec, val_sec > -1.5)
            peer_mask = peer_mask | sec_mask

        peer_mask = (peer_mask | eye) & valid_key
        empty_row = ~peer_mask.any(dim=-1)
        if empty_row.any():
            peer_mask = peer_mask.clone()
            peer_mask[empty_row, 0] = True
        return peer_mask


class SinkFreePeerAttention(nn.Module):
    """Multi-head sparse peer attention with QK-Norm and a learnable zero-key sink token."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        dropout: float = 0.2,
        qk_logit_scale_init: float = 6.0,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.log_scale = nn.Parameter(
            torch.full((1, num_heads, 1, 1), math.log(qk_logit_scale_init))
        )
        self.sink_logit = nn.Parameter(torch.zeros(1, num_heads, 1, 1))

    def forward(self, h: Tensor, peer_mask: Tensor) -> tuple[Tensor, Tensor]:
        b_size, k_size, d_model = h.shape
        n_heads, d_head = self.num_heads, self.head_dim
        q = self.q_proj(h).view(b_size, k_size, n_heads, d_head).permute(0, 2, 1, 3)
        k = self.k_proj(h).view(b_size, k_size, n_heads, d_head).permute(0, 2, 1, 3)
        v = self.v_proj(h).view(b_size, k_size, n_heads, d_head).permute(0, 2, 1, 3)

        q = TF.normalize(q.float(), dim=-1, eps=1e-6)
        k = TF.normalize(k.float(), dim=-1, eps=1e-6)
        scale = self.log_scale.float().exp().clamp(1.0, 20.0)
        logits = torch.einsum("bhid,bhjd->bhij", q, k) * scale
        logits = logits.masked_fill(~peer_mask[:, None, :, :], float("-inf"))

        sink = self.sink_logit.float().expand(b_size, n_heads, k_size, 1)
        attn_ext = torch.softmax(torch.cat([logits, sink], dim=-1), dim=-1)
        attn = attn_ext[..., :-1]
        attn_d = self.attn_drop(attn)

        ctx = torch.einsum("bhij,bhjd->bhid", attn_d.to(v.dtype), v)
        ctx = ctx.permute(0, 2, 1, 3).contiguous().view(b_size, k_size, d_model)
        return self.out_proj(ctx), attn


class PeerGraphBlock(nn.Module):
    """Pre-norm sparse peer-graph Transformer block."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        dropout: float = 0.2,
        qk_logit_scale_init: float = 6.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SinkFreePeerAttention(
            dim, num_heads=num_heads, dropout=dropout, qk_logit_scale_init=qk_logit_scale_init
        )
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(self, h: Tensor, peer_mask: Tensor) -> tuple[Tensor, Tensor]:
        sa, aw = self.attn(self.norm1(h), peer_mask)
        h = h + self.drop1(sa)
        h = h + self.ff(self.norm2(h))
        return h, aw


class HybridLstmPeerGraph(Model):
    """v28 Dual-Branch Cross-Sectional Peer-Graph Transformer."""

    name = "hybrid_lstm_peer_graph"

    def __init__(
        self,
        inputs: ModelInputs,
        hidden: int = 64,
        heads: int = 4,
        lstm_layers: int = 2,
        tfm_layers: int = 2,
        dropout: float = 0.2,
        gate_temp: float = 5.0,
        log_ret_idx: int = 0,
        k_corr: int = 20,
        k_sec: int = 15,
        qk_logit_scale_init: float = 6.0,
        entropy_reg_lambda: float = 0.005,
    ) -> None:
        super().__init__(inputs)
        self.gate_temp = gate_temp
        self.log_ret_idx = int(log_ret_idx)
        self.k_corr = int(k_corr)
        self.k_sec = int(k_sec)
        self.entropy_reg_lambda = float(entropy_reg_lambda)
        self.last_peer_entropy: Tensor | None = None

        self.gate = nn.Linear(inputs.market_dims, inputs.n_features)
        self.embed = nn.Sequential(nn.Linear(inputs.n_features, hidden), nn.GELU())
        self.lstm = nn.LSTM(
            hidden,
            hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.pool_proj = nn.Linear(2 * hidden, hidden)
        self.pool_ln = nn.LayerNorm(hidden)

        self.global_proj = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.GELU(), nn.LayerNorm(hidden)
        )
        self.peer_blocks = nn.ModuleList(
            [
                PeerGraphBlock(
                    hidden,
                    num_heads=heads,
                    dropout=dropout,
                    qk_logit_scale_init=qk_logit_scale_init,
                )
                for _ in range(tfm_layers)
            ]
        )
        self.peer_ln = nn.LayerNorm(hidden)

        self.head = nn.Sequential(
            nn.Linear(3 * hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def _global_branch(self, tokens: Tensor, mask: Tensor) -> Tensor:
        mf = mask.float().unsqueeze(-1)
        n = mf.sum(dim=1, keepdim=True).clamp(min=1.0)
        mu = (tokens * mf).sum(dim=1, keepdim=True) / n
        diff = (tokens - mu) * mf
        sd = torch.sqrt((diff * diff).sum(dim=1, keepdim=True) / n + 1e-6)
        z_std = (diff / (sd + 1e-3)).clamp(-5.0, 5.0)
        return self.global_proj(torch.cat([diff, z_std], dim=-1))

    def feature_weights(self, batch: Batch) -> Tensor:
        n_features = batch.x.shape[-1]
        return n_features * torch.softmax(self.gate(batch.market) / self.gate_temp, dim=-1)

    def score(self, batch: Batch) -> Tensor:
        b_size, k_size, l_size, _ = batch.x.shape
        sectors = batch.sectors
        if sectors is None:
            sectors = torch.full((b_size, k_size), -1, device=batch.x.device, dtype=torch.long)
        ret_hist = batch.x[..., self.log_ret_idx]
        peer_mask = build_causal_peer_mask(
            ret_hist, sectors, batch.mask, k_corr=self.k_corr, k_sec=self.k_sec
        )

        alpha = self.feature_weights(batch)
        xg = batch.x * alpha[:, None, None, :]
        h_all, _ = self.lstm(self.embed(xg).reshape(b_size * k_size, l_size, -1))
        last = h_all[:, -1, :]
        att = torch.softmax(
            (h_all * last[:, None, :]).sum(-1) / math.sqrt(h_all.shape[-1]), dim=1
        )
        pooled = (att[:, :, None] * h_all).sum(1)
        tokens = self.pool_ln(self.pool_proj(torch.cat([last, pooled], dim=-1))).reshape(
            b_size, k_size, -1
        )

        z_global = self._global_branch(tokens, batch.mask)

        h = tokens
        aw_last = None
        for blk in self.peer_blocks:
            h, aw_last = blk(h, peer_mask)
        z_peer = self.peer_ln(h)

        if aw_last is not None:
            aw_m = aw_last.mean(dim=1)
            aw_norm = aw_m / aw_m.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            ent = -(aw_norm * torch.log(aw_norm.clamp(min=1e-8))).sum(dim=-1)
            deg = peer_mask.float().sum(dim=-1).clamp(min=2.0)
            norm_ent = (ent / torch.log(deg)) * batch.mask.float()
            self.last_peer_entropy = norm_ent.sum() / batch.mask.float().sum().clamp(min=1.0)
        else:
            self.last_peer_entropy = None

        return self.head(torch.cat([tokens, z_global, z_peer], dim=-1)).squeeze(-1)
