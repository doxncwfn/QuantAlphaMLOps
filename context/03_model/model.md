# Model: `gated_lstm_transformer`

**Status:** reproduced-as-v27 (v27's `HybridLstmTfm`).

Variant: `architecture.name: gated_lstm_transformer` in `src/qam/model/architectures/` ([../../docs/PLATFORM.md](../../docs/PLATFORM.md)). The three v27 experiments use the same parameters:

| Key (`architecture.params`) | Value | Meaning |
|---|---|---|
| `hidden` | 64 | $H$, the width of every embedding |
| `lstm_layers` | 2 | LSTM depth |
| `tfm_layers` | 2 | Transformer encoder layers |
| `heads` | 4 | attention heads |
| `dropout` | 0.2 | LSTM inter-layer, Transformer and head dropout |
| `gate_temp` | 5.0 | $\tau_g$, the gate's softmax temperature |

The input sizes are not keys: they come from the data at run time ($F = 34$, $M = 28$, $L = 60$, $K = 1000$).

## Forward pass at date t

Inputs: the window $X_t \in \mathbb{R}^{K \times L \times F}$ (normalized features, masked slots set to 0), the slot mask, and the market row $M[t] \in \mathbb{R}^{28}$.

**1. Market feature gate.** The market state reweights the features, the same weights for every stock and every day of the window:

$$\alpha_t = F \cdot \text{softmax}\!\left(\frac{W_g M[t] + b_g}{\tau_g}\right), \qquad \tilde{X}_t = X_t \odot \alpha_t$$

$\sum_f \alpha_{t,f} = F$, so a neutral gate is 1 for every feature. The gate weights per date are written to `gate_alpha.parquet`.

**2. Temporal encoder, per slot.** $\text{Linear}(F \to H)$ + GELU, then a 2-layer LSTM with dropout 0.2 over the $L$ rows. With $h_L$ the last hidden state, attention pooling over the rows gives:

$$a_\ell = \text{softmax}_\ell\!\left(\frac{h_\ell^\top h_L}{\sqrt{H}}\right), \qquad e_{i,t} = \text{LayerNorm}\Big(W_p \big[h_L;\ \textstyle\sum_\ell a_\ell h_\ell\big]\Big) \in \mathbb{R}^{H}$$

Padding slots also go through the LSTM, as zeros.

**3. Cross-sectional Transformer.** Two pre-norm `TransformerEncoderLayer`s ($d = 64$, 4 heads, feed-forward $2H = 128$, dropout 0.2, GELU) over the $K$ slot tokens of the date, then a LayerNorm, giving $z_{i,t}$. There is **no positional encoding**. Masked slots are padding keys: real tokens never attend to them. On a date where every slot is masked, slot 0 is un-padded so that attention stays defined.

**4. Head.** $\text{Linear}(2H \to H) \to \text{GELU} \to \text{Dropout} \to \text{Linear}(H \to 1)$ on $[e_{i,t};\ z_{i,t}]$ gives $s_{i,t}$. Masked slots score 0.

After the model, scores are z-scored per date by the calibrator ([training.md](training.md)).

v27 quirk, reproduced: the two Transformer layers start with identical weights (one layer, deep-copied). The weights are PyTorch's default initialization; there is no custom init.

## Design implications

- **Stocks are permutation-equivariant.** Reordering the input slots reorders the scores the same way. Slot tokens get no positional encoding, and nothing identifies a specific stock. The legacy stock-ID embedding was dropped because it led to memorization.
- **The market state has fixed identities.** $M[t]$ is a fixed-order vector into a linear layer, so each of its 28 entries keeps its meaning.
- **Fixed sizes.** $K$, $F$ and $M$ are fixed, so the Transformer sees the same number of tokens at every date.
- **Masked slots.** The padding mask keeps real tokens from attending to padding or gappy slots. Those slots produce no usable score and are left out of the loss and the metrics.

## Not adopted

The earlier team design (stock tokens plus one token per market indicator, a separate LSTM per time-series indicator, a projected token per non-time-series indicator) was not adopted. v27 conditions on the market through the feature gate instead. The legacy port of that design, `hybrid_lstm_tfm`, stays in `legacy/v2/`. Two questions it raised are closed: there is no indicator LSTM (the market state is one vector per date), and there are no stock-level static features.

## v28: `hybrid_lstm_peer_graph`

Variant: `architecture.name: hybrid_lstm_peer_graph` (`src/qam/model/architectures/hybrid_lstm_peer_graph.py`), used by `v28_raw_t1`, `v28_risk_t1`, and `v28_risk_t5` (port of `notebooks/v28_fixed.ipynb`). Shares the market feature gate and temporal LSTM + attention pooling encoder with `gated_lstm_transformer`, then splits cross-sectional interaction into two branches:

- **Branch A (global demeaning):** computes masked cross-sectional mean and std of the temporal tokens $e_{i,t}$, forms $[e_{i,t} - \mu_t,\ \text{clip}((e_{i,t} - \mu_t) / (\sigma_t + 10^{-3}), -5, 5)]$, and projects via $\text{Linear}(2H \to H) \to \text{GELU} \to \text{LayerNorm}$.
- **Branch B (sparse sink-free peer-graph Transformer):** builds a causal lag-1 peer mask (`build_causal_peer_mask`) over the lookback return window (`log_ret_idx: 0`) and lag-1 PIT sectors (`Batch.sectors`), taking the union of top `k_corr = 20` market-wide peers, top `k_sec = 15` same-sector peers, and self-loop. Two `PeerGraphBlock`s use `SinkFreePeerAttention` (QK-Norm with learnable cosine scale initialized at `qk_logit_scale_init = 6.0` clamped to $[1, 20]$, plus a learnable zero-value sink logit).
- **Fusion head:** $\text{Linear}(3H \to H) \to \text{GELU} \to \text{Dropout} \to \text{Linear}(H \to 1)$ over $[e_{i,t},\ z_{\text{global}},\ z_{\text{peer}}]$.
- **Anti-sink entropy regularizer:** records normalized Shannon entropy `last_peer_entropy` over the final `PeerGraphBlock` attention weights; `Trainer` subtracts `entropy_reg_lambda * peer_ent` (`0.005`) from the Spearman loss to disperse attention-sink hubs.
