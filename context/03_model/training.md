# Training, selection and calibration

**Status:** reproduced-as-v27. Decided: the differentiable Spearman surrogate (`soft_rank_spearman`, $\tau = 0.1$) and the selection score (`ic_plus_tail`).

Code: `src/qam/model/` (`dataloader.py`, `trainer.py`, `losses/`, `selection/`, `calibration/`, `predictor.py`, `evaluator.py`), see [../../docs/PLATFORM.md](../../docs/PLATFORM.md). The values below are in each model experiment (`src/qam/model/experiments/v27_*.yaml`) and are the same for the three experiments, except the targets.

## Decision rows and the batch

A **decision row** is a panel row $t$ whose first slot is filled (the universe has started) and with $t \ge L$. Each batch holds `training.batch_dates` = 16 decision rows. For each row:
- `x`: the window $[t-L, t)$ of normalized features for the $K$ slots, $[K, L, F]$;
- `mask`: real slot and at most `inputs.max_missing` = 2 bad rows in the window ([../02_data/universe_filter.md](../02_data/universe_filter.md));
- the training target and the evaluation target at $t$, valid where the mask is true and the target exists;
- `mkt`: the row $M[t]$;
- `sectors` (optional, present when `data.universe.russell_pit` is true): lag-1 PIT Fama-French 12 sector index (`valid_from <= t - 1`) for `hybrid_lstm_peer_graph`.

When `data.universe.russell_pit` is `true`, `decision_rows` additionally requires at least 20 active slots on every row in $[t - L, t)$ and at least 20 valid stocks (`miss <= max_missing`) on $t$. `training.subsample_stocks: null` (or `>= top_k`, e.g., `1000` in `v28_*`) uses all $K$ slots.

## Walk-forward folds (`splits`)

| Key | Value |
|---|---|
| `test_start` | 2010-01-01 |
| test end | `data.period.end` (2024-12-31), derived |
| `n_folds` | 14 |
| `val_days` | 400 |
| `embargo` | 5 |
| `fold_windows` | `null` (`v27*`); 9 July-1 constituent-era `[start, end]` pairs (`2007-07-01`..`2024-12-31`, `v28_*`) |
| purge | derived: longest horizon of the training and evaluation targets + 1, so 2 (`raw_t1`, `risk_t1`) or 6 (`risk_t5`) |

All counts are **positions in the list of decision rows**, not calendar days. The decision rows from `test_start` to the end are split into 14 consecutive, near-equal blocks; the earlier folds get the extra rows. For a test block starting at position $p$:

```
hist_end  = p − purge − embargo
val       = rows [max(0, hist_end − val_days), hist_end)
train     = rows [0, val_start − purge)            (expanding from the first decision row)
test      = the block
```

So purge rows separate train from validation, and purge + embargo rows separate validation from test. The embargo applies only before the test block. Training dates are shuffled within the fold (`training.shuffle: true`), never across time. qam refuses a fold with no training row, or one that v27 would slice with a negative end ([../../docs/PLATFORM.md](../../docs/PLATFORM.md), §10).

## Loss: `soft_rank_spearman` (`loss.params.tau` = 0.1)

For date $t$ with valid set $V_t$ ($n = |V_t|$): standardize the scores, $z_i = (s_i - \bar{s}) / \sqrt{\widehat{\text{var}}(s) + 10^{-8}}$ (sample variance over $V_t$), and take the soft rank

$$\tilde{r}_i = \sum_{j \in V_t} \sigma\!\left(\frac{z_i - z_j}{\tau}\right) - 0.5$$

(the $j = i$ term contributes $\sigma(0) = 0.5$, which the $-0.5$ removes). The target side uses the hard rank of $y$ over $V_t$. The loss over a batch is

$$\mathcal{L} = \frac{\sum_t w_t \,\mathbb{1}[n_t \ge 20]\, \big(1 - \text{corr}(\tilde{r}_t,\ \text{rank}(y_t))\big)}{\sum_t w_t \,\mathbb{1}[n_t \ge 20]}$$

with corr the Pearson correlation over $V_t$. A date with fewer than 20 valid names (`metrics.MIN_CROSS_SECTION`) does not count. A batch with no counting date returns a finite 0: v27 still runs the backward pass and the optimizer step on it, so weight decay applies. qam reproduces this. For `hybrid_lstm_peer_graph`, `Trainer` adds `-entropy_reg_lambda * last_peer_entropy` (`0.005`) to maximize peer-attention entropy.

**Time-decay weights.** Within a fold, a training row $t$ gets $w_t = 0.5^{(t_{\text{last}} - t)/1500}$, with $t_{\text{last}}$ the fold's last training row (`training.time_decay_halflife` = 1500 rows). Validation and test rows are not weighted.

## Optimizer and early stopping (`training`)

| Item | Value |
|---|---|
| Optimizer | AdamW, `lr` 3e-4, `weight_decay` 1e-4 (PyTorch defaults otherwise) |
| Gradient clipping | global norm 1.0 (`grad_clip`) |
| LR schedule | ReduceLROnPlateau on the validation score: mode max, factor 0.5, patience 2, min LR 1e-5 (module constants) |
| Epochs | at most 20 (`max_epochs`) |
| Early stopping | stop after 4 epochs without a strict improvement of the validation score (`patience`); keep the best epoch's weights |
| Seeds | `seed` 42, `n_seeds` 1; with several seeds, calibrated scores are averaged |

## Selection: `ic_plus_tail` (`selection.params`: `tail_q` 0.05, `lam` 0.5)

After each epoch, on the validation rows and on `evaluation.target`:

$$\text{ValScore} = \overline{\text{IC}} + 0.5 \cdot \overline{\text{TailIC}}_{5\%}$$

- $\text{IC}_t$: Spearman rank correlation of scores and target over the valid names, on dates with at least 20. Ranks come from an unstable `argsort` (`metrics.masked_rank`): ties get distinct, arbitrary ranks, not average ranks. The same ranks are the loss's target side, so tied returns (zeros, for example) are ordered arbitrarily ([../05_evaluation/validity_and_known_issues.md](../05_evaluation/validity_and_known_issues.md)).
- $\text{TailIC}_t$: rank correlation within the names whose predicted percentile $(\text{rank} + 0.5)/n$ is $\ge 0.95$ or $\le 0.05$. A date counts only with at least 20 valid names **and at least 6 tail names** (`metrics.TAIL_MIN_NAMES`), which at $q = 0.05$ needs about 50 valid names.
- Each mean is $-1$ when no date qualifies.

The highest ValScore selects the epoch. v27 also has a top/bottom 10% hit rate (Hit@10%), used only in its own tests, not in selection. qam also ships `val_ic` (the IC alone) as an alternative selector; v27's experiments do not use it.

## Calibration: `cs_zscore`

Test scores are z-scored per date over the real (unmasked) slots, with the population std: $\hat{s}_{i,t} = (s_{i,t} - \bar{s}_t) / \sqrt{\text{var}_t(s) + 10^{-8}}$. With several seeds this is done per seed, then averaged. `identity` (no calibration) also exists.

## Outputs of a train run

`predictions.parquet` holds one row per scored slot: `date`, `security_id`, `score` (calibrated), `label` = `raw_1d` of that date (for every experiment), `fold`. The run also writes the per-epoch history, the selected weights, `gate_alpha.parquet` and `evaluation/metrics.json` (rank IC and tail IC on `evaluation.target` per fold and overall; v27 had no test-period metric at this stage). See [../05_evaluation/metrics.md](../05_evaluation/metrics.md).

## Reproducibility

- **Bit-exact only on CPU, with a fixed torch thread count and the same library versions.** On CPU, the thread count alone changes the trained weights: 1 vs 6 threads moved scores by up to 0.55 in z-score on synthetic data. The parity tests pin the count (`QAM_THREADS`).
- **v27 on CUDA is not reproducible:** fp16 autocast, a gradient scaler that skips steps on inf gradients, and `cudnn.benchmark`. We do not know the device or library versions of the run behind v27's reported results ([../05_evaluation/reported_v27_results.md](../05_evaluation/reported_v27_results.md)).
- Batch composition matters: validation and test are batched by `batch_dates` from the block's first row, as in training.
