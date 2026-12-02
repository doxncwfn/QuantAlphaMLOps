# Oracle: v27 @ a5ad0d9

Unmodified extract of `v27/` and `config/v27.yaml` from Cường's PR #2, branch `v27-clean`
(local ref `pr-2`), commit `a5ad0d9`:

```bash
git archive pr-2 v27 config/v27.yaml | tar -x -C oracles/v27_a5ad0d9
```

**Do not edit anything in this folder.** It is the reference the new `src/qam` must reproduce
bug for bug. If v27 misbehaves on test data, change the test data or the test config, never this code.

## How it is run

v27 reads `config/v27.yaml` when it is imported, so the parity tests never import it in-process.
`tests/oracle/runner.py::run_oracle(stage, warehouse=..., workdir=...)`:

1. writes `workdir/v27.yaml`: this folder's `config/v27.yaml`, then `tests/oracle/v27_synth.yaml`
   (keys that shrink the run), then per-test overrides, with paths pointed into `workdir`;
2. runs `tests/oracle/driver.py <stage> <workdir>` from inside `workdir`, with
   `PYTHONPATH=oracles/v27_a5ad0d9` and `V27_CONFIG=workdir/v27.yaml`. The driver refuses to run
   when `V27_CONFIG` is unset, not a file, or empty: v27 would then fall back to its defaults,
   including the relative warehouse path `data/warehouse/russell1000.duckdb`;
3. the driver calls v27's own stage functions and saves every array to `workdir/out/<stage>/`
   (emptied first, so a reused workdir holds no stale arrays).

Stages: `dataset` (P0; its `meta.json` also lists the train/val/test sizes of the walk-forward
folds v27 builds, with `risk_t5`'s purge). `train` and `portfolio` are added in P2 and P3.

## Its own tests

```bash
cd oracles/v27_a5ad0d9 && python -m pytest v27/tests -q --ignore=v27/tests/test_portfolio_plots.py
```

2026-11-30: `19 passed, 1 skipped`. `test_portfolio_plots.py` needs matplotlib, which is not installed.

## Behaviour kept for parity (bugs fixed later, as new variants)

- SIC look-ahead: sectors come from the latest `security_history` row (`data/bundle.py:263`).
- ADMM leaves an empty book (the day is skipped, `W[t]` stays 0): `solve_admm_tail_l1` when fewer
  than 20 names have a finite score (`cost_resilient/optimizers.py:223`), and
  `solve_admm_turnover_projection` when fewer than 15 names are active (`:358`).
- Inception impact charged on day 0: `delta_w` starts from a zero book (`backtest/simulator.py:31`)
  and feeds the impact term (`:57`); `inception_zero_trade` (`:33`) zeroes only the linear cost.
- `searchsorted` without an exact-match check (`data/bundle.py:192-193`).
- Membership zeros inside windows; RankGauss asymmetric clamp `u = rank/n` and unstable ties.
- `r_mkt` computed over future `active_ids`; prices cast to float32; 5d target NaN across gaps.
- Not append-stable: extending the end date changes past `beta_60` and RankGauss values.
- FF6 and SIC are skipped silently when the warehouse file does not exist (`data/bundle.py:241`).
