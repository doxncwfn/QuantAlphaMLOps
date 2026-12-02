# legacy/v2

Frozen copy of the config-driven qam platform as of commit `94f5d74` (main, before the v27 refactor).
It is kept as a reference and for parity checks. **Do not edit.**

```
legacy/v2/
  src/qam/         the old package (registry + components)
  configs/ specs/  its experiment specs
  tests/           its test suite
  (tests/test_legacy_parity.py compares against the original code in ../v1/src)
```

Run its tests (they import `qam` from `legacy/v2/src`, and `conftest.py` refuses any other copy):

```bash
legacy/v2/run_tests.sh
```

Known state when frozen (2026-11-30, polars 2.1.0): 51 passed, 2 failed
(`test_validation_ic_matches_scipy` fails only in the full run because a matplotlib stub
breaks scipy's lazy import; `test_gappy_stock_is_masked_when_window_has_too_many_missing_days`
fails on the current environment). Both fail the same way before and after the move.
