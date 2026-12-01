# 02 · Data

| File | What it covers | Status |
|---|---|---|
| [data.md](data.md) | Why a Russell 1000 master list, the warehouse tables qam reads, known limitations | decided to 2024-12-31; 2025–26 join open |
| [universe_filter.md](universe_filter.md) | Top 1000 by 20-day dollar volume with a 10% retention buffer, refreshed every 60 rows; the v27pit burn-in (D1); padding and masking | reproduced-as-v27 (burn-in: reproduced-as-notebook); slot handling open |
| [targets.md](targets.md) | `raw_1d`, `risk_1d`, `raw_5d`, `risk_5d`, $\sigma_{\text{prev}}$, purge; stocks with no value at $t+h$ | reproduced-as-v27 |
| [features.md](features.md) | The 34 stock features (`v27_f34`; `v27_f34_pit` with the point-in-time $r_{\text{mkt}}$), RankGauss (and the midrank `rankgauss_mid` with D2), the 28-value market state (`v27_mkt7`) | reproduced-as-v27 (v27pit parts: reproduced-as-notebook) |

Back to [../README.md](../README.md).
