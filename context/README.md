# Thesis context

What the thesis builds and why: cross-sectional ranking of US stocks for a long–short portfolio. These pages hold the thesis knowledge (the problem, the method of each stage with its formulas and values, the decisions, what is still open). They are not code documentation: how `qam` is organised, how to run it and how it is tested are in [../docs/PLATFORM.md](../docs/PLATFORM.md).

The package `qam` reproduces v27 (Cường's PR #2) bit for bit on synthetic data, bugs included. The stage pages describe v27's method as qam runs it. They name the experiment keys and variants, and they say where v27 has a bug or a look-ahead ([05_evaluation/validity_and_known_issues.md](05_evaluation/validity_and_known_issues.md)). v27's reported performance numbers are kept apart in [05_evaluation/reported_v27_results.md](05_evaluation/reported_v27_results.md), because nobody has reproduced them.

qam also reproduces Cường's "v27 fixed" notebook (PR #2 at commit 298035e) as separate experiments, the `v27pit_*` ones, its own defects included. The stage pages describe what it changes next to v27's method: the universe burn-in, the point-in-time market return, the midrank RankGauss, the point-in-time sectors, and two portfolio strategies ([04_portfolio/cost_resilient.md](04_portfolio/cost_resilient.md#the-point-in-time-variant-v27pit_cost_resilient), [04_portfolio/pca_admm.md](04_portfolio/pca_admm.md)). No performance number of the notebook is recorded here.

## Folders

| Folder | What it covers |
|---|---|
| [01_problem/](01_problem/README.md) | The goal, the scope, what counts as good, the formulation rules and the timing at date t |
| [02_data/](02_data/README.md) | The warehouse, the universe filter (and the v27pit burn-in), the four targets, the 34 features (and the point-in-time market return), the normalizers and the market state |
| [03_model/](03_model/README.md) | The gated LSTM + Transformer, and how it is trained, selected and calibrated |
| [04_portfolio/](04_portfolio/README.md) | Scores to weights: the 24 candidates, the combining methods, the cost-resilient suite and its point-in-time variant, the notebook's PCA factor-risk frontier, turnover control, the simulator and its costs |
| [05_evaluation/](05_evaluation/README.md) | The metrics, the validity risks and known bugs, and v27's reported results (quarantined) |
| [open_questions.md](open_questions.md) | Every open decision |

## Status

Status values:
- **decided**: the team agreed on it;
- **open**: needs a decision (listed in [open_questions.md](open_questions.md));
- **reproduced-as-v27**: qam does exactly what v27 does, bugs included, parity-tested on synthetic data; changing it means a new variant;
- **reproduced-as-notebook**: the same for the "v27 fixed" notebook (commit 298035e), defects included;
- **not ported**: exists in v27, not in qam.

A status may carry a short qualifier, for example "open (unverified)".

| Page | Status |
|---|---|
| [01_problem/problem.md](01_problem/problem.md) | decided |
| [01_problem/formulation.md](01_problem/formulation.md) | decided; offset open |
| [02_data/data.md](02_data/data.md) | decided to 2024-12-31; 2025–26 join open |
| [02_data/universe_filter.md](02_data/universe_filter.md) | reproduced-as-v27 (burn-in: reproduced-as-notebook); slot handling open |
| [02_data/targets.md](02_data/targets.md) | reproduced-as-v27 |
| [02_data/features.md](02_data/features.md) | reproduced-as-v27 (`v27_f34_pit`, `rankgauss_mid`: reproduced-as-notebook) |
| [03_model/model.md](03_model/model.md) | reproduced-as-v27 |
| [03_model/training.md](03_model/training.md) | reproduced-as-v27 |
| [04_portfolio/strategies.md](04_portfolio/strategies.md) | reproduced-as-v27 |
| [04_portfolio/combining_methods.md](04_portfolio/combining_methods.md) | reproduced-as-v27 |
| [04_portfolio/cost_resilient.md](04_portfolio/cost_resilient.md) | reproduced-as-v27 (`v27pit_cost_resilient`: reproduced-as-notebook) |
| [04_portfolio/pca_admm.md](04_portfolio/pca_admm.md) | reproduced-as-notebook |
| [04_portfolio/turnover_control.md](04_portfolio/turnover_control.md) | decided (port of Hiếu's notebook, not v27) |
| [04_portfolio/backtest_costs.md](04_portfolio/backtest_costs.md) | reproduced-as-v27 |
| [05_evaluation/metrics.md](05_evaluation/metrics.md) | reproduced-as-v27; v27's signal diagnostics not ported |
| [05_evaluation/validity_and_known_issues.md](05_evaluation/validity_and_known_issues.md) | open (fixes pending) |
| [05_evaluation/reported_v27_results.md](05_evaluation/reported_v27_results.md) | open (unverified: the author's single run) |

## Notation (used in every page)

| Symbol | Meaning | v27 value | Key |
|---|---|---|---|
| $t$ | Decision date. Only information before $t$ may be used (exceptions: [validity](05_evaluation/validity_and_known_issues.md)) | | |
| $U_t$ | The universe members at $t$: the ids in the $K$ slots, padding excluded. Slots masked for a gappy window are still members (RankGauss and the market state run over them); the model, the loss and the metrics use only the unmasked ones | $\lvert U_t\rvert \le K$ | |
| $K$ | Number of stock slots per date | 1000 | `data.universe.top_k` |
| $L$ | Lookback: the model sees feature rows $[t-L, t)$ | 60 | `inputs.lookback` |
| $F$ | Number of stock features | 34 | `data.features.name: v27_f34` |
| $M$ | Width of the market-state row $M[t]$ (one vector per date, not a time series) | 28 = 7 series × 4 windows | `data.market_state.name: v27_mkt7` |
| $h$ | Prediction horizon in trading days | 1 or 5 | `training.target` |
| purge | Rows dropped between train and validation, and (with the embargo) before test | $h + 1$: 2 or 6 | derived |
| TTL | Rows between two universe refreshes | 60 | `data.universe.refresh_days` |
| offset | Trading days between the last input day ($t-1$) and the start of the target | 0 | not a key |
| $s_{i,t}$ | Model score of stock $i$ at $t$ | | |
| $R_{i,t}$ | Total return of stock $i$ on day $t$ (close $t-1$ to close $t$), `ret_total` | | |
| $W_{i,t}$ | Portfolio weight of stock $i$ held over day $t$ | | |

**Offset 0.** $Y[t]$ is the return realized on day $t$, from the close of $t-1$ to the close of $t$, and the features end on row $t-1$. The position is therefore entered at the close of $t-1$, the same close the features end on. Offset 1 would enter at the close of $t$ (more conservative). v27 and qam use offset 0; see [01_problem/formulation.md](01_problem/formulation.md).

The original notes used *n* for both the lookback and the number of indicators, and *k* for both the slot count and the refresh index. These pages use $L$, $M$, $K$, and $j$ for the refresh index.

## Conventions

- **Formulas** are written in `$...$` (inline) and `$$...$$` (display). Code-style is used only for config keys, variant names, file names and column names.
- **Config keys** are written with their YAML path (`data.universe.top_k`, `costs.baseline_bps`). Values come from the shipped experiments: `src/qam/model/experiments/v27_{raw_t1,risk_t1,risk_t5}.yaml` and `src/qam/portfolio/experiments/{v27_suite,cost_resilient,turnover_control}.yaml`; for the notebook, `v27pit_{raw_t1,risk_t1,risk_t5}.yaml` and `v27pit_{cost_resilient,pca_admm}.yaml`.
- **Results.** Stage pages hold no performance numbers. v27's numbers live only in [05_evaluation/reported_v27_results.md](05_evaluation/reported_v27_results.md), under its banner. None are recorded for the notebook.
- **Counts that need the real warehouse** (rows, ids, days) are marked "from the v27 author's run, unverified" or "to reconcile on the warehouse".
- **Look-ahead and bugs** are flagged where the stage is described, with a link to [05_evaluation/validity_and_known_issues.md](05_evaluation/validity_and_known_issues.md).
- **Keeping it current.** When a decision changes, edit the topic page and [open_questions.md](open_questions.md). Remove a question once it is decided and record the decision on its page.
- Material outside this repository (the warehouse `SPEC.md`, the data pipeline scripts) is named as text, not linked: it sits next to the repository, outside git.
