"""Phase 0 Stage 1 controlled retraining helpers (manifests, training, checkpoints, R6 eval).

Reuses the existing Stage 1 ``HybridLstmTfm`` architecture, Soft-Spearman loss,
walk-forward CV structure, and ``v27_R6_ENS_Core4_InVT_ERC`` portfolio engine
while strictly enforcing all Phase 0 remediation invariants:

- Features use strictly ``<= Close[t-1]`` repaired Phase 0 OHLCV signals (34 features)
  and Stage 1 28-dim local OHLCV market context (ZERO Stage 2 / FF6 / 80-proxy inputs).
- Training labels are verified execution-aligned Open-to-Open targets
  (``Open[t] -> Open[t+1]`` for ``raw_t1``/``risk_t1``; ``Open[t] -> Open[t+5]``
  for ``risk_t5``) with delisting settlement and security-history boundary checks.
- Mini-batches stream from CPU host memory to GPU (avoiding full-dataset GPU VRAM pinning).
- Holdout governance separates ``2011-2020`` (development) from ``2021-2024``
  (contaminated diagnostics) across all logs, tables, and summary reports.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import random
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from v27.backtest.execution import (
    CONVENTION_SPECS,
    ExecutionConvention,
    backtest_execution_convention,
    build_execution_return_panels,
)
from v27.backtest.metrics import compounded_dd_episodes
from v27.backtest.tca import (
    DEFAULT_TCA_SCENARIOS,
    build_causal_crsp_half_spread_panel,
    evaluate_tca_scenarios,
)
from v27.config import (
    EXPERIMENT_SPECS,
    FEATURE_CLUSTERS,
    SECTOR12_NAMES,
    DataConfig,
    ModelConfig,
    PortfolioBacktestConfig,
    TrainConfig,
)
from v27.cost_resilient.factor_risk_opt import (
    precompute_causal_active_ewma_pca,
    solve_factor_risk_admm,
)
from v27.cost_resilient.signals import causal_kalman_panel, xs_zscore
from v27.data.universe_pit import RUSSELL_CONSISTENT_SHRCDS
from v27.features.stock_features import FEATURE_RETURN_BASIS
from v27.models.hybrid_lstm_tfm import HybridLstmTfm
from v27.models.losses import compute_spearman_loss
from v27.optimization.estimators import ledoit_wolf_cov
from v27.optimization.schedule import causal_wf_schedule
from v27.optimization.solvers import solve_erc
from v27.portfolio.consolidation import consolidate_positions
from v27.targets.batch_sampler import iter_batches
from v27.targets.target_builder import (
    OPEN_TO_OPEN_TARGET_POLICY,
    PreparedAlphaDataset,
)
from v27.training.folds import build_walk_forward_folds
from v27.training.metrics import daily_rank_ic, daily_tail_ic, daily_top_bot_hit
from v27.training.trainer import cross_sectional_zscore, make_day_weights

STAGE1_REQUIRED_HEADS: tuple[str, ...] = ("raw_t1", "risk_t1", "risk_t5")
STAGE1_FEATURE_SCHEMA_VERSION = "phase0_stage1_f34_v1"
STAGE1_TARGET_SCHEMA_VERSION = "phase0_stage1_o2o_targets_v1"
STAGE1_UNIVERSE_VERSION = "pit_russell_quarantined_v1"

# Exact R6 Core4 sleeve configuration matching QH_v27_fixed_colab.ipynb & run_regime_forensics_and_opt.py
R6_CORE4_SLEEVES: tuple[str, ...] = (
    "R2_DZ0_Kal3_InVT4_L1_5bp",
    "R3_DZ0_Kal3+Sz_InVT4_L1_5bp",
    "R4_SPCA30_Kal3+Sz_InVT4_L1_5bp",
    "R5_PCA40_Kal3+Sz_InVT4_L1_4.5bp",
)


def canonical_sha256(payload: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 digest of a JSON-serializable manifest."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    """Compute streaming SHA-256 digest of a file on disk."""
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch RNGs with optional strict determinism."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(True, warn_only=True)
        else:
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True


def collect_provenance(repo_root: Path) -> dict[str, Any]:
    """Capture Git revision, dirty working-tree status, runtime, and key package versions."""

    def _git(*args: str) -> str | None:
        try:
            r = subprocess.run(
                ["git", *args],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=True,
            )
            return r.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    status_raw = _git("status", "--short")
    status_lines = status_raw.splitlines() if status_raw else []
    pkgs: dict[str, str] = {}
    for mod in ("numpy", "pandas", "polars", "torch", "duckdb", "scipy", "pyarrow", "pydantic"):
        try:
            m = __import__(mod)
            pkgs[mod] = str(getattr(m, "__version__", "unknown"))
        except ImportError:
            pkgs[mod] = "not_installed"

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(status_lines),
        "git_dirty_file_count": len(status_lines),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": getattr(torch.version, "cuda", None),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "packages": pkgs,
    }


def build_feature_schema_manifest(
    features: Sequence[str],
    data_cfg: DataConfig,
    n_days: int,
    n_stocks: int,
) -> dict[str, Any]:
    """Create canonical Stage 1 Phase 0 feature-schema manifest with SHA-256 digest."""
    feat_list = list(features)
    body: dict[str, Any] = {
        "schema_version": STAGE1_FEATURE_SCHEMA_VERSION,
        "stage": "stage1_v27_only",
        "n_features": len(feat_list),
        "feature_order": feat_list,
        "feature_clusters": {k: list(v) for k, v in FEATURE_CLUSTERS.items()},
        "feature_return_basis": {f: FEATURE_RETURN_BASIS.get(f, "unknown") for f in feat_list},
        "market_context_dim": 7 * len(data_cfg.mkt_windows),
        "market_context_windows": list(data_cfg.mkt_windows),
        "market_context_source": "stage1_local_ohlcv_pit_only_no_ff6",
        "dtype_raw": "float32",
        "dtype_normalized": "float16",
        "tensor_shape_template": [n_days, n_stocks, len(feat_list)],
        "lookback_window": data_cfg.lookback,
        "max_missing_in_lookback": data_cfg.max_missing,
        "normalization": {
            "method": data_cfg.feature_norm,
            "feature_clip": data_cfg.feature_clip,
            "min_cs_valid": 20,
            "empty_cs_handling": "invalid_flagged_in_bad_cs_never_constant_zero",
        },
        "availability_cutoff": "Close[t-1]",
        "split_adjust_gap": True,
        "total_return_momentum": True,
        "compatible_with_legacy_v27_checkpoints": False,
    }
    body["schema_sha256"] = canonical_sha256(body)
    return body


def build_target_schema_manifest(
    data_cfg: DataConfig,
    target_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create canonical Stage 1 Open-to-Open target-schema manifest with SHA-256 digest."""
    body: dict[str, Any] = {
        "schema_version": STAGE1_TARGET_SCHEMA_VERSION,
        "execution_convention": "next_open",
        "signal_cutoff": "Close[t-1]",
        "entry_timestamp": "Open[t]",
        "exit_timestamp_rule": "Open[t+h]",
        "policy": OPEN_TO_OPEN_TARGET_POLICY,
        "vol_floor": data_cfg.vol_floor,
        "sigma_prev_cutoff": "Close[t-1]",
        "heads": {
            "raw_t1": {
                "target_key": "raw_1d",
                "eval_key": "raw_1d",
                "horizon_sessions": 1,
                "return_interval": "Open[t] -> Open[t+1]",
                "purge_days": int(EXPERIMENT_SPECS["raw_t1"]["purge"]),
                "risk_scaled": False,
            },
            "risk_t1": {
                "target_key": "risk_1d",
                "eval_key": "raw_1d",
                "horizon_sessions": 1,
                "return_interval": "Open[t] -> Open[t+1]",
                "purge_days": int(EXPERIMENT_SPECS["risk_t1"]["purge"]),
                "risk_scaled": True,
                "vol_scale": "sigma_prev[t]",
            },
            "risk_t5": {
                "target_key": "risk_5d",
                "eval_key": "raw_5d",
                "horizon_sessions": 5,
                "return_interval": "Open[t] -> Open[t+5]",
                "purge_days": int(EXPERIMENT_SPECS["risk_t5"]["purge"]),
                "risk_scaled": True,
                "vol_scale": "sigma_prev[t] * sqrt(5)",
            },
        },
        "compatible_with_legacy_close_to_close_targets": False,
    }
    body["schema_sha256"] = canonical_sha256(body)
    if target_audit is not None:
        body["audit_stats"] = target_audit
    return body


def build_universe_manifest(
    data_cfg: DataConfig,
    n_active_ids: int,
    n_quarantined: int,
    allowed_shrcds: Sequence[int] = RUSSELL_CONSISTENT_SHRCDS,
    quarantine_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create canonical Stage 1 PIT-quarantined universe manifest with SHA-256 digest."""
    body: dict[str, Any] = {
        "universe_version": STAGE1_UNIVERSE_VERSION,
        "warehouse_boundary": "russell_master_constrained_duckdb_not_full_crsp",
        "top_k": data_cfg.top_k,
        "ttl_days": data_cfg.ttl_days,
        "buffer_ratio": data_cfg.buffer_ratio,
        "x_win": data_cfg.x_win,
        "y_win": data_cfg.y_win,
        "selection_cutoff": "Close[t-1]",
        "quarantine_future_source_c": True,
        "quarantine_unverified_spepro": True,
        "quarantine_unverified_spinoff": True,
        "allowed_shrcds": [int(x) for x in allowed_shrcds],
        "n_active_securities": int(n_active_ids),
        "n_quarantined_master_securities": int(n_quarantined),
        "burnin_pit_slots_populated": True,
        "sector_source": "silver.security_history_scd2_pit",
        "sector12_names": list(SECTOR12_NAMES),
    }
    body["schema_sha256"] = canonical_sha256(body)
    if quarantine_summary is not None:
        body["quarantine_summary"] = quarantine_summary
    return body


def build_and_verify_stage1_folds(
    decision_indices: np.ndarray,
    calendar: np.ndarray,
    horizon: int,
    purge: int,
    data_cfg: DataConfig,
    train_cfg: TrainConfig,
    run_mode: str = "full_2011_2024",
    smoke_fold_idx: int = 1,
) -> list[dict[str, Any]]:
    """Build walk-forward folds, assert zero Open-to-Open horizon overlap, and tag governance eras.

    Parameters
    ----------
    run_mode : {"smoke", "dev_2011_2020", "full_2011_2024"}
        - ``"smoke"``: selects 1 fold (default ``fold_01`` or ``smoke_fold_idx``)
          for rapid end-to-end verification.
        - ``"dev_2011_2020"``: keeps only folds whose test window ends on or
          before ``2020-12-31`` (excludes contaminated ``2021-2024``).
        - ``"full_2011_2024"``: keeps all 14 folds with explicit governance tags
          separating ``dev_2011_2020`` from ``contaminated_diagnostic_2021_2024``.
    """
    folds = build_walk_forward_folds(
        decision_indices,
        calendar,
        test_start=data_cfg.test_start,
        test_end=data_cfg.test_end,
        n_folds=data_cfg.n_folds,
        purge=purge,
        embargo=train_cfg.embargo,
        val_days=train_cfg.val_days,
    )
    verified: list[dict[str, Any]] = []
    cutoff_dev = np.datetime64("2020-12-31", "D")
    for f in folds:
        tr = np.asarray(f["train"], dtype=np.int64)
        va = np.asarray(f["val"], dtype=np.int64)
        te = np.asarray(f["test"], dtype=np.int64)
        if len(tr) == 0 or len(va) == 0 or len(te) == 0:
            raise ValueError(f"Empty fold split detected in {f['name']}")

        # Strict Open-to-Open horizon non-overlap assertions:
        # Label at index t settles at Open[t + horizon].
        if int(tr[-1]) + horizon >= int(va[0]):
            raise ValueError(
                f"[{f['name']}] Train/Val Open-to-Open label overlap: "
                f"train_last={int(tr[-1])} + h={horizon} >= val_first={int(va[0])}"
            )
        if int(va[-1]) + horizon >= int(te[0]):
            raise ValueError(
                f"[{f['name']}] Val/Test Open-to-Open label overlap: "
                f"val_last={int(va[-1])} + h={horizon} >= test_first={int(te[0])}"
            )

        te_start = calendar[te[0]]
        te_end = calendar[te[-1]]
        if te_end <= cutoff_dev:
            gov_tag = "dev_2011_2020"
        elif te_start > cutoff_dev:
            gov_tag = "contaminated_diagnostic_2021_2024"
        else:
            gov_tag = "mixed_dev_and_contaminated_2021_2024"

        enriched = {
            **f,
            "horizon": int(horizon),
            "purge": int(purge),
            "embargo": int(train_cfg.embargo),
            "governance_period": gov_tag,
            "train_start_date": str(calendar[tr[0]]),
            "train_end_date": str(calendar[tr[-1]]),
            "val_start_date": str(calendar[va[0]]),
            "val_end_date": str(calendar[va[-1]]),
            "test_start_date": str(te_start),
            "test_end_date": str(te_end),
            "n_train_days": len(tr),
            "n_val_days": len(va),
            "n_test_days": len(te),
        }
        verified.append(enriched)

    if run_mode == "smoke":
        pick = max(0, min(smoke_fold_idx - 1, len(verified) - 1))
        return [verified[pick]]
    if run_mode == "dev_2011_2020":
        return [f for f in verified if f["governance_period"] == "dev_2011_2020"]
    if run_mode == "full_2011_2024":
        return verified
    raise ValueError(f"Unsupported run_mode: {run_mode!r}")


def build_target_alignment_examples_df(
    cache: dict[str, Any],
    n_normal: int = 3,
    n_split: int = 2,
    n_delist: int = 2,
) -> pd.DataFrame:
    """Extract concrete security-date examples verifying Open-to-Open target timing & adjustments."""
    cal = cache["calendar"]
    sids = cache["active_ids"]
    op = cache["open_dense"]
    cl = cache["close_dense"]
    cf = cache["cfacpr_dense"]
    dl = cache["delist_mask"]
    dlr = cache["dlret_dense"]
    y1 = cache["Y_o2o_1d"]
    y5 = cache["Y_o2o_5d"]
    D, _N = op.shape

    rows: list[dict[str, Any]] = []

    def _add_example(t: int, j: int, h: int, case_type: str, note: str) -> None:
        if t <= 0 or t + h >= D:
            return
        tgt = float(y1[t, j]) if h == 1 else float(y5[t, j])
        if not np.isfinite(tgt):
            return
        exit_t = t
        if not dl[t, j]:
            exit_t = t + h
            for k in range(1, h):
                if dl[t + k, j]:
                    exit_t = t + k
                    break
        exit_px_type = "Close+dlret (settlement)" if dl[exit_t, j] else f"Open[t+{h}]"
        exit_px = float(cl[exit_t, j]) if dl[exit_t, j] else float(op[exit_t, j])
        rows.append(
            {
                "case_type": case_type,
                "security_id": int(sids[j]),
                "feature_last_date": str(cal[t - 1]),
                "feature_cutoff": f"Close[{cal[t - 1]}]",
                "entry_date": str(cal[t]),
                "entry_open_px": round(float(op[t, j]), 4),
                "exit_date": str(cal[exit_t]),
                "exit_price_type": exit_px_type,
                "exit_px": round(exit_px, 4) if np.isfinite(exit_px) else np.nan,
                "horizon_sessions": h,
                "target_o2o_return": round(tgt, 6),
                "adjustment_note": note,
            }
        )

    # 1. Normal trading examples (1d and 5d)
    norm_cnt = 0
    for t in range(max(100, D - 1000), D - 10, 47):
        for j in range(0, min(len(sids), 200), 13):
            if (
                np.isfinite(op[t, j])
                and np.isfinite(op[t + 5, j])
                and np.isfinite(y1[t, j])
                and np.isfinite(y5[t, j])
                and not dl[t : t + 6, j].any()
                and np.isfinite(cf[t, j])
                and np.isfinite(cf[t + 5, j])
                and abs(float(cf[t, j]) - float(cf[t + 5, j])) < 1e-6
            ):
                _add_example(t, j, 1, "normal_1d", "No split/delist; exact Open[t]->Open[t+1]")
                _add_example(t, j, 5, "normal_5d", "No split/delist; exact Open[t]->Open[t+5]")
                norm_cnt += 1
                break
        if norm_cnt >= n_normal:
            break

    # 2. Split examples (cfacpr jump between t and t+1, strictly post-burnin t >= 60)
    if D > 70:
        c0 = cf[60:-7]
        c1 = cf[61:-6]
        sp_ok = (
            np.isfinite(c0)
            & np.isfinite(c1)
            & (c0 > 0)
            & (c1 > 0)
            & np.isfinite(y1[60:-7])
            & np.isfinite(op[60:-7])
            & np.isfinite(op[61:-6])
        )
        ratio_mat = np.where(sp_ok, c1 / np.where(sp_ok, c0, 1.0), 1.0)
        sp_t, sp_j = np.where(sp_ok & (np.abs(ratio_mat - 1.0) > 0.20))
        for idx_s in range(min(n_split, len(sp_t))):
            t = int(sp_t[idx_s]) + 60
            j = int(sp_j[idx_s])
            ratio = float(cf[t + 1, j] / cf[t, j])
            _add_example(
                t,
                j,
                1,
                "split_day_1d",
                f"cfacpr ratio={ratio:.3f} on t+1; CRSP ret overnight preserves continuity",
            )

    # 3. Delisting examples (delisting inside 5d window)
    dl_t, dl_j = np.where(dl & np.isfinite(dlr))
    dl_added = 0
    for t_d, j_d in zip(dl_t, dl_j):
        t_entry = int(t_d) - 2
        if t_entry > 60 and np.isfinite(y5[t_entry, int(j_d)]):
            _add_example(
                t_entry,
                int(j_d),
                5,
                "delisting_in_5d",
                f"Delisted {cal[t_d]} with dlret={float(dlr[t_d, j_d]):+.4f}; cash 0% post-settle",
            )
            dl_added += 1
            if dl_added >= n_delist:
                break

    return pd.DataFrame(rows)


def save_stage1_checkpoint(
    model: HybridLstmTfm,
    path: Path,
    model_cfg: ModelConfig,
    data_cfg: DataConfig,
    schema_manifests: dict[str, Any],
    meta: dict[str, Any],
) -> str:
    """Save schema-stamped Stage 1 checkpoint and return its SHA-256 hash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint_format": "stage1_phase0_o2o_v1",
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "arch": {
            "class_name": "HybridLstmTfm",
            "n_features": int(model.gate.n_features),
            "m_dim": int(model.gate.proj.in_features),
            "hidden_dim": model_cfg.hidden_dim,
            "lstm_layers": model_cfg.lstm_layers,
            "tfm_layers": model_cfg.tfm_layers,
            "heads": model_cfg.heads,
            "dropout": model_cfg.dropout,
            "gate_temp": model_cfg.gate_temp,
        },
        "data_cfg": {
            "lookback": data_cfg.lookback,
            "max_missing": data_cfg.max_missing,
            "feature_norm": data_cfg.feature_norm,
            "feature_clip": data_cfg.feature_clip,
            "vol_floor": data_cfg.vol_floor,
            "mkt_windows": list(data_cfg.mkt_windows),
        },
        "schema_hashes": {
            "feature_schema_sha256": schema_manifests["feature_schema"]["schema_sha256"],
            "target_schema_sha256": schema_manifests["target_schema"]["schema_sha256"],
            "universe_schema_sha256": schema_manifests["universe_schema"]["schema_sha256"],
            "feature_schema_version": schema_manifests["feature_schema"]["schema_version"],
            "target_schema_version": schema_manifests["target_schema"]["schema_version"],
            "universe_version": schema_manifests["universe_schema"]["universe_version"],
        },
        "schema_manifests": schema_manifests,
        "meta": meta,
    }
    torch.save(payload, path)
    return file_sha256(path)


def load_and_verify_stage1_checkpoint(
    path: Path,
    expected_feature_sha256: str,
    expected_target_sha256: str,
    expected_universe_sha256: str,
    device: torch.device | str = "cpu",
) -> tuple[HybridLstmTfm, dict[str, Any]]:
    """Load Stage 1 checkpoint and fail loudly on any schema/target/universe mismatch."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("checkpoint_format") != "stage1_phase0_o2o_v1":
        raise ValueError(
            f"Incompatible checkpoint format {payload.get('checkpoint_format')!r} at {path}; "
            "refusing to load legacy or unverified checkpoint under Phase 0 Open-to-Open schema."
        )
    sh = payload.get("schema_hashes", {})
    checks = [
        ("feature_schema_sha256", expected_feature_sha256),
        ("target_schema_sha256", expected_target_sha256),
        ("universe_schema_sha256", expected_universe_sha256),
    ]
    for key, exp in checks:
        got = sh.get(key)
        if got != exp:
            raise ValueError(
                f"Checkpoint {key} mismatch at {path}: got={got!r}, expected={exp!r}"
            )
    arch = payload["arch"]
    mcfg = ModelConfig(
        hidden_dim=int(arch["hidden_dim"]),
        lstm_layers=int(arch["lstm_layers"]),
        tfm_layers=int(arch["tfm_layers"]),
        heads=int(arch["heads"]),
        dropout=float(arch["dropout"]),
        gate_temp=float(arch["gate_temp"]),
    )
    model = HybridLstmTfm(
        n_features=int(arch["n_features"]),
        m_dim=int(arch["m_dim"]),
        cfg=mcfg,
    )
    model.load_state_dict(payload["state_dict"])
    model.to(torch.device(device))
    model.eval()
    return model, payload


@torch.no_grad()
def evaluate_stage1_indices(
    model: HybridLstmTfm,
    ds: PreparedAlphaDataset,
    indices: np.ndarray,
    exp_cfg: dict[str, Any],
    data_cfg: DataConfig,
    train_cfg: TrainConfig,
    compute_device: torch.device,
    use_amp: bool,
) -> dict[str, float]:
    """Compute RankIC, TailIC, Top/Bot Hit, and composite early-stopping score."""
    model.eval()
    ics, tics, thits, bhits = [], [], [], []
    amp_dtype = (
        torch.bfloat16
        if (use_amp and compute_device.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    for b in iter_batches(
        ds,
        indices,
        target_key=str(exp_cfg["target"]),
        eval_key=str(exp_cfg["eval_target"]),
        batch_size=train_cfg.batch_dates,
        lookback=data_cfg.lookback,
        max_missing=data_cfg.max_missing,
        batch_device=compute_device,
    ):
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            sc = model(b["x"], b["mask"], b["mkt"])
        scf = sc.float()
        ics.append(daily_rank_ic(scf, b["y_eval"], b["y_eval_mask"], train_cfg.min_stocks))
        tics.append(
            daily_tail_ic(
                scf, b["y_eval"], b["y_eval_mask"], q=train_cfg.tail_q, min_stocks=train_cfg.min_stocks
            )
        )
        th, bh = daily_top_bot_hit(
            scf, b["y_eval"], b["y_eval_mask"], q=train_cfg.hit_q, min_stocks=train_cfg.min_stocks
        )
        thits.append(th)
        bhits.append(bh)

    ic_cat = torch.cat(ics) if ics else torch.empty(0)
    tic_cat = torch.cat(tics) if tics else torch.empty(0)
    th_cat = torch.cat(thits) if thits else torch.empty(0)
    bh_cat = torch.cat(bhits) if bhits else torch.empty(0)
    ic_m = float(ic_cat.mean()) if len(ic_cat) else -1.0
    tic_m = float(tic_cat.mean()) if len(tic_cat) else -1.0
    return {
        "rank_ic": ic_m,
        "tail_ic": tic_m,
        "composite_score": ic_m + train_cfg.tail_ic_lambda * tic_m,
        "top_hit": float(th_cat.mean()) if len(th_cat) else 0.0,
        "bot_hit": float(bh_cat.mean()) if len(bh_cat) else 0.0,
        "n_eval_days": len(ic_cat),
    }


def train_one_fold_stage1(
    ds: PreparedAlphaDataset,
    fold: dict[str, Any],
    exp_cfg: dict[str, Any],
    seed: int,
    compute_device: torch.device,
    data_cfg: DataConfig,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    use_amp: bool = False,
    deterministic: bool = False,
    resume_state_path: Path | None = None,
    max_train_batches: int | None = None,
) -> tuple[HybridLstmTfm, dict[str, Any], list[dict[str, float]]]:
    """Train HybridLstmTfm from scratch on one fold using CPU-to-GPU mini-batch streaming.

    Supports mid-fold epoch resume via ``resume_state_path``, keeps Soft-Spearman
    loss strictly in ``float32``, tracks gradient norms & GPU VRAM, and selects
    best weights by ``Val RankIC + tail_ic_lambda * Val TailIC``.
    """
    seed_everything(seed, deterministic=deterministic)
    amp_ok = use_amp and compute_device.type == "cuda"
    use_bf16 = amp_ok and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = amp_ok and (not use_bf16)

    model = HybridLstmTfm(ds.n_feat, ds.m_dim, cfg=model_cfg).to(compute_device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay
    )
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=0.5, patience=2, min_lr=1e-5
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    day_w = make_day_weights(
        fold["train"], ds.D, train_cfg.time_decay_halflife, compute_device
    )

    best_score, best_ic, best_tic = -np.inf, -np.inf, -np.inf
    best_state: dict[str, torch.Tensor] | None = None
    best_ep, wait, start_ep = 0, 0, 1
    hist: list[dict[str, float]] = []

    if resume_state_path is not None and resume_state_path.exists():
        st = torch.load(resume_state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model_state"])
        opt.load_state_dict(st["opt_state"])
        sched.load_state_dict(st["sched_state"])
        best_score = float(st["best_score"])
        best_ic = float(st["best_ic"])
        best_tic = float(st["best_tic"])
        best_ep = int(st["best_ep"])
        wait = int(st["wait"])
        best_state = st["best_state"]
        hist = list(st["hist"])
        start_ep = int(st["epoch"]) + 1

    for epoch in range(start_ep, train_cfg.max_epochs + 1):
        t_ep = time.perf_counter()
        if compute_device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(compute_device)
        model.train()
        tot_loss = 0.0
        nb = 0
        nonfinite_batches = 0
        max_grad_norm = 0.0

        for b_idx, b in enumerate(
            iter_batches(
                ds,
                fold["train"],
                target_key=str(exp_cfg["target"]),
                eval_key=str(exp_cfg["eval_target"]),
                batch_size=train_cfg.batch_dates,
                lookback=data_cfg.lookback,
                max_missing=data_cfg.max_missing,
                shuffle=True,
                sub_k=train_cfg.train_subsample,
                batch_device=compute_device,
            )
        ):
            if max_train_batches is not None and b_idx >= max_train_batches:
                break
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_ok, dtype=amp_dtype):
                scores = model(b["x"], b["mask"], b["mkt"])
            # Soft-Spearman ranking loss ALWAYS runs in float32 for numerical safety
            loss = compute_spearman_loss(
                scores.float(),
                b["y_train"],
                b["y_train_mask"],
                day_w[b["date_index"]],
                min_stocks=train_cfg.min_stocks,
                tau=train_cfg.soft_tau,
            )
            if not torch.isfinite(loss):
                nonfinite_batches += 1
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = float(nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            if not math.isfinite(gn):
                nonfinite_batches += 1
                opt.zero_grad(set_to_none=True)
                scaler.update()
                continue
            max_grad_norm = max(max_grad_norm, gn)
            scaler.step(opt)
            scaler.update()
            tot_loss += float(loss.detach())
            nb += 1

        val_m = evaluate_stage1_indices(
            model, ds, fold["val"], exp_cfg, data_cfg, train_cfg, compute_device, amp_ok
        )
        ep_sec = time.perf_counter() - t_ep
        gpu_mb = (
            float(torch.cuda.max_memory_allocated(compute_device) / 1e6)
            if compute_device.type == "cuda"
            else 0.0
        )
        row_h = {
            "epoch": float(epoch),
            "train_loss": tot_loss / max(nb, 1),
            "val_ic": val_m["rank_ic"],
            "val_tail_ic": val_m["tail_ic"],
            "val_score": val_m["composite_score"],
            "val_top_hit": val_m["top_hit"],
            "val_bot_hit": val_m["bot_hit"],
            "lr": float(opt.param_groups[0]["lr"]),
            "max_grad_norm": round(max_grad_norm, 4),
            "nonfinite_batches": float(nonfinite_batches),
            "n_train_batches": float(nb),
            "epoch_sec": round(ep_sec, 2),
            "gpu_peak_mb": round(gpu_mb, 1),
        }
        hist.append(row_h)
        sched.step(val_m["composite_score"])

        if val_m["composite_score"] > best_score:
            best_score = val_m["composite_score"]
            best_ic = val_m["rank_ic"]
            best_tic = val_m["tail_ic"]
            best_ep = epoch
            wait = 0
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        else:
            wait += 1

        if resume_state_path is not None:
            resume_state_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "opt_state": opt.state_dict(),
                    "sched_state": sched.state_dict(),
                    "best_score": best_score,
                    "best_ic": best_ic,
                    "best_tic": best_tic,
                    "best_ep": best_ep,
                    "wait": wait,
                    "best_state": best_state,
                    "hist": hist,
                },
                resume_state_path,
            )

        if wait >= train_cfg.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    if resume_state_path is not None and resume_state_path.exists():
        resume_state_path.unlink()

    summary = {
        "best_epoch": int(best_ep),
        "best_val_ic": float(best_ic),
        "best_val_tail_ic": float(best_tic),
        "best_val_score": float(best_score),
        "epochs_completed": len(hist),
    }
    return model, summary, hist


@torch.no_grad()
def predict_stage1_indices(
    model: HybridLstmTfm,
    ds: PreparedAlphaDataset,
    indices: np.ndarray,
    exp_cfg: dict[str, Any],
    data_cfg: DataConfig,
    train_cfg: TrainConfig,
    compute_device: torch.device,
    use_amp: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Generate cross-sectional scores and MASTER gate alpha via CPU-to-GPU streaming."""
    model.eval()
    amp_ok = use_amp and compute_device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (amp_ok and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    S, M_, Y1, YM1, YE, YME, T, A = [], [], [], [], [], [], [], []
    for b in iter_batches(
        ds,
        indices,
        target_key=str(exp_cfg["target"]),
        eval_key=str(exp_cfg["eval_target"]),
        batch_size=train_cfg.batch_dates,
        lookback=data_cfg.lookback,
        max_missing=data_cfg.max_missing,
        batch_device=compute_device,
    ):
        with torch.amp.autocast("cuda", enabled=amp_ok, dtype=amp_dtype):
            sc, al = model(b["x"], b["mask"], b["mkt"], return_alpha=True)
        S.append(sc.float().cpu())
        M_.append(b["mask"].cpu())
        Y1.append(b["y_1d"].cpu())
        YM1.append(b["y_1d_mask"].cpu())
        YE.append(b["y_eval"].cpu())
        YME.append(b["y_eval_mask"].cpu())
        T.append(b["date_index"].cpu())
        A.append(al.float().cpu())
    return (
        torch.cat(S),
        torch.cat(M_),
        torch.cat(Y1),
        torch.cat(YM1),
        torch.cat(YE),
        torch.cat(YME),
        torch.cat(T).numpy(),
        torch.cat(A).numpy(),
    )


def validate_stage1_predictions_df(df: pd.DataFrame, head_name: str) -> dict[str, Any]:
    """Assert required prediction columns, key uniqueness, finite scores, and coverage."""
    req_cols = ["date", "security_id", "score", "label", "fold"]
    missing = [c for c in req_cols if c not in df.columns]
    if missing:
        raise ValueError(f"[{head_name}] Missing prediction columns: {missing}")
    if len(df) == 0:
        raise ValueError(f"[{head_name}] Empty prediction DataFrame")
    dup = int(df.duplicated(subset=["date", "security_id"]).sum())
    if dup > 0:
        raise ValueError(f"[{head_name}] Found {dup} duplicate (date, security_id) rows")
    sc = df["score"].to_numpy(dtype=np.float64)
    n_nan_sc = int((~np.isfinite(sc)).sum())
    if n_nan_sc > 0:
        raise ValueError(f"[{head_name}] Found {n_nan_sc} non-finite prediction scores")
    lbl = df["label"].to_numpy(dtype=np.float64)
    return {
        "head": head_name,
        "n_rows": len(df),
        "n_dates": int(pd.to_datetime(df["date"]).nunique()),
        "n_securities": int(df["security_id"].nunique()),
        "score_mean": round(float(np.mean(sc)), 5),
        "score_std": round(float(np.std(sc)), 5),
        "score_min": round(float(np.min(sc)), 4),
        "score_max": round(float(np.max(sc)), 4),
        "label_nan_pct": round(float(np.isnan(lbl).mean() * 100.0), 4),
    }


def run_stage1_head_walk_forward(
    head_name: str,
    ds: PreparedAlphaDataset,
    out_dir: Path,
    ckpt_dir: Path,
    compute_device: torch.device,
    data_cfg: DataConfig,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    run_mode: str = "full_2011_2024",
    n_seeds: int = 1,
    resume: bool = True,
    use_amp: bool = False,
    deterministic: bool = False,
    max_train_batches: int | None = None,
    smoke_fold_idx: int = 1,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train & predict one Stage 1 head (raw_t1, risk_t1, or risk_t5) across verified folds."""
    exp_cfg = EXPERIMENT_SPECS[head_name]
    folds = build_and_verify_stage1_folds(
        ds.decision_indices,
        ds.calendar,
        horizon=int(exp_cfg["horizon"]),
        purge=int(exp_cfg["purge"]),
        data_cfg=data_cfg,
        train_cfg=train_cfg,
        run_mode=run_mode,
        smoke_fold_idx=smoke_fold_idx,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    assert ds.schema_manifests is not None, "PreparedAlphaDataset missing schema_manifests"

    frames: list[pd.DataFrame] = []
    alpha_frames: list[pd.DataFrame] = []
    fold_logs: list[dict[str, Any]] = []
    ckpt_records: dict[str, str] = {}

    for f in folds:
        fname = str(f["name"])
        ppath = out_dir / f"preds_{head_name}_{fname}.parquet"
        apath = out_dir / f"alpha_{head_name}_{fname}.parquet"
        hpath = out_dir / f"hist_{head_name}_{fname}.json"
        ckpt0 = ckpt_dir / f"model_{head_name}_{fname}_seed{train_cfg.seed}.pt"

        if resume and ppath.exists() and ckpt0.exists():
            # Verify schema compatibility before resuming
            load_and_verify_stage1_checkpoint(
                ckpt0,
                expected_feature_sha256=ds.schema_manifests["feature_schema"]["schema_sha256"],
                expected_target_sha256=ds.schema_manifests["target_schema"]["schema_sha256"],
                expected_universe_sha256=ds.schema_manifests["universe_schema"]["schema_sha256"],
                device="cpu",
            )
            df_f = pd.read_parquet(ppath)
            frames.append(df_f)
            if apath.exists():
                alpha_frames.append(pd.read_parquet(apath))
            ckpt_records[str(ckpt0.name)] = file_sha256(ckpt0)
            fold_logs.append(
                {
                    "head": head_name,
                    "fold": fname,
                    "governance_period": f["governance_period"],
                    "resumed": True,
                    "test_start": f["test_start_date"],
                    "test_end": f["test_end_date"],
                }
            )
            print(f"  [{head_name}] {fname} resumed (schema-verified ckpt + preds)")
            continue

        t_f = time.perf_counter()
        acc = alpha_acc = None
        m = y1 = ym1 = ye = yme = t_idx = None
        val_ics, val_tics, best_eps = [], [], []
        hist0: list[dict[str, float]] = []

        for s in range(n_seeds):
            seed_s = train_cfg.seed + s
            resume_ep_path = ckpt_dir / f"_inprogress_{head_name}_{fname}_seed{seed_s}.pt"
            model, summ, hist = train_one_fold_stage1(
                ds=ds,
                fold=f,
                exp_cfg=exp_cfg,
                seed=seed_s,
                compute_device=compute_device,
                data_cfg=data_cfg,
                model_cfg=model_cfg,
                train_cfg=train_cfg,
                use_amp=use_amp,
                deterministic=deterministic,
                resume_state_path=resume_ep_path if resume else None,
                max_train_batches=max_train_batches,
            )
            if s == 0:
                hist0 = hist

            ckpt_path = ckpt_dir / f"model_{head_name}_{fname}_seed{seed_s}.pt"
            ckpt_sha = save_stage1_checkpoint(
                model=model,
                path=ckpt_path,
                model_cfg=model_cfg,
                data_cfg=data_cfg,
                schema_manifests=ds.schema_manifests,
                meta={
                    "head_name": head_name,
                    "fold": fname,
                    "governance_period": f["governance_period"],
                    "run_mode": run_mode,
                    "seed": seed_s,
                    "exp_cfg": exp_cfg,
                    **summ,
                    "train_start": f["train_start_date"],
                    "train_end": f["train_end_date"],
                    "val_start": f["val_start_date"],
                    "val_end": f["val_end_date"],
                    "test_start": f["test_start_date"],
                    "test_end": f["test_end_date"],
                    "provenance": provenance or {},
                },
            )
            ckpt_records[str(ckpt_path.name)] = ckpt_sha

            sc, m, y1, ym1, ye, yme, t_idx, al = predict_stage1_indices(
                model,
                ds,
                f["test"],
                exp_cfg,
                data_cfg,
                train_cfg,
                compute_device,
                use_amp=use_amp,
            )
            sc_z = cross_sectional_zscore(sc, m)
            acc = sc_z if acc is None else acc + sc_z
            alpha_acc = al if alpha_acc is None else alpha_acc + al
            val_ics.append(summ["best_val_ic"])
            val_tics.append(summ["best_val_tail_ic"])
            best_eps.append(summ["best_epoch"])
            del model
            if compute_device.type == "cuda":
                torch.cuda.empty_cache()

        assert acc is not None and alpha_acc is not None
        assert m is not None and y1 is not None and ym1 is not None
        assert ye is not None and yme is not None and t_idx is not None
        acc /= n_seeds
        alpha_acc /= n_seeds

        test_ic = float(daily_rank_ic(acc, ye, yme, train_cfg.min_stocks).mean())
        test_tic = float(
            daily_tail_ic(acc, ye, yme, q=train_cfg.tail_q, min_stocks=train_cfg.min_stocks).mean()
        )
        mm, yy, yym = m.numpy(), y1.numpy(), ym1.numpy()
        rows, sl = np.nonzero(mm)
        t_rows = t_idx[rows]
        df_f = pd.DataFrame(
            {
                "date": ds.calendar[t_rows],
                "security_id": ds.active_ids[ds.slots[t_rows, sl]],
                "score": acc.numpy()[rows, sl].astype(np.float32),
                "label": np.where(yym[rows, sl], yy[rows, sl], np.nan).astype(np.float32),
                "fold": fname,
            }
        )
        validate_stage1_predictions_df(df_f, f"{head_name}:{fname}")
        df_f.to_parquet(ppath, index=False)

        adf = pd.DataFrame(alpha_acc, columns=list(ds.features))
        adf.insert(0, "date", ds.calendar[t_idx])
        adf.to_parquet(apath, index=False)
        hpath.write_text(json.dumps(hist0, indent=2), encoding="utf-8")

        frames.append(df_f)
        alpha_frames.append(adf)
        elapsed = time.perf_counter() - t_f
        fold_logs.append(
            {
                "head": head_name,
                "fold": fname,
                "governance_period": f["governance_period"],
                "resumed": False,
                "train_start": f["train_start_date"],
                "train_end": f["train_end_date"],
                "val_start": f["val_start_date"],
                "val_end": f["val_end_date"],
                "test_start": f["test_start_date"],
                "test_end": f["test_end_date"],
                "val_ic": round(float(np.mean(val_ics)), 5),
                "val_tail_ic": round(float(np.mean(val_tics)), 5),
                "test_o2o_ic": round(test_ic, 5),
                "test_o2o_tail_ic": round(test_tic, 5),
                "best_epoch": best_eps[0],
                "elapsed_sec": round(elapsed, 1),
            }
        )
        print(
            f"  [{head_name}] {fname} [{f['governance_period']}] "
            f"val[IC={np.mean(val_ics):+.4f}, Tail={np.mean(val_tics):+.4f}] | "
            f"test_O2O[IC={test_ic:+.4f}, Tail={test_tic:+.4f}] | ep={best_eps} | {elapsed:.1f}s"
        )

    preds_all = pd.concat(frames, ignore_index=True)
    pred_stats = validate_stage1_predictions_df(preds_all, head_name)
    preds_all.to_parquet(out_dir / f"predictions_{head_name}.parquet", index=False)

    alpha_df = None
    if alpha_frames:
        alpha_df = pd.concat(alpha_frames, ignore_index=True)
        alpha_df["date"] = pd.to_datetime(alpha_df["date"])
        alpha_df = alpha_df.sort_values("date").drop_duplicates("date").set_index("date")
        alpha_df.to_parquet(out_dir / f"gate_alpha_{head_name}.parquet")

    return {
        "head": head_name,
        "predictions": preds_all,
        "prediction_stats": pred_stats,
        "alpha_df": alpha_df,
        "folds": folds,
        "fold_logs": fold_logs,
        "checkpoint_hashes": ckpt_records,
    }


def _perf_row(
    strategy: str,
    convention: str,
    period_label: str,
    bt: dict[str, Any],
    mask: np.ndarray,
    ann_days: float = 252.0,
) -> dict[str, Any]:
    rg = bt["gross"].loc[mask].dropna()
    rn = bt["net"].loc[mask].dropna()
    ra = bt["net_allin"].loc[mask].dropna()
    tr = bt["traded"].loc[mask].dropna()
    if len(rn) < 5:
        return {
            "Strategy": strategy,
            "Execution_Convention": convention,
            "Period": period_label,
            "N_Days": len(rn),
            "Gross_Sharpe": np.nan,
            "Net5_Sharpe": np.nan,
            "AllIn5_Sharpe": np.nan,
            "CAGR_Net5_Pct": np.nan,
            "CAGR_AllIn5_Pct": np.nan,
            "MDD_Net5_Pct": np.nan,
            "MDD_AllIn5_Pct": np.nan,
            "Daily_1Way_Turnover_Pct": np.nan,
            "Win_Rate_Net5_Pct": np.nan,
        }

    def _sh(s: pd.Series) -> float:
        sd = float(s.std(ddof=1))
        return float(s.mean() / sd * math.sqrt(ann_days)) if sd > 1e-12 else 0.0

    n_yrs = len(rn) / ann_days
    nav_n = (1.0 + rn.clip(lower=-0.95)).cumprod()
    nav_a = (1.0 + ra.clip(lower=-0.95)).cumprod()
    return {
        "Strategy": strategy,
        "Execution_Convention": convention,
        "Period": period_label,
        "N_Days": len(rn),
        "Gross_Sharpe": round(_sh(rg), 3),
        "Net5_Sharpe": round(_sh(rn), 3),
        "AllIn5_Sharpe": round(_sh(ra), 3),
        "CAGR_Net5_Pct": round(float((nav_n.iloc[-1] ** (1.0 / n_yrs) - 1.0) * 100.0), 2),
        "CAGR_AllIn5_Pct": round(float((nav_a.iloc[-1] ** (1.0 / n_yrs) - 1.0) * 100.0), 2),
        "MDD_Net5_Pct": round(float(compounded_dd_episodes(rn)["Comp_MaxDD(%)"]), 2),
        "MDD_AllIn5_Pct": round(float(compounded_dd_episodes(ra)["Comp_MaxDD(%)"]), 2),
        "Daily_1Way_Turnover_Pct": round(float(tr.mean() * 50.0), 2),
        "Win_Rate_Net5_Pct": round(float((rn > 0).mean() * 100.0), 1),
    }


def evaluate_stage1_predictions_and_r6(
    preds_map: dict[str, pd.DataFrame],
    cache: dict[str, Any],
    warehouse_path: Path,
    out_dir: Path,
    warmup_days: int | None = None,
    pca_window: int = 252,
    run_tca_scenarios: bool = True,
) -> dict[str, Any]:
    """Evaluate retrained Stage 1 predictions and build exact R6_ENS_Core4_InVT_ERC.

    Evaluates under Next-Open (canonical primary), Delayed Close (stress test),
    and MOC (theoretical upper bound ONLY), using Active-Only Dense Causal EWMA
    PCA-40 and canonical DuckDB ``silver.v_prices`` return panels.
    """
    for req_head in STAGE1_REQUIRED_HEADS:
        if req_head not in preds_map:
            raise KeyError(
                f"R6 evaluation requires all 3 Stage 1 heads {STAGE1_REQUIRED_HEADS}; missing {req_head!r}"
            )
        validate_stage1_predictions_df(preds_map[req_head], req_head)

    out_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = out_dir / "r6_evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    # Align canonical date x security grid across all 3 heads
    base_df = preds_map["raw_t1"].copy()
    base_df["date"] = pd.to_datetime(base_df["date"])
    dates = pd.DatetimeIndex(sorted(base_df["date"].unique()))
    sec_ids = np.sort(
        np.unique(
            np.concatenate(
                [preds_map[h]["security_id"].unique().astype(np.int64) for h in STAGE1_REQUIRED_HEADS]
            )
        )
    )
    fold_ser = (
        base_df.groupby("date")["fold"].first().reindex(dates)
    )

    scores: dict[str, pd.DataFrame] = {}
    for h in STAGE1_REQUIRED_HEADS:
        dfh = preds_map[h].copy()
        dfh["date"] = pd.to_datetime(dfh["date"])
        scores[h] = (
            dfh.pivot(index="date", columns="security_id", values="score")
            .reindex(index=dates, columns=sec_ids)
            .astype(np.float64)
        )

    # Pull strictly lagged t-1 risk matrices & PIT SCD2 sectors from cache
    cal = pd.to_datetime(cache["calendar"]).to_numpy()
    act_ids = np.asarray(cache["active_ids"], dtype=np.int64)
    feats = list(cache["FEATURES"])
    X = cache["X_dense"]
    cal_idx = np.searchsorted(cal, dates.to_numpy())
    id_idx = np.searchsorted(act_ids, sec_ids)

    def _lag(fname: str) -> np.ndarray:
        fi = feats.index(fname)
        return X[np.ix_(cal_idx - 1, id_idx, [fi])][:, :, 0].astype(np.float64)

    vol20 = _lag("vol_20")
    vol60 = _lag("vol_60")
    sig_np = np.maximum(np.maximum(vol20, vol60), DataConfig().vol_floor)
    bet_np = _lag("beta_60")
    ldv_raw = _lag("log_dollar_volume_20")
    adv_np = np.expm1(np.clip(ldv_raw, 0.0, 28.0)).clip(min=1e6)
    ldv_np = np.log1p(np.maximum(np.nan_to_num(adv_np, nan=50e6), 1e6))
    sectors = cache["sectors_pit"][np.ix_(cal_idx, id_idx)]

    # Canonical execution return panels from warehouse (Next-Open, Delayed, MOC)
    exec_panels = build_execution_return_panels(
        warehouse_path=warehouse_path,
        dates=dates,
        security_ids=sec_ids,
        horizons=(1, 5),
    )

    # 1. Prediction quality across Next-Open, Delayed, and MOC by period, year, and fold
    pred_ic_rows: list[dict[str, Any]] = []
    pred_fold_rows: list[dict[str, Any]] = []
    def _append_ic_row(
        h_nm: str,
        nat_h: int,
        cv: str,
        plbl: str,
        idx_m: pd.Index,
        ric_s: pd.Series,
        pic_s: pd.Series,
        tic_s: pd.Series,
    ) -> None:
        r_sub = ric_s.reindex(idx_m).dropna()
        p_sub = pic_s.reindex(idx_m).dropna()
        t_sub = tic_s.reindex(idx_m).dropna()
        if len(r_sub) == 0:
            return
        sd_r = float(r_sub.std(ddof=1)) if len(r_sub) > 1 else np.nan
        pred_ic_rows.append(
            {
                "Head": h_nm,
                "Horizon": nat_h,
                "Execution_Convention": cv,
                "Period": plbl,
                "Rank_IC": round(float(r_sub.mean()), 5),
                "Pearson_IC": round(float(p_sub.mean()), 5),
                "Tail_IC_5pct": round(float(t_sub.mean()), 5) if len(t_sub) else np.nan,
                "Rank_ICIR": round(float(r_sub.mean() / sd_r * math.sqrt(252.0)), 3)
                if (sd_r and np.isfinite(sd_r) and sd_r > 1e-12)
                else np.nan,
                "Pos_Days_Pct": round(float((r_sub > 0).mean() * 100.0), 1),
                "N_Days": len(r_sub),
            }
        )

    for h_name, native_h in (("raw_t1", 1), ("risk_t1", 1), ("risk_t5", 5)):
        sc_df = scores[h_name]
        for conv in ("next_open", "delayed_close", "moc_theoretical"):
            r_mat = exec_panels.multiday_matrix(conv, native_h)
            r_df = pd.DataFrame(r_mat, index=dates, columns=sec_ids)
            ric = sc_df.corrwith(r_df, axis=1, method="spearman").dropna()
            pic = sc_df.corrwith(r_df, axis=1, method="pearson").dropna()
            # Tail IC (top/bottom 5% predicted score tails)
            rk_pct = sc_df.rank(axis=1, pct=True)
            tail_mask = (rk_pct >= 0.95) | (rk_pct <= 0.05)
            tic = (
                sc_df.where(tail_mask)
                .corrwith(r_df.where(tail_mask), axis=1, method="spearman")
                .dropna()
            )

            _append_ic_row(h_name, native_h, conv, "All_Evaluated", dates, ric, pic, tic)
            dev_idx = dates[(dates >= "2011-01-01") & (dates <= "2020-12-31")]
            con_idx = dates[(dates >= "2021-01-01") & (dates <= "2024-12-31")]
            if len(dev_idx):
                _append_ic_row(h_name, native_h, conv, "Dev_2011_2020", dev_idx, ric, pic, tic)
            if len(con_idx):
                _append_ic_row(
                    h_name,
                    native_h,
                    conv,
                    "Contaminated_Diagnostic_2021_2024",
                    con_idx,
                    ric,
                    pic,
                    tic,
                )
            for yr in sorted(dates.year.unique()):
                _append_ic_row(
                    h_name, native_h, conv, f"Year_{yr}", dates[dates.year == yr], ric, pic, tic
                )

            if conv == "next_open":
                for fl in sorted(fold_ser.dropna().unique()):
                    fl_idx = dates[fold_ser == fl]
                    r_sub = ric.reindex(fl_idx).dropna()
                    t_sub = tic.reindex(fl_idx).dropna()
                    pred_fold_rows.append(
                        {
                            "Head": h_name,
                            "Fold": str(fl),
                            "NextOpen_Rank_IC": round(float(r_sub.mean()), 5) if len(r_sub) else np.nan,
                            "NextOpen_Tail_IC": round(float(t_sub.mean()), 5) if len(t_sub) else np.nan,
                            "N_Days": len(r_sub),
                        }
                    )

    pred_ic_df = pd.DataFrame(pred_ic_rows)
    pred_fold_df = pd.DataFrame(pred_fold_rows)
    pred_ic_df.to_csv(eval_dir / "prediction_ic_summary.csv", index=False)
    pred_fold_df.to_csv(eval_dir / "prediction_ic_by_fold.csv", index=False)

    # 2. Construct exact R6 composite signal Kal3 & Active-Only Dense Causal EWMA PCA-40
    z_raw = xs_zscore(scores["raw_t1"])
    z_r1 = xs_zscore(scores["risk_t1"])
    z_r5 = xs_zscore(scores["risk_t5"])
    z_kal3 = (
        0.50 * z_r5
        + 0.35 * causal_kalman_panel(z_r1, q_ratio=0.30, phi=0.88, adaptive_phi=True)
        + 0.15 * causal_kalman_panel(z_raw, q_ratio=0.30, phi=0.88, adaptive_phi=True)
    )

    eff_pca_win = min(pca_window, max(40, len(dates) // 2))
    active_mask = np.isfinite(z_kal3.to_numpy(dtype=np.float64))
    pca_cache, _pca_diag = precompute_causal_active_ewma_pca(
        exec_panels.ret_moc_1d,
        active_mask=active_mask,
        n_pca=40,
        window=eff_pca_win,
        rebal=21,
        halflife=max(20.0, eff_pca_win / 2.0),
    )

    r_drift_no = np.nan_to_num(exec_panels.ret_next_open_1d, nan=0.0)

    def _admm(**kw: Any) -> np.ndarray:
        return solve_factor_risk_admm(
            z_kal3, sig_np, bet_np, sectors, r_drift_no, adv_np=adv_np, **kw
        )

    sleeves: dict[str, np.ndarray] = {
        "R2_DZ0_Kal3_InVT4_L1_5bp": _admm(l1_cost_bps=5.0, vol_target_ann=0.04),
        "R3_DZ0_Kal3+Sz_InVT4_L1_5bp": _admm(
            extra_neutral_mats=[ldv_np], l1_cost_bps=5.0, vol_target_ann=0.04
        ),
        "R4_SPCA30_Kal3+Sz_InVT4_L1_5bp": _admm(
            pca_cache=pca_cache,
            n_pca=30,
            pca_risk_mult=0.25,
            idio_var_frac=0.75,
            extra_neutral_mats=[ldv_np],
            l1_cost_bps=5.0,
            vol_target_ann=0.04,
        ),
        "R5_PCA40_Kal3+Sz_InVT4_L1_4.5bp": _admm(
            pca_cache=pca_cache,
            n_pca=40,
            pca_risk_mult=1.0,
            idio_var_frac=0.35,
            extra_neutral_mats=[ldv_np],
            l1_cost_bps=4.5,
            vol_target_ann=0.04,
        ),
    }

    # Causal Next-Open 5bps Net ERC consolidation matching R6_ENS_Core4_InVT_ERC
    bt_cfg = PortfolioBacktestConfig()
    eff_warmup = (
        warmup_days
        if warmup_days is not None
        else (bt_cfg.warmup_days if len(dates) > bt_cfg.warmup_days + 40 else max(20, len(dates) // 4))
    )
    r5_next_open_pool = pd.DataFrame(
        {
            k: backtest_execution_convention(
                W, exec_panels.ret_next_open_1d, dates, convention="next_open", cost_bps=5.0
            )["net"].fillna(0.0)
            for k, W in sleeves.items()
        },
        index=dates,
    )
    sch_core4 = causal_wf_schedule(
        r5_next_open_pool[list(R6_CORE4_SLEEVES)],
        dates,
        lambda X_w, _wp, _t: solve_erc(ledoit_wolf_cov(X_w), w_max=0.45),
        warmup=eff_warmup,
        purge=bt_cfg.purge_days,
        ema_alpha=0.40,
        hyst_tau=0.02,
    )
    W_r6 = consolidate_positions(sch_core4, sleeves)
    sleeves["v27_R6_ENS_Core4_InVT_ERC"] = W_r6

    # Save R6 weights & schedule into experiment directory (never touches historical outputs)
    ti, si = np.nonzero(np.abs(W_r6) > 1e-8)
    pd.DataFrame(
        {"date": dates[ti], "security_id": sec_ids[si], "weight": W_r6[ti, si].astype(np.float32)}
    ).to_parquet(eval_dir / "weights_v27_R6_ENS_Core4_InVT_ERC.parquet", index=False)
    sch_core4.to_csv(eval_dir / "schedule_v27_R6_ENS_Core4_InVT_ERC.csv")

    # Fetch risk-free rate offline for financing cost calculation
    import duckdb

    rf_np = np.zeros(len(dates), dtype=np.float64)
    if warehouse_path.exists():
        con = duckdb.connect(str(warehouse_path), read_only=True)
        try:
            df_rf = con.sql(
                f"SELECT date::DATE AS dt, rf::DOUBLE AS rf FROM silver.market_factor "
                f"WHERE date BETWEEN DATE '{dates[0].date()}' AND DATE '{dates[-1].date()}'"
            ).df()
            if len(df_rf):
                df_rf["dt"] = pd.to_datetime(df_rf["dt"])
                rf_np = (
                    df_rf.set_index("dt")["rf"].reindex(dates).ffill().fillna(0.0).to_numpy(dtype=np.float64)
                )
        finally:
            con.close()

    # 3. Portfolio evaluation across Next-Open (primary), Delayed Close (stress), MOC (theoretical)
    port_rows: list[dict[str, Any]] = []
    convs: tuple[ExecutionConvention, ...] = ("next_open", "delayed_close", "moc_theoretical")
    post_warmup = np.arange(len(dates)) >= eff_warmup
    m_dev = post_warmup & (dates >= "2011-01-01") & (dates <= "2020-12-31")
    m_con = post_warmup & (dates >= "2021-01-01") & (dates <= "2024-12-31")

    for sname, W_cur in sleeves.items():
        for conv in convs:
            bt5 = backtest_execution_convention(
                W=W_cur,
                ret_panel=exec_panels.daily_matrix(conv),
                dates=dates,
                convention=conv,
                cost_bps=5.0,
                adv20_np=adv_np,
                sigma_np=sig_np,
                rf_np=rf_np,
            )
            port_rows.append(_perf_row(sname, conv, "Full_PostWarmup", bt5, post_warmup))
            if int(m_dev.sum()) >= 5:
                port_rows.append(_perf_row(sname, conv, "Dev_2011_2020", bt5, m_dev))
            if int(m_con.sum()) >= 5:
                port_rows.append(
                    _perf_row(sname, conv, "Contaminated_Diagnostic_2021_2024", bt5, m_con)
                )
            if sname == "v27_R6_ENS_Core4_InVT_ERC" and conv == "next_open":
                for yr in sorted(dates.year.unique()):
                    ym = post_warmup & (dates.year == yr)
                    if int(ym.sum()) >= 5:
                        port_rows.append(_perf_row(sname, conv, f"Year_{yr}", bt5, ym))
                for fl in sorted(fold_ser.dropna().unique()):
                    fm = post_warmup & (fold_ser == fl).to_numpy()
                    if int(fm.sum()) >= 5:
                        port_rows.append(_perf_row(sname, conv, f"Fold_{fl}", bt5, fm))

    port_df = pd.DataFrame(port_rows)
    port_df.to_csv(eval_dir / "r6_portfolio_execution_comparison.csv", index=False)

    # 4. Transparent Next-Open TCA Scenario Sensitivity (Gate 5)
    tca_df = pd.DataFrame()
    if run_tca_scenarios and warehouse_path.exists() and int(post_warmup.sum()) >= 10:
        causal_hs_bps, _, _ = build_causal_crsp_half_spread_panel(
            warehouse_path=warehouse_path, dates=dates, security_ids=sec_ids
        )
        tca_df = evaluate_tca_scenarios(
            strategy_name="v27_R6_ENS_Core4_InVT_ERC",
            W=W_r6,
            ret_panel=exec_panels.ret_next_open_1d,
            dates=dates,
            convention="next_open",
            adv20_np=adv_np,
            sigma_np=sig_np,
            rf_np=rf_np,
            causal_half_spread_bps=causal_hs_bps,
            warmup_days=eff_warmup,
            scenarios=DEFAULT_TCA_SCENARIOS,
        )
        tca_df.to_csv(eval_dir / "r6_tca_scenario_sensitivity.csv", index=False)

    return {
        "prediction_ic_df": pred_ic_df,
        "prediction_fold_df": pred_fold_df,
        "portfolio_df": port_df,
        "tca_df": tca_df,
        "eval_dir": eval_dir,
        "warmup_days_used": eff_warmup,
        "convention_specs": CONVENTION_SPECS,
    }


def train_final_refit_head(
    head_name: str,
    ds: PreparedAlphaDataset,
    ckpt_dir: Path,
    compute_device: torch.device,
    data_cfg: DataConfig,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    use_amp: bool = False,
    deterministic: bool = False,
    resume: bool = True,
    max_train_batches: int | None = None,
    provenance: dict[str, Any] | None = None,
) -> tuple[Path, str, dict[str, Any]]:
    """Optional final refit mode explicitly separated from development walk-forward folds.

    Trains on history through ``data_cfg.test_end`` with purged last ``val_days``
    for early stopping. Never described as an untouched holdout.
    """
    assert ds.schema_manifests is not None
    exp_cfg = EXPERIMENT_SPECS[head_name]
    purge = int(exp_cfg["purge"])
    horizon = int(exp_cfg["horizon"])
    out_ckpt = ckpt_dir / f"final_refit_{head_name}_seed{train_cfg.seed}.pt"

    if resume and out_ckpt.exists():
        _, payload = load_and_verify_stage1_checkpoint(
            out_ckpt,
            expected_feature_sha256=ds.schema_manifests["feature_schema"]["schema_sha256"],
            expected_target_sha256=ds.schema_manifests["target_schema"]["schema_sha256"],
            expected_universe_sha256=ds.schema_manifests["universe_schema"]["schema_sha256"],
            device="cpu",
        )
        return out_ckpt, file_sha256(out_ckpt), dict(payload.get("meta", {}))

    d_dates = ds.calendar[ds.decision_indices]
    t1 = int(np.searchsorted(d_dates, np.datetime64(data_cfg.test_end, "D"), side="right"))
    hist_end = max(0, t1 - purge)
    val_start = max(0, hist_end - train_cfg.val_days)
    train_end = max(0, val_start - purge)
    tr_idx = ds.decision_indices[:train_end]
    va_idx = ds.decision_indices[val_start:hist_end]
    if int(tr_idx[-1]) + horizon >= int(va_idx[0]):
        raise ValueError(
            f"[final_refit:{head_name}] Train/Val Open-to-Open label overlap detected"
        )
    refit_fold = {"name": "final_refit", "train": tr_idx, "val": va_idx}
    model, summ, hist = train_one_fold_stage1(
        ds=ds,
        fold=refit_fold,
        exp_cfg=exp_cfg,
        seed=train_cfg.seed,
        compute_device=compute_device,
        data_cfg=data_cfg,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        use_amp=use_amp,
        deterministic=deterministic,
        max_train_batches=max_train_batches,
    )
    meta = {
        "head_name": head_name,
        "mode": "final_refit_separated_from_dev",
        "holdout_disclosure": "2021-2024 is contaminated diagnostic data; NEVER an untouched test set.",
        "seed": train_cfg.seed,
        "exp_cfg": exp_cfg,
        **summ,
        "train_start": str(ds.calendar[tr_idx[0]]),
        "train_end": str(ds.calendar[tr_idx[-1]]),
        "val_start": str(ds.calendar[va_idx[0]]),
        "val_end": str(ds.calendar[va_idx[-1]]),
        "provenance": provenance or {},
    }
    sha = save_stage1_checkpoint(
        model=model,
        path=out_ckpt,
        model_cfg=model_cfg,
        data_cfg=data_cfg,
        schema_manifests=ds.schema_manifests,
        meta=meta,
    )
    (ckpt_dir / f"hist_final_refit_{head_name}.json").write_text(
        json.dumps(hist, indent=2), encoding="utf-8"
    )
    del model
    if compute_device.type == "cuda":
        torch.cuda.empty_cache()
    return out_ckpt, sha, meta


def export_stage1_experiment_manifest(
    out_dir: Path,
    ckpt_dir: Path,
    warehouse_path: Path,
    cache_path: Path,
    schema_manifests: dict[str, Any],
    data_cfg: DataConfig,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    run_mode: str,
    provenance: dict[str, Any],
    head_results: dict[str, dict[str, Any]],
    final_refit_records: dict[str, dict[str, Any]] | None = None,
    integrity_audit: dict[str, Any] | None = None,
) -> Path:
    """Export complete SHA-256 experiment manifest into the versioned experiment directory."""
    pred_hashes = {}
    for h in head_results:
        p = out_dir / f"predictions_{h}.parquet"
        if p.exists():
            pred_hashes[p.name] = file_sha256(p)

    manifest = {
        "experiment_type": "stage1_phase0_controlled_retrain",
        "run_mode": run_mode,
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "provenance": provenance,
        "warehouse": {
            "path": str(warehouse_path),
            "size_bytes": warehouse_path.stat().st_size if warehouse_path.exists() else 0,
        },
        "cache_path": str(cache_path),
        "schema_manifests": schema_manifests,
        "configs": {
            "data_cfg": data_cfg.__dict__,
            "model_cfg": model_cfg.__dict__,
            "train_cfg": train_cfg.__dict__,
            "required_heads": list(STAGE1_REQUIRED_HEADS),
            "r6_core4_sleeves": list(R6_CORE4_SLEEVES),
        },
        "holdout_governance": {
            "2011_2020": "development_period",
            "2021_2024": "contaminated_diagnostic_never_untouched_holdout",
            "2025_2026_vendor": "secondary_non_crsp_parity_diagnostic_only",
            "prospective_paper_trading": "future_genuinely_unseen_holdout_not_in_notebook",
        },
        "integrity_audit": integrity_audit or {},
        "prediction_stats": {h: r["prediction_stats"] for h, r in head_results.items()},
        "prediction_hashes": pred_hashes,
        "fold_checkpoint_hashes": {
            h: r["checkpoint_hashes"] for h, r in head_results.items()
        },
        "final_refit_checkpoints": final_refit_records or {},
        "ckpt_dir": str(ckpt_dir),
    }
    mpath = out_dir / "experiment_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return mpath


def write_stage1_summary_markdown(
    out_dir: Path,
    run_mode: str,
    schema_manifests: dict[str, Any],
    provenance: dict[str, Any],
    head_results: dict[str, dict[str, Any]],
    eval_bundle: dict[str, Any],
    assertions_passed: bool,
) -> Path:
    """Write concise Stage 1 Phase 0 retraining experiment summary Markdown report."""
    f_sh = schema_manifests["feature_schema"]
    t_sh = schema_manifests["target_schema"]
    u_sh = schema_manifests["universe_schema"]

    def _md_table(df: pd.DataFrame) -> str:
        if df.empty:
            return "_No rows available for this run mode._"
        cols = [str(c) for c in df.columns]
        hdr = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |"
        rows = [
            "| " + " | ".join(str(v) for v in row) + " |"
            for row in df.itertuples(index=False, name=None)
        ]
        return "\n".join([hdr, sep, *rows])

    fold_rows = [row for h in STAGE1_REQUIRED_HEADS if h in head_results for row in head_results[h]["fold_logs"]]
    fold_df = pd.DataFrame(fold_rows)
    pic_df = eval_bundle["prediction_ic_df"]
    pic_agg = pic_df[pic_df["Period"].isin(["All_Evaluated", "Dev_2011_2020", "Contaminated_Diagnostic_2021_2024"])]
    port_df = eval_bundle["portfolio_df"]
    port_agg = port_df[port_df["Period"].isin(["Full_PostWarmup", "Dev_2011_2020", "Contaminated_Diagnostic_2021_2024"])]
    tca_df = eval_bundle["tca_df"]

    lines = [
        "# Stage 1 Phase 0 Controlled Retraining — Experiment Summary",
        "",
        f"- **Run Mode:** `{run_mode}`",
        f"- **Validation Assertions Passed:** `{assertions_passed}`",
        f"- **Git Branch / Commit:** `{provenance.get('git_branch')}` @ `{provenance.get('git_commit')}` (dirty=`{provenance.get('git_dirty')}`)",
        f"- **Device / Runtime:** `{provenance.get('gpu_name')}` | Python `{provenance.get('python_version')}` | PyTorch `{provenance['packages'].get('torch')}`",
        "",
        "## 1. Scope, Schemas & Execution Definitions",
        f"- **Trained Heads (Stage 1 R6 dependencies):** `{list(STAGE1_REQUIRED_HEADS)}` (`HybridLstmTfm`, `hidden=64, lstm=2, tfm=2, heads=4, dropout=0.2, gate_temp=5.0`).",
        f"- **Feature Schema:** `{f_sh['schema_version']}` (`{f_sh['n_features']}` Phase 0 repaired OHLCV features + `{f_sh['market_context_dim']}` Stage 1 local OHLCV market context; cutoff `Close[t-1]`; SHA-256 `{f_sh['schema_sha256'][:16]}...`).",
        f"- **Target Schema:** `{t_sh['schema_version']}` (execution-aligned Open-to-Open: `Open[t] -> Open[t+1]` for `raw_t1`/`risk_t1`, `Open[t] -> Open[t+5]` for `risk_t5`; delisting settlement preserved; SHA-256 `{t_sh['schema_sha256'][:16]}...`).",
        f"- **Universe Schema:** `{u_sh['universe_version']}` (Russell-master-constrained DuckDB with `source='C'` / `2025-2026` & `spepro_*` quarantined, `SHRCD in {u_sh['allowed_shrcds']}`; SHA-256 `{u_sh['schema_sha256'][:16]}...`).",
        "- **Checkpoint Selection Rule:** Early stopping (`patience=4`) selecting best epoch by `Val RankIC + 0.50 * Val TailIC` on strictly purged validation splits (`purge=2` for 1d, `purge=6` for 5d, `embargo=5`).",
        "- **Holdout Governance:** `2011–2020` = development; `2021–2024` = **contaminated diagnostic period (NEVER an untouched holdout)**; `2025–2026` vendor data excluded from CRSP-parity evaluation.",
        "",
        "## 2. Fold Training Summary",
        _md_table(fold_df),
        "",
        "## 3. Prediction Quality Across Execution Conventions",
        _md_table(pic_agg),
        "",
        "## 4. R6 (`v27_R6_ENS_Core4_InVT_ERC`) & Core4 Execution Comparison",
        _md_table(port_agg),
        "",
        "## 5. Next-Open TCA Stress Sensitivity & Known Cost Limitations",
        _md_table(
            tca_df[
                [
                    "Scenario",
                    "Book_Size_USD",
                    "Median_PerSide_Cost_Bps",
                    "Borrow_Ann_Bps",
                    "Gross_Sharpe",
                    "Net_Linear_Sharpe",
                    "AllIn_Net_Sharpe",
                    "AllIn_CAGR_Pct",
                    "AllIn_MDD_Pct",
                    "Capacity_Status",
                ]
            ]
            if not tca_df.empty
            else pd.DataFrame()
        ),
        "",
        "## 6. Known Limitations",
        "- CRSP `BID/ASK` quotes are 4:00 PM ET closing quotes without L1 depth; opening-auction spreads and `$100M/$250M` capacity remain unverified without TAQ/SIP opening depth.",
        "- Short-borrow fee (`50 bps/yr` baseline / `100 bps/yr` stress) is an unverified flat proxy (stock-level historical borrow feeds absent from DuckDB).",
        "- Universe remains Russell-master-constrained within `russell1000.duckdb` (not full unrestricted CRSP).",
        "- Stage 2 (`S2_v1`), FF6, and 80 local PIT macro proxies are intentionally excluded from this Stage 1 experiment.",
        "",
    ]
    out_md = out_dir / "Stage1_Phase0_Retrain_Summary.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return out_md

