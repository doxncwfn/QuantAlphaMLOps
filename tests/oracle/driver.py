"""Subprocess entry point that calls v27 stage functions and dumps their outputs.

Usage: V27_CONFIG=<cfg> PYTHONPATH=oracles/v27_a5ad0d9 python driver.py <stage> <workdir>
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np


def _require_config() -> Path:
    # v27/config.py falls back to {} (all defaults, relative warehouse path) when the file is
    # missing, and would then read whatever data/warehouse/ the working directory holds.
    path = os.environ.get("V27_CONFIG")
    if not path:
        sys.exit("V27_CONFIG is not set: refusing to run v27 with its default config/v27.yaml")
    if not Path(path).is_file():
        sys.exit(f"V27_CONFIG={path} is not a file: refusing to run v27 with its defaults")
    return Path(path)


def _to_numpy(value):
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return value
    return None


def _dump(out: Path, arrays: dict, scalars: dict, lists: dict, **extra) -> None:
    out.mkdir(parents=True, exist_ok=True)
    meta = {"arrays": {}, "scalars": scalars, "lists": lists, **extra}
    for name, arr in arrays.items():
        np.save(out / f"{name}.npy", arr, allow_pickle=False)
        meta["arrays"][name] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))


def _fold_sizes(ds, data_cfg) -> list[dict]:
    """The folds v27 trains on, built exactly as v27/training/trainer.py::run_experiment does."""
    from v27.config import EXPERIMENT_SPECS, TrainConfig
    from v27.training.folds import build_walk_forward_folds

    train_cfg = TrainConfig()
    folds = build_walk_forward_folds(
        ds.decision_indices,
        ds.calendar,
        test_start=data_cfg.test_start,
        test_end=data_cfg.test_end,
        n_folds=data_cfg.n_folds,
        # risk_t5 has the longest purge, so its folds are the smallest of the three experiments.
        purge=int(EXPERIMENT_SPECS["risk_t5"]["purge"]),
        embargo=train_cfg.embargo,
        val_days=train_cfg.val_days,
    )
    return [{"name": f["name"], **{part: len(f[part]) for part in ("train", "val", "test")}} for f in folds]


def stage_dataset(workdir: Path) -> None:
    from v27.config import DataConfig
    from v27.data.warehouse_loader import build_or_load_dataset
    from v27.targets.target_builder import prepare_alpha_dataset

    data_cfg = DataConfig()
    cache = build_or_load_dataset(data_cfg=data_cfg, force_rebuild=True)
    ds = prepare_alpha_dataset(cache, data_cfg=data_cfg)
    arrays, scalars, lists = {}, {}, {}
    for key, value in cache.items():
        arr = _to_numpy(value)
        if arr is not None:
            arrays[key] = arr
        elif isinstance(value, (list, tuple)):
            lists[key] = [str(v) for v in value]
        elif isinstance(value, (int, float, str)):
            scalars[key] = value
    for key, value in vars(ds).items():
        if key == "Y_map":
            for target, tensor in value.items():
                arrays[f"Y_{target}"] = _to_numpy(tensor)
            continue
        arr = _to_numpy(value)
        if arr is not None:
            arrays[key] = arr
        elif isinstance(value, (int, float, str)):
            scalars[key] = value
    _dump(workdir / "out" / "dataset", arrays, scalars, lists, folds=_fold_sizes(ds, data_cfg))


def _capture_dataset_build(data_cfg):
    """Run v27's data stage and capture its intermediates, without editing any oracle file.

    - The loader calls `compute_34_stock_features` through its module global: a wrapper reads the
      loader's frame (full calendar, universe rows, dense prices, active ids) at that call.
    - A profile hook copies the locals of `compute_34_stock_features` and `build_market_features`
      on return (shared intermediates such as `r_mkt`, `prev_cl`, the pandas market frames, `mem`).
    """
    import v27.data.warehouse_loader as wl
    import v27.features.market_context as mc
    import v27.features.stock_features as sf
    from v27.targets.target_builder import prepare_alpha_dataset

    cap: dict = {}
    compute = wl.compute_34_stock_features

    def wrapped(*args, **kwargs):
        loc = sys._getframe(1).f_locals
        names = ("calendar", "all_ids", "first_idx", "last_idx", "refreshes", "u_rows", "active_ids", "mats")
        cap["loader"] = {n: loc[n] for n in names}
        return compute(*args, **kwargs)

    # torch.no_grad() wraps the feature function; its body is the __wrapped__ code object.
    feat_fn = getattr(sf.compute_34_stock_features, "__wrapped__", sf.compute_34_stock_features)
    targets = {feat_fn.__code__: "feat", mc.build_market_features.__code__: "mkt"}

    def profile(frame, event, arg):
        if event == "return" and frame.f_code in targets:
            cap[targets[frame.f_code]] = dict(frame.f_locals)

    wl.compute_34_stock_features = wrapped
    sys.setprofile(profile)
    try:
        cache = wl.build_or_load_dataset(data_cfg=data_cfg, force_rebuild=True)
        ds = prepare_alpha_dataset(cache, data_cfg=data_cfg)
    finally:
        sys.setprofile(None)
        wl.compute_34_stock_features = compute
    missing = {"loader", "feat", "mkt"} - cap.keys()
    if missing:
        raise RuntimeError(f"capture failed for {sorted(missing)}")
    return cache, ds, cap


def stage_dataset_trace(workdir: Path) -> None:
    """The arrays of notes-p1-v27-data-stage.md §8, which qam's data stage is compared with piece by piece."""
    from v27.config import DataConfig

    data_cfg = DataConfig()
    cache, ds, cap = _capture_dataset_build(data_cfg)
    loader, feat, mkt = cap["loader"], cap["feat"], cap["mkt"]

    calendar = loader["calendar"]
    first_idx, last_idx = int(loader["first_idx"]), int(loader["last_idx"])
    cut = max(0, first_idx - data_cfg.lookback)
    arrays = {
        "full_calendar": calendar,
        "all_ids": loader["all_ids"],
        "first_idx": np.int64(first_idx),
        "last_idx": np.int64(last_idx),
        "cut": np.int64(cut),
    }
    for field, mat in loader["mats"].items():
        arrays[f"prices_{field}"] = mat

    # u_rows holds (refresh date, until date, slot, sid, is_pad), top_k rows per refresh in slot order.
    refreshes = np.asarray(loader["refreshes"], dtype=np.int64)
    rows = loader["u_rows"]
    k = data_cfg.top_k
    if len(rows) != len(refreshes) * k:
        raise RuntimeError(f"{len(rows)} universe rows for {len(refreshes)} refreshes of {k} slots")
    r_dates = np.array([r[0] for r in rows[::k]], dtype="datetime64[D]")
    if not np.array_equal(r_dates, calendar[refreshes]):
        raise RuntimeError("universe refresh dates are not calendar[refreshes]")
    # v27 stores each validity end as a date; as a full-calendar row, the last one
    # (calendar[last_idx] + 1 day) becomes last_idx + 1.
    until_row = np.searchsorted(calendar, np.array([r[1] for r in rows[::k]], dtype="datetime64[D]"))
    if until_row[-1] != last_idx + 1:
        raise RuntimeError(f"last until row {until_row[-1]} != last_idx + 1 = {last_idx + 1}")
    arrays["u_refresh_row"] = refreshes
    arrays["u_until_row"] = until_row.astype(np.int64)
    arrays["u_sid"] = np.array([r[3] for r in rows], dtype=np.int64).reshape(len(refreshes), k)

    arrays["active_ids"] = cache["active_ids"]
    arrays["slots"] = cache["slots"]
    arrays["mem"] = mkt["mem"]

    x_full = _to_numpy(feat["X_gpu"])
    arrays["X_full"] = x_full
    for i, name in enumerate(cache["FEATURES"]):
        arrays[f"feat_{name}"] = np.ascontiguousarray(x_full[:, :, i])
    # r_mkt is one value per date, expanded over the columns.
    arrays["r_mkt"] = np.ascontiguousarray(_to_numpy(feat["r_mkt"])[:, 0])
    arrays["log_ret_raw"] = _to_numpy(feat["log_ret_raw"])
    arrays["Y_full"] = _to_numpy(feat["Y_gpu"])
    arrays["prev_cl"] = _to_numpy(feat["prev_cl"])

    arrays["mkt_base"] = mkt["base_df"].to_numpy()
    arrays["mkt_merged"] = mkt["merged"].to_numpy()
    arrays["mkt_mu"] = mkt["mu"].to_numpy()
    arrays["mkt_sd"] = mkt["sd"].to_numpy()

    arrays["Xn"] = _to_numpy(ds.Xn_g)
    arrays["M"] = _to_numpy(ds.M_g)
    for target, tensor in ds.Y_map.items():
        arrays[f"Y_{target}"] = _to_numpy(tensor)
    arrays["sigma_prev"] = ds.sigma_prev
    arrays["bad_cs"] = cache["bad_cs"]

    # feat_<name> are taken after inf→NaN; this records which raw features had inf cells before it.
    n_inf = {name: int(np.isinf(_to_numpy(t)).sum()) for name, t in feat["feat_dict"].items()}
    n_inf = {name: n for name, n in n_inf.items() if n}
    lists = {
        "FEATURES": list(cache["FEATURES"]),
        "mkt_base_columns": [str(c) for c in mkt["base_df"].columns],
        "mkt_merged_columns": [str(c) for c in mkt["merged"].columns],
    }
    scalars = {"first_idx": first_idx, "last_idx": last_idx, "cut": cut, "top_k": k, "lookback": data_cfg.lookback}
    _dump(workdir / "out" / "dataset_trace", arrays, scalars, lists, feature_inf_cells=n_inf)


def stage_units(workdir: Path) -> None:
    """v27's primitives on crafted inputs from workdir/units_in.npz.

    Keys are `<case>__<arg>`. Each case runs every primitive whose inputs it has, and each output is
    dumped as out/units/<case>__<output>.npy:
    - `x` [D,N] f32 and `windows` (ints): `gpu_rolling_stats(x, windows)` → `mean_<n>`, `std_<n>`, `cnt`;
      per n, `gpu_rolling_extrema(x, cnt, n)` → `max_<n>`, `min_<n>` and `gpu_rolling_skew` → `skew_<n>`;
      with `y` [D,N] f32 too, `gpu_rolling_corr_or_beta` → `corr_<n>`, `beta_<n>`.
    - `X` [D,N,F] f32 and `mem` [D,N] bool (optional `chunk`, `feature_clip`): `cs_normalize` →
      `rankgauss`, `robust` (fp16).
    - `tX` [D,N,F] f32, `tY` [D,N] f32 and `features` (F names): `build_targets_and_lagged_risk` →
      `raw_1d`, `risk_1d`, `raw_5d`, `risk_5d`, `sigma_prev`, `beta_prev`, `mom60_prev`.
    - P2 cases (notes-p2 §8.2): `ls_*` loss, `mt_*` metrics, `sel_*` selection score, `zs_*` z-score, `dw_*` day
      weights, `fo_*` folds, `md_*` model; see `_unit_loss`, `_unit_metrics`, `_unit_selection`, `_unit_zscore`,
      `_unit_day_weights`, `_unit_folds`, `_unit_model`.
    - P3 cases (notes-p3 §9.1): `pf_fn` names one portfolio primitive and `pf_<arg>` its inputs; see
      `_unit_portfolio`.

    workdir/units_args.json (optional, written by run_oracle) holds `threads`: torch.set_num_threads is called
    with it before any case. The `md_*` cases refuse to run without it (notes-p2 T18).
    """
    import torch
    from v27.features.normalizer import cs_normalize
    from v27.features.stock_features import (
        gpu_rolling_corr_or_beta,
        gpu_rolling_extrema,
        gpu_rolling_skew,
        gpu_rolling_stats,
    )
    from v27.targets.target_builder import build_targets_and_lagged_risk

    threads = _pin_threads(workdir, "units", required=False)
    cases: dict[str, dict[str, np.ndarray]] = {}
    with np.load(workdir / "units_in.npz", allow_pickle=False) as data:
        for key in data.files:
            case, arg = key.split("__", 1)
            cases.setdefault(case, {})[arg] = data[key]

    arrays = {}
    with torch.no_grad():
        for case, a in cases.items():
            out = {}
            if "x" in a:
                x = torch.from_numpy(a["x"])
                windows = tuple(int(n) for n in a["windows"])
                means, stds, cnt = gpu_rolling_stats(x, windows)
                out["cnt"] = cnt
                for n in windows:
                    out[f"mean_{n}"], out[f"std_{n}"] = means[n], stds[n]
                    out[f"max_{n}"], out[f"min_{n}"] = gpu_rolling_extrema(x, cnt, n)
                    out[f"skew_{n}"] = gpu_rolling_skew(x, n)
                    if "y" in a:
                        y = torch.from_numpy(a["y"])
                        out[f"corr_{n}"] = gpu_rolling_corr_or_beta(x, y, n, mode="corr")
                        out[f"beta_{n}"] = gpu_rolling_corr_or_beta(x, y, n, mode="beta")
            if "X" in a:
                kwargs = {}
                if "chunk" in a:
                    kwargs["chunk"] = int(a["chunk"])
                if "feature_clip" in a:
                    kwargs["feature_clip"] = float(a["feature_clip"])
                for mode in ("rankgauss", "robust"):
                    out[mode] = cs_normalize(a["X"], a["mem"], mode=mode, **kwargs)
            if "tX" in a:
                targets, sigma_prev, beta_prev, mom60_prev = build_targets_and_lagged_risk(
                    a["tX"], a["tY"], [str(f) for f in a["features"]]
                )
                out.update(targets, sigma_prev=sigma_prev, beta_prev=beta_prev, mom60_prev=mom60_prev)
            if "ls_scores" in a:
                out.update(_unit_loss(a))
            if "mt_scores" in a:
                out.update(_unit_metrics(a))
            if "sel_scores" in a:
                out.update(_unit_selection(a))
            if "zs_scores" in a:
                out.update(_unit_zscore(a))
            if "dw_train" in a:
                out.update(_unit_day_weights(a))
            if "fo_decision" in a:
                out.update(_unit_folds(a))
            if "md_cfg" in a:
                if threads is None:
                    raise ValueError(f"units case {case!r}: model cases need pinned threads (run_units(threads=...))")
                out.update(_unit_model(a))
            if "pf_fn" in a:
                out.update(_unit_portfolio(a))
            if not out:
                raise ValueError(f"units case {case!r} has no runnable inputs: {sorted(a)}")
            arrays.update({f"{case}__{name}": _to_numpy(value) for name, value in out.items()})
    _dump(workdir / "out" / "units", arrays, {} if threads is None else {"threads": threads}, {})


def _pin_threads(workdir: Path, stage: str, *, required: bool) -> int | None:
    """Apply `threads` from workdir/<stage>_args.json: training bits depend on torch's thread count (notes-p2 T18)."""
    import torch

    path = workdir / f"{stage}_args.json"
    if not path.is_file():
        if required:
            sys.exit(f"{path} is missing: the {stage} stage needs its arguments, including threads")
        return None
    threads = int(json.loads(path.read_text())["threads"])
    torch.set_num_threads(threads)
    return threads


def _opt(a: dict, key: str, cast, name: str | None = None) -> dict:
    """{name: cast(a[key])} when the case gives `key`; otherwise v27's default applies."""
    return {name or key.split("_", 1)[1]: cast(a[key])} if key in a else {}


def _unit_loss(a: dict) -> dict:
    """`ls_scores` [B,K] f32, `ls_y` [B,K] f32, `ls_valid` [B,K] bool, `ls_w` [B] f32, optional `ls_min_stocks`,
    `ls_tau` → `loss`, `grad` (d loss / d scores), `soft_rank`, `masked_rank_scores`, `masked_rank_y`, `masked_corr`
    (scores vs y)."""
    import torch
    from v27.models.losses import compute_spearman_loss, masked_corr, masked_rank, soft_rank

    y, valid, w = (torch.from_numpy(a[k]) for k in ("ls_y", "ls_valid", "ls_w"))
    kw = {**_opt(a, "ls_min_stocks", int), **_opt(a, "ls_tau", float)}
    with torch.enable_grad():
        scores = torch.from_numpy(a["ls_scores"]).clone().requires_grad_(True)
        loss = compute_spearman_loss(scores, y, valid, w, **kw)
        loss.backward()
    s = scores.detach()
    return {
        "loss": loss.detach(),
        "grad": scores.grad,
        "soft_rank": soft_rank(s, valid, **_opt(a, "ls_tau", float)),
        "masked_rank_scores": masked_rank(s, valid),
        "masked_rank_y": masked_rank(y, valid),
        "masked_corr": masked_corr(s, y, valid),
    }


def _unit_metrics(a: dict) -> dict:
    """`mt_scores`, `mt_y` [B,K] f32, `mt_valid` [B,K] bool, optional `mt_q` (tail IC), `mt_hit_q` (top/bottom hit),
    `mt_min_stocks` → per-day `rank_ic`, `tail_ic`, `top_hit`, `bot_hit` (only the qualifying days, as v27)."""
    import torch
    from v27.training.metrics import daily_rank_ic, daily_tail_ic, daily_top_bot_hit

    s, y, valid = (torch.from_numpy(a[k]) for k in ("mt_scores", "mt_y", "mt_valid"))
    kw = _opt(a, "mt_min_stocks", int)
    top, bot = daily_top_bot_hit(s, y, valid, **_opt(a, "mt_hit_q", float, "q"), **kw)
    return {
        "rank_ic": daily_rank_ic(s, y, valid, **kw),
        "tail_ic": daily_tail_ic(s, y, valid, **_opt(a, "mt_q", float, "q"), **kw),
        "top_hit": top,
        "bot_hit": bot,
    }


def _unit_selection(a: dict) -> dict:
    """`sel_scores`, `sel_y` [B,K] f32, `sel_valid` [B,K] bool, `sel_batch_dates`, optional `sel_tail_q`,
    `sel_lambda` → `val_ic`, `val_tail_ic`, `score` (f64 scalars) from v27's evaluate_fold_metrics.

    The block stands for a validation fold: a stand-in model returns the crafted scores of each batch, and
    `iter_batches` (wrapped for the call only) yields the block in chronological chunks of `sel_batch_dates` rows,
    as v27's validation loop does. The val metrics are v27's own code, per batch, then concatenated.
    """
    import dataclasses

    import torch
    import v27.training.trainer as tr
    from v27.config import DataConfig, TrainConfig

    scores, y, valid = (torch.from_numpy(a[k]) for k in ("sel_scores", "sel_y", "sel_valid"))
    overrides = {"batch_dates": int(a["sel_batch_dates"])}
    if "sel_tail_q" in a:
        overrides["tail_q"] = float(a["sel_tail_q"])
    if "sel_lambda" in a:
        overrides["tail_ic_lambda"] = float(a["sel_lambda"])
    train_cfg = dataclasses.replace(TrainConfig(), **overrides)

    class ScoresModel:
        def eval(self):
            return self

        def __call__(self, x, mask, mkt):
            return x

    def chunks(ds, indices, *, batch_size, **_):
        idx = np.asarray(indices)
        for start in range(0, len(idx), batch_size):
            r = torch.from_numpy(idx[start : start + batch_size])
            yield {"x": scores[r], "mask": valid[r], "mkt": None, "y_eval": y[r], "y_eval_mask": valid[r]}

    original = tr.iter_batches
    tr.iter_batches = chunks
    try:
        ic, tic, score = tr.evaluate_fold_metrics(
            ScoresModel(), None, np.arange(scores.shape[0]), {"target": "risk_5d", "eval_target": "risk_5d"},
            DataConfig(), train_cfg, False,
        )  # fmt: skip
    finally:
        tr.iter_batches = original
    return {name: np.array(v, dtype=np.float64) for name, v in (("val_ic", ic), ("val_tail_ic", tic), ("score", score))}


def _unit_zscore(a: dict) -> dict:
    """`zs_scores` [B,K] f32, `zs_mask` [B,K] bool → `zscore` (v27 cross_sectional_zscore)."""
    import torch
    from v27.training.trainer import cross_sectional_zscore

    return {"zscore": cross_sectional_zscore(torch.from_numpy(a["zs_scores"]), torch.from_numpy(a["zs_mask"]))}


def _unit_day_weights(a: dict) -> dict:
    """`dw_train` (rows), `dw_total` (D), optional `dw_halflife` (0 or absent: no weighting) → `day_weights`."""
    import torch
    from v27.training.trainer import make_day_weights

    halflife = int(a["dw_halflife"]) if "dw_halflife" in a else None
    w = make_day_weights(np.asarray(a["dw_train"]), int(a["dw_total"]), halflife, torch.device("cpu"))
    return {"day_weights": w}


def _unit_folds(a: dict) -> dict:
    """`fo_decision` (rows), `fo_calendar` (datetime64), optional `fo_test_start`, `fo_test_end`, `fo_n_folds`,
    `fo_purge`, `fo_embargo`, `fo_val_days` → `fold_names` and `<name>_train`, `<name>_val`, `<name>_test`."""
    from v27.training.folds import build_walk_forward_folds

    kw = {
        **_opt(a, "fo_test_start", str), **_opt(a, "fo_test_end", str), **_opt(a, "fo_n_folds", int),
        **_opt(a, "fo_purge", int), **_opt(a, "fo_embargo", int), **_opt(a, "fo_val_days", int),
    }  # fmt: skip
    folds = build_walk_forward_folds(a["fo_decision"], a["fo_calendar"], **kw)
    out = {"fold_names": np.array([f["name"] for f in folds])}
    for f in folds:
        for part in ("train", "val", "test"):
            out[f"{f['name']}_{part}"] = np.asarray(f[part])
    return out


def _unit_model(a: dict) -> dict:
    """HybridLstmTfm on crafted inputs, as one step of v27's train_one_fold does it.

    Inputs: `md_cfg` (JSON of ModelConfig fields; missing ones come from the run's config), `md_seed`, `md_x`
    [B,K,L,F] f32, `md_mask` [B,K] bool, `md_mkt` [B,M] f32, `md_y` [B,K] f32, `md_valid` [B,K] bool, `md_w` [B] f32;
    optional `md_sd.<param>` (weights loaded after the seeded init), `md_lr`, `md_weight_decay`, `md_min_stocks`,
    `md_tau` (defaults: the run's TrainConfig).
    Outputs: `param_names` (state_dict order); `init.<param>` after manual_seed(md_seed); `eval_scores`, `eval_alpha`
    under eval + no_grad (the transformer fast path, T16); `train_scores` in train mode after manual_seed(md_seed)
    again (ruling 1); `loss` (compute_spearman_loss); `grad.<param>` before clipping; `grad_norm` from
    clip_grad_norm_(1.0); `step.<param>` after one AdamW step.
    """
    import dataclasses

    import torch
    from torch import nn
    from v27.config import ModelConfig, TrainConfig
    from v27.models.hybrid_lstm_tfm import HybridLstmTfm
    from v27.models.losses import compute_spearman_loss

    cfg = dataclasses.replace(ModelConfig(), **json.loads(str(a["md_cfg"])))
    seed = int(a["md_seed"])
    x, mask, mkt, y, valid, w = (
        torch.from_numpy(a[k]) for k in ("md_x", "md_mask", "md_mkt", "md_y", "md_valid", "md_w")
    )
    torch.manual_seed(seed)
    model = HybridLstmTfm(x.shape[-1], mkt.shape[-1], cfg=cfg)
    out: dict = {"param_names": np.array(list(model.state_dict()))}
    out.update({f"init.{k}": v.clone() for k, v in model.state_dict().items()})
    given = {k[len("md_sd."):]: torch.from_numpy(v) for k, v in a.items() if k.startswith("md_sd.")}
    if given:
        model.load_state_dict(given)

    model.eval()
    with torch.no_grad():
        out["eval_scores"], out["eval_alpha"] = model(x, mask, mkt, return_alpha=True)

    train_cfg = TrainConfig()
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(a["md_lr"]) if "md_lr" in a else train_cfg.lr,
        weight_decay=float(a["md_weight_decay"]) if "md_weight_decay" in a else train_cfg.weight_decay,
    )
    model.train()
    # The units loop runs under no_grad; the step runs grad-enabled, as in train_one_fold.
    with torch.enable_grad():
        opt.zero_grad(set_to_none=True)
        torch.manual_seed(seed)
        scores = model(x, mask, mkt)
        loss = compute_spearman_loss(
            scores.float(),
            y,
            valid,
            w,
            min_stocks=int(a["md_min_stocks"]) if "md_min_stocks" in a else train_cfg.min_stocks,
            tau=float(a["md_tau"]) if "md_tau" in a else train_cfg.soft_tau,
        )
        loss.backward()
        out["train_scores"], out["loss"] = scores.detach(), loss.detach()
        for name, param in model.named_parameters():
            if param.grad is None:
                raise RuntimeError(f"no gradient for {name}")
            out[f"grad.{name}"] = param.grad.clone()
        out["grad_norm"] = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    out.update({f"step.{k}": v.clone() for k, v in model.state_dict().items()})
    return out


def _state(model) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def stage_train(workdir: Path) -> None:
    """v27's training stage with captures, for the P2 parity tests (notes-p2 §8.1). No oracle file is edited.

    workdir/train_args.json: `experiment` (raw_t1 | risk_t1 | risk_t5), `n_seeds`, `threads`. Threads are pinned
    first (T18). Then build_or_load_dataset(force_rebuild=True), prepare_alpha_dataset and
    run_experiment(resume=False), with module globals of v27.training.trainer wrapped. Rows are v27's cut rows
    (qam panel row = v27 row + cut). out/train/ holds, per run key `<fold>_s<seed>` (seed = train.seed + s):
    - `init_<key>.pt`: state_dict right after the seeded model construction;
    - `best_<key>.pt`: state_dict train_one_fold returns (the best epoch's weights);
    - `batches_<key>.npz`: every train batch in order, flat: `date_index` and `cols` (after subsample) concatenated
      over batches, `batch_size`, `epoch`, `loss` (f32, as computed, non-finite included) per batch, and
      `n_randperm` (torch.randperm calls);
    - `hist_<key>.json`: `hist` (v27's per-epoch dicts) and `best_epoch`, `best_score`, `best_ic`, `best_tail_ic`;
    - `raw_<key>.npz`: predict_with_alpha before calibration: `scores` f32, `mask`, `rows`, `alpha`;
    - `folds.json`: `cut`, `decision_rows`, and per fold the train/val/test dates;
    - `meta.json`: experiment, n_seeds, seeds, fold names, threads at start and end;
    - `alpha/`: v27's own preds_*, alpha_*, hist_* (seed 0), predictions_* and gate_alpha_* outputs.
    """
    threads = _pin_threads(workdir, "train", required=True)
    args = json.loads((workdir / "train_args.json").read_text())
    import inspect

    import torch
    import v27.data.warehouse_loader as wl
    import v27.training.trainer as tr
    from v27.config import DataConfig, TrainConfig
    from v27.targets.target_builder import prepare_alpha_dataset

    out = workdir / "out" / "train"
    out.mkdir(parents=True, exist_ok=True)
    data_cfg, train_cfg = DataConfig(), TrainConfig()
    experiment, n_seeds = str(args["experiment"]), int(args["n_seeds"])

    # The loader drops the rows before cut = first_idx - lookback; read first_idx and the full calendar from
    # its frame at the feature call (as _capture_dataset_build does).
    loader: dict = {}
    compute = wl.compute_34_stock_features

    def compute_spy(*a, **k):
        loc = sys._getframe(1).f_locals
        loader.update(calendar=loc["calendar"], first_idx=int(loc["first_idx"]))
        return compute(*a, **k)

    wl.compute_34_stock_features = compute_spy
    try:
        cache = wl.build_or_load_dataset(data_cfg=data_cfg, force_rebuild=True)
    finally:
        wl.compute_34_stock_features = compute
    ds = prepare_alpha_dataset(cache, data_cfg=data_cfg)
    cut = max(0, loader["first_idx"] - data_cfg.lookback)
    if not np.array_equal(loader["calendar"][cut:], ds.calendar):
        raise RuntimeError("calendar[cut:] of the loader is not the dataset calendar")

    cur: dict = {}
    orig = {
        name: getattr(tr, name)
        for name in ("HybridLstmTfm", "iter_batches", "compute_spearman_loss", "train_one_fold", "predict_with_alpha")
    }
    randperm = torch.randperm
    train_sig = inspect.signature(orig["train_one_fold"])

    def model_spy(*a, **k):
        model = orig["HybridLstmTfm"](*a, **k)
        torch.save(_state(model), out / f"init_{cur['key']}.pt")
        return model

    def batches_spy(*a, **k):
        is_train = bool(k.get("shuffle"))
        if is_train:
            cur["epoch"] += 1
        for b in orig["iter_batches"](*a, **k):
            if is_train:
                cur["date_index"].append(b["date_index"].cpu().numpy().copy())
                cur["cols"].append(b["cols"].cpu().numpy().copy())
                cur["epoch_of"].append(cur["epoch"])
            yield b

    def loss_spy(*a, **k):
        loss = orig["compute_spearman_loss"](*a, **k)
        cur["loss"].append(loss.detach().cpu().numpy().copy())
        return loss

    def randperm_spy(*a, **k):
        if cur:
            cur["n_randperm"] += 1
        return randperm(*a, **k)

    def train_spy(*a, **k):
        bound = train_sig.bind(*a, **k)
        key = f"{bound.arguments['fold']['name']}_s{int(bound.arguments['seed'])}"
        cur.clear()
        cur.update(key=key, epoch=0, date_index=[], cols=[], epoch_of=[], loss=[], n_randperm=0)
        model, best_ic, best_tic, best_score, best_ep, hist = orig["train_one_fold"](*a, **k)
        if len(cur["loss"]) != len(cur["date_index"]):
            raise RuntimeError(f"{key}: {len(cur['loss'])} losses for {len(cur['date_index'])} train batches")
        torch.save(_state(model), out / f"best_{key}.pt")
        sizes = np.array([len(d) for d in cur["date_index"]], dtype=np.int64)
        np.savez(
            out / f"batches_{key}.npz",
            date_index=np.concatenate(cur["date_index"]) if sizes.size else np.empty(0, dtype=np.int64),
            cols=np.concatenate(cur["cols"]) if sizes.size else np.empty((0, ds.slots.shape[1]), dtype=np.int64),
            batch_size=sizes,
            epoch=np.array(cur["epoch_of"], dtype=np.int64),
            loss=np.array(cur["loss"], dtype=np.float32).reshape(-1),
            n_randperm=np.int64(cur["n_randperm"]),
        )
        record = {
            "hist": hist,
            "best_epoch": best_ep,
            "best_score": best_score,
            "best_ic": best_ic,
            "best_tail_ic": best_tic,
        }
        (out / f"hist_{key}.json").write_text(json.dumps(record, indent=1))
        return model, best_ic, best_tic, best_score, best_ep, hist

    def predict_spy(*a, **k):
        res = orig["predict_with_alpha"](*a, **k)
        sc, m, *_, t_idx, al = res
        np.savez(out / f"raw_{cur['key']}.npz", scores=sc.numpy(), mask=m.numpy(), rows=t_idx, alpha=al)
        return res

    spies = {
        "HybridLstmTfm": model_spy,
        "iter_batches": batches_spy,
        "compute_spearman_loss": loss_spy,
        "train_one_fold": train_spy,
        "predict_with_alpha": predict_spy,
    }
    for name, spy in spies.items():
        setattr(tr, name, spy)
    torch.randperm = randperm_spy
    try:
        _, _, folds = tr.run_experiment(experiment, ds, out / "alpha", n_seeds=n_seeds, resume=False)
    finally:
        for name, fn in orig.items():
            setattr(tr, name, fn)
        torch.randperm = randperm

    def dates(idx) -> list[str]:
        return [str(d) for d in np.datetime_as_string(ds.calendar[np.asarray(idx, dtype=np.int64)], unit="D")]

    folds_doc = {
        "cut": cut,
        "decision_rows": [int(i) for i in ds.decision_indices],
        "folds": [{"name": f["name"], **{p: dates(f[p]) for p in ("train", "val", "test")}} for f in folds],
    }
    (out / "folds.json").write_text(json.dumps(folds_doc, indent=1))
    meta = {
        "experiment": experiment,
        "n_seeds": n_seeds,
        "seeds": [train_cfg.seed + s for s in range(n_seeds)],
        "folds": [f["name"] for f in folds],
        "threads": threads,
        "threads_end": torch.get_num_threads(),
        "torch": torch.__version__,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))


# ---------------------------------------------------------------------------------------------------------------
# P3: portfolio stages (notes-p3 §9.1). matplotlib is not installed and v27's plot modules import it at module level,
# so it is stubbed before any v27 portfolio import; plots are never compared.

_MPL_MODULES = (
    "matplotlib",
    "matplotlib.pyplot",
    "matplotlib.dates",
    "matplotlib.ticker",
    "matplotlib.colors",
    "matplotlib.patches",
    "matplotlib.gridspec",
    "matplotlib.lines",
    "matplotlib.cm",
)


def _stub_matplotlib() -> None:
    from unittest.mock import MagicMock

    for name in _MPL_MODULES:
        sys.modules[name] = MagicMock()


def _noop(*_a, **_k) -> None:
    return None


def _no_round(x, ndigits=None):
    """Shadows the builtin `round` in one v27 module's globals, to read a table's values before v27 rounds them."""
    return x


class _Calls:
    """Spies on module globals: each call's (args, kwargs, result), in call order."""

    def __init__(self) -> None:
        self.log: dict[str, list] = {}

    def wrap(self, module, name: str) -> None:
        orig = getattr(module, name)
        log = self.log.setdefault(name, [])

        def spy(*a, **k):
            res = orig(*a, **k)
            log.append((a, k, res))
            return res

        setattr(module, name, spy)

    def one(self, name: str):
        calls = self.log.get(name, [])
        if len(calls) != 1:
            raise RuntimeError(f"{name} was called {len(calls)} times, expected once")
        return calls[0]


def _capture_tables(store: dict, enabled: list[bool]) -> None:
    """Every frame v27 writes with pandas to_csv or polars write_csv, kept by file name (later writes win)."""
    import pandas as pd
    import polars as pl

    pd_to_csv, pl_write_csv = pd.DataFrame.to_csv, pl.DataFrame.write_csv

    def pd_spy(self, path_or_buf=None, *a, **k):
        if enabled[0] and isinstance(path_or_buf, (str, os.PathLike)):
            store[Path(path_or_buf).name] = self.copy()
        return pd_to_csv(self, path_or_buf, *a, **k)

    def pl_spy(self, file=None, *a, **k):
        if enabled[0] and isinstance(file, (str, os.PathLike)):
            store[Path(file).name] = self.clone()
        return pl_write_csv(self, file, *a, **k)

    pd.DataFrame.to_csv = pd_spy
    pl.DataFrame.write_csv = pl_spy


def _entry_arrays(name: str, weights, bts: dict) -> dict[str, np.ndarray]:
    """`W.<name>` and `<bt key>.<name>.<series>` for one candidate, ensemble or cost-resilient entry."""
    if "/" in name:
        raise RuntimeError(f"entry name {name!r} cannot be an npz key")
    out = {f"W.{name}": np.asarray(weights)}
    for key, bt in bts.items():
        for series, values in bt.items():
            out[f"{key}.{name}.{series}"] = values.to_numpy()
    return out


def _copy_outputs(src: Path, dst: Path) -> None:
    import shutil

    # v27 always writes these dirs; a missing one means the stage changed, and the dump would silently lack it.
    if not src.is_dir():
        raise FileNotFoundError(f"v27 output dir {src} is missing")
    shutil.copytree(src, dst, dirs_exist_ok=True)


def stage_portfolio(workdir: Path) -> None:
    """v27's `run_portfolio_suite.main()` as is (same order), with spies on its module globals; no oracle edit.

    workdir/qh_v7/ holds predictions_<role>.parquet ×3, optional gate_alpha_<role>.parquet and the dataset cache
    (run_oracle's `qh_files`). out/portfolio/:
    - `bundle.pkl`: every V7DataBundle field (pandas objects as v27 built them);
    - `candidates.npz`, `ensembles.npz` (compressed): `W.<name>` [T,N] and `bt.<name>.<series>` (the 13 simulator
      series); `schedules.pkl`: {ensemble: schedule DataFrame | None};
    - `frames.pkl`: `audit`, `method_b_table`, `ablation`, the evaluate frames (`leaderboard`, `cost`, `folds`, `ff6`,
      `sig`; rounded, as v27 returns them), and `metrics_rows_unrounded` / `metrics_rows_rounded`: every
      compute_full_metrics_row in call order (24 candidates, the benchmark, then the ensembles), the unrounded one
      computed again with `round` shadowed in v27.backtest.metrics;
    - `tables.pkl`: {csv file name: frame} for every table v27 writes;
    - `weights/`: v27's exported weight parquets and schedule CSVs;
    - `meta.json`: T, N, candidate and ensemble names (with groups), `ortho_cols`, the 4 G picks by prefix, the
      flagship, the evaluate picks, timings.
    """
    _stub_matplotlib()
    import dataclasses
    import time

    import pandas as pd
    import v27.backtest.metrics as bm
    import v27.backtest.statistics as bs
    import v27.pipelines.run_portfolio_suite as rps
    from v27.config import PathConfig

    out = workdir / "out" / "portfolio"
    out.mkdir(parents=True, exist_ok=True)
    paths = PathConfig()
    for name in [n for n in vars(rps) if n.startswith("plot_")]:
        setattr(rps, name, _noop)
    calls = _Calls()
    spied = (
        "load_v7_data_bundle",
        "run_24_candidate_parity_audit",
        "select_orthogonal_subset",
        "build_method_a_static",
        "build_method_b_score_ensembles",
        "build_method_d_risk_and_opt",
        "build_method_e_dynamic",
        "build_method_f_hierarchical",
        "build_method_g_risk_overlays",
        "run_section10_ablations",
        "evaluate_and_export_tables",
    )
    for name in spied:
        calls.wrap(rps, name)
    rows: dict[str, list] = {"rounded": [], "unrounded": []}
    full_row = bs.compute_full_metrics_row

    def row_spy(*a, **k):
        row = full_row(*a, **k)
        bm.round = _no_round
        try:
            raw = full_row(*a, **k)
        finally:
            del bm.round
        rows["rounded"].append(row)
        rows["unrounded"].append(raw)
        return row

    bs.compute_full_metrics_row = row_spy
    tables: dict = {}
    _capture_tables(tables, [True])
    sys.argv = ["run_portfolio_suite", "--qh-dir", str(paths.qh_v7_dir), "--output-dir", str(paths.output_dir)]
    t0 = time.perf_counter()
    rps.main()
    seconds = time.perf_counter() - t0

    bundle = calls.one("load_v7_data_bundle")[2]
    cand_w, cand_bt, audit = calls.one("run_24_candidate_parity_audit")[2]
    ortho = calls.one("select_orthogonal_subset")[2]
    _, b_table = calls.one("build_method_b_score_ensembles")[2]
    picks = {a[1]: a[0]["name"] for a, _k, _r in calls.log["build_method_g_risk_overlays"]}
    abl_args, _, abl_df = calls.one("run_section10_ablations")
    ev_args, _, ev = calls.one("evaluate_and_export_tables")
    ensembles = ev_args[3]

    pd.to_pickle({f.name: getattr(bundle, f.name) for f in dataclasses.fields(bundle)}, out / "bundle.pkl")
    cand = {}
    for c in cand_w:
        cand.update(_entry_arrays(c, cand_w[c], {"bt": cand_bt[c]}))
    np.savez_compressed(out / "candidates.npz", **cand)
    ens = {}
    for e in ensembles:
        ens.update(_entry_arrays(e["name"], e["weights"], {"bt": e["bt"]}))
    np.savez_compressed(out / "ensembles.npz", **ens)
    pd.to_pickle({e["name"]: e["schedule"] for e in ensembles}, out / "schedules.pkl")
    frames = {
        "audit": audit,
        "method_b_table": b_table,
        "ablation": abl_df,
        "leaderboard": ev["leaderboard"],
        "cost": ev["cost_df"],
        "folds": ev["fold_df"],
        "ff6": ev["ff_table"],
        "sig": ev["sig_df"],
        "metrics_rows_unrounded": pd.DataFrame(rows["unrounded"]),
        "metrics_rows_rounded": pd.DataFrame(rows["rounded"]),
    }
    pd.to_pickle(frames, out / "frames.pkl")
    pd.to_pickle(tables, out / "tables.pkl")
    _copy_outputs(paths.weights_dir, out / "weights")
    meta = {
        "T": len(bundle.dates),
        "N": len(bundle.security_ids),
        "candidates": list(cand_w),
        "ensembles": [
            {"name": e["name"], "group": e["group"], "has_schedule": e["schedule"] is not None} for e in ensembles
        ],
        "ortho_cols": list(ortho),
        "picks": picks,
        "flagship": abl_args[3]["name"],
        "eval": {
            k: ev[k] for k in ("best_ind_id", "ew_24_name", "best_overall", "best_hier", "best_dyn", "best_overlay")
        },
        "seconds": round(seconds, 2),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))


def stage_cost_resilient(workdir: Path) -> None:
    """v27's `run_cost_resilient.main()` as is, with spies; reads workdir/qh_v7/ as stage_portfolio does.

    out/cost_resilient/:
    - `entries.npz` (compressed): per entry `W.<name>`, `bt2.<name>.<series>`, `bt5.<name>.<series>` (2 and 5 bp);
      `schedules.pkl`: {entry: schedule | None};
    - `signals.pkl`: the 22 signal panels of build_signal_library;
    - `frames.pkl`: evaluate_and_save_all's frames (rounded, as v27 returns them), `sig_decay`, `ablation_specs`, and
      `unrounded`: the same call again with `round` shadowed in v27.cost_resilient.reporting (its rows are sorted on
      unrounded values, so compare them keyed by Strategy);
    - `tables.pkl`, `weights/`, the markdown report, `meta.json` (T, N, entries with groups, timings).
    """
    _stub_matplotlib()
    import time

    import pandas as pd
    import v27.cost_resilient.pipeline as crp
    import v27.cost_resilient.reporting as rep
    import v27.pipelines.run_cost_resilient as rcr
    from v27.config import PathConfig

    out = workdir / "out" / "cost_resilient"
    out.mkdir(parents=True, exist_ok=True)
    v27_out = PathConfig().output_dir / "cost_resilient"
    rep._plot_all_figures = _noop
    calls = _Calls()
    calls.wrap(crp, "build_signal_library")
    calls.wrap(rcr, "load_v7_data_bundle")
    calls.wrap(rcr, "run_cost_resilient_experiments")
    tables: dict = {}
    enabled = [True]
    _capture_tables(tables, enabled)
    evaluate = rep.evaluate_and_save_all
    unrounded: dict = {}

    def evaluate_spy(bundle, entries, sig_decay_df, specs, out_dir):
        res = evaluate(bundle, entries, sig_decay_df, specs, out_dir)
        enabled[0] = False
        rep.round = _no_round
        try:
            unrounded.update(evaluate(bundle, entries, sig_decay_df, specs, out_dir.parent / "cr_unrounded"))
        finally:
            del rep.round
            enabled[0] = True
        return res

    rcr.evaluate_and_save_all = evaluate_spy
    calls.wrap(rcr, "evaluate_and_save_all")
    sys.argv = ["run_cost_resilient", "--qh-dir", str(PathConfig().qh_v7_dir), "--output-dir", str(v27_out)]
    t0 = time.perf_counter()
    rcr.main()
    seconds = time.perf_counter() - t0

    bundle = calls.one("load_v7_data_bundle")[2]
    entries, sig_decay_df, specs = calls.one("run_cost_resilient_experiments")[2]
    signals = calls.one("build_signal_library")[2]
    res = calls.one("evaluate_and_save_all")[2]
    arrays = {}
    for name, e in entries.items():
        arrays.update(_entry_arrays(name, e["weights"], {"bt2": e["bt2"], "bt5": e["bt5"]}))
    np.savez_compressed(out / "entries.npz", **arrays)
    pd.to_pickle({name: e["schedule"] for name, e in entries.items()}, out / "schedules.pkl")
    pd.to_pickle(signals, out / "signals.pkl")
    frames = {**res, "sig_decay": sig_decay_df, "ablation_specs": specs, "unrounded": unrounded}
    pd.to_pickle(frames, out / "frames.pkl")
    pd.to_pickle(tables, out / "tables.pkl")
    _copy_outputs(v27_out / "weights", out / "weights")
    for report in v27_out.glob("*.md"):
        (out / report.name).write_text(report.read_text())
    meta = {
        "T": len(bundle.dates),
        "N": len(bundle.security_ids),
        "entries": [
            {"name": name, "group": e["group"], "has_schedule": e["schedule"] is not None}
            for name, e in entries.items()
        ],
        "seconds": round(seconds, 2),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))


# --- portfolio units ---------------------------------------------------------------------------------------------
# Conventions (`pf_` stripped): a 0-d input is passed as a Python scalar; `none` lists params passed as None;
# panels are `pd.DataFrame(arr, index=dates, columns=ids | names)` with `dates` (datetime64) when given, else
# `pd.date_range("2017-01-02", periods=T, freq="B")`, and `ids` (int64) or `names` (str) when given, else a
# RangeIndex; `sectors` is cast to an object array, as the bundle holds it.


def _pf_scalar(v):
    v = np.asarray(v)
    return v.item() if v.ndim == 0 else v


def _pf_kw(p: dict, *names: str) -> dict:
    kw = {n: _pf_scalar(p[n]) for n in names if n in p}
    for n in (str(x) for x in np.atleast_1d(p.get("none", np.array([], dtype=str)))):
        if n in names:
            kw[n] = None
    return kw


def _pf_index(p: dict, T: int):
    import pandas as pd

    if "dates" in p:
        return pd.DatetimeIndex(np.asarray(p["dates"]).astype("datetime64[ns]"))
    return pd.date_range("2017-01-02", periods=T, freq="B")


def _pf_frame(p: dict, key: str):
    import pandas as pd

    arr = p[key]
    if "ids" in p:
        cols = p["ids"]
    elif "names" in p:
        cols = [str(n) for n in p["names"]]
    else:
        cols = None
    return pd.DataFrame(arr, index=_pf_index(p, arr.shape[0]), columns=cols)


def _pf_series(p: dict, key: str):
    import pandas as pd

    return pd.Series(p[key], index=_pf_index(p, len(p[key])))


def _pf_sectors(p: dict):
    return np.asarray([str(s) for s in p["sectors"]], dtype=object)


def _pf_ns(p: dict, **frames):
    """A stand-in for the V7DataBundle fields a primitive reads."""
    from types import SimpleNamespace

    fields = {name: _pf_frame(p, key) for name, key in frames.items() if key in p}
    if "sectors" in p:
        fields["sectors"] = _pf_sectors(p)
    return SimpleNamespace(**fields)


def _pf_simulator(p):
    from v27.backtest.simulator import backtest_weights_daily

    kw = _pf_kw(p, "cost_bps", "book_size", "short_borrow_ann", "impact_eta", "ann_days", "inception_zero_trade")
    for src, dst in (("adv", "adv20_np"), ("sigma", "sigma_np"), ("rf", "rf_np")):
        if src in p:
            kw[dst] = p[src]
    return {"bt": backtest_weights_daily(p["W"], p["r"], _pf_index(p, p["W"].shape[0]), **kw)}


def _pf_constructors(p):
    import v27.portfolio.constructors as co
    import v27.portfolio.neutralization as ne
    from v27.signal_analysis.horizon_audit import non_overlapping_rebal_weights

    fn = str(p["fn"])
    if fn == "renorm_legs":
        return {"out": ne.renorm_legs(_pf_frame(p, "w"))}
    if fn == "neutralize_beta":
        return {"out": ne.neutralize_beta(_pf_frame(p, "sc"), _pf_frame(p, "beta"), **_pf_kw(p, "min_stocks"))}
    if fn == "strat_rank_raw":
        return {"out": co.strat_rank_raw(_pf_frame(p, "sc"))}
    if fn == "strat_top10_raw":
        return {"out": co.strat_top10_raw(_pf_frame(p, "sc"), **_pf_kw(p, "q"))}
    if fn == "strat_top10_invvol":
        return {"out": co.strat_top10_invvol(_pf_frame(p, "sc"), _pf_frame(p, "inv_vol"), **_pf_kw(p, "q"))}
    if fn == "strat_top10_buf":
        inv = _pf_frame(p, "inv_vol") if "inv_vol" in p else None
        return {"out": co.strat_top10_buf(_pf_frame(p, "sc"), inv, **_pf_kw(p, "q_in", "q_out"))}
    if fn == "apply_overlapping_hold":
        return {"out": co.apply_overlapping_hold(_pf_frame(p, "w"), _pf_frame(p, "r"), **_pf_kw(p, "hold_days"))}
    if fn == "build_8_strategies_for_score":
        frames = [_pf_frame(p, k) for k in ("sc", "r", "sigma", "beta")]
        return {"s": co.build_8_strategies_for_score(*frames, **_pf_kw(p, "hold_days"))}
    if fn == "non_overlapping_rebal_weights":
        return {"out": non_overlapping_rebal_weights(_pf_frame(p, "w"), _pf_frame(p, "r"), **_pf_kw(p, "stride"))}
    if fn == "select_orthogonal_subset":
        chosen = co.select_orthogonal_subset(_pf_frame(p, "ret"), **_pf_kw(p, "warmup", "corr_thresh", "ann_days"))
        return {"out": np.array(chosen, dtype=str)}
    raise KeyError(fn)


def _pf_consolidate(p):
    from v27.portfolio.consolidation import consolidate_positions

    names = [str(n) for n in p["names"]]
    return {"out": consolidate_positions(_pf_frame(p, "schedule"), {n: p["cw"][i] for i, n in enumerate(names)})}


def _pf_constraints(p):
    from v27.risk.constraints import apply_portfolio_constraints

    kw = _pf_kw(p, "max_single_w", "max_gross", "max_abs_beta", "max_sector_net", "max_adv_frac", "book_size")
    for src, dst in (("beta", "beta60_np"), ("adv", "adv20_np"), ("r", "r1d_np")):
        if src in p:
            kw[dst] = p[src]
    if "sectors" in p:
        kw["sectors"] = _pf_sectors(p)
    return {"out": apply_portfolio_constraints(p["W"], **kw)}


def _pf_solve_fn(p):
    """The method D recipes (MD:47-170) as `solve_fn(X, w_prev, t)`, chosen by `solver`, with cap `w_max`."""
    import v27.optimization.estimators as es
    import v27.optimization.solvers as so

    m = float(p["w_max"])
    recipes = {
        "D1_inv_vol": lambda X, wp, t: so.solve_inv_vol(X, w_max=m),
        "D2_erc_lw": lambda X, wp, t: so.solve_erc(es.ledoit_wolf_cov(X), w_max=m),
        "D3_min_var_lw": lambda X, wp, t: so.solve_min_var(es.ledoit_wolf_cov(X), w_max=m, l2_reg=0.10),
        "D4_min_var_corr": lambda X, wp, t: so.solve_min_var(es.cov_corr_shrink(X, 0.30), w_max=m, l2_reg=0.10),
        "D5_max_sharpe": lambda X, wp, t: so.solve_max_sharpe(
            es.bayes_stein_mu(X, es.ledoit_wolf_cov(X)), es.ledoit_wolf_cov(X), w_max=m
        ),
        "D6_mean_cvar": lambda X, wp, t: so.solve_mean_cvar_lp(
            X[-504:], es.bayes_stein_mu(X, es.ledoit_wolf_cov(X)), w_max=m
        ),
        "D7_reg_ret_risk": lambda X, wp, t: so.solve_regularized_return_risk(
            es.bayes_stein_mu(X, es.ledoit_wolf_cov(X)), es.ledoit_wolf_cov(X), wp, w_max=m
        ),
    }
    return recipes[str(p["solver"])]


def _pf_schedule(p):
    import v27.optimization.schedule as sc

    if str(p["fn"]) == "static_schedule":
        weights = {str(n): float(w) for n, w in zip(p["names"], p["weights"])}
        return {"out": sc.static_schedule(_pf_index(p, int(p["T"])), weights)}
    ret = _pf_frame(p, "ret")
    kw = _pf_kw(p, "rebal_freq", "warmup", "purge", "roll_window", "ema_alpha", "hyst_tau")
    return {"out": sc.causal_wf_schedule(ret, ret.index, _pf_solve_fn(p), **kw)}


def _pf_estimators_solvers(p):
    import v27.optimization.estimators as es
    import v27.optimization.solvers as so

    fn = str(p["fn"])
    if fn == "ledoit_wolf_cov":
        return {"out": es.ledoit_wolf_cov(p["X"])}
    if fn == "cov_corr_shrink":
        return {"out": es.cov_corr_shrink(p["X"], **_pf_kw(p, "corr_shrink"))}
    if fn == "bayes_stein_mu":
        return {"out": es.bayes_stein_mu(p["X"], p["cov"])}
    if fn == "project_simplex_bounded":
        return {"out": so.project_simplex_bounded(p["w"].copy(), **_pf_kw(p, "w_max", "w_min"))}
    if fn == "solve_inv_vol":
        return {"out": so.solve_inv_vol(p["X"], **_pf_kw(p, "w_max"))}
    if fn == "solve_erc":
        return {"out": so.solve_erc(p["cov"], **_pf_kw(p, "w_max"))}
    if fn == "solve_min_var":
        return {"out": so.solve_min_var(p["cov"], **_pf_kw(p, "w_max", "l2_reg"))}
    if fn == "solve_max_sharpe":
        return {"out": so.solve_max_sharpe(p["mu"], p["cov"], **_pf_kw(p, "w_max", "rf_daily", "ann_days"))}
    if fn == "solve_mean_cvar_lp":
        return {"out": so.solve_mean_cvar_lp(p["X"], p["mu"], **_pf_kw(p, "alpha", "w_max", "min_ret_frac"))}
    if fn == "solve_regularized_return_risk":
        kw = _pf_kw(p, "w_max", "risk_aversion", "l2_div", "l1_turn", "est_err_pen", "ann_days")
        return {"out": so.solve_regularized_return_risk(p["mu"], p["cov"], p["w_prev"], **kw)}
    raise KeyError(fn)


def _pf_stats(p):
    import v27.backtest.metrics as bm
    import v27.backtest.statistics as bs
    from v27.explainability.factor_exposure import newey_west_ols

    fn = str(p["fn"])
    if fn == "lo_hac_sharpe":
        return {"out": bm.lo_hac_sharpe(_pf_series(p, "r"), **_pf_kw(p, "ann_days", "max_lag"))}
    if fn == "compounded_dd_episodes":
        return {"out": bm.compounded_dd_episodes(_pf_series(p, "r"))}
    if fn == "compute_legacy_brain_stats":
        bt = {"gross": _pf_series(p, "gross"), "traded": _pf_series(p, "traded")}
        return {"out": bm.compute_legacy_brain_stats(bt, **_pf_kw(p, "cost_bps", "ann_days"))}
    if fn == "ledoit_wolf_sharpe_test":
        return {"out": bs.ledoit_wolf_sharpe_test(p["a"], p["b"], **_pf_kw(p, "max_lag", "ann_days"))}
    if fn == "circular_block_bootstrap":
        kw = _pf_kw(p, "n_boot", "block_len", "seed", "ann_days")
        return {"out": bs.circular_block_bootstrap(p["r"], **kw)}
    if fn == "newey_west_ols":
        return {"out": newey_west_ols(p["y"], p["X"], **_pf_kw(p, "max_lag"))}
    raise KeyError(fn)


def _pf_signals(p):
    import v27.cost_resilient.signals as crs

    fn = str(p["fn"])
    df = _pf_frame(p, "df")
    if fn == "xs_zscore":
        return {"out": crs.xs_zscore(df, **_pf_kw(p, "clip"))}
    if fn == "xs_rank":
        return {"out": crs.xs_rank(df)}
    if fn == "causal_ema_panel":
        return {"out": crs.causal_ema_panel(df, **_pf_kw(p, "span"))}
    if fn == "causal_kalman_panel":
        return {"out": crs.causal_kalman_panel(df, **_pf_kw(p, "q_ratio", "phi", "adaptive_phi"))}
    raise KeyError(fn)


def _pf_cr_optimizers(p):
    import v27.cost_resilient.optimizers as cro

    fn = str(p["fn"])
    if fn == "apply_l1_no_trade_band":
        return {"out": cro.apply_l1_no_trade_band(p["W_tar"], p["r"], **_pf_kw(p, "band", "max_gross"))}
    if fn == "apply_partial_rebalance":
        return {"out": cro.apply_partial_rebalance(p["W_tar"], p["r"], **_pf_kw(p, "gamma", "max_gross"))}
    if fn == "apply_turnover_throttle":
        kw = _pf_kw(p, "max_daily_1way", "prioritize_largest")
        return {"out": cro.apply_turnover_throttle(p["W_tar"], p["r"], **kw)}
    if fn == "solve_admm_tail_l1":
        kw = _pf_kw(
            p, "tail_deadzone", "base_gross", "l1_cost_bps", "l2_cost", "ic_daily", "neutralize_sectors",
            "neutralize_vol", "neutralize_mom", "vol_target_ann", "vol_deadband", "dd_brake", "max_single_w",
            "max_gross", "max_adv_frac", "n_iter",
        )  # fmt: skip
        for src, dst in (("mom", "mom_np"), ("adv", "adv_np")):
            if src in p:
                kw[dst] = p[src]
        out = cro.solve_admm_tail_l1(_pf_frame(p, "sc"), p["sigma"], p["beta"], _pf_sectors(p), p["r"], **kw)
        return {"out": out}
    if fn == "solve_admm_turnover_projection":
        kw = _pf_kw(p, "l1_weight", "max_single_w", "max_gross", "max_adv_frac", "neutralize_sectors", "n_iter")
        if "adv" in p:
            kw["adv_np"] = p["adv"]
        return {"out": cro.solve_admm_turnover_projection(p["W_tar"], p["beta"], _pf_sectors(p), p["r"], **kw)}
    if fn == "apply_smooth_method_g_overlay":
        kw = _pf_kw(
            p, "vol_target", "scale_deadband", "scale_ema", "use_dd", "use_cvar", "max_single_w", "max_gross",
            "max_abs_beta", "max_sector_net", "max_adv_frac", "post_ntb",
        )  # fmt: skip
        out = cro.apply_smooth_method_g_overlay(p["W0"], _pf_ns(p), p["r"], p["adv"], p["beta"], **kw)
        return {"out": out}
    if fn == "build_betaneu_invvol_hold":
        bundle = _pf_ns(p, beta60_df="beta_df", sigma_prev_df="sigma_df", ret1d_df="ret_df")
        return {"out": cro.build_betaneu_invvol_hold(_pf_frame(p, "sc"), bundle, **_pf_kw(p, "hold_days", "q"))}
    raise KeyError(fn)


# Hiếu Phạm Quang's portfolio code: cell 0 of legacy/notebooks/noshuffle.ipynb (lines 64-70 and 588-729), copied
# verbatim as the test-side reference for strategies/turnover_control.py (notes-p3 §8). It is not in the oracle.
_NB_BOOK_SIZE = 20_000_000
_NB_PLOT_COST_BPS = 2.0
_NB_SCORE_DECAY_WIN = 5
_NB_POS_EMA_ALPHA = 0.45
_NB_HUMP_BPS = 1.5
_NB_TARGET_TVR = 0.30
_NB_MIN_STOCKS = 20


def _nb_renorm_legs(w):
    pos, neg = w.clip(lower=0.0), (-w).clip(lower=0.0)
    return pos.div(pos.sum(axis=1), axis=0).fillna(0.0) - neg.div(neg.sum(axis=1), axis=0).fillna(0.0)


def _nb_ew(mask):
    m = mask.astype(float)
    return m.div(m.sum(axis=1), axis=0).fillna(0.0)


def _nb_w_rank(sc):
    r = sc.rank(axis=1)
    return _nb_renorm_legs(r.sub(r.mean(axis=1), axis=0).fillna(0.0))


def _nb_w_norm11(sc):
    c = sc.sub(sc.mean(axis=1), axis=0)
    c = c.div(c.abs().max(axis=1) + 1e-12, axis=0)  # in [-1, 1]
    return (c.div(c.abs().sum(axis=1) + 1e-12, axis=0) * 2.0).fillna(0.0)


def _nb_w_top10(sc, q=0.10):
    p = sc.rank(axis=1, pct=True)
    return _nb_ew(p > 1 - q) - _nb_ew(p <= q)


_NB_SCHEMES = {"rank": _nb_w_rank, "norm[-1,1]": _nb_w_norm11, "top10_LS": _nb_w_top10}


def _nb_ts_decay_linear_df(df, window=_NB_SCORE_DECAY_WIN):
    import pandas as pd

    if window <= 1:
        return df
    arr = df.to_numpy(dtype=np.float64)
    valid = ~np.isnan(arr)
    arr_z = np.where(valid, arr, 0.0)
    T, N = arr.shape
    num = np.zeros((T, N), dtype=np.float64)
    den = np.zeros((T, N), dtype=np.float64)
    for k in range(window):
        wt = float(window - k)
        if k == 0:
            num += wt * arr_z
            den += wt * valid
        else:
            num[k:] += wt * arr_z[:-k]
            den[k:] += wt * valid[:-k]
    out = np.where(valid & (den > 0), num / np.maximum(den, 1e-12), np.nan)
    return pd.DataFrame(out, index=df.index, columns=df.columns)


def _nb_apply_turnover_control(
    w_target_df, r_df, active_mask, ema_alpha=_NB_POS_EMA_ALPHA, hump_bps=_NB_HUMP_BPS, target_tvr=_NB_TARGET_TVR
):
    import pandas as pd

    W_tar = w_target_df.to_numpy(dtype=np.float64)
    R = r_df.to_numpy(dtype=np.float64)
    ACT = active_mask.to_numpy(dtype=bool)
    T, N = W_tar.shape
    W_out = np.zeros((T, N), dtype=np.float64)
    hump_th = hump_bps * 1e-4

    def _norm_day(vec, act_row):
        v = np.where(act_row, vec, 0.0)
        pos, neg = np.maximum(v, 0.0), np.maximum(-v, 0.0)
        ps, ns = pos.sum(), neg.sum()
        if ps > 1e-12 and ns > 1e-12:
            return pos / ps - neg / ns
        gs = np.abs(v).sum()
        return v * (2.0 / gs) if gs > 1e-12 else v

    W_out[0] = _norm_day(W_tar[0], ACT[0])

    for t in range(1, T):
        gross_prev = float(np.dot(W_out[t - 1], R[t - 1]))
        drifted = W_out[t - 1] * (1.0 + R[t - 1]) / max(1.0 + gross_prev, 1e-6)
        w_cand = (1.0 - ema_alpha) * W_tar[t] + ema_alpha * drifted
        if hump_th > 0:
            keep_old = np.abs(w_cand - drifted) < hump_th
            w_cand = np.where(keep_old, drifted, w_cand)
        w_cand = _norm_day(w_cand, ACT[t])
        if target_tvr is not None and target_tvr > 0:
            d_act = _norm_day(drifted, ACT[t])
            step_tvr = 0.5 * np.abs(w_cand - d_act).sum()
            if step_tvr > target_tvr:
                eta = target_tvr / step_tvr
                w_cand = _norm_day((1.0 - eta) * d_act + eta * w_cand, ACT[t])
        W_out[t] = w_cand

    return pd.DataFrame(W_out, index=w_target_df.index, columns=w_target_df.columns)


def _nb_prep_mats(preds):
    import pandas as pd

    df = preds.dropna(subset=["score", "label"]).copy()
    df["date"] = pd.to_datetime(df["date"])
    sc = df.pivot(index="date", columns="security_id", values="score")
    rt = df.pivot(index="date", columns="security_id", values="label")
    keep = sc.notna().sum(axis=1) >= _NB_MIN_STOCKS
    sc, rt = sc.loc[keep], rt.loc[keep]
    return sc, rt.where(sc.notna()).fillna(0.0)


def _nb_run_portfolio(w, r, cost_bps=0.0):
    gross = (w * r).sum(axis=1)
    prev, r_prev, g_prev = w.shift(1, fill_value=0.0), r.shift(1, fill_value=0.0), gross.shift(1, fill_value=0.0)
    drifted = (prev * (1.0 + r_prev)).div(1.0 + g_prev, axis=0)
    traded = (w - drifted).abs().sum(axis=1)  # gross=2 convention
    return gross, gross - traded * (cost_bps / 1e4), traded


def _nb_brain_block(pnl, traded, nlong, nshort):
    import math

    sh = float(pnl.mean() / (pnl.std() + 1e-12) * np.sqrt(252))
    ret = float(pnl.mean() * 252)
    turn = float(0.5 * traded.mean())
    fit = sh * math.sqrt(abs(ret) / max(turn, 0.125))
    cum = pnl.cumsum()
    dd = float((np.maximum(cum.cummax(), 0.0) - cum).max())
    mar = float(pnl.sum() / (traded.sum() + 1e-12) * 1e4)
    return {"Sharpe": sh, "Turnover(%)": turn * 100, "Fitness": fit, "Returns(%)": ret * 100,
            "Drawdown(%)": dd * 100, "Margin(bps)": mar,
            "LongCount": float(nlong.mean()), "ShortCount": float(nshort.mean())}  # fmt: skip


def _nb_brain_stats(w, r):
    import pandas as pd

    pnl, _, traded = _nb_run_portfolio(w, r, 0.0)
    nl, ns = (w > 1e-12).sum(axis=1), (w < -1e-12).sum(axis=1)
    agg = _nb_brain_block(pnl, traded, nl, ns)
    net = pnl - traded * _NB_PLOT_COST_BPS / 1e4
    agg[f"NetSharpe@{_NB_PLOT_COST_BPS:g}bps"] = float(net.mean() / (net.std() + 1e-12) * np.sqrt(252))
    yearly = pd.DataFrame({y: _nb_brain_block(pnl[pnl.index.year == y], traded[pnl.index.year == y],
                                              nl[pnl.index.year == y], ns[pnl.index.year == y])
                           for y in sorted(set(pnl.index.year))}).T  # fmt: skip
    yearly.index.name = "Year"
    return agg, yearly, pnl, traded


def _pf_hieu(p):
    """`hieu_portfolio`: run_portfolio(w, r, cost_bps) and brain_stats(w, r). `hieu_schemes`: the notebook's main loop
    for one scheme on a score panel (`sc`, NaN = inactive) and returns `r`: RAW weights of the 3 schemes, the decayed
    scores (`window`) and turnover control of scheme `scheme` on them. `hieu_prep`: prep_mats on a predictions frame
    (`date` datetime64, `security_id`, `score`, `label`)."""
    import pandas as pd

    fn = str(p["fn"])
    if fn == "hieu_portfolio":
        w, r = _pf_frame(p, "w"), _pf_frame(p, "r")
        gross, net, traded = _nb_run_portfolio(w, r, **_pf_kw(p, "cost_bps"))
        agg, yearly, pnl, traded_b = _nb_brain_stats(w, r)
        return {
            "gross": gross, "net": net, "traded": traded, "agg": agg, "yearly": yearly.to_numpy(dtype=np.float64),
            "yearly_index": yearly.index.to_numpy(dtype=np.int64),
            "yearly_columns": np.array(yearly.columns, dtype=str),
            "pnl": pnl, "traded_brain": traded_b,
        }  # fmt: skip
    if fn == "hieu_schemes":
        # The notebook's sc and r come from prep_mats' DataFrame.pivot, C-ordered; apply_turnover_control's
        # np.dot reads a row of r, and a strided (F-ordered) row changes the last bits.
        index = _pf_index(p, p["sc"].shape[0])
        sc, r = (
            pd.DataFrame(np.ascontiguousarray(p[k]), index=index, columns=p.get("ids"), copy=False) for k in ("sc", "r")
        )
        decayed = _nb_ts_decay_linear_df(sc, window=int(p["window"]) if "window" in p else _NB_SCORE_DECAY_WIN)
        out = {"decayed": decayed}
        for key, name in (("w_rank", "rank"), ("w_norm11", "norm[-1,1]"), ("w_top10", "top10_LS")):
            out[key] = _NB_SCHEMES[name](sc).reindex_like(sc).fillna(0.0)
        scheme = _NB_SCHEMES[str(p["scheme"]) if "scheme" in p else "rank"]
        w_from_dec = scheme(decayed).reindex_like(sc).fillna(0.0)
        out["w_decay"] = _nb_apply_turnover_control(
            w_from_dec, r, sc.notna(), **_pf_kw(p, "ema_alpha", "hump_bps", "target_tvr")
        )
        return out
    if fn == "hieu_prep":
        preds = pd.DataFrame({k: p[k] for k in ("date", "security_id", "score", "label")})
        sc, rt = _nb_prep_mats(preds)
        return {
            "sc": sc, "rt": rt, "dates": sc.index.to_numpy(dtype="datetime64[ns]"),
            "ids": sc.columns.to_numpy(dtype=np.int64),
        }  # fmt: skip
    raise KeyError(fn)


_PF_UNITS = {
    "backtest_weights_daily": _pf_simulator,
    **dict.fromkeys(
        (
            "renorm_legs", "neutralize_beta", "strat_rank_raw", "strat_top10_raw", "strat_top10_invvol",
            "strat_top10_buf", "apply_overlapping_hold", "build_8_strategies_for_score",
            "non_overlapping_rebal_weights", "select_orthogonal_subset",
        ),
        _pf_constructors,
    ),  # fmt: skip
    "consolidate_positions": _pf_consolidate,
    "apply_portfolio_constraints": _pf_constraints,
    "static_schedule": _pf_schedule,
    "causal_wf_schedule": _pf_schedule,
    **dict.fromkeys(
        (
            "ledoit_wolf_cov", "cov_corr_shrink", "bayes_stein_mu", "project_simplex_bounded", "solve_inv_vol",
            "solve_erc", "solve_min_var", "solve_max_sharpe", "solve_mean_cvar_lp", "solve_regularized_return_risk",
        ),
        _pf_estimators_solvers,
    ),  # fmt: skip
    **dict.fromkeys(
        (
            "lo_hac_sharpe", "compounded_dd_episodes", "compute_legacy_brain_stats", "ledoit_wolf_sharpe_test",
            "circular_block_bootstrap", "newey_west_ols",
        ),
        _pf_stats,
    ),  # fmt: skip
    **dict.fromkeys(("xs_zscore", "xs_rank", "causal_ema_panel", "causal_kalman_panel"), _pf_signals),
    **dict.fromkeys(
        (
            "apply_l1_no_trade_band", "apply_partial_rebalance", "apply_turnover_throttle", "solve_admm_tail_l1",
            "solve_admm_turnover_projection", "apply_smooth_method_g_overlay", "build_betaneu_invvol_hold",
        ),
        _pf_cr_optimizers,
    ),  # fmt: skip
    **dict.fromkeys(("hieu_portfolio", "hieu_schemes", "hieu_prep"), _pf_hieu),
}


def _pf_flatten(name: str, value, out: dict) -> None:
    """Outputs as arrays: frames and series by values, dicts as `<name>.<key>`, tuples as `<name>.<i>`."""
    import pandas as pd

    if isinstance(value, (pd.DataFrame, pd.Series)):
        out[name] = value.to_numpy()
    elif isinstance(value, dict):
        for key, v in value.items():
            _pf_flatten(f"{name}.{key}", v, out)
    elif isinstance(value, tuple):
        for i, v in enumerate(value):
            _pf_flatten(f"{name}.{i}", v, out)
    else:
        arr = np.asarray(value)
        out[name] = arr.astype(str) if arr.dtype == object else arr


def _unit_portfolio(a: dict) -> dict:
    """A v27 portfolio primitive on crafted inputs: `pf_fn` names it (keys of _PF_UNITS), `pf_<arg>` are its inputs
    (conventions above the helpers). Outputs: `out` (or the adapter's names), flattened by _pf_flatten; when the call
    ran scipy's SLSQP or HiGHS (solvers.py), `slsqp_success` / `lp_success` hold each call's `success` in order, so
    a case can show its fallback branch ran."""
    _stub_matplotlib()
    import v27.optimization.solvers as so

    p = {k[len("pf_"):]: v for k, v in a.items() if k.startswith("pf_")}
    fn = str(p["fn"])
    if fn not in _PF_UNITS:
        raise ValueError(f"unknown portfolio unit {fn!r}")
    log: dict[str, list[bool]] = {"minimize": [], "linprog": []}
    orig = {"minimize": so.minimize, "linprog": so.linprog}

    def spy(name):
        def call(*args, **kw):
            res = orig[name](*args, **kw)
            log[name].append(bool(res.success))
            return res

        return call

    so.minimize, so.linprog = spy("minimize"), spy("linprog")
    try:
        res = _PF_UNITS[fn](p)
    finally:
        so.minimize, so.linprog = orig["minimize"], orig["linprog"]
    out: dict = {}
    for name, value in res.items():
        _pf_flatten(name, value, out)
    if log["minimize"]:
        out["slsqp_success"] = np.array(log["minimize"], dtype=bool)
    if log["linprog"]:
        out["lp_success"] = np.array(log["linprog"], dtype=bool)
    return out


STAGES = {
    "dataset": stage_dataset,
    "dataset_trace": stage_dataset_trace,
    "units": stage_units,
    "train": stage_train,
    "portfolio": stage_portfolio,
    "cost_resilient": stage_cost_resilient,
}

if __name__ == "__main__":
    config_path = _require_config()
    import v27.config

    if Path(v27.config.DEFAULT_CONFIG_PATH).resolve() != config_path.resolve():
        sys.exit(f"v27 loaded {v27.config.DEFAULT_CONFIG_PATH}, expected V27_CONFIG={config_path}")
    if not v27.config._RAW_CFG:
        sys.exit(f"V27_CONFIG={config_path} is empty: refusing to run v27 with its defaults")
    STAGES[sys.argv[1]](Path(sys.argv[2]))
