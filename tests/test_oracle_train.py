"""The oracle `train` stage and the `units` cases for P2: what every later P2 parity test compares against."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from tests.oracle.parity import PARITY_THREADS, TRAIN_CONFIGS, qam_model_sections, run_units, train_overrides
from tests.oracle.runner import REPO, run_oracle

N_PARAMS = 46  # HybridLstmTfm with 2 LSTM and 2 transformer layers (notes-p2 §4)


def _runs(out: Path) -> list[str]:
    meta = json.loads((out / "meta.json").read_text())
    return [f"{fold}_s{seed}" for fold in meta["folds"] for seed in meta["seeds"]]


def _hists(out: Path) -> dict[str, dict]:
    return {key: json.loads((out / f"hist_{key}.json").read_text()) for key in _runs(out)}


def test_train_stage_dumps(oracle_train):
    out = oracle_train("train_degenerate")
    folds = json.loads((out / "folds.json").read_text())
    assert [f["name"] for f in folds["folds"]] == ["fold_01", "fold_02"]
    assert isinstance(folds["cut"], int) and folds["cut"] >= 0
    for fold in folds["folds"]:
        for part in ("train", "val", "test"):
            assert fold[part] and all(len(d) == 10 for d in fold[part]), (fold["name"], part)
    assert _runs(out) == ["fold_01_s42", "fold_02_s42"]
    for key in _runs(out):
        for name in (f"init_{key}.pt", f"best_{key}.pt", f"batches_{key}.npz", f"hist_{key}.json", f"raw_{key}.npz"):
            assert (out / name).is_file(), name
        for name in (f"init_{key}.pt", f"best_{key}.pt"):
            state = torch.load(out / name, weights_only=True)
            assert len(state) == N_PARAMS and next(iter(state)) == "gate.proj.weight"
        with np.load(out / f"batches_{key}.npz") as b:
            assert {"date_index", "cols", "batch_size", "epoch", "loss", "n_randperm"} <= set(b.files)
            assert b["batch_size"].sum() == len(b["date_index"]) == len(b["cols"])
            assert len(b["loss"]) == len(b["batch_size"]) == len(b["epoch"])
            assert b["loss"].dtype == np.float32
        with np.load(out / f"raw_{key}.npz") as r:
            assert {"scores", "mask", "rows", "alpha"} <= set(r.files)
            assert r["scores"].shape == r["mask"].shape and r["mask"].dtype == bool
            assert len(r["rows"]) == len(r["scores"]) == len(r["alpha"])
    v27 = out / "alpha"
    for fold in ("fold_01", "fold_02"):
        for name in (f"preds_risk_t5_{fold}.parquet", f"alpha_risk_t5_{fold}.parquet", f"hist_risk_t5_{fold}.json"):
            assert (v27 / name).is_file(), name
    for name in ("predictions_risk_t5.parquet", "gate_alpha_risk_t5.parquet"):
        assert (v27 / name).is_file(), name


def test_train_degenerate_fold_has_no_qualifying_day(oracle_train):
    # The point of this config (notes-p2 §3, T1, T4): fold_01 has no day with 20 valid names, so every epoch
    # scores the -1.5 sentinel, the best epoch is 1, and the zero-loss batches still step AdamW.
    out = oracle_train("train_degenerate")
    h = _hists(out)["fold_01_s42"]
    assert [e["val_score"] for e in h["hist"]] == [-1.5] * len(h["hist"])
    assert [e["train_loss"] for e in h["hist"]] == [0.0] * len(h["hist"])
    assert h["best_epoch"] == 1
    init = torch.load(out / "init_fold_01_s42.pt", weights_only=True)
    best = torch.load(out / "best_fold_01_s42.pt", weights_only=True)
    assert any(not torch.equal(init[k], best[k]) for k in init)


def test_train_wide_exercises_paths(oracle_train):
    out = oracle_train("train_wide")
    lr = TRAIN_CONFIGS["train_wide"].overrides["train"]["lr"]
    max_epochs = TRAIN_CONFIGS["train_wide"].overrides["train"]["max_epochs"]
    hists = _hists(out)
    assert len(hists) == 4
    assert any(len(h["hist"]) < max_epochs for h in hists.values()), "no early stop"
    assert any(e["lr"] == lr / 2 for h in hists.values() for e in h["hist"]), "LR never halved"
    assert any(e["val_tail_ic"] != -1.0 for h in hists.values() for e in h["hist"]), "no tail-IC day"
    for key in hists:
        with np.load(out / f"batches_{key}.npz") as b:
            assert int(b["n_randperm"]) == len(b["batch_size"]) > 0, key
            assert b["cols"].shape[1] == 100


def test_driver_pins_threads(oracle_train, tmp_path):
    out = oracle_train("train_degenerate")
    meta = json.loads((out / "meta.json").read_text())
    assert meta["threads"] == meta["threads_end"] == PARITY_THREADS
    assert json.loads((out.parents[1] / "train_args.json").read_text())["threads"] == PARITY_THREADS
    # Without its arguments the stage refuses to train (it would run with the machine's thread count).
    with pytest.raises(RuntimeError, match="train_args.json"):
        run_oracle("train", warehouse=tmp_path / "unused.duckdb", workdir=tmp_path)


def _model_case(rng: np.random.Generator) -> dict:
    b, k, lookback, f, m = 3, 24, 6, 5, 4
    mask = rng.random((b, k)) > 0.2
    mask[0] = True
    mask[2] = False  # an all-padding date: v27 un-pads slot 0 (T20)
    return {
        "md_cfg": json.dumps({"hidden_dim": 16, "heads": 2}),
        "md_seed": 7,
        "md_x": rng.standard_normal((b, k, lookback, f)).astype(np.float32),
        "md_mask": mask,
        "md_mkt": rng.standard_normal((b, m)).astype(np.float32),
        "md_y": rng.standard_normal((b, k)).astype(np.float32),
        "md_valid": mask.copy(),
        "md_w": np.ones(b, dtype=np.float32),
    }


def _units_cases() -> dict:
    rng = np.random.default_rng(0)
    model = _model_case(rng)
    valid = np.ones((4, 30), dtype=bool)
    valid[1, :25] = False  # 5 valid names: below min_stocks
    valid[3] = False
    calendar = pd.bdate_range("2017-01-02", periods=120).values.astype("datetime64[D]")

    def metric_case(n: int) -> dict:
        return {
            "mt_scores": rng.standard_normal((1, n)).astype(np.float32),
            "mt_y": rng.standard_normal((1, n)).astype(np.float32),
            "mt_valid": np.ones((1, n), dtype=bool),
            "mt_q": 0.05,
        }

    folds = {"fo_decision": np.arange(10, 120, dtype=np.int64), "fo_calendar": calendar, "fo_test_end": "2017-12-31"}
    return {
        "md": model,
        "mdagain": dict(model),
        "ls": {
            "ls_scores": rng.standard_normal((4, 30)).astype(np.float32),
            "ls_y": rng.standard_normal((4, 30)).astype(np.float32),
            "ls_valid": valid,
            "ls_w": np.array([1.0, 0.5, 0.25, 1.0], dtype=np.float32),
            "ls_min_stocks": 20,
            "ls_tau": 0.1,
        },
        "lszero": {
            "ls_scores": rng.standard_normal((2, 30)).astype(np.float32),
            "ls_y": rng.standard_normal((2, 30)).astype(np.float32),
            "ls_valid": valid[[1, 3]],
            "ls_w": np.ones(2, dtype=np.float32),
        },
        "mt40": metric_case(40),
        "mt50": metric_case(50),
        "zs": {"zs_scores": rng.standard_normal((3, 8)).astype(np.float32), "zs_mask": valid[[0, 1, 3], :8]},
        "dw": {"dw_train": np.arange(60, 248, dtype=np.int64), "dw_total": 400, "dw_halflife": 1500},
        "dwoff": {"dw_train": np.arange(60, 248, dtype=np.int64), "dw_total": 400, "dw_halflife": 0},
        "fo": {
            **folds, "fo_test_start": str(calendar[80]), "fo_n_folds": 2, "fo_purge": 6, "fo_embargo": 5,
            "fo_val_days": 20,
        },
        # T10: test starts at decision position 10, so hist_end and train_end go negative and slice from the end.
        "foneg": {
            **folds, "fo_test_start": str(calendar[20]), "fo_n_folds": 1, "fo_purge": 6, "fo_embargo": 5,
            "fo_val_days": 400,
        },
    }  # fmt: skip


def test_units_model_cases_roundtrip(tmp_path):
    workdir = tmp_path / "units"
    out = run_units(_units_cases(), workdir=workdir, threads=PARITY_THREADS)
    assert json.loads((workdir / "out" / "units" / "meta.json").read_text())["scalars"]["threads"] == PARITY_THREADS

    md = out["md"]
    names = [str(n) for n in md["param_names"]]
    assert len(names) == N_PARAMS and names[:2] == ["gate.proj.weight", "gate.proj.bias"]
    for name in names:
        for stage in ("init", "grad", "step"):
            assert md[f"{stage}.{name}"].dtype == np.float32, (stage, name)
    assert any(not np.array_equal(md[f"init.{n}"], md[f"step.{n}"]) for n in names)
    mask = _units_cases()["md"]["md_mask"]
    assert md["eval_scores"].shape == mask.shape and (md["eval_scores"][~mask] == 0).all()
    assert md["eval_alpha"].shape == (3, 5)
    np.testing.assert_allclose(md["eval_alpha"].sum(1), 5.0, rtol=1e-5)
    assert not np.array_equal(md["train_scores"], md["eval_scores"])  # dropout is on in train mode
    assert np.isfinite(md["loss"]) and md["loss"] > 0 and np.isfinite(md["grad_norm"])
    # Ruling 1: manual_seed right before the train-mode forward, with pinned threads, makes it reproducible.
    for name, value in md.items():
        np.testing.assert_array_equal(out["mdagain"][name], value, err_msg=name)
    # md_sd.<param>: given weights replace the seeded init, so another seed with md's init forwards the same.
    reload = {**_units_cases()["md"], "md_seed": 8, **{f"md_sd.{n}": md[f"init.{n}"] for n in names}}
    back = run_units({"mdsd": reload}, workdir=tmp_path / "units_sd", threads=PARITY_THREADS)["mdsd"]
    assert not np.array_equal(back["init.gate.proj.weight"], md["init.gate.proj.weight"])
    np.testing.assert_array_equal(back["eval_scores"], md["eval_scores"])
    np.testing.assert_array_equal(back["eval_alpha"], md["eval_alpha"])

    ls = out["ls"]
    assert ls["loss"].shape == () and np.isfinite(ls["loss"]) and ls["grad"].shape == (4, 30)
    for name in ("soft_rank", "masked_rank_scores", "masked_rank_y"):
        assert ls[name].shape == (4, 30)
    assert ls["masked_corr"].shape == (4,)
    assert out["lszero"]["loss"] == 0.0 and (out["lszero"]["grad"] == 0).all()  # T1: finite zero

    assert len(out["mt40"]["tail_ic"]) == 0 and len(out["mt50"]["tail_ic"]) == 1  # TAIL_MIN_NAMES = 6
    assert len(out["mt40"]["rank_ic"]) == 1 and len(out["mt50"]["top_hit"]) == len(out["mt50"]["bot_hit"]) == 1

    assert (out["zs"]["zscore"][2] == 0).all()  # an empty row stays 0

    assert out["dw"]["day_weights"].dtype == np.float32 and out["dw"]["day_weights"][247] == 1.0
    assert out["dw"]["day_weights"][60] < 1.0 and (out["dwoff"]["day_weights"] == 1.0).all()

    assert [str(n) for n in out["fo"]["fold_names"]] == ["fold_01", "fold_02"]
    fo = out["fo"]
    assert fo["fold_01_train"][-1] < fo["fold_01_val"][0] < fo["fold_01_val"][-1] < fo["fold_01_test"][0]
    neg = out["foneg"]
    assert len(neg["fold_01_train"]) == 110 - 6  # decision_idx[:-6]: almost every row, overlapping val and test
    assert neg["fold_01_train"][-1] > neg["fold_01_test"][0]


def test_units_model_case_needs_pinned_threads(tmp_path):
    with pytest.raises(RuntimeError, match="threads"):
        run_units({"md": _model_case(np.random.default_rng(0))}, workdir=tmp_path)


def test_qam_model_sections_follow_the_shipped_experiment():
    shipped = yaml.safe_load((REPO / "src" / "qam" / "model" / "experiments" / "v27_risk_t5.yaml").read_text())
    del shipped["data"]

    def shape(d):
        return {k: shape(v) if isinstance(v, dict) else None for k, v in d.items()}

    assert shape(qam_model_sections({})) == shape(shipped)

    cfg = TRAIN_CONFIGS["train_wide"]
    sections = qam_model_sections(train_overrides("train_wide"), experiment=cfg.experiment, n_seeds=cfg.n_seeds)
    assert sections["architecture"] == {
        "name": "gated_lstm_transformer",
        "params": {"hidden": 16, "lstm_layers": 2, "tfm_layers": 2, "heads": 2, "dropout": 0.2, "gate_temp": 5.0},
    }
    assert sections["training"] == {
        "target": "risk_5d", "seed": 42, "n_seeds": 2, "max_epochs": 8, "patience": 4, "lr": 0.003,
        "weight_decay": 1.0e-4, "grad_clip": 1.0, "batch_dates": 16, "shuffle": True, "subsample_stocks": 100,
        "time_decay_halflife": 1500,
    }  # fmt: skip
    assert sections["evaluation"] == {"target": "raw_5d", "tail_q": 0.05}
    assert sections["splits"] == {"test_start": "2017-09-01", "n_folds": 2, "val_days": 100, "embargo": 5}
    assert sections["inputs"] == {"lookback": 60, "max_missing": 2}
    # train_subsample >= top_k never draws randperm in v27 (T12): qam's null.
    assert qam_model_sections({})["training"]["subsample_stocks"] is None
    raw = qam_model_sections({}, experiment="raw_t1")
    assert raw["training"]["target"] == "raw_1d" and raw["evaluation"]["target"] == "raw_1d"
    with pytest.raises(ValueError, match="min_stocks"):
        qam_model_sections({"train": {"min_stocks": 10}})
