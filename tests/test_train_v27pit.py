"""`qam train v27pit_<role>` against the "v27 fixed" notebook's `run_experiment(role)`, bit for bit on CPU (P5-6;
notes-p5 §4, §8.2).

The notebook side is the `nb_train3` dump (tests/oracle/nb298.py): the nb_aligned data with the small model, 3 folds,
TRAIN_SUBSAMPLE < K (so iter_batches' randperm runs), raw_t1 and risk_t1 at 1 seed, risk_t5 at 2. The qam side runs
`qam data` then `qam train` through the CLI on the shipped v27pit files with the same cell-2 overrides
(tests/qam_nb298.py::nb_experiment), on the same warehouse, with QAM_DEVICE=cpu and QAM_THREADS=PARITY_THREADS (torch
starts at THREADS_BEFORE_FIT, so the run matches only if `qam train` applies QAM_THREADS itself).

Compared, with no tolerance:
- the fold blocks (first and last date, row count) that model.json records, against the notebook's folds;
- the history of seed SEED (the only one the notebook writes) and, for every seed, the selected epoch and its val IC
  and tail IC (the checkpoint meta);
- every tensor of every selected state, through NB_TO_QAM_KEYS: the notebook's model is one flat class, qam's nests
  the same modules (gate.weight <-> gate.proj.weight);
- the predictions and the gate alpha.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
import torch

from qam import cli
from qam.model.predictor import GATE_ALPHA_FILE, PREDICTIONS_FILE
from tests.oracle.nb298 import NB_ROLES, NB_SETUPS, NB_TRAIN3_SEEDS, load_npz
from tests.oracle.parity import PARITY_THREADS, assert_bitexact
from tests.qam_model_env import THREADS_BEFORE_FIT, set_env
from tests.qam_nb298 import nb_experiment, qam_data_experiment

pytestmark = pytest.mark.slow

SETUP = "nb_train3"
NB_SEED = 42  # the notebook's SEED (cell 2); its checkpoints are seed SEED + s and it writes the history of s = 0
# The notebook's flat HybridLstmTfm (NB:744-756) -> qam's gated_lstm_transformer, which nests the same modules built
# in the same order: MarketFeatureGate.proj, TemporalLstmAttention, CrossSectionalTransformerHead.
NB_TO_QAM_KEYS = (
    ("gate.", "gate.proj."),
    ("embed.", "temporal.embed."),
    ("lstm.", "temporal.lstm."),
    ("pool_proj.", "temporal.pool_proj."),
    ("pool_ln.", "temporal.pool_ln."),
    ("tfm.", "cs_head.tfm."),
    ("out_ln.", "cs_head.out_ln."),
    ("head.", "cs_head.head."),
)
HIST_COLUMNS = ("train_loss", "val_ic", "val_tail_ic", "val_score", "lr")


def qam_key(nb_key: str) -> str:
    (prefix, target), *rest = [(p, q) for p, q in NB_TO_QAM_KEYS if nb_key.startswith(p)]
    assert not rest, f"{nb_key}: more than one prefix maps it"
    return target + nb_key[len(prefix) :]


def nb_overrides(role: str) -> dict:
    """The setup's cell-2 overrides plus the role's N_SEEDS, which the driver sets per role (NB_TRAIN3_SEEDS)."""
    return {**NB_SETUPS[SETUP].overrides, "N_SEEDS": NB_TRAIN3_SEEDS[role]}


@dataclass(frozen=True)
class QamTrained:
    name: str
    run: Path  # runs/train/<id>
    model_doc: dict


@pytest.fixture(scope="module")
def qam_trained3(request, tmp_path_factory) -> dict[str, QamTrained]:
    """{role: QamTrained}: `qam data` then `qam train` of v27pit_<role> with the nb_train3 overrides, in one root."""
    warehouse = request.getfixturevalue(NB_SETUPS[SETUP].warehouse)
    root = tmp_path_factory.mktemp("qam_train3")
    out = {}
    for role in NB_ROLES:
        name = f"v27pit_{role}"
        qam_data_experiment(root, warehouse, name, nb_experiment(name, nb_overrides(role)))
        before = torch.get_num_threads()
        runs_before = set((root / "runs" / "train").glob("*")) if (root / "runs" / "train").exists() else set()
        with pytest.MonkeyPatch.context() as mp:
            set_env(mp, root, warehouse)  # the experiment file qam_data_experiment wrote stays in root/experiments
            mp.setenv("QAM_DEVICE", "cpu")
            mp.setenv("QAM_THREADS", str(PARITY_THREADS))
            torch.set_num_threads(THREADS_BEFORE_FIT)
            try:
                assert cli.main(["train", name]) == 0
            finally:
                torch.set_num_threads(before)
        (run,) = set((root / "runs" / "train").glob("*")) - runs_before
        out[role] = QamTrained(name, run, json.loads((run / "model.json").read_text()))
    return out


def _nb_runs(nb: Path, role: str) -> list[tuple[str, int]]:
    """(fold, seed) of the notebook's checkpoints, in training order (fold, then seed)."""
    stems = [p.stem.split("__") for p in nb.glob(f"ckpt__{role}__*__seed*.npz")]
    return sorted((fold, int(seed.removeprefix("seed"))) for _, _, fold, seed in stems)


def _ckpt_meta(nb: Path, role: str, fold: str, seed: int) -> dict:
    return json.loads((nb / f"ckpt__{role}__{fold}__seed{seed}.json").read_text())["meta"]


def _days(values: np.ndarray, where: str) -> np.ndarray:
    """Dates as datetime64[D]. The notebook's frames hold midnight timestamps (its calendar is datetime64[D]; parquet
    reads them back as datetime64[ms]); qam's are pl.Date. The cast to days is checked to drop nothing."""
    values = np.asarray(values)
    days = values.astype("datetime64[D]")
    assert np.array_equal(days.astype(values.dtype), values), f"{where}: dates that are not whole days"
    return days


# ---- the setup exercises the training paths ----


def test_nb_train3_exercises_the_training_paths(nb_train3):
    # notes-p2 §1 RNG row 4, §5: TRAIN_SUBSAMPLE < K draws a randperm per batch; at least one run stops early, at
    # least one epoch trains at the halved learning rate (ReduceLROnPlateau after 3 bad epochs), the tail IC
    # qualifies on some val days, and the runs do not all select the same epoch.
    c = json.loads((nb_train3 / "meta.json").read_text())["constants"]
    assert c["TRAIN_SUBSAMPLE"] < c["K"]
    hists = [json.loads(p.read_text()) for p in nb_train3.glob("hist_*.json")]
    assert len(hists) == len(NB_ROLES) * c["N_FOLDS"]
    assert any(len(h) < c["MAX_EPOCHS"] for h in hists), "no early stop"
    assert any(e["lr"] == c["LR"] / 2 for h in hists for e in h), "the learning rate never halved"
    assert any(e["val_tail_ic"] != -1.0 for h in hists for e in h), "no tail-IC day"
    epochs = [_ckpt_meta(nb_train3, r, f, s)["best_epoch"] for r in NB_ROLES for f, s in _nb_runs(nb_train3, r)]
    assert len(set(epochs)) > 1, "every run selected the same epoch"
    assert {r: len({s for _, s in _nb_runs(nb_train3, r)}) for r in NB_ROLES} == NB_TRAIN3_SEEDS


def test_key_map_covers_both_models(nb_train3, qam_trained3):
    nb_keys = list(load_npz(nb_train3 / "ckpt__raw_t1__fold_01__seed42.npz"))
    qam_keys = list(torch.load(qam_trained3["raw_t1"].run / "models" / "fold_01" / "seed_42.pt", weights_only=True))
    mapped = [qam_key(k) for k in nb_keys]
    assert len(set(mapped)) == len(mapped) == len(nb_keys)
    # Every key on both sides, in the same order (the construction order is the RNG order of the inits).
    assert mapped == qam_keys
    assert {p for p, _ in NB_TO_QAM_KEYS} == {next(p for p, _ in NB_TO_QAM_KEYS if k.startswith(p)) for k in nb_keys}


# ---- qam train vs run_experiment ----


@pytest.mark.parametrize("role", NB_ROLES)
def test_folds(nb_train3, qam_trained3, role):
    nb, doc = nb_train3, qam_trained3[role].model_doc
    folds = load_npz(nb / f"folds__{role}.npz")
    names = sorted({k.split("__")[0] for k in folds})
    assert doc["folds"] == names
    assert doc["seeds"] == [NB_SEED + s for s in range(NB_TRAIN3_SEEDS[role])]
    for fold in names:
        meta = _ckpt_meta(nb, role, fold, NB_SEED)
        for block in ("train", "val", "test"):
            rows = len(folds[f"{fold}__{block}"])
            expected = {"first": meta[f"{block}_start"], "last": meta[f"{block}_end"], "rows": rows}
            assert doc["fold_dates"][fold][block] == expected, (fold, block)


@pytest.mark.parametrize("role", NB_ROLES)
def test_history_and_selected_epoch(nb_train3, qam_trained3, role):
    nb = nb_train3
    history = pl.read_parquet(qam_trained3[role].run / "history.parquet")
    runs = _nb_runs(nb, role)
    assert history.select("fold", "seed").unique(maintain_order=True).rows() == runs
    for fold, seed in runs:
        where = f"{role} {fold} seed {seed}"
        ours = history.filter((pl.col("fold") == fold) & (pl.col("seed") == seed))
        meta = _ckpt_meta(nb, role, fold, seed)
        selected = ours.filter(pl.col("selected"))
        assert selected["epoch"].to_list() == [meta["best_epoch"]], where
        assert selected["val_ic"].to_list() == [meta["val_ic"]], where
        assert selected["val_tail_ic"].to_list() == [meta["val_tail_ic"]], where
        if seed != NB_SEED:
            continue  # run_experiment writes the history of its first seed only (hist0)
        hist = json.loads((nb / f"hist_{role}_{fold}.json").read_text())
        assert ours["epoch"].to_list() == [int(e["epoch"]) for e in hist], where
        for column in HIST_COLUMNS:
            expected = np.array([e[column] for e in hist], dtype=np.float64)
            assert_bitexact(ours[column].to_numpy(), expected, f"{where} {column}")


@pytest.mark.parametrize("role", NB_ROLES)
def test_selected_weights(nb_train3, qam_trained3, role):
    for fold, seed in _nb_runs(nb_train3, role):
        where = f"{role} {fold} seed {seed}"
        nb_state = load_npz(nb_train3 / f"ckpt__{role}__{fold}__seed{seed}.npz")
        state = torch.load(qam_trained3[role].run / "models" / fold / f"seed_{seed}.pt", weights_only=True)
        assert [qam_key(k) for k in nb_state] == list(state), f"{where} keys"
        for key, value in nb_state.items():
            ours = state[qam_key(key)]
            expected = torch.from_numpy(value)
            assert ours.dtype == expected.dtype, f"{where} {key}"
            assert torch.equal(ours, expected), f"{where} {key}"


@pytest.mark.parametrize("role", NB_ROLES)
def test_predictions(nb_train3, qam_trained3, role):
    nb = pd.read_parquet(nb_train3 / f"predictions_{role}.parquet")
    ours = pl.read_parquet(qam_trained3[role].run / PREDICTIONS_FILE)
    assert list(nb.columns) == ours.columns == ["date", "security_id", "score", "label", "fold"]
    assert len(nb) == ours.height > 0
    assert_bitexact(_days(ours["date"].to_numpy(), "qam"), _days(nb["date"].to_numpy(), "notebook"), f"{role} date")
    for column in ("security_id", "score", "label"):  # int64, f32, f32 on both sides; NaN labels equal
        assert_bitexact(ours[column].to_numpy(), nb[column].to_numpy(), f"{role} {column}")
    assert ours["fold"].to_list() == nb["fold"].tolist()
    assert nb["label"].isna().any(), "no NaN label: the mask path is not exercised"


@pytest.mark.parametrize("role", NB_ROLES)
def test_gate_alpha(nb_train3, qam_trained3, role):
    nb = pd.read_parquet(nb_train3 / f"gate_alpha_{role}.parquet")  # indexed by date, sorted, one row per date
    ours = pl.read_parquet(qam_trained3[role].run / GATE_ALPHA_FILE)
    assert ours.columns == ["date", *nb.columns]
    assert len(nb) == ours.height > 0
    assert_bitexact(_days(ours["date"].to_numpy(), "qam"), _days(nb.index.to_numpy(), "notebook"), f"{role} date")
    for column in nb.columns:
        assert_bitexact(ours[column].to_numpy(), nb[column].to_numpy(), f"{role} {column}")
