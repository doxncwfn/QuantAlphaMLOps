"""architectures.gated_lstm_transformer: v27's HybridLstmTfm, bit-exact against the oracle on crafted inputs (`md_*`).

Init after the same seed, the eval/no_grad forward (transformer fast path, T16) with the gate alpha, the train-mode
forward after manual_seed (pre-flight ruling 1), the loss gradients and one clip + AdamW step.
"""
import json
import random

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from qam.common.errors import ConfigError
from qam.common.types import Batch, ModelInputs
from qam.model.architectures.base import Model
from qam.model.architectures.gated_lstm_transformer import GatedLstmTransformer
from qam.model.losses.soft_rank_spearman import SoftRankSpearman
from qam.model.metrics import MIN_CROSS_SECTION
from tests.oracle.parity import PARITY_THREADS, assert_bitexact, run_units

N_PARAMS = 46  # HybridLstmTfm with 2 LSTM and 2 transformer layers (notes-p2 §4)
LR, WEIGHT_DECAY, TAU = 3e-3, 1e-4, 0.1

# qam param -> v27 ModelConfig field. Every field is given, so the oracle's own config never fills one in.
V27_NAMES = {
    "hidden": "hidden_dim",
    "lstm_layers": "lstm_layers",
    "tfm_layers": "tfm_layers",
    "heads": "heads",
    "dropout": "dropout",
    "gate_temp": "gate_temp",
}
PARAMS = {
    # notes-p2 §8.3: 2 LSTM and 2 transformer layers for the inter-layer dropout and the deep copy.
    "md": {"hidden": 16, "lstm_layers": 2, "tfm_layers": 2, "heads": 2, "dropout": 0.2, "gate_temp": 5.0},
    # Every param off v27's defaults, so a param wired to the wrong module shows up.
    "mdalt": {"hidden": 8, "lstm_layers": 1, "tfm_layers": 3, "heads": 4, "dropout": 0.1, "gate_temp": 2.5},
}
SEEDS = {"md": 7, "mdalt": 11}


def _case(rng: np.random.Generator, params: dict, seed: int) -> dict:
    b, k, lookback, f, m = 4, 32, 6, 5, 4
    mask = rng.random((b, k)) > 0.15
    mask[0] = True
    mask[2] = False  # an all-padding date: v27 un-pads slot 0 (T20)
    mask[3] = False
    mask[3, :10] = True  # below MIN_CROSS_SECTION: no loss weight
    x = rng.standard_normal((b, k, lookback, f)).astype(np.float32)
    x[~mask] = 0.0  # padding slots are zeros, as the DataLoader builds them
    return {
        "md_cfg": json.dumps({V27_NAMES[p]: v for p, v in params.items()}),
        "md_seed": seed,
        "md_x": x,
        "md_mask": mask,
        "md_mkt": rng.standard_normal((b, m)).astype(np.float32),
        "md_y": rng.standard_normal((b, k)).astype(np.float32),
        "md_valid": mask & (rng.random((b, k)) > 0.05),
        "md_w": np.array([1.0, 0.5, 1.0, 0.25], dtype=np.float32),
        "md_lr": LR,
        "md_weight_decay": WEIGHT_DECAY,
        "md_min_stocks": MIN_CROSS_SECTION,
        "md_tau": TAU,
    }


@pytest.fixture(scope="module")
def cases():
    rng = np.random.default_rng(5)
    return {name: _case(rng, PARAMS[name], SEEDS[name]) for name in PARAMS}


@pytest.fixture(scope="module")
def oracle(cases, tmp_path_factory):
    return run_units(cases, workdir=tmp_path_factory.mktemp("units_model"), threads=PARITY_THREADS)


@pytest.fixture(autouse=True)
def _pinned_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(PARITY_THREADS)
    yield
    torch.set_num_threads(before)


def _batch(case: dict) -> Batch:
    b, k = case["md_mask"].shape
    return Batch(
        x=torch.from_numpy(case["md_x"]),
        market=torch.from_numpy(case["md_mkt"]),
        mask=torch.from_numpy(case["md_mask"]),
        rows=torch.arange(b, dtype=torch.int64),
        cols=torch.arange(k, dtype=torch.int64).expand(b, k).contiguous(),
    )


def _build(name: str, case: dict) -> GatedLstmTransformer:
    """Seeded as v27's seed_all (random, np.random, torch), then built as an experiment would build it."""
    seed = int(case["md_seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    _, _, lookback, f = case["md_x"].shape
    inputs = ModelInputs(n_features=f, market_dims=case["md_mkt"].shape[1], lookback=lookback)
    model = Model.load("gated_lstm_transformer", PARAMS[name], inputs=inputs)
    assert isinstance(model, GatedLstmTransformer)
    return model


def _state(model: nn.Module) -> dict[str, np.ndarray]:
    return {k: v.detach().clone().numpy() for k, v in model.state_dict().items()}


def _step(name: str, case: dict) -> dict[str, np.ndarray | Tensor]:
    """One step of v27's train_one_fold on the case, in the oracle driver's order."""
    model = _build(name, case)
    batch = _batch(case)
    y, valid, w = (torch.from_numpy(case[k]) for k in ("md_y", "md_valid", "md_w"))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    model.train()
    opt.zero_grad(set_to_none=True)
    torch.manual_seed(int(case["md_seed"]))
    scores = model(batch)
    loss = SoftRankSpearman(tau=TAU)(scores.float(), y, valid, w)
    loss.backward()
    out: dict = {"train_scores": scores.detach().numpy(), "loss": loss.detach().numpy()}
    for pname, param in model.named_parameters():
        assert param.grad is not None, pname
        out[f"grad.{pname}"] = param.grad.clone().numpy()
    out["grad_norm"] = nn.utils.clip_grad_norm_(model.parameters(), 1.0).numpy()
    opt.step()
    out.update({f"step.{k}": v for k, v in _state(model).items()})
    return out


def test_registered_with_explicit_params():
    assert "gated_lstm_transformer" in Model.names()
    Model.check("gated_lstm_transformer", PARAMS["md"])
    with pytest.raises(ConfigError, match="gate_temp"):
        Model.check("gated_lstm_transformer", {k: v for k, v in PARAMS["md"].items() if k != "gate_temp"})


@pytest.mark.parametrize("name", list(PARAMS))
def test_state_dict_keys_and_order_vs_oracle(cases, oracle, name):
    keys = list(_build(name, cases[name]).state_dict())
    assert keys == [str(n) for n in oracle[name]["param_names"]]
    if name == "md":
        assert len(keys) == N_PARAMS and keys[:3] == ["gate.proj.weight", "gate.proj.bias", "temporal.embed.0.weight"]


@pytest.mark.parametrize("name", list(PARAMS))
def test_init_vs_oracle_after_seed(cases, oracle, name):
    state = _state(_build(name, cases[name]))
    for key, value in state.items():
        assert_bitexact(value, oracle[name][f"init.{key}"], f"{name}.init.{key}")
    # T19: the transformer layers are deep copies of one layer, so they all start identical.
    layers = [k for k in state if k.startswith("cs_head.tfm.layers.0.")]
    for layer in range(1, PARAMS[name]["tfm_layers"]):
        for key in layers:
            assert np.array_equal(state[key], state[key.replace(".layers.0.", f".layers.{layer}.")]), key


@pytest.mark.parametrize("name", list(PARAMS))
def test_eval_forward_vs_oracle(cases, oracle, name):
    model = _build(name, cases[name])
    batch = _batch(cases[name])
    model.eval()
    with torch.no_grad():  # the transformer fast path, as v27's val and test (T16)
        scores = model(batch)
        alpha = model.feature_weights(batch)
    assert alpha is not None
    assert_bitexact(scores.numpy(), oracle[name]["eval_scores"], f"{name}.eval_scores")
    assert_bitexact(alpha.numpy(), oracle[name]["eval_alpha"], f"{name}.eval_alpha")


@pytest.mark.parametrize("name", list(PARAMS))
def test_train_forward_vs_oracle(cases, oracle, name):
    out = _step(name, cases[name])
    assert_bitexact(out["train_scores"], oracle[name]["train_scores"], f"{name}.train_scores")
    assert_bitexact(out["loss"], oracle[name]["loss"], f"{name}.loss")
    assert not np.array_equal(out["train_scores"], oracle[name]["eval_scores"])  # dropout is on


@pytest.mark.parametrize("name", list(PARAMS))
def test_grads_and_one_step_vs_oracle(cases, oracle, name):
    out = _step(name, cases[name])
    names = [str(n) for n in oracle[name]["param_names"]]
    for pname in names:
        assert_bitexact(out[f"grad.{pname}"], oracle[name][f"grad.{pname}"], f"{name}.grad.{pname}")
    assert_bitexact(out["grad_norm"], oracle[name]["grad_norm"], f"{name}.grad_norm")
    for pname in names:
        assert_bitexact(out[f"step.{pname}"], oracle[name][f"step.{pname}"], f"{name}.step.{pname}")


def test_padding_masked(cases, oracle):
    case = cases["md"]
    mask = case["md_mask"]
    model = _build("md", case)
    model.eval()
    with torch.no_grad():
        scores = model(_batch(case)).numpy()
    # Padding slots score exactly 0. Date 2 is all padding: un-padding its slot 0 keeps the attention finite (T20),
    # so the other dates are finite too.
    assert not mask[2].any() and np.isfinite(scores).all()
    assert (scores[~mask] == 0.0).all() and (scores[mask] != 0.0).all()
    assert_bitexact(scores, oracle["md"]["eval_scores"], "md.eval_scores")


def test_feature_weights_is_the_gate_alpha(cases):
    case = cases["md"]
    model = _build("md", case)
    batch = _batch(case)
    model.eval()
    with torch.no_grad():
        alpha = model.feature_weights(batch)
    f = case["md_x"].shape[-1]
    assert alpha.shape == (len(case["md_mkt"]), f) and alpha.dtype == torch.float32
    # MASTER gate: F * softmax, so the weights of a date sum to F.
    np.testing.assert_allclose(alpha.sum(1).numpy(), float(f), rtol=1e-5)


def test_feature_weights_default_none():
    class Plain(Model):
        name = "plain_probe"

        def __init__(self, inputs: ModelInputs):
            super().__init__(inputs)

        def score(self, batch):
            return batch.x.sum((2, 3))

    try:
        model = Model.load("plain_probe", inputs=ModelInputs(3, 2, 5))
        mask = torch.tensor([[True, False]])
        batch = Batch(
            x=torch.ones(1, 2, 5, 3),
            market=torch.zeros(1, 2),
            mask=mask,
            rows=torch.zeros(1, dtype=torch.int64),
            cols=torch.tensor([[0, -1]]),
        )
        assert model.feature_weights(batch) is None
        assert model(batch).tolist() == [[15.0, 0.0]]  # forward masks padding to 0
    finally:
        Model._registry.pop("plain_probe")


def test_runtime_args_must_be_accepted():
    class NoInputs(Model):
        name = "no_inputs_probe"

        def __init__(self, hidden: int):
            nn.Module.__init__(self)
            self.hidden = hidden

        def score(self, batch):
            raise AssertionError("not called")

    try:
        # Caught when the experiment is checked, before any run-time value exists.
        with pytest.raises(ConfigError, match="inputs"):
            Model.check("no_inputs_probe", {"hidden": 8})
        with pytest.raises(ConfigError, match="inputs"):
            Model.load("no_inputs_probe", {"hidden": 8}, inputs=ModelInputs(3, 2, 5))
    finally:
        Model._registry.pop("no_inputs_probe")
