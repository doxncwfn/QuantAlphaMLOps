import inspect
from abc import abstractmethod

import pytest

from qam.common.errors import ConfigError
from qam.common.variant import Variant


class Loss(Variant):
    pass


class Dummy(Loss):
    name = "dummy"

    def __init__(self, tau: float):
        self.tau = tau


class WithDefault(Loss):
    name = "with_default"

    def __init__(self, tau: float = 0.1):
        self.tau = tau


class Identity(Loss):
    name = "identity"


class Loose(Loss):
    name = "loose"

    def __init__(self, **params):
        self.params = params


class Selector(Variant):
    pass


class DummySelector(Selector):
    name = "dummy"

    def __init__(self):
        pass


class Net(Variant):
    RUNTIME_ARGS = ("inputs",)


class TinyNet(Net):
    name = "tiny"

    def __init__(self, inputs, hidden: int):
        self.inputs, self.hidden = inputs, hidden


class Scorer(Variant):
    @abstractmethod
    def __call__(self, x): ...


def test_load_builds_registered_variant():
    obj = Loss.load("dummy", {"tau": 0.2})
    assert isinstance(obj, Dummy) and obj.tau == 0.2


def test_unknown_name_lists_choices():
    with pytest.raises(ConfigError, match="dummy"):
        Loss.check("nope", {})


def test_unexpected_param():
    with pytest.raises(ConfigError, match="foo"):
        Loss.check("dummy", {"tau": 0.1, "foo": 1})


def test_missing_param():
    with pytest.raises(ConfigError, match="tau"):
        Loss.check("dummy", {})
    Loss.check("with_default", {})


def test_no_param_variant_rejects_any_param():
    Loss.check("identity", {})
    with pytest.raises(ConfigError, match="foo"):
        Loss.check("identity", {"foo": 1})


def test_kwargs_in_variant_init_rejected():
    with pytest.raises(ConfigError, match="explicitly"):
        Loss.check("loose", {})


def test_runtime_args_are_neither_required_nor_allowed_in_params():
    Net.check("tiny", {"hidden": 8})
    with pytest.raises(ConfigError, match="hidden"):
        Net.check("tiny", {})
    with pytest.raises(ConfigError, match="inputs"):
        Net.check("tiny", {"hidden": 8, "inputs": 3})
    net = Net.load("tiny", {"hidden": 8}, inputs="X")
    assert net.inputs == "X" and net.hidden == 8


def test_load_requires_exactly_the_runtime_args():
    with pytest.raises(TypeError, match="inputs"):
        Net.load("tiny", {"hidden": 8})
    with pytest.raises(TypeError, match="extra"):
        Loss.load("dummy", {"tau": 0.1}, extra=1)


def test_variant_missing_an_abstract_method_cannot_be_built():
    class Half(Scorer):
        name = "half"

    try:
        assert inspect.isabstract(Half)
        with pytest.raises(TypeError, match="abstract"):
            Scorer.load("half")
    finally:
        Scorer._registry.pop("half")


def test_families_are_separate():
    assert set(Loss.names()) == {"dummy", "with_default", "identity", "loose"}
    assert Selector.names() == ["dummy"]
    assert isinstance(Selector.load("dummy"), DummySelector)


def test_duplicate_name_rejected():
    with pytest.raises(ConfigError, match="dummy"):

        class Again(Loss):
            name = "dummy"

            def __init__(self, tau: float):
                pass


def test_discover_imports_every_module_in_a_variant_folder(tmp_path, monkeypatch):
    import sys

    from qam.common.variant import discover

    pkg = tmp_path / "fake_losses"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "huber.py").write_text(
        "from tests.test_variant import Loss\n"
        "class Huber(Loss):\n"
        "    name = 'huber'\n"
        "    def __init__(self, delta: float = 1.0):\n"
        "        self.delta = delta\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    import fake_losses

    discover(fake_losses.__name__, fake_losses.__path__)
    assert "huber" in Loss.names()
    assert Loss.load("huber").delta == 1.0
    del sys.modules["fake_losses.huber"]
    Loss._registry.pop("huber")
