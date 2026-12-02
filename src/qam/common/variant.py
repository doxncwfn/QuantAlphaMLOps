"""Registration and loading of variants (one class per file in a variant folder).

A direct subclass of ``Variant`` is a family (``Loss``, ``Model``, ``Strategy``...) with its own
registry. A subclass of a family that sets ``name`` registers itself under that name, so adding
a variant is adding a file; nothing else is edited.

A variant's ``__init__`` lists every param by name, so a typo in an experiment file is caught
when the file is loaded, never after hours of work. Values that only exist at run time (a
model's input sizes) are declared by the family in ``RUNTIME_ARGS`` and passed to ``load``; every variant's
``__init__`` must accept them, which ``check`` verifies too.
"""
from __future__ import annotations

import importlib
import inspect
import pkgutil
from abc import ABCMeta
from collections.abc import Iterable, Mapping
from typing import Any, ClassVar, Self

from qam.common.errors import ConfigError

_STARS = {inspect.Parameter.VAR_POSITIONAL: "*", inspect.Parameter.VAR_KEYWORD: "**"}


class Variant(metaclass=ABCMeta):
    name: ClassVar[str]
    RUNTIME_ARGS: ClassVar[tuple[str, ...]] = ()
    _registry: ClassVar[dict[str, type]]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if Variant in cls.__bases__:
            cls._registry = {}
            return
        name = cls.__dict__.get("name")
        if name is None:
            return
        family = cls._family()
        if name in family._registry:
            raise ConfigError(
                f"{family.__name__} {name!r} is defined twice: "
                f"{family._registry[name].__module__} and {cls.__module__}"
            )
        family._registry[name] = cls

    @classmethod
    def _family(cls) -> type[Variant]:
        for klass in cls.__mro__:
            if Variant in klass.__bases__:
                return klass
        raise TypeError(f"{cls.__name__} is not a variant family member")

    @classmethod
    def names(cls) -> list[str]:
        return sorted(cls._family()._registry)

    @classmethod
    def _get(cls, name: str) -> type:
        family = cls._family()
        try:
            return family._registry[name]
        except KeyError:
            raise ConfigError(
                f"unknown {family.__name__} {name!r}; choose one of {family.names()}"
            ) from None

    @classmethod
    def check(cls, name: str, params: Mapping[str, Any]) -> None:
        family = cls._family()
        klass = cls._get(name)
        accepted = []
        if klass.__init__ is not object.__init__:
            accepted = [p for p in inspect.signature(klass.__init__).parameters.values() if p.name != "self"]
        variadic = [f"{_STARS[a.kind]}{a.name}" for a in accepted if a.kind in _STARS]
        if variadic:
            raise ConfigError(
                f"{family.__name__} {name!r}: __init__ must list its params explicitly, not {variadic}"
            )
        runtime = set(family.RUNTIME_ARGS)
        # A variant that cannot take its run-time args would only fail when built, after the run has started.
        if not_accepted := sorted(runtime - {a.name for a in accepted}):
            raise ConfigError(
                f"{family.__name__} {name!r}: __init__ must accept the run-time args {not_accepted}"
            )
        allowed = {a.name for a in accepted} - runtime
        problems = []
        if unexpected := sorted(set(params) - allowed - runtime):
            problems.append(f"unexpected params {unexpected}")
        if given_at_run_time := sorted(runtime & set(params)):
            problems.append(f"{given_at_run_time} are given at run time, not in the experiment")
        if missing := sorted(a.name for a in accepted if a.default is a.empty and a.name in allowed - set(params)):
            problems.append(f"missing params {missing}")
        if problems:
            raise ConfigError(
                f"{family.__name__} {name!r}: " + "; ".join(problems) + f"; accepted params {sorted(allowed)}"
            )

    @classmethod
    def load(cls, name: str, params: Mapping[str, Any] | None = None, /, **runtime: Any) -> Self:
        expected = cls._family().RUNTIME_ARGS
        if set(runtime) != set(expected):
            # The caller (an executor), not the experiment file, is wrong: a programming error.
            raise TypeError(
                f"{cls._family().__name__}.load needs run-time args {list(expected)}, got {sorted(runtime)}"
            )
        params = params or {}
        cls.check(name, params)
        return cls._get(name)(**runtime, **params)


def discover(package: str, path: Iterable[str]) -> None:
    """Import every module of a variant folder so each class registers itself.

    Called from the folder's ``__init__.py``; adding a variant is adding a file.
    """
    for module in pkgutil.iter_modules(path):
        importlib.import_module(f"{package}.{module.name}")
