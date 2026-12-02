"""Read an experiment file once, check it once, freeze it.

The executor of each task (DataProcessor, Trainer, Simulator) declares the schema of the part
it owns as a nested ``Config(Strict)``. Variant choices are ``{name, params}`` and are checked
against the chosen class's ``__init__``. Derived values are not in any schema, so a file that
declares one is rejected by ``extra="forbid"``.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import UnionType
from typing import Annotated, Any, TypeVar, Union, get_args, get_origin

import yaml
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, PlainSerializer, PrivateAttr, ValidationError

from qam.common.errors import ConfigError
from qam.common.variant import Variant

log = logging.getLogger("qam.config")

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIRS: dict[str, str] = {
    "data": "model/experiments",
    "train": "model/experiments",
    "portfolio": "portfolio/experiments",
}
# The name becomes a file name and part of a run dir name: no separators, no "." or "..".
EXPERIMENT_NAME = re.compile(r"[A-Za-z0-9_.-]+")


@dataclass(frozen=True)
class Override:
    """A --start/--end value that replaced the experiment file's data.period value."""

    field: str
    old: Any  # as written in the file (None if absent)
    new: dt.date


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    # Set by load_experiment on the experiment it returns; not a field, so never dumped or hashed.
    _overrides: tuple[Override, ...] = PrivateAttr(default=())


class FrozenDict(dict):
    """A dict that refuses changes. Unlike ``MappingProxyType`` it pickles and deep-copies, which
    spawned DataLoader workers and remote runners need."""

    def _read_only(self, *args: Any, **kwargs: Any) -> None:
        raise TypeError("experiment params are read-only")

    __setitem__ = __delitem__ = __ior__ = clear = pop = popitem = setdefault = update = _read_only

    def __reduce__(self) -> tuple:
        return (FrozenDict, (dict(self),))


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return FrozenDict({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    return value


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _thaw(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_thaw(v) for v in value]
    return value


# frozen=True stops reassigning a field, not editing a dict inside it; params are frozen deep so
# the run cannot drift from the resolved file and its hash. Dumps give plain dicts and lists back.
FrozenParams = Annotated[Mapping[str, Any], AfterValidator(_freeze), PlainSerializer(_thaw)]


class VariantSpec(Strict):
    name: str
    params: FrozenParams = Field(default_factory=FrozenDict)

    @staticmethod
    def of(family: type[Variant]) -> Any:
        def _check(spec: VariantSpec) -> VariantSpec:
            family.check(spec.name, spec.params)
            return spec

        return Annotated[VariantSpec, AfterValidator(_check)]


S = TypeVar("S", bound=Strict)


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that refuses a key given twice in one mapping (PyYAML keeps the last silently)."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        seen = set()
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                continue
            key = self.construct_object(key_node, deep=True)
            try:
                duplicate = key in seen
            except TypeError:
                continue  # unhashable key: the base constructor reports it
            if duplicate:
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping", node.start_mark, f"duplicate key {key!r}", key_node.start_mark
                )
            seen.add(key)
        return super().construct_mapping(node, deep)


def _read_yaml(path: Path) -> Any:
    try:
        return yaml.load(path.read_text(), Loader=_UniqueKeyLoader)
    except yaml.YAMLError as err:
        raise ConfigError(f"{path}: invalid YAML: {err}") from None


def _model_at(schema: type[BaseModel], loc: tuple) -> type[BaseModel] | None:
    """The model that validates the mapping at ``loc``, for the list of keys allowed there."""
    model: Any = schema
    for part in loc:
        field = model.model_fields.get(part) if isinstance(part, str) else None
        if field is None:
            return None
        model = field.annotation
        if get_origin(model) in (Union, UnionType):
            members = [a for a in get_args(model) if a is not type(None)]
            model = members[0] if len(members) == 1 else None
        if not (isinstance(model, type) and issubclass(model, BaseModel)):
            return None
    return model


def _explain(path: Path, err: ValidationError, schema: type[BaseModel]) -> str:
    hints = {}
    for e in err.errors():
        if e["type"] == "extra_forbidden":
            where = e["loc"][:-1]
            model = _model_at(schema, where)
            if model is not None:
                at = ".".join(map(str, where)) or "top level"
                hints[where] = f"allowed keys at {at}: {sorted(model.model_fields)}"
    return "\n".join([f"{path}: {err}", *hints.values()])


def experiment_path(task: str, name: str) -> Path:
    if task not in EXPERIMENT_DIRS:
        raise ConfigError(f"unknown task {task!r}; choose one of {sorted(EXPERIMENT_DIRS)}")
    if not EXPERIMENT_NAME.fullmatch(name) or name in (".", ".."):
        raise ConfigError(f"invalid experiment name {name!r}: use letters, digits, '_', '.' and '-' only")
    folder = Path(EXPERIMENT_DIRS[task])
    if not folder.is_absolute():
        folder = PACKAGE_ROOT / folder
    path = folder / f"{name}.yaml"
    if not path.exists():
        available = sorted(p.stem for p in folder.glob("*.yaml"))
        raise ConfigError(f"no experiment {name!r} in {folder}; available: {available}")
    return path


def _override_period(raw: dict, field: str, value: dt.date) -> Override | None:
    try:
        period = raw["data"]["period"]
    except (KeyError, TypeError):
        raise ConfigError("--start/--end need a data.period section in the experiment") from None
    old = period.get(field)
    period[field] = value
    return Override(field, old, value) if old != value else None


def overrides(exp: Strict) -> tuple[Override, ...]:
    """The --start/--end values that replaced the file's, as load_experiment recorded them on `exp`."""
    return exp._overrides


def log_overrides(found: Iterable[Override], logger: logging.Logger = log) -> None:
    """Warn once per override. load_experiment calls it; an executor calls it again inside its run (run.log)."""
    for o in found:
        logger.warning("--%s %s differs from the experiment (%s); using the command line", o.field, o.new, o.old)


def load_experiment(
    task: str,
    name: str,
    schema: type[S],
    *,
    start: dt.date | None = None,
    end: dt.date | None = None,
) -> tuple[S, dict]:
    path = experiment_path(task, name)
    raw = _read_yaml(path) or {}
    if (start or end) and task != "data":
        raise ConfigError("--start/--end are accepted only by the data task")
    found = []
    for field, value in (("start", start), ("end", end)):
        if value and (o := _override_period(raw, field, value)):
            found.append(o)
    log_overrides(found)
    try:
        exp = schema.model_validate(raw)
    except ValidationError as err:
        raise ConfigError(_explain(path, err, schema)) from None
    exp._overrides = tuple(found)
    return exp, exp.model_dump(mode="json")


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, (dt.date, dt.datetime)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"cannot hash {type(obj).__name__}")


def content_hash(obj: Any) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_jsonable)
    return hashlib.sha256(text.encode()).hexdigest()
