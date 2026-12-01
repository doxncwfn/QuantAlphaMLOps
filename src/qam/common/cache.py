"""Feature and target tables stored by content hash: same inputs, same table, built once.

data/<kind>/<key>/<array>.npy + manifest.json. The key hashes the experiment's data section
and the bytes of the code that builds the table, so editing that code also yields a new table.
A table is visible only once complete: it is written to a temp dir and renamed into place.
Writing a key that already exists keeps the existing table: same key, same content.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from qam.common.config import PACKAGE_ROOT, content_hash
from qam.common.io import atomic_write_text
from qam.common.settings import settings

KINDS = ("features", "targets")
log = logging.getLogger("qam.cache")


def _code_id(file: Path) -> str:
    # Relative to the package, so the same code gives the same key in every checkout; a path,
    # not a file name, because every variant folder has its own base.py.
    path = Path(file).resolve()
    try:
        return path.relative_to(PACKAGE_ROOT).as_posix()
    except ValueError:
        return str(path)


class TableStore:
    def __init__(self, kind: str):
        if kind not in KINDS:
            raise ValueError(f"unknown table kind {kind!r}; choose one of {KINDS}")
        self.kind = kind

    @property
    def root(self) -> Path:
        return settings().data_root / self.kind

    @staticmethod
    def code_hashes(code_files: Sequence[Path]) -> dict[str, str]:
        """{package-relative file: sha256 of its bytes}, as hashed into the key."""
        return {_code_id(f): hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in code_files}

    @staticmethod
    def key_of(spec: dict, code: Mapping[str, str]) -> str:
        """The key of a spec and code_hashes(): a manifest's `spec` and `code` re-hash to its key."""
        return content_hash({"spec": spec, "code": dict(code)})

    def key(self, spec: dict, code_files: Sequence[Path]) -> str:
        return self.key_of(spec, self.code_hashes(code_files))

    def manifest(self, key: str) -> dict:
        return json.loads((self.path(key) / "manifest.json").read_text())

    def path(self, key: str) -> Path:
        return self.root / key

    def exists(self, key: str) -> bool:
        return (self.path(key) / "manifest.json").exists()

    def write(self, key: str, arrays: Mapping[str, np.ndarray], manifest: dict) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        target = self.path(key)
        tmp = Path(tempfile.mkdtemp(prefix=f".{key[:12]}-", dir=self.root))
        try:
            meta = dict(manifest, key=key, created=dt.datetime.now(dt.timezone.utc).isoformat(), arrays={})
            for name, arr in arrays.items():
                np.save(tmp / f"{name}.npy", arr, allow_pickle=False)
                meta["arrays"][name] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
            atomic_write_text(tmp / "manifest.json", json.dumps(meta, indent=2) + "\n")
            try:
                os.replace(tmp, target)
            except OSError:
                # Another run built the same key first; the rename refuses a non-empty target.
                if not self.exists(key):
                    raise
                shutil.rmtree(tmp, ignore_errors=True)
                log.info("%s table %s already exists; kept it", self.kind, key)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return target

    def read(self, key: str) -> tuple[dict[str, np.ndarray], dict]:
        path = self.path(key)
        manifest = self.manifest(key)
        arrays = {name: np.load(path / f"{name}.npy", mmap_mode="r") for name in manifest["arrays"]}
        return arrays, manifest
