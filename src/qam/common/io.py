"""File writes that a reader never sees half done."""
from __future__ import annotations

import contextlib
import os
import uuid
from pathlib import Path


def atomic_write_text(path: Path, text: str) -> None:
    """Replace ``path`` with ``text`` in one step: a crash leaves the old file or the new one.

    The temp file sits in the same folder so ``os.replace`` stays a rename on one filesystem.
    It is opened with ``open`` rather than ``tempfile.mkstemp`` so it gets the usual umask
    permissions instead of 0600.
    """
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "x", encoding="utf-8") as fp:
            fp.write(text)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()
        raise
