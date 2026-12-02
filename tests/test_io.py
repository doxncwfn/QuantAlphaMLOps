import pytest

from qam.common import io
from qam.common.io import atomic_write_text


def test_atomic_write_replaces_content(tmp_path):
    f = tmp_path / "meta.json"
    atomic_write_text(f, "old\n")
    atomic_write_text(f, "new\n")
    assert f.read_text() == "new\n"
    assert [p.name for p in tmp_path.iterdir()] == ["meta.json"]


def test_failure_mid_write_keeps_old_content(tmp_path, monkeypatch):
    f = tmp_path / "meta.json"
    f.write_text("old\n")

    def disk_full(fd):
        raise OSError("disk full")

    # fsync runs after the bytes are written and before the rename: the worst moment to fail.
    monkeypatch.setattr(io.os, "fsync", disk_full)
    with pytest.raises(OSError, match="disk full"):
        atomic_write_text(f, "new\n")
    assert f.read_text() == "old\n"
    assert [p.name for p in tmp_path.iterdir()] == ["meta.json"]
