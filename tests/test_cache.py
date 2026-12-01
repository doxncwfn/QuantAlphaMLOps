import logging
from pathlib import Path

import numpy as np
import pytest

from qam.common import cache
from qam.common.cache import TableStore
from qam.common.config import content_hash


@pytest.fixture(autouse=True)
def data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("QAM_DATA_ROOT", str(tmp_path / "data"))
    return tmp_path / "data"


@pytest.fixture
def code_file(tmp_path):
    f = tmp_path / "v27_f34.py"
    f.write_text("WINDOWS = (5, 10)\n")
    return f


ARRAYS = {
    "norm": np.array([[1.5, np.nan], [0.25, -2.0]], dtype=np.float16),
    "ids": np.array([10001, 10002], dtype=np.int64),
}


def test_roundtrip_preserves_dtype_and_values(code_file, data_root):
    store = TableStore("features")
    key = store.key({"top_k": 40}, [code_file])
    path = store.write(key, ARRAYS, {"note": "x"})
    assert path == data_root / "features" / key
    assert store.exists(key)
    arrays, manifest = store.read(key)
    assert arrays["norm"].dtype == np.float16
    np.testing.assert_array_equal(arrays["norm"], ARRAYS["norm"])
    np.testing.assert_array_equal(arrays["ids"], ARRAYS["ids"])
    assert manifest["note"] == "x" and manifest["key"] == key


def test_key_changes_with_spec_and_code(code_file):
    store = TableStore("features")
    k1 = store.key({"top_k": 40}, [code_file])
    assert k1 == store.key({"top_k": 40}, [code_file])
    assert k1 != store.key({"top_k": 41}, [code_file])
    code_file.write_text("WINDOWS = (5, 20)\n")
    assert k1 != store.key({"top_k": 40}, [code_file])


def test_key_uses_the_path_not_the_file_name(tmp_path):
    a, b = tmp_path / "a" / "base.py", tmp_path / "b" / "base.py"
    for f in (a, b):
        f.parent.mkdir()
        f.write_text("X = 1\n")
    store = TableStore("features")
    k0 = store.key({}, [a, b])
    a.write_text("X = 2\n")
    k_a = store.key({}, [a, b])
    a.write_text("X = 1\n")
    b.write_text("X = 2\n")
    k_b = store.key({}, [a, b])
    assert len({k0, k_a, k_b}) == 3


def test_key_of_package_code_does_not_depend_on_the_checkout_location():
    src = Path(cache.__file__)
    sha = __import__("hashlib").sha256(src.read_bytes()).hexdigest()
    assert TableStore("features").key({}, [src]) == content_hash({"spec": {}, "code": {"common/cache.py": sha}})


def test_writing_an_existing_key_keeps_the_first_table(code_file, data_root, caplog):
    store = TableStore("features")
    key = store.key({}, [code_file])
    first = store.write(key, ARRAYS, {"note": "first"})
    with caplog.at_level(logging.INFO, logger="qam"):
        second = store.write(key, {"ids": np.array([1])}, {"note": "second"})
    assert second == first
    arrays, manifest = store.read(key)
    assert manifest["note"] == "first"
    np.testing.assert_array_equal(arrays["ids"], ARRAYS["ids"])
    assert [p.name for p in (data_root / "features").iterdir()] == [key]
    assert any(key in r.getMessage() for r in caplog.records)


def test_manifest_written_atomically(code_file, monkeypatch):
    written = []

    def spy(path, text):
        written.append(path.name)
        real(path, text)

    real = cache.atomic_write_text
    monkeypatch.setattr(cache, "atomic_write_text", spy)
    store = TableStore("features")
    store.write(store.key({}, [code_file]), ARRAYS, {})
    assert written == ["manifest.json"]


def test_partial_write_not_visible(code_file, monkeypatch, data_root):
    store = TableStore("targets")
    key = store.key({"h": 5}, [code_file])
    real_save = np.save
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("disk full")
        return real_save(*args, **kwargs)

    monkeypatch.setattr(cache.np, "save", flaky)
    with pytest.raises(OSError):
        store.write(key, ARRAYS, {})
    assert not store.exists(key)
    assert not (data_root / "targets" / key).exists()
    assert list((data_root / "targets").glob("*")) == []


def test_manifest_lists_arrays(code_file):
    store = TableStore("features")
    key = store.key({}, [code_file])
    store.write(key, ARRAYS, {})
    _, manifest = store.read(key)
    assert manifest["arrays"]["norm"] == {"shape": [2, 2], "dtype": "float16"}
    assert manifest["arrays"]["ids"] == {"shape": [2], "dtype": "int64"}
    assert "created" in manifest


def test_unknown_kind_rejected():
    with pytest.raises(ValueError):
        TableStore("predictions")
