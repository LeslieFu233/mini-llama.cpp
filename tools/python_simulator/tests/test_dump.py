"""dump.py 与 compare.py 单测。"""

import os
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from mllama_sim.compare import compare_dirs, compare_files
from mllama_sim.dump import DumpWriter, read_tensor, write_tensor


def test_roundtrip_1d(tmp_path):
    arr = np.random.default_rng(0).standard_normal(896).astype(np.float32)
    path = str(tmp_path / "a.txt")
    write_tensor(path, arr, name="layers.0.attn_norm", token=1512, pos=3)
    meta = read_tensor(path)
    assert meta["name"] == "layers.0.attn_norm"
    assert meta["shape"] == (896,)
    assert meta["token"] == 1512
    assert meta["pos"] == 3
    # %.9g 对 float32 无损往返
    np.testing.assert_array_equal(meta["data"], arr)


def test_roundtrip_2d(tmp_path):
    arr = np.random.default_rng(1).standard_normal((4, 7)).astype(np.float32)
    path = str(tmp_path / "b.txt")
    write_tensor(path, arr, name="scores")
    meta = read_tensor(path)
    assert meta["shape"] == (4, 7)
    np.testing.assert_array_equal(meta["data"], arr)


def test_roundtrip_f64(tmp_path):
    arr = np.random.default_rng(2).standard_normal(11).astype(np.float64)
    path = str(tmp_path / "c.txt")
    write_tensor(path, arr)
    np.testing.assert_array_equal(read_tensor(path)["data"], arr)


def test_dump_writer_layout(tmp_path):
    w = DumpWriter(str(tmp_path))
    w.write_step_tensor(0, "000_embedding.txt", np.zeros(4, np.float32), "embedding", token=7, pos=0)
    path = tmp_path / "step_000" / "000_embedding.txt"
    assert path.exists()
    assert read_tensor(str(path))["token"] == 7


def test_compare_identical_dirs(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    for d in (a, b):
        w = DumpWriter(str(d))
        w.write_step_tensor(0, "000_embedding.txt", np.ones(5, np.float32), "embedding")
    assert compare_dirs(str(a), str(b)) == 0


def test_compare_detects_diff(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    DumpWriter(str(a)).write_step_tensor(0, "000_embedding.txt", np.zeros(5, np.float32), "e")
    DumpWriter(str(b)).write_step_tensor(0, "000_embedding.txt", np.ones(5, np.float32), "e")
    assert compare_dirs(str(a), str(b)) == 1


def test_compare_shape_mismatch(tmp_path):
    pa = str(tmp_path / "a.txt")
    pb = str(tmp_path / "b.txt")
    write_tensor(pa, np.zeros(4, np.float32))
    write_tensor(pb, np.zeros(5, np.float32))
    r = compare_files(pa, pb, 1e-4, 1e-5)
    assert r["status"] == "FAIL"
    assert "shape" in r["note"]


def test_compare_missing_file(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    DumpWriter(str(a)).write_step_tensor(0, "000_embedding.txt", np.zeros(5, np.float32), "e")
    os.makedirs(b, exist_ok=True)
    assert compare_dirs(str(a), str(b)) == 1
