from __future__ import annotations

from typing import get_type_hints

import numpy as np
import pytest
import torch

from benchmarks.samples import ValueSamples
from experiments.tables import format_table
from pdap.data import ValueSampleNormalizer
from pdap.io import load_arrays, load_tensors


def test_value_sample_type_hints_resolve_to_numpy_arrays():
    assert get_type_hints(ValueSamples) == dict.fromkeys(("x", "v", "dv"), np.ndarray)
    assert get_type_hints(load_arrays)["return"] == dict[str, np.ndarray]


def test_readers_accept_a_path_relative_to_the_caller(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    samples = ValueSamples(x=[[1.0, 2.0]], v=[3.0], dv=[[4.0, 5.0]])
    path = samples.save_npz("local/training.npz")

    x, v, dv = load_tensors(path)
    for tensor in (x, v, dv):
        assert tensor.device.type == "cpu" and tensor.dtype == torch.float64
    torch.testing.assert_close(x, torch.tensor([[1., 2.]], dtype=torch.float64))
    torch.testing.assert_close(v, torch.tensor([[3.]], dtype=torch.float64))
    torch.testing.assert_close(dv, torch.tensor([[4., 5.]], dtype=torch.float64))
    np.testing.assert_array_equal(load_arrays(path, "v")["v"], samples.v)


def test_load_tensors_identifies_missing_npz_arrays(tmp_path):
    path = tmp_path / "incomplete.npz"
    np.savez(path, x=[[1.0]], v=[2.0])

    with pytest.raises(KeyError, match="missing keys.*dv"):
        load_tensors(path)


@pytest.mark.parametrize("as_dict", [False, True], ids=["structured", "dictionary"])
def test_load_tensors_accepts_legacy_npy(tmp_path, as_dict):
    path = tmp_path / "samples.npy"
    dtype = [("tag", "u1"), ("x", ">f4", (2,)), ("dv", ">f8", (2,)), ("v", ">i4")]
    data = np.zeros(3, dtype=dtype)
    data["x"] = [[1, 2], [3, 4], [5, 6]]
    data["v"] = [10, 20, 30]
    data["dv"] = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]
    np.save(path, {key: data[key] for key in data.dtype.names} if as_dict else data)

    x, v, dv = load_tensors(path)

    assert x.dtype == v.dtype == dv.dtype == torch.float64
    np.testing.assert_array_equal(x, data["x"])
    np.testing.assert_array_equal(v, data["v"][:, None])
    np.testing.assert_array_equal(dv, data["dv"])


@pytest.mark.parametrize(("x", "v", "dv", "message"), [
    ([[1, 2]], [1], [[3]], "dv must have shape"),
    ([[1], [2]], [[1, 2]], [[3], [4]], "v must have shape"),
    (np.empty((0, 2)), [], np.empty((0, 2)), "non-empty"),
])
def test_load_tensors_rejects_invalid_shapes(tmp_path, x, v, dv, message):
    path = tmp_path / "invalid.npz"
    np.savez(path, x=x, v=v, dv=dv)
    with pytest.raises(ValueError, match=message):
        load_tensors(path)


def test_load_tensors_rejects_unnamed_npy(tmp_path):
    path = tmp_path / "unnamed.npy"
    np.save(path, np.ones(3))
    with pytest.raises(TypeError, match="must contain x, v, and dv"):
        load_tensors(path)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_tensor_denormalization_preserves_dtype_device_and_autograd(dtype):
    normalizer = ValueSampleNormalizer(torch.tensor([2.0, 4.0], dtype=torch.float64), 8.0)
    v = torch.tensor([[1.0]], dtype=dtype, requires_grad=True)
    dv = torch.tensor([[0.75, 2.5]], dtype=dtype, requires_grad=True)

    v_phys, dv_phys = normalizer.denormalize_tensors(v, dv)

    assert v_phys.dtype == dv_phys.dtype == dtype
    assert v_phys.device == v.device and dv_phys.device == dv.device
    torch.testing.assert_close(v_phys, torch.tensor([[8.0]], dtype=dtype))
    torch.testing.assert_close(dv_phys, torch.tensor([[3.0, 5.0]], dtype=dtype))
    (v_phys.sum() + dv_phys.sum()).backward()
    torch.testing.assert_close(v.grad, torch.tensor([[8.0]], dtype=dtype))
    torch.testing.assert_close(dv.grad, torch.tensor([[4.0, 2.0]], dtype=dtype))


def test_format_table_is_markdown_without_pandas():
    text = format_table(
        [{"name": "relu", "score": 1.2345}],
        ["name", "score"],
        formats={"score": "{:.2f}"},
    )

    assert "| name | score |" in text
    assert "| relu | 1.23  |" in text
