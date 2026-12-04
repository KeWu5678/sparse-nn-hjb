from __future__ import annotations

from typing import get_type_hints

import numpy as np
import pytest
import torch

from experiments.tables import format_table
from pdap.data import ValueSampleNormalizer, ValueSamples, load_arrays, load_value_samples


def test_value_sample_type_hints_resolve_to_numpy_arrays():
    assert get_type_hints(ValueSamples) == dict.fromkeys(("x", "v", "dv"), np.ndarray)


def test_readers_accept_a_path_relative_to_the_caller(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    samples = ValueSamples(x=[[1.0, 2.0]], v=[3.0], dv=[[4.0, 5.0]])
    path = samples.save_npz("local/training.npz")

    loaded = load_value_samples(path)
    np.testing.assert_array_equal(loaded.x, samples.x)
    np.testing.assert_array_equal(loaded.dv, samples.dv)
    np.testing.assert_array_equal(load_arrays(path, "v")["v"], samples.v)


def test_load_value_samples_identifies_missing_npz_arrays(tmp_path):
    path = tmp_path / "incomplete.npz"
    np.savez(path, x=[[1.0]], v=[2.0])

    with pytest.raises(KeyError, match="missing keys.*dv"):
        load_value_samples(path)


@pytest.mark.parametrize("as_dict", [False, True], ids=["structured", "dictionary"])
def test_load_value_samples_accepts_legacy_npy(tmp_path, as_dict):
    path = tmp_path / "samples.npy"
    dtype = [("x", "f8", (2,)), ("dv", "f8", (2,)), ("v", "f8")]
    data = np.zeros(3, dtype=dtype)
    data["x"] = [[1, 2], [3, 4], [5, 6]]
    data["v"] = [10, 20, 30]
    data["dv"] = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]
    np.save(path, {key: data[key] for key in data.dtype.names} if as_dict else data)

    samples = load_value_samples(path)

    np.testing.assert_array_equal(samples.x, data["x"])
    np.testing.assert_array_equal(samples.v, data["v"])
    np.testing.assert_array_equal(samples.dv, data["dv"])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_tensor_denormalization_preserves_dtype_device_and_autograd(dtype):
    normalizer = ValueSampleNormalizer(np.array([2.0, 4.0]), 8.0)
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
