"""Read value and gradient samples from NumPy files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .data import TensorSamples, validate_sample_shapes

_SAMPLE_FIELDS = ("x", "v", "dv")


def load_arrays(path: str | Path, *keys: str) -> dict[str, np.ndarray]:
    """Read the requested float64 arrays from an NPZ archive."""
    with np.load(path) as archive:
        return _select_arrays(archive, keys)


def _select_arrays(fields, keys: tuple[str, ...]) -> dict[str, np.ndarray]:
    missing = set(keys).difference(fields)
    if missing:
        raise KeyError(f"data is missing keys: {sorted(missing)}")
    return {key: np.require(fields[key], dtype=np.float64, requirements=["C", "W"]) for key in keys}


def _load_npy(path: Path) -> dict[str, np.ndarray]:
    raw = np.load(path, allow_pickle=True)
    if isinstance(raw, np.ndarray) and raw.dtype.names is not None:
        raw = {name: raw[name] for name in raw.dtype.names}
    elif isinstance(raw, np.ndarray) and raw.shape == ():
        raw = raw.item()
    if not isinstance(raw, dict):
        raise TypeError("value-sample data must contain x, v, and dv arrays")
    return _select_arrays(raw, _SAMPLE_FIELDS)


def load_tensors(path: str | Path) -> TensorSamples:
    """Read CPU float64 tensors (x, v, dv) with shapes (N,d), (N,1), (N,d).

    NPZ archives contain named arrays. Legacy NPY files can hold a structured
    array or a pickled dictionary; only read NPY files from a trusted source.
    """
    path = Path(path)
    fields = _load_npy(path) if path.suffix.lower() == ".npy" else load_arrays(path, *_SAMPLE_FIELDS)
    x, v, dv = (torch.from_numpy(fields[name]) for name in _SAMPLE_FIELDS)
    samples = (x, v.unsqueeze(1) if v.ndim == 1 else v, dv)
    validate_sample_shapes(samples)
    return samples
