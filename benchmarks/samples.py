"""Value samples assembled by the open-loop dataset generators."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pdap.io import load_arrays


@dataclass(frozen=True)
class ValueSamples:
    """Read-only arrays of states (N,d), values (N,), and gradients (N,d)."""

    x: np.ndarray
    v: np.ndarray
    dv: np.ndarray

    def __post_init__(self) -> None:
        # Copy before freezing so the caller's arrays stay writable.
        x = np.array(self.x, dtype=np.float64)
        v = np.array(self.v, dtype=np.float64).reshape(-1)
        dv = np.array(self.dv, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] < 1:
            raise ValueError(f"x must have shape (n, d) with d >= 1, got {x.shape}")
        if dv.shape != x.shape:
            raise ValueError(f"dv must have shape {x.shape}, got {dv.shape}")
        if v.shape != (x.shape[0],):
            raise ValueError(f"v must have {x.shape[0]} values, got {v.size}")
        for name, array in (("x", x), ("v", v), ("dv", dv)):
            array.setflags(write=False)
            object.__setattr__(self, name, array)

    @property
    def size(self) -> int:
        return int(self.x.shape[0])

    @classmethod
    def empty(cls, dimension: int) -> ValueSamples:
        return cls(np.empty((0, dimension)), np.empty(0), np.empty((0, dimension)))

    @classmethod
    def concatenate(cls, chunks: Sequence[ValueSamples]) -> ValueSamples:
        """Stack one or more chunks in order; prepend :meth:`empty` if there may be none."""
        if not chunks:
            raise ValueError("concatenate needs at least one chunk; use ValueSamples.empty(dimension)")
        return cls(
            x=np.concatenate([chunk.x for chunk in chunks], axis=0),
            v=np.concatenate([chunk.v for chunk in chunks], axis=0),
            dv=np.concatenate([chunk.dv for chunk in chunks], axis=0),
        )

    def save_npz(self, path: str | Path) -> Path:
        """Write the dataset file at an explicit path, creating its directory."""
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(output_path, x=self.x, v=self.v, dv=self.dv)
        return output_path

    @classmethod
    def load_npz(cls, path: str | Path) -> ValueSamples:
        """Read a dataset produced by the open-loop generators."""
        return cls(**load_arrays(path, "x", "v", "dv"))
