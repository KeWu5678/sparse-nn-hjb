"""Tensor samples, value/gradient scaling, and full-batch data helpers."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, TensorDataset

TensorSamples = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file's bytes, the identity recorded for datasets and generator sources."""
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


@dataclass(frozen=True)
class ValueSampleNormalizer:
    """Max-absolute scales for coordinates and values; gradients follow the chain rule."""

    x_scale: torch.Tensor
    v_scale: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "x_scale", torch.as_tensor(self.x_scale, dtype=torch.float64))

    @classmethod
    @torch.no_grad()
    def fit(cls, samples: TensorSamples) -> ValueSampleNormalizer:
        """Learn one scale per coordinate and one value scale from training rows."""
        validate_sample_shapes(samples)
        x, v, _ = samples
        return cls(x.abs().amax(dim=0).clamp_min(1e-12), v.abs().amax().clamp_min(1e-12).item())

    def normalize(self, samples: TensorSamples) -> TensorSamples:
        x, v, dv = samples
        scales = self.x_scale.to(x)
        return x / scales, v / self.v_scale, dv * (scales / self.v_scale)

    def denormalize_tensors(
        self, value: torch.Tensor, gradient: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Restore original units, preserving prediction dtype, device, and autograd."""
        return value * self.v_scale, gradient * (self.v_scale / self.x_scale).to(gradient)

    def to_dict(self) -> dict[str, Any]:
        return {"x_scale": self.x_scale.tolist(), "v_scale": self.v_scale}

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> ValueSampleNormalizer:
        return cls(torch.tensor(values["x_scale"], dtype=torch.float64), float(values["v_scale"]))


def make_dataloaders(
    samples: TensorSamples,
    train_fraction: float = 0.9,
    *,
    batch_size: int | None = None,
    num_workers: int = 0,
    seed: int = 0,
) -> tuple[DataLoader, DataLoader]:
    """Split prepared samples and construct independent train/validation loaders.

    The split and the two loaders use independent generators initialized with ``seed``.
    """
    train, valid = split_value_samples(samples, train_fraction, seed=seed)
    return (
        make_dataloader(train, batch_size=batch_size, num_workers=num_workers, seed=seed),
        make_dataloader(valid, batch_size=batch_size, num_workers=num_workers, seed=seed),
    )


def split_value_samples(
    samples: TensorSamples, train_fraction: float = 0.9, *, seed: int = 0,
) -> tuple[TensorSamples, TensorSamples]:
    """Randomly split aligned tensor rows without advancing the optimizer's RNG."""
    validate_sample_shapes(samples)
    x, v, dv = samples
    n = len(x)
    split = int(n * train_fraction)
    if not 0 < split < n:
        raise ValueError(
            f"train_fraction={train_fraction} gives a {split}/{n - split} split; "
            "both sides must be non-empty"
        )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    order = torch.randperm(n, generator=generator, device="cpu")
    train, valid = order[:split], order[split:]
    return (x[train], v[train], dv[train]), (x[valid], v[valid], dv[valid])


def validate_sample_shapes(samples: TensorSamples) -> None:
    """Require nonempty, aligned x (N, d), v (N, 1), and dv (N, d)."""
    x, v, dv = samples
    if x.ndim != 2:
        raise ValueError(f"x must have shape (N, d), got {x.shape}")
    if x.shape[1] == 0:
        raise ValueError("the input dimension must be positive")
    if x.shape[0] == 0:
        raise ValueError("value samples must be non-empty")
    if v.shape != (x.shape[0], 1):
        raise ValueError(f"v must have shape ({x.shape[0]}, 1), got {v.shape}")
    if dv.shape != x.shape:
        raise ValueError(f"dv must have shape {x.shape}, got {dv.shape}")


def make_dataloader(
    samples: TensorSamples,
    *,
    batch_size: int | None = None,
    num_workers: int = 0,
    seed: int = 0,
) -> DataLoader:
    """Deliver aligned value samples in stable order, retaining every sample.

    By default the entire split is one batch. The dataset retains the supplied
    tensors without transforming or copying them. A private generator prevents
    iterator creation and worker seeding from consuming the optimizer's global
    PyTorch random stream.
    """
    validate_sample_shapes(samples)
    return DataLoader(
        TensorDataset(*samples),
        batch_size=len(samples[0]) if batch_size is None else batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=False,
        generator=torch.Generator().manual_seed(seed),
    )


def full_batch(loader: DataLoader | TensorSamples) -> TensorSamples:
    """Reuse a tensor triple or assemble one complete pass over a supplied loader.

    This deliberately materializes the supplied samples. A single delivered
    batch is reused directly; smaller batches are concatenated in delivery order.
    """
    if isinstance(loader, tuple):
        return loader
    if loader.batch_sampler is None or loader.drop_last or getattr(loader.batch_sampler, "drop_last", False):
        raise ValueError("full-data evaluation requires batching without dropping samples")
    batches = list(loader)
    if not batches:
        raise ValueError("full-data evaluation requires nonempty batches")
    if len(batches) == 1:
        x, v, dv = batches[0]
    else:
        x, v, dv = (torch.cat(fields) for fields in zip(*batches, strict=True))
    return x, v, dv
