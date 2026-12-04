"""Evaluate sparse regression checkpoints and predict in original sample units."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Tuple

import torch

from .data import full_batch

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from .data import TensorSamples, ValueSampleNormalizer
    from .models import Penalty, SparseNetwork

PREDICTION_CHUNK = 100_000


def evaluation_splits(
    train: TensorSamples | DataLoader, valid: TensorSamples | DataLoader | None,
) -> tuple[TensorSamples, TensorSamples]:
    """Materialize loaders for full-data evaluation, reusing train when validation is omitted."""
    train = full_batch(train)
    return train, train if valid is None else full_batch(valid)


@torch.no_grad()
def evaluate_checkpoint(
    network: SparseNetwork, penalty: Penalty, train_loader: TensorSamples | DataLoader,
    valid_loader: TensorSamples | DataLoader | None = None,
    normalizer: ValueSampleNormalizer | None = None,
) -> dict[str, float]:
    """Checkpoint metrics of both splits and the support.

    Without ``valid_loader`` the validation split is the training split.
    ``normalizer`` converts predictions and targets back to original units
    for the relative errors.
    """
    inner_weight, inner_bias, c = network.inner_weight, network.inner_bias, network.c.detach()
    u = c * network.moment_weight_of_atoms()
    phi = penalty.sparsity_functional(u) if c.numel() else c.new_zeros(())
    alpha_phi = float(penalty.alpha * phi)
    radius = torch.sqrt((inner_weight * inner_weight).sum(dim=-1) + inner_bias * inner_bias)
    values: dict[str, float] = {
        "neurons": network.n_neurons,
        "sparsity_functional": float(phi),
        "alpha_phi": alpha_phi,
        "total_variation": float(c.reshape(-1).abs().sum()),
        "radius_r95": float(amplitude_mass_radius(radius, c)),
        "radius_max": float(radius.max()) if c.numel() else 0.0,
    }
    train, valid = evaluation_splits(train_loader, valid_loader)
    for split, data in (("train", train), ("val", valid)):
        prediction = network(data[0])
        target = data[1:]
        fitting = network.obj(data[0], target)
        n = data[0].shape[0]
        values[f"objective_{split}"] = float(fitting) + alpha_phi
        values[f"data_loss_{split}"] = float(fitting)
        values[f"value_loss_{split}"] = float(torch.sum((prediction[0] - target[0]) ** 2) / (2 * n))
        values[f"gradient_loss_{split}"] = float(torch.sum((prediction[1] - target[1]) ** 2) / (2 * n))
        if normalizer is not None:
            prediction = normalizer.denormalize_tensors(*prediction)
            target = normalizer.denormalize_tensors(*target)
        for kind, error in relative_errors(*prediction, *target).items():
            values[f"rel_{kind}_{split}"] = error
    return values


def amplitude_mass_radius(
    radius: torch.Tensor, c: torch.Tensor, mass_fraction: float = 0.95,
) -> torch.Tensor:
    """Smallest atom radius ``|omega_j|`` containing ``mass_fraction`` of ``sum |c_j|``.

    This is the R_0.95-type radius diagnostic for normalized Algorithm 1. Atoms
    are sorted by radius and accumulated with weights ``|c_j|``. Empty supports
    and supports with zero total variation have radius zero.
    """
    if not 0.0 < mass_fraction <= 1.0:
        raise ValueError("mass_fraction must lie in (0, 1]")
    if c.numel() == 0:
        return c.new_zeros(())

    amplitude = c.abs()
    total = amplitude.sum()
    if float(total) == 0.0:
        return total

    order = torch.argsort(radius)
    cumulative = torch.cumsum(amplitude[order], dim=0)
    index = torch.searchsorted(cumulative, mass_fraction * total).clamp_max(c.numel() - 1)
    return radius[order][index]


@torch.no_grad()
def relative_errors(
    v_pred: torch.Tensor,
    dv_pred: torch.Tensor,
    v_true: torch.Tensor,
    dv_true: torch.Tensor,
) -> dict[str, float]:
    """Relative ``l2``, ``grad`` and ``h1`` errors as plain floats.

    Each is ``||pred - true|| / ||true||`` in the relevant norm; denominators are
    clamped to ``1e-30`` to stay finite on all-zero targets.
    """
    v_diff = torch.sum((v_pred - v_true) ** 2)
    dv_diff = torch.sum((dv_pred - dv_true) ** 2)
    v_ref = torch.sum(v_true ** 2)
    dv_ref = torch.sum(dv_true ** 2)

    err_l2 = torch.sqrt(v_diff / v_ref.clamp_min(1e-30))
    err_grad = torch.sqrt(dv_diff / dv_ref.clamp_min(1e-30))
    err_h1 = torch.sqrt((v_diff + dv_diff) / (v_ref + dv_ref).clamp_min(1e-30))
    return {"l2": float(err_l2.item()), "grad": float(err_grad.item()), "h1": float(err_h1.item())}


@torch.no_grad()
def physical_prediction(
    network: SparseNetwork, x: Any, normalizer: ValueSampleNormalizer | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unclipped original-unit (V, ∇V), shapes (N,1) and (N,d), at physical states x.

    States are scaled into the network's training coordinates and predictions
    scaled back; inputs are evaluated in chunks of ``PREDICTION_CHUNK`` rows.
    """
    x = torch.as_tensor(x, dtype=torch.float64, device=network.inner_weight.device)
    if x.ndim != 2 or x.shape[1] != network.input_dim:
        raise ValueError("physical states must have shape (N, model input dimension)")
    if normalizer is not None:
        x = x / torch.as_tensor(normalizer.x_scale, dtype=x.dtype, device=x.device)
    parts = [network(x[lo:lo + PREDICTION_CHUNK]) for lo in range(0, len(x), PREDICTION_CHUNK)]
    v, dv = (torch.cat(chunks) for chunks in zip(*parts)) if parts else network(x)
    if normalizer is not None:
        v, dv = normalizer.denormalize_tensors(v, dv)
    return v, dv
