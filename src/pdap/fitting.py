"""Fit a sparse shallow network from tensors."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from .data import TensorSamples, ValueSampleNormalizer, make_dataloader
from .models import (
    DEFAULT_ACTIVATION,
    DEFAULT_ALPHA,
    DEFAULT_GAMMA,
    DEFAULT_INSERTION,
    DEFAULT_LOSS_WEIGHTS,
    DEFAULT_POWER,
    Activation,
    SparseNetwork,
    make_penalty,
    model_spec,
    validate_model_config,
)
from .solver import PDAP, History, SolverOptions
from .training import DEFAULT_DISPLAY_EVERY, DEFAULT_NUM_ITERATIONS, run_training


def fit(
    x: Tensor, values: Tensor, gradients: Tensor, *,
    activation: Activation = DEFAULT_ACTIVATION,
    power: float = DEFAULT_POWER, alpha: float = DEFAULT_ALPHA, gamma: float = DEFAULT_GAMMA,
    loss_weights: tuple[float, float] = DEFAULT_LOSS_WEIGHTS,
    moment_order: float | None = None, insertion: str = DEFAULT_INSERTION,
    num_iterations: int = DEFAULT_NUM_ITERATIONS, options: SolverOptions | None = None,
    validation_data: TensorSamples | None = None, normalizer: ValueSampleNormalizer | None = None,
    display_every: int = DEFAULT_DISPLAY_EVERY,
) -> tuple[SparseNetwork, History]:
    """Fit a sparse shallow network to values and input gradients.

    Inputs are finite CPU float64 tensors. For N samples in d dimensions,
    x and gradients have shape (N, d). Values may have shape (N,) or (N, 1).
    Pass a second (x, values, gradients) triple to measure validation error.

    The model raises the activation to the specified ``power``. The two
    ``loss_weights`` weight the value and gradient errors. The coefficient
    ``alpha`` scales the sparsity penalty. Profile insertion supports a log
    penalty controlled by ``gamma``. Finite-step insertion uses sphere
    activations and requires ``gamma=0``. Use ``options`` to tune the search
    and Newton correction, and ``num_iterations`` to bound the outer steps.

    Provide normalized samples explicitly when using a normalizer. The transform
    is used only to report errors in the original units. The returned model
    predicts in the training coordinates at the checkpoint with the lowest
    recorded training objective.
    """
    if options is None:
        options = SolverOptions()
    elif not isinstance(options, SolverOptions):
        raise TypeError("options must be a SolverOptions instance")

    train = _fit_loader(x, values, gradients)
    if normalizer is not None and normalizer.x_scale.shape != (x.shape[1],):
        raise ValueError("the normalizer must contain one input scale per training dimension")
    valid = None
    if validation_data is not None:
        valid = _fit_loader(*validation_data)
        if validation_data[0].shape[1] != x.shape[1]:
            raise ValueError("validation and training inputs must have the same dimension")
    spec = model_spec(
        x.shape[1], activation=activation, power=power, alpha=alpha, gamma=gamma,
        loss_weights=loss_weights, moment_order=moment_order, insertion=insertion,
    )
    validate_model_config(spec)
    model = SparseNetwork(spec)
    solver = PDAP(options, make_penalty(spec), model, train, insertion=insertion)
    history = run_training(solver, valid, num_iterations=num_iterations,
                           normalizer=normalizer, display_every=display_every)
    return history.restore(model).eval(), history


def _fit_loader(x: Tensor, values: Tensor, gradients: Tensor) -> DataLoader:
    for name, tensor in (("x", x), ("values", values), ("gradients", gradients)):
        if not isinstance(tensor, Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if tensor.dtype != torch.float64 or tensor.device.type != "cpu":
            raise ValueError(f"{name} must be a CPU torch.float64 tensor")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{name} must contain finite values")
    if x.ndim == 2 and x.shape[1] == 0:
        raise ValueError("the input dimension must be positive")
    if values.ndim == 1:
        values = values.unsqueeze(1)
    return make_dataloader((x.detach(), values.detach(), gradients.detach()))
