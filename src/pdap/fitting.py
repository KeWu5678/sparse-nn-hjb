"""Fit a sparse shallow network from tensors."""

from __future__ import annotations

import torch
from torch import Tensor

from .data import TensorSamples, ValueSampleNormalizer, validate_sample_shapes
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
    device: torch.device | str | None = "cpu",
    activation: Activation = DEFAULT_ACTIVATION,
    power: float = DEFAULT_POWER, alpha: float = DEFAULT_ALPHA, gamma: float = DEFAULT_GAMMA,
    loss_weights: tuple[float, float] = DEFAULT_LOSS_WEIGHTS,
    moment_order: float | None = None, insertion: str = DEFAULT_INSERTION,
    num_iterations: int = DEFAULT_NUM_ITERATIONS, options: SolverOptions | None = None,
    validation_data: TensorSamples | None = None, normalizer: ValueSampleNormalizer | None = None,
    display_every: int = DEFAULT_DISPLAY_EVERY,
) -> tuple[SparseNetwork, History]:
    """Fit a sparse shallow network to values and input gradients.

    Inputs are finite float64 tensors. For N samples in d dimensions,
    x and gradients have shape (N, d). Values may have shape (N,) or (N, 1).
    Pass a second (x, values, gradients) triple to measure validation error.
    Training and validation run on CPU by default. Pass ``device``
    to move both splits and the model to a float64-capable device.

    The model raises the activation to the specified ``power``. The two
    ``loss_weights`` weight the value and gradient errors. The coefficient
    ``alpha`` scales the sparsity penalty. Profile insertion supports a log
    penalty controlled by ``gamma``. Finite-step insertion uses sphere
    activations and requires ``gamma=0``. Use ``options`` to tune the search
    and Newton correction. Each outer iteration uses one insertion search,
    counting the initial search toward ``num_iterations``. An empty search
    stops the fit early.

    Provide normalized samples explicitly when using a normalizer. The transform
    is used only to report errors in the original units. The returned model
    predicts in the training coordinates at the checkpoint with the lowest
    recorded training objective.
    """
    if options is None:
        options = SolverOptions()
    elif not isinstance(options, SolverOptions):
        raise TypeError("options must be a SolverOptions instance")

    fit_device = torch.device("cpu" if device is None else device)
    if fit_device.type == "meta":
        raise ValueError("the meta device cannot hold sample data")
    train = _fit_samples(x, values, gradients, device=fit_device)
    if normalizer is not None and normalizer.x_scale.shape != (x.shape[1],):
        raise ValueError("the normalizer must contain one input scale per training dimension")
    valid = None
    if validation_data is not None:
        valid = _fit_samples(*validation_data, device=fit_device)
        if validation_data[0].shape[1] != x.shape[1]:
            raise ValueError("validation and training inputs must have the same dimension")
    spec = model_spec(
        x.shape[1], activation=activation, power=power, alpha=alpha, gamma=gamma,
        loss_weights=loss_weights, moment_order=moment_order, insertion=insertion,
    )
    validate_model_config(spec)
    model = SparseNetwork(spec).to(fit_device)
    solver = PDAP(options, make_penalty(spec), model, train, insertion=insertion)
    history = run_training(solver, valid, num_iterations=num_iterations,
                           normalizer=normalizer, display_every=display_every)
    return history.restore(model).eval(), history


def _fit_samples(
    x: Tensor, values: Tensor, gradients: Tensor, *, device: torch.device,
) -> TensorSamples:
    for name, tensor in (("x", x), ("values", values), ("gradients", gradients)):
        if not isinstance(tensor, Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if tensor.dtype != torch.float64:
            raise ValueError(f"{name} must be a torch.float64 tensor")
        if tensor.is_meta:
            raise ValueError(f"{name} is a meta tensor and has no sample data")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{name} must contain finite values")
    if values.ndim == 1:
        values = values.unsqueeze(1)
    validate_sample_shapes((x, values, gradients))
    return x.detach().to(device), values.detach().to(device), gradients.detach().to(device)
