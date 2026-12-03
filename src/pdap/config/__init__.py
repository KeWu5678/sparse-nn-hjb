"""PDAP model and solver settings and the activation registry."""

from __future__ import annotations

from .activations import ACTIVATIONS, get_activation, get_use_sphere
from .schema import (
    ModelConfig,
    TrainingConfig,
    make_penalty,
    resolve_model,
    validate_model_config,
    validate_optimizer_config,
)

__all__ = [
    "ModelConfig",
    "TrainingConfig",
    "ACTIVATIONS",
    "get_activation",
    "get_use_sphere",
    "make_penalty",
    "resolve_model",
    "validate_model_config",
    "validate_optimizer_config",
]
