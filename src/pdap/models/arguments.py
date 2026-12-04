"""Model construction and compatibility of the sparse fitting objective."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from numbers import Real
from typing import TYPE_CHECKING, TypedDict

from torch import Tensor

from .activations import get_growth, resolve_activation
from .penalty import FractionalPenalty, LogPenalty, Penalty

if TYPE_CHECKING:
    from .sparse_network import SparseNetwork

Activation = str | Callable[[Tensor], Tensor]

DEFAULT_ACTIVATION = "relu"
DEFAULT_POWER = 1.0
DEFAULT_ALPHA = 1e-5
DEFAULT_GAMMA = 0.0
DEFAULT_INSERTION = "profile"
DEFAULT_LOSS_WEIGHTS = (1.0, 1.0)


class _FittingObjective(TypedDict):
    activation_name: str | None
    use_sphere: bool
    power: float
    moment_order: float | None
    insertion: str
    alpha: float
    gamma: float
    loss_weights: tuple[float, ...]


class ResolvedModel(_FittingObjective):
    input_dim: int
    activation: Callable[[Tensor], Tensor]
    penalty_exponent: float


def _finite_real(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _nonnegative(name: str, value: float) -> float:
    if not _finite_real(value) or value < 0:
        raise ValueError(f"{name} must be nonnegative and finite")
    return value


def model_spec(
    input_dim: int, *, activation: Activation = DEFAULT_ACTIVATION, power: float = DEFAULT_POWER,
    alpha: float = DEFAULT_ALPHA, gamma: float = DEFAULT_GAMMA,
    insertion: str = DEFAULT_INSERTION, moment_order: float | None = None,
    loss_weights: Sequence[float] = DEFAULT_LOSS_WEIGHTS,
) -> ResolvedModel:
    """Resolve the activation, search geometry, and exponent without restricting prediction."""
    if not isinstance(input_dim, int) or isinstance(input_dim, bool) or input_dim <= 0:
        raise ValueError("input_dim must be a positive integer")
    if not _finite_real(power) or power <= 0:
        raise ValueError("power must be positive and finite")
    name, function, sphere = resolve_activation(activation)
    return {
        "input_dim": input_dim, "activation": function, "activation_name": name,
        "use_sphere": sphere, "power": power, "penalty_exponent": 2.0 / (power + 1.0),
        "moment_order": None if sphere else moment_order, "insertion": insertion,
        "alpha": _nonnegative("alpha", alpha), "gamma": _nonnegative("gamma", gamma),
        "loss_weights": _loss_weights(loss_weights),
    }


def validate_model_config(config: _FittingObjective) -> None:
    """Check that the requested objective supports insertion and coefficient correction."""
    name, power = config["activation_name"], config["power"]
    if name is None:
        raise ValueError("coefficient correction requires a registered activation")
    if power not in (1.0, 2.0, 3.0):
        raise ValueError(f"the coefficient correction supports activation powers 1, 2, 3; got power={power}")
    if not config["use_sphere"]:
        _validate_moment_order(name, power, config["moment_order"])
    _validate_penalty(power, config["alpha"], config["gamma"])
    _loss_weights(config["loss_weights"])
    insertion = config["insertion"]
    if insertion not in ("profile", "finite_step"):
        raise ValueError(f"insertion must be 'profile' or 'finite_step', got {insertion!r}")
    if insertion == "finite_step":
        if not config["use_sphere"]:
            raise ValueError("finite_step insertion is Algorithm 2 and requires a sphere activation")
        if config["gamma"] != 0.0:
            raise ValueError("finite_step insertion minimizes the power penalty and requires gamma == 0")


def _validate_moment_order(name: str, power: float, order: float | None) -> None:
    if power != 1.0:
        raise ValueError("nonhomogeneous signed profile insertion is Algorithm 1 and requires power == 1")
    if order is None:
        raise ValueError("nonhomogeneous training requires an explicit moment_order")
    if not _finite_real(order) or order <= 0.0:
        raise ValueError("moment_order must be positive and finite")
    growth = get_growth(name)
    if growth is not None and order <= growth.s1:
        raise ValueError(f"moment_order must exceed {growth.s1:g} for activation {name!r}")


def _validate_penalty(power: float, alpha: float, gamma: float) -> None:
    _nonnegative("alpha", alpha)
    if power > 1 and alpha == 0:
        raise ValueError("the fractional penalty requires positive alpha")
    _nonnegative("gamma", gamma)
    if power != 1.0 and gamma != 0.0:
        raise ValueError(f"the power penalty requires gamma == 0; got power={power}, gamma={gamma}")


def _loss_weights(weights: Sequence[float]) -> tuple[float, float]:
    try:
        value, gradient = weights
    except (TypeError, ValueError) as error:
        raise ValueError("loss_weights must be a pair of numbers") from error
    pair = _nonnegative("loss_weights", value), _nonnegative("loss_weights", gradient)
    if not any(pair):
        raise ValueError("loss_weights must include at least one positive weight")
    return pair


def validate_fit_model(network: SparseNetwork, penalty: Penalty, *, insertion: str) -> None:
    """Validate the actual module, penalty and insertion given to the low-level solver."""
    validate_model_config({
        "activation_name": network.activation_name, "use_sphere": network.use_sphere,
        "power": network.power, "moment_order": network.moment_order, "insertion": insertion,
        "alpha": penalty.alpha, "gamma": penalty.gamma if isinstance(penalty, LogPenalty) else 0.0,
        "loss_weights": network.loss_weights,
    })
    if penalty.penalty_exponent != network.penalty_exponent:
        raise ValueError("penalty exponent must match the network activation power")


def make_penalty(config: ResolvedModel) -> Penalty:
    """Create the penalty for a validated fitting objective."""
    if config["penalty_exponent"] == 1.0:
        return LogPenalty(config["alpha"], config["gamma"])
    return FractionalPenalty(config["alpha"], config["penalty_exponent"])
