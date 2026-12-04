import pytest
import torch

from pdap.models import (
    FractionalPenalty,
    SparseNetwork,
    make_penalty,
    model_spec,
    validate_fit_model,
    validate_model_config,
)


def test_prediction_constructor_accepts_a_historical_power_and_custom_activation():
    model = SparseNetwork(input_dim=1, activation=torch.square, power=1.5)
    x = torch.tensor([[2.0]], dtype=torch.float64)
    model.set_atoms(torch.ones_like(x), x.new_zeros(1), x.new_ones(1))
    value, gradient = model(x)
    torch.testing.assert_close(value, x.new_tensor([[8.0]]))
    torch.testing.assert_close(gradient, x.new_tensor([[12.0]]))


@pytest.mark.parametrize("arguments, argument_name", [
    ({"power": True}, "power"), ({"power": "2"}, "power"),
    ({"alpha": True}, "alpha"), ({"alpha": "0.5"}, "alpha"),
    ({"gamma": False}, "gamma"), ({"gamma": None}, "gamma"),
    ({"activation": "tanh", "moment_order": True}, "moment_order"),
    ({"activation": "tanh", "moment_order": "2"}, "moment_order"),
    ({"loss_weights": (False, 1.0)}, "loss_weights"), ({"loss_weights": ("1", 0)}, "loss_weights"),
    ({"loss_weights": None}, "loss_weights"),
    ({"alpha": -1.0}, "alpha"), ({"alpha": float("inf")}, "alpha"),
    ({"alpha": 0.0, "power": 2.0}, "alpha"),
    ({"gamma": -1.0}, "gamma"), ({"gamma": float("nan")}, "gamma"),
    ({"loss_weights": (1.0,)}, "loss_weights"), ({"loss_weights": (0.0, 0.0)}, "loss_weights"),
    ({"loss_weights": (1.0, -0.5)}, "loss_weights"),
    ({"loss_weights": (float("nan"), 1.0)}, "loss_weights"),
])
def test_fitting_rejects_an_invalid_objective(arguments, argument_name):
    with pytest.raises(ValueError, match=argument_name):
        validate_model_config(model_spec(1, **arguments))


@pytest.mark.parametrize("arguments", [
    {"alpha": 0.0, "loss_weights": (0.25, 0.0)},
    {"gamma": 0.5, "loss_weights": (0.0, 0.25)},
    {"power": 2.0, "alpha": 0.25, "insertion": "finite_step"},
])
def test_valid_objective_can_be_passed_to_the_solver(arguments):
    spec = model_spec(2, **arguments)
    validate_model_config(spec)
    validate_fit_model(SparseNetwork(spec), make_penalty(spec), insertion=spec["insertion"])


def test_solver_rejects_a_penalty_exponent_incompatible_with_the_network():
    model = SparseNetwork(2, power=2.0)
    with pytest.raises(ValueError, match="penalty exponent"):
        validate_fit_model(model, FractionalPenalty(0.1, 0.5), insertion="finite_step")


def test_fractional_penalty_refuses_an_exponent_without_a_proximal_map():
    with pytest.raises(ValueError, match="fractional penalty exponent"):
        FractionalPenalty(0.1, 1.0)
