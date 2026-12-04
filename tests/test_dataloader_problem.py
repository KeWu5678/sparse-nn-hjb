"""Full-data mathematics must be independent of batch delivery."""

import pytest
import torch
from ssn_test_problem import coefficient_problem
from torch.utils.data import (
    BatchSampler,
    DataLoader,
    IterableDataset,
    SequentialSampler,
    TensorDataset,
)

from pdap import PDAP
from pdap.data import full_batch, make_dataloader
from pdap.eval import evaluate_checkpoint
from pdap.models import SparseNetwork, make_penalty, model_spec, validate_model_config
from pdap.solver import SolverOptions, insertion
from pdap.solver.warmstart import warm_start
from pdap.training import run_training


def _linear_case(moment_order=2.0, **specifications):
    x = torch.tensor([[1., 0.], [0., 1.], [1., 1.]], dtype=torch.float64)
    data = x, x.new_tensor([[1.], [2.], [4.]]), x.new_tensor([[1., 2.]]).repeat(3, 1)
    config = model_spec(2, moment_order=moment_order, **specifications)
    validate_model_config(config)
    network = SparseNetwork(config)
    network.set_atoms(torch.eye(2, dtype=x.dtype), x.new_full((2,), .5), x.new_tensor([1., 2.]))
    return data, network, make_penalty(config)


@pytest.mark.parametrize("batch_size", [None, 1, 2])
def test_prepared_objective_matches_worked_value_gradient_and_hessian(batch_size):
    data, network, penalty = _linear_case(alpha=.1)
    loss, hess_obj, u = coefficient_problem(
        network, penalty, make_dataloader(data, batch_size=batch_size),
    )
    c = network.c.detach()

    # Residuals are (1.5, 1.5, .5), and the target gradients are exact.
    assert float(network.obj(data[0], data[1:])) == pytest.approx(19 / 24)
    torch.testing.assert_close(u, c)
    assert float(loss(c)) == pytest.approx(19 / 24 + .3)
    torch.testing.assert_close(torch.func.grad(loss)(c), c.new_tensor([1.35, 1.35]))
    expected_hessian = c.new_tensor([[31 / 12, 5 / 4], [5 / 4, 31 / 12]])
    torch.testing.assert_close(hess_obj, expected_hessian)
    torch.testing.assert_close(torch.func.hessian(loss)(c), expected_hessian)


@pytest.mark.parametrize("batch_size", [None, 1, 2])
def test_full_data_metrics_weight_samples_and_add_penalty_once(batch_size):
    data, network, penalty = _linear_case(alpha=.1)
    loader = make_dataloader(data, batch_size=batch_size)
    values = evaluate_checkpoint(network, penalty, loader)
    for split in ("train", "val"):
        assert values[f"objective_{split}"] == pytest.approx(19 / 24 + .3)
        assert values[f"rel_l2_{split}"] == pytest.approx((19 / 84) ** .5)
        assert values[f"rel_grad_{split}"] == 0.
        assert values[f"rel_h1_{split}"] == pytest.approx((19 / 144) ** .5)


@pytest.mark.parametrize("batch_size", [None, 1, 2])
def test_candidate_profile_combines_signed_batches_before_acceptance(monkeypatch, batch_size):
    x = torch.tensor([[1.], [2.], [3.]], dtype=torch.float64)
    data = x, x.new_tensor([[-1.], [3.], [-2.]]), torch.zeros_like(x)
    config = model_spec(1, alpha=.05)
    validate_model_config(config)
    network = SparseNetwork(config)
    penalty = make_penalty(config)
    X, V, dV = full_batch(make_dataloader(data, batch_size=batch_size))
    residuals = X, -V, -dV  # The current network is empty.
    a, b = x.new_tensor([1.], requires_grad=True), x.new_tensor(.25, requires_grad=True)

    profile = network.jac_obj(residuals, a.reshape(1, -1), b.reshape(1))[0]
    # The signed value contributions are 1.25, -6.75, 6.5; derivative residuals vanish.
    assert float(profile.detach()) == pytest.approx(1 / 3)
    grad_a, grad_b = torch.autograd.grad(profile, (a, b))
    torch.testing.assert_close(grad_a, a.new_tensor([1 / 3]))
    torch.testing.assert_close(grad_b, b.new_tensor(0.))
    monkeypatch.setattr(insertion, "_generate_candidates", lambda *args, **kwargs: (
        a.detach().reshape(1, 1), b.detach().reshape(1), 0,
    ))
    W, bias, coefficient = insertion.profile_threshold(
        network, penalty, residuals, initial_points=(a, b),
        insert_init="guaranteed",
    )
    torch.testing.assert_close(torch.as_tensor(W[0]), a)
    assert bias[0] == .25
    assert coefficient[0] == pytest.approx(-68 / 1615)
    config = model_spec(1, alpha=.34)
    validate_model_config(config)
    network = SparseNetwork(config)
    W, _, _ = insertion.profile_threshold(
        network, make_penalty(config), residuals, initial_points=(a, b),
        insert_init="guaranteed",
    )
    assert len(W) == 0


@pytest.mark.parametrize("activation,power", [("relu", 1.), ("relu", 2.), ("relu", 3.), ("softplus", 1.)])
def test_chunking_preserves_correction_candidate_and_warmstart_calculations(activation, power):
    x = torch.tensor([[-1., .2], [.3, -.4], [.8, .9], [-.2, .7], [.5, -.8]], dtype=torch.float64)
    data = x, x.square().sum(dim=1, keepdim=True), 2 * x
    W = x.new_tensor([[.5, -.3], [.1, .7]])
    b, c = x.new_tensor([.2, .3]), x.new_tensor([-.6, .8])
    config = model_spec(
        2, activation=activation,
        power=power,
        alpha=.01,
        loss_weights=(.4, 1.3),
        moment_order=2.0,
    )
    validate_model_config(config)
    network = SparseNetwork(config)
    penalty = make_penalty(config)
    network.set_atoms(W, b, c)
    full, chunked = make_dataloader(data), make_dataloader(data, batch_size=2)
    reference_loss, reference_hessian, reference_u = coefficient_problem(network, penalty, full)
    loss, hess_obj, u = coefficient_problem(network, penalty, chunked)
    torch.testing.assert_close(u, c * network.moment_weight_of_atoms(W, b))
    torch.testing.assert_close(loss(u), reference_loss(u))
    torch.testing.assert_close(hess_obj, reference_hessian)
    torch.testing.assert_close(u, reference_u)
    torch.testing.assert_close(torch.func.grad(loss)(u), torch.func.grad(reference_loss)(u))
    assert evaluate_checkpoint(network, penalty, chunked) == pytest.approx(evaluate_checkpoint(network, penalty, full))

    residuals = []
    for loader in (full, chunked):
        X, V, dV = full_batch(loader)
        Vp, dVp = network(X)
        residuals.append((X.detach(), (Vp - V).detach(), (dVp - dV).detach()))
    full_residual, chunked_residual = residuals
    a = x.new_tensor([.2, -.3], requires_grad=True)
    bias = x.new_tensor(.1, requires_grad=True)
    reference_score = network.jac_obj(full_residual, a.reshape(1, -1), bias.reshape(1))[0].abs() / (
        network.moment_weight_of_atoms(a, bias)
    )
    score = network.jac_obj(chunked_residual, a.reshape(1, -1), bias.reshape(1))[0].abs() / (
        network.moment_weight_of_atoms(a, bias)
    )
    torch.testing.assert_close(score, reference_score)
    for got, expected in zip(torch.autograd.grad(score, (a, bias)), torch.autograd.grad(reference_score, (a, bias))):
        torch.testing.assert_close(got, expected)
    radii = [PDAP(SolverOptions(radial_cap="theorem"), penalty, network, loader)._search_radius() for loader in (chunked, full)]
    assert radii[0] == pytest.approx(radii[1])
    warm_starts = []
    for loader in (chunked, full):
        X, V, dV = full_batch(loader)
        network.set_atoms(W, b, torch.zeros_like(c))
        warm_start(network, penalty, X, (V, dV), 2)
        warm_starts.append(network.c.detach().clone())
    torch.testing.assert_close(*warm_starts)


@pytest.mark.parametrize("activation", ["relu", "softplus"])
def test_prepared_objective_survives_later_data_changes(activation):
    data, network, penalty = _linear_case(alpha=.1, activation=activation)
    loader = make_dataloader(data)
    loss, hess_obj, u = coefficient_problem(network, penalty, loader)
    expected_loss, expected_hessian = loss(u).clone(), hess_obj.clone()
    expected_coefficients = u.clone()
    data[1].add_(10)
    torch.testing.assert_close(loss(u), expected_loss, rtol=0, atol=0)
    torch.testing.assert_close(hess_obj, expected_hessian, rtol=0, atol=0)
    torch.testing.assert_close(u, expected_coefficients, rtol=0, atol=0)


@pytest.mark.parametrize("batch_size", [None, 2])
def test_pdap_records_one_full_data_result_per_outer_iteration(batch_size):
    torch.manual_seed(41)
    x = torch.tensor([[.2], [.4], [.7], [1.], [1.3]], dtype=torch.float64)
    data = x, x.square(), 2 * x
    config = model_spec(1, alpha=1e-4)
    validate_model_config(config)
    network = SparseNetwork(config)
    loader = make_dataloader(data, batch_size=batch_size)
    training = SolverOptions(fit_outer_iterations=2, lbfgs_steps=5, num_of_initial_pts=4)
    history = run_training(
        PDAP(training, make_penalty(config), network, loader, insertion=config["insertion"]),
        num_iterations=2,
    )
    assert len(history.rows) == 2
    for iteration, loss in enumerate([row["objective_train"] for row in history.rows]):
        history.restore(network, iteration)
        with torch.no_grad():
            value, gradient = network(x)
        fitting = ((value - data[1]).square().sum() + (gradient - data[2]).square().sum()) / 10
        penalty = 1e-4 * network.c.detach().abs().sum()
        assert loss == pytest.approx(float(fitting + penalty), rel=1e-12)


def test_training_materializes_finite_loaders_once():
    class Samples(IterableDataset):
        def __init__(self):
            self.passes = 0

        def __iter__(self):
            self.passes += 1
            x = torch.arange(1, 5, dtype=torch.float64).reshape(-1, 1)
            return iter(zip(x, x.square(), 2 * x))

    torch.manual_seed(41)
    config = model_spec(1)
    validate_model_config(config)
    network = SparseNetwork(config)
    train, valid = Samples(), Samples()
    loader = DataLoader(train, batch_size=2, generator=torch.Generator().manual_seed(0))
    history = run_training(
        PDAP(
            SolverOptions(num_of_initial_pts=4, lbfgs_steps=5), make_penalty(config), network, loader,
            insertion=config["insertion"],
        ),
        DataLoader(valid, batch_size=1, generator=torch.Generator().manual_seed(1)),
        num_iterations=2,
    )
    assert len(history.rows) == 2
    assert history.rows[-1]["objective_train"] <= history.rows[0]["objective_train"]
    assert train.passes == valid.passes == 1


@pytest.mark.parametrize("drop_last", [False, True])
def test_native_batch_sampler_keeps_full_data_evaluation_and_no_drop_contract(drop_last):
    data, network, penalty = _linear_case(alpha=.1)
    dataset = TensorDataset(*data)
    loader = DataLoader(
        dataset, batch_sampler=BatchSampler(SequentialSampler(dataset), 2, drop_last),
        generator=torch.Generator().manual_seed(17),
    )
    rng = torch.get_rng_state().clone()
    if drop_last:
        with pytest.raises(ValueError, match="without dropping samples"):
            PDAP(SolverOptions(), penalty, network, loader).train_ssn_outerweights()
    else:
        for actual, expected in zip(full_batch(loader), data):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        loss, hess_obj, _ = coefficient_problem(network, penalty, loader)
        reference_loss, reference_hessian, _ = coefficient_problem(
            network, penalty, make_dataloader(data),
        )
        torch.testing.assert_close(loss(network.c), reference_loss(network.c))
        torch.testing.assert_close(hess_obj, reference_hessian)
        assert evaluate_checkpoint(network, penalty, loader) == pytest.approx(evaluate_checkpoint(network, penalty, make_dataloader(data)))
    assert torch.equal(torch.get_rng_state(), rng)
