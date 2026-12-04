"""Focused tests for the candidate-search mechanics of Algorithms 1 and 2."""

from __future__ import annotations

import logging
import math

import pytest
import torch

import pdap.solver.insertion as insertion
from pdap.models import SparseNetwork, make_penalty, model_spec, validate_model_config


def _inputs():
    X = torch.zeros((1, 1), dtype=torch.float64)
    residual_v = torch.ones((1, 1), dtype=torch.float64)
    residual_dv = torch.zeros((1, 1), dtype=torch.float64)
    return X, residual_v, residual_dv


def _starts(values):
    points = torch.as_tensor(values, dtype=torch.float64)
    return points[:, :1].clone(), points[:, 1].clone()


@pytest.mark.parametrize("strategy", ["warm_start", "guaranteed", "finite_step"])
@pytest.mark.parametrize("residual_value", [5.0, 0.0])
def test_insertion_returns_selected_atom_tensors(monkeypatch, strategy, residual_value):
    config = model_spec(2, alpha=1.0, loss_weights=(1.0, 0.0))
    network, penalty = SparseNetwork(config), make_penalty(config)
    weights = torch.tensor([[0., 0.], [1., 2.], [-1., 3.]], dtype=torch.float64)
    biases = weights.new_tensor([0., 1., 2.])
    monkeypatch.setattr(insertion, "_generate_candidates", lambda *args, **kwargs: (weights, biases, 0))
    x = weights.new_zeros((1, 2))
    residual = x, x.new_tensor([[residual_value]]), torch.zeros_like(x)
    settings = dict(initial_points=(weights, biases), max_insert=1)
    if strategy == "finite_step":
        W, b, c = insertion.finite_step(network, penalty, residual, **settings)
    else:
        W, b, c = insertion.profile_threshold(network, penalty, residual, insert_init=strategy, **settings)

    # At x=0 the last atom has the largest margin and objective decrease.
    # Its slope is 10 and curvature is 4, giving coefficient -(10 - 1) / 4.
    selected = [2] if residual_value else []
    torch.testing.assert_close(W, weights[selected])
    torch.testing.assert_close(b, biases[selected])
    if strategy == "warm_start":
        assert c is None
    else:
        torch.testing.assert_close(c, biases.new_tensor([-2.25] if residual_value else []))


def _fake_lbfgs(monkeypatch, outputs):
    class FakeLBFGS:
        instances = []
        queued = [torch.as_tensor(out, dtype=torch.float64) for out in outputs]

        def __init__(self, params, **_kwargs):
            self.param = params[0]
            self.start = self.param.detach().clone()
            self.instances.append(self)

        def zero_grad(self):
            self.param.grad = None

        def step(self, _closure):
            if self.queued:
                with torch.no_grad():
                    self.param.copy_(self.queued.pop(0))

    monkeypatch.setattr(insertion.torch.optim, "LBFGS", FakeLBFGS)
    return FakeLBFGS


def _generate(
    monkeypatch,
    *,
    outputs,
    starts=None,
    radius=10.0,
    merge_tol=1e-2,
    existing_atoms=None,
    use_sphere=False,
    power=1.0,
):
    if starts is None:
        starts = [[1.0, 0.0] for _ in outputs]
    fake = _fake_lbfgs(monkeypatch, outputs)
    X, residual_v, residual_dv = _inputs()
    config = model_spec(
        1, activation="relu" if use_sphere else "tanh",
        power=power,
        moment_order=2.0,
    )
    validate_model_config(config)
    network = SparseNetwork(config)
    if existing_atoms is not None:
        network.set_atoms(*existing_atoms, torch.ones_like(existing_atoms[1]))
    a, b, discarded_outside = insertion._generate_candidates(
        network,
        (X, residual_v, residual_dv),
        initial_points=_starts(starts),
        merge_tol=merge_tol,
        radius=radius,
    )
    return a, b, a.shape[0], discarded_outside, fake


@pytest.mark.parametrize(
    ("radius", "outside"),
    [(1.0, 2.0), (None, math.exp(5.0) + 1.0)],
)
def test_algorithm1_discards_candidates_outside_sampling_radius(
    monkeypatch, radius, outside
):
    a, b, n, discarded_outside, _ = _generate(
        monkeypatch, outputs=[[outside, 0.0]], radius=radius
    )
    assert n == 0
    assert discarded_outside == 1
    assert a.shape == (0, 1)
    assert b.shape == (0,)


def test_algorithm1_sampling_and_filter_share_the_fallback_cap(monkeypatch):
    monkeypatch.setattr(insertion, "FIXED_LOG_CLAMP", math.log(2.0))
    monkeypatch.setattr(insertion.torch, "rand", lambda n, **kwargs: torch.ones(n, **kwargs))
    _, _, n, discarded, fake = _generate(monkeypatch, outputs=[[3.0, 0.0]], radius=None)
    assert fake.instances[0].start.norm().item() == pytest.approx(2.0)
    assert n == 0 and discarded == 1


def test_algorithm1_distinguishes_radius_search_failure_from_threshold_stop(
    monkeypatch, caplog
):
    X, residual_v, residual_dv = _inputs()
    config = model_spec(1, activation="tanh", power=1.0, alpha=1.0, moment_order=2.0)
    validate_model_config(config)
    network = SparseNetwork(config)
    penalty = make_penalty(config)

    _fake_lbfgs(monkeypatch, [[2.0, 0.0]])
    with caplog.at_level(logging.DEBUG):
        insertion.profile_threshold(
            network, penalty, (X, residual_v, residual_dv),
            initial_points=_starts([[1.0, 0.0]]),
            max_insert=1,
            radius=1.0,
        )
    assert "discarded 1 refined candidate(s) outside the search radius" in caplog.text
    assert "retained no distinct candidate after geometric filters" in caplog.text
    assert "clears the insertion threshold" not in caplog.text

    caplog.clear()
    _fake_lbfgs(monkeypatch, [[0.0, 0.0]])
    with caplog.at_level(logging.DEBUG):
        insertion.profile_threshold(
            network, penalty, (X, residual_v, residual_dv),
            initial_points=_starts([[1.0, 0.0]]),
            max_insert=1,
            radius=1.0,
        )
    assert "No retained candidate clears the insertion threshold" in caplog.text
    assert "discarded" not in caplog.text


def test_sphere_search_reports_when_only_existing_support_is_returned(
    monkeypatch, caplog
):
    X, residual_v, residual_dv = _inputs()
    _fake_lbfgs(monkeypatch, [])
    existing = (
        torch.tensor([[1.0]], dtype=torch.float64),
        torch.tensor([0.0], dtype=torch.float64),
    )
    config = model_spec(1, activation="relu", power=2.0, alpha=1.0)
    validate_model_config(config)
    network = SparseNetwork(config)
    network.set_atoms(*existing, torch.ones_like(existing[1]))
    penalty = make_penalty(config)

    with caplog.at_level(logging.DEBUG):
        insertion.profile_threshold(
            network, penalty, (X, residual_v, residual_dv),
            initial_points=_starts([[1.0, 0.0]]),
            max_insert=1,
        )

    assert "retained no distinct candidate after geometric filters" in caplog.text
    assert "outside the search radius" not in caplog.text


def test_algorithm2_keeps_distinct_candidate_near_existing_support(monkeypatch):
    existing = (
        torch.tensor([[1.0]], dtype=torch.float64),
        torch.tensor([0.0], dtype=torch.float64),
    )
    cosine = 0.999
    sine = math.sqrt(1.0 - cosine**2)

    a, b, n, _, _ = _generate(
        monkeypatch,
        outputs=[[cosine, sine]],
        starts=[[cosine, sine]],
        radius=None,
        existing_atoms=existing,
        use_sphere=True,
        power=2.0,
    )

    assert n == 1
    assert a.item() == pytest.approx(cosine)
    assert b.item() == pytest.approx(sine)


def test_algorithm1_ignores_existing_atoms_as_search_starts(monkeypatch):
    existing = (
        torch.tensor([[3.0]], dtype=torch.float64),
        torch.tensor([4.0], dtype=torch.float64),
    )
    _, _, n, _, fake = _generate(
        monkeypatch,
        outputs=[[1.0, 0.0], [0.0, 1.0]],
        starts=[[1.0, 0.0], [0.0, 1.0]],
        existing_atoms=existing,
    )
    assert n == 2
    assert len(fake.instances) == 2


def test_algorithm1_optimizes_each_random_start_once(monkeypatch):
    _, _, n, _, fake = _generate(
        monkeypatch,
        outputs=[[1.0, 0.0], [1.0, 0.0]],
        starts=[[1.0, 0.0], [1.0, 0.0]],
    )
    assert n == 1
    assert len(fake.instances) == 2


def test_algorithm1_deduplicates_by_absolute_parameter_distance(monkeypatch):
    a, b, n, _, _ = _generate(
        monkeypatch,
        outputs=[[1.0, 0.0], [2.0, 0.0]],
    )
    assert n == 2
    assert torch.allclose(
        a.reshape(-1), torch.tensor([1.0, 2.0], dtype=torch.float64)
    )
    assert torch.allclose(b, torch.zeros(2, dtype=torch.float64))

    a, _, n, _, _ = _generate(
        monkeypatch,
        outputs=[[1.0, 0.0], [1.005, 0.0]],
    )
    assert n == 1
    assert a.item() == pytest.approx(1.0)


def test_algorithm1_filters_radius_before_first_kept_deduplication(monkeypatch):
    a, _, n, _, _ = _generate(
        monkeypatch,
        outputs=[[1.005, 0.0], [0.999, 0.0]],
        radius=1.0,
    )
    assert n == 1
    assert a.item() == pytest.approx(0.999)


def test_fractional_algorithm2_uses_only_random_search_starts(monkeypatch):
    existing = (
        torch.tensor([[-1.0]], dtype=torch.float64),
        torch.tensor([0.0], dtype=torch.float64),
    )
    a, b, n, _, fake = _generate(
        monkeypatch,
        outputs=[],
        starts=[[1.0, 0.0], [0.0, 1.0]],
        radius=None,
        existing_atoms=existing,
        use_sphere=True,
        power=2.0,
    )
    omega = torch.cat([a, b.reshape(-1, 1)], dim=1)
    assert n == 2
    assert len(fake.instances) == 2
    existing_point = torch.tensor([-1.0, 0.0], dtype=torch.float64)
    assert not torch.any(torch.all(torch.isclose(omega, existing_point), dim=1))
    assert torch.allclose(
        torch.linalg.vector_norm(omega, dim=1),
        torch.ones(n, dtype=torch.float64),
    )


def test_relu_l1_uses_only_random_search_starts(monkeypatch):
    existing = (
        torch.tensor([[-1.0]], dtype=torch.float64),
        torch.tensor([0.0], dtype=torch.float64),
    )
    a, b, n, _, fake = _generate(
        monkeypatch,
        outputs=[],
        starts=[[1.0, 0.0], [0.0, 1.0]],
        radius=None,
        existing_atoms=existing,
        use_sphere=True,
        power=1.0,
    )
    omega = torch.cat([a, b.reshape(-1, 1)], dim=1)

    assert n == 2
    assert len(fake.instances) == 2
    existing_point = torch.tensor([-1.0, 0.0], dtype=torch.float64)
    assert not torch.any(torch.all(torch.isclose(omega, existing_point), dim=1))
