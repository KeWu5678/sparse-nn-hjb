import math

import pytest
import torch

from pdap import SolverOptions, fit
from pdap.models import SparseNetwork

FIT_DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
]


def quadratic():
    x = torch.arange(1, 5, dtype=torch.float64).reshape(-1, 1)
    return x, x.square(), 2 * x


@pytest.mark.parametrize("input_device", FIT_DEVICES)
def test_fit_defaults_to_cpu_and_returns_selected_model(input_device):
    torch.manual_seed(7)
    x, values, gradients = (t.to(input_device) for t in quadratic())
    query = x[:2] + 0.25
    model, history = fit(x, values[:, 0], gradients, power=2, insertion="finite_step",
                         num_iterations=2, validation_data=(query, query.square(), 2 * query))
    assert model.c.device.type == "cpu"
    query = query.cpu()
    predicted_values, predicted_gradients = model(query)
    torch.testing.assert_close(predicted_values, query.square(), rtol=0.01, atol=0.01)
    torch.testing.assert_close(predicted_gradients, 2 * query, rtol=0.01, atol=0.01)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, history.states[history.best_iteration][name])
    assert history.summary()["rel_h1_val"] < 0.01


@pytest.mark.parametrize("device", FIT_DEVICES)
def test_fit_reuses_training_and_validation_inputs(device):
    # A full-batch fit can pass even strided inputs straight to the network.
    x = torch.arange(16, dtype=torch.float64, device=device).reshape(8, 2)[:, 0:1]
    train, valid = x[::2], x[1::2]
    seen = set()

    def record_input(module, args):
        if isinstance(module, SparseNetwork):
            seen.add(args[0].data_ptr())

    with torch.nn.modules.module.register_module_forward_pre_hook(record_input):
        model, history = fit(train, train.square(), 2 * train, device=device,
                             validation_data=(valid, valid.square(), 2 * valid), num_iterations=0)

    assert model.c.device == x.device
    assert history.rows
    assert seen == {train.data_ptr(), valid.data_ptr()}


@pytest.mark.parametrize("device", FIT_DEVICES)
@pytest.mark.parametrize("objective", [
    dict(insertion="profile", activation="softplus", moment_order=2.01, gamma=0.1),
    dict(insertion="finite_step", activation="relu", power=2.0),
], ids=["profile", "finite_step"])
def test_explicit_fit_device_places_model_and_evaluates_cpu_samples(device, objective):
    torch.manual_seed(7)
    x, values, gradients = quadratic()
    query = x[:2] + 0.25
    model, history = fit(
        x, values, gradients, validation_data=(query, query.square(), 2 * query),
        device=torch.device(device), num_iterations=1, **objective,
        options=SolverOptions(num_of_initial_pts=10, lbfgs_steps=12, fit_outer_iterations=2),
    )

    assert model.n_neurons > 0
    assert math.isfinite(history.summary()["rel_h1_val"])
    query_on_device = query.to(device)
    assert all(t.device == query_on_device.device for t in model.state_dict().values())
    value, gradient = model(query_on_device)
    assert value.device == gradient.device == query_on_device.device

    restored = SparseNetwork(1, activation=model.activation_name, power=model.power)
    history.restore(restored)
    cpu_value, cpu_gradient = restored(query)
    torch.testing.assert_close(cpu_value, value.cpu())
    torch.testing.assert_close(cpu_gradient, gradient.cpu())


@pytest.mark.parametrize("kwargs,message", [
    ({"insertion": "finit_step"}, "insertion"),
    ({"activation": "tanh", "moment_order": 2, "insertion": "finite_step"}, "sphere"),
    ({"power": 2, "gamma": 1}, "gamma"),
    ({"num_iterations": -1}, "num_iterations"),
    ({"num_iterations": True}, "num_iterations"),
    ({"display_every": 1.5}, "display_every"),
    ({"options": {}}, "SolverOptions"),
    ({"device": "meta"}, "meta"),
])
def test_fit_rejects_bad_options(kwargs, message):
    with pytest.raises((TypeError, ValueError), match=message):
        fit(*quadratic(), **kwargs)


@pytest.mark.parametrize("change,message", [
    (lambda x, v, g: (x.float(), v, g), "float64"),
    (lambda x, v, g: (x.numpy(), v, g), "Tensor"),
    (lambda x, v, g: (x.to("meta"), v, g), "meta"),
    (lambda x, v, g: (x, v, torch.full_like(g, float("nan"))), "finite"),
    (lambda x, v, g: (x[:, :0], v, g[:, :0]), "dimension"),
    (lambda x, v, g: (x, v, g[1:]), "shape"),
    (lambda x, v, g: (x[:0], v[:0], g[:0]), "non-empty"),
])
def test_fit_rejects_invalid_samples(change, message):
    with pytest.raises((TypeError, ValueError), match=message):
        fit(*change(*quadratic()))


def test_validation_inputs_match_training_dimension():
    x, v, g = quadratic()
    with pytest.raises(ValueError, match="dimension"):
        fit(x, v, g, validation_data=(x.expand(-1, 2), v, g.expand(-1, 2)))


def test_normalization_scales_match_the_fit_dimension():
    from pdap.data import ValueSampleNormalizer

    scales = ValueSampleNormalizer(torch.ones(2, dtype=torch.float64), 1.0)
    with pytest.raises(ValueError, match="normalizer.*dimension"):
        fit(*quadratic(), normalizer=scales, num_iterations=0)


def test_fit_without_platform_memory_telemetry(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "resource", None)
    model, history = fit(*quadratic(), num_iterations=0, options=SolverOptions(loop_order="insertion_first"))
    assert model.n_neurons == 0
    assert "process_peak_rss_bytes" not in history.run
