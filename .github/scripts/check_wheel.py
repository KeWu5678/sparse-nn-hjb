"""Exercise a base-only installation by fitting V(x) = x² and its gradient."""

from importlib.metadata import files
from importlib.util import find_spec

import torch

from pdap import fit
from pdap.data import ValueSampleNormalizer, split_value_samples
from pdap.io import load_tensors

assert {path.parts[0] for path in files("pdap") if path.suffix == ".py"} == {"pdap"}
assert find_spec("pdap.config") is None
for optional in ("numpy", "hydra", "mlflow", "jupyter_core", "ipykernel", "pytest"):
    assert find_spec(optional) is None, f"Base installation unexpectedly includes {optional}"

try:
    load_tensors("samples.npz")
except ModuleNotFoundError as error:
    assert error.name == "numpy" and "pdap[data]" in str(error)
else:
    raise AssertionError("Loading array data should require the data extra")

x = torch.arange(1, 5, dtype=torch.float64).reshape(-1, 1)
v, dv = x.square(), 2 * x
train, valid = split_value_samples((x, v, dv), 0.75, seed=7)
normalizer = ValueSampleNormalizer.fit(train)
scaled_valid = normalizer.normalize(valid)
for restored, original in zip(normalizer.denormalize_tensors(*scaled_valid[1:]), valid[1:], strict=True):
    torch.testing.assert_close(restored, original)
x_new = torch.tensor([[2.5]], dtype=torch.float64)
for insertion in ("finite_step", "profile"):
    torch.manual_seed(7)
    model, history = fit(x, v, dv, power=2, insertion=insertion, num_iterations=2)
    value, derivative = model(x_new)
    torch.testing.assert_close(value, x_new.square(), rtol=0.01, atol=0.01)
    torch.testing.assert_close(derivative, 2 * x_new, rtol=0.01, atol=0.01)
    prediction, gradient = model(x)
    assert model.n_neurons == history.summary()["neurons"]
    assert prediction.shape == v.shape and gradient.shape == dv.shape
    assert (prediction - v).norm() < v.norm()
    assert (gradient - dv).norm() < dv.norm()
