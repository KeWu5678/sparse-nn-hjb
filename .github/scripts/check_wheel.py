"""Exercise a base-only installation by fitting V(x) = x² and its gradient."""

from importlib.metadata import files
from importlib.util import find_spec

import torch

from pdap import fit

assert {path.parts[0] for path in files("pdap") if path.suffix == ".py"} == {"pdap"}
assert find_spec("pdap.config") is None
for optional in ("hydra", "mlflow", "jupyter_core", "ipykernel", "pytest"):
    assert find_spec(optional) is None, f"Base installation unexpectedly includes {optional}"

torch.manual_seed(7)
x = torch.arange(1, 5, dtype=torch.float64).reshape(-1, 1)
v, dv = x.square(), 2 * x
model, history = fit(x, v, dv, power=2, insertion="finite_step", num_iterations=2)
prediction, gradient = model(x)
assert model.n_neurons == history.summary()["neurons"]
assert prediction.shape == v.shape and gradient.shape == dv.shape
assert (prediction - v).norm() < v.norm()
assert (gradient - dv).norm() < dv.norm()
