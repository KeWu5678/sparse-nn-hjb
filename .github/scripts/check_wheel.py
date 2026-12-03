"""Exercise a base-only installation by fitting V(x) = x² and its gradient."""

from importlib.metadata import files
from importlib.util import find_spec

import torch

from pdap import PDAP
from pdap.config import ModelConfig, TrainingConfig, make_penalty, resolve_model
from pdap.data import make_dataloader
from pdap.models import SparseNetwork
from pdap.training import run_training

assert {path.parts[0] for path in files("pdap") if path.suffix == ".py"} == {"pdap"}
for optional in ("hydra", "mlflow", "jupyter_core", "ipykernel", "pytest"):
    assert find_spec(optional) is None, f"Base installation unexpectedly includes {optional}"

torch.manual_seed(7)
x = torch.arange(1, 5, dtype=torch.float64).reshape(-1, 1)
v, dv = x.square(), 2 * x
loader = make_dataloader((x, v, dv))

model_config = resolve_model(ModelConfig(power=2, insertion="finite_step"), input_dim=1)
model = SparseNetwork(model_config)
training = TrainingConfig(
    loop_order="insertion_first", insert_mode="sequential", num_of_initial_pts=5,
    lbfgs_steps=8, fit_outer_iterations=2,
)
trainer = PDAP(
    training, make_penalty(model_config), model, loader, insertion=model_config["insertion"],
)
history = run_training(trainer, num_iterations=1, display_every=0)
prediction, gradient = history.restore(model)(x)
assert prediction.shape == v.shape and gradient.shape == dv.shape
assert (prediction - v).norm() < v.norm()
assert (gradient - dv).norm() < dv.norm()
