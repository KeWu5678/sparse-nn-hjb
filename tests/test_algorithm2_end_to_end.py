"""End-to-end regressions for the supported Algorithm 2 powers."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.config import EnvConfig, ExperimentConfig
from pdap import PDAP
from pdap.config import make_penalty, resolve_model, validate_model_config
from pdap.config.schema import ModelConfig, TrainingConfig
from pdap.data import ValueSamples, make_dataloaders
from pdap.models import SparseNetwork
from pdap.training import run_training


@pytest.mark.parametrize("power", [1.0, 2.0, 3.0])
def test_algorithm2_fits_an_exact_relu_power_atom(power: float) -> None:
    torch.manual_seed(17)
    np.random.seed(17)
    x = torch.rand(50, 2, dtype=torch.float64) * 2.0 - 1.0
    preactivation = x[:, :1] + 0.2
    value = torch.relu(preactivation).pow(power)
    gradient = torch.zeros_like(x)
    gradient[:, :1] = power * torch.relu(preactivation).pow(power - 1.0)
    data = ValueSamples(x=x.numpy(), v=value.numpy(), dv=gradient.numpy())
    cfg = ExperimentConfig(
        model=ModelConfig(
            kind="signed",
            insertion="finite_step",
            activation="relu",
            power=power,
            alpha=1e-5,
            gamma=0.0,
        ),
        training=TrainingConfig(
            num_of_initial_pts=20, max_insert=1,
            insert_mode="sequential",
            loop_order="insertion_first",
            correction_guard=True,
            fit_outer_iterations=5,
            lbfgs_steps=50,
        ),
        env=EnvConfig(verbose=False),
    )
    model_config = resolve_model(cfg.model, input_dim=2)
    validate_model_config(model_config)
    network = SparseNetwork(model_config)
    train_loader, valid_loader = make_dataloaders(data, cfg.data.train_fraction)

    history = run_training(
        PDAP(cfg.training, make_penalty(model_config), network, train_loader, insertion=model_config["insertion"]),
        valid_loader,
        num_iterations=2,
    )

    assert history.run["final_neurons"] > 0
    assert np.all(np.diff(np.asarray([row["objective_train"] for row in history.rows])) <= 1e-12)
