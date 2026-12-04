# PDAP

[![CI](https://github.com/KeWu5678/sparse-nn-hjb/actions/workflows/ci.yml/badge.svg)](https://github.com/KeWu5678/sparse-nn-hjb/actions/workflows/ci.yml)

PDAP (primal–dual active point) fits a sparse shallow neural network from samples of a scalar function and its gradient. It selects and inserts neurons during fitting.

## Install

PDAP requires Python 3.12 or newer. PyTorch is its only direct runtime dependency.
From this checkout run `python -m pip install .` or `uv sync --locked --no-dev`.

## Fit a function from samples

Fit $f(x)=x^2$ from four observations of its value and derivative, then predict
both at a new point.

```python
import torch
from pdap import fit

torch.manual_seed(7)
x = torch.arange(1, 5, dtype=torch.float64).reshape(-1, 1)
model, history = fit(x, x.square(), 2 * x, power=2, insertion="finite_step", num_iterations=2)

x_new = torch.tensor([[2.5]], dtype=torch.float64)
value, gradient = model(x_new)  # approximately 6.25 and 5.0
```

Pass finite CPU `torch.float64` tensors. For `N` samples in `d` dimensions,
`x` and `gradients` have shape `(N, d)`. Values can have shape `(N,)` or
`(N, 1)`. Each PDAP step uses the full set of training tensors.
The returned model uses the checkpoint with the lowest recorded
training objective. Inspect `history.summary()` for fit errors and neuron count.

For NumPy datasets, install the `data` extra with `python -m pip install ".[data]"`
or `uv sync --locked --no-dev --extra data`. The `experiments` extra includes it.
The reader returns the three CPU float64 tensors expected by `fit()`.

```python
from pdap import fit
from pdap.io import load_tensors

x, values, gradients = load_tensors("samples.npz")
model, history = fit(x, values, gradients)
```

## How PDAP works

The model is a shallow network with one scalar output,
$\sum_k c_k \sigma(a_k\cdot x+b_k)$. PDAP searches for neurons to insert,
refits their coefficients with a semismooth Newton optimizer, and prunes
small coefficients. The objective weights value and gradient errors and
penalizes the coefficients to promote sparsity. The paper describes the
connection to conditional gradient methods on measures and the two insertion rules.
[Read the paper](paper/paper_0805.pdf).

## Case study in optimal feedback control

The studies fit a value function from open-loop solutions. Its gradient determines
the feedback controller, so each study assesses how accurately the network
recovers that gradient. The figure shows relative error against network size for Van der Pol.

<p align="center">
  <img src="docs/figures/readme/vdp_frontier.png" width="520"
       alt="Relative H1 error against number of neurons on Van der Pol">
</p>

See the [Van der Pol results](studies/01_vdp/README.md),
[pendulum swing-up](studies/02_pendulum/README.md), and
[higher-dimensional Allen–Cahn](studies/03_high_dimensional/README.md).
The [study guide](studies/README.md) covers dataset generation, Hydra sweeps,
and MLflow tracking. To run the tests from this checkout use
`uv run --locked --extra experiments pytest`.
