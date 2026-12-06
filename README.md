# PDAP

[![CI](https://github.com/KeWu5678/sparse-nn-hjb/actions/workflows/ci.yml/badge.svg)](https://github.com/KeWu5678/sparse-nn-hjb/actions/workflows/ci.yml)



This repo implement the Primal-Dual-Active-Point method (Frank-Wolf insertion in the space of measure). Starting from a initial network, the algorithm implement the following loop:


1. randomly select `n` neurons, optimize the location (inner weigts) via `Frank-Wolfe` step.
2. initialize the outer weights with `warm-start` algorithm.
3. optimize the outer weights with a `semi-smooth Newton` solver.

Round of loop is a hyperparameter. A option of `nonconvex penalty` is provided to sparsify the network size.

[Read the paper](paper/paper_0805.pdf).


## Install

PDAP requires Python 3.12+, PyTorch 2.6+, and NumPy 2.2+. Dependencies managed
with `uv`. To install the dependency for the `PDAP` solver, run:

```sh
python -m pip install .
```

To run experiments in the repo, install the dependencies via script, which starts MLflow.

```sh
scripts/init.sh
```


## How to run the solver
`load_tensors()` reads the `x`, `v`, and `dv` arrays from a NumPy dataset
and returns the three tensors expected by `fit()`.

```python
from pdap import fit
from pdap.io import load_tensors

x, values, gradients = load_tensors("samples.npz")
model, history = fit(x, values, gradients)
```

The Frank-Wolfe insertion and Semismooth Newton optimizer contain further configurable hyperparameters. For example, `num_iterations` sets the maximum number of insertion loops.
Use `print(history)` to see fit errors, neuron counts, and solver
work. `history.summary()` returns full-precision numeric metrics as a dictionary.


## Run an experiment

The experiment is managed via `Hydra`. The multi-runs are configured under the path [here](experiments/conf/experiment/). For details see [Hydra documentation](https://hydra.cc/docs/1.3/tutorials/basic/running_your_app/multi-run/). Once configured, run the experiement with the experiement name:

```sh
make sweep EXPERIMENT=relu_l1_baseline
```

This [toy example](experiments/conf/experiment/relu_l1_baseline.yaml) sweeps 20 fits for different hyperparameter setting.
On Van der Pol with `alpha=1e-5`, equal value and gradient loss weights, and
seed 42, the selected network had 139 neurons and 4.31% relative validation
$H^1$ error:

<details>
<summary>Terminal output from <code>print(history)</code> for this fit</summary>

```pycon
>>> print(history)
PDAP fit
  Stop reason            Iteration budget reached
  Selected checkpoint    10 of 10 (lowest training objective)
  Returned model         139 neurons

Selected checkpoint              Train    Validation
──────────────────────────  ──────────  ────────────
Relative H¹ error                3.53%         4.31%
Relative L² value error          0.70%         0.53%
Relative L² gradient error       5.34%         6.65%

Objective                    1.420e-03     1.694e-03
Data loss                    1.337e-03     1.611e-03
  Value loss                 3.413e-06     1.561e-06
  Gradient loss              1.334e-03     1.610e-03

Regularization
  Sparsity functional            8.2863
  Penalty contribution (αΦ)      8.286e-05
  Total variation                8.2863
  Atom radius (95% mass / max)   1.000 / 1.000

Insertion (Frank–Wolfe step)
  Mode                           Batch
  Insertion searches             10
  Initial candidates per search  50
  Insertion cap per search       15
  Neurons inserted               150

Pruning
  Refinements accepted           10 / 10
  Inner iterations               200
  Failed inner steps             0
  Neurons pruned                 11
  Neurons at end of run          139

Resources
  Solver time                    10.67 s
  Evaluation time                6.5 ms
  Peak process memory            477.2 MiB
```

</details>



### Experiment result
The studies fit the HJB value function from open-loop solutions. Its gradient assembles the feedback controller. We see the the nonconvex penalized network fits the value function with higher accuracy and lower budget. The feedback controller stablizes as well.

<p align="center">
  <img src="docs/figures/readme/vdp_frontier.png" width="45%"
       alt="Van der Pol relative H1 validation error versus neuron count">
  &emsp;
  <img src="docs/figures/readme/vdp_openloop_control.png" width="45%"
       alt="Van der Pol signed control over time for five learned controllers and the open-loop reference">
</p>

Van der Pol: Best relative $H^1$ validation error at each neuron budget.
& Signed control $u(t)$  starting from $(2,1)$.
