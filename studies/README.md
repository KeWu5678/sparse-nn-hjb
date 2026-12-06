# Running experiments

An experiment is a preset in `experiments/conf/experiment/`: one algorithm, its settings,
and a grid of hyperparameters and datasets. Running a preset trains every cell
of its grid and records each fit in MLflow.

## 1. Prepare

```sh
scripts/init.sh
```

This installs the Python environment with `uv` and starts the local MLflow
server in Docker. The study runner records each fit in MLflow.

Each preset reads its datasets from `rawdata/data/`, at the paths in
`experiments/conf/data/*.yaml`. To generate a missing dataset, follow the open-loop guide
for [VDP](00_openloop/vdp/README.md),
[pendulum](00_openloop/pendulum/README.md), or
[Allen–Cahn](00_openloop/allen_cahn/README.md).

The default `log_penalty` sweep uses both Van der Pol and pendulum. Configure
both dataset paths and the pendulum evaluation pool and distance cache before running it.

## 2. Run a preset

```sh
make sweep EXPERIMENT=log_penalty
```

`make help` lists the presets. Set `JOBS` for the number of parallel fits,
`DEVICE=cuda:0` to fit on a CUDA device, or `VERBOSE=true` to stream progress.

| Preset | Runs | Study |
| --- | ---: | --- |
| `log_penalty` | 448 | Algorithm 1, VDP and pendulum |
| `frac_exp_penalty` | 32 | Algorithm 2, VDP and pendulum |
| `moment_order_study` | 64 | Algorithm 1 moment order, VDP and pendulum |
| `relu_l1_baseline` | 20 | traditional ReLU–L1 comparator, VDP and pendulum |
| `oversampling_gaussian` | 12 | pendulum sampling variants |
| `oversampling_relu2` | 12 | pendulum sampling variants |
| `higher_dim_*` | 500 | [Allen–Cahn at 6 and 10 dimensions](03_high_dimensional/README.md) |

## 3. Read the results

Open the dashboard at <http://127.0.0.1:5000>. Each job is one MLflow run with
its configuration, dataset hashes, errors in physical coordinates, and the fit
as `history.pt`. Presets default to seed 42 and a 90/10 training/validation split.
All presets select rows with `torch.randperm` and a private generator seeded
with `env.seed`. When normalization is enabled, the runner learns the scales
from training rows and applies those scales to both splits.

Earlier runs used a NumPy permutation and fitted normalization on the full
dataset. To reproduce their split and metrics, use the Git commit recorded in
MLflow. Loading a saved run uses its recorded history and normalization scales.
Hydra configurations and logs are kept under
`rawdata/logs/multirun/<dataset>/<experiment>/<axis>/<job>/`.

To run a preset again, first move its folders out of `rawdata/logs/multirun/`;
`make sweep` refuses to mix new runs with existing ones.

## Analysis and paper figures

Analysis is local and git-ignored. Superseded datasets, runs, and reports are
kept under the ignored
`outdated/experiment-refresh-20260924/`.
