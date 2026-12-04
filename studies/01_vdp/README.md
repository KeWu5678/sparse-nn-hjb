# Van der Pol

This study measures value and gradient error against network size on the Van der Pol oscillator. It also evaluates the feedback controller obtained from the fitted gradient.

Generate the samples using the [Van der Pol open-loop guide](../00_openloop/vdp/README.md). The shared `log_penalty`, `frac_exp_penalty`, and `relu_l1_baseline` presets run on both Van der Pol and pendulum. See the [study guide](../README.md) for the sweep commands and MLflow results.

## Feedback from the fitted gradients

The assembled feedback laws all stabilized (from $y_0=(2,1)$) over the benchmark horizon $T=3$
(The ReLU<sup>3</sup> controller uses a separate $\alpha=10^{-6}$ checkpoint):

| controller | neurons | terminal state norm | running cost |
| --- | ---: | ---: | ---: |
| numerical open-loop reference | — | 0.3517 | 6.4010 |
| softplus | 14 | 0.2354 | 6.4191 |
| Gaussian | 32 | 0.2178 | 6.4249 |
| ReLU<sup>3</sup> | 30 | 0.1597 | 6.4487 |

The reference solves the finite-horizon PMP boundary-value problem with a free
terminal state and zero terminal cost.
