# Pendulum swing-up

This study evaluates a value function with a switching curve. It measures gradient accuracy inside and outside a tube around that curve and compares sampling strategies near the switch.

Generate the samples using the [pendulum open-loop guide](../00_openloop/pendulum/README.md). The `oversampling_gaussian` and `oversampling_relu2` presets compare sampling strategies. See the [study guide](../README.md) for the sweep commands and shared penalty comparisons.
