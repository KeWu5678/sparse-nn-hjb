"""The common data boundary must retain all state and costate coordinates."""

import numpy as np
import pytest
import torch

from benchmarks.samples import ValueSamples
from benchmarks.sampling import grid_initial_states, sobol_initial_states
from pdap.data import ValueSampleNormalizer
from pdap.io import load_tensors


@pytest.mark.parametrize("dimension", [2, 6, 10])
def test_sample_roundtrip_and_gradient_chain_rule(tmp_path, dimension):
    states = np.arange(1, 4 * dimension + 1, dtype=float).reshape(4, dimension)
    values = np.sum(states**2, axis=1)
    samples = ValueSamples(x=states, v=values, dv=2 * states)
    path = samples.save_npz(tmp_path / "samples.npz")
    loaded = load_tensors(path)
    transform = ValueSampleNormalizer.fit(loaded)
    x, value, gradient = transform.normalize(loaded)
    torch.testing.assert_close(x, torch.from_numpy(states / states.max(axis=0)))
    torch.testing.assert_close(gradient, loaded[2] * (transform.x_scale / transform.v_scale))
    recovered_value, recovered_gradient = transform.denormalize_tensors(value, gradient)
    np.testing.assert_allclose(recovered_value[:, 0], samples.v)
    np.testing.assert_allclose(recovered_gradient, samples.dv)
    np.testing.assert_array_equal(loaded[0], states)


@pytest.mark.parametrize("dimension", [6, 10])
def test_empty_and_concatenated_samples_keep_dimension(dimension):
    empty = ValueSamples.empty(dimension)
    one = ValueSamples(np.ones((1, dimension)), np.ones(1), np.zeros((1, dimension)))
    assert empty.x.shape == (0, dimension)
    assert ValueSamples.concatenate([empty, one]).x.shape == (1, dimension)


def test_samples_need_an_explicit_dimension_and_are_read_only():
    with pytest.raises(ValueError):
        ValueSamples([], [], [])
    with pytest.raises(ValueError):
        ValueSamples.concatenate([])
    states = np.zeros((2, 3))
    samples = ValueSamples(states, np.zeros(2), states)
    assert states.flags.writeable
    with pytest.raises(ValueError):
        samples.x[0, 0] = 1.0


@pytest.mark.parametrize("dimension", [6, 10])
def test_sobol_sampling_reproducible_bounded_full_rank(dimension):
    states = sobol_initial_states(32, dimension)
    np.testing.assert_array_equal(states, sobol_initial_states(32, dimension))
    assert not np.array_equal(states, sobol_initial_states(32, dimension, seed=43))
    assert states.shape == (32, dimension)
    assert np.max(np.abs(states)) < 1
    assert np.linalg.matrix_rank(states - states.mean(axis=0)) == dimension


@pytest.mark.parametrize("count", [0, 1, 3, 10, True])
def test_sobol_rejects_nonbalanced_sample_counts(count):
    with pytest.raises(ValueError, match="power of two"):
        sobol_initial_states(count, 6)


def test_grid_initial_states_span_both_ranges():
    grid = grid_initial_states(2, 3, (-1.0, 1.0), (-2.0, 2.0))
    assert grid.shape == (6, 2)
    np.testing.assert_allclose(grid[0], [-1.0, -2.0])
    np.testing.assert_allclose(grid[-1], [1.0, 2.0])
