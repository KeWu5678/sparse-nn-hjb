"""Numerical and discrete options fail at the public solver boundary."""

import pytest
import torch

from pdap.models import LogPenalty, SparseNetwork
from pdap.solver import PDAP, SolverOptions
from pdap.ssn import SSN


@pytest.mark.parametrize("name,value", [
    ("num_of_initial_pts", 0), ("num_of_initial_pts", True),
    ("max_insert", -1), ("lbfgs_steps", 1.5),
    ("fit_outer_iterations", -1), ("max_ls_iter", -1),
    ("prune_amp_tol", -1.), ("ins_merge_tol", float("nan")),
    ("lbfgs_lr", 0.), ("sigmamax", float("inf")),
    ("tolerance_grad", -1.), ("tolerance_ls", float("nan")),
    ("tolerance_ls", True), ("sigmamax", 0.),
    ("correction_guard", "false"), ("radial_cap", "typo"),
    ("insert_mode", "typo"), ("insert_init", "typo"), ("loop_order", "typo"),
    ("method", "typo"),
])
def test_invalid_options_rejected_at_construction(name, value):
    with pytest.raises(ValueError, match=name):
        SolverOptions(**{name: value})


def test_single_candidate_and_zero_refinement_budgets_are_valid():
    options = SolverOptions(
        num_of_initial_pts=1, max_ls_iter=0, lbfgs_steps=0, fit_outer_iterations=0,
    )
    assert options.num_of_initial_pts == 1
    assert options.max_ls_iter == options.lbfgs_steps == options.fit_outer_iterations == 0


def test_unknown_insertion_is_rejected_by_direct_pdap():
    with pytest.raises(ValueError, match="insertion"):
        PDAP(SolverOptions(), LogPenalty(1., 0.), SparseNetwork(1), None, insertion="typo")


def test_mutated_options_are_checked_before_training():
    options = SolverOptions()
    options.num_of_initial_pts = 0
    with pytest.raises(ValueError, match="num_of_initial_pts"):
        PDAP(options, LogPenalty(1., 0.), SparseNetwork(1), None)


def test_later_option_changes_do_not_reach_the_solver():
    options = SolverOptions(max_insert=3)
    pdap = PDAP(options, LogPenalty(1., 0.), SparseNetwork(1), None)
    options.max_insert = 0
    assert pdap.options.max_insert == 3


def test_unknown_method_is_rejected_by_direct_ssn():
    with pytest.raises(ValueError, match="method"):
        SSN([torch.nn.Parameter(torch.ones(1))], LogPenalty(1., 0.), torch.eye(1), method="typo")
