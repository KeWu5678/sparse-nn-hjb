"""Synthetic objectives for solver isolation, including indefinite quadratics.

Production networks are built from samples. These tests supply fitting directly
so that negative curvature, additive constants, and historical losses remain
exactly as originally tested.
"""

import torch

from pdap import PDAP
from pdap.models import make_penalty, model_spec, validate_model_config
from pdap.solver import SolverOptions
from pdap.ssn import SSN


def synthetic_correction(fitting, hess_obj, **specifications):
    config = model_spec(hess_obj.shape[0], **specifications)
    validate_model_config(config)
    penalty = make_penalty(config)
    return penalty, fitting, hess_obj


def correction_optimizer(penalty, hess_obj, u, **options):
    """An SSN whose normal-map operations are evaluated directly at u."""
    return SSN([torch.nn.Parameter(u.detach().clone())], penalty, hess_obj, **options)


def closure_for(optimizer, coefficient, fitting):
    """The torch.optim closure that evaluates the fitting term at the coefficient."""
    def closure():
        optimizer.zero_grad()
        value = fitting(coefficient)
        value.backward()
        return value

    return closure


def coefficient_problem(network, penalty, loader):
    """The objective SSN minimizes, its fitting Hessian and the starting coefficients, without a solve.

    The objective is PDAP's coefficient fitting term plus the penalty SSN adds.
    """
    fitting, hess_obj, moment_weight = PDAP(SolverOptions(), penalty, network, loader).fit_obj_with_outerweights()
    return (lambda u: fitting(u) + penalty.value(u)), hess_obj, network.c.detach() * moment_weight
