"""Fit sparse shallow neural networks to value and gradient samples with PDAP."""

from .fitting import fit
from .solver import PDAP, History, SolverOptions

__all__ = ["PDAP", "History", "SolverOptions", "fit"]
