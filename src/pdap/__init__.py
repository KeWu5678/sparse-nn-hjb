"""Fit sparse shallow neural networks to value and gradient samples with PDAP."""

from .solver import PDAP, History

__all__ = ["PDAP", "History"]
