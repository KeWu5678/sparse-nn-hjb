"""Numerical controls shared by direct SSN calls and PDAP corrections."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real


def check_count(name: str, value: int, *, positive: bool = False) -> None:
    minimum = 1 if positive else 0
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        kind = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be a {kind} integer, got {value!r}")


def check_scale(name: str, value: float, *, positive: bool = False) -> None:
    if (isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
            or value < 0 or (positive and value == 0)):
        kind = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be {kind} and finite, got {value!r}")


@dataclass
class SSNOptions:
    """Globalization and stopping controls for a single Newton step."""

    method: str = "levenberg_marquardt"
    max_ls_iter: int = 500
    tolerance_ls: float = 1.0 + 1e-8
    tolerance_grad: float = 0.0
    sigmamax: float = 10.0

    def __post_init__(self) -> None:
        methods = ("levenberg_marquardt", "steihaug_cg")
        if self.method not in methods:
            raise ValueError(f"method must be one of {methods}, got {self.method!r}")
        check_count("max_ls_iter", self.max_ls_iter)
        check_scale("tolerance_ls", self.tolerance_ls)
        check_scale("tolerance_grad", self.tolerance_grad)
        check_scale("sigmamax", self.sigmamax, positive=True)
