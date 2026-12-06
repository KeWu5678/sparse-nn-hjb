"""PDAP insertion and coefficient-correction controls."""

from __future__ import annotations

from dataclasses import dataclass

from ..ssn.options import SSNOptions, check_count, check_scale


@dataclass
class SolverOptions(SSNOptions):
    """Advanced controls for a PDAP step.

    Each search refines ``num_of_initial_pts`` random starts using L-BFGS,
    merges candidates within ``ins_merge_tol``, then inserts up to
    ``max_insert`` atoms in batch mode or one in sequential mode.
    Profile insertion supports a batch warm start or guaranteed per-atom
    coefficients. For nonhomogeneous models, the theorem radius can tighten
    the fixed search cap when the activation supplies a growth bound.

    Each correction takes ``fit_outer_iterations`` SSN steps. The correction
    guard discards an increase in the objective. Pruning removes coefficients
    of magnitude at most ``prune_amp_tol``. On the first successful search,
    ``correction_first`` replaces any starting support and ``insertion_first``
    extends it. Later steps extend the current support in either mode.
    """

    num_of_initial_pts: int = 50
    max_insert: int = 15
    prune_amp_tol: float = 1e-8
    insert_init: str = "warm_start"
    insert_mode: str = "batch"
    correction_guard: bool = False
    loop_order: str = "correction_first"
    radial_cap: str = "fixed"
    fit_outer_iterations: int = 20
    ins_merge_tol: float = 1e-2
    lbfgs_lr: float = 1e-2
    lbfgs_steps: int = 200

    @property
    def insertion_cap(self) -> int:
        """Maximum atoms that one search can insert in the selected mode."""
        return 1 if self.insert_mode == "sequential" else self.max_insert

    def __post_init__(self) -> None:
        super().__post_init__()
        for name, value, allowed in (
            ("insert_init", self.insert_init, ("warm_start", "guaranteed")),
            ("insert_mode", self.insert_mode, ("batch", "sequential")),
            ("loop_order", self.loop_order, ("correction_first", "insertion_first")),
            ("radial_cap", self.radial_cap, ("fixed", "theorem")),
        ):
            if value not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
        if not isinstance(self.correction_guard, bool):
            raise ValueError("correction_guard must be a bool")
        check_count("num_of_initial_pts", self.num_of_initial_pts, positive=True)
        check_count("max_insert", self.max_insert)
        check_count("fit_outer_iterations", self.fit_outer_iterations)
        check_count("lbfgs_steps", self.lbfgs_steps)
        check_scale("prune_amp_tol", self.prune_amp_tol)
        check_scale("ins_merge_tol", self.ins_merge_tol)
        check_scale("lbfgs_lr", self.lbfgs_lr, positive=True)
