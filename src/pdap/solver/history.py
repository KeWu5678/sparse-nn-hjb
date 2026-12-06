"""The training record produced by ``run_training``.

Evaluation computes each checkpoint's metrics; ``History.record`` stores them
with the checkpoint's atoms and the diagnostics of the search and correction
that produced it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch

from ..models import SparseNetwork


def _number(metrics: dict[str, float], key: str, spec: str = ",.0f") -> str:
    return format(metrics[key], spec) if key in metrics else "—"


def _duration(seconds: float) -> str:
    if seconds < 1:
        return f"{seconds * 1000:.1f} ms"
    return f"{seconds:.2f} s"


def _field(label: str, value: object, width: int = 29) -> str:
    return f"  {label:<{width}}  {value}"


def _checkpoint_table(row: dict[str, float], validation: bool | None) -> list[str]:
    # Older histories recorded validation metrics even when training data was reused.
    column = "Validation" if validation else ""
    if validation is None and "objective_val" in row:
        column = "Saved val."

    def line(label: str, train: str, valid: str) -> str:
        left = f"{label:<26}  {train:>10}"
        return f"{left}  {valid:>12}" if column else left

    def metric(label: str, key: str, spec: str) -> str:
        return line(label, _number(row, f"{key}_train", spec), _number(row, f"{key}_val", spec))

    return [
        line("Selected checkpoint", "Train", column),
        line("─" * 26, "─" * 10, "─" * 12),
        metric("Relative H¹ error", "rel_h1", ".2%"),
        metric("Relative L² value error", "rel_l2", ".2%"),
        metric("Relative L² gradient error", "rel_grad", ".2%"),
        "",
        metric("Objective", "objective", ".3e"),
        metric("Data loss", "data_loss", ".3e"),
        metric("  Value loss", "value_loss", ".3e"),
        metric("  Gradient loss", "gradient_loss", ".3e"),
    ]


@dataclass
class History:
    """One row of metrics per checkpoint, with its atoms and solver diagnostics.

    ``rows[i]`` holds the measured metrics for checkpoint i and
    ``states[i]`` its atoms (``inner_weight``, ``inner_bias``, ``c``).
    ``diagnostics[i]`` records the search and correction work for that checkpoint.
    ``run`` holds the run totals of solver work, runtime and final support.
    """

    rows: list[dict[str, float]] = field(default_factory=list)
    states: list[dict[str, torch.Tensor]] = field(default_factory=list)
    diagnostics: list[dict[str, Any]] = field(default_factory=list)
    run: dict[str, float] = field(default_factory=dict)
    stop_reason: str | None = None
    settings: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        """Display the returned checkpoint's fit metrics and the work of the entire run."""
        if not self.rows:
            return "PDAP fit\n  No checkpoints recorded"
        index = self.best_iteration
        row = self.rows[index]
        reason = {"iteration_budget": "Iteration budget reached", "no_candidate": "No candidate found"}
        neurons = _number(row, "neurons")
        unit = "neuron" if row.get("neurons") == 1 else "neurons"
        selected = f"{index + 1} of {len(self.rows)} (lowest training objective)"
        radii = f"{_number(row, 'radius_r95', '.3f')} / {_number(row, 'radius_max', '.3f')}"
        return "\n".join([
            "PDAP fit",
            _field("Stop reason", reason.get(self.stop_reason, self.stop_reason or "—"), 21),
            _field("Selected checkpoint", selected, 21),
            _field("Returned model", f"{neurons} {unit}", 21),
            "",
            *_checkpoint_table(row, self.settings.get("has_validation_data")),
            "",
            "Regularization",
            _field("Sparsity functional", _number(row, "sparsity_functional", ".4f")),
            _field("Penalty contribution (αΦ)", _number(row, "alpha_phi", ".3e")),
            _field("Total variation", _number(row, "total_variation", ".4f")),
            _field("Atom radius (95% mass / max)", radii),
            "",
            *self._work_report(),
        ])

    def _work_report(self) -> list[str]:
        run = self.run
        settings = self.settings
        accepted = _number(run, "total_accepted_ssn_refinements")
        refinements = _number(run, "total_ssn_refinements")
        lines = [
            "Insertion (Frank–Wolfe step)",
            _field("Mode", settings.get("insert_mode", "—").capitalize()),
            _field("Insertion searches", _number(run, "total_insertion_searches")),
            _field("Initial candidates per search", settings.get("num_of_initial_pts", "—")),
            _field("Insertion cap per search", settings.get("insertion_cap", "—")),
            _field("Neurons inserted", _number(run, "total_inserted_neurons")),
            "",
            "Pruning",
            _field("Refinements accepted", f"{accepted} / {refinements}"),
            _field("Inner iterations", _number(run, "total_ssn_iterations")),
            _field("Failed inner steps", _number(run, "total_ssn_failed_steps")),
            _field("Neurons pruned", _number(run, "total_pruned_neurons")),
            _field("Neurons at end of run", _number(run, "final_neurons")),
            "",
            "Resources",
        ]
        for label, key in (("Solver time", "solver_seconds"), ("Evaluation time", "evaluation_seconds")):
            lines.append(_field(label, _duration(run[key]) if key in run else "—"))
        if "process_peak_rss_bytes" in run:
            lines.append(_field("Peak process memory", f"{run['process_peak_rss_bytes'] / 2**20:.1f} MiB"))
        return lines

    def record(
        self, network: SparseNetwork, row: dict[str, float],
        diagnostics: dict[str, Any] | None = None,
    ) -> None:
        """Store one checkpoint's metrics, diagnostics and an independent CPU copy of its atoms."""
        self.rows.append(dict(row))
        self.diagnostics.append(dict(diagnostics or {}))
        self.states.append({
            name: tensor.detach().to(device="cpu", copy=True)
            for name, tensor in network.state_dict().items()
        })

    @property
    def best_iteration(self) -> int:
        """The first checkpoint with the least finite training objective, else 0."""
        objective = [row["objective_train"] for row in self.rows]
        return min((i for i, value in enumerate(objective) if value < math.inf),
                   key=objective.__getitem__, default=0)

    def restore(self, network: SparseNetwork, iteration: int | None = None) -> SparseNetwork:
        """Set ``network`` to one recorded checkpoint, the selected one by default."""
        i = self.best_iteration if iteration is None else int(iteration)
        if not 0 <= i < len(self.states):
            raise IndexError(f"checkpoint {i} outside recorded history of length {len(self.states)}")
        state = self.states[i]
        network.set_atoms(state["inner_weight"], state["inner_bias"], state["c"])
        return network

    def summary(self) -> dict[str, float]:
        """Return the selected checkpoint metrics and run totals."""
        i = self.best_iteration
        summary = {**self.rows[i], "best_iteration": i, **self.run}
        cap_applied = self.diagnostics[i].get("cap_of_theorem_applied")
        if cap_applied is not None:
            summary["cap_of_theorem_applied"] = float(cap_applied)
        return summary

    def to_dict(self) -> dict[str, Any]:
        """Plain containers and tensors, loadable with ``torch.load(weights_only=True)``."""
        return {"rows": self.rows, "states": self.states, "diagnostics": self.diagnostics,
                "run": self.run, "stop_reason": self.stop_reason, "settings": self.settings}

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> History:
        return cls(**values)
