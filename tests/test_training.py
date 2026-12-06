"""Optimization work and recorded checkpoints have distinct lifetimes."""

from itertools import count

import pytest
import torch

import pdap.training as training
from pdap import PDAP, History
from pdap.data import make_dataloader
from pdap.eval import evaluate_checkpoint
from pdap.models import model_spec, validate_model_config
from pdap.solver import SolverOptions
from pdap.ssn import SSN


def _case(monkeypatch, *, order="insertion_first", accepted=(True,), **options):
    from pdap.models import SparseNetwork, make_penalty

    config = model_spec(1, alpha=0.0)
    validate_model_config(config)
    network = SparseNetwork(config)
    x = torch.tensor([[0.25], [0.75]], dtype=torch.float64)
    loader = make_dataloader((x, x.clone(), torch.ones_like(x)))
    penalty = make_penalty(config)
    options = SolverOptions(**{"loop_order": order, "fit_outer_iterations": 0, **options})
    pdap = PDAP(options, penalty, network, loader)
    searches = iter(accepted)
    search_number = count(1)

    def candidates(*args, **kwargs):
        pdap._cap_of_theorem_applied = float(next(search_number) % 2)
        size = int(next(searches))
        return x.new_ones((size, 1)), x.new_zeros(size), x.new_ones(size)

    monkeypatch.setattr(pdap, "_insert", candidates)
    return network, loader, pdap


def test_step_completes_optimization_without_quality_evaluation(monkeypatch):
    network, loader, pdap = _case(monkeypatch, order="correction_first")

    def unexpected_evaluation(*args, **kwargs):
        pytest.fail("PDAP.step must not invoke quality evaluation")

    monkeypatch.setattr(training, "evaluate_checkpoint", unexpected_evaluation)
    diagnostics = pdap.step()

    assert network.n_neurons == 1
    assert diagnostics["inserted"] == 1
    assert diagnostics["pruned"] == 0
    assert diagnostics["stop_reason"] is None
    assert diagnostics["ssn_iterations"] == diagnostics["ssn_failed_steps"] == 0
    # A zero-budget SSN correction accepts its initial coefficients; this differs
    # from a search that never invokes correction at all.
    assert diagnostics["ssn_refinement_accepted"] is True
    assert evaluate_checkpoint(network, pdap.penalty, loader)["objective_train"] == 0.0


def test_step_prunes_coefficients_at_the_tolerance(monkeypatch):
    network, _, pdap = _case(monkeypatch, prune_amp_tol=1.)  # The inserted coefficient is exactly 1.
    history = training.run_training(pdap, num_iterations=1)
    assert history.diagnostics[0]["pruned"] == 1
    assert network.n_neurons == 0
    report = str(history)
    assert report.count("Neurons pruned") == 1
    sections = [section.splitlines() for section in report.split("\n\n")]
    headings = [lines[0] for lines in sections]
    insertion = headings.index("Insertion (Frank–Wolfe step)")
    assert headings[insertion + 1] == "Pruning"
    assert [" ".join(line.split()) for line in sections[insertion + 1][1:]] == [
        "Refinements accepted 1 / 1", "Inner iterations 0", "Failed inner steps 0",
        "Neurons pruned 1", "Neurons at end of run 0",
    ]


def test_ssn_trial_failure_and_final_acceptance_reach_history_and_run_totals(monkeypatch):
    network, loader, pdap = _case(monkeypatch, fit_outer_iterations=4, method="steihaug_cg")
    trials = 0

    def scripted_correction(params, penalty, hess_obj, **options):
        coefficient, calls = params[0], count(1)

        def objective():
            nonlocal trials
            optimizer.zero_grad()
            value = .5 * coefficient.square().sum()
            # Trust-region iterations alternate an evaluation and one trial.
            if next(calls) % 2 == 0:
                trials += 1
                # Reject one trial, then let the same real SSN correction recover.
                if trials == 2:
                    value = value + 1.
            value.backward()
            return value

        class ScriptedSSN(SSN):
            def step(self, closure):
                return super().step(objective)

        optimizer = ScriptedSSN(params, penalty, torch.eye(1, dtype=torch.float64), **options)
        return optimizer

    monkeypatch.setattr("pdap.solver.pdap.SSN", scripted_correction)
    history = training.run_training(pdap, num_iterations=1)

    diagnostics = history.diagnostics[0]
    assert trials == diagnostics["ssn_iterations"] == history.run["total_ssn_iterations"] == 4
    assert diagnostics["ssn_failed_steps"] == history.run["total_ssn_failed_steps"] == 1
    assert diagnostics["ssn_last_step_success"] is diagnostics["ssn_refinement_accepted"] is True
    assert history.run["total_accepted_ssn_refinements"] == 1
    assert history.states[0]["c"].item() == pytest.approx(.78)
    lines = {" ".join(line.split()) for line in str(history).splitlines()}
    assert {"Refinements accepted 1 / 1", "Inner iterations 4", "Failed inner steps 1"} <= lines


@pytest.mark.parametrize("order", ["insertion_first", "correction_first"])
def test_each_iteration_uses_one_search_and_ends_at_its_scored_checkpoint(monkeypatch, order):
    network, loader, pdap = _case(monkeypatch, order=order, accepted=(True, True, True))
    history = training.run_training(pdap, num_iterations=2)

    assert [state["c"].numel() for state in history.states] == [1, 2]
    assert history.run["final_neurons"] == network.n_neurons == 2
    assert [d.get("cap_of_theorem_applied") for d in history.diagnostics] == [1.0, 0.0]
    assert history.best_iteration == 0
    assert history.run["total_insertion_searches"] == 2
    assert history.run["total_inserted_neurons"] == 2
    assert history.run["total_ssn_refinements"] == 2
    assert history.run["total_accepted_ssn_refinements"] == 2
    assert history.stop_reason == "iteration_budget"
    assert len(history.rows) == 2
    for i in range(2):
        history.restore(network, i)
        assert history.rows[i]["objective_train"] == pytest.approx(evaluate_checkpoint(network, pdap.penalty, loader)["objective_train"])


def test_terminal_search_is_counted_without_a_duplicate_checkpoint(monkeypatch):
    network, loader, pdap = _case(monkeypatch, accepted=(True, False))
    # First solver step takes 2s, evaluation 3s, terminal search 7s.
    times = iter((0.0, 2.0, 2.0, 5.0, 5.0, 12.0))
    monkeypatch.setattr(training, "perf_counter", lambda: next(times))
    monkeypatch.setattr(training, "_process_peak_rss_bytes", lambda: 4096)
    history = training.run_training(pdap, num_iterations=5)

    assert len(history.rows) == len(history.diagnostics) == 1
    assert history.run["total_insertion_searches"] == 2
    assert history.run["total_ssn_refinements"] == 1
    assert history.run["total_ssn_iterations"] == 0
    assert history.run["solver_seconds"] == 9.0
    assert history.run["evaluation_seconds"] == 3.0
    assert history.run["process_peak_rss_bytes"] == 4096
    assert history.stop_reason == "no_candidate"
    assert [d.get("cap_of_theorem_applied") for d in history.diagnostics] == [1.0]  # The accepted search, not the final failure.


def test_correction_first_stops_on_a_failed_search_after_initialization(monkeypatch):
    network, _, pdap = _case(monkeypatch, order="correction_first", accepted=(True, False, True))
    history = training.run_training(pdap, num_iterations=2)

    assert history.stop_reason == "no_candidate"
    assert history.run["total_insertion_searches"] == 2
    assert history.run["total_ssn_refinements"] == len(history.rows) == 1
    assert network.n_neurons == history.run["final_neurons"] == 1


@pytest.mark.parametrize("mode,cap", [("batch", 4), ("sequential", 1)])
def test_printed_history_uses_selected_metrics_and_effective_insertion_settings(monkeypatch, mode, cap):
    _, _, pdap = _case(monkeypatch, order="correction_first", accepted=(True, True),
                       insert_mode=mode, max_insert=4, num_of_initial_pts=7)
    x = torch.tensor([[1.0]], dtype=torch.float64)
    history = training.run_training(pdap, (x, 2 * x, 2 * torch.ones_like(x)), num_iterations=2)
    saved = history.to_dict()
    restored = History.from_dict(saved)
    lines = {" ".join(line.split()) for line in str(restored).splitlines()}

    assert "Selected checkpoint 1 of 2 (lowest training objective)" in lines
    assert "Returned model 1 neuron" in lines
    assert "Relative H¹ error 0.00% 50.00%" in lines
    assert "Neurons at end of run 2" in lines
    assert f"Mode {mode.capitalize()}" in lines
    assert "Initial candidates per search 7" in lines
    assert f"Insertion cap per search {cap}" in lines

    legacy_keys = ("rows", "states", "diagnostics", "run", "stop_reason")
    legacy = History.from_dict({key: saved[key] for key in legacy_keys})
    legacy_lines = {" ".join(line.split()) for line in str(legacy).splitlines()}
    assert "PDAP fit" in legacy_lines
    assert "Selected checkpoint Train Saved val." in legacy_lines
    assert legacy_lines.isdisjoint({"Mode Batch", "Mode Sequential"})
    assert legacy.summary() == restored.summary() == history.summary()
    assert all(isinstance(value, (int, float)) for value in history.summary().values())


def test_printed_history_without_validation_shows_only_training_metrics(monkeypatch):
    _, _, pdap = _case(monkeypatch)
    history = training.run_training(pdap, num_iterations=1)
    header = next(line for line in str(history).splitlines() if "Train" in line)
    assert "Validation" not in header
    assert "rel_h1_val" in history.summary()


@pytest.mark.parametrize("order", ["insertion_first", "correction_first"])
def test_empty_terminal_model_is_observed_without_inventing_correction_work(monkeypatch, order):
    network, loader, pdap = _case(monkeypatch, order=order, accepted=(False,))
    history = training.run_training(pdap, num_iterations=3)

    assert history.run["final_neurons"] == 0
    assert len(history.rows) == 1
    assert [row["rel_h1_train"] for row in history.rows] == [1.0]
    assert history.run["total_insertion_searches"] == 1
    assert history.run["total_ssn_refinements"] == 0
    assert history.run["total_accepted_ssn_refinements"] == 0
    assert history.diagnostics[0].get("ssn_refinement_accepted") is None
    assert history.stop_reason == "no_candidate"


def test_failed_legacy_initialization_keeps_existing_model_and_reports_its_size(monkeypatch):
    network, loader, pdap = _case(monkeypatch, order="correction_first", accepted=(False,))
    network.set_atoms(
        torch.tensor([[2.]], dtype=torch.float64),
        torch.tensor([0.], dtype=torch.float64),
        torch.tensor([0.5], dtype=torch.float64),
    )
    history = training.run_training(pdap, num_iterations=3)

    assert history.run["final_neurons"] == history.rows[history.best_iteration]["neurons"] == network.n_neurons == 1
    assert history.states[0]["inner_weight"].item() == 2.0
    assert history.rows[0]["objective_train"] == evaluate_checkpoint(network, pdap.penalty, loader)["objective_train"]
    assert history.run["total_insertion_searches"] == 1
    assert history.run["total_ssn_refinements"] == 0
    assert history.stop_reason == "no_candidate"


@pytest.mark.parametrize("order,expected_width", [("correction_first", 1), ("insertion_first", 2)])
def test_first_search_replaces_or_extends_existing_support(monkeypatch, order, expected_width):
    network, _, pdap = _case(monkeypatch, order=order)
    network.set_atoms(torch.tensor([[2.]], dtype=torch.float64), torch.zeros(1, dtype=torch.float64),
                      torch.ones(1, dtype=torch.float64))

    history = training.run_training(pdap, num_iterations=1)

    assert history.run["total_insertion_searches"] == history.run["total_ssn_refinements"] == 1
    assert history.rows[0]["neurons"] == network.n_neurons == expected_width


@pytest.mark.parametrize("order", ["insertion_first", "correction_first"])
def test_zero_budget_records_existing_state_without_a_search(monkeypatch, order):
    network, loader, pdap = _case(monkeypatch, order=order)
    network.set_atoms(
        torch.tensor([[2.]], dtype=torch.float64),
        torch.tensor([0.], dtype=torch.float64),
        torch.tensor([0.5], dtype=torch.float64),
    )
    history = training.run_training(pdap, num_iterations=0)

    assert len(history.rows) == 1
    assert history.rows[0]["objective_train"] == evaluate_checkpoint(network, pdap.penalty, loader)["objective_train"]
    assert history.run["total_insertion_searches"] == 0
    assert history.run["total_ssn_refinements"] == 0
    assert history.stop_reason == "iteration_budget"
    assert [d.get("cap_of_theorem_applied") for d in history.diagnostics] == [None]
    assert history.states[0]["inner_weight"].item() == 2.0


def test_history_stores_supplied_values_without_prediction_and_copies_diagnostics(monkeypatch):
    network, loader, pdap = _case(monkeypatch)
    values = evaluate_checkpoint(network, pdap.penalty, loader)
    diagnostics = {"cap_of_theorem_applied": 1.0, "ssn_refinement_accepted": False}

    def unexpected_prediction(*args, **kwargs):
        pytest.fail("History.record must consume already evaluated metrics")

    monkeypatch.setattr(network, "forward", unexpected_prediction)
    history = History()
    history.record(network, values, diagnostics)
    diagnostics["cap_of_theorem_applied"] = 0.0
    values["objective_train"] = 99.0

    assert history.rows[0]["objective_train"] != 99.0
    assert [d.get("cap_of_theorem_applied") for d in history.diagnostics] == [1.0]
    assert history.diagnostics[0]["cap_of_theorem_applied"] == 1.0
