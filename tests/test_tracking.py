import hashlib
import importlib.util
import json
import logging
import subprocess
from contextlib import contextmanager
from pathlib import Path

import mlflow
import numpy as np
import pytest
import structlog
import torch
from omegaconf import OmegaConf

from benchmarks.region_eval import distance_binned_error, region_metrics, region_split_errors
from experiments.config import ExperimentConfig
from experiments.metrics import CATALOG, TRACE_PREFIX
from experiments.results import load_mlflow_run
from experiments.tracking import git_tags, log_fit
from pdap import History
from pdap.data import ValueSampleNormalizer
from pdap.eval import relative_errors
from pdap.models import SparseNetwork

REPO_ROOT = Path(__file__).resolve().parents[1]
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def load_train_module():
    path = REPO_ROOT / "scripts" / "train.py"
    spec = importlib.util.spec_from_file_location("train_script", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_run_name_uses_experiment_data_date_and_suffix():
    train = load_train_module()
    cfg = OmegaConf.create({
        "name": "Region Split Pendulum",
        "data": {"path": "fallback_dataset.npz"},
    })
    hydra_cfg = OmegaConf.create({
        "runtime": {"choices": {"data": "pendulum"}},
    })

    run_name = train.run_name_from_config(cfg, hydra_cfg=hydra_cfg, today="20260611", suffix="a3f9")

    assert run_name == "regionsplitpendulum_pendulum_20260611_a3f9"


def test_git_tags_name_the_checked_out_commit_and_uncommitted_changes(tmp_path):
    def git(*args):
        return subprocess.run(["git", "-C", str(tmp_path), *args], check=True,
                              capture_output=True, text=True).stdout.strip()

    assert git_tags(tmp_path) == {}
    git("init", "-q")
    (tmp_path / "tracked.txt").write_text("a")
    git("add", "tracked.txt")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    (tmp_path / "untracked.txt").write_text("ignored by the dirty check")
    assert git_tags(tmp_path) == {
        "mlflow.source.git.commit": git("rev-parse", "HEAD"), "git_dirty": "false"}

    (tmp_path / "tracked.txt").write_text("b")
    assert git_tags(tmp_path)["git_dirty"] == "true"


def test_held_out_target_cannot_change_training_tensors_or_saved_scales(tmp_path, monkeypatch, tracking_store):
    runner = load_train_module()
    cfg = OmegaConf.structured(ExperimentConfig())
    cfg.env.seed = 7
    cfg.data.train_fraction = 0.8
    cfg.data.normalize = True
    cfg.training.loop_order = "insertion_first"
    cfg.training.num_iterations = 0
    hydra_cfg = OmegaConf.create({"runtime": {"output_dir": str(tmp_path)}})
    train_tensors = []
    saved_scales = []
    fit = runner.fit

    def observe_fit(x, v, dv, **kwargs):
        train_tensors.append((x, v, dv))
        return fit(x, v, dv, **kwargs)

    monkeypatch.setattr(runner, "fit", observe_fit)
    x = np.arange(1., 6.).reshape(-1, 1)
    for held_out_target in (25., 2500.):
        v = x ** 2
        v[-1] = held_out_target  # Seed 7 holds out the fifth row.
        path = tmp_path / f"samples_{held_out_target}.npz"
        np.savez(path, x=x, v=v, dv=2 * x)
        cfg.data.path = str(path)
        run_id = runner._tracked_experiment(cfg, hydra_cfg, path.stem)
        artifact = tracking_store.download_artifacts(run_id, "normalization.json", str(tmp_path))
        saved_scales.append(json.loads(Path(artifact).read_text()))

    for before, after in zip(*train_tensors, strict=True):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
    assert saved_scales == [{"x_scale": [4.], "v_scale": 16.}] * 2


@pytest.mark.parametrize("normalize,device", [
    (True, "cpu"), (False, "cpu"), pytest.param(True, "cuda", marks=CUDA),
])
def test_training_records_its_fit_in_mlflow_and_reloads_it(
    tmp_path, monkeypatch, caplog, capsys, tracking_store, normalize, device,
):
    train = load_train_module()
    arrays = {
        "x": np.array([[2.0, -4.0], [1.0, 3.0], [-1.0, 2.0], [0.0, 1.0]]),
        "v": np.array([[8.0], [4.0], [2.0], [1.0]]),
        "dv": np.array([[3.0, 5.0], [2.0, 1.0], [1.0, 1.0], [0.0, 1.0]]),
    }
    dataset = tmp_path / "samples.npz"
    np.savez(dataset, **arrays)
    run_dir = tmp_path / "run"
    hydra_cfg = OmegaConf.create({"runtime": {"output_dir": str(run_dir)}})
    monkeypatch.setattr(train.HydraConfig, "get", lambda: hydra_cfg)
    cfg = OmegaConf.structured(ExperimentConfig())
    cfg.data.path = str(dataset)
    cfg.data.normalize = normalize
    cfg.model.activation = "softplus"
    cfg.model.power = "${model.loss_weights.0}"
    cfg.model.moment_order = 2.01
    cfg.training.loop_order = "insertion_first"
    cfg.training.insert_mode = "sequential"
    cfg.training.num_iterations = 1
    cfg.training.num_of_initial_pts = 5
    cfg.training.lbfgs_steps = 8
    cfg.training.fit_outer_iterations = 2
    cfg.env.seed = 3
    cfg.env.verbose = False
    cfg.env.device = device

    calls = []
    fit = train.fit

    def record_fit(*args, **kwargs):
        calls.append((args, kwargs))
        network, history = fit(*args, **kwargs)
        assert network.inner_weight.device.type == device
        return network, history

    monkeypatch.setattr(train, "fit", record_fit)
    capsys.readouterr()  # Discard the store's own setup messages.
    with _isolated_logging(), structlog.contextvars.bound_contextvars(
        run_name="caller", experiment="outer", seed=-1,
    ):
        context = structlog.contextvars.get_contextvars()
        train.main.__wrapped__(cfg)
        assert structlog.contextvars.get_contextvars() == context
    [(inputs, kwargs)] = calls
    assert tuple(t.shape for t in inputs) == ((3, 2), (3, 1), (3, 2))
    assert tuple(t.shape for t in kwargs["validation_data"]) == ((1, 2), (1, 1), (1, 2))
    assert kwargs["options"].num_of_initial_pts == 5
    assert kwargs["num_iterations"] == 1
    assert kwargs["device"] == cfg.env.device
    assert kwargs["activation"] == "softplus"
    assert kwargs["power"] == 1.0
    assert "kind" not in kwargs
    assert capsys.readouterr().err == ""
    logging.getLogger(__name__).warning("pytest capture restored after training")
    assert "pytest capture restored after training" in caplog.text

    [run] = tracking_store.search_runs([tracking_store.get_experiment_by_name("run").experiment_id])
    assert run.info.status == "FINISHED"
    assert run.data.params["data.normalize"] == str(normalize)
    assert run.data.params["env.device"] == cfg.env.device
    records = [json.loads(line) for line in (run_dir / "run.jsonl").read_text().splitlines()]
    [loaded] = [row for row in records if row["event"] == "data_loaded"]
    assert loaded["input_dim"] == arrays["x"].shape[1]
    assert run.data.tags["data_sha256"] == hashlib.sha256(dataset.read_bytes()).hexdigest()
    assert "metric_coordinates" not in run.data.tags
    assert {key.removeprefix(TRACE_PREFIX) for key in run.data.metrics} <= set(CATALOG)
    assert run.data.tags["stop_reason"] == "iteration_budget"
    assert run.data.tags["mlflow.source.git.commit"] == subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True).stdout.strip()
    assert run.data.tags["git_dirty"] in ("true", "false")
    assert run.data.tags["hydra.output_dir"] == str(run_dir)
    artifacts = {item.path for item in tracking_store.list_artifacts(run.info.run_id)}
    assert artifacts == {"config.json", "history.pt"} | ({"normalization.json"} if normalize else set())
    assert not list(run_dir.glob("*.json")) and not list(run_dir.glob("*.p*"))

    history = History.from_dict(torch.load(
        tracking_store.download_artifacts(run.info.run_id, "history.pt", str(tmp_path)), weights_only=True))
    network = history.restore(SparseNetwork(2, activation="softplus"))
    # Seed 3 puts rows 2, 3, 1 in training and holds out row 0.
    x, v, dv = (torch.from_numpy(arrays[key][:1]) for key in ("x", "v", "dv"))
    saved = load_mlflow_run(run.info.run_id)
    if normalize:
        restored = ValueSampleNormalizer(torch.tensor([1., 3.], dtype=torch.float64), 4.)
        torch.testing.assert_close(saved.normalizer.x_scale, restored.x_scale)
        assert saved.normalizer.v_scale == restored.v_scale
        x = x / restored.x_scale
    else:
        assert saved.normalizer is None
    torch.testing.assert_close(kwargs["validation_data"][0], x)
    vp, dvp = network(x)
    assert torch.count_nonzero(vp)
    if normalize:
        vp, dvp = restored.denormalize_tensors(vp, dvp)
    expected = relative_errors(vp, dvp, v, dv)
    assert {kind: run.data.metrics[f"rel_{kind}_val"] for kind in expected} == pytest.approx(expected)
    assert saved.history.rows[saved.iteration]["rel_h1_val"] == run.data.metrics["rel_h1_val"]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
@pytest.mark.parametrize("normalize", [True, False])
def test_region_reporting_scores_original_value_units(normalize, device):
    arrays = {
        "x": np.array([[2.0, -4.0], [1.0, 3.0], [-1.0, 2.0], [0.0, 1.0]]),
        "v": np.array([[8.0], [4.0], [2.0], [1.0]]),
        "dv": np.array([[3.0, 5.0], [2.0, 1.0], [1.0, 1.0], [0.0, 1.0]]),
    }
    samples = tuple(torch.from_numpy(arrays[key]) for key in ("x", "v", "dv"))
    distance = np.array([0.0, 0.2, 0.31, 0.43])
    network = SparseNetwork(2)
    network.set_atoms(
        torch.tensor([[0.5, -0.2]], dtype=torch.float64),
        torch.tensor([1.0], dtype=torch.float64),
        torch.tensor([0.7], dtype=torch.float64),
    )
    normalizer = ValueSampleNormalizer.fit(samples) if normalize else None
    data = normalizer.normalize(samples) if normalizer is not None else samples

    vp, dvp = network(data[0])
    if normalizer is not None:
        # Independent chain-rule calculation, not the reporting implementation.
        vp = vp * normalizer.v_scale
        dvp = dvp * (normalizer.v_scale / normalizer.x_scale)
    target = samples[1:]
    expected = region_split_errors(vp, dvp, *target, torch.from_numpy(distance <= 0.2))
    expected.update(distance_binned_error(vp, dvp, *target, torch.from_numpy(distance)))
    got = region_metrics(
        network.to(device), normalizer, {**arrays, "distance": distance},
        tube_radius=0.2, samples=samples, distance=distance,
    )
    assert got == pytest.approx(expected, nan_ok=True)


def test_distance_profile_requires_one_distance_per_original_sample():
    pool = {"x": np.ones((2, 1)), "v": np.ones(2), "dv": np.ones((2, 1)), "distance": np.zeros(2)}
    field = torch.ones((2, 1), dtype=torch.float64)
    for samples, message in ((None, "original samples"), ((field, field, field), "not aligned")):
        with pytest.raises(ValueError, match=message):
            region_metrics(SparseNetwork(1), None, pool, tube_radius=0.2,
                           samples=samples, distance=np.zeros(1))


@pytest.mark.parametrize("empty_region,distance", [("switching", 1.0), ("rest", 0.0)])
def test_empty_region_logs_null_without_changing_saved_metrics(
    tmp_path, monkeypatch, tracking_store, empty_region, distance,
):
    train = load_train_module()
    run_dir = tmp_path / "run"
    hydra_cfg = OmegaConf.create({"runtime": {"output_dir": str(run_dir)}})
    monkeypatch.setattr(train.HydraConfig, "get", lambda: hydra_cfg)
    dataset = tmp_path / "samples.npz"
    x = np.arange(1.0, 5.0).reshape(-1, 1)
    np.savez(dataset, x=x, v=x**2, dv=2*x, distance=np.full(len(x), distance))
    monkeypatch.setattr(train, "DATA_DIR", tmp_path)
    cfg = OmegaConf.structured(ExperimentConfig())
    cfg.data.path = dataset.name
    cfg.training.loop_order = "insertion_first"
    cfg.training.num_iterations = 0
    cfg.env.verbose = False
    cfg.eval.kind = "region_split"
    cfg.eval.eval_pool = cfg.eval.distance_cache = dataset.name
    with _isolated_logging():
        train.main.__wrapped__(cfg)

    logs = [json.loads(line, parse_constant=lambda token: pytest.fail(f"non-JSON {token}"))
            for line in (run_dir / "run.jsonl").read_text().splitlines()]
    summary = next(event for event in logs if event["event"] == "region_summary")
    assert summary[f"count_{empty_region}"] == 0
    assert summary[f"rel_h1_{empty_region}"] is None
    run = tracking_store.get_run(logs[-1]["run_id"])
    assert np.isnan(run.data.metrics[f"rel_h1_{empty_region}"])
    assert {key.removeprefix(TRACE_PREFIX) for key in run.data.metrics} <= set(CATALOG)


def test_fit_records_selected_values_for_ranking_and_every_checkpoint_as_a_trace(tracking_store):
    rows = [{"objective_train": objective, "rel_h1_val": error, "neurons": neurons}
            for objective, error, neurons in ((3.0, 0.5, 1), (1.0, 0.2, 2), (2.0, 0.1, 3))]
    experiment = tracking_store.get_experiment_by_name("run").experiment_id
    with mlflow.start_run(experiment_id=experiment) as active:
        log_fit(History(rows=rows, diagnostics=[{}] * 3), normalizer=None)

    run = tracking_store.get_run(active.info.run_id)
    assert (run.data.metrics["rel_h1_val"], run.data.metrics["best_iteration"]) == (0.2, 1)
    for key in rows[0]:
        trace = tracking_store.get_metric_history(run.info.run_id, TRACE_PREFIX + key)
        assert sorted((point.step, point.value) for point in trace) == [
            (step, row[key]) for step, row in enumerate(rows)]
    assert {key.removeprefix(TRACE_PREFIX) for key in run.data.metrics} <= set(CATALOG)


def test_metrics_outside_the_catalog_are_refused_before_logging():
    history = History(rows=[{"objective_train": 0.0, "unlisted_error": 1.0}], diagnostics=[{}])
    with pytest.raises(ValueError, match="unlisted_error"):
        log_fit(history, normalizer=None)


def test_failed_training_is_recorded_as_a_failed_run_with_its_config(
    tmp_path, monkeypatch, tracking_store,
):
    train = load_train_module()
    hydra_cfg = OmegaConf.create({"runtime": {"output_dir": str(tmp_path)}})
    monkeypatch.setattr(train.HydraConfig, "get", lambda: hydra_cfg)
    cfg = OmegaConf.structured(ExperimentConfig())
    cfg.data.path = str(tmp_path / "missing.npz")
    cfg.env.verbose = False

    with _isolated_logging(), structlog.contextvars.bound_contextvars(
        run_name="caller", experiment="outer", seed=-1,
    ):
        context = structlog.contextvars.get_contextvars()
        with pytest.raises(FileNotFoundError):
            train.main.__wrapped__(cfg)
        assert structlog.contextvars.get_contextvars() == context

    assert (tmp_path / "run.jsonl").exists()
    [run] = tracking_store.search_runs([tracking_store.get_experiment_by_name("run").experiment_id])
    assert run.info.status == "FAILED"
    assert run.data.params["data.path"] == cfg.data.path
    assert {item.path for item in tracking_store.list_artifacts(run.info.run_id)} == {"config.json"}


def test_training_refuses_to_start_without_a_tracking_store(tmp_path, monkeypatch):
    train = load_train_module()
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    hydra_cfg = OmegaConf.create({"runtime": {"output_dir": str(tmp_path)}})
    monkeypatch.setattr(train.HydraConfig, "get", lambda: hydra_cfg)
    cfg = OmegaConf.structured(ExperimentConfig())
    cfg.env.verbose = False

    def premature_start(*args, **kwargs):
        pytest.fail("training started without a tracking store")

    monkeypatch.setattr(train.mlflow, "start_run", premature_start)
    with _isolated_logging(), pytest.raises(RuntimeError, match="MLFLOW_TRACKING_URI is unset"):
        train.main.__wrapped__(cfg)


@pytest.mark.parametrize("settings,message", [
    ({"kind": "other"}, "signed"),
    ({"activation": "unknown"}, "unknown activation"),
    ({"power": 4.}, "supports activation powers 1, 2, 3"),
])
def test_invalid_model_settings_are_preserved_in_failed_run(
    tmp_path, monkeypatch, tracking_store, settings, message,
):
    train = load_train_module()
    hydra_cfg = OmegaConf.create({"runtime": {"output_dir": str(tmp_path)}})
    monkeypatch.setattr(train.HydraConfig, "get", lambda: hydra_cfg)
    dataset = tmp_path / "samples.npz"
    np.savez(dataset, x=np.ones((2, 2)), v=np.ones((2, 1)), dv=np.ones((2, 2)))
    cfg = OmegaConf.structured(ExperimentConfig())
    cfg.data.path = str(dataset)
    cfg.env.verbose = False
    cfg.model.update(settings)
    raw_model = OmegaConf.to_container(cfg.model, resolve=True)

    with _isolated_logging(), pytest.raises(ValueError, match=message):
        train.main.__wrapped__(cfg)

    assert OmegaConf.to_container(cfg.model, resolve=True) == raw_model
    experiment = tracking_store.get_experiment_by_name("run")
    [run] = tracking_store.search_runs([experiment.experiment_id])
    assert run.info.status == "FAILED"
    for name in settings:
        assert run.data.params[f"model.{name}"] == str(raw_model[name])


@contextmanager
def _isolated_logging():
    """Detach pytest's handlers while the runner owns the process-wide setup."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    logger_class = logging.getLoggerClass()
    configured, config = structlog.is_configured(), structlog.get_config()
    context = structlog.contextvars.get_contextvars()
    root.handlers.clear()
    try:
        yield
    finally:
        for handler in root.handlers[:]:
            root.removeHandler(handler)
            handler.close()
        for handler in handlers:
            root.addHandler(handler)
        root.setLevel(level)
        logging.setLoggerClass(logger_class)
        structlog.reset_defaults()
        if configured:
            structlog.configure(**config)
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(**context)


def test_run_lands_in_its_experiment_when_parallel_jobs_race_to_create_it(
    tmp_path, monkeypatch, tracking_store,
):
    """MLflow's set_experiment returns, without activating, an experiment that
    another process created first; the run must still land in that experiment."""
    train = load_train_module()
    stale = tracking_store.create_experiment("stale", artifact_location=(tmp_path / "s").as_uri())
    target = tracking_store.create_experiment("target", artifact_location=(tmp_path / "t").as_uri())
    monkeypatch.setattr(mlflow.tracking.fluent, "_active_experiment_id", stale)
    monkeypatch.setattr(train.mlflow, "set_experiment", tracking_store.get_experiment_by_name)
    monkeypatch.setattr(train, "_run_experiment", lambda cfg: None)
    hydra_cfg = OmegaConf.create({"runtime": {"output_dir": str(tmp_path)}})

    run_id = train._tracked_experiment(OmegaConf.create({"name": "target"}), hydra_cfg, "race")

    assert tracking_store.get_run(run_id).info.experiment_id == target
