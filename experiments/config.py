"""Hydra configuration for runs on the control benchmarks."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from pdap.models import (
    DEFAULT_ACTIVATION,
    DEFAULT_ALPHA,
    DEFAULT_GAMMA,
    DEFAULT_INSERTION,
    DEFAULT_LOSS_WEIGHTS,
    DEFAULT_POWER,
)
from pdap.solver import SolverOptions
from pdap.training import DEFAULT_DISPLAY_EVERY, DEFAULT_NUM_ITERATIONS


@dataclass
class ModelConfig:
    """Named fit arguments stored in Hydra presets and MLflow run records."""

    kind: str = "signed"
    insertion: str = DEFAULT_INSERTION
    activation: str = DEFAULT_ACTIVATION
    power: float = DEFAULT_POWER
    loss_weights: tuple[float, float] = DEFAULT_LOSS_WEIGHTS
    alpha: float = DEFAULT_ALPHA
    gamma: float = DEFAULT_GAMMA
    moment_order: float | None = None


def model_arguments(record: ModelConfig | Mapping[str, Any]) -> dict[str, Any]:
    """Extract fit arguments from the experiment's named model record."""
    arguments = asdict(record) if isinstance(record, ModelConfig) else dict(record)
    kind = arguments.pop("kind", "signed")
    if kind != "signed":
        raise ValueError(f"expected model.kind='signed', got {kind!r}")
    return arguments


@dataclass
class TrainingConfig(SolverOptions):
    """Solver settings and run budget recorded under the training key."""

    num_iterations: int = DEFAULT_NUM_ITERATIONS
    display_every: int = DEFAULT_DISPLAY_EVERY


@dataclass
class DataConfig:
    """The data source: a key-based ``.npy`` or ``.npz`` with ``x``, ``v``, ``dv``.

    The experiment runner resolves relative paths under ``rawdata/data``.
    Absolute paths select datasets elsewhere.
    ``train_fraction`` is the train/validation split applied in
    ``pdap.data.split_value_samples``.
    ``normalize`` applies max-abs scaling (with chain-rule gradient transform);
    data loading / normalization / splitting happen in the run script (see
    ``scripts/train.py``), not the trainer.
    """

    path: str = "VDP_20260924_62305c7ac2534952a7c85d6c4656a491/VDP_pmp_grid_30x30_20260924.npz"
    train_fraction: float = 0.9
    normalize: bool = True


@dataclass
class EvalConfig:
    """Post-fit evaluation: which metrics to compute on the fitted model.

    ``kind="global"`` (the default) reproduces today's behavior — only the
    global History summary.  ``kind="region_split"`` additionally reports
    errors split into the **switching tube** — the fixed-radius tubular
    neighborhood {distance to the ±2π-tiled switching curve ≤ ``tube_radius``}
    — and the **rest**, scored on the dense **region-eval pool** (``eval_pool``:
    the certified two-sided point set with the training rows excluded, built by
    ``scripts/investigation/build_region_eval_pool.py``). A fixed radius on an
    out-of-sample pool replaces the earlier percentile band over the emitted
    samples: the percentile region was endogenous to the sampling design (adding
    switching-band samples shrank it) and was evaluated mostly on seen data.

    ``distance_cache`` (per-sample distance aligned to the *dataset*, from
    ``scripts/investigation/precompute_region_distances.py``) remains for the
    distance-binned error profile diagnostic.
    """

    kind: str = "global"                  # "global" | "region_split"
    tube_radius: float = 0.3              # switching tube = distance <= tube_radius
    eval_pool: Optional[str] = None       # npz with x/v/dv/distance (out-of-sample pool)
    distance_cache: Optional[str] = None  # npz with per-sample distance (binned profile)


@dataclass
class EnvConfig:
    """Runtime: random seed + logging.

    Fixed (not configured): device is CPU-only (no GPU path exists) and dtype is
    float64 (hardcoded across PDAP/models/SSN). Surfacing those is future work.
    """

    seed: int = 42
    verbose: bool = True  # Readable stderr; JSONL file output is always enabled.
    log_level: str = "INFO"  # Shared threshold for both outputs.
    log_file: Optional[str] = None  # Defaults to run.jsonl in Hydra's output directory.


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    name: str = "run"
