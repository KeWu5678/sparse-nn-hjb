"""Evaluate pendulum fits by distance from the swing-up switching set."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
import torch

from pdap.eval import physical_prediction, relative_errors

if TYPE_CHECKING:
    from pdap.data import TensorSamples, ValueSampleNormalizer
    from pdap.models import SparseNetwork

DISTANCE_BINS = 30


@torch.no_grad()
def region_metrics(
    network: SparseNetwork, normalizer: ValueSampleNormalizer | None,
    pool: Mapping[str, np.ndarray], *, tube_radius: float,
    samples: TensorSamples | None = None, distance: np.ndarray | None = None,
) -> dict[str, float]:
    """Switching-tube and rest errors on the pool, and the distance-binned profile.

    ``pool`` holds the region-evaluation pool's physical ``x``, ``v``, ``dv``
    and ``distance`` to the switching set; the tube is ``distance <= tube_radius``.
    The pool excludes the training rows, so these errors are out of sample.
    The profile is scored on the physical training dataset ``samples``, whose
    row-aligned ``distance`` comes from the dataset's distance cache.
    """
    v_pred, dv_pred = physical_prediction(network, pool["x"], normalizer)
    values = region_split_errors(
        v_pred, dv_pred,
        torch.as_tensor(pool["v"], dtype=v_pred.dtype, device=v_pred.device).reshape(-1, 1),
        torch.as_tensor(pool["dv"], dtype=dv_pred.dtype, device=dv_pred.device),
        torch.as_tensor(pool["distance"] <= tube_radius, device=v_pred.device),
    )
    if distance is not None:
        if samples is None:
            raise ValueError("the distance cache requires the original samples")
        x, v, dv = samples
        if len(distance) != len(x):
            raise ValueError("the distance cache is not aligned to the dataset")
        v_pred, dv_pred = physical_prediction(network, x, normalizer)
        values.update(distance_binned_error(
            v_pred, dv_pred, v.to(v_pred), dv.to(dv_pred),
            torch.as_tensor(distance, dtype=v_pred.dtype, device=v_pred.device),
        ))
    return values


@torch.no_grad()
def region_split_errors(
    v_pred: torch.Tensor,
    dv_pred: torch.Tensor,
    v_true: torch.Tensor,
    dv_true: torch.Tensor,
    switching_mask: torch.Tensor,
) -> dict[str, float]:
    """Errors split by a switching-tube / rest boolean mask.

    ``switching_mask`` is a length-``N`` boolean tensor over the same samples as
    the predictions: ``True`` = inside the switching tube, ``False`` = rest.

    The region-evaluation pool and tube radius are configured in
    ``experiments/conf/eval/region_split.yaml``. There are two error measures.

      * ``rel_{l2,grad,h1}_{switching,rest}`` — region-local *relative* errors
        (each region normalized by its own ‖true‖). Well posed when the
        switching region carries large |V| (the two-sided pool); historically
        confounded when the region held only small-|V| samples.
      * ``l1_{value,grad,h1}_{switching,rest}`` — region **mean** per-sample
        absolute (L1) error, normalized by the **global mean** ‖true‖ over *all*
        samples. L1 is the norm of choice near discontinuities (L2 worst-case
        bounds do not generalize across a shock); using the per-sample *mean*
        (not the sum) keeps the regions count-fair; the shared global denominator
        removes the per-region V→0 confound while keeping the regions on one
        comparable scale.

    Region counts are included so an empty/degenerate region is visible.
    """
    switching = switching_mask.to(torch.bool)
    rest = ~switching
    metrics: dict[str, float] = {
        "count_switching": float(int(switching.sum().item())),
        "count_rest": float(int(rest.sum().item())),
    }
    for region, sel in (("switching", switching), ("rest", rest)):
        if not bool(sel.any()):
            metrics.update({f"rel_{kind}_{region}": float("nan") for kind in ("l2", "grad", "h1")})
            metrics.update({f"l1_{kind}_{region}": float("nan") for kind in ("value", "grad", "h1")})
            continue
        errors = relative_errors(v_pred[sel], dv_pred[sel], v_true[sel], dv_true[sel])
        for kind, error in errors.items():
            metrics[f"rel_{kind}_{region}"] = error

    # Mean per-sample L1 (absolute), normalized by global mean ‖true‖ — count-fair
    # across regions and robust to V→0.
    v_err = (v_pred - v_true).abs().reshape(-1)
    g_err = (dv_pred - dv_true).norm(dim=1)
    v_den = v_true.abs().mean().clamp_min(1e-30)
    g_den = dv_true.norm(dim=1).mean().clamp_min(1e-30)
    for region, sel in (("switching", switching), ("rest", rest)):
        if not bool(sel.any()):
            continue
        nv = v_err[sel].mean()
        ng = g_err[sel].mean()
        metrics[f"l1_value_{region}"] = float((nv / v_den).item())
        metrics[f"l1_grad_{region}"] = float((ng / g_den).item())
        metrics[f"l1_h1_{region}"] = float(((nv + ng) / (v_den + g_den)).item())
    return metrics


@torch.no_grad()
def distance_binned_error(
    v_pred: torch.Tensor,
    dv_pred: torch.Tensor,
    v_true: torch.Tensor,
    dv_true: torch.Tensor,
    distance: torch.Tensor,
    n_bins: int = DISTANCE_BINS,
) -> dict[str, float]:
    """Per-sample absolute H1 error in equal-width bins of distance-to-switching-set.

    The literature-standard diagnostic for behaviour near a discontinuity (Gibbs
    error decays with distance from the kink). Bins are equal-*width* in distance
    (``n_bins`` uniform intervals spanning the dataset's distance range), so the
    x-axis is a true spatial coordinate. Sample counts per bin are therefore uneven
    — dense near the switching set, sparse in the far tail (the analysis overlays
    the counts). The reported value is the bin's mean per-sample absolute error
    ``|ΔV| + ‖Δ∇V‖`` divided by that mean over *all* samples — a scale-free ratio,
    so ``bin_ratio > 1`` means worse-than-average there, and the curve is comparable
    across models. Bins are indexed from nearest the switching set (``bin1``)
    outward; empty bins report NaN.
    """
    per_sample = (v_pred - v_true).abs().reshape(-1) + (dv_pred - dv_true).norm(dim=1)
    overall = per_sample.mean().clamp_min(1e-30)
    d = distance.reshape(-1)
    edges = torch.linspace(d.min(), d.max(), n_bins + 1, dtype=d.dtype, device=d.device)
    metrics: dict[str, float] = {}
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (d >= lo) & (d <= hi) if i == n_bins - 1 else (d >= lo) & (d < hi)
        ratio = (per_sample[in_bin].mean() / overall) if bool(in_bin.any()) else per_sample.new_tensor(float("nan"))
        metrics[f"distbin{i + 1}_ratio"] = float(ratio.item())
    return metrics
