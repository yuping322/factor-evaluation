"""Compatibility facade for anti-overfitting audits and deprecated allocation helper.

All anti-overfitting routines now live in ``factor_evaluation.overfit``.
``shrunk_ir_weights`` is deprecated and moved to
``alpha_governor.allocator.weights.shrunk_ir_weights``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from factor_evaluation._validate import (
    validate_and_sort_time_series,
    validate_float,
    validate_int,
    validate_unique_axes,
)
from factor_evaluation.overfit import (
    BootstrapStressResult,
    DeflatedSharpeResult,
    ParameterPlateauResult,
    PBOResult,
    PlaceboTestResult,
    block_bootstrap_stress,
    deflated_sharpe_ratio,
    parameter_plateau_check,
    placebo_test,
    probability_of_backtest_overfitting,
)


def shrunk_ir_weights(
    ic_frame: pd.DataFrame,
    *,
    expanding_weight: float = 0.75,
    rolling_window: int = 12,
    min_periods: int = 6,
    ema_alpha: float = 0.25,
    max_weight: float = 0.35,
    min_weight: float = 0.05,
    lag: int = 1,
) -> pd.DataFrame:
    """Compute strictly causal slow Empirical-Bayes shrunk-IR sleeve weights.

    .. deprecated:: 1.1.0
        Moved to ``alpha_governor.allocator.weights.shrunk_ir_weights``.
    """
    warnings.warn(
        "factor_evaluation.governance.shrunk_ir_weights is deprecated and will be "
        "removed in a future release; use alpha_governor.allocator.weights.shrunk_ir_weights.",
        DeprecationWarning,
        stacklevel=2,
    )
    if not isinstance(ic_frame, pd.DataFrame) or ic_frame.empty:
        raise ValueError("ic_frame must be a non-empty DataFrame")
    validate_unique_axes(ic_frame, "ic_frame")
    lag = validate_int(lag, "lag", min_value=0)
    if lag < 1:
        raise ValueError(f"lag must be >= 1 to guarantee causality, got {lag}")
    expanding_weight = validate_float(
        expanding_weight, "expanding_weight", min_value=0.0, max_inclusive=1.0
    )
    ema_alpha = validate_float(ema_alpha, "ema_alpha", min_exclusive=0.0, max_inclusive=1.0)
    rolling_window = validate_int(rolling_window, "rolling_window", min_value=2)
    min_periods = validate_int(min_periods, "min_periods", min_value=2)

    n_cols = ic_frame.shape[1]
    min_weight = validate_float(min_weight, "min_weight", min_value=0.0, max_inclusive=1.0)
    max_weight = validate_float(max_weight, "max_weight", min_exclusive=0.0, max_inclusive=1.0)
    if min_weight > max_weight:
        raise ValueError("Invalid min_weight / max_weight bounds: min_weight > max_weight")
    if min_weight * n_cols > 1.0 + 1e-9:
        raise ValueError(f"min_weight ({min_weight}) * n_cols ({n_cols}) exceeds 1.0")
    if max_weight * n_cols < 1.0 - 1e-9:
        raise ValueError(f"max_weight ({max_weight}) * n_cols ({n_cols}) is below 1.0")

    ic_sorted = validate_and_sort_time_series(ic_frame, "ic_frame")
    vals = ic_sorted.to_numpy(dtype=np.float64, copy=False)
    n_rows = vals.shape[0]
    w_out = np.empty((n_rows, n_cols), dtype=np.float64)
    prev_w = np.full(n_cols, 1.0 / float(n_cols), dtype=np.float64)

    for t in range(n_rows):
        end = t - lag + 1
        if end < min_periods:
            w_out[t] = prev_w
            continue

        hist = vals[:end]
        raw_ir = np.zeros(n_cols, dtype=np.float64)
        for j in range(n_cols):
            col_h = hist[:, j]
            col_h = col_h[np.isfinite(col_h)]
            if col_h.size < min_periods:
                raw_ir[j] = 0.0
                continue
            sd_exp = float(col_h.std(ddof=1))
            ir_exp = float(col_h.mean()) / (sd_exp + 1e-8)
            sub_r = col_h[-rolling_window:] if col_h.size >= rolling_window else col_h
            if sub_r.size >= min(4, min_periods):
                sd_r = float(sub_r.std(ddof=1))
                ir_rol = float(sub_r.mean()) / (sd_r + 1e-8)
            else:
                ir_rol = ir_exp
            shrunk = expanding_weight * ir_exp + (1.0 - expanding_weight) * ir_rol
            raw_ir[j] = max(shrunk, 0.0)

        ir_sum = float(raw_ir.sum())
        if ir_sum <= 1e-12:
            target = np.full(n_cols, 1.0 / float(n_cols), dtype=np.float64)
        else:
            target = raw_ir / ir_sum

        lo_tau = float(np.min(target)) - max_weight
        hi_tau = float(np.max(target)) - min_weight
        for _ in range(64):
            mid_tau = 0.5 * (lo_tau + hi_tau)
            if float(np.clip(target - mid_tau, min_weight, max_weight).sum()) > 1.0:
                lo_tau = mid_tau
            else:
                hi_tau = mid_tau
        target = np.clip(target - 0.5 * (lo_tau + hi_tau), min_weight, max_weight)

        cur_w = (1.0 - ema_alpha) * prev_w + ema_alpha * target
        cur_w = cur_w / float(cur_w.sum())
        w_out[t] = cur_w
        prev_w = cur_w

    return pd.DataFrame(w_out, index=ic_sorted.index, columns=ic_sorted.columns)


__all__ = [
    "BootstrapStressResult",
    "DeflatedSharpeResult",
    "PBOResult",
    "ParameterPlateauResult",
    "PlaceboTestResult",
    "block_bootstrap_stress",
    "deflated_sharpe_ratio",
    "parameter_plateau_check",
    "placebo_test",
    "probability_of_backtest_overfitting",
    "shrunk_ir_weights",
]
