"""Summary inference, sample thresholds, gap detection, and Newey-West testing."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from quant_core.evaluation import newey_west_tstat

from factor_evaluation.results import EvaluationSummary

STD_TOL: float = 1e-15


def _has_internal_gap(valid_mask: np.ndarray) -> bool:
    """Return True if valid observations contain any missing date between first and last valid."""
    positions = np.flatnonzero(valid_mask)
    if positions.size <= 1:
        return False
    return int(positions[-1] - positions[0] + 1) != int(positions.size)


def _newey_west_variance(values: np.ndarray, nw_lags: int) -> float:
    """Compute Bartlett-weighted HAC variance with common 1/n denominator."""
    n = values.size
    mean_val = float(np.mean(values))
    u = values - mean_val
    var_hat = float(np.dot(u, u) / n)
    for lag in range(1, nw_lags + 1):
        cov_lag = float(np.dot(u[lag:], u[:-lag]) / n)
        weight = 1.0 - lag / (nw_lags + 1)
        var_hat += 2.0 * weight * cov_lag
    return var_hat


def summarize_evaluation(
    ic_values: np.ndarray,
    spread_values: np.ndarray,
    *,
    min_dates: int,
    nw_lags: int,
) -> EvaluationSummary:
    """Aggregate daily IC and spread series into an immutable ``EvaluationSummary``."""
    n_dates = int(ic_values.size)
    ic_valid_mask = ~np.isnan(ic_values)
    spread_valid_mask = ~np.isnan(spread_values)

    valid_ic = ic_values[ic_valid_mask]
    valid_spread = spread_values[spread_valid_mask]
    n_ic = int(valid_ic.size)
    n_spread = int(valid_spread.size)

    # 1. Descriptive IC statistics
    ic_mean = math.nan
    ic_std = math.nan
    ic_positive_ratio = math.nan
    ic_reason: str | None = None

    if n_ic < min_dates:
        ic_reason = "TOO_FEW_DATES"
    else:
        ic_mean = float(np.mean(valid_ic))
        ic_std = float(np.std(valid_ic, ddof=1))
        ic_positive_ratio = float(np.mean(valid_ic > 0.0))
        if not (
            math.isfinite(ic_mean)
            and math.isfinite(ic_std)
            and math.isfinite(ic_positive_ratio)
        ):
            raise FloatingPointError("Non-finite IC summary statistic.")

    # 2. ICIR: TOO_FEW_DATES -> ZERO_IC_STD
    ic_ir = math.nan
    ir_reason: str | None = None
    if n_ic < min_dates:
        ir_reason = "TOO_FEW_DATES"
    elif ic_std < STD_TOL:
        ir_reason = "ZERO_IC_STD"
    else:
        ic_ir = ic_mean / ic_std
        if not math.isfinite(ic_ir):
            raise FloatingPointError("Non-finite ICIR.")

    # 3. Newey-West: TOO_FEW_DATES -> ZERO_IC_STD -> IC_GAP -> LAGS_TOO_LONG -> INVALID_VARIANCE
    nw_t = math.nan
    nw_p = math.nan
    nw_reason: str | None = None
    if n_ic < min_dates:
        nw_reason = "TOO_FEW_DATES"
    elif ic_std < STD_TOL:
        nw_reason = "ZERO_IC_STD"
    elif _has_internal_gap(ic_valid_mask):
        nw_reason = "IC_GAP"
    elif n_ic <= nw_lags + 1:
        nw_reason = "LAGS_TOO_LONG"
    else:
        var_hat = _newey_west_variance(valid_ic, nw_lags)
        if not math.isfinite(var_hat) or var_hat <= 0.0:
            nw_reason = "INVALID_VARIANCE"
        else:
            se = math.sqrt(var_hat / n_ic)
            if not math.isfinite(se) or se <= 0.0:
                nw_reason = "INVALID_VARIANCE"
            else:
                t_val, p_val = newey_west_tstat(
                    pd.Series(valid_ic, dtype="float64"),
                    maxlags=nw_lags,
                )
                nw_t = float(t_val)
                nw_p = float(p_val)
                if not (math.isfinite(nw_t) and math.isfinite(nw_p)):
                    raise FloatingPointError("Non-finite Newey-West test statistic or p-value.")

    # 4. Spread summary
    spread_mean = math.nan
    spread_reason: str | None = None
    if n_spread < min_dates:
        spread_reason = "TOO_FEW_DATES"
    else:
        spread_mean = float(np.mean(valid_spread))
        if not math.isfinite(spread_mean):
            raise FloatingPointError("Non-finite spread_mean.")

    return EvaluationSummary(
        n_dates=n_dates,
        n_ic=n_ic,
        n_spread=n_spread,
        ic_mean=ic_mean,
        ic_std=ic_std,
        ic_ir=ic_ir,
        ic_positive_ratio=ic_positive_ratio,
        nw_t=nw_t,
        nw_p=nw_p,
        spread_mean=spread_mean,
        ic_reason=ic_reason,
        ir_reason=ir_reason,
        nw_reason=nw_reason,
        spread_reason=spread_reason,
    )
