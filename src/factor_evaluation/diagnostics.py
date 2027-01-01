"""Descriptive diagnostics for a single observed panel, independent of admission."""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any

import numpy as np
import pandas as pd

from ._validate import (
    validate_aligned_axes,
    validate_eligible_frame,
    validate_int,
    validate_non_empty_str,
    validate_numeric_frame,
    validate_wide_frame_axes,
)
from .admission import _daily_rank_ic
from .comparison import matured_labels
from .hygiene import audit_return_panel, detect_zero_inflation, diagnose_lead_lag
from .overfit import (
    _annualized_cagr_sharpe,
    _safe_std_1d,
    cross_section_shift_placebo,
    deflated_sharpe_ratio,
    parameter_plateau_check,
    probability_of_backtest_overfitting,
)
from .research import discrete_half_life, evaluate_horizons
from .slices import evaluate_slices


def _json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _period(index: pd.Index) -> dict:
    return {
        "from": index[0].date().isoformat() if len(index) else None,
        "through": index[-1].date().isoformat() if len(index) else None,
        "n_dates": len(index),
    }


def _decay(
    factor: pd.DataFrame,
    eligible: pd.DataFrame,
    daily: pd.DataFrame,
    entry_shift: int,
    min_observations: int,
    min_dates: int,
) -> dict:
    # Keep the same calendar of decisions for every lag. Lag k measures just
    # the one-day price move ending k sessions after the earliest entry.
    max_lag = 20
    index = daily.index[: -(entry_shift + max_lag)]
    x, mask = factor.loc[index], eligible.loc[index]
    counts, curve = {}, {}
    for lag in range(1, max_lag + 1):
        target = daily.shift(-(entry_shift + lag)).loc[index]
        ic = _daily_rank_ic(x, target, mask, min_cross_section=min_observations)
        counts[lag] = len(ic)
        curve[lag] = float(ic.mean()) if len(ic) >= min_dates else math.nan
    result = discrete_half_life(curve, direction=1)
    return {
        "method": "discrete_half_life",
        "return_horizon": 1,
        "period": _period(index),
        "ic_by_lag": curve,
        "n_ic_by_lag": counts,
        **asdict(result),
    }


def diagnose_candidate(
    factor: pd.DataFrame,
    execution_price: pd.DataFrame,
    eligible: pd.DataFrame,
    *,
    entry_shift: int = 1,
    horizon: int = 10,
    min_dates: int = 40,
    min_observations: int = 10,
    groups: int = 5,
    can_buy: pd.DataFrame | None = None,
    can_sell: pd.DataFrame | None = None,
    slices: dict[str, pd.DataFrame] | None = None,
) -> dict:
    """Describe an already oriented signal using only dates in the supplied window.

    Each horizon has its own last mature signal date. Missing prices stay missing.
    Lead/lag shifts refer to the end date of a one-session return, so the first
    return after entry has shift entry_shift + 1. Slice masks use full input axes.
    """
    entry_shift = validate_int(entry_shift, "entry_shift", min_value=0)
    horizon = validate_int(horizon, "horizon", min_value=1)
    min_dates = validate_int(min_dates, "min_dates", min_value=2)
    min_observations = validate_int(min_observations, "min_observations", min_value=2)
    groups = validate_int(groups, "groups", min_value=2)
    dates, _ = validate_wide_frame_axes(factor, "factor")
    validate_numeric_frame(factor, "factor")
    for name, frame in (("execution_price", execution_price), ("eligible", eligible)):
        validate_wide_frame_axes(frame, name)
        validate_aligned_axes(factor, frame, "factor", name)
    validate_eligible_frame(eligible)
    for name, mask in (slices or {}).items():
        validate_non_empty_str(name, "slice name")
        validate_wide_frame_axes(mask, name)
        validate_aligned_axes(factor, mask, "factor", name)
        validate_eligible_frame(mask, name)

    params: dict[str, Any] = {
        "method": "rank",
        "entry_shift": entry_shift,
        "min_observations": min_observations,
        "min_dates": min_dates,
        "groups": groups,
    }
    horizons = {}
    for h in sorted({5, 10, 20, horizon}):
        labels = matured_labels(
            execution_price, horizon=h, entry_shift=entry_shift, can_buy=can_buy, can_sell=can_sell
        )
        idx = labels.index
        summary = {"n_ic": 0, "ic_mean": None, "ic_reason": "NO_MATURE_LABELS"}
        if len(idx):
            table = evaluate_horizons(
                factor.loc[idx],
                eligible=eligible.loc[idx],
                forward_returns_by_horizon={h: labels},
                include_common_sample=False,
                **params,
            )
            summary = table.to_dict(orient="records")[0]
        horizons[h] = {
            "method": "evaluate_horizons",
            **_period(idx),
            "nw_lags": h - 1,
            **summary,
        }
        if h == horizon:
            primary = labels

    daily = execution_price.pct_change(fill_method=None)
    lead = diagnose_lead_lag(
        factor, daily, eligible=eligible, max_shift=5, min_cross_section=min_observations
    )
    sparsity = detect_zero_inflation(factor, eligible=eligible, min_cross_section=min_observations)
    idx = primary.index
    audit = audit_return_panel(primary)
    placebo = cross_section_shift_placebo(
        factor.loc[idx].where(eligible.loc[idx]),
        primary,
        eligible=eligible.loc[idx],
        method="rank",
        min_cross_section=min_observations,
        n_shifts=19,
    )

    by_slice = {}
    if slices and len(idx):
        sliced = evaluate_slices(
            factor.loc[idx],
            forward_returns=primary,
            eligible=eligible.loc[idx],
            slices={name: mask.loc[idx] for name, mask in slices.items()},
            horizon=horizon,
            nw_lags=horizon - 1,
            fdr_method="BY",
            **params,
        )
        for row in sliced.summary.to_dict(orient="records"):
            name = row.pop("slice")
            by_slice[name] = {
                "method": "evaluate_slices",
                **_period(idx),
                **row,
                **asdict(sliced.results[name].summary),
            }
    elif slices:
        by_slice = {name: {"n_ic": 0, "ic_reason": "NO_MATURE_LABELS"} for name in slices}

    return _json_value(
        {
            "period": _period(dates),
            "params": {**params, "horizon": horizon, "lead_lag_max_shift": 5, "placebo_shifts": 19},
            "horizons": horizons,
            "half_life": _decay(factor, eligible, daily, entry_shift, min_observations, min_dates),
            "lead_lag": {
                "method": "diagnose_lead_lag",
                **asdict(lead),
                "reason": "NO_VALID_SHIFTS" if lead.best_shift is None else None,
            },
            "sparsity": {
                "method": "detect_zero_inflation",
                **asdict(sparsity),
                "reason": "NO_VALID_CROSS_SECTION" if not sparsity.n_dates else None,
            },
            "label_audit": {
                "method": "audit_return_panel",
                **_period(idx),
                **asdict(audit),
                "reason": "NO_FINITE_LABELS" if not math.isfinite(audit.min_return) else None,
            },
            "placebo": {
                "method": "cross_section_shift_placebo",
                **_period(idx),
                **asdict(placebo),
                "reason": (
                    "NO_VALID_SHIFTS"
                    if not placebo.n_valid_shifts
                    else "NO_OBSERVED_SCORE"
                    if not math.isfinite(placebo.observed_score)
                    else None
                ),
            },
            "slices": by_slice,
        }
    )


def diagnose_overfit(
    returns: pd.DataFrame,
    *,
    selected: str,
    total_trials: int,
    parameter_variants: bool = False,
) -> dict:
    """Describe one complete, comparable matrix of daily candidate returns.

    The caller must supply the same calendar, universe and cost convention for
    every column. Only explicitly confirmed parameter perturbations of a single
    rule are a plateau family. PBO covers these columns, DSR uses all attempts.
    """
    dates, names = validate_wide_frame_axes(returns, "returns")
    validate_non_empty_str(selected, "selected")
    if selected not in names:
        raise ValueError("selected must name a column in returns")
    total_trials = validate_int(total_trials, "total_trials", min_value=len(names))
    if not isinstance(parameter_variants, bool):
        raise TypeError("parameter_variants must be a boolean")
    dsr = {"method": "deflated_sharpe_ratio", "reason": None}
    pbo: dict[str, Any] = {"method": "probability_of_backtest_overfitting", "reason": None}
    plateau = {"method": "parameter_plateau_check", "reason": None}
    report = {
        "period": _period(dates),
        "selected": selected,
        "total_trials": total_trials,
        "n_candidates": len(names),
        "periods_per_year": 252,
        "parameter_variants": parameter_variants,
        "dsr": dsr,
        "pbo": pbo,
        "plateau": plateau,
    }
    values = validate_numeric_frame(returns, "returns", min_value=-1.0)
    if np.isnan(values).any():
        # Native estimators can drop missing rows. A partial matrix would change
        # both the selected path and the relative calendar of the CSCV blocks.
        for result in (dsr, pbo, plateau):
            result["reason"] = "INCOMPLETE_RETURN_MATRIX"
        return report

    flat = [
        name
        for name, col in zip(names, values.T, strict=True)
        if _safe_std_1d(col) <= 1e-12 * max(1.0, abs(float(col.mean())))
    ]
    if len(dates) < 10:
        dsr["reason"] = "NEED_10_DATES"
    elif selected in flat:
        dsr["reason"] = "ZERO_VARIANCE"
    else:
        dsr.update(asdict(deflated_sharpe_ratio(returns[selected], num_trials=total_trials)))

    if len(names) < 2:
        pbo["reason"] = "NEED_MULTIPLE_CANDIDATES"
    elif len(dates) < 50:
        pbo["reason"] = "NEED_50_DATES_FOR_10_PARTITIONS"
    elif flat:
        pbo["reason"] = "ZERO_VARIANCE"
    else:
        # The native CSCV uses the longest leading multiple of ten observations.
        pbo.update(asdict(probability_of_backtest_overfitting(returns, n_partitions=10)))
        pbo["unused_tail_dates"] = len(dates) % 10
        pbo["period"] = _period(dates[: len(dates) // 10 * 10])

    if not parameter_variants:
        plateau["reason"] = "NOT_PARAMETER_VARIANTS"
    elif len(names) < 2:
        plateau["reason"] = "NEED_MULTIPLE_VARIANTS"
    elif flat:
        plateau["reason"] = "ZERO_VARIANCE"
    else:
        metrics = np.array([_annualized_cagr_sharpe(col, 252) for col in values.T])
        if np.isfinite(metrics).all():
            plateau.update(asdict(parameter_plateau_check(metrics[:, 1], metrics[:, 0])))
        else:
            plateau["reason"] = "NONFINITE_VARIANT_METRICS"
    return _json_value(report)
