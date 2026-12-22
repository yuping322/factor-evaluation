"""6-gate factor admission funnel, batch deduplication, and rolling OOS lifecycle state machine.

Pure NumPy/Pandas implementation with zero SciPy dependencies and 100% determinism.
"""

from __future__ import annotations

from collections.abc import Mapping

import json
import math
import os
import tempfile
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from factor_evaluation._groups import average_rank_times_two
from factor_evaluation._validate import (
    descending_score_key,
    validate_and_reindex_eligible,
    validate_and_sort_time_series,
    validate_float,
    validate_int,
    validate_numeric_frame,
    validate_sign,
    validate_wide_frame_axes,
)
from factor_evaluation.hygiene import signal_quality
from factor_evaluation.overfit import adjust_pvalues
from factor_evaluation.performance import summarize_portfolios
from factor_evaluation.portfolios import factor_portfolios, staggered_factor_portfolios
from factor_evaluation.research import discrete_half_life
from factor_evaluation.statistics import _vectorized_masked_corr

FactorLifecycleState = Literal["ACTIVE", "WATCHLIST", "DORMANT", "RETIRED"]
FactorRouteDecision = Literal["MAIN_POOL", "GATE_ONLY", "ENTRY_OVERLAY", "REJECT"]


@dataclass(frozen=True, slots=True)
class LifecycleStatusResult:
    """Rolling out-of-sample factor lifecycle state and audit trail."""

    current_state: FactorLifecycleState
    state_history: pd.Series
    trailing_12m_ic: float
    trailing_12m_ir: float
    trailing_24m_ic: float
    trailing_24m_ir: float
    consecutive_weak_months: int


def _json_float(val: float) -> float | None:
    """Convert float to JSON-safe float or None when non-finite."""
    f = float(val)
    return f if math.isfinite(f) else None


@dataclass(frozen=True, slots=True)
class AdmissionGateCheck:
    """Single hard admission gate outcome."""

    name: str
    passed: bool
    metric_value: float
    threshold: float
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": bool(self.passed),
            "metric_value": _json_float(self.metric_value),
            "threshold": _json_float(self.threshold),
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class FactorAdmissionResult:
    """Unified hard factor admission decision and routing report."""

    factor_name: str
    admitted: bool
    route: FactorRouteDecision
    gates: tuple[AdmissionGateCheck, ...]
    non_overlapping_icir: float
    first_half_ic: float
    second_half_ic: float
    half_life_days: float
    max_library_corr: float
    lifecycle_state: FactorLifecycleState
    effective_direction: Literal[1, -1] = 1
    top_group_cagr: float = float("nan")
    top_active_excess: float = float("nan")
    bottom_active_excess: float = float("nan")
    long_short_spread: float = float("nan")
    quantile_monotonicity: float = float("nan")
    group_cagrs: tuple[float, ...] = ()
    non_overlapping_tstat: float = float("nan")
    non_overlapping_pvalue: float = float("nan")
    stress_top_active_excess: float = float("nan")
    neutralized_icir: float = float("nan")
    ic_retention_ratio: float = float("nan")

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_name": self.factor_name,
            "admitted": bool(self.admitted),
            "route": self.route,
            "effective_direction": int(self.effective_direction),
            "non_overlapping_icir": _json_float(self.non_overlapping_icir),
            "non_overlapping_tstat": _json_float(self.non_overlapping_tstat),
            "non_overlapping_pvalue": _json_float(self.non_overlapping_pvalue),
            "first_half_ic": _json_float(self.first_half_ic),
            "second_half_ic": _json_float(self.second_half_ic),
            "half_life_days": _json_float(self.half_life_days),
            "max_library_corr": _json_float(self.max_library_corr),
            "lifecycle_state": self.lifecycle_state,
            "top_group_cagr": _json_float(self.top_group_cagr),
            "top_active_excess": _json_float(self.top_active_excess),
            "bottom_active_excess": _json_float(self.bottom_active_excess),
            "long_short_spread": _json_float(self.long_short_spread),
            "quantile_monotonicity": _json_float(self.quantile_monotonicity),
            "group_cagrs": [_json_float(x) for x in self.group_cagrs],
            "stress_top_active_excess": _json_float(self.stress_top_active_excess),
            "neutralized_icir": _json_float(self.neutralized_icir),
            "ic_retention_ratio": _json_float(self.ic_retention_ratio),
            "gates": [g.to_dict() for g in self.gates],
        }


@dataclass(frozen=True, slots=True)
class BatchAdmissionResult:
    """Joint multi-factor admission result with greedy intra-batch deduplication."""

    results: dict[str, FactorAdmissionResult]
    summary: pd.DataFrame
    main_pool: tuple[str, ...]
    gate_only: tuple[str, ...]
    entry_overlay: tuple[str, ...]
    rejected: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "main_pool": list(self.main_pool),
            "gate_only": list(self.gate_only),
            "entry_overlay": list(self.entry_overlay),
            "rejected": list(self.rejected),
            "results": {k: v.to_dict() for k, v in self.results.items()},
        }


def evaluate_factor_lifecycle(
    ic_series: pd.Series,
    *,
    watchlist_months: int = 12,
    retire_months: int = 24,
    min_ic: float = 0.0,
    min_ir: float = 0.25,
    periods_per_month: int = 21,
    horizon: int = 1,
    settle_lag: int = 0,
) -> LifecycleStatusResult:
    """Evaluate a factor's causal rolling OOS lifecycle state.

    Parameters
    ----------
    ic_series : pd.Series
        Daily (or periodic) IC series oriented in the factor's active direction.
    horizon : int, default 1
        Forward-return horizon (in observation steps) of ``ic_series``.
    settle_lag : int, default 0
        Causal shift applied before computing rolling statistics so unsettled
        forward-return ICs cannot leak into the lifecycle state. Set
        ``settle_lag=entry_shift + horizon`` when passing freshly computed
        forward-looking ICs (``audit_factor_admission`` sets this automatically).
    """
    watchlist_months = validate_int(watchlist_months, "watchlist_months", min_value=1)
    retire_months = validate_int(retire_months, "retire_months", min_value=watchlist_months + 1)
    periods_per_month = validate_int(periods_per_month, "periods_per_month", min_value=1)
    horizon = validate_int(horizon, "horizon", min_value=1)
    settle_lag = validate_int(settle_lag, "settle_lag", min_value=0)
    min_ic = validate_float(min_ic, "min_ic")
    min_ir = validate_float(min_ir, "min_ir")

    ic_sorted = validate_and_sort_time_series(ic_series, "ic_series")
    if settle_lag > 0:
        ic_sorted = ic_sorted.shift(settle_lag)
    clean = ic_sorted.astype(np.float64).replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) == 0:
        empty_hist = pd.Series(dtype=object, name="lifecycle_state")
        return LifecycleStatusResult(
            current_state="WATCHLIST",
            state_history=empty_hist,
            trailing_12m_ic=0.0,
            trailing_12m_ir=0.0,
            trailing_24m_ic=0.0,
            trailing_24m_ir=0.0,
            consecutive_weak_months=0,
        )

    w12 = watchlist_months * periods_per_month
    w24 = retire_months * periods_per_month
    ann_scale = np.sqrt(12.0 * float(periods_per_month) / float(horizon))

    def _safe_roll_ir(mean_s: pd.Series, std_s: pd.Series) -> pd.Series:
        m_arr = mean_s.to_numpy(dtype=np.float64)
        s_arr = std_s.to_numpy(dtype=np.float64)
        out = np.full(m_arr.shape, np.nan, dtype=np.float64)
        valid_std = np.isfinite(m_arr) & np.isfinite(s_arr) & (s_arr > 1e-12)
        out[valid_std] = (m_arr[valid_std] / s_arr[valid_std]) * ann_scale
        zero_std = np.isfinite(m_arr) & np.isfinite(s_arr) & (s_arr <= 1e-12)
        out[zero_std & (m_arr > 0.0)] = math.inf
        out[zero_std & (m_arr < 0.0)] = -math.inf
        out[zero_std & (m_arr == 0.0)] = 0.0
        return pd.Series(out, index=mean_s.index)

    roll12_mean = clean.rolling(w12, min_periods=max(5, periods_per_month)).mean()
    roll12_std = clean.rolling(w12, min_periods=max(5, periods_per_month)).std(ddof=1)
    roll12_ir = _safe_roll_ir(roll12_mean, roll12_std)

    roll24_mean = clean.rolling(w24, min_periods=max(10, w12)).mean()
    roll24_std = clean.rolling(w24, min_periods=max(10, w12)).std(ddof=1)
    roll24_ir = _safe_roll_ir(roll24_mean, roll24_std)

    states: list[FactorLifecycleState] = []
    for idx in range(len(clean)):
        m12 = float(roll12_mean.iloc[idx]) if np.isfinite(roll12_mean.iloc[idx]) else 0.0
        raw_ir12 = float(roll12_ir.iloc[idx])
        ir12 = raw_ir12 if not math.isnan(raw_ir12) else 0.0
        has_24 = idx + 1 >= w24 and np.isfinite(roll24_mean.iloc[idx])
        m24 = float(roll24_mean.iloc[idx]) if has_24 else m12
        raw_ir24 = float(roll24_ir.iloc[idx])
        ir24 = raw_ir24 if (has_24 and not math.isnan(raw_ir24)) else ir12

        ok12 = (m12 > min_ic) and (ir12 >= min_ir)
        ok24 = (m24 > min_ic) and (ir24 >= min_ir)

        # Never promote to ACTIVE before a full watchlist_months window has elapsed.
        if idx + 1 < w12:
            state: FactorLifecycleState = "WATCHLIST"
        elif ok12:
            state = "ACTIVE"
        elif has_24 and not ok24:
            state = "RETIRED"
        elif m12 <= min_ic and ir24 < min_ir:
            state = "DORMANT"
        else:
            state = "WATCHLIST"
        states.append(state)

    hist = pd.Series(states, index=clean.index, name="lifecycle_state")

    weak_periods = 0
    for st in reversed(states):
        if st != "ACTIVE":
            weak_periods += 1
        else:
            break
    weak_months = weak_periods // periods_per_month

    last_m12 = float(roll12_mean.iloc[-1]) if np.isfinite(roll12_mean.iloc[-1]) else 0.0
    last_ir12_raw = float(roll12_ir.iloc[-1])
    last_ir12 = last_ir12_raw if not math.isnan(last_ir12_raw) else 0.0
    last_m24 = float(roll24_mean.iloc[-1]) if np.isfinite(roll24_mean.iloc[-1]) else last_m12
    last_ir24_raw = float(roll24_ir.iloc[-1])
    last_ir24 = last_ir24_raw if not math.isnan(last_ir24_raw) else last_ir12

    return LifecycleStatusResult(
        current_state=states[-1],
        state_history=hist,
        trailing_12m_ic=last_m12,
        trailing_12m_ir=last_ir12,
        trailing_24m_ic=last_m24,
        trailing_24m_ir=last_ir24,
        consecutive_weak_months=int(weak_months),
    )


def _daily_rank_ic(
    factor: pd.DataFrame,
    fwd_ret: pd.DataFrame,
    eligible: pd.DataFrame,
    *,
    min_cross_section: int = 10,
) -> pd.Series:
    """Compute daily Spearman Rank IC via canonical statistics._vectorized_masked_corr."""
    f_arr = factor.to_numpy(dtype=np.float64, copy=False)
    r_arr = fwd_ret.to_numpy(dtype=np.float64, copy=False)
    e_arr = eligible.to_numpy(dtype=bool, copy=False)
    joint_mask = e_arr & np.isfinite(f_arr) & np.isfinite(r_arr)
    keep_rows = joint_mask.sum(axis=1) >= min_cross_section
    if not bool(keep_rows.any()):
        return pd.Series(dtype=np.float64)

    corrs = _vectorized_masked_corr(
        f_arr[keep_rows],
        r_arr[keep_rows],
        joint_mask[keep_rows],
        method="rank",
    )
    return pd.Series(corrs, index=factor.index[keep_rows], dtype=np.float64).dropna()


def _max_pairwise_spearman_corr(
    candidate: pd.DataFrame,
    library: dict[str, pd.DataFrame],
    eligible: pd.DataFrame,
    *,
    min_cross_section: int = 10,
) -> float:
    """Compute max abs time-averaged cross-sectional Spearman corr against each library factor."""
    max_corr = 0.0
    for lib_df in library.values():
        c_dates = candidate.index.intersection(lib_df.index).intersection(eligible.index).sort_values()
        c_assets = candidate.columns.intersection(lib_df.columns).intersection(eligible.columns)
        if len(c_dates) == 0 or len(c_assets) == 0:
            continue
        f_sub = candidate.reindex(index=c_dates, columns=c_assets)
        l_sub = lib_df.reindex(index=c_dates, columns=c_assets)
        e_arr = validate_and_reindex_eligible(eligible, c_dates, c_assets, "eligible")
        e_sub = pd.DataFrame(e_arr, index=c_dates, columns=c_assets)
        daily_corr = _daily_rank_ic(f_sub, l_sub, e_sub, min_cross_section=min_cross_section)
        if len(daily_corr) > 0:
            mean_abs = abs(float(daily_corr.mean()))
            if math.isfinite(mean_abs) and mean_abs > max_corr:
                max_corr = mean_abs
    return max_corr


def _phase_averaged_non_overlapping_stats(
    daily_ic: pd.Series,
    horizon: int,
) -> tuple[float, float, float, float, float]:
    """Compute start-date-invariant non-overlapping stats across all ``horizon`` phases."""
    n_total = len(daily_ic)
    if n_total < 4 * horizon and n_total < 4:
        return 0.0, 0.0, 0.0, 0.0, 1.0

    ann_factor = math.sqrt(252.0 / float(horizon))
    icirs: list[float] = []
    h1s: list[float] = []
    h2s: list[float] = []
    tstats: list[float] = []

    n_phases = min(horizon, n_total)
    for phase in range(n_phases):
        sub = daily_ic.iloc[phase::horizon]
        m = len(sub)
        if m < 4:
            continue
        mu = float(sub.mean())
        sd = float(sub.std(ddof=1))
        if sd > 1e-12:
            icir_p = (mu / sd) * ann_factor
            t_p = (mu / sd) * math.sqrt(float(m))
        elif mu > 1e-12:
            icir_p = math.inf
            t_p = math.inf
        elif mu < -1e-12:
            icir_p = -math.inf
            t_p = -math.inf
        else:
            icir_p = 0.0
            t_p = 0.0
        mid = m // 2
        icirs.append(icir_p)
        h1s.append(float(sub.iloc[:mid].mean()))
        h2s.append(float(sub.iloc[mid:].mean()))
        tstats.append(t_p)

    if not icirs:
        return 0.0, 0.0, 0.0, 0.0, 1.0

    med_icir = float(np.median(icirs))
    med_h1 = float(np.median(h1s))
    med_h2 = float(np.median(h2s))
    med_t = float(np.median(tstats))
    p_val = 0.0 if math.isinf(med_t) else float(math.erfc(abs(med_t) / math.sqrt(2.0)))
    return med_icir, med_h1, med_h2, med_t, p_val


def _spearman_monotonicity(values: np.ndarray) -> float:
    """Compute Spearman rank correlation of a 1D quantile metric vector vs [1..Q] (pure NumPy)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 2 or not np.all(np.isfinite(arr)):
        return float("nan")
    ranks_x = np.arange(1, arr.size + 1, dtype=np.float64)
    ranks_y = average_rank_times_two(arr).astype(np.float64) * 0.5
    dx = ranks_x - ranks_x.mean()
    dy = ranks_y - ranks_y.mean()
    denom = float(np.sqrt(np.sum(dx * dx) * np.sum(dy * dy)))
    if denom <= 1e-15:
        return 0.0
    return float(np.clip(np.sum(dx * dy) / denom, -1.0, 1.0))


def _compute_robust_half_life(
    delayed_ics: dict[int, float],
    *,
    direction: Literal[1, -1],
) -> float:
    """Compute half-life delegating to ``research.discrete_half_life(allow_delayed_onset=True)``."""
    lags = sorted(delayed_ics.keys())
    if not lags:
        return 0.0

    hl_res = discrete_half_life(
        delayed_ics,
        direction=direction,
        allow_interpolation=True,
        allow_delayed_onset=True,
    )
    if hl_res.half_life is not None and np.isfinite(hl_res.half_life):
        return float(hl_res.half_life)
    if hl_res.reason == "NOT_REACHED":
        return float(max(lags))
    return 0.0


def _build_mtm_returns(close: pd.DataFrame) -> pd.DataFrame:
    """Build daily returns that ffill ONLY internal suspensions, never persistent zero prices.

    If a stock's price drops to ``<= 0`` permanently (no later strictly positive quote),
    the transition day records ``-1.0`` and subsequent zero/NaN rows remain ``NaN`` rather
    than being silently turned into ``0%`` returns via blind ``where(close > 0).ffill()``.
    """
    arr = close.to_numpy(dtype=np.float64, copy=True)
    n_rows, n_cols = arr.shape
    ret = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    for j in range(n_cols):
        col = arr[:, j]
        pos_idx = np.flatnonzero(np.isfinite(col) & (col > 0.0))
        if pos_idx.size == 0:
            continue
        last_pos = int(pos_idx[-1])
        prev_price = math.nan
        terminal_recorded = False
        for i in range(int(pos_idx[0]), n_rows):
            v = col[i]
            if np.isfinite(v) and v > 0.0:
                if math.isfinite(prev_price):
                    ret[i, j] = v / prev_price - 1.0
                prev_price = v
            elif i < last_pos:
                # Internal suspension (strictly positive quote appears later) -> 0% MTM return.
                if math.isfinite(prev_price):
                    ret[i, j] = 0.0
            else:
                # After the last positive quote: persistent <= 0 records a single -100% loss.
                if not terminal_recorded and np.isfinite(v) and v <= 0.0 and math.isfinite(prev_price):
                    ret[i, j] = -1.0
                    terminal_recorded = True
                # Remaining trailing rows stay NaN.
    return pd.DataFrame(ret, index=close.index, columns=close.columns)


def _neutralize_for_gate7(
    factor: pd.DataFrame,
    eligible: pd.DataFrame,
    *,
    style_controls: Mapping[str, pd.DataFrame] | None = None,
    industry: pd.DataFrame | None = None,
    min_cross_section: int = 10,
) -> pd.DataFrame:
    """Cross-sectional OLS neutralization via Frisch-Waugh-Lovell (FWL) projection.

    Demeans ``factor`` and continuous ``style_controls`` within each industry group first
    (using ``np.bincount``), then solves the reduced ``k``-column OLS problem. Mathematically
    identical to full one-hot industry+style OLS (to ~1e-14) while ~45x faster on Full-A panels.
    """
    dates = factor.index
    assets = factor.columns
    f_arr = factor.to_numpy(dtype=np.float64, copy=False)
    e_arr = eligible.to_numpy(dtype=bool, copy=False)

    style_arrs: list[np.ndarray] = []
    if style_controls:
        for s_df in style_controls.values():
            style_arrs.append(
                s_df.reindex(index=dates, columns=assets).to_numpy(dtype=np.float64, copy=False)
            )
    ind_arr = (
        industry.reindex(index=dates, columns=assets).to_numpy(dtype=object, copy=False)
        if industry is not None
        else None
    )

    out = np.full_like(f_arr, np.nan)
    n_t = f_arr.shape[0]
    k = len(style_arrs)

    for t in range(n_t):
        valid = e_arr[t] & np.isfinite(f_arr[t])
        for sa in style_arrs:
            valid &= np.isfinite(sa[t])
        if ind_arr is not None:
            ind_row = ind_arr[t]
            valid &= pd.notna(ind_row)
        idx = np.flatnonzero(valid)
        n = idx.size
        if n < min_cross_section:
            continue

        y = f_arr[t, idx].astype(np.float64, copy=True)
        X = np.column_stack([sa[t, idx] for sa in style_arrs]) if k > 0 else None

        if ind_arr is not None:
            cats, inv = np.unique(ind_row[idx].astype(str), return_inverse=True)
            n_g = cats.size
            if n <= n_g + k:
                continue
            counts = np.bincount(inv, minlength=n_g).astype(np.float64)
            y -= (np.bincount(inv, weights=y, minlength=n_g) / counts)[inv]
            if X is not None:
                X = X.copy()
                for c in range(k):
                    xc_mean = np.bincount(inv, weights=X[:, c], minlength=n_g) / counts
                    X[:, c] -= xc_mean[inv]
        else:
            if n <= 1 + k:
                continue
            y -= y.mean()
            if X is not None:
                X = X - X.mean(axis=0, keepdims=True)

        if X is not None and k > 0:
            coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
            resid = y - X @ coef
        else:
            resid = y
        out[t, idx] = resid

    return pd.DataFrame(out, index=dates, columns=assets)


def _evaluate_long_only_gate(
    factor_oriented: pd.DataFrame,
    close: pd.DataFrame,
    eligible: pd.DataFrame,
    *,
    entry_shift: int,
    primary_horizon: int,
    rebalance_every: int,
    n_groups: int,
    buy_cost_bps: float,
    sell_cost_bps: float,
    periods_per_year: int = 252,
    execution_price: pd.DataFrame | None = None,
    benchmark_returns: pd.Series | None = None,
    tradable: pd.DataFrame | None = None,
    n_tranches: int = 1,
) -> tuple[float, float, float, float, float, tuple[float, ...]]:
    """Run canonical net-of-cost quantile portfolios and extract long-only diagnostics."""
    price_panel = execution_price if execution_price is not None else close
    asset_returns = _build_mtm_returns(price_panel)
    valid_dates = asset_returns.index[1:]
    if len(valid_dates) < max(20, primary_horizon + entry_shift + 2):
        nan = float("nan")
        return nan, nan, nan, nan, nan, ()

    f_sub = factor_oriented.reindex(index=valid_dates)
    r_sub = asset_returns.reindex(index=valid_dates)
    e_raw = validate_and_reindex_eligible(eligible, valid_dates, close.columns, "eligible")
    px_pos = price_panel.reindex(index=valid_dates, columns=close.columns) > 0.0
    e_sub = pd.DataFrame(e_raw, index=valid_dates, columns=close.columns) & r_sub.notna() & px_pos.fillna(False)

    if benchmark_returns is not None:
        bench = pd.to_numeric(benchmark_returns.reindex(valid_dates), errors="coerce").fillna(0.0)
    else:
        bench = r_sub.where(e_sub).mean(axis=1).fillna(0.0)

    blocked_df: pd.DataFrame | None = None
    if tradable is not None:
        tr_arr = validate_and_reindex_eligible(tradable, valid_dates, close.columns, "tradable")
        blocked_df = pd.DataFrame(~tr_arr, index=valid_dates, columns=close.columns)

    decision_dates = pd.DatetimeIndex(valid_dates[::rebalance_every])
    if len(decision_dates) < 2:
        nan = float("nan")
        return nan, nan, nan, nan, nan, ()

    if n_tranches > 1:
        pf = staggered_factor_portfolios(
            f_sub,
            asset_returns=r_sub,
            eligible=e_sub,
            rebalance_every=rebalance_every,
            n_tranches=n_tranches,
            entry_shift=entry_shift,
            groups=n_groups,
            min_members=max(2, n_groups),
            direction="high",
            benchmark_returns=bench,
            buy_cost_bps=buy_cost_bps,
            sell_cost_bps=sell_cost_bps,
            buy_blocked=blocked_df,
            sell_blocked=blocked_df,
        )
    else:
        pf = factor_portfolios(
            f_sub,
            asset_returns=r_sub,
            eligible=e_sub,
            decision_dates=decision_dates,
            entry_shift=entry_shift,
            groups=n_groups,
            min_members=max(2, n_groups),
            direction="high",
            benchmark_returns=bench,
            buy_cost_bps=buy_cost_bps,
            sell_cost_bps=sell_cost_bps,
            buy_blocked=blocked_df,
            sell_blocked=blocked_df,
        )
    summary = summarize_portfolios(
        pf,
        periods_per_year=periods_per_year,
        risk_free_annual=0.0,
        min_periods=max(10, primary_horizon),
    )

    cagrs = summary["cagr"].to_numpy(dtype=np.float64)
    if cagrs.size != n_groups or not np.all(np.isfinite(cagrs)):
        nan = float("nan")
        return nan, nan, nan, nan, nan, tuple(float(x) for x in cagrs)

    n_obs = int(summary["n_periods"].iloc[-1])
    bench_tot = float(summary["benchmark_total_return"].iloc[-1])
    if n_obs > 0 and np.isfinite(bench_tot) and (1.0 + bench_tot) > 0.0:
        bench_cagr = float((1.0 + bench_tot) ** (float(periods_per_year) / float(n_obs)) - 1.0)
    else:
        bench_cagr = float(np.nanmean(cagrs))

    bottom_cagr = float(cagrs[0])
    top_cagr = float(cagrs[-1])
    top_active_excess = top_cagr - bench_cagr
    bottom_active_excess = bottom_cagr - bench_cagr
    ls_spread = top_cagr - bottom_cagr
    mono = _spearman_monotonicity(cagrs)
    return (
        top_cagr,
        top_active_excess,
        bottom_active_excess,
        ls_spread,
        mono,
        tuple(float(x) for x in cagrs),
    )


def audit_factor_admission(
    factor_name: str,
    factor: pd.DataFrame,
    close: pd.DataFrame,
    *,
    eligible: pd.DataFrame,
    existing_library: dict[str, pd.DataFrame] | None = None,
    horizons: tuple[int, ...] = (5, 10, 20),
    primary_horizon: int = 20,
    entry_shift: int = 1,
    min_coverage: float = 0.70,
    min_cross_section: int = 10,
    min_icir: float = 0.45,
    min_half_life_days: float = 5.0,
    max_library_corr: float = 0.75,
    incremental_sharpe_delta: float | None = None,
    direction: Literal[1, -1] | None = None,
    periods_per_month: int = 21,
    require_long_only: bool = True,
    n_groups: int = 5,
    rebalance_every: int | None = None,
    buy_cost_bps: float = 15.0,
    sell_cost_bps: float = 20.0,
    min_top_active_excess: float = 0.0,
    min_long_short_spread: float = 0.0,
    min_monotonicity: float = 0.50,
    min_gate_short_avoidance: float = 0.03,
    execution_price: pd.DataFrame | None = None,
    tradable: pd.DataFrame | None = None,
    benchmark_returns: pd.Series | None = None,
    n_tranches: int = 1,
    stress_cost_multiplier: float | None = None,
    min_stress_top_active_excess: float = 0.0,
    style_controls: dict[str, pd.DataFrame] | None = None,
    industry: pd.DataFrame | None = None,
    min_neutralized_icir: float = 0.30,
    min_ic_retention: float = 0.50,
) -> FactorAdmissionResult:
    """Run the unified 6-gate hard admission funnel for a candidate factor.

    All gates are strictly aligned to the same ``entry_shift`` (default ``1``:
    signal at close ``t`` enters at ``t + entry_shift`` and earns returns starting
    after ``t + entry_shift``) so IC gates and net-of-cost portfolio gates share
    identical tradable timing.

    Gates
    -----
    1. **Coverage & PIT Eligibility**: mean cross-sectional coverage >= ``min_coverage``.
    2. **All-Phase Non-Overlapping Predictive Power & Half-Split Consistency**:
       median non-overlapping ``primary_horizon``-day Rank ICIR across all
       ``primary_horizon`` calendar phases >= ``min_icir`` (strictly enforcing
       ``direction`` when explicitly provided) AND first-half / second-half mean IC
       share the same sign matching ``effective_direction``.
    3. **Decay & Half-Life Routing**: evaluates delayed 1-day IC decay across lags
       ``(1, *horizons, primary_horizon)`` in ``effective_direction``; factors with
       half-life < ``min_half_life_days`` cannot enter ``MAIN_POOL`` (routed to
       ``ENTRY_OVERLAY`` only if short-horizon all-phase non-overlapping ICIR >=
       ``min_icir`` AND short-horizon half-split sign is consistent, else ``REJECT``).
    4. **Low-Correlation & Incremental Value**: max abs cross-sectional correlation
       against ``existing_library`` < ``max_library_corr`` (and optional
       ``incremental_sharpe_delta >= 0`` if supplied).
    5. **OOS Lifecycle Health**: horizon-adjusted trailing 12m/24m lifecycle state
       must not be ``RETIRED``.
    6. **Net Long-Only Tradability & Quantile Monotonicity** (when ``require_long_only=True``):
       runs canonical ``factor_portfolios`` + ``summarize_portfolios`` net of
       ``buy_cost_bps`` / ``sell_cost_bps`` at ``entry_shift``; requires
       ``top_active_excess >= min_top_active_excess``,
       ``long_short_spread >= min_long_short_spread``, and
       ``quantile_monotonicity >= min_monotonicity``. Factors passing Gates 1-5
       but failing Gate 6 route to ``GATE_ONLY`` only when Q1 significantly lags
       BOTH the benchmark (``bottom_active_excess <= -min_gate_short_avoidance``)
       AND the remaining groups ``Q2..Qn`` (``mean(Q2..Qn) - Q1 >= min_gate_short_avoidance``).
    """
    entry_shift = validate_int(entry_shift, "entry_shift", min_value=0)
    primary_horizon = validate_int(primary_horizon, "primary_horizon", min_value=1)
    min_cross_section = validate_int(min_cross_section, "min_cross_section", min_value=2)
    if not horizons or any((isinstance(h, (bool, np.bool_)) or not isinstance(h, (int, np.integer)) or int(h) < 1) for h in horizons):
        raise ValueError(f"horizons must be a non-empty tuple of positive integers, got {horizons!r}")
    horizons = tuple(int(h) for h in horizons)
    if direction is not None:
        direction = validate_sign(direction, "direction")
    min_coverage = validate_float(min_coverage, "min_coverage", min_value=0.0, max_inclusive=1.0)
    max_library_corr = validate_float(max_library_corr, "max_library_corr", min_exclusive=0.0, max_inclusive=1.0)
    min_icir = validate_float(min_icir, "min_icir", min_value=0.0)
    min_half_life_days = validate_float(min_half_life_days, "min_half_life_days", min_value=0.0)
    periods_per_month = validate_int(periods_per_month, "periods_per_month", min_value=1)
    n_groups = validate_int(n_groups, "n_groups", min_value=2)
    if rebalance_every is not None:
        rebalance_every = validate_int(rebalance_every, "rebalance_every", min_value=1)
    buy_cost_bps = validate_float(buy_cost_bps, "buy_cost_bps", min_value=0.0, max_exclusive=10000.0)
    sell_cost_bps = validate_float(sell_cost_bps, "sell_cost_bps", min_value=0.0, max_exclusive=10000.0)
    min_top_active_excess = validate_float(min_top_active_excess, "min_top_active_excess")
    min_long_short_spread = validate_float(min_long_short_spread, "min_long_short_spread")
    min_monotonicity = validate_float(min_monotonicity, "min_monotonicity", min_value=-1.0, max_inclusive=1.0)
    min_gate_short_avoidance = validate_float(min_gate_short_avoidance, "min_gate_short_avoidance", min_value=0.0)
    if incremental_sharpe_delta is not None:
        incremental_sharpe_delta = validate_float(incremental_sharpe_delta, "incremental_sharpe_delta")
    n_tranches = validate_int(n_tranches, "n_tranches", min_value=1)
    if stress_cost_multiplier is not None:
        stress_cost_multiplier = validate_float(stress_cost_multiplier, "stress_cost_multiplier", min_exclusive=1.0)
    min_stress_top_active_excess = validate_float(min_stress_top_active_excess, "min_stress_top_active_excess")
    min_neutralized_icir = validate_float(min_neutralized_icir, "min_neutralized_icir", min_value=0.0)
    min_ic_retention = validate_float(min_ic_retention, "min_ic_retention", min_value=0.0)

    validate_wide_frame_axes(factor, "factor")
    if execution_price is not None:
        validate_wide_frame_axes(execution_price, "execution_price")
        validate_numeric_frame(execution_price, "execution_price")
    if tradable is not None:
        validate_wide_frame_axes(tradable, "tradable")
    if style_controls is not None:
        for sc_name, sc_df in style_controls.items():
            validate_wide_frame_axes(sc_df, f"style_controls[{sc_name!r}]")
            validate_numeric_frame(sc_df, f"style_controls[{sc_name!r}]")
    if industry is not None:
        validate_wide_frame_axes(industry, "industry")
    validate_wide_frame_axes(close, "close")
    validate_numeric_frame(close, "close")
    validate_wide_frame_axes(eligible, "eligible")
    if existing_library is not None:
        for lib_name, lib_df in existing_library.items():
            validate_wide_frame_axes(lib_df, f"existing_library[{lib_name!r}]")

    common_dates = factor.index.intersection(close.index).intersection(eligible.index).sort_values()
    common_assets = factor.columns.intersection(close.columns).intersection(eligible.columns)
    if len(common_dates) == 0 or len(common_assets) == 0:
        raise ValueError("No overlapping dates or assets across factor, close, and eligible")

    # Compute forward returns on the FULL price calendar BEFORE intersecting with factor/eligible (#32).
    px_for_ret = execution_price if execution_price is not None else close
    close_pos_full = px_for_ret.where(px_for_ret > 0.0)
    c_entry_full = close_pos_full.shift(-entry_shift) if entry_shift > 0 else close_pos_full
    # Only fill internal suspensions (not persistent zeros) when computing exit prices.
    c_exit_full = close_pos_full.ffill()
    last_pos_mask = close_pos_full.notna().iloc[::-1].cummax().iloc[::-1]
    c_exit_full = c_exit_full.where(last_pos_mask)
    fwd_primary_full = c_exit_full.shift(-(entry_shift + primary_horizon)) / c_entry_full - 1.0
    daily_ret_1d_full = c_exit_full.shift(-(entry_shift + 1)) / c_entry_full - 1.0
    short_h = min(horizons)
    fwd_short_full = c_exit_full.shift(-(entry_shift + short_h)) / c_entry_full - 1.0

    e_arr_al = validate_and_reindex_eligible(eligible, common_dates, common_assets, "eligible")
    e_al = pd.DataFrame(e_arr_al, index=common_dates, columns=common_assets)
    f_al = factor.reindex(index=common_dates, columns=common_assets).where(e_al)
    c_al = close.reindex(index=common_dates, columns=common_assets)

    # Trim leading rolling-warmup dates before the factor's first valid cross-section.
    valid_per_day = (e_al & f_al.notna()).sum(axis=1)
    first_valid_mask = valid_per_day >= min_cross_section
    if bool(first_valid_mask.any()):
        first_valid_pos = int(np.flatnonzero(first_valid_mask.to_numpy())[0])
        if first_valid_pos > 0:
            f_al = f_al.iloc[first_valid_pos:]
            c_al = c_al.iloc[first_valid_pos:]
            e_al = e_al.iloc[first_valid_pos:]

    active_dates = f_al.index
    fwd_primary = fwd_primary_full.reindex(index=active_dates, columns=common_assets)
    fwd_short = fwd_short_full.reindex(index=active_dates, columns=common_assets)

    # Gate 1: Coverage
    sq = signal_quality(f_al, eligible=e_al)
    mean_cov = float(sq["coverage"].mean()) if "coverage" in sq.columns and len(sq) > 0 else 0.0
    g1_pass = bool(np.isfinite(mean_cov) and mean_cov >= min_coverage)
    g1 = AdmissionGateCheck(
        name="gate1_coverage",
        passed=g1_pass,
        metric_value=mean_cov,
        threshold=min_coverage,
        detail=f"mean coverage={mean_cov:.3f} (min {min_coverage:.2f})",
    )

    # Gate 2: All-phase non-overlapping primary_horizon Rank ICIR + half-split sign consistency
    daily_ic = _daily_rank_ic(f_al, fwd_primary, e_al, min_cross_section=min_cross_section)
    no_icir, first_ic, second_ic, no_tstat, no_pval = _phase_averaged_non_overlapping_stats(
        daily_ic, primary_horizon
    )
    same_sign = bool((first_ic * second_ic) > 0.0)

    if direction is not None:
        effective_direction: Literal[1, -1] = direction
    elif no_icir != 0.0 and not math.isnan(no_icir):
        effective_direction = 1 if no_icir > 0.0 else -1
    else:
        mid_ic = 0.5 * (first_ic + second_ic)
        effective_direction = 1 if (not math.isfinite(mid_ic) or mid_ic >= 0.0) else -1

    signed_no_icir = float(no_icir * float(effective_direction))
    # Always verify half-splits match effective_direction (including inferred direction, #30).
    dir_consistent = bool(
        (first_ic * float(effective_direction) > 0.0)
        and (second_ic * float(effective_direction) > 0.0)
    )
    g2_pass = bool(signed_no_icir >= min_icir and same_sign and dir_consistent)
    g2 = AdmissionGateCheck(
        name="gate2_predictive_power",
        passed=g2_pass,
        metric_value=signed_no_icir,
        threshold=min_icir,
        detail=(
            f"non-overlap {primary_horizon}d (shift={entry_shift}) signed_ICIR={signed_no_icir:+.3f} "
            f"(dir={effective_direction:+d}, t={no_tstat:+.2f}, p={no_pval:.3g}), "
            f"H1_IC={first_ic:+.4f}, H2_IC={second_ic:+.4f}, same_sign={same_sign}"
        ),
    )

    # Gate 3: Delayed 1-day IC decay curve & half-life (strictly aligned to entry_shift & effective_direction)
    lag_grid = sorted(set((1,) + tuple(horizons) + (primary_horizon,)))
    delayed_ics: dict[int, float] = {}
    for lag in lag_grid:
        shifted_ret_full = daily_ret_1d_full.shift(-(lag - 1)) if lag > 1 else daily_ret_1d_full
        shifted_ret = shifted_ret_full.reindex(index=active_dates, columns=common_assets)
        ic_l = _daily_rank_ic(f_al, shifted_ret, e_al, min_cross_section=min_cross_section)
        delayed_ics[lag] = float(ic_l.mean()) if len(ic_l) > 0 else 0.0

    hl_days = _compute_robust_half_life(delayed_ics, direction=effective_direction)

    # Short-horizon all-phase non-overlapping ICIR + half-split sign consistency for ENTRY_OVERLAY
    short_daily_ic = _daily_rank_ic(f_al, fwd_short, e_al, min_cross_section=min_cross_section)
    raw_short_icir, s_first, s_second, _, _ = _phase_averaged_non_overlapping_stats(
        short_daily_ic, short_h
    )
    short_icir = float(raw_short_icir * float(effective_direction))
    short_same_sign = bool((s_first * s_second) > 0.0)
    short_dir_consistent = bool(
        (s_first * float(effective_direction) > 0.0)
        and (s_second * float(effective_direction) > 0.0)
    )

    g3_pass = bool(hl_days >= min_half_life_days)
    g3 = AdmissionGateCheck(
        name="gate3_half_life",
        passed=g3_pass,
        metric_value=hl_days,
        threshold=min_half_life_days,
        detail=(
            f"half_life={hl_days:.1f}d (min {min_half_life_days:.1f}d), "
            f"short_{short_h}d_ICIR={short_icir:.3f}, short_same_sign={short_same_sign}"
        ),
    )

    # Gate 4: Max library correlation + optional incremental Sharpe check
    max_corr = 0.0
    other_lib = (
        {k: v for k, v in existing_library.items() if k != factor_name}
        if existing_library
        else {}
    )
    if other_lib:
        max_corr = _max_pairwise_spearman_corr(
            f_al,
            other_lib,
            e_al,
            min_cross_section=min_cross_section,
        )

    inc_ok = True if incremental_sharpe_delta is None else (incremental_sharpe_delta >= 0.0)
    g4_pass = bool(max_corr < max_library_corr and inc_ok)
    g4 = AdmissionGateCheck(
        name="gate4_low_corr_incremental",
        passed=g4_pass,
        metric_value=max_corr,
        threshold=max_library_corr,
        detail=(
            f"max_lib_corr={max_corr:.3f} (<{max_library_corr:.2f})"
            + (
                f", delta_sharpe={incremental_sharpe_delta:+.3f}"
                if incremental_sharpe_delta is not None
                else ""
            )
        ),
    )

    # Gate 5: Horizon-adjusted & causally settled lifecycle health (oriented by effective_direction)
    oriented_ic = daily_ic * float(effective_direction)
    lc = evaluate_factor_lifecycle(
        oriented_ic,
        periods_per_month=periods_per_month,
        horizon=primary_horizon,
        settle_lag=entry_shift + primary_horizon,
    )
    g5_pass = lc.current_state != "RETIRED"
    g5 = AdmissionGateCheck(
        name="gate5_lifecycle",
        passed=g5_pass,
        metric_value=lc.trailing_12m_ir,
        threshold=0.25,
        detail=(
            f"state={lc.current_state}, 12m_IR={lc.trailing_12m_ir:.2f}, "
            f"24m_IR={lc.trailing_24m_ir:.2f}"
        ),
    )

    # Gate 6: Net long-only quantile tradability & monotonicity
    top_cagr = float("nan")
    top_active = float("nan")
    bot_active = float("nan")
    ls_spread = float("nan")
    mono = float("nan")
    stress_top_active = float("nan")
    group_cagrs: tuple[float, ...] = ()
    gates_list: list[AdmissionGateCheck] = [g1, g2, g3, g4, g5]
    f_oriented = f_al * float(effective_direction)
    exec_al = (
        execution_price.reindex(index=active_dates, columns=common_assets)
        if execution_price is not None
        else None
    )
    trad_al = (
        tradable.reindex(index=active_dates, columns=common_assets)
        if tradable is not None
        else None
    )
    if require_long_only:
        reb_step = primary_horizon if rebalance_every is None else rebalance_every
        top_cagr, top_active, bot_active, ls_spread, mono, group_cagrs = _evaluate_long_only_gate(
            f_oriented,
            c_al,
            e_al,
            entry_shift=entry_shift,
            primary_horizon=primary_horizon,
            rebalance_every=reb_step,
            n_groups=n_groups,
            buy_cost_bps=buy_cost_bps,
            sell_cost_bps=sell_cost_bps,
            execution_price=exec_al,
            benchmark_returns=benchmark_returns,
            tradable=trad_al,
            n_tranches=n_tranches,
        )
        stress_ok = True
        stress_detail = ""
        if stress_cost_multiplier is not None:
            _, stress_top_active, _, _, _, _ = _evaluate_long_only_gate(
                f_oriented,
                c_al,
                e_al,
                entry_shift=entry_shift,
                primary_horizon=primary_horizon,
                rebalance_every=reb_step,
                n_groups=n_groups,
                buy_cost_bps=buy_cost_bps * stress_cost_multiplier,
                sell_cost_bps=sell_cost_bps * stress_cost_multiplier,
                execution_price=exec_al,
                benchmark_returns=benchmark_returns,
                tradable=trad_al,
                n_tranches=n_tranches,
            )
            stress_ok = bool(
                np.isfinite(stress_top_active) and stress_top_active >= min_stress_top_active_excess
            )
            stress_detail = (
                f", {stress_cost_multiplier:.1f}x_stress_active={stress_top_active:+.2%}"
                f" (min {min_stress_top_active_excess:+.1%})"
            )

        g6_pass = bool(
            np.isfinite(top_active)
            and np.isfinite(ls_spread)
            and np.isfinite(mono)
            and top_active >= min_top_active_excess
            and ls_spread >= min_long_short_spread
            and mono >= min_monotonicity
            and stress_ok
        )
        g6 = AdmissionGateCheck(
            name="gate6_long_only_tradability",
            passed=g6_pass,
            metric_value=top_active if np.isfinite(top_active) else float("nan"),
            threshold=min_top_active_excess,
            detail=(
                f"Q{n_groups}_active={top_active:+.2%}, Q1_active={bot_active:+.2%}, "
                f"LS_spread={ls_spread:+.2%}, mono={mono:.2f}{stress_detail} "
                f"(min_active={min_top_active_excess:+.1%}, min_LS={min_long_short_spread:+.1%}, "
                f"min_mono={min_monotonicity:.2f}, tranches={n_tranches})"
            ),
        )
        gates_list.append(g6)
    else:
        g6_pass = True

    # Gate 7 (optional): Style + industry neutralization survival
    neutralized_icir = float("nan")
    ic_retention_ratio = float("nan")
    if style_controls or industry is not None:
        f_neut = _neutralize_for_gate7(
            f_oriented,
            e_al,
            style_controls=style_controls,
            industry=industry,
            min_cross_section=min_cross_section,
        )
        neut_daily_ic = _daily_rank_ic(f_neut, fwd_primary, e_al, min_cross_section=min_cross_section)
        neut_icir_val, _, _, _, _ = _phase_averaged_non_overlapping_stats(neut_daily_ic, primary_horizon)
        neutralized_icir = float(neut_icir_val)
        raw_abs_icir = abs(float(no_icir))
        ic_retention_ratio = (
            float(neutralized_icir / raw_abs_icir)
            if raw_abs_icir > 1e-12 and np.isfinite(neutralized_icir)
            else float("nan")
        )
        g7_pass = bool(
            np.isfinite(neutralized_icir)
            and np.isfinite(ic_retention_ratio)
            and neutralized_icir >= min_neutralized_icir
            and ic_retention_ratio >= min_ic_retention
        )
        g7 = AdmissionGateCheck(
            name="gate7_style_neutralization",
            passed=g7_pass,
            metric_value=neutralized_icir,
            threshold=min_neutralized_icir,
            detail=(
                f"neutralized_ICIR={neutralized_icir:.3f} (min {min_neutralized_icir:.2f}), "
                f"retention={ic_retention_ratio:.1%} (min {min_ic_retention:.0%})"
            ),
        )
        gates_list.append(g7)
    else:
        g7_pass = True

    base_5_pass = g1_pass and g2_pass and g3_pass and g4_pass and g5_pass
    # GATE_ONLY requires Q1 to lag BOTH benchmark AND the rest of the universe (Q2..Qn),
    # preventing high-turnover uniform cost drag from masquerading as a landmine filter.
    rest_vs_q1 = (
        float(np.mean(group_cagrs[1:]) - group_cagrs[0])
        if len(group_cagrs) >= 2 and all(np.isfinite(x) for x in group_cagrs)
        else float("nan")
    )
    gate_only_ok = bool(
        require_long_only
        and base_5_pass
        and g7_pass
        and (not g6_pass)
        and np.isfinite(bot_active)
        and np.isfinite(rest_vs_q1)
        and bot_active <= -min_gate_short_avoidance
        and rest_vs_q1 >= min_gate_short_avoidance
    )

    if base_5_pass and g6_pass and g7_pass:
        route: FactorRouteDecision = "MAIN_POOL"
        admitted = True
    elif gate_only_ok:
        route = "GATE_ONLY"
        admitted = True
    elif (
        g1_pass
        and g4_pass
        and g5_pass
        and g7_pass
        and (not g3_pass)
        and short_icir >= min_icir
        and short_same_sign
        and short_dir_consistent
    ):
        route = "ENTRY_OVERLAY"
        admitted = True
    else:
        route = "REJECT"
        admitted = False

    return FactorAdmissionResult(
        factor_name=factor_name,
        admitted=admitted,
        route=route,
        gates=tuple(gates_list),
        non_overlapping_icir=float(no_icir),
        first_half_ic=float(first_ic),
        second_half_ic=float(second_ic),
        half_life_days=float(hl_days),
        max_library_corr=float(max_corr),
        lifecycle_state=lc.current_state,
        effective_direction=effective_direction,
        top_group_cagr=top_cagr,
        top_active_excess=top_active,
        bottom_active_excess=bot_active,
        long_short_spread=ls_spread,
        quantile_monotonicity=mono,
        group_cagrs=group_cagrs,
        non_overlapping_tstat=float(no_tstat),
        non_overlapping_pvalue=float(no_pval),
        stress_top_active_excess=stress_top_active,
        neutralized_icir=neutralized_icir,
        ic_retention_ratio=ic_retention_ratio,
    )


def audit_factor_batch(
    candidates: dict[str, pd.DataFrame],
    close: pd.DataFrame,
    *,
    eligible: pd.DataFrame,
    existing_library: dict[str, pd.DataFrame] | None = None,
    directions: dict[str, Literal[1, -1]] | None = None,
    primary_horizon: int = 20,
    entry_shift: int = 1,
    min_cross_section: int = 10,
    max_library_corr: float = 0.75,
    fdr_method: Literal["BH", "BY"] = "BH",
    fdr_alpha: float | None = None,
    **audit_kwargs: Any,
) -> BatchAdmissionResult:
    """Audit multiple candidate factors jointly with greedy priority-ordered deduplication.

    Candidates are ranked by their all-phase non-overlapping ``primary_horizon``
    signed/abs ``ICIR`` (descending, deterministic tie-break by factor name) and
    evaluated sequentially:
    - ``MAIN_POOL`` winners are added to ``active_library`` immediately so
      near-duplicate candidates cannot simultaneously pass Gate 4.
    - ``GATE_ONLY`` winners are additionally deduplicated against previously
      admitted ``GATE_ONLY`` factors (without blocking superior ``MAIN_POOL``
      alphas).
    - Optional batch-level multiple-testing FDR (``fdr_alpha``) rejects
      ``MAIN_POOL`` / ``GATE_ONLY`` / ``ENTRY_OVERLAY`` candidates whose
      adjusted q-value exceeds ``fdr_alpha``.
    """
    summary_cols = [
        "factor_name",
        "route",
        "admitted",
        "effective_direction",
        "non_overlapping_icir",
        "non_overlapping_tstat",
        "raw_p",
        "fdr_q",
        "half_life_days",
        "max_library_corr",
        "top_group_cagr",
        "top_active_excess",
        "bottom_active_excess",
        "long_short_spread",
        "quantile_monotonicity",
        "stress_top_active_excess",
        "neutralized_icir",
        "ic_retention_ratio",
        "lifecycle_state",
        "failed_gates",
    ]
    if fdr_method not in ("BH", "BY"):
        raise ValueError(f"fdr_method must be 'BH' or 'BY', got {fdr_method!r}")
    if fdr_alpha is not None:
        fdr_alpha = validate_float(fdr_alpha, "fdr_alpha", min_exclusive=0.0, max_inclusive=1.0)
    max_library_corr = validate_float(max_library_corr, "max_library_corr", min_exclusive=0.0, max_inclusive=1.0)
    primary_horizon = validate_int(primary_horizon, "primary_horizon", min_value=1)
    entry_shift = validate_int(entry_shift, "entry_shift", min_value=0)
    min_cross_section = validate_int(min_cross_section, "min_cross_section", min_value=2)
    if directions is not None:
        for k_dir, v_dir in directions.items():
            validate_sign(v_dir, f"directions[{k_dir!r}]")
    if not candidates:
        return BatchAdmissionResult(
            results={},
            summary=pd.DataFrame(columns=summary_cols),
            main_pool=(),
            gate_only=(),
            entry_overlay=(),
            rejected=(),
        )

    validate_wide_frame_axes(close, "close")
    validate_numeric_frame(close, "close")
    validate_wide_frame_axes(eligible, "eligible")
    for cand_name, cand_df in candidates.items():
        validate_wide_frame_axes(cand_df, f"candidates[{cand_name!r}]")
    if existing_library is not None:
        for lib_name, lib_df in existing_library.items():
            validate_wide_frame_axes(lib_df, f"existing_library[{lib_name!r}]")

    global_dir: Literal[1, -1] | None = audit_kwargs.pop("direction", None)

    # 1. Pre-score all-phase non-overlapping ICIR to establish deterministic greedy priority
    exec_px_opt = audit_kwargs.get("execution_price")
    px_for_prescore = exec_px_opt if isinstance(exec_px_opt, pd.DataFrame) else close
    close_pos = px_for_prescore.where(px_for_prescore > 0.0)
    c_entry = close_pos.shift(-entry_shift) if entry_shift > 0 else close_pos
    c_exit = close_pos.ffill()
    last_pos_mask = close_pos.notna().iloc[::-1].cummax().iloc[::-1]
    c_exit = c_exit.where(last_pos_mask)
    fwd_primary = c_exit.shift(-(entry_shift + primary_horizon)) / c_entry - 1.0
    priorities: list[tuple[float, str]] = []
    raw_pvals: dict[str, float | None] = {}
    no_overlap_names: set[str] = set()

    for name, f_df in candidates.items():
        common_dates = f_df.index.intersection(close.index).intersection(eligible.index).sort_values()
        common_assets = f_df.columns.intersection(close.columns).intersection(eligible.columns)
        if len(common_dates) == 0 or len(common_assets) == 0:
            no_overlap_names.add(name)
            priorities.append((float("-inf"), name))
            raw_pvals[name] = 1.0
            continue
        f_al = f_df.reindex(index=common_dates, columns=common_assets)
        r_al = fwd_primary.reindex(index=common_dates, columns=common_assets)
        e_arr = validate_and_reindex_eligible(eligible, common_dates, common_assets, "eligible")
        e_al = pd.DataFrame(e_arr, index=common_dates, columns=common_assets)
        daily_ic = _daily_rank_ic(f_al, r_al, e_al, min_cross_section=min_cross_section)
        med_icir, _, _, _, p_val = _phase_averaged_non_overlapping_stats(daily_ic, primary_horizon)
        cand_dir = directions.get(name, global_dir) if directions else global_dir
        score = float(med_icir * float(cand_dir)) if cand_dir is not None else abs(med_icir)
        priorities.append((score, name))
        raw_pvals[name] = p_val

    ordered_names = [
        name
        for _, name in sorted(
            priorities,
            key=lambda item: descending_score_key(item[0], item[1]),
        )
    ]

    fdr_df = adjust_pvalues(raw_pvals, method=fdr_method)
    fdr_q_map = dict(zip(fdr_df["hypothesis_id"], fdr_df["adjusted_p"], strict=True))

    # 2. Sequential greedy audit adding each MAIN_POOL winner to active_library
    #    and deduplicating GATE_ONLY against already-admitted GATE_ONLY factors
    active_library: dict[str, pd.DataFrame] = dict(existing_library) if existing_library else {}
    active_gate_library: dict[str, pd.DataFrame] = {}
    active_overlay_library: dict[str, pd.DataFrame] = {}
    results: dict[str, FactorAdmissionResult] = {}
    main_pool: list[str] = []
    gate_only: list[str] = []
    entry_overlay: list[str] = []
    rejected: list[str] = []
    rows: list[dict[str, Any]] = []

    for name in ordered_names:
        cand_dir = directions.get(name, global_dir) if directions else global_dir
        if name in no_overlap_names:
            eff_d: Literal[1, -1] = cand_dir if cand_dir is not None else 1
            res = FactorAdmissionResult(
                factor_name=name,
                admitted=False,
                route="REJECT",
                gates=(
                    AdmissionGateCheck(
                        name="gate1_coverage",
                        passed=False,
                        metric_value=0.0,
                        threshold=float(audit_kwargs.get("min_coverage", 0.70)),
                        detail="no overlapping dates or assets with close/eligible",
                    ),
                ),
                non_overlapping_icir=0.0,
                first_half_ic=0.0,
                second_half_ic=0.0,
                half_life_days=0.0,
                max_library_corr=0.0,
                lifecycle_state="WATCHLIST",
                effective_direction=eff_d,
                non_overlapping_tstat=0.0,
                non_overlapping_pvalue=1.0,
            )
        else:
            res = audit_factor_admission(
                name,
                candidates[name],
                close,
                eligible=eligible,
                existing_library=active_library if active_library else None,
                primary_horizon=primary_horizon,
                entry_shift=entry_shift,
                min_cross_section=min_cross_section,
                max_library_corr=max_library_corr,
                direction=cand_dir,
                **audit_kwargs,
            )

        # Deduplicate GATE_ONLY and ENTRY_OVERLAY against previously admitted peers
        peer_lib = (
            active_gate_library
            if res.route == "GATE_ONLY"
            else active_overlay_library
            if res.route == "ENTRY_OVERLAY"
            else None
        )
        if peer_lib:
            peer_route = res.route
            peer_max_corr = _max_pairwise_spearman_corr(
                candidates[name],
                peer_lib,
                eligible,
                min_cross_section=min_cross_section,
            )
            if peer_max_corr >= max_library_corr:
                new_gates = list(res.gates)
                new_gates[3] = AdmissionGateCheck(
                    name="gate4_low_corr_incremental",
                    passed=False,
                    metric_value=max(res.max_library_corr, peer_max_corr),
                    threshold=max_library_corr,
                    detail=(
                        f"max_peer_lib_corr={peer_max_corr:.3f} (>={max_library_corr:.2f}, "
                        f"duplicate of admitted {peer_route})"
                    ),
                )
                res = replace(
                    res,
                    admitted=False,
                    route="REJECT",
                    gates=tuple(new_gates),
                    max_library_corr=max(res.max_library_corr, peer_max_corr),
                )

        # Optional batch-level FDR enforcement
        q_val = float(fdr_q_map.get(name, 1.0))
        if fdr_alpha is not None and res.admitted and q_val > fdr_alpha:
            fdr_gate = AdmissionGateCheck(
                name="gate_batch_fdr",
                passed=False,
                metric_value=q_val,
                threshold=fdr_alpha,
                detail=f"{fdr_method}_q={q_val:.4f} (max {fdr_alpha:.3f})",
            )
            res = replace(
                res,
                admitted=False,
                route="REJECT",
                gates=res.gates + (fdr_gate,),
            )

        results[name] = res
        if res.route == "MAIN_POOL":
            main_pool.append(name)
            active_library[name] = candidates[name]
        elif res.route == "GATE_ONLY":
            gate_only.append(name)
            active_gate_library[name] = candidates[name]
        elif res.route == "ENTRY_OVERLAY":
            entry_overlay.append(name)
            active_overlay_library[name] = candidates[name]
        else:
            rejected.append(name)

        failed = ",".join(g.name for g in res.gates if not g.passed)
        rows.append(
            {
                "factor_name": res.factor_name,
                "route": res.route,
                "admitted": res.admitted,
                "effective_direction": res.effective_direction,
                "non_overlapping_icir": res.non_overlapping_icir,
                "non_overlapping_tstat": res.non_overlapping_tstat,
                "raw_p": res.non_overlapping_pvalue,
                "fdr_q": q_val,
                "half_life_days": res.half_life_days,
                "max_library_corr": res.max_library_corr,
                "top_group_cagr": res.top_group_cagr,
                "top_active_excess": res.top_active_excess,
                "bottom_active_excess": res.bottom_active_excess,
                "long_short_spread": res.long_short_spread,
                "quantile_monotonicity": res.quantile_monotonicity,
                "stress_top_active_excess": res.stress_top_active_excess,
                "neutralized_icir": res.neutralized_icir,
                "ic_retention_ratio": res.ic_retention_ratio,
                "lifecycle_state": res.lifecycle_state,
                "failed_gates": failed,
            }
        )

    summary_df = pd.DataFrame(rows, columns=summary_cols)
    return BatchAdmissionResult(
        results=results,
        summary=summary_df,
        main_pool=tuple(main_pool),
        gate_only=tuple(gate_only),
        entry_overlay=tuple(entry_overlay),
        rejected=tuple(rejected),
    )


def export_admitted_factors_manifest(
    batch: BatchAdmissionResult,
    output_path: str | Path | None = None,
    *,
    factor_compute_commit: str = "",
    factor_evaluation_commit: str = "",
    generated_at: str | None = None,
    default_horizon: int = 20,
) -> dict[str, Any]:
    """Export admitted factors (MAIN_POOL / GATE_ONLY / ENTRY_OVERLAY) as ``factor_manifest/1.0``.

    Consumed read-only by ``strategy-evaluation`` Gate 1 whitelist validation.

    Notes
    -----
    - ``gate6_pass`` is ``True`` only when at least one Gate 6 / tradability check is present
      and passed (preventing vacuous truth when Gate 6 was skipped).
    - ``best_horizon`` is a rounded half-life proxy (falling back to ``default_horizon`` when
      ``half_life_days`` is missing, non-finite, or ``< 1.0``).
    - When ``output_path`` is omitted, this function is purely in-memory; pass an explicit
      ``generated_at`` ISO timestamp for fully deterministic output. When ``output_path`` is
      provided, JSON is written atomically via temporary file + ``os.replace``.
    """
    fallback_horizon = validate_int(default_horizon, "default_horizon", min_value=1)
    factors_map: dict[str, dict[str, Any]] = {}
    for name, res in sorted(batch.results.items(), key=lambda kv: str(kv[0])):
        if not res.admitted or res.route == "REJECT":
            continue
        raw_dir = 1 if res.effective_direction is None else res.effective_direction
        if raw_dir not in (-1, 1):
            raise ValueError(
                f"Factor {name!r} has invalid effective_direction={raw_dir!r}; expected 1 or -1."
            )
        g6_checks = [
            g for g in res.gates if "gate6" in g.name.lower() or "tradab" in g.name.lower()
        ]
        gate6_ok = bool(g6_checks) and all(g.passed for g in g6_checks)
        if (
            res.half_life_days is not None
            and np.isfinite(res.half_life_days)
            and res.half_life_days >= 1.0
        ):
            best_h = int(round(float(res.half_life_days)))
        else:
            best_h = fallback_horizon
        factors_map[str(name)] = {
            "route": str(res.route),
            "direction": int(raw_dir),
            "best_horizon": best_h,
            "gate6_pass": bool(gate6_ok),
        }

    manifest: dict[str, Any] = {
        "schema_version": "factor_manifest/1.0",
        "factor_compute_commit": str(factor_compute_commit),
        "factor_evaluation_commit": str(factor_evaluation_commit),
        "generated_at": generated_at or datetime.now(UTC).isoformat(),
        "factors": factors_map,
    }
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(manifest, indent=2, ensure_ascii=False)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{out.name}.", suffix=".tmp", dir=str(out.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_name, out)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
    return manifest


__all__ = [
    "AdmissionGateCheck",
    "BatchAdmissionResult",
    "FactorAdmissionResult",
    "FactorLifecycleState",
    "FactorRouteDecision",
    "LifecycleStatusResult",
    "audit_factor_admission",
    "audit_factor_batch",
    "evaluate_factor_lifecycle",
    "export_admitted_factors_manifest",
]
