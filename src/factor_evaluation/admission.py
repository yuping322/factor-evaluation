"""6-gate factor admission funnel, batch deduplication, and rolling OOS lifecycle state machine.

Pure NumPy/Pandas implementation with zero SciPy dependencies and 100% determinism.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from factor_evaluation.orthogonality import factor_correlation_matrix
from factor_evaluation.performance import summarize_portfolios
from factor_evaluation.portfolios import factor_portfolios
from factor_evaluation.research import discrete_half_life, signal_quality

FactorLifecycleState = Literal["ACTIVE", "WATCHLIST", "DORMANT", "RETIRED"]
FactorRouteDecision = Literal["MAIN_POOL", "GATE_ONLY", "ENTRY_OVERLAY", "REJECT"]


@dataclass(frozen=True)
class LifecycleStatusResult:
    """Rolling out-of-sample factor lifecycle state and audit trail."""

    current_state: FactorLifecycleState
    state_history: pd.Series
    trailing_12m_ic: float
    trailing_12m_ir: float
    trailing_24m_ic: float
    trailing_24m_ir: float
    consecutive_weak_months: int


@dataclass(frozen=True)
class AdmissionGateCheck:
    """Single hard admission gate outcome."""

    name: str
    passed: bool
    metric_value: float
    threshold: float
    detail: str


@dataclass(frozen=True)
class FactorAdmissionResult:
    """Unified 6-gate hard factor admission decision and routing report."""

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


@dataclass(frozen=True)
class BatchAdmissionResult:
    """Joint multi-factor admission result with greedy intra-batch deduplication."""

    results: dict[str, FactorAdmissionResult]
    summary: pd.DataFrame
    main_pool: tuple[str, ...]
    gate_only: tuple[str, ...]
    entry_overlay: tuple[str, ...]
    rejected: tuple[str, ...]


def evaluate_factor_lifecycle(
    ic_series: pd.Series,
    *,
    watchlist_months: int = 12,
    retire_months: int = 24,
    min_ic: float = 0.0,
    min_ir: float = 0.25,
    periods_per_month: int = 21,
) -> LifecycleStatusResult:
    """Evaluate a factor's causal rolling OOS lifecycle state.

    Rules (evaluated strictly on past observations up to each date):
    - ``ACTIVE``: trailing ``watchlist_months`` window has mean IC > ``min_ic`` and
      annualized IR >= ``min_ir``.
    - ``WATCHLIST``: trailing ``watchlist_months`` fails threshold, but trailing
      ``retire_months`` has not yet failed continuously.
    - ``DORMANT``: trailing ``watchlist_months`` IC <= ``min_ic`` while 24m IR < ``min_ir``,
      weight reduced toward zero without hard deletion.
    - ``RETIRED``: trailing ``retire_months`` (24m) window fails AND trailing
      ``watchlist_months`` also fails.
    """
    if watchlist_months < 1 or retire_months <= watchlist_months:
        raise ValueError("Require 1 <= watchlist_months < retire_months")
    if periods_per_month < 1:
        raise ValueError("periods_per_month must be >= 1")

    clean = ic_series.dropna().astype(np.float64)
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
    ann_scale = np.sqrt(12.0 * periods_per_month)

    roll12_mean = clean.rolling(w12, min_periods=max(5, periods_per_month)).mean()
    roll12_std = clean.rolling(w12, min_periods=max(5, periods_per_month)).std(ddof=1)
    roll12_ir = (roll12_mean / roll12_std.replace(0.0, np.nan)) * ann_scale

    roll24_mean = clean.rolling(w24, min_periods=max(10, w12)).mean()
    roll24_std = clean.rolling(w24, min_periods=max(10, w12)).std(ddof=1)
    roll24_ir = (roll24_mean / roll24_std.replace(0.0, np.nan)) * ann_scale

    states: list[FactorLifecycleState] = []
    for idx in range(len(clean)):
        m12 = float(roll12_mean.iloc[idx]) if np.isfinite(roll12_mean.iloc[idx]) else 0.0
        ir12 = float(roll12_ir.iloc[idx]) if np.isfinite(roll12_ir.iloc[idx]) else 0.0
        has_24 = idx + 1 >= w24 and np.isfinite(roll24_mean.iloc[idx])
        m24 = float(roll24_mean.iloc[idx]) if has_24 else m12
        ir24 = float(roll24_ir.iloc[idx]) if (has_24 and np.isfinite(roll24_ir.iloc[idx])) else ir12

        ok12 = (m12 > min_ic) and (ir12 >= min_ir)
        ok24 = (m24 > min_ic) and (ir24 >= min_ir)

        if idx + 1 < w12:
            state: FactorLifecycleState = "ACTIVE" if m12 > min_ic else "WATCHLIST"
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
    last_ir12 = float(roll12_ir.iloc[-1]) if np.isfinite(roll12_ir.iloc[-1]) else 0.0
    last_m24 = float(roll24_mean.iloc[-1]) if np.isfinite(roll24_mean.iloc[-1]) else last_m12
    last_ir24 = float(roll24_ir.iloc[-1]) if np.isfinite(roll24_ir.iloc[-1]) else last_ir12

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
) -> pd.Series:
    f_masked = factor.where(eligible)
    r_masked = fwd_ret.where(eligible)
    return f_masked.rank(axis=1).corrwith(r_masked.rank(axis=1), axis=1).dropna()


def _spearman_monotonicity(values: np.ndarray) -> float:
    """Compute Spearman rank correlation of a 1D quantile metric vector vs [1..Q] (pure NumPy)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 2 or not np.all(np.isfinite(arr)):
        return float("nan")
    ranks_x = np.arange(1, arr.size + 1, dtype=np.float64)
    ranks_y = pd.Series(arr).rank(method="average").to_numpy(dtype=np.float64)
    dx = ranks_x - ranks_x.mean()
    dy = ranks_y - ranks_y.mean()
    denom = float(np.sqrt(np.sum(dx * dx) * np.sum(dy * dy)))
    if denom <= 1e-15:
        return 0.0
    return float(np.sum(dx * dy) / denom)


def _evaluate_long_only_gate(
    factor_oriented: pd.DataFrame,
    close: pd.DataFrame,
    eligible: pd.DataFrame,
    *,
    primary_horizon: int,
    rebalance_every: int,
    n_groups: int,
    buy_cost_bps: float,
    sell_cost_bps: float,
    periods_per_year: int = 252,
) -> tuple[float, float, float, float, float, tuple[float, ...]]:
    """Run canonical net-of-cost quantile portfolios and extract long-only diagnostics.

    Returns ``(top_cagr, top_active_excess, bottom_active_excess, ls_spread,
    monotonicity, group_cagrs)``.
    """
    asset_returns = close.pct_change(fill_method=None)
    # Drop the leading all-NaN return row so factor_portfolios sees clean aligned returns
    valid_dates = asset_returns.index[1:]
    if len(valid_dates) < max(20, primary_horizon + 2):
        nan = float("nan")
        return nan, nan, nan, nan, nan, ()

    f_sub = factor_oriented.reindex(index=valid_dates)
    r_sub = asset_returns.reindex(index=valid_dates)
    e_sub = eligible.reindex(index=valid_dates).fillna(False).astype(bool)
    bench = r_sub.where(e_sub).mean(axis=1).fillna(0.0)
    decision_dates = pd.DatetimeIndex(valid_dates[::rebalance_every])
    if len(decision_dates) < 2:
        nan = float("nan")
        return nan, nan, nan, nan, nan, ()

    pf = factor_portfolios(
        f_sub,
        asset_returns=r_sub,
        eligible=e_sub,
        decision_dates=decision_dates,
        entry_shift=1,
        groups=n_groups,
        min_members=max(2, n_groups),
        direction="high",
        benchmark_returns=bench,
        buy_cost_bps=buy_cost_bps,
        sell_cost_bps=sell_cost_bps,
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

    # Annualize benchmark total return over the exact same portfolio holding period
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
    min_coverage: float = 0.70,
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
) -> FactorAdmissionResult:
    """Run the unified 6-gate hard admission funnel for a candidate factor.

    Gates
    -----
    1. **Coverage & PIT Eligibility**: mean cross-sectional coverage >= ``min_coverage``.
    2. **Non-Overlapping OOS Predictive Power & Half-Split Consistency**:
       non-overlapping ``primary_horizon``-day Rank ICIR >= ``min_icir`` (strictly
       enforcing ``direction`` when explicitly provided) AND first-half / second-half
       mean IC share the same sign matching ``effective_direction``.
    3. **Decay & Half-Life Routing**: evaluates delayed 1-day IC decay across lags
       ``(1, 5, 10, 20)`` via ``discrete_half_life``; factors with half-life <
       ``min_half_life_days`` cannot enter ``MAIN_POOL`` (routed to ``ENTRY_OVERLAY``
       if short-horizon non-overlapping ICIR >= ``min_icir``, else ``REJECT``).
    4. **Low-Correlation & Incremental Value**: max abs cross-sectional correlation
       against ``existing_library`` < ``max_library_corr`` (and optional
       ``incremental_sharpe_delta >= 0`` if supplied).
    5. **OOS Lifecycle Health**: trailing 12m/24m lifecycle state must not be ``RETIRED``.
    6. **Net Long-Only Tradability & Quantile Monotonicity** (when ``require_long_only=True``):
       runs canonical ``factor_portfolios`` + ``summarize_portfolios`` net of
       ``buy_cost_bps`` / ``sell_cost_bps``; requires top-quantile active excess >=
       ``min_top_active_excess``, top-minus-bottom net spread >= ``min_long_short_spread``,
       and quantile Spearman monotonicity >= ``min_monotonicity``. Factors that pass
       Gates 1-5 but fail Gate 6 while showing strong bottom-quantile avoidance
       (``bottom_active_excess <= -min_gate_short_avoidance``) are routed to
       ``GATE_ONLY`` (risk/landmine filter rather than long-only alpha).
    """
    common_dates = factor.index.intersection(close.index).intersection(eligible.index).sort_values()
    common_assets = factor.columns.intersection(close.columns).intersection(eligible.columns)
    if len(common_dates) == 0 or len(common_assets) == 0:
        raise ValueError("No overlapping dates or assets across factor, close, and eligible")

    f_al = factor.reindex(index=common_dates, columns=common_assets)
    c_al = close.reindex(index=common_dates, columns=common_assets)
    e_al = eligible.reindex(index=common_dates, columns=common_assets).fillna(False).astype(bool)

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

    # Gate 2: Non-overlapping primary_horizon Rank ICIR + half-split sign consistency
    fwd_primary = c_al.shift(-primary_horizon) / c_al - 1.0
    daily_ic = _daily_rank_ic(f_al, fwd_primary, e_al)
    non_overlap = daily_ic.iloc[::primary_horizon]

    if len(non_overlap) >= 4:
        no_mean = float(non_overlap.mean())
        no_std = float(non_overlap.std(ddof=1))
        ann_factor = np.sqrt(252.0 / float(primary_horizon))
        no_icir = (no_mean / no_std) * ann_factor if no_std > 1e-12 else 0.0
        mid = len(non_overlap) // 2
        first_ic = float(non_overlap.iloc[:mid].mean())
        second_ic = float(non_overlap.iloc[mid:].mean())
        same_sign = bool((first_ic * second_ic) > 0.0)
    else:
        no_icir = 0.0
        first_ic = 0.0
        second_ic = 0.0
        same_sign = False

    effective_direction: Literal[1, -1] = (
        direction if direction is not None else (1 if no_icir >= 0.0 else -1)
    )
    signed_no_icir = float(no_icir * float(effective_direction))
    dir_consistent = (
        True
        if direction is None
        else bool((first_ic * float(direction) > 0.0) and (second_ic * float(direction) > 0.0))
    )
    g2_pass = bool(signed_no_icir >= min_icir and same_sign and dir_consistent)
    g2 = AdmissionGateCheck(
        name="gate2_predictive_power",
        passed=g2_pass,
        metric_value=signed_no_icir,
        threshold=min_icir,
        detail=(
            f"non-overlap {primary_horizon}d signed_ICIR={signed_no_icir:+.3f} "
            f"(dir={effective_direction:+d}), H1_IC={first_ic:+.4f}, "
            f"H2_IC={second_ic:+.4f}, same_sign={same_sign}"
        ),
    )

    # Gate 3: Delayed 1-day IC decay curve & half-life
    daily_ret_1d = c_al.shift(-1) / c_al - 1.0
    lag_grid = sorted(set((1,) + tuple(horizons) + (primary_horizon,)))
    delayed_ics: dict[int, float] = {}
    for lag in lag_grid:
        shifted_ret = daily_ret_1d.shift(-(lag - 1)) if lag > 1 else daily_ret_1d
        ic_l = _daily_rank_ic(f_al, shifted_ret, e_al)
        delayed_ics[lag] = float(ic_l.mean()) if len(ic_l) > 0 else 0.0

    hl_direction: Literal[1, -1] = (
        direction if direction is not None else (1 if delayed_ics[1] >= 0.0 else -1)
    )
    hl_res = discrete_half_life(
        delayed_ics,
        direction=hl_direction,
        allow_interpolation=True,
    )
    if hl_res.half_life is not None and np.isfinite(hl_res.half_life):
        hl_days = float(hl_res.half_life)
    elif hl_res.reason == "NOT_REACHED":
        hl_days = float(max(lag_grid))
    else:
        hl_days = 0.0

    # Short-horizon non-overlapping ICIR + half-split sign consistency for ENTRY_OVERLAY
    short_h = min(horizons)
    fwd_short = c_al.shift(-short_h) / c_al - 1.0
    short_no = _daily_rank_ic(f_al, fwd_short, e_al).iloc[::short_h]
    if len(short_no) >= 4 and float(short_no.std(ddof=1)) > 1e-12:
        raw_short_icir = (
            float(short_no.mean()) / float(short_no.std(ddof=1)) * np.sqrt(252.0 / float(short_h))
        )
        short_icir = (
            float(raw_short_icir * float(direction))
            if direction is not None
            else abs(raw_short_icir)
        )
        s_mid = len(short_no) // 2
        s_first = float(short_no.iloc[:s_mid].mean())
        s_second = float(short_no.iloc[s_mid:].mean())
        short_same_sign = bool((s_first * s_second) > 0.0)
        short_dir_consistent = (
            True
            if direction is None
            else bool((s_first * float(direction) > 0.0) and (s_second * float(direction) > 0.0))
        )
    else:
        short_icir = 0.0
        short_same_sign = False
        short_dir_consistent = False

    g3_pass = bool(hl_days >= min_half_life_days)
    g3 = AdmissionGateCheck(
        name="gate3_half_life",
        passed=g3_pass,
        metric_value=hl_days,
        threshold=min_half_life_days,
        detail=(
            f"half_life={hl_days:.1f}d (min {min_half_life_days:.1f}d), "
            f"short_{short_h}d_ICIR={short_icir:.3f}"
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
        combined = dict(other_lib)
        combined[factor_name] = f_al
        c_res = factor_correlation_matrix(
            combined,
            eligible=e_al,
            method="spearman",
            corr_threshold=max_library_corr,
        )
        max_corr = float(c_res.max_abs_correlation.get(factor_name, 0.0))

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

    # Gate 5: Lifecycle health (oriented by effective_direction)
    oriented_ic = daily_ic * float(effective_direction)
    lc = evaluate_factor_lifecycle(
        oriented_ic,
        periods_per_month=periods_per_month,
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
    group_cagrs: tuple[float, ...] = ()
    gates_list: list[AdmissionGateCheck] = [g1, g2, g3, g4, g5]

    if require_long_only:
        reb = primary_horizon if rebalance_every is None else rebalance_every
        f_oriented = f_al * float(effective_direction)
        top_cagr, top_active, bot_active, ls_spread, mono, group_cagrs = _evaluate_long_only_gate(
            f_oriented,
            c_al,
            e_al,
            primary_horizon=primary_horizon,
            rebalance_every=reb,
            n_groups=n_groups,
            buy_cost_bps=buy_cost_bps,
            sell_cost_bps=sell_cost_bps,
        )
        g6_pass = bool(
            np.isfinite(top_active)
            and np.isfinite(ls_spread)
            and np.isfinite(mono)
            and top_active >= min_top_active_excess
            and ls_spread >= min_long_short_spread
            and mono >= min_monotonicity
        )
        g6 = AdmissionGateCheck(
            name="gate6_long_only_tradability",
            passed=g6_pass,
            metric_value=top_active if np.isfinite(top_active) else float("nan"),
            threshold=min_top_active_excess,
            detail=(
                f"Q{n_groups}_active={top_active:+.2%}, Q1_active={bot_active:+.2%}, "
                f"LS_spread={ls_spread:+.2%}, mono={mono:.2f} "
                f"(min_active={min_top_active_excess:+.1%}, min_LS={min_long_short_spread:+.1%}, "
                f"min_mono={min_monotonicity:.2f})"
            ),
        )
        gates_list.append(g6)
    else:
        g6_pass = True

    base_5_pass = g1_pass and g2_pass and g3_pass and g4_pass and g5_pass
    gate_only_ok = bool(
        require_long_only
        and base_5_pass
        and (not g6_pass)
        and np.isfinite(bot_active)
        and bot_active <= -min_gate_short_avoidance
    )

    if base_5_pass and g6_pass:
        route: FactorRouteDecision = "MAIN_POOL"
        admitted = True
    elif gate_only_ok:
        route = "GATE_ONLY"
        admitted = True
    elif (
        g1_pass
        and g4_pass
        and g5_pass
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
    )


def audit_factor_batch(
    candidates: dict[str, pd.DataFrame],
    close: pd.DataFrame,
    *,
    eligible: pd.DataFrame,
    existing_library: dict[str, pd.DataFrame] | None = None,
    primary_horizon: int = 20,
    **audit_kwargs: Any,
) -> BatchAdmissionResult:
    """Audit multiple candidate factors jointly with greedy priority-ordered deduplication.

    Candidates are ranked by their non-overlapping ``primary_horizon`` ``|ICIR|``
    (descending, deterministic tie-break by factor name) and evaluated sequentially
    against ``existing_library`` plus all candidates already admitted to ``MAIN_POOL``
    in the same batch. This prevents near-duplicate candidates in a single research
    batch from simultaneously passing Gate 4.
    """
    if not candidates:
        empty_summary = pd.DataFrame(
            columns=[
                "factor_name",
                "route",
                "admitted",
                "effective_direction",
                "non_overlapping_icir",
                "half_life_days",
                "max_library_corr",
                "top_group_cagr",
                "top_active_excess",
                "bottom_active_excess",
                "long_short_spread",
                "quantile_monotonicity",
                "lifecycle_state",
                "failed_gates",
            ]
        )
        return BatchAdmissionResult(
            results={},
            summary=empty_summary,
            main_pool=(),
            gate_only=(),
            entry_overlay=(),
            rejected=(),
        )

    # 1. Pre-score non-overlapping |ICIR| to establish deterministic greedy dedup priority
    priorities: list[tuple[float, str]] = []
    fwd_primary = close.shift(-primary_horizon) / close - 1.0
    for name, f_df in candidates.items():
        common_dates = f_df.index.intersection(close.index).intersection(eligible.index).sort_values()
        common_assets = f_df.columns.intersection(close.columns).intersection(eligible.columns)
        if len(common_dates) == 0 or len(common_assets) == 0:
            priorities.append((0.0, name))
            continue
        f_al = f_df.reindex(index=common_dates, columns=common_assets)
        r_al = fwd_primary.reindex(index=common_dates, columns=common_assets)
        e_al = eligible.reindex(index=common_dates, columns=common_assets).fillna(False).astype(bool)
        no_ic = _daily_rank_ic(f_al, r_al, e_al).iloc[::primary_horizon]
        if len(no_ic) >= 4 and float(no_ic.std(ddof=1)) > 1e-12:
            icir = abs(
                float(no_ic.mean()) / float(no_ic.std(ddof=1)) * np.sqrt(252.0 / float(primary_horizon))
            )
        else:
            icir = 0.0
        priorities.append((icir, name))

    ordered_names = [name for _, name in sorted(priorities, key=lambda item: (-item[0], item[1]))]

    # 2. Sequential greedy audit adding each MAIN_POOL winner to the active library
    active_library: dict[str, pd.DataFrame] = dict(existing_library) if existing_library else {}
    results: dict[str, FactorAdmissionResult] = {}
    main_pool: list[str] = []
    gate_only: list[str] = []
    entry_overlay: list[str] = []
    rejected: list[str] = []
    rows: list[dict[str, Any]] = []

    for name in ordered_names:
        res = audit_factor_admission(
            name,
            candidates[name],
            close,
            eligible=eligible,
            existing_library=active_library if active_library else None,
            primary_horizon=primary_horizon,
            **audit_kwargs,
        )
        results[name] = res
        if res.route == "MAIN_POOL":
            main_pool.append(name)
            active_library[name] = candidates[name]
        elif res.route == "GATE_ONLY":
            gate_only.append(name)
        elif res.route == "ENTRY_OVERLAY":
            entry_overlay.append(name)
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
                "half_life_days": res.half_life_days,
                "max_library_corr": res.max_library_corr,
                "top_group_cagr": res.top_group_cagr,
                "top_active_excess": res.top_active_excess,
                "bottom_active_excess": res.bottom_active_excess,
                "long_short_spread": res.long_short_spread,
                "quantile_monotonicity": res.quantile_monotonicity,
                "lifecycle_state": res.lifecycle_state,
                "failed_gates": failed,
            }
        )

    summary_df = pd.DataFrame(rows)
    return BatchAdmissionResult(
        results=results,
        summary=summary_df,
        main_pool=tuple(main_pool),
        gate_only=tuple(gate_only),
        entry_overlay=tuple(entry_overlay),
        rejected=tuple(rejected),
    )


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
]
