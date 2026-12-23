"""Pure factor return attribution (Fama-MacBeth WLS) and factor crowding diagnostics.

Pure NumPy/Pandas implementation with zero SciPy dependencies and 100% determinism.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from factor_evaluation._validate import (
    validate_and_reindex_eligible,
    validate_and_sort_time_series,
    validate_float,
    validate_int,
    validate_unique_axes,
)


@dataclass(frozen=True, slots=True)
class PureFactorReturnResult:
    """Result of cross-sectional WLS Fama-MacBeth pure factor return decomposition."""

    pure_returns: pd.Series
    raw_spread_returns: pd.Series
    style_returns: pd.DataFrame
    r_squared: pd.Series
    pure_mean_annualized: float
    pure_t_stat: float
    pure_sharpe: float
    raw_sharpe: float
    alpha_retention_ratio: float
    n_dates: int


@dataclass(frozen=True, slots=True)
class FactorCrowdingResult:
    """Time-series factor crowding diagnostics (activity spread & co-movement)."""

    crowding_score: pd.Series
    turnover_spread_z: pd.Series
    top_comovement_z: pd.Series
    is_crowded: pd.Series
    mean_crowding_score: float
    max_crowding_score: float
    crowded_fraction: float
    crowding_threshold: float


def _zscore_1d(x: np.ndarray) -> np.ndarray:
    xc = x - float(np.mean(x))
    sd = float(np.std(xc, ddof=0))
    if sd <= 1e-12:
        return np.zeros_like(xc)
    return xc / sd


def _const_safe_sharpe_and_t(vals: np.ndarray, periods_per_year: int) -> tuple[float, float, float]:
    n = int(vals.size)
    if n < 2:
        return 0.0, 0.0, 0.0
    mu = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1))
    ann = mu * periods_per_year
    if sd <= 1e-12:
        if mu > 1e-12:
            return math.inf, math.inf, ann
        if mu < -1e-12:
            return -math.inf, -math.inf, ann
        return 0.0, 0.0, ann
    t_stat = mu / (sd / math.sqrt(n))
    sharpe = (mu / sd) * math.sqrt(periods_per_year)
    return float(t_stat), float(sharpe), float(ann)


def pure_factor_returns(
    factor: pd.DataFrame,
    forward_returns: pd.DataFrame,
    style_exposures: dict[str, pd.DataFrame] | None = None,
    *,
    eligible: pd.DataFrame | None = None,
    weights: pd.DataFrame | None = None,
    periods_per_year: int = 252,
    min_cross_section: int = 20,
    ridge: float = 1e-6,
) -> PureFactorReturnResult:
    """Estimate pure idiosyncratic factor returns via cross-sectional WLS regression.

    On each date ``t``, solves the weighted cross-sectional regression:
        r_{i, t+1} = alpha_t + f_t * z_{factor, i, t} + sum_s b_{s, t} * z_{style_s, i, t} + eps_i

    where ``f_t`` is the pure factor return orthogonal to all provided style exposures
    (e.g. size, volatility, momentum, sector dummies).
    """
    ridge = validate_float(ridge, "ridge", min_value=0.0)
    periods_per_year = validate_int(periods_per_year, "periods_per_year", min_value=1)
    min_cross_section = validate_int(min_cross_section, "min_cross_section", min_value=2)
    factor = validate_and_sort_time_series(factor, "factor", allow_inf=True)
    forward_returns = validate_and_sort_time_series(forward_returns, "forward_returns")
    style_exposures = style_exposures or {}
    style_names = list(style_exposures.keys())
    style_exposures = {
        s_name: validate_and_sort_time_series(s_df, f"style_exposures[{s_name!r}]")
        for s_name, s_df in style_exposures.items()
    }
    if eligible is not None:
        validate_unique_axes(eligible, "eligible")
    if weights is not None:
        weights = validate_and_sort_time_series(weights, "weights")

    common_dates = factor.index.intersection(forward_returns.index)
    common_assets = factor.columns.intersection(forward_returns.columns)
    for s_df in style_exposures.values():
        common_dates = common_dates.intersection(s_df.index)
        common_assets = common_assets.intersection(s_df.columns)
    if eligible is not None:
        common_dates = common_dates.intersection(eligible.index)
        common_assets = common_assets.intersection(eligible.columns)
    if weights is not None:
        common_dates = common_dates.intersection(weights.index)
        common_assets = common_assets.intersection(weights.columns)

    common_dates = common_dates.sort_values()
    if len(common_dates) == 0 or len(common_assets) == 0:
        raise ValueError("No overlapping dates or assets for pure_factor_returns")

    f_arr = factor.reindex(index=common_dates, columns=common_assets).to_numpy(dtype=np.float64)
    r_arr = forward_returns.reindex(index=common_dates, columns=common_assets).to_numpy(
        dtype=np.float64
    )
    s_arrs = [
        style_exposures[s]
        .reindex(index=common_dates, columns=common_assets)
        .to_numpy(dtype=np.float64)
        for s in style_names
    ]
    if eligible is not None:
        elig_arr = validate_and_reindex_eligible(eligible, common_dates, common_assets, "eligible")
    else:
        elig_arr = np.ones((len(common_dates), len(common_assets)), dtype=bool)
    if weights is not None:
        w_arr = weights.reindex(index=common_dates, columns=common_assets).to_numpy(
            dtype=np.float64
        )
        if np.any(np.isfinite(w_arr) & (w_arr < 0.0)):
            raise ValueError("Parameter 'weights' must be non-negative.")
    else:
        w_arr = np.ones((len(common_dates), len(common_assets)), dtype=np.float64)

    t_len = len(common_dates)
    k_styles = len(style_names)
    pure_list = np.full(t_len, np.nan, dtype=np.float64)
    raw_list = np.full(t_len, np.nan, dtype=np.float64)
    r2_list = np.full(t_len, np.nan, dtype=np.float64)
    style_ret = np.full((t_len, k_styles), np.nan, dtype=np.float64)

    n_cols = 2 + k_styles  # intercept + target factor + styles
    min_obs = max(min_cross_section, n_cols + 5)

    for t in range(t_len):
        mask = elig_arr[t] & np.isfinite(f_arr[t]) & np.isfinite(r_arr[t]) & np.isfinite(w_arr[t])
        mask &= w_arr[t] > 0.0
        for s_mat in s_arrs:
            mask &= np.isfinite(s_mat[t])
        m = int(np.sum(mask))
        if m < min_obs:
            continue

        y = r_arr[t, mask]
        wt = w_arr[t, mask]
        wt = wt / float(np.sum(wt)) * float(m)
        sqrt_w = np.sqrt(wt)

        z_f = _zscore_1d(f_arr[t, mask])
        if float(np.std(z_f)) <= 1e-12:
            continue

        # Raw univariate WLS slope on target factor
        x_raw = np.column_stack([np.ones(m, dtype=np.float64), z_f])
        xw_raw = x_raw * sqrt_w[:, None]
        yw = y * sqrt_w
        beta_raw = np.linalg.lstsq(xw_raw, yw, rcond=None)[0]
        raw_list[t] = float(beta_raw[1])

        # Multivariate WLS with style controls
        cols = [np.ones(m, dtype=np.float64), z_f]
        for s_mat in s_arrs:
            cols.append(_zscore_1d(s_mat[t, mask]))
        x_full = np.column_stack(cols)
        xw = x_full * sqrt_w[:, None]

        # Unconditionally detect factor collinearity with intercept + styles (even when ridge > 0,
        # otherwise Ridge splits the style return 50/50 with a pure style proxy).
        if k_styles > 0:
            x_ctrl = np.column_stack([xw[:, 0], xw[:, 2:]])
            ctrl_coef = np.linalg.lstsq(x_ctrl, xw[:, 1], rcond=None)[0]
            f_resid = xw[:, 1] - x_ctrl @ ctrl_coef
            f_norm = float(np.linalg.norm(xw[:, 1]))
            if f_norm <= 1e-12 or float(np.linalg.norm(f_resid)) / f_norm <= 1e-8:
                # Target factor is spanned by style controls; pure slope is unidentifiable.
                continue

        if ridge == 0.0:
            if int(np.linalg.matrix_rank(xw)) < n_cols:
                continue
            beta = np.linalg.lstsq(xw, yw, rcond=None)[0]
        else:
            xtx = xw.T @ xw
            reg = np.eye(n_cols, dtype=np.float64) * ridge
            reg[0, 0] = 0.0  # do not shrink intercept
            try:
                beta = np.linalg.solve(xtx + reg, xw.T @ yw)
            except np.linalg.LinAlgError:
                beta = np.linalg.lstsq(xtx + reg, xw.T @ yw, rcond=None)[0]

        pure_list[t] = float(beta[1])
        if k_styles > 0:
            style_ret[t] = beta[2:]

        y_hat = x_full @ beta
        y_mean = float(np.average(y, weights=wt))
        ss_res = float(np.sum(wt * (y - y_hat) ** 2))
        ss_tot = float(np.sum(wt * (y - y_mean) ** 2))
        r2_list[t] = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    pure_s = pd.Series(pure_list, index=common_dates, name="pure_factor_return")
    raw_s = pd.Series(raw_list, index=common_dates, name="raw_factor_return")
    r2_s = pd.Series(r2_list, index=common_dates, name="r_squared")
    style_df = pd.DataFrame(style_ret, index=common_dates, columns=style_names)

    valid_pure = pure_s.dropna().to_numpy(dtype=np.float64)
    valid_raw = raw_s.dropna().to_numpy(dtype=np.float64)
    n_valid = int(valid_pure.size)

    pure_t, pure_sh, pure_ann = _const_safe_sharpe_and_t(valid_pure, periods_per_year)
    _, raw_sh, _ = _const_safe_sharpe_and_t(valid_raw, periods_per_year)

    if math.isfinite(pure_sh) and math.isfinite(raw_sh) and abs(raw_sh) > 1e-12:
        retention = float(pure_sh / raw_sh)
    elif pure_sh == raw_sh and math.isinf(pure_sh):
        retention = 1.0
    else:
        retention = math.nan if math.isinf(pure_sh) or math.isinf(raw_sh) else 0.0

    return PureFactorReturnResult(
        pure_returns=pure_s,
        raw_spread_returns=raw_s,
        style_returns=style_df,
        r_squared=r2_s,
        pure_mean_annualized=float(pure_ann),
        pure_t_stat=float(pure_t),
        pure_sharpe=float(pure_sh),
        raw_sharpe=float(raw_sh),
        alpha_retention_ratio=retention,
        n_dates=n_valid,
    )


def factor_crowding_metrics(
    factor: pd.DataFrame,
    *,
    activity: pd.DataFrame | None = None,
    returns: pd.DataFrame | None = None,
    eligible: pd.DataFrame | None = None,
    top_quantile: float = 0.20,
    z_window: int = 126,
    crowding_threshold: float = 1.5,
    min_cross_section: int = 20,
) -> FactorCrowdingResult:
    """Compute causal time-series factor crowding diagnostics.

    Combines two structural crowding signals strictly using past information:
    1. **Activity/Turnover Spread**: log-ratio of mean trading activity (e.g. turnover
       or dollar volume) in the top quantile vs the bottom quantile, standardized by its
       trailing rolling window.
    2. **Top-Quantile Co-Movement**: ratio of portfolio variance of the top-quantile
       basket to the mean individual variance (equivalent to average pairwise
       correlation / dispersion collapse), standardized by its trailing rolling window.
    """
    top_quantile = validate_float(top_quantile, "top_quantile", min_value=0.05, max_inclusive=0.45)
    crowding_threshold = validate_float(crowding_threshold, "crowding_threshold")
    if activity is None and returns is None:
        raise ValueError("At least one of activity or returns must be provided")
    z_window = validate_int(z_window, "z_window", min_value=2)
    min_cross_section = validate_int(min_cross_section, "min_cross_section", min_value=2)
    factor = validate_and_sort_time_series(factor, "factor")
    if activity is not None:
        activity = validate_and_sort_time_series(activity, "activity")
    if returns is not None:
        returns = validate_and_sort_time_series(returns, "returns")
    if eligible is not None:
        validate_unique_axes(eligible, "eligible")

    common_dates = factor.index
    common_assets = factor.columns
    if activity is not None:
        common_dates = common_dates.intersection(activity.index)
        common_assets = common_assets.intersection(activity.columns)
    if returns is not None:
        common_dates = common_dates.intersection(returns.index)
        common_assets = common_assets.intersection(returns.columns)
    if eligible is not None:
        common_dates = common_dates.intersection(eligible.index)
        common_assets = common_assets.intersection(eligible.columns)
    common_dates = common_dates.sort_values()
    if len(common_dates) == 0 or len(common_assets) == 0:
        raise ValueError("No overlapping dates or assets for factor_crowding_metrics")

    f_arr = factor.reindex(index=common_dates, columns=common_assets).to_numpy(dtype=np.float64)
    act_arr = (
        activity.reindex(index=common_dates, columns=common_assets).to_numpy(dtype=np.float64)
        if activity is not None
        else None
    )
    ret_arr = (
        returns.reindex(index=common_dates, columns=common_assets).to_numpy(dtype=np.float64)
        if returns is not None
        else None
    )
    elig_arr = (
        validate_and_reindex_eligible(eligible, common_dates, common_assets, "eligible")
        if eligible is not None
        else np.ones((len(common_dates), len(common_assets)), dtype=bool)
    )

    t_len = len(common_dates)
    raw_turn_spread = np.full(t_len, np.nan, dtype=np.float64)
    raw_comove = np.full(t_len, np.nan, dtype=np.float64)
    comove_lookback = 20

    for t in range(t_len):
        mask = elig_arr[t] & np.isfinite(f_arr[t])
        if int(np.sum(mask)) < min_cross_section:
            continue
        idx = np.flatnonzero(mask)
        vals = f_arr[t, idx]
        q_hi = float(np.quantile(vals, 1.0 - top_quantile))
        q_lo = float(np.quantile(vals, top_quantile))
        if q_hi > q_lo:
            top_idx = idx[vals >= q_hi]
            bot_idx = idx[vals <= q_lo]
        else:
            # Massive tie spans both quantile cutoffs: enforce strictly disjoint tails.
            top_cand = idx[vals > q_hi]
            bot_cand = idx[vals <= q_lo]
            if top_cand.size >= 3 and bot_cand.size >= 3:
                top_idx, bot_idx = top_cand, bot_cand
            else:
                top_cand2 = idx[vals >= q_hi]
                bot_cand2 = idx[vals < q_lo]
                if top_cand2.size >= 3 and bot_cand2.size >= 3:
                    top_idx, bot_idx = top_cand2, bot_cand2
                else:
                    continue

        if act_arr is not None and top_idx.size >= 3 and bot_idx.size >= 3:
            a_top = act_arr[t, top_idx]
            a_bot = act_arr[t, bot_idx]
            a_top = a_top[np.isfinite(a_top) & (a_top > 0.0)]
            a_bot = a_bot[np.isfinite(a_bot) & (a_bot > 0.0)]
            if a_top.size >= 3 and a_bot.size >= 3:
                raw_turn_spread[t] = float(np.log(np.mean(a_top) / np.mean(a_bot)))

        if ret_arr is not None and t >= comove_lookback - 1 and top_idx.size >= 4:
            sub = ret_arr[t - comove_lookback + 1 : t + 1, top_idx]
            # Keep assets with all finite returns in window
            good = np.all(np.isfinite(sub), axis=0)
            if int(np.sum(good)) >= 4:
                sub_g = sub[:, good]
                # Cross-sectional co-movement = Var(equal-weight basket) / mean(Var(asset_i))
                basket = np.mean(sub_g, axis=1)
                var_basket = float(np.var(basket, ddof=1))
                mean_var_i = float(np.mean(np.var(sub_g, axis=0, ddof=1)))
                if mean_var_i > 1e-12:
                    raw_comove[t] = float(np.clip(var_basket / mean_var_i, 0.0, 1.0))

    def _rolling_z(raw: np.ndarray) -> pd.Series:
        s = pd.Series(raw, index=common_dates)
        s_past = s.shift(1)
        min_p = min(z_window, max(20, z_window // 4))
        mu = s_past.rolling(z_window, min_periods=min_p).mean()
        sd = s_past.rolling(z_window, min_periods=min_p).std(ddof=1)
        z = (s - mu) / sd.replace(0.0, np.nan)
        return z

    turn_z = _rolling_z(raw_turn_spread).rename("turnover_spread_z")
    comove_z = _rolling_z(raw_comove).rename("top_comovement_z")

    components = [c for c in (turn_z, comove_z) if c.notna().any()]
    if len(components) == 2:
        score = pd.concat(components, axis=1).mean(axis=1).rename("crowding_score")
    elif len(components) == 1:
        score = components[0].rename("crowding_score")
    else:
        score = pd.Series(np.nan, index=common_dates, name="crowding_score")

    is_crowded = (score >= crowding_threshold).fillna(False).rename("is_crowded")
    valid = score.dropna()

    return FactorCrowdingResult(
        crowding_score=score,
        turnover_spread_z=turn_z,
        top_comovement_z=comove_z,
        is_crowded=is_crowded,
        mean_crowding_score=float(valid.mean()) if len(valid) > 0 else 0.0,
        max_crowding_score=float(valid.max()) if len(valid) > 0 else 0.0,
        crowded_fraction=float(is_crowded.mean()) if len(is_crowded) > 0 else 0.0,
        crowding_threshold=crowding_threshold,
    )


__all__ = [
    "FactorCrowdingResult",
    "PureFactorReturnResult",
    "factor_crowding_metrics",
    "pure_factor_returns",
]
