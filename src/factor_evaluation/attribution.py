"""Pure factor return attribution (Fama-MacBeth WLS) and factor crowding diagnostics.

Pure NumPy/Pandas implementation with zero SciPy dependencies and 100% determinism.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from factor_evaluation._groups import STD_TOL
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




def _safe_std_1d(x: np.ndarray, *, ddof: int = 0) -> float:
    n = int(x.size)
    if n <= ddof:
        return 0.0
    xc = x - float(np.mean(x))
    scale = float(np.max(np.abs(xc)))
    if not math.isfinite(scale) or scale <= 0.0:
        return 0.0
    xs = xc / scale
    return float(math.sqrt(float(np.dot(xs, xs)) / float(n - ddof)) * scale)


def _zscore_1d(x: np.ndarray) -> np.ndarray:
    xc = x - float(np.mean(x))
    sd = _safe_std_1d(x, ddof=0)
    if not math.isfinite(sd) or sd <= STD_TOL * max(1.0, abs(float(np.mean(x)))):
        return np.zeros_like(xc, dtype=np.float64)
    return xc / sd


def _const_safe_sharpe_and_t(vals: np.ndarray, periods_per_year: int) -> tuple[float, float, float]:
    n = int(vals.size)
    if n < 2:
        return 0.0, 0.0, 0.0
    mu = float(np.mean(vals))
    sd = _safe_std_1d(vals, ddof=1)
    ann = mu * periods_per_year
    if not math.isfinite(sd) or sd <= 1e-12 * max(1.0, abs(mu)):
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
    factor = validate_and_sort_time_series(factor, "factor", allow_inf=True, expected_type="dataframe")
    forward_returns = validate_and_sort_time_series(forward_returns, "forward_returns", expected_type="dataframe")
    style_exposures = style_exposures or {}
    style_names = list(style_exposures.keys())
    style_exposures = {
        s_name: validate_and_sort_time_series(s_df, f"style_exposures[{s_name!r}]", expected_type="dataframe")
        for s_name, s_df in style_exposures.items()
    }
    if eligible is not None:
        validate_unique_axes(eligible, "eligible")
    if weights is not None:
        weights = validate_and_sort_time_series(weights, "weights", expected_type="dataframe")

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

        if not np.all(np.isfinite(beta)):
            continue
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



__all__ = [
    "PureFactorReturnResult",
    "pure_factor_returns",
]
