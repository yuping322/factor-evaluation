"""Portfolio rebalance settlement solver with asymmetric linear costs and conservation checks."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

CONSERVATION_RTOL: float = 1e-12
BISECTION_RTOL: float = 1e-15
_BISECTION_BRACKET_EPS: float = 2.0 * float(np.finfo(np.float64).eps)
MAX_BISECTION_STEPS: int = 80


@dataclass(frozen=True, slots=True)
class RebalanceSettlement:
    """Result of solving a single group's rebalance at post-drift value V."""

    post_value_total: float
    post_values: np.ndarray
    cash_after: float
    buy_value: float
    sell_value: float
    fee: float
    trade_values: np.ndarray
    symbol_fees: np.ndarray


def solve_rebalance(
    a_pre: np.ndarray,
    cash_before: float,
    target_weights: np.ndarray,
    buy_rate: float,
    sell_rate: float,
    *,
    min_post_values: np.ndarray | None = None,
) -> RebalanceSettlement:
    """Solve Z + b * B(Z) + c * S(Z) = V on [0, V] and verify asset conservation.

    Parameters
    ----------
    a_pre : np.ndarray
        Pre-trade drifted stock market values (non-negative, length N).
    cash_before : float
        Pre-trade cash balance (non-negative).
    target_weights : np.ndarray
        Target post-trade portfolio weights (non-negative, sum is 0 or 1).
    buy_rate, sell_rate : float
        Linear transaction cost rates in ``[0, 1)``.
    """
    a_sum = float(a_pre.sum())
    v_total = cash_before + a_sum
    if not math.isfinite(v_total) or v_total <= 0.0:
        raise ArithmeticError(f"Pre-trade value V must be positive and finite, got {v_total}.")

    use_floor = min_post_values is not None and bool(np.any(min_post_values > 0.0))
    if not use_floor:
        w_sum = float(target_weights.sum())

        if buy_rate == 0.0 and sell_rate == 0.0:
            z_val = v_total
        elif w_sum == 0.0:
            # Full liquidation to cash: B(Z) = 0, S(Z) = a_sum
            z_val = v_total - sell_rate * a_sum
        elif a_sum == 0.0:
            # Entry from pure cash: S(Z) = 0, B(Z) = Z * w_sum
            z_val = v_total / (1.0 + buy_rate * w_sum)
        else:
            # Check Z = V first (handles zero-trade or zero-cost-direction cases)
            diff_v = v_total * target_weights - a_pre
            buy_mask = diff_v > 0.0
            b_v = float(diff_v[buy_mask].sum())
            s_v = float((-diff_v[~buy_mask]).sum())
            fee_at_v = buy_rate * b_v + sell_rate * s_v
            if fee_at_v == 0.0:
                z_val = v_total
            else:
                # f(Z) = Z + b*B(Z) + c*S(Z) - V is strictly increasing and piecewise linear
                # with slope f'(Z) = 1 + b * sum_{buy}(w) - c * sum_{sell}(w) >= 1 - c > 0.
                # Safeguarded piecewise-linear Newton converges in 1-3 iterations; falls back
                # to bisection if a Newton step leaves (lo, hi).
                lo = 0.0
                hi = v_total
                bisect_tol = BISECTION_RTOL * v_total
                # Exact linear step from Z = V using active buy/sell partition at Z = V
                slope_v = (
                    1.0
                    + buy_rate * float(target_weights[buy_mask].sum())
                    - sell_rate * float(target_weights[~buy_mask].sum())
                )
                z_cand = v_total - fee_at_v / slope_v if slope_v > 0.0 else 0.5 * v_total
                if not (lo < z_cand < hi):
                    z_cand = 0.5 * (lo + hi)
                z_val = z_cand

                for _ in range(MAX_BISECTION_STEPS):
                    diff = z_val * target_weights - a_pre
                    b_mask = diff > 0.0
                    b_mid = float(diff[b_mask].sum())
                    s_mid = float((-diff[~b_mask]).sum())
                    residual = z_val + buy_rate * b_mid + sell_rate * s_mid - v_total
                    if abs(residual) <= bisect_tol or (hi - lo) <= _BISECTION_BRACKET_EPS * v_total:
                        break
                    if residual < 0.0:
                        lo = z_val
                    else:
                        hi = z_val

                    slope = (
                        1.0
                        + buy_rate * float(target_weights[b_mask].sum())
                        - sell_rate * float(target_weights[~b_mask].sum())
                    )
                    z_next = z_val - residual / slope if slope > 0.0 else 0.5 * (lo + hi)
                    if not (lo < z_next < hi):
                        z_next = 0.5 * (lo + hi)
                    z_val = z_next

        a_post = z_val * target_weights
        cash_after = z_val * (1.0 - w_sum)
    else:
        # Fee-aware dollar-floor settlement:
        #   a_post(Z) = floor_vals + (Z - F) * delta_w,  Z in [F, V]
        # Guarantees a_post >= floor_vals (zero selling of sell-blocked positions even
        # when buy_rate/sell_rate > 0), cash_after >= 0, and exact Z + fee == V.
        assert min_post_values is not None
        floor_vals = np.minimum(np.maximum(min_post_values, 0.0), a_pre)
        f_total = float(floor_vals.sum())
        rem_v = max(0.0, v_total - f_total)
        if rem_v <= 1e-15 * v_total:
            delta_w = np.zeros_like(target_weights)
        else:
            excess_val = np.maximum(v_total * target_weights - floor_vals, 0.0)
            delta_w = excess_val / rem_v
            dw_sum = float(delta_w.sum())
            if dw_sum > 1.0 + 1e-12:
                delta_w = delta_w / dw_sum

        dw_sum = float(delta_w.sum())
        if buy_rate == 0.0 and sell_rate == 0.0:
            z_val = v_total
        elif dw_sum == 0.0:
            # Liquidate only non-floored holdings to cash
            z_val = v_total - sell_rate * max(0.0, a_sum - f_total)
        else:
            diff_v = floor_vals + (v_total - f_total) * delta_w - a_pre
            buy_mask = diff_v > 0.0
            b_v = float(diff_v[buy_mask].sum())
            s_v = float((-diff_v[~buy_mask]).sum())
            fee_at_v = buy_rate * b_v + sell_rate * s_v
            if fee_at_v == 0.0:
                z_val = v_total
            else:
                lo = f_total
                hi = v_total
                bisect_tol = BISECTION_RTOL * v_total
                slope_v = (
                    1.0
                    + buy_rate * float(delta_w[buy_mask].sum())
                    - sell_rate * float(delta_w[~buy_mask].sum())
                )
                z_cand = v_total - fee_at_v / slope_v if slope_v > 0.0 else 0.5 * (lo + hi)
                if not (lo < z_cand < hi):
                    z_cand = 0.5 * (lo + hi)
                z_val = z_cand

                for _ in range(MAX_BISECTION_STEPS):
                    diff = floor_vals + (z_val - f_total) * delta_w - a_pre
                    b_mask = diff > 0.0
                    b_mid = float(diff[b_mask].sum())
                    s_mid = float((-diff[~b_mask]).sum())
                    residual = z_val + buy_rate * b_mid + sell_rate * s_mid - v_total
                    if abs(residual) <= bisect_tol or (hi - lo) <= _BISECTION_BRACKET_EPS * v_total:
                        break
                    if residual < 0.0:
                        lo = z_val
                    else:
                        hi = z_val

                    slope = (
                        1.0
                        + buy_rate * float(delta_w[b_mask].sum())
                        - sell_rate * float(delta_w[~b_mask].sum())
                    )
                    z_next = z_val - residual / slope if slope > 0.0 else 0.5 * (lo + hi)
                    if not (lo < z_next < hi):
                        z_next = 0.5 * (lo + hi)
                    z_val = z_next

        a_post = floor_vals + max(0.0, z_val - f_total) * delta_w
        cash_after = max(0.0, z_val - f_total) * (1.0 - dw_sum)
    trade_values = a_post - a_pre
    buy_arr = np.maximum(trade_values, 0.0)
    sell_arr = np.maximum(-trade_values, 0.0)

    buy_total = float(buy_arr.sum())
    sell_total = float(sell_arr.sum())
    symbol_fees = buy_rate * buy_arr + sell_rate * sell_arr
    fee_total = float(symbol_fees.sum())

    # Conservation checks
    tol = CONSERVATION_RTOL * v_total
    eq_residual = abs(z_val + fee_total - v_total)
    cash_residual = abs(cash_after - (cash_before + sell_total - buy_total - fee_total))
    asset_residual = abs((float(a_post.sum()) + cash_after) - (v_total - fee_total))

    if (
        not math.isfinite(z_val)
        or not math.isfinite(fee_total)
        or eq_residual > tol
        or cash_residual > tol
        or asset_residual > tol
    ):
        raise ArithmeticError(
            "Rebalance settlement violated conservation tolerance: "
            f"eq_res={eq_residual:.3e}, cash_res={cash_residual:.3e}, "
            f"asset_res={asset_residual:.3e}, tol={tol:.3e}."
        )

    return RebalanceSettlement(
        post_value_total=z_val,
        post_values=a_post,
        cash_after=cash_after,
        buy_value=buy_total,
        sell_value=sell_total,
        fee=fee_total,
        trade_values=trade_values,
        symbol_fees=symbol_fees,
    )
