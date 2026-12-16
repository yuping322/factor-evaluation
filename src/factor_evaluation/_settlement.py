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
    v_total = cash_before + float(a_pre.sum())
    if not math.isfinite(v_total) or v_total <= 0.0:
        raise ArithmeticError(f"Pre-trade value V must be positive and finite, got {v_total}.")

    w_sum = float(target_weights.sum())
    a_sum = float(a_pre.sum())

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
        fee_at_v = buy_rate * float(np.maximum(diff_v, 0.0).sum()) + sell_rate * float(
            np.maximum(-diff_v, 0.0).sum()
        )
        if fee_at_v == 0.0:
            z_val = v_total
        else:
            # Monotone bisection on ratio = Z / V in [0, 1]
            # f(Z) = Z + b*B(Z) + c*S(Z) - V has f(0) < 0 and f(V) > 0, slope >= 1 - c > 0.
            lo = 0.0
            hi = 1.0
            z_val = v_total
            bisect_tol = BISECTION_RTOL * v_total
            for _ in range(MAX_BISECTION_STEPS):
                mid = 0.5 * (lo + hi)
                z_mid = mid * v_total
                diff = z_mid * target_weights - a_pre
                b_mid = float(np.maximum(diff, 0.0).sum())
                s_mid = float(np.maximum(-diff, 0.0).sum())
                residual = z_mid + buy_rate * b_mid + sell_rate * s_mid - v_total
                z_val = z_mid
                if abs(residual) <= bisect_tol or (hi - lo) <= _BISECTION_BRACKET_EPS:
                    break
                if residual < 0.0:
                    lo = mid
                else:
                    hi = mid

    a_post = z_val * target_weights
    trade_values = a_post - a_pre
    buy_arr = np.maximum(trade_values, 0.0)
    sell_arr = np.maximum(-trade_values, 0.0)

    buy_total = float(buy_arr.sum())
    sell_total = float(sell_arr.sum())
    symbol_fees = buy_rate * buy_arr + sell_rate * sell_arr
    fee_total = float(symbol_fees.sum())
    cash_after = z_val * (1.0 - w_sum)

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
