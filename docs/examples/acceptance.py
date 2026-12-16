"""v1 contract examples. Reference mode needs NumPy and pandas only."""

from __future__ import annotations

import argparse
import math
import sys
from fractions import Fraction as F

import numpy as np
import pandas as pd


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12, equal_nan=True)


def panels():
    days = pd.bdate_range("2024-01-02", periods=4, name="date")
    symbols = pd.Index(list("ABCD"), name="symbol")
    x = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]] * 4, index=days, columns=symbols)
    # Labels for t are also the single-period returns ending at t+1.
    y = (
        pd.DataFrame(
            [[1, 2, 3, 4], [4, 3, 2, 1], [1, 3, 2, 4], [np.nan] * 4],
            index=days,
            columns=symbols,
        )
        / 100
    )
    return (
        x,
        y,
        x.notna(),
        y.shift(1),
        pd.Series([np.nan, 0.01, 0.02, 0.03], index=days),
    )


def reference():
    x, y, _, r, bench = panels()
    # Three rank permutations without ties. Spearman via rank distances.
    ranks = y.iloc[:3].rank(axis=1)
    ic = 1 - 6 * ((x.iloc[:3] - ranks) ** 2).sum(axis=1) / (4 * (4**2 - 1))
    close(ic, [1.0, -1.0, 0.8])
    close(
        [ic.mean(), ic.std(), ic.mean() / ic.std(), (ic > 0).mean()],
        [4 / 15, math.sqrt(91 / 75), 0.24209101306752095, 2 / 3],
    )
    close(ic.mean() / math.sqrt(ic.var(ddof=0) / 3), 0.5135525910130956)
    low, high = y.iloc[:3, :2].mean(axis=1), y.iloc[:3, 2:].mean(axis=1)
    close(high - low, [0.02, -0.02, 0.01])
    close((high - low).mean(), 1 / 300)
    # No rebalance for three periods, equal initial capital per member.
    wealth = (1 + r.iloc[1:]).prod()
    close(
        wealth.iloc[2:].mean(),
        float((F(103 * 102 * 102, 10**6) + F(104 * 101 * 104, 10**6)) / 2),
    )
    close((1 + bench.iloc[1:]).prod(), 1.061106)
    close((1 + high).prod(), 1.08204075)
    # Buy from cash, sell to cash, and rotate fully from one security to another.
    b, c = F(1, 1000), F(2, 1000)
    z = 1 / (1 + b)
    close(float(z), 1 / 1.001)
    close(float(z * (1 - c)), 0.998 / 1.001)
    rotated = z * (1 - c) / (1 + b)
    assert rotated + b * rotated + c * z == z
    close(float(rotated), 0.998 / 1.001**2)
    assert F(6, 10) - F(11, 20) == F(11, 20) - F(5, 10) == F(1, 20)
    close([1.1**3 - 1, 1.21**2 - 1], [0.331, 0.4641])
    return ic, high, low


def check_package():
    from factor_evaluation import evaluate, factor_portfolios, summarize_portfolios

    x, y, pool, r, bench = panels()
    original = [v.copy(deep=True) for v in (x, y, pool, r, bench)]
    ic, high, low = reference()
    opts = {
        "eligible": pool,
        "entry_shift": 0,
        "horizon": 1,
        "method": "rank",
        "min_observations": 4,
        "min_dates": 3,
        "groups": 2,
        "nw_lags": 0,
    }
    s = evaluate(x, forward_returns=y, **opts)
    close(s.daily.ic, [*ic, np.nan])
    close(s.daily.spread, [*(high - low), np.nan])
    close(s.daily.n_pairs, [4, 4, 4, 0])
    close(
        [s.summary.ic_mean, s.summary.ic_ir, s.summary.nw_t, s.summary.nw_p],
        [4 / 15, 0.24209101306752095, 0.5135525910130956, 0.6586719256068556],
    )
    assert s.summary.n_dates == 4 and s.summary.n_ic == s.summary.n_spread == 3
    assert s.parameters.method_version == "1.0"
    day = x.index[2]
    incomplete = y.copy()
    incomplete.loc[day, "D"] = np.nan
    a = evaluate(x, forward_returns=incomplete, **opts)
    assert a.summary.n_ic == a.summary.n_spread == 2
    assert a.summary.ic_reason == "TOO_FEW_DATES" and np.isnan(a.summary.ic_mean)
    a = evaluate(x, forward_returns=incomplete, **(opts | {"min_observations": 3}))
    assert a.summary.n_ic == 3 and a.summary.n_spread == 2
    assert a.by_group.loc[(day, 2), "reason"] == "MISSING_LABEL"
    close(a.by_group.loc[(day, 2), ["n_members", "n_returns"]].astype(float), [2, 1])
    tied = x.copy()
    tied.iloc[0] = [1, 2, 2, 3]
    a = evaluate(tied, forward_returns=y, **opts)
    close(a.by_group.loc[x.index[0], "n_members"], [1, 3])
    try:
        evaluate(x, forward_returns=y.iloc[:, ::-1], **opts)
    except ValueError:
        pass
    else:
        raise AssertionError("misaligned input accepted")

    popts = {
        "asset_returns": r,
        "eligible": pool,
        "decision_dates": x.index[:3],
        "entry_shift": 0,
        "groups": 2,
        "min_members": 2,
        "direction": "high",
        "benchmark_returns": bench,
        "buy_cost_bps": 0.0,
        "sell_cost_bps": 0.0,
    }

    def path(factor=x, **kwargs):
        return factor_portfolios(factor, **(popts | kwargs))

    def summary(p):
        return summarize_portfolios(
            p, periods_per_year=252, risk_free_annual=0.0, min_periods=2
        )

    p = path()
    top = p.groups.xs(2, level="group")
    close(top.net_return, [0.0, *high])
    close(p.relative.high_minus_low, [0.0, *(high - low)])
    close(p.relative.selected_active, [0.0, 0.025, -0.005, 0.0])
    close(p.relative.selected_relative_nav.iloc[-1], (1 + high).prod() / 1.061106)
    close(summary(p).loc[2, "total_return"], (1 + high).prod() - 1)
    hold = path(decision_dates=x.index[:1])
    target = (1 + r.iloc[1:]).prod() - 1
    y3 = y.copy() * np.nan
    y3.iloc[0] = target
    multi = evaluate(x, forward_returns=y3, **(opts | {"horizon": 3, "nw_lags": 2}))
    for g in (1, 2):
        close(
            hold.groups.loc[(x.index[-1], g), "gross_nav"] - 1,
            multi.by_group.loc[(x.index[0], g), "mean_return"],
        )
    drift = r * 0
    drift.iloc[1, 2] = 0.20
    p = path(asset_returns=drift)
    close(
        p.groups.loc[(x.index[1], 2), ["buy_value", "sell_value"]].astype(float),
        [0.05, 0.05],
    )
    swapped = x.copy()
    swapped.iloc[1] = [4.0, 3.0, 2.0, 1.0]
    p = path(
        swapped,
        asset_returns=r * 0,
        decision_dates=x.index[:2],
        buy_cost_bps=10.0,
        sell_cost_bps=20.0,
    )
    close(p.groups.xs(2, level="group").net_nav.iloc[:2], [1 / 1.001, 0.998 / 1.001**2])
    close(summary(p).loc[2, "max_drawdown"], 0.998 / 1.001**2 - 1)
    bad = r.copy()
    bad.iloc[1, 3] = np.nan
    p = path(asset_returns=bad)
    assert p.groups.loc[(x.index[1], 2), "reason"] == "MISSING_HELD_RETURN"
    assert (x.index[1], 2, "D") in p.issues.index
    assert pd.isna(summary(p).loc[2, "total_return"])
    assert pd.notna(summary(p).loc[1, "total_return"])
    p = path(decision_dates=x.index[-2:], entry_shift=1)
    assert p.groups.empty and summary(p).path_reason.eq("NO_EXECUTION").all()
    assert list(p.schedule.reason) == ["NO_HOLDING_PERIOD", "OUT_OF_RANGE"]
    for v, frozen in zip((x, y, pool, r, bench), original, strict=True):
        if isinstance(v, pd.Series):
            pd.testing.assert_series_equal(v, frozen)
        else:
            pd.testing.assert_frame_equal(v, frozen)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O, assertions are required.")
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reference", action="store_true")
    mode.add_argument("--package", action="store_true")
    args = parser.parse_args()
    if args.reference:
        reference()
        print("Reference arithmetic passed. No package was imported.")
    else:
        check_package()
        print("Package examples passed. Run the full test matrix separately.")
