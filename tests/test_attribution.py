"""Unit tests for Fama-MacBeth pure factor returns and crowding diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd

import factor_evaluation as fe


def test_pure_factor_returns_strips_style_beta() -> None:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2020-01-01", periods=120)
    assets = [f"S{i:03d}" for i in range(60)]

    size = rng.standard_normal((len(dates), len(assets)))
    idio_alpha = rng.standard_normal((len(dates), len(assets)))
    # Factor is 70% size + 70% idiosyncratic alpha
    factor_arr = 0.7 * size + 0.7 * idio_alpha
    # Returns driven ONLY by size (zero true idiosyncratic alpha)
    ret_size_only = 0.005 * size + 0.02 * rng.standard_normal((len(dates), len(assets)))
    # Returns driven by both size and idiosyncratic alpha
    ret_with_alpha = (
        0.005 * size + 0.006 * idio_alpha + 0.02 * rng.standard_normal((len(dates), len(assets)))
    )

    f_df = pd.DataFrame(factor_arr, index=dates, columns=assets)
    s_df = pd.DataFrame(size, index=dates, columns=assets)
    elig = pd.DataFrame(True, index=dates, columns=assets)

    res_no_alpha = fe.pure_factor_returns(
        f_df,
        pd.DataFrame(ret_size_only, index=dates, columns=assets),
        style_exposures={"size": s_df},
        eligible=elig,
    )
    assert res_no_alpha.raw_sharpe > 2.0
    assert abs(res_no_alpha.pure_t_stat) < 2.0

    res_alpha = fe.pure_factor_returns(
        f_df,
        pd.DataFrame(ret_with_alpha, index=dates, columns=assets),
        style_exposures={"size": s_df},
        eligible=elig,
    )
    assert res_alpha.pure_t_stat > 3.0
    assert res_alpha.pure_sharpe > 2.0


def test_factor_crowding_detects_spike() -> None:
    rng = np.random.default_rng(19)
    dates = pd.bdate_range("2020-01-01", periods=200)
    assets = [f"S{i:03d}" for i in range(50)]

    factor = pd.DataFrame(rng.standard_normal((len(dates), len(assets))), index=dates, columns=assets)
    activity = pd.DataFrame(
        np.exp(rng.normal(0.0, 0.2, (len(dates), len(assets)))),
        index=dates,
        columns=assets,
    )
    returns = pd.DataFrame(
        rng.normal(0.0, 0.02, (len(dates), len(assets))),
        index=dates,
        columns=assets,
    )
    # Inject a crowding episode in the last 25 days: top-quantile assets surge in activity & co-move
    common_shock = rng.normal(0.0, 0.05, 25)
    for idx_t in range(175, 200):
        top_mask = factor.iloc[idx_t] >= factor.iloc[idx_t].quantile(0.8)
        activity.iloc[idx_t, top_mask.to_numpy()] *= 4.0
        returns.iloc[idx_t, top_mask.to_numpy()] = common_shock[idx_t - 175] + rng.normal(
            0.0, 0.002, int(top_mask.sum())
        )

    res = fe.factor_crowding_metrics(factor, activity=activity, returns=returns, z_window=100)
    assert res.crowding_score.iloc[-1] > 1.5
    assert bool(res.is_crowded.iloc[-1]) is True
    assert res.max_crowding_score > 1.5
