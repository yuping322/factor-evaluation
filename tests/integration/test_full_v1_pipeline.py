"""End-to-end integration test chaining every v1.0 factor-evaluation module."""

from __future__ import annotations

import numpy as np
import pandas as pd

import factor_evaluation as fe


def test_end_to_end_v1_factor_pipeline() -> None:
    """Chain admission -> orthogonality -> attribution -> overfit/governance."""
    rng = np.random.default_rng(2026)
    dates = pd.bdate_range("2019-01-01", periods=320)
    assets = [f"STK_{i:03d}" for i in range(40)]

    # Latent persistent alpha + size style
    size_arr = rng.standard_normal((len(dates), len(assets)))
    alpha1 = np.zeros((len(dates), len(assets)))
    alpha2 = np.zeros((len(dates), len(assets)))
    for t in range(1, len(dates)):
        alpha1[t] = 0.94 * alpha1[t - 1] + rng.standard_normal(len(assets))
        alpha2[t] = 0.92 * alpha2[t - 1] + rng.standard_normal(len(assets))

    daily_ret = (
        0.0020 * alpha1
        + 0.0018 * alpha2
        + 0.0010 * size_arr
        + rng.normal(0.0, 0.015, (len(dates), len(assets)))
    )
    close = pd.DataFrame(100.0 * np.cumprod(1.0 + daily_ret, axis=0), index=dates, columns=assets)
    elig = pd.DataFrame(True, index=dates, columns=assets)

    f1 = pd.DataFrame(alpha1, index=dates, columns=assets)
    f2 = pd.DataFrame(alpha2, index=dates, columns=assets)
    f_dup = pd.DataFrame(
        0.95 * alpha1 + 0.05 * rng.standard_normal(alpha1.shape), index=dates, columns=assets
    )
    size_df = pd.DataFrame(size_arr, index=dates, columns=assets)

    # 1. Admission funnel
    adm1 = fe.audit_factor_admission("alpha1", f1, close, eligible=elig, min_icir=0.45, direction=1)
    assert adm1.admitted is True and adm1.route == "MAIN_POOL"
    adm_dup = fe.audit_factor_admission(
        "dup1", f_dup, close, eligible=elig, existing_library={"alpha1": f1}, max_library_corr=0.75
    )
    assert adm_dup.admitted is False and adm_dup.route == "REJECT"

    # 2. Pure cross-sectional correlation & pure alpha attribution
    corr = fe.factor_correlation_matrix({"alpha1": f1, "alpha2": f2}, eligible=elig)
    assert corr.correlation_matrix.shape == (2, 2)
    composite = 0.5 * f1 + 0.5 * f2
    fwd20 = close.shift(-20) / close - 1.0
    pfr = fe.pure_factor_returns(
        composite.iloc[::20],
        fwd20.iloc[::20],
        style_exposures={"size": size_df.iloc[::20]},
        eligible=elig.iloc[::20],
        periods_per_year=12,
    )
    assert pfr.pure_t_stat > 2.0

    strat_ret = pd.Series(rng.normal(0.0028, 0.008, len(dates)), index=dates)
    dsr = fe.deflated_sharpe_ratio(strat_ret, num_trials=10)
    assert dsr.passes_red_line is True
    boot = fe.block_bootstrap_stress(strat_ret, block_length=20, n_paths=100, seed=7)
    assert boot.prob_positive_sharpe > 0.90
