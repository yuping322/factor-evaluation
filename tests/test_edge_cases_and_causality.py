"""Adversarial edge-case, zero-SciPy, determinism, and strict-causality audit tests."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

import factor_evaluation as fe


def test_zero_scipy_and_public_exports() -> None:
    src_dir = Path(__file__).resolve().parents[1] / "src" / "factor_evaluation"
    for pyfile in src_dir.glob("*.py"):
        tree = ast.parse(pyfile.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all("scipy" not in alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "scipy" not in mod

    for sym in fe.__all__:
        assert hasattr(fe, sym), f"Missing public symbol in __all__: {sym}"


def test_degenerate_inputs_do_not_crash() -> None:
    dates = pd.bdate_range("2020-01-01", periods=80)
    assets = [f"A{i:02d}" for i in range(30)]
    rng = np.random.default_rng(123)

    f_norm = pd.DataFrame(rng.standard_normal((80, 30)), index=dates, columns=assets)
    f_const = pd.DataFrame(1.0, index=dates, columns=assets)
    f_nan = pd.DataFrame(np.nan, index=dates, columns=assets)
    f_inf = f_norm.copy()
    f_inf.iloc[0, 0] = np.inf
    f_inf.iloc[1, 1] = -np.inf
    close = pd.DataFrame(
        100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, (80, 30)), axis=0)),
        index=dates,
        columns=assets,
    )
    ret = close.pct_change()
    elig_true = pd.DataFrame(True, index=dates, columns=assets)
    elig_false = pd.DataFrame(False, index=dates, columns=assets)

    r = fe.factor_correlation_matrix(
        {"a": f_norm, "b": f_const, "c": f_nan, "d": f_inf}, eligible=elig_true
    )
    assert r.correlation_matrix.shape == (4, 4)
    assert fe.factor_correlation_matrix({"a": f_norm, "b": f_const}, eligible=elig_false).n_dates == 0
    assert len(fe.orthogonalize_factors({"a": f_norm, "b": f_const}, eligible=elig_true).factors) == 2
    assert len(fe.cluster_deduplicate({"a": f_norm, "b": f_const, "c": f_nan}, eligible=elig_true).kept_factors) >= 1

    assert fe.pure_factor_returns(f_nan, ret, style_exposures={"s": f_const}, eligible=elig_true).n_dates == 0
    assert fe.pure_factor_returns(f_const, ret, style_exposures={"s": f_norm}, eligible=elig_true).n_dates == 0
    f_style_indep = pd.DataFrame(rng.standard_normal((80, 30)), index=dates, columns=assets)
    assert fe.pure_factor_returns(f_inf, ret, style_exposures={"s": f_style_indep}, eligible=elig_true).n_dates > 50

    assert fe.factor_crowding_metrics(f_nan, activity=close, returns=ret, eligible=elig_true).crowded_fraction == 0.0
    assert fe.factor_crowding_metrics(f_norm, activity=close, returns=ret, eligible=elig_false).crowded_fraction == 0.0

    assert fe.evaluate_factor_lifecycle(pd.Series(dtype=float)).current_state == "WATCHLIST"
    assert fe.evaluate_factor_lifecycle(pd.Series(0.0, index=dates)).current_state == "WATCHLIST"
    assert fe.audit_factor_admission("nan_fac", f_nan, close, eligible=elig_true).admitted is False
    assert fe.audit_factor_admission("const_fac", f_const, close, eligible=elig_true).admitted is False
    assert fe.audit_factor_admission("false_elig", f_norm, close, eligible=elig_false).admitted is False

    assert fe.deflated_sharpe_ratio(np.zeros(100), num_trials=10).passes_red_line is False
    assert 0.0 <= fe.deflated_sharpe_ratio(rng.normal(0.001, 0.01, 100), num_trials=1).dsr_probability <= 1.0


def test_strict_causality_under_future_perturbation() -> None:
    rng = np.random.default_rng(456)
    dates = pd.bdate_range("2020-01-01", periods=300)
    assets = [f"A{i:02d}" for i in range(30)]

    ic_s = pd.Series(rng.normal(0.03, 0.04, 300), index=dates)
    ic_s_mod = ic_s.copy()
    ic_s_mod.iloc[-30:] = -5.0
    lc1 = fe.evaluate_factor_lifecycle(ic_s)
    lc2 = fe.evaluate_factor_lifecycle(ic_s_mod)
    pd.testing.assert_series_equal(lc1.state_history.iloc[:-30], lc2.state_history.iloc[:-30])

    f_big = pd.DataFrame(rng.standard_normal((200, 30)), index=dates[:200], columns=assets)
    act_big = pd.DataFrame(np.exp(rng.normal(0, 0.3, (200, 30))), index=dates[:200], columns=assets)
    ret_big = pd.DataFrame(rng.normal(0, 0.02, (200, 30)), index=dates[:200], columns=assets)
    act_mod = act_big.copy()
    act_mod.iloc[-20:] *= 100.0
    c1 = fe.factor_crowding_metrics(f_big, activity=act_big, returns=ret_big, z_window=60)
    c2 = fe.factor_crowding_metrics(f_big, activity=act_mod, returns=ret_big, z_window=60)
    pd.testing.assert_series_equal(c1.crowding_score.iloc[:-20], c2.crowding_score.iloc[:-20])
