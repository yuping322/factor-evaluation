"""Unit tests for strict input validation (C01, P10 invalid inputs)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_evaluation import evaluate, factor_portfolios, summarize_portfolios


def _base_panels(n_days: int = 5, n_syms: int = 4):
    days = pd.bdate_range("2024-01-02", periods=n_days, name="date")
    syms = pd.Index([f"S{i}" for i in range(n_syms)], name="symbol")
    factor = pd.DataFrame(
        np.tile(np.arange(1.0, n_syms + 1.0), (n_days, 1)),
        index=days,
        columns=syms,
    )
    fwd = pd.DataFrame(
        np.full((n_days, n_syms), 0.01, dtype=float),
        index=days,
        columns=syms,
    )
    elig = pd.DataFrame(True, index=days, columns=syms)
    bench = pd.Series(0.005, index=days, dtype=float)
    return factor, fwd, elig, bench


def _eval_kwargs(fwd, elig, **overrides):
    base = {
        "forward_returns": fwd,
        "eligible": elig,
        "entry_shift": 0,
        "horizon": 1,
        "method": "rank",
        "min_observations": 2,
        "min_dates": 2,
        "groups": 2,
        "nw_lags": 0,
    }
    base.update(overrides)
    return base


def _port_kwargs(r1, elig, bench, dec_dates, **overrides):
    base = {
        "asset_returns": r1,
        "eligible": elig,
        "decision_dates": dec_dates,
        "entry_shift": 0,
        "groups": 2,
        "min_members": 1,
        "direction": "high",
        "benchmark_returns": bench,
        "buy_cost_bps": 0.0,
        "sell_cost_bps": 0.0,
    }
    base.update(overrides)
    return base


class TestParameterValidation:
    def test_bool_rejected_for_int_and_float_params(self):
        f, y, e, b = _base_panels()
        for key in ("entry_shift", "horizon", "min_observations", "min_dates", "groups", "nw_lags"):
            with pytest.raises(TypeError, match=key):
                evaluate(f, **_eval_kwargs(y, e, **{key: True}))

        for key in ("buy_cost_bps", "sell_cost_bps"):
            with pytest.raises(TypeError, match=key):
                factor_portfolios(f, **_port_kwargs(y, e, b, f.index[:2], **{key: False}))

    def test_numpy_integers_accepted(self):
        f, y, e, _ = _base_panels()
        res = evaluate(
            f,
            **_eval_kwargs(
                y,
                e,
                entry_shift=np.int64(0),
                horizon=np.int64(1),
                min_observations=np.int64(2),
                min_dates=np.int64(2),
                groups=np.int64(2),
                nw_lags=np.int64(0),
            ),
        )
        assert res.parameters.groups == 2
        assert type(res.parameters.groups) is int

    def test_parameter_ranges_and_enums(self):
        f, y, e, b = _base_panels()
        with pytest.raises(ValueError, match="entry_shift"):
            evaluate(f, **_eval_kwargs(y, e, entry_shift=-1))
        with pytest.raises(ValueError, match="horizon"):
            evaluate(f, **_eval_kwargs(y, e, horizon=0))
        with pytest.raises(ValueError, match="nw_lags"):
            evaluate(f, **_eval_kwargs(y, e, horizon=5, nw_lags=3))
        with pytest.raises(ValueError, match="method"):
            evaluate(f, **_eval_kwargs(y, e, method="spearman"))  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="method"):
            evaluate(f, **_eval_kwargs(y, e, method=1))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="groups"):
            evaluate(f, **_eval_kwargs(y, e, groups=1))
        with pytest.raises(ValueError, match="min_observations"):
            evaluate(f, **_eval_kwargs(y, e, min_observations=1))
        with pytest.raises(ValueError, match="min_dates"):
            evaluate(f, **_eval_kwargs(y, e, min_dates=1))

        with pytest.raises(ValueError, match="direction"):
            factor_portfolios(f, **_port_kwargs(y, e, b, f.index[:2], direction="long"))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="buy_cost_bps"):
            factor_portfolios(f, **_port_kwargs(y, e, b, f.index[:2], buy_cost_bps=-1.0))
        with pytest.raises(ValueError, match="buy_cost_bps"):
            factor_portfolios(f, **_port_kwargs(y, e, b, f.index[:2], buy_cost_bps=10000.0))
        with pytest.raises(ValueError, match="sell_cost_bps"):
            factor_portfolios(f, **_port_kwargs(y, e, b, f.index[:2], sell_cost_bps=np.nan))

    def test_summarize_portfolios_validation(self):
        f, y, e, b = _base_panels()
        path = factor_portfolios(f, **_port_kwargs(y, e, b, f.index[:2]))
        with pytest.raises(TypeError, match="path"):
            summarize_portfolios("not_a_result", periods_per_year=252, risk_free_annual=0.0, min_periods=2)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="periods_per_year"):
            summarize_portfolios(path, periods_per_year=0, risk_free_annual=0.0, min_periods=2)
        with pytest.raises(ValueError, match="min_periods"):
            summarize_portfolios(path, periods_per_year=252, risk_free_annual=0.0, min_periods=1)
        with pytest.raises(ValueError, match="risk_free_annual"):
            summarize_portfolios(path, periods_per_year=252, risk_free_annual=np.inf, min_periods=2)


class TestAxisAndDataValidation:
    def test_duplicate_dates_nat_tz_non_daily_unsorted(self):
        f, y, e, _ = _base_panels()

        # Duplicate dates
        dup_idx = pd.DatetimeIndex([f.index[0], f.index[0], f.index[2], f.index[3], f.index[4]])
        with pytest.raises(ValueError, match="duplicate"):
            evaluate(f.set_axis(dup_idx), **_eval_kwargs(y.set_axis(dup_idx), e.set_axis(dup_idx)))

        # NaT in index
        nat_idx = pd.DatetimeIndex([f.index[0], pd.NaT, f.index[2], f.index[3], f.index[4]])
        with pytest.raises(ValueError, match="NaT"):
            evaluate(f.set_axis(nat_idx), **_eval_kwargs(y.set_axis(nat_idx), e.set_axis(nat_idx)))

        # Timezone-aware index
        tz_idx = f.index.tz_localize("UTC")
        with pytest.raises(ValueError, match="timezone"):
            evaluate(f.set_axis(tz_idx), **_eval_kwargs(y.set_axis(tz_idx), e.set_axis(tz_idx)))

        # Non-daily timestamp
        intra_idx = f.index + pd.Timedelta(hours=9, minutes=30)
        with pytest.raises(ValueError, match="daily"):
            evaluate(f.set_axis(intra_idx), **_eval_kwargs(y.set_axis(intra_idx), e.set_axis(intra_idx)))

        # Unsorted dates
        rev_idx = f.index[::-1]
        with pytest.raises(ValueError, match="increasing"):
            evaluate(f.set_axis(rev_idx), **_eval_kwargs(y.set_axis(rev_idx), e.set_axis(rev_idx)))

    def test_columns_blank_duplicate_non_string_and_misaligned(self):
        f, y, e, _ = _base_panels()

        # Blank column name
        bad_cols = pd.Index(["S0", "  ", "S2", "S3"])
        with pytest.raises(ValueError, match="blank"):
            evaluate(
                f.set_axis(bad_cols, axis=1),
                **_eval_kwargs(y.set_axis(bad_cols, axis=1), e.set_axis(bad_cols, axis=1)),
            )

        # Duplicate columns
        dup_cols = pd.Index(["S0", "S0", "S2", "S3"])
        with pytest.raises(ValueError, match="duplicate"):
            evaluate(
                f.set_axis(dup_cols, axis=1),
                **_eval_kwargs(y.set_axis(dup_cols, axis=1), e.set_axis(dup_cols, axis=1)),
            )

        # Non-string column
        int_cols = pd.Index([0, 1, 2, 3])
        with pytest.raises(TypeError, match="strings"):
            evaluate(
                f.set_axis(int_cols, axis=1),
                **_eval_kwargs(y.set_axis(int_cols, axis=1), e.set_axis(int_cols, axis=1)),
            )

        # Misaligned columns order
        with pytest.raises(ValueError, match="columns"):
            evaluate(f, **_eval_kwargs(y.iloc[:, ::-1], e))

        # Misaligned index order
        with pytest.raises(ValueError, match="index"):
            evaluate(f, **_eval_kwargs(y.iloc[:-1], e.iloc[:-1]))

    def test_data_dtypes_infinities_bounds_and_missing_eligible(self):
        f, y, e, b = _base_panels()

        # Infinite factor
        f_inf = f.copy()
        f_inf.iloc[0, 0] = np.inf
        with pytest.raises(ValueError, match="infinite"):
            evaluate(f_inf, **_eval_kwargs(y, e))

        # Return < -1
        y_low = y.copy()
        y_low.iloc[0, 0] = -1.01
        with pytest.raises(ValueError, match="minimum"):
            evaluate(f, **_eval_kwargs(y_low, e))

        # Missing eligible (nullable boolean with pd.NA)
        e_na = e.astype("boolean")
        e_na.iloc[0, 0] = pd.NA
        with pytest.raises(ValueError, match="missing"):
            evaluate(f, **_eval_kwargs(y, e_na))

        # Non-bool eligible
        with pytest.raises(TypeError, match="boolean"):
            evaluate(f, **_eval_kwargs(y, e.astype(int)))

        # Bool factor rejected
        with pytest.raises(TypeError, match="factor"):
            evaluate(e, **_eval_kwargs(y, e))

        # Nullable Float64/Int64 accepted cleanly
        f_nullable = f.astype("Float64")
        y_nullable = y.astype("Float64")
        e_nullable = e.astype("boolean")
        res = evaluate(f_nullable, **_eval_kwargs(y_nullable, e_nullable))
        assert res.summary.n_dates == 5

        # Benchmark <= -1 rejected
        b_bad = b.copy()
        b_bad.iloc[1] = -1.0
        with pytest.raises(ValueError, match="benchmark_returns"):
            factor_portfolios(f, **_port_kwargs(y, e, b_bad, f.index[:2]))

    def test_decision_dates_empty_unsorted_duplicate_and_out_of_calendar(self):
        f, y, e, b = _base_panels()
        with pytest.raises(ValueError, match="decision_dates"):
            factor_portfolios(f, **_port_kwargs(y, e, b, pd.DatetimeIndex([])))
        with pytest.raises(ValueError, match="decision_dates"):
            factor_portfolios(f, **_port_kwargs(y, e, b, f.index[[2, 1]]))
        with pytest.raises(ValueError, match="decision_dates"):
            factor_portfolios(f, **_port_kwargs(y, e, b, f.index[[1, 1]]))
        with pytest.raises(ValueError, match="decision_dates"):
            factor_portfolios(
                f, **_port_kwargs(y, e, b, pd.DatetimeIndex(["2024-01-01"]))
            )
