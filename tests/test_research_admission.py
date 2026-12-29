"""Exercise the actual single-factor and batch referees on deterministic panels."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from factor_evaluation import adjust_pvalues
from factor_evaluation.research_admission import review_candidates


def _case(n=72):
    rng = np.random.default_rng(202)
    shape = (n, 52)
    dates = pd.bdate_range("2020-01-01", periods=n)
    names = [f"A{i:03d}" for i in range(shape[1])]

    def panel(x):
        return pd.DataFrame(x, index=dates, columns=names)

    def signal(shocks):
        latent = np.zeros_like(shocks)
        for t in range(1, len(shocks)):
            latent[t] = 0.95 * latent[t - 1] + shocks[t]
        return pd.DataFrame(latent, index=dates[: len(shocks)], columns=names)

    shocks = np.zeros(shape)
    shocks[1:] = rng.standard_normal((n - 1, shape[1]))
    good = signal(shocks)
    close = 100 * (1 + 0.0025 * good + rng.normal(0, 0.015, shape)).cumprod()
    noise = panel(rng.standard_normal(shape))
    return {
        "factors": {"alpha": good},
        "close": close,
        "eligible": panel(True),
        "execution_price": close.copy(),
        "tradable": panel(True),
        "industry": panel(np.tile(np.arange(shape[1]) % 4, (n, 1))),
        "liquidity": noise + 10,
        "existing_library": {"reference": noise},
        "truncated_factors": {"alpha": signal(shocks[: n // 2])},
        "cutoff": dates[n // 2 - 1],
        "total_trials": 1,
    }


def test_native_standard_route_and_trial_family():
    case = _case()
    report = review_candidates(**case)
    assert report["main_pool"] == ["alpha"]
    assert report["manifest"] == {
        "issued": False,
        "reason": "PROVENANCE_REQUIRED",
        "pending_provenance": ["alpha"],
    }
    alpha = report["results"]["alpha"]
    assert alpha["admitted"] and not alpha["failed"]
    assert alpha["effective_direction"] == 1
    assert alpha["route"] == "MAIN_POOL"
    assert alpha["stress_top_active_excess"] > 0
    assert alpha["neutralized_icir"] > 0
    assert {g["name"].split("_")[0] for g in alpha["gates"]} == {f"gate{i}" for i in range(8)}
    assert json.loads(json.dumps(report, allow_nan=False)) == report

    # The same strong candidate cannot be presented as a single trial after a sweep.
    case["total_trials"] = 10_000
    corrected = review_candidates(**case)
    rejected = corrected["results"]["alpha"]
    expected = adjust_pvalues(
        {"alpha": alpha["non_overlapping_pvalue"]}, method="BY", total_trials=10_000
    )
    assert corrected["total_trials"] == 10_000
    assert rejected["fdr_q"] == pytest.approx(expected["adjusted_p"].iloc[0])
    assert corrected["rejected"] == ["alpha"]
    assert corrected["manifest"] == {
        "issued": False,
        "reason": "NO_ADMITTED_FACTORS",
        "pending_provenance": [],
    }
    assert rejected["failed"] == ["gate_batch_fdr"]


@pytest.mark.parametrize("mode", ["library", "peer"])
def test_native_redundancy_checks(mode):
    case = _case()
    clone = case["factors"]["alpha"] * 2
    if mode == "library":
        case["existing_library"] = {"clone": clone}
    else:
        case["factors"]["clone"] = clone
        case["truncated_factors"]["clone"] = case["truncated_factors"]["alpha"] * 2
        case["total_trials"] = 2
    report = review_candidates(**case)
    assert len(report["main_pool"]) == int(mode == "peer")
    assert len(report["rejected"]) == 1
    rejected = report["results"][report["rejected"][0]]
    assert "gate4_low_corr_incremental" in rejected["failed"]
    assert rejected["max_library_corr"] == pytest.approx(1)


@pytest.mark.parametrize("error", ["missing", "changed", "full", "empty"])
def test_pit_fails_closed(error):
    case = _case()
    truncated = case["truncated_factors"]
    if error == "missing":
        truncated.clear()
    elif error == "full":
        truncated["alpha"] = case["factors"]["alpha"]
    elif error == "empty":
        truncated["alpha"][:] = np.nan
    else:
        truncated["alpha"].iloc[-1, 0] += 1
    report = review_candidates(**case)
    assert not report["results"]["alpha"]["admitted"]
    assert "gate0_pit_causality" in report["results"]["alpha"]["failed"]


def test_short_history_cannot_supply_admission():
    report = review_candidates(**_case(28))
    assert report["results"]["alpha"]["non_overlapping_n"] == 0
    assert report["results"]["alpha"]["route"] == "REJECT"
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_invalid_candidate_does_not_block_valid_peer():
    case = _case()
    case["factors"]["bad"] = case["eligible"]
    case["total_trials"] = 2
    report = review_candidates(**case)
    assert report["main_pool"] == ["alpha"]
    assert report["results"]["bad"]["failed"] == ["gate0_data_hygiene"]
    assert report["results"]["bad"]["fdr_q"] == 1
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_no_inferred_direction():
    case = _case()
    case["factors"]["alpha"] *= -1
    case["truncated_factors"]["alpha"] *= -1
    result = review_candidates(**case)["results"]["alpha"]
    assert result["effective_direction"] == 1
    assert result["route"] == "REJECT"


def test_invalid_protocol_rejected_before_evaluation():
    case = _case()
    for changes in [
        {"total_trials": True},
        {"total_trials": 0},
        {"cutoff": case["close"].index[-1]},
        {"existing_library": case["factors"]},
        {"entry_shift": 0},
        {"profile": "high_attack_sparse"},
        {"tradable": case["tradable"].iloc[1:]},
        {"industry": None},
    ]:
        with pytest.raises((ValueError, TypeError)):
            review_candidates(**(case | changes))
