"""Unit tests for factor_evaluation.screening anti-overfitting funnel."""

from __future__ import annotations

import numpy as np
import pandas as pd

from factor_evaluation.screening import (
    ScreeningConfig,
    apply_screening_gates,
    cluster_and_deduplicate,
    evaluate_factor_robustness,
)


def _make_daily_index(start: str = "2018-01-02", end: str = "2026-12-15") -> pd.DatetimeIndex:
    return pd.bdate_range(start, end)


def test_loyo_catches_single_year_spike_like_sgai() -> None:
    """A factor that loses in 2018-2023 and spikes only in 2025 must be REJECTED."""
    idx = _make_daily_index()
    rng = np.random.default_rng(42)
    vals = rng.normal(-0.015, 0.04, size=len(idx))
    # Inject massive 2025 single-year spike
    vals[idx.year == 2025] = rng.normal(0.18, 0.03, size=int((idx.year == 2025).sum()))
    s = pd.Series(vals, index=idx)

    rec = evaluate_factor_robustness(s, factor_name="sgai_mock", coverage=0.95)
    # Direction is locked on 2018-2022 (negative -> -1), so 2025 spike flips OOS sign
    assert rec.direction == -1
    assert not rec.split_sign_consistent

    df = apply_screening_gates([rec])
    assert df.loc[0, "status"] == "REJECT"
    assert "SPLIT_SIGN_FLIP" in df.loc[0, "reject_reasons"]


def test_consistent_9y_factor_passes_all_gates() -> None:
    """A genuinely consistent 9Y factor passes split, LOYO, year win-rate, and FDR."""
    idx = _make_daily_index()
    rng = np.random.default_rng(7)
    s_good = pd.Series(rng.normal(0.03, 0.05, size=len(idx)), index=idx)
    s_noise = pd.Series(rng.normal(0.0, 0.05, size=len(idx)), index=idx)

    r_good = evaluate_factor_robustness(s_good, factor_name="good_9y", coverage=0.98, autocorr_1d=0.95)
    r_noise = evaluate_factor_robustness(s_noise, factor_name="noise_9y", coverage=0.98, autocorr_1d=0.50)

    df = apply_screening_gates([r_good, r_noise])
    good_row = df[df["factor"] == "good_9y"].iloc[0]
    noise_row = df[df["factor"] == "noise_9y"].iloc[0]

    assert good_row["status"] == "PASS"
    assert good_row["reject_reasons"] == ""
    assert good_row["loyo_mean_ic"] > 0.02
    assert good_row["implied_half_life"] > 10.0
    assert noise_row["status"] == "REJECT"


def test_cluster_and_deduplicate_collapses_variants() -> None:
    """Highly correlated parameter variants collapse into one cluster with top rep."""
    idx = _make_daily_index()
    rng = np.random.default_rng(123)
    base = rng.normal(0.03, 0.05, size=len(idx))
    v1 = base + rng.normal(0.0, 0.005, size=len(idx))
    v2 = base + rng.normal(0.0, 0.008, size=len(idx))
    ortho = rng.normal(0.025, 0.05, size=len(idx))

    ic_mat = pd.DataFrame({"f_base": base, "f_var1": v1, "f_var2": v2, "f_ortho": ortho}, index=idx)
    recs = [
        evaluate_factor_robustness(ic_mat[c], factor_name=c, coverage=0.95)
        for c in ic_mat.columns
    ]
    screened = apply_screening_gates(recs, config=ScreeningConfig(fdr_alpha=0.10))
    clustered = cluster_and_deduplicate(ic_mat, screened, corr_threshold=0.70)

    reps = clustered[clustered["is_cluster_rep"]]
    assert len(reps) == 2
    assert set(clustered["cluster_id"]) == {1, 2}
    # f_ortho must be in its own cluster of size 1
    ortho_row = clustered[clustered["factor"] == "f_ortho"].iloc[0]
    assert ortho_row["is_cluster_rep"]
    assert ortho_row["cluster_size"] == 1
