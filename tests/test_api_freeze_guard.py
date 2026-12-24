"""Permanent v2.0.0 API freeze guard for factor-evaluation.

Ensures governance, weighting, lifecycle, crowding, screening, cross-sectional
transformation, and conditional-regime APIs cannot creep back into the frozen
unconditional single-factor referee package.
"""

from __future__ import annotations

import importlib

import pytest

import factor_evaluation as fe

FORBIDDEN_PUBLIC_APIS = frozenset(
    {
        "shrunk_ir_weights",
        "evaluate_factor_lifecycle",
        "FactorLifecycleState",
        "LifecycleStatusResult",
        "factor_crowding_metrics",
        "FactorCrowdingResult",
        "cluster_deduplicate",
        "ClusterDeduplicationResult",
        "cluster_capped_weights",
        "ClusterWeightResult",
        "orthogonalize_factors",
        "OrthogonalizationResult",
        "neutralize_cross_section",
        "dynamic_effectiveness_gate",
        "dynamic_effectiveness_gate_from_result",
        "evaluate_factor_robustness",
        "apply_screening_gates",
        "cluster_and_deduplicate",
        "ScreeningConfig",
        "FactorScreenRecord",
        "evaluate_conditional_regime",
        "ConditionalRegimeConfig",
        "ConditionalRegimeResult",
    }
)

FORBIDDEN_SUBMODULES = (
    "factor_evaluation.governance",
    "factor_evaluation.screening",
    "factor_evaluation.conditional",
)


def test_v2_referee_api_excludes_migrated_governance_and_regime_symbols() -> None:
    exported = set(fe.__all__)
    leaked = exported & FORBIDDEN_PUBLIC_APIS
    assert not leaked, f"Migrated/forbidden APIs leaked into __all__: {sorted(leaked)}"
    for name in FORBIDDEN_PUBLIC_APIS:
        assert not hasattr(fe, name), f"factor_evaluation still exposes {name!r}"


def test_v2_removed_submodules_cannot_be_imported() -> None:
    for mod in FORBIDDEN_SUBMODULES:
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(mod)


def test_v2_version_and_core_referee_contract_present() -> None:
    assert fe.__version__ == "2.0.0"
    required_core = {
        "evaluate",
        "long_short_attribution",
        "factor_portfolios",
        "staggered_factor_portfolios",
        "summarize_portfolios",
        "audit_pit_truncation",
        "audit_pit_truncation_multi_cutoff",
        "placebo_test",
        "deflated_sharpe_ratio",
        "probability_of_backtest_overfitting",
        "factor_correlation_matrix",
        "tail_crash_correlation",
        "pure_factor_returns",
        "audit_factor_admission",
        "audit_factor_batch",
        "audit_factor_stream",
        "export_admitted_factors_manifest",
        "validate_factor_manifest",
        "compute_manifest_sha256",
    }
    missing = required_core - set(fe.__all__)
    assert not missing, f"Core referee APIs missing from __all__: {sorted(missing)}"
