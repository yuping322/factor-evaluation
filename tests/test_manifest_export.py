"""Tests for factor_manifest/1.0 export consumed by strategy-evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from factor_evaluation import export_admitted_factors_manifest
from factor_evaluation.admission import (
    AdmissionGateCheck,
    BatchAdmissionResult,
    FactorAdmissionResult,
)


def _make_res(
    name: str,
    route: str,
    admitted: bool,
    *,
    direction: int = 1,
    half_life_days: float = 20.0,
    gates: tuple[AdmissionGateCheck, ...] | None = None,
) -> FactorAdmissionResult:
    if gates is None:
        gates = (
            AdmissionGateCheck(
                name="gate6_long_only_tradability",
                passed=route == "MAIN_POOL",
                metric_value=0.06 if route == "MAIN_POOL" else -0.02,
                threshold=0.0,
                detail="ok" if route == "MAIN_POOL" else "failed",
            ),
        )
    return FactorAdmissionResult(
        factor_name=name,
        route=route,  # type: ignore[arg-type]
        admitted=admitted,
        effective_direction=direction,  # type: ignore[arg-type]
        non_overlapping_icir=0.8 if admitted else 0.1,
        non_overlapping_tstat=3.0 if admitted else 0.5,
        non_overlapping_pvalue=0.002 if admitted else 0.6,
        half_life_days=half_life_days,
        first_half_ic=0.04 if admitted else 0.0,
        second_half_ic=0.03 if admitted else 0.0,
        max_library_corr=0.2,
        top_group_cagr=0.15 if admitted else -0.02,
        top_active_excess=0.06 if admitted else -0.03,
        bottom_active_excess=-0.05,
        long_short_spread=0.11 if admitted else 0.01,
        quantile_monotonicity=0.9 if admitted else 0.1,
        lifecycle_state="ACTIVE" if admitted else "RETIRED",
        gates=gates,
    )


def test_export_admitted_factors_manifest_excludes_rejected_and_writes_atomically(
    tmp_path: Path,
) -> None:
    batch = BatchAdmissionResult(
        results={
            "f_main": _make_res("f_main", "MAIN_POOL", True, direction=1, half_life_days=14.6),
            "f_gate": _make_res("f_gate", "GATE_ONLY", True, direction=-1, half_life_days=5.2),
            "f_overlay": _make_res(
                "f_overlay", "ENTRY_OVERLAY", True, direction=1, half_life_days=float("nan")
            ),
            "f_rej": _make_res("f_rej", "REJECT", False, direction=1),
        },
        summary=pd.DataFrame(),
        main_pool=("f_main",),
        gate_only=("f_gate",),
        entry_overlay=("f_overlay",),
        rejected=("f_rej",),
    )
    out_file = tmp_path / "nested" / "admitted_factors_manifest.json"
    mf = export_admitted_factors_manifest(
        batch,
        out_file,
        factor_compute_commit="d095167",
        factor_evaluation_commit="304fd6d",
        generated_at="2026-12-21T10:00:00+00:00",
    )
    assert out_file.exists()
    # Atomic write must not leave stray temp files behind.
    assert [p.name for p in out_file.parent.iterdir()] == ["admitted_factors_manifest.json"]
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded == mf
    assert loaded["schema_version"] == "factor_manifest/1.0"
    assert loaded["generated_at"] == "2026-12-21T10:00:00+00:00"
    # Deterministic sorted factor keys.
    assert list(loaded["factors"].keys()) == ["f_gate", "f_main", "f_overlay"]
    assert loaded["factors"]["f_main"] == {
        "route": "MAIN_POOL",
        "direction": 1,
        "best_horizon": 15,
        "gate6_pass": True,
    }
    assert loaded["factors"]["f_gate"] == {
        "route": "GATE_ONLY",
        "direction": -1,
        "best_horizon": 5,
        "gate6_pass": False,
    }
    assert loaded["factors"]["f_overlay"]["best_horizon"] == 20
    assert "f_rej" not in loaded["factors"]


def test_export_manifest_missing_gate6_is_false_not_vacuously_true() -> None:
    """When Gate 6 was skipped (no gate6/tradability check present), gate6_pass must be False."""
    non_g6 = (
        AdmissionGateCheck(
            name="gate1_coverage",
            passed=True,
            metric_value=0.95,
            threshold=0.5,
            detail="ok",
        ),
    )
    batch = BatchAdmissionResult(
        results={
            "f_no_g6": _make_res("f_no_g6", "MAIN_POOL", True, gates=non_g6),
            "f_empty_gates": _make_res("f_empty_gates", "MAIN_POOL", True, gates=()),
        },
        summary=pd.DataFrame(),
        main_pool=("f_no_g6", "f_empty_gates"),
        gate_only=(),
        entry_overlay=(),
        rejected=(),
    )
    mf = export_admitted_factors_manifest(batch, factor_compute_commit="abcde12", generated_at="2026-12-21T10:00:00+00:00")
    assert mf["factors"]["f_no_g6"]["gate6_pass"] is False
    assert mf["factors"]["f_empty_gates"]["gate6_pass"] is False


def test_export_manifest_rejects_invalid_direction() -> None:
    batch = BatchAdmissionResult(
        results={"f_bad": _make_res("f_bad", "MAIN_POOL", True, direction=0)},
        summary=pd.DataFrame(),
        main_pool=("f_bad",),
        gate_only=(),
        entry_overlay=(),
        rejected=(),
    )
    with pytest.raises(ValueError, match="effective_direction"):
        export_admitted_factors_manifest(batch, factor_compute_commit="abcde12", generated_at="2026-12-21T10:00:00+00:00")
