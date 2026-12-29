"""Identical input cases for independent manifest producer and consumer checks."""

import pytest

from factor_evaluation.admission import compute_manifest_sha256, validate_factor_manifest


def manifest():
    return {
        "schema_version": "factor_manifest/1.1",
        "factor_compute_commit": "abcde12",
        "factor_evaluation_commit": "bcdef12",
        "generated_at": "2026-12-27T00:00:00Z",
        "factors": {
            "f": {
                "route": "MAIN_POOL",
                "direction": 1,
                "best_horizon": 5,
                "gate6_pass": True,
            },
        },
    }


def reject(raw):
    raw["manifest_sha256"] = compute_manifest_sha256(raw)
    assert validate_factor_manifest(raw)


@pytest.mark.parametrize("field", ["route", "direction", "best_horizon", "gate6_pass"])
def test_missing_required_fields(field):
    raw = manifest()
    del raw["factors"]["f"][field]
    reject(raw)


@pytest.mark.parametrize("targets", [None, [], "BULL", [" "], ["BULL", None]])
def test_conditional_needs_explicit_targets(targets):
    raw = manifest()
    entry = raw["factors"]["f"]
    entry["route"] = "CONDITIONAL_REGIME"
    if targets is not None:
        entry["target_regimes"] = targets
    reject(raw)


def test_valid_conditional_keeps_targets():
    raw = manifest()
    raw["factors"]["f"].update(route="CONDITIONAL_REGIME", target_regimes=["BULL"])
    raw["manifest_sha256"] = compute_manifest_sha256(raw)
    assert not validate_factor_manifest(raw)


@pytest.mark.parametrize("days", [0, -1, False, 1.5, "3", None])
def test_invalid_eval_window(days):
    raw = manifest()
    raw["factors"]["f"]["eval_window_days"] = days
    reject(raw)


def test_scoped_requires_nonblank_sample_label():
    raw = manifest()
    raw["factors"]["f"].update(route="REGIME_SCOPED")
    reject(raw)
    raw["factors"]["f"]["valid_regime"] = " "
    reject(raw)


def test_export_commit_never_uses_callers_checkout(monkeypatch, tmp_path):
    from factor_evaluation import admission

    monkeypatch.setattr(admission, "__file__", str(tmp_path / "src/pkg/admission.py"))
    assert admission._evaluation_commit(" abcde12 ") == "abcde12"
    with pytest.raises(ValueError, match="factor_evaluation_commit"):
        admission._evaluation_commit("")
