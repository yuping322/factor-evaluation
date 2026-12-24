"""Architecture boundary contract tests for factor-evaluation v2.0.0.

Enforces the strict boundary between factor-evaluation and alpha-governor:
- factor-evaluation owns offline evaluation, anti-overfitting audit, and
  factor_manifest issuance/validation (1.0 & 1.1 with SHA-256 tamper protection).
- Governance weighting (shrunk_ir_weights, cluster_capped_weights, ClusterWeightResult)
  lives exclusively in alpha-governor and must not re-enter factor-evaluation.
"""

from __future__ import annotations

import ast
import pathlib

import factor_evaluation as fe
from factor_evaluation import orthogonality as fe_orth

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_PKG = REPO_ROOT / "src" / "factor_evaluation"

FORBIDDEN_WEIGHTING_SYMBOLS = (
    "shrunk_ir_weights",
    "cluster_capped_weights",
    "ClusterWeightResult",
)

REQUIRED_EVAL_AND_MANIFEST_EXPORTS = (
    "audit_factor_admission",
    "audit_factor_batch",
    "audit_factor_stream",
    "export_admitted_factors_manifest",
    "validate_factor_manifest",
    "compute_manifest_sha256",
    "ALLOWED_MANIFEST_SCHEMAS",
)


def _iter_src_py_files() -> list[pathlib.Path]:
    return sorted(p for p in SRC_PKG.rglob("*.py") if "__pycache__" not in p.parts)


def test_governance_weighting_symbols_removed_from_exports() -> None:
    """Governance weighting APIs must not be exported by factor-evaluation."""
    for sym in FORBIDDEN_WEIGHTING_SYMBOLS:
        assert sym not in fe.__all__, f"{sym} must not be in factor_evaluation.__all__"
        assert not hasattr(fe, sym), f"{sym} must not be accessible on factor_evaluation"
        assert sym not in fe_orth.__all__, (
            f"{sym} must not be in factor_evaluation.orthogonality.__all__"
        )
        assert not hasattr(fe_orth, sym), (
            f"{sym} must not be accessible on factor_evaluation.orthogonality"
        )


def test_no_governance_weighting_definitions_or_alpha_governor_imports_in_src() -> None:
    """AST guard: zero weighting helper defs and zero alpha_governor imports in src/."""
    offenders: list[str] = []
    for path in _iter_src_py_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(REPO_ROOT)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name in FORBIDDEN_WEIGHTING_SYMBOLS:
                    offenders.append(f"{rel}:{node.lineno}: def/class {node.name}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "alpha_governor" or alias.name.startswith("alpha_governor."):
                        offenders.append(f"{rel}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "alpha_governor" or mod.startswith("alpha_governor."):
                    offenders.append(f"{rel}:{node.lineno}: from {mod} import ...")
    assert not offenders, (
        "Architecture boundary violations in factor-evaluation:\n" + "\n".join(offenders)
    )


def test_core_evaluation_and_manifest_ssot_exports_intact() -> None:
    """factor-evaluation retains all core evaluation and manifest APIs."""
    for sym in REQUIRED_EVAL_AND_MANIFEST_EXPORTS:
        assert sym in fe.__all__, f"Missing required SSOT export: {sym}"
        assert hasattr(fe, sym), f"Missing attribute on factor_evaluation: {sym}"


def test_manifest_validator_supports_v1_0_and_v1_1_and_rejects_tamper() -> None:
    """factor-evaluation manifest validator accepts 1.0 & 1.1 and fails closed on tampering."""
    assert "factor_manifest/1.0" in fe.ALLOWED_MANIFEST_SCHEMAS
    assert "factor_manifest/1.1" in fe.ALLOWED_MANIFEST_SCHEMAS

    for schema_ver in ("factor_manifest/1.0", "factor_manifest/1.1"):
        payload = {
            "schema_version": schema_ver,
            "factor_compute_commit": "d056091",
            "factor_evaluation_commit": "4e8fa05",
            "generated_at": "2026-12-24T13:00:00Z",
            "factors": {
                "f_main": {
                    "route": "MAIN_POOL",
                    "direction": 1,
                    "best_horizon": 20,
                    "gate6_pass": True,
                }
            },
        }
        payload["manifest_sha256"] = fe.compute_manifest_sha256(payload)
        assert fe.validate_factor_manifest(payload) == []

        tampered = dict(payload)
        tampered["generated_at"] = "2020-01-01T00:00:00Z"
        errs = fe.validate_factor_manifest(tampered)
        assert any("tamper" in e for e in errs)

    bad_ver = {
        "schema_version": "factor_manifest/9.9",
        "factors": {},
    }
    errs = fe.validate_factor_manifest(bad_ver)
    assert any("schema_version" in e for e in errs)
