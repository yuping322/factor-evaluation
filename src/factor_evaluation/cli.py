"""Unified CLI entrypoint for ``factor-evaluation`` (``factor-eval``).

Subcommands:
- ``factor-eval verify-manifest <manifest.json>``: Fail-closed verification of a
  ``factor_manifest/1.0`` JSON file (schema version, canonical ``manifest_sha256``,
  route enum, direction, and horizon).
- ``factor-eval audit``: Run constant-memory streaming admission over a directory
  of wide-format Parquet/CSV factor panels and emit a signed ``factor_manifest/1.0``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from factor_evaluation._validate import parse_datetime_index
from factor_evaluation.admission import (
    ADMITTED_ROUTES as ALLOWED_MANIFEST_ROUTES,
)
from factor_evaluation.admission import (
    ALLOWED_MANIFEST_SCHEMAS,
    audit_factor_stream,
    export_admitted_factors_manifest,
    validate_factor_manifest,
)

__all__ = [
    "ALLOWED_MANIFEST_ROUTES",
    "ALLOWED_MANIFEST_SCHEMAS",
    "main",
    "verify_manifest_dict",
]


def _load_wide_frame(path: Path) -> pd.DataFrame:
    suf = path.suffix.lower()
    if suf in (".parquet", ".pq"):
        df = pd.read_parquet(path)
    elif suf == ".csv":
        df = pd.read_csv(path, index_col=0)
    else:
        raise ValueError(f"Unsupported file format for {path}: expected .parquet/.pq/.csv")
    df = df.copy()
    df.index = parse_datetime_index(df.index, str(path))
    return df.sort_index()


def verify_manifest_dict(raw: dict[str, Any]) -> list[str]:
    """Fail-closed validation of a ``factor_manifest/1.0`` dict (delegates to SSOT validator)."""
    return validate_factor_manifest(raw)


def _cmd_verify_manifest(args: argparse.Namespace) -> int:
    path = Path(args.manifest)
    if not path.exists():
        print(f"ERROR: manifest not found: {path}", file=sys.stderr)
        return 2
    def _reject_json_const(token: str) -> Any:
        raise ValueError(f"Non-standard JSON constant not allowed: {token}")

    def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key not allowed: {k!r}")
            out[k] = v
        return out

    try:
        raw = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_json_const,
            object_pairs_hook=_reject_dup_keys,
        )
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        print(f"ERROR: invalid JSON in {path}: {exc}", file=sys.stderr)
        return 2

    errors = verify_manifest_dict(raw)
    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1

    n_factors = len(raw.get("factors", {}))
    has_sha = bool(raw.get("manifest_sha256"))
    print(
        f"OK: {path.name} valid ({raw.get('schema_version')}, "
        f"{n_factors} admitted factors, sha256_verified={has_sha})"
    )
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    factors_dir = Path(args.factors_dir)
    if not factors_dir.is_dir():
        print(f"ERROR: factors-dir not found: {factors_dir}", file=sys.stderr)
        return 2

    factor_files = sorted(
        p for p in factors_dir.iterdir() if p.is_file() and p.suffix.lower() in (".parquet", ".pq", ".csv")
    )
    if not factor_files:
        print(f"ERROR: no .parquet/.csv factor files found in {factors_dir}", file=sys.stderr)
        return 2

    name_to_path: dict[str, Path] = {}
    for p in factor_files:
        if p.stem in name_to_path:
            print(
                f"ERROR: duplicate factor stem {p.stem!r}: {name_to_path[p.stem].name} vs {p.name}",
                file=sys.stderr,
            )
            return 2
        name_to_path[p.stem] = p
    close_df = _load_wide_frame(Path(args.close))
    raw_eligible = _load_wide_frame(Path(args.eligible))
    if raw_eligible.isna().any().any():
        print(
            f"ERROR: eligible panel {args.eligible} contains NaN/missing values (refusing silent True coercion)",
            file=sys.stderr,
        )
        return 2
    for col, dtype in zip(raw_eligible.columns, raw_eligible.dtypes, strict=True):
        if pd.api.types.is_bool_dtype(dtype):
            continue
        if pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_complex_dtype(dtype):
            vals = raw_eligible[col].to_numpy()
            if ((vals == 0) | (vals == 1)).all():
                continue
        print(
            f"ERROR: eligible panel {args.eligible} column {col!r} has non-boolean dtype/values ({dtype}); "
            "refusing unsafe .astype(bool) coercion",
            file=sys.stderr,
        )
        return 2
    eligible_df = raw_eligible.astype(bool)

    batch = audit_factor_stream(
        factor_names=list(name_to_path.keys()),
        loader=lambda n: _load_wide_frame(name_to_path[n]),
        close=close_df,
        eligible=eligible_df,
        primary_horizon=args.primary_horizon,
        entry_shift=args.entry_shift,
        fdr_method=args.fdr_method,
        fdr_alpha=args.fdr_alpha,
        total_trials=args.total_trials,
        strict_mode=args.strict,
        checkpoint_path=args.checkpoint,
    )

    if args.out_summary:
        out_sum = Path(args.out_summary)
        out_sum.parent.mkdir(parents=True, exist_ok=True)
        batch.summary.to_csv(out_sum, index=False)

    if args.out_manifest:
        export_admitted_factors_manifest(
            batch,
            args.out_manifest,
            default_horizon=args.primary_horizon,
            factor_compute_commit=args.factor_compute_commit,
            factor_evaluation_commit=args.factor_evaluation_commit,
            eval_universe=args.eval_universe,
            eval_window=args.eval_window,
            source_repo=args.source_repo,
            include_metrics=True,
        )

    print(
        f"Audited {len(name_to_path)} factors: "
        f"MAIN_POOL={len(batch.main_pool)}, GATE_ONLY={len(batch.gate_only)}, "
        f"ENTRY_OVERLAY={len(batch.entry_overlay)}, REGIME_SCOPED={len(batch.regime_scoped)}, "
        f"CONDITIONAL_REGIME={len(batch.conditional_regime)}, "
        f"REJECT={len(batch.rejected)}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="factor-eval",
        description="Unified factor-layer admission gatekeeper CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ver = sub.add_parser(
        "verify-manifest",
        help="Verify schema, tamper-evident SHA-256, and route contracts of a factor_manifest/1.0 JSON.",
    )
    p_ver.add_argument("manifest", help="Path to factor_manifest/1.0 JSON file")
    p_ver.set_defaults(func=_cmd_verify_manifest)

    p_aud = sub.add_parser(
        "audit",
        help="Run constant-memory streaming Gate 0-7 admission over a directory of factor panels.",
    )
    p_aud.add_argument("--factors-dir", required=True, help="Directory of wide factor .parquet/.csv files")
    p_aud.add_argument("--close", required=True, help="Path to wide close price panel (.parquet/.csv)")
    p_aud.add_argument("--eligible", required=True, help="Path to wide boolean eligible mask (.parquet/.csv)")
    p_aud.add_argument("--primary-horizon", type=int, default=20)
    p_aud.add_argument("--entry-shift", type=int, default=1)
    p_aud.add_argument("--fdr-method", choices=("BH", "BY"), default="BY")
    p_aud.add_argument("--fdr-alpha", type=float, default=0.05)
    p_aud.add_argument("--total-trials", type=int, default=None)
    p_aud.add_argument("--strict", action="store_true", help="Enable strict production gatekeeper defaults")
    p_aud.add_argument("--checkpoint", default=None, help="Optional JSONL checkpoint file for resume")
    p_aud.add_argument("--out-manifest", default=None, help="Output path for signed factor_manifest/1.0 JSON")
    p_aud.add_argument("--out-summary", default=None, help="Output path for summary CSV")
    p_aud.add_argument("--factor-compute-commit", default="")
    p_aud.add_argument("--factor-evaluation-commit", default="")
    p_aud.add_argument("--eval-universe", default="")
    p_aud.add_argument("--eval-window", default="")
    p_aud.add_argument("--source-repo", default="")
    p_aud.set_defaults(func=_cmd_audit)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
