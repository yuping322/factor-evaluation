"""Independent admission of pinned, recomputed panels. Never load candidate code."""

import argparse
import hashlib
import io
import json
import re
from pathlib import Path

import pandas as pd

from ._validate import parse_datetime_index
from .admission import (
    compute_manifest_sha256,
    export_admitted_factors_manifest,
    validate_factor_manifest,
)
from .research_admission import audit_candidates


def _parse(raw):
    def reject(value):
        raise ValueError(f"invalid JSON constant {value}")

    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("duplicate JSON key")
        return dict(pairs)

    return json.loads(raw, parse_constant=reject, object_pairs_hook=unique)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _checked(path, pin):
    raw = path.read_bytes()
    if _sha(raw) != pin:
        raise ValueError(f"untrusted input {path.name}")
    return raw


def audit(folder, pin, *, fe_commit):
    """The reviewer pins request.json independently after checking PIT and producer provenance."""
    req = _parse(_checked(folder / "request.json", pin))
    if req["schema"] != "frozen-panels/v1" or req["basis"] != "declared_known_at":
        raise ValueError("requires original observed panels")
    if not re.fullmatch("[a-f0-9]{40}", fe_commit) or not re.fullmatch(
        "[a-f0-9]{40}", req["factor_compute_commit"]
    ):
        raise ValueError("expected full release commits")

    def read(key):
        digest = req["files"][key]
        if not re.fullmatch("[a-f0-9]{64}", digest):
            raise ValueError("invalid panel digest")
        return pd.read_parquet(io.BytesIO(_checked(folder / (digest + ".parquet"), digest)))

    lib = req["library"]
    if validate_factor_manifest(lib) or not lib["factors"]:
        raise ValueError("a nonempty verified comparison library is required")
    close = read("close")
    if str(close.index[-1].date()) != req["through"] or not req["implementations"]:
        raise ValueError("wrong evaluation window or missing implementations")
    eligible = read("eligible")
    existing = {}
    for name, entry in lib["factors"].items():
        if (
            not entry["gate6_pass"]
            or entry["route"] != "MAIN_POOL"
            or entry.get("target_regimes")
            or entry.get("valid_regime")
        ):
            raise ValueError("expected admitted main pool library")
        panel = read("existing/" + name)
        if not panel.where(eligible).notna().any().any():
            raise ValueError("empty comparison series")
        existing[name] = panel
    factors = {}
    prefixes = {}
    for name, info in req["implementations"].items():
        if name != "rsi_" + _sha(info["expression"].encode()) or not re.fullmatch(
            "[a-f0-9]{64}", info["source_sha256"]
        ):
            raise ValueError("invalid implementation identity")
        factors[name] = read("factor/" + name)
        prefixes[name] = read("prefix/" + name)
    batch, errors = audit_candidates(
        factors,
        close,
        eligible=eligible,
        execution_price=read("execution_price"),
        tradable=read("tradable"),
        sell_tradable=read("can_sell") if "can_sell" in req["files"] else None,
        industry=read("industry"),
        liquidity=read("liquidity"),
        existing_library=existing,
        truncated_factors=prefixes,
        cutoff=parse_datetime_index(pd.Index([req["cutoff"]]), "cutoff")[0],
        total_trials=req["total_trials"],
        primary_horizon=10,
        entry_shift=1,
        min_overlap_dates=40,
    )
    if errors:
        raise ValueError(f"invalid independent prefixes: {errors}")
    manifest = export_admitted_factors_manifest(
        batch,
        factor_compute_commit=req["factor_compute_commit"],
        factor_evaluation_commit=fe_commit,
        default_horizon=10,
        include_metrics=True,
        eval_window=f"{close.index[0].date()}/{req['through']}",
    )
    manifest["evaluation"] = {
        k: req[k]
        for k in (
            "panel_digest",
            "snapshot_id",
            "total_trials",
            "through",
            "evaluation_digest",
            "round",
            "source_commit",
        )
    }
    manifest["evaluation"].update(
        request_sha256=pin, library_sha256=lib["manifest_sha256"], primary_horizon=10, entry_shift=1
    )
    for name, entry in manifest["factors"].items():
        info = req["implementations"][name]
        entry.update(
            expression=info["expression"],
            source_sha256=info["source_sha256"],
            estimated_half_life_days=batch.results[name].to_dict()["half_life_days"],
            best_horizon=10,
        )
    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)
    if errors := validate_factor_manifest(manifest):
        raise ValueError(errors)
    return batch.to_dict(), manifest


def verify_inputs(path, proof_pin, request_pin):
    proof = _parse(_checked(path, proof_pin))
    if (
        proof.get("schema") != "verified-inputs/v1"
        or proof.get("request_sha256") != request_pin
        or proof.get("known_at_verified") is not True
        or proof.get("point_in_time_universe") is not True
        or proof.get("library_verified") is not True
    ):
        raise ValueError("independent PIT and comparison library verification required")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--pin", required=True)
    p.add_argument("--proof", type=Path, required=True)
    p.add_argument("--proof-pin", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    verify_inputs(a.proof, a.proof_pin, a.pin)
    from importlib.metadata import distribution

    from .admission import _evaluation_commit

    try:
        commit = _evaluation_commit("")
    except ValueError:
        direct = _parse(distribution("factor-evaluation").read_text("direct_url.json") or "{}")
        commit = direct.get("vcs_info", {}).get("commit_id", "")
    report, manifest = audit(a.folder, a.pin, fe_commit=commit)
    manifest["evaluation"]["proof_sha256"] = a.proof_pin
    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)
    a.output.mkdir(parents=True, exist_ok=False)

    def save(name, value):
        (a.output / name).write_text(
            json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    save("audit.json", report)
    if manifest["factors"]:
        save("admitted_factors_manifest.json", manifest)
    print(
        json.dumps(
            {"admitted": sorted(manifest["factors"]), "request_sha256": a.pin}, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
