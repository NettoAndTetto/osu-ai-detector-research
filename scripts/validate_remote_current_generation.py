from __future__ import annotations

"""Fail-closed validator for the two preregistered current-generation runs.

This is intentionally not a general "ignore generation errors" helper.  It
accepts one fixed deterministic failure and authenticates every retained row,
source file, output file, and generation log before a run may continue or be
packaged.
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


GENERATOR_COMMIT = "f345d7dbd5e9fc94741c81e3f08dc2fd0d048a70"
FAILURE_KEY = (2523916, 101)
FAILURE_ERROR = "AssertionError: No timing points found in beatmap."
SEED_DIFFICULTIES = {101: 2.8, 202: 4.2, 303: 5.6}
STAGES = {
    "v32-current-2026-05-18": {
        "config": "v32",
        "model_path": "OliBomby/Mapperatorinator-v32",
        "model_revision": "74f22583400d259bf424819e11027c17933efe54",
        "usable": 119,
        "errors": 1,
    },
    "v32-mini-current-2026-05-18": {
        "config": "v32-mini",
        "model_path": "OliBomby/Mapperatorinator-v32-mini",
        "model_revision": "7807f0dc70cab671be012e1f5ddf945b0b8b7278",
        "usable": 120,
        "errors": 0,
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def resolve_declared(path_text: object, *, required_root: Path, context: str) -> Path:
    path = Path(str(path_text or "")).resolve()
    root = required_root.resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{context} escapes {root}: {path}") from exc
    if not path.is_file():
        raise ValueError(f"{context} does not exist: {path}")
    return path


def expected_sources(reference_manifest: Path) -> tuple[set[tuple[int, int]], dict[int, dict[str, str]]]:
    manifest = load_object(reference_manifest)
    records = manifest.get("records")
    if not isinstance(records, list) or len(records) != 120:
        raise ValueError("reference cohort manifest must contain exactly 120 rows")
    keys: set[tuple[int, int]] = set()
    sources: dict[int, dict[str, str]] = {}
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"reference row {index} is not an object")
        key = (int(record["set_id"]), int(record["seed"]))
        if key in keys:
            raise ValueError(f"reference cohort duplicates {key}")
        keys.add(key)
        identity = {
            "reference_sha256": str(record["reference_sha256"]).casefold(),
            "audio_sha256": str(record["audio_sha256"]).casefold(),
        }
        old = sources.setdefault(key[0], identity)
        if old != identity:
            raise ValueError(f"reference cohort has inconsistent source hashes for {key[0]}")
    expected_keys = {(set_id, seed) for set_id in sources for seed in SEED_DIFFICULTIES}
    if keys != expected_keys or len(sources) != 40:
        raise ValueError("reference cohort is not the preregistered 40 x 3 design")
    return keys, sources


def validate(args: argparse.Namespace) -> dict[str, Any]:
    contract = STAGES[args.stage]
    manifest = load_object(args.manifest)
    exact_header = {
        "schema_version": 2,
        "generator_repository": "https://github.com/OliBomby/Mapperatorinator",
        "generator_commit": GENERATOR_COMMIT,
        "source_revision": "current",
        "config": contract["config"],
        "corpus_variant": contract["config"],
        "model_path": contract["model_path"],
        "model_revision": contract["model_revision"],
        "lora_adapter_name": None,
        "lora_path": None,
        "lora_revision": None,
        "lora_weight_sha256": None,
        "preregistration_manifest": None,
        "preregistration_manifest_sha256": None,
        "split": "train",
        "duration_ms": 45_000,
        "precision": "bf16",
        "seeds": [101, 202, 303],
        "difficulties": [2.8, 4.2, 5.6],
        "seed_difficulties": [
            {"seed": 101, "difficulty": 2.8},
            {"seed": 202, "difficulty": 4.2},
            {"seed": 303, "difficulty": 5.6},
        ],
    }
    for field, expected in exact_header.items():
        if manifest.get(field) != expected:
            raise ValueError(f"manifest {field} drifted: {manifest.get(field)!r}")

    expected_keys, source_identities = expected_sources(args.reference_manifest)
    rows = manifest.get("records")
    if not isinstance(rows, list) or len(rows) != 120:
        raise ValueError("manifest must contain exactly 120 planned rows")
    observed_keys: set[tuple[int, int]] = set()
    successes = 0
    errors = 0
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"row {index} is not an object")
        key = (int(row.get("set_id", -1)), int(row.get("seed", -1)))
        if key in observed_keys:
            raise ValueError(f"manifest duplicates key {key}")
        observed_keys.add(key)
        common = {
            "config": contract["config"],
            "source_revision": "current",
            "model_path": contract["model_path"],
            "model_revision": contract["model_revision"],
            "lora_adapter_name": None,
            "lora_path": None,
            "lora_revision": None,
            "lora_weight_sha256": None,
        }
        for field, expected in common.items():
            if row.get(field) != expected:
                raise ValueError(f"row {index} {field} drifted")
        if key == FAILURE_KEY and contract["errors"] == 1:
            expected_failure = {
                "status": "error",
                **common,
                "set_id": FAILURE_KEY[0],
                "seed": FAILURE_KEY[1],
                "error": FAILURE_ERROR,
            }
            if row != expected_failure:
                raise ValueError("the registered failure row is not byte-contract equivalent")
            errors += 1
            continue
        if row.get("status") not in {"generated", "cached"}:
            raise ValueError(f"row {index} has unregistered status {row.get('status')!r}")
        expected_difficulty = SEED_DIFFICULTIES[key[1]]
        if row.get("difficulty") != expected_difficulty or row.get("hitsounded") != (key[1] == 202):
            raise ValueError(f"row {index} conditioning drifted")
        identity = source_identities[key[0]]
        for field, expected in identity.items():
            if str(row.get(field) or "").casefold() != expected:
                raise ValueError(f"row {index} {field} differs from the frozen source cohort")
        reference = resolve_declared(row.get("reference"), required_root=args.source_root, context=f"row {index} reference")
        audio = resolve_declared(row.get("audio"), required_root=args.source_root, context=f"row {index} audio")
        output = resolve_declared(row.get("output"), required_root=args.output_root, context=f"row {index} output")
        if sha256_file(reference) != identity["reference_sha256"]:
            raise ValueError(f"row {index} reference bytes drifted")
        if sha256_file(audio) != identity["audio_sha256"]:
            raise ValueError(f"row {index} audio bytes drifted")
        if sha256_file(output) != str(row.get("output_sha256") or "").casefold():
            raise ValueError(f"row {index} output bytes drifted")
        expected_output = (args.output_root / str(key[0]) / f"seed{key[1]}" / "beatmap.osu").resolve()
        if output != expected_output:
            raise ValueError(f"row {index} output layout drifted")
        sample = output.with_name("sample.json")
        if load_object(sample) != row:
            raise ValueError(f"row {index} sample.json differs from its manifest row")
        if isinstance(row.get("objects"), bool) or int(row.get("objects", 0)) <= 0:
            raise ValueError(f"row {index} has no usable hit objects")
        successes += 1
    if observed_keys != expected_keys:
        raise ValueError("manifest keys differ from the preregistered 40 x 3 cohort")
    expected_counts = (int(contract["usable"]), int(contract["errors"]))
    if (successes, errors) != expected_counts:
        raise ValueError(
            f"expected exactly {expected_counts[0]} successes and {expected_counts[1]} "
            f"errors, got {successes}/{errors}"
        )

    output_files = [path for path in args.output_root.rglob("*") if path.is_file()]
    expected_output_files = 2 * successes
    if len(output_files) != expected_output_files or any(
        path.name not in {"beatmap.osu", "sample.json"} for path in output_files
    ):
        raise ValueError(
            f"generated payload inventory is not exactly {successes} pairs: "
            f"{len(output_files)} files"
        )
    log_text = args.log.read_text(encoding="utf-8")
    expected_summary = f"({successes} ok, {errors} errors)"
    if expected_summary not in log_text:
        raise ValueError("generation log does not preserve the exact final summary")
    if errors:
        expected_line = (
            f"[112/120] {FAILURE_KEY[0]} seed={FAILURE_KEY[1]}: {FAILURE_ERROR}"
        )
        if expected_line not in log_text:
            raise ValueError("generation log does not preserve the exact registered failure")
    failure = (
        {"set_id": FAILURE_KEY[0], "seed": FAILURE_KEY[1], "error": FAILURE_ERROR}
        if errors
        else None
    )
    return {
        "schema_version": 1,
        "status": (
            "verified_complete_with_registered_attrition"
            if errors
            else "verified_complete"
        ),
        "policy_id": (
            f"{args.stage}-empty-timing-2523916-seed101/v1" if errors else None
        ),
        "stage": args.stage,
        "manifest": str(args.manifest),
        "manifest_sha256": sha256_file(args.manifest),
        "generation_log": str(args.log),
        "generation_log_sha256": sha256_file(args.log),
        "reference_manifest": str(args.reference_manifest),
        "reference_manifest_sha256": sha256_file(args.reference_manifest),
        "counts": {"planned": 120, "usable": successes, "errors": errors},
        "failure": failure,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=sorted(STAGES))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--reference-manifest", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    receipt = validate(args)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.receipt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
