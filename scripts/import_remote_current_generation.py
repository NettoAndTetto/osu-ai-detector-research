from __future__ import annotations

"""Safely import the exact current V32/V32-mini remote generation package."""

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from osu_ai_detector.corpus_integrity import verify_generation_manifests  # noqa: E402


REMOTE_ROOT = "/home/pkudsa/osu-ai-v32/current-generation"
REMOTE_SOURCE = "/home/pkudsa/osu-ai-v32/workspace/osu_ai_detection/data/paired_v3/source"
GENERATOR_COMMIT = "f345d7dbd5e9fc94741c81e3f08dc2fd0d048a70"
FAILURE_KEY = (2523916, 101)
FAILURE_ERROR = "AssertionError: No timing points found in beatmap."
STAGES = {
    "v32-current-2026-05-18": {
        "config": "v32",
        "model_path": "OliBomby/Mapperatorinator-v32",
        "model_revision": "74f22583400d259bf424819e11027c17933efe54",
        "usable": 119,
        "errors": 1,
        "status": "verified_complete_with_registered_attrition",
    },
    "v32-mini-current-2026-05-18": {
        "config": "v32-mini",
        "model_path": "OliBomby/Mapperatorinator-v32-mini",
        "model_revision": "7807f0dc70cab671be012e1f5ddf945b0b8b7278",
        "usable": 120,
        "errors": 0,
        "status": "verified_complete",
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_members(archive: tarfile.TarFile) -> list[tarfile.TarInfo]:
    members = archive.getmembers()
    if not members:
        raise ValueError("remote generation archive is empty")
    allowed_files = {
        "state/v32-current-2026-05-18_generation.json",
        "state/v32-mini-current-2026-05-18_generation.json",
        "state/current-generation-validation.json",
        "state/v32-current-2026-05-18_validation.json",
        "state/v32-mini-current-2026-05-18_validation.json",
        "state/gpu_identity.txt",
        "state/started_utc.txt",
        "state/finished_utc.txt",
        "logs/v32-current-2026-05-18.log",
        "logs/v32-mini-current-2026-05-18.log",
    }
    payload_files: set[str] = set()
    seen_members: set[str] = set()
    for member in members:
        name = PurePosixPath(member.name)
        if name.is_absolute() or ".." in name.parts:
            raise ValueError(f"unsafe archive path: {member.name!r}")
        if member.issym() or member.islnk() or member.isdev() or member.isfifo():
            raise ValueError(f"archive contains a non-regular payload: {member.name!r}")
        normalized = name.as_posix().rstrip("/")
        if normalized in seen_members:
            raise ValueError(f"archive duplicates a payload path: {normalized}")
        seen_members.add(normalized)
        if member.isdir():
            continue
        if not member.isfile():
            raise ValueError(f"unsupported archive member type: {member.name!r}")
        if normalized in allowed_files:
            payload_files.add(normalized)
            continue
        parts = name.parts
        if (
            len(parts) == 6
            and parts[0] == "generated"
            and parts[1] in STAGES
            and parts[2].isdigit()
            and parts[3].startswith("seed")
            and parts[3][4:].isdigit()
            and parts[4] in {"beatmap.osu", "sample.json"}
        ):
            # A trailing archive implementation component would make len=6;
            # the actual expected layout has five components and is handled below.
            raise ValueError(f"unexpected generated payload depth: {normalized}")
        if (
            len(parts) == 5
            and parts[0] == "generated"
            and parts[1] in STAGES
            and parts[2].isdigit()
            and parts[3].startswith("seed")
            and parts[3][4:].isdigit()
            and parts[4] in {"beatmap.osu", "sample.json"}
        ):
            payload_files.add(normalized)
            continue
        raise ValueError(f"unexpected archive payload: {normalized}")
    if not allowed_files.issubset(payload_files):
        raise ValueError(f"archive is missing evidence files: {sorted(allowed_files - payload_files)}")
    generated = [name for name in payload_files if name.startswith("generated/")]
    expected_generated = 2 * sum(int(stage["usable"]) for stage in STAGES.values())
    if len(generated) != expected_generated:
        raise ValueError(
            f"expected {expected_generated} generated payload files, observed {len(generated)}"
        )
    return members


def _validate_remote_receipt(
    *,
    stage: str,
    receipt_path: Path,
    manifest_path: Path,
    log_path: Path,
) -> dict[str, Any]:
    value = json.loads(receipt_path.read_text(encoding="utf-8"))
    contract = STAGES[stage]
    errors = int(contract["errors"])
    expected = {
        "schema_version": 1,
        "status": contract["status"],
        "policy_id": (
            f"{stage}-empty-timing-2523916-seed101/v1" if errors else None
        ),
        "stage": stage,
        "manifest_sha256": _sha256(manifest_path),
        "generation_log_sha256": _sha256(log_path),
        "reference_manifest_sha256": _sha256(
            ROOT / "data/manifests/paired_v3_v30-2025-08-27_generation.json"
        ),
        "counts": {
            "planned": 120,
            "usable": int(contract["usable"]),
            "errors": errors,
        },
        "failure": (
            {
                "set_id": FAILURE_KEY[0],
                "seed": FAILURE_KEY[1],
                "error": FAILURE_ERROR,
            }
            if errors
            else None
        ),
    }
    for field, required in expected.items():
        if value.get(field) != required:
            raise ValueError(f"{receipt_path.name}: {field} differs from the closed contract")
    return value


def _relative_remote(value: Any, prefix: str, context: str) -> str:
    text = str(value or "").replace("\\", "/")
    prefix = prefix.rstrip("/")
    if not text.startswith(prefix + "/"):
        raise ValueError(f"{context} is outside the registered remote prefix: {text}")
    suffix = PurePosixPath(text[len(prefix) + 1 :])
    if not suffix.parts or ".." in suffix.parts:
        raise ValueError(f"{context} has an unsafe suffix")
    return suffix.as_posix()


def _expected_set_ids() -> set[int]:
    manifest = json.loads(
        (ROOT / "data/manifests/paired_v3_v30-2025-08-27_generation.json").read_text(
            encoding="utf-8"
        )
    )
    return {int(record["set_id"]) for record in manifest["records"]}


def _rewrite_manifest(
    source: Path,
    destination: Path,
    *,
    stage: str,
    archive_sha256: str,
    staged_output_root: Path,
    generation_log_sha256: str,
    validation_receipt_sha256: str,
) -> dict[str, Any]:
    value = json.loads(source.read_text(encoding="utf-8"))
    expected = STAGES[stage]
    for field, required in {
        "schema_version": 2,
        "generator_repository": "https://github.com/OliBomby/Mapperatorinator",
        "generator_commit": GENERATOR_COMMIT,
        "source_revision": "current",
        "config": expected["config"],
        "corpus_variant": expected["config"],
        "model_path": expected["model_path"],
        "model_revision": expected["model_revision"],
        "split": "train",
        "duration_ms": 45_000,
        "precision": "bf16",
    }.items():
        if value.get(field) != required:
            raise ValueError(f"{source.name}: {field} drifted: {value.get(field)!r}")
    records = value.get("records")
    if not isinstance(records, list) or len(records) != 120:
        raise ValueError(f"{source.name}: expected 120 records")
    expected_sets = _expected_set_ids()
    keys: set[tuple[int, int]] = set()
    errors = 0
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"{source.name}: row {index} is not an object")
        set_id, seed = int(record["set_id"]), int(record["seed"])
        keys.add((set_id, seed))
        if (set_id, seed) == FAILURE_KEY and int(expected["errors"]) == 1:
            expected_failure = {
                "status": "error",
                "config": expected["config"],
                "source_revision": "current",
                "model_path": expected["model_path"],
                "model_revision": expected["model_revision"],
                "lora_adapter_name": None,
                "lora_path": None,
                "lora_revision": None,
                "lora_weight_sha256": None,
                "set_id": FAILURE_KEY[0],
                "seed": FAILURE_KEY[1],
                "error": FAILURE_ERROR,
            }
            if record != expected_failure:
                raise ValueError(f"{source.name}: registered failure row drifted")
            errors += 1
            continue
        if record.get("status") not in {"generated", "cached"}:
            raise ValueError(f"{source.name}: row {index} is not successful")
        output_suffix = _relative_remote(
            record.get("output"), f"{REMOTE_ROOT}/generated/{stage}", f"row {index} output"
        )
        expected_suffix = f"{set_id}/seed{seed}/beatmap.osu"
        if output_suffix != expected_suffix:
            raise ValueError(f"{source.name}: row {index} output layout drifted")
        staged_output = staged_output_root / expected_suffix
        staged_sample = staged_output.with_name("sample.json")
        if not staged_output.is_file() or _sha256(staged_output) != record.get("output_sha256"):
            raise ValueError(f"{source.name}: row {index} output bytes drifted")
        if not staged_sample.is_file():
            raise ValueError(f"{source.name}: row {index} sample.json is missing")
        sample_value = json.loads(staged_sample.read_text(encoding="utf-8"))
        if sample_value != record:
            raise ValueError(f"{source.name}: row {index} sample.json differs from the manifest")
        record["output"] = f"data/paired_v3/generated/{stage}/{expected_suffix}"
        for field in ("reference", "audio"):
            suffix = _relative_remote(record.get(field), REMOTE_SOURCE, f"row {index} {field}")
            local_source = ROOT / "data/paired_v3/source" / suffix
            if not local_source.is_file() or _sha256(local_source) != record.get(f"{field}_sha256"):
                raise ValueError(f"{source.name}: row {index} {field} bytes drifted")
            record[field] = f"data/paired_v3/source/{suffix}"
    if {set_id for set_id, _seed in keys} != expected_sets or {seed for _set, seed in keys} != {
        101, 202, 303
    } or len(keys) != 120:
        raise ValueError(f"{source.name}: set/seed cohort differs from the preregistration")
    if errors != int(expected["errors"]):
        raise ValueError(
            f"{source.name}: expected {expected['errors']} closed attrition rows"
        )
    original_sha = _sha256(source)
    original_snapshot = value.get("model_snapshot_path")
    value["model_snapshot_path"] = (
        f"hf://{expected['model_path']}@{expected['model_revision']}"
    )
    remote_transfer: dict[str, Any] = {
        "schema_version": 2,
        "archive_sha256": archive_sha256,
        "original_manifest_sha256": original_sha,
        "generation_log_sha256": generation_log_sha256,
        "validation_receipt_sha256": validation_receipt_sha256,
        "original_model_snapshot_path": original_snapshot,
        "path_rebase": {
            f"{REMOTE_ROOT}/generated/{stage}": f"data/paired_v3/generated/{stage}",
            REMOTE_SOURCE: "data/paired_v3/source",
        },
    }
    if errors:
        remote_transfer["registered_attrition"] = {
            "policy_id": f"{stage}-empty-timing-2523916-seed101/v1",
            "counts": {"planned": 120, "usable": 119, "errors": 1},
            "failure": {
                "set_id": FAILURE_KEY[0],
                "seed": FAILURE_KEY[1],
                "error": FAILURE_ERROR,
            },
        }
    value["remote_transfer"] = remote_transfer
    destination.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "original_sha256": original_sha,
        "rewritten_sha256": _sha256(destination),
        "generation_log_sha256": generation_log_sha256,
        "validation_receipt_sha256": validation_receipt_sha256,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--archive-sha256", help="Expected digest from the remote .sha256 sidecar")
    parser.add_argument(
        "--receipt",
        type=Path,
        default=ROOT / "artifacts/current_generation_import_receipt.json",
    )
    args = parser.parse_args()
    archive_path = args.archive.resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(archive_path)
    archive_sha = _sha256(archive_path)
    if args.archive_sha256 and archive_sha != args.archive_sha256.casefold():
        raise SystemExit("remote current-generation archive SHA-256 mismatch")

    targets = {
        stage: ROOT / "data/paired_v3/generated" / stage for stage in STAGES
    }
    manifests = {
        stage: ROOT / "data/manifests" / f"paired_v3_{stage}_generation.json"
        for stage in STAGES
    }
    evidence_targets = {
        stage: ROOT / "artifacts/current-generation/imported" / stage for stage in STAGES
    }
    run_evidence_target = ROOT / "artifacts/current-generation/imported/_run"
    existing = [
        path
        for path in [
            *targets.values(),
            *manifests.values(),
            *evidence_targets.values(),
            run_evidence_target,
        ]
        if path.exists()
    ]
    if existing:
        raise SystemExit(f"refusing to overwrite an existing current-generation import: {existing}")

    staging_parent = ROOT / "artifacts/importing"
    staging_parent.mkdir(parents=True, exist_ok=True)
    installed: list[Path] = []
    with tempfile.TemporaryDirectory(prefix="current-generation-", dir=staging_parent) as raw:
        staging = Path(raw)
        with tarfile.open(archive_path, "r:gz") as archive:
            members = _safe_members(archive)
            archive.extractall(staging, members=members, filter="data")
        validation = json.loads(
            (staging / "state/current-generation-validation.json").read_text(encoding="utf-8")
        )
        if (
            validation.get("schema_version") != 2
            or validation.get("status") != "verified_complete_with_registered_attrition"
            or validation.get("counts")
            != {
                "v32-current-2026-05-18": 119,
                "v32-mini-current-2026-05-18": 120,
            }
        ):
            raise ValueError("remote package validation receipt is incomplete")

        rewritten: dict[str, dict[str, Any]] = {}
        staged_manifests: dict[str, Path] = {}
        for stage in STAGES:
            source_manifest = staging / "state" / f"{stage}_generation.json"
            generation_log = staging / "logs" / f"{stage}.log"
            validation_receipt = staging / "state" / f"{stage}_validation.json"
            _validate_remote_receipt(
                stage=stage,
                receipt_path=validation_receipt,
                manifest_path=source_manifest,
                log_path=generation_log,
            )
            staged_manifest = staging / f"paired_v3_{stage}_generation.json"
            rewritten[stage] = _rewrite_manifest(
                source_manifest,
                staged_manifest,
                stage=stage,
                archive_sha256=archive_sha,
                staged_output_root=staging / "generated" / stage,
                generation_log_sha256=_sha256(generation_log),
                validation_receipt_sha256=_sha256(validation_receipt),
            )
            staged_manifests[stage] = staged_manifest

        try:
            for stage, target in targets.items():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(staging / "generated" / stage), str(target))
                installed.append(target)
            manifest_temporaries: dict[str, Path] = {}
            verification_manifests: list[Path] = []
            for stage, final in manifests.items():
                final.parent.mkdir(parents=True, exist_ok=True)
                temporary = final.with_suffix(final.suffix + f".importing-{os.getpid()}")
                shutil.copy2(staged_manifests[stage], temporary)
                manifest_temporaries[stage] = temporary
                verification = staging / f"verified-successes-{stage}.json"
                verification_value = json.loads(
                    staged_manifests[stage].read_text(encoding="utf-8")
                )
                verification_value["records"] = [
                    record
                    for record in verification_value["records"]
                    if record.get("status") in {"generated", "cached"}
                ]
                verification_value.pop("remote_transfer", None)
                verification.write_text(
                    json.dumps(verification_value, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                verification_manifests.append(verification)
            verified = verify_generation_manifests(
                verification_manifests, project_root=ROOT
            )
            expected_verified = sum(int(stage["usable"]) for stage in STAGES.values())
            if len(verified) != expected_verified:
                raise ValueError(
                    f"expected {expected_verified} verified imported records, observed {len(verified)}"
                )
            for stage, evidence_target in evidence_targets.items():
                evidence_target.parent.mkdir(parents=True, exist_ok=True)
                evidence_staging = staging / f"evidence-{stage}"
                evidence_staging.mkdir()
                shutil.copy2(
                    staging / "state" / f"{stage}_generation.json",
                    evidence_staging / "original-generation-manifest.json",
                )
                shutil.copy2(
                    staging / "state" / f"{stage}_validation.json",
                    evidence_staging / "remote-validation.json",
                )
                shutil.copy2(
                    staging / "logs" / f"{stage}.log",
                    evidence_staging / "generation.log",
                )
                shutil.move(str(evidence_staging), str(evidence_target))
                installed.append(evidence_target)
            run_evidence_target.parent.mkdir(parents=True, exist_ok=True)
            run_evidence_staging = staging / "evidence-run"
            run_evidence_staging.mkdir()
            for relative in (
                "state/current-generation-validation.json",
                "state/gpu_identity.txt",
                "state/started_utc.txt",
                "state/finished_utc.txt",
            ):
                source = staging / relative
                shutil.copy2(source, run_evidence_staging / source.name)
            (run_evidence_staging / "archive.sha256").write_text(
                archive_sha + "\n", encoding="ascii"
            )
            shutil.move(str(run_evidence_staging), str(run_evidence_target))
            installed.append(run_evidence_target)
            for stage, final in manifests.items():
                manifest_temporaries[stage].replace(final)
                installed.append(final)
        except Exception:
            for path in reversed(installed):
                if path.is_dir():
                    shutil.rmtree(path)
                elif path.exists():
                    path.unlink()
            for final in manifests.values():
                for temporary in final.parent.glob(final.name + ".importing-*"):
                    temporary.unlink(missing_ok=True)
            raise

    receipt = {
        "schema_version": 1,
        "status": "verified",
        "imported_at_utc": datetime.now(timezone.utc).isoformat(),
        "archive": str(archive_path),
        "archive_sha256": archive_sha,
        "generator_commit": GENERATOR_COMMIT,
        "stages": {
            stage: {
                **rewritten[stage],
                "manifest": str(manifests[stage]),
                "manifest_sha256": _sha256(manifests[stage]),
                "output_root": str(targets[stage]),
                "planned_records": 120,
                "usable_records": int(STAGES[stage]["usable"]),
                "registered_errors": int(STAGES[stage]["errors"]),
                "evidence_root": str(evidence_targets[stage]),
            }
            for stage in STAGES
        },
        "core_verified_records": sum(int(stage["usable"]) for stage in STAGES.values()),
        "run_evidence_root": str(run_evidence_target),
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.receipt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
