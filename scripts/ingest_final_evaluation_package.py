#!/usr/bin/env python3
"""Verify and safely extract the exact final-evaluation delivery archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Mapping


PACKAGE_MANIFEST = "final-evaluation/final-evaluation-results.manifest.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_name(name: str) -> str:
    value = PurePosixPath(name)
    if value.is_absolute() or not value.parts or any(part in {"", ".", ".."} for part in value.parts):
        raise ValueError(f"unsafe package member: {name}")
    if ".checkpoints" in value.parts:
        raise ValueError("delivery archive contains forbidden recovery checkpoints")
    return value.as_posix()


def _load_member_json(archive: tarfile.TarFile, name: str) -> dict[str, Any]:
    handle = archive.extractfile(name)
    if handle is None:
        raise ValueError(f"package member cannot be read: {name}")
    value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"package JSON member is not an object: {name}")
    return value


def _validate_semantics(summary: Mapping[str, Any], manifest: Mapping[str, Any]) -> None:
    if summary.get("freeze_payload_sha256") != manifest.get("freeze_payload_sha256"):
        raise ValueError("evaluation summary belongs to a different freeze than the package")
    audit = summary.get("audit")
    audit = audit if isinstance(audit, Mapping) else {}
    viability = audit.get("semantic_viability")
    viability = viability if isinstance(viability, Mapping) else {}
    for phase in ("external", "final"):
        phase_audit = viability.get(phase)
        if not isinstance(phase_audit, Mapping) or phase_audit.get("status") != "passed":
            raise ValueError(f"package lacks a passed {phase} semantic viability gate")
        cohorts = phase_audit.get("cohorts")
        if not isinstance(cohorts, Mapping) or not cohorts:
            raise ValueError(f"package {phase} semantic gate has no cohort evidence")
        phase_maps = 0
        phase_deep_eligible = 0
        phase_upstream_abstentions = 0
        for cohort, entry in cohorts.items():
            if not isinstance(entry, Mapping):
                raise ValueError(f"malformed semantic viability cohort: {cohort}")
            maps = int(entry.get("maps", -1))
            if maps <= 0 or int(entry.get("exact_checkpoint_coverage_maps", -1)) != maps:
                raise ValueError(f"incomplete checkpoint coverage in cohort: {cohort}")
            usable = entry.get("usable_maps")
            deep_eligible = int(entry.get("deep_eligible_maps", -1))
            upstream_abstentions = int(entry.get("calibrated_upstream_abstention_maps", -1))
            if (
                not isinstance(usable, Mapping)
                or int(usable.get("whitebox", -1)) != maps
                or deep_eligible < 0
                or upstream_abstentions < 0
                or deep_eligible + upstream_abstentions != maps
                or int(usable.get("deep_fusion", -1)) != deep_eligible
            ):
                raise ValueError(f"unusable learned channel in cohort: {cohort}")
            phase_maps += maps
            phase_deep_eligible += deep_eligible
            phase_upstream_abstentions += upstream_abstentions
        if (
            phase_deep_eligible <= 0
            or int(phase_audit.get("audio_backed_maps", -1)) != phase_maps
            or int(phase_audit.get("deep_eligible_maps", -1)) != phase_deep_eligible
            or int(phase_audit.get("calibrated_upstream_abstention_maps", -1))
            != phase_upstream_abstentions
        ):
            raise ValueError(f"inconsistent {phase} semantic viability totals")


def ingest(*, archive_path: Path, sha_path: Path, destination: Path) -> dict[str, Any]:
    expected_sha = sha_path.read_text(encoding="utf-8").split()[0].lower()
    observed_sha = _sha256(archive_path)
    if expected_sha != observed_sha:
        raise ValueError("downloaded archive SHA-256 does not match its sidecar")
    with tarfile.open(archive_path, "r:gz") as archive:
        infos = [info for info in archive.getmembers() if info.isfile()]
        if any(not info.isfile() for info in archive.getmembers()):
            raise ValueError("delivery archive may contain regular files only")
        names = [_safe_name(info.name) for info in infos]
        if len(names) != len(set(names)):
            raise ValueError("delivery archive contains duplicate member names")
        package_manifest = _load_member_json(archive, PACKAGE_MANIFEST)
        entries = package_manifest.get("members")
        if not isinstance(entries, list):
            raise ValueError("package manifest has no exact member list")
        declared = {
            _safe_name(str(entry.get("archive_name"))): int(entry.get("bytes", -1))
            for entry in entries
            if isinstance(entry, Mapping)
        }
        expected_names = set(declared) | {PACKAGE_MANIFEST}
        if set(names) != expected_names:
            raise ValueError("archive members differ from the exact package manifest")
        for info in infos:
            if info.name != PACKAGE_MANIFEST and info.size != declared[info.name]:
                raise ValueError(f"archive member size differs from manifest: {info.name}")
        summary = _load_member_json(
            archive, "artifacts/final_evaluation/evaluation_summary.json"
        )
        _validate_semantics(summary, package_manifest)

        destination = destination.resolve()
        if destination.exists():
            raise FileExistsError(f"delivery destination already exists: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
        try:
            for info in infos:
                target = staging.joinpath(*PurePosixPath(info.name).parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(info)
                if source is None:
                    raise ValueError(f"cannot extract package member: {info.name}")
                with source, target.open("wb") as output:
                    shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
                    output.flush()
                    os.fsync(output.fileno())
            os.replace(staging, destination)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    return {
        "status": "accepted",
        "archive_sha256": observed_sha,
        "freeze_payload_sha256": package_manifest["freeze_payload_sha256"],
        "members": len(names),
        "destination": str(destination),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--sha256", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(ingest(archive_path=args.archive, sha_path=args.sha256, destination=args.destination), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
