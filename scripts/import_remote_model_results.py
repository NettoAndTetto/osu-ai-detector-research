from __future__ import annotations

"""Verify and atomically install the audited remote production-model package."""

import argparse
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "osu-ai-detector.remote-model-import/v1"
PACKAGE_MANIFEST = "model-results-manifest.json"
REQUIRED = (
    "src/osu_ai_detector/models/content_v2.json",
    "src/osu_ai_detector/models/forensic_v3.json",
    "src/osu_ai_detector/models/cheap_fusion_v1.json",
    "src/osu_ai_detector/models/whitebox_logistic_v1.json",
    "src/osu_ai_detector/models/deep_fusion_v1.json",
    "artifacts/content_v2_sklearn.joblib",
    "artifacts/forensic_v3_sklearn.joblib",
    "artifacts/content_training_report.json",
    "artifacts/forensic_training_report.json",
    "artifacts/fusion_training_report.json",
    "artifacts/whitebox_training_report.json",
    "artifacts/deep_fusion_training_report.json",
    "artifacts/content_calibration_report.json",
    "artifacts/forensic_calibration_report.json",
    "artifacts/fusion_calibration_report.json",
    "artifacts/whitebox_calibration_report.json",
    "artifacts/deep_fusion_calibration_report.json",
)
EVIDENCE_PREFIXES = (
    "cheap-training/logs/",
    "whitebox-data/extractions/v4-symmetric/logs/",
)
EVIDENCE_FILES = {
    "cheap-training/worker_status.txt",
    "cheap-training/worker.exit",
    "cheap-training/finished_utc.txt",
    "whitebox-data/extractions/v4-symmetric/worker_status.txt",
    "whitebox-data/extractions/v4-symmetric/finished_utc.txt",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_bytes(value: Mapping[str, Any]) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )


def _safe_members(archive: tarfile.TarFile) -> list[tarfile.TarInfo]:
    members: list[tarfile.TarInfo] = []
    seen: set[str] = set()
    for member in archive.getmembers():
        name = member.name.replace("\\", "/").removeprefix("./")
        pure = PurePosixPath(name)
        if (
            not name
            or pure.is_absolute()
            or any(part in {"", ".", ".."} or ":" in part for part in pure.parts)
            or member.issym()
            or member.islnk()
            or member.isdev()
        ):
            raise ValueError(f"unsafe archive member: {member.name!r}")
        if name in seen:
            raise ValueError(f"duplicate archive member: {name}")
        seen.add(name)
        allowed = (
            name in REQUIRED
            or name == PACKAGE_MANIFEST
            or name in EVIDENCE_FILES
            or any(name.startswith(prefix) for prefix in EVIDENCE_PREFIXES)
            or member.isdir()
        )
        if not allowed:
            raise ValueError(f"unexpected model-package member: {name}")
        member.name = name
        members.append(member)
    missing = sorted((set(REQUIRED) | EVIDENCE_FILES | {PACKAGE_MANIFEST}) - seen)
    if missing:
        raise ValueError(f"model package is incomplete: {missing}")
    return members


def _json_object(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot parse {label}: {path}") from exc
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{label} must be a non-empty JSON object")
    return value


def _validate_tree(tree: Path) -> dict[str, dict[str, Any]]:
    for status_path in (
        tree / "cheap-training/worker_status.txt",
        tree / "whitebox-data/extractions/v4-symmetric/worker_status.txt",
    ):
        if status_path.read_text(encoding="utf-8").strip() != "complete":
            raise ValueError(f"remote worker was not complete: {status_path}")
    cheap_exit = tree / "cheap-training/worker.exit"
    if cheap_exit.read_text(encoding="utf-8").strip() != "0":
        raise ValueError("remote cheap-model worker did not exit successfully")

    inventory: dict[str, dict[str, Any]] = {}
    for relative in REQUIRED:
        path = tree / relative
        if not path.is_file() or path.stat().st_size < 1:
            raise ValueError(f"missing required remote artifact: {relative}")
        if relative.endswith(".json"):
            _json_object(path, label=relative)
        inventory[relative] = {
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }

    manifest = _json_object(tree / PACKAGE_MANIFEST, label=PACKAGE_MANIFEST)
    if manifest.get("schema_version") != 1 or not isinstance(manifest.get("files"), list):
        raise ValueError("model package manifest has an unsupported schema")
    declared: dict[str, Mapping[str, Any]] = {}
    for index, item in enumerate(manifest["files"]):
        if not isinstance(item, Mapping):
            raise ValueError(f"model package manifest file {index} is not an object")
        relative = str(item.get("path") or "")
        if relative in declared:
            raise ValueError(f"duplicate model package manifest path: {relative}")
        declared[relative] = item
    if set(declared) != set(REQUIRED):
        raise ValueError(
            "model package manifest path set differs from the required payload "
            f"(missing={sorted(set(REQUIRED) - set(declared))}, "
            f"unexpected={sorted(set(declared) - set(REQUIRED))})"
        )
    for relative, observed in inventory.items():
        item = declared[relative]
        try:
            declared_bytes = int(item.get("size_bytes"))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"invalid manifest size for {relative}") from exc
        declared_sha = str(item.get("sha256") or "").casefold()
        if declared_bytes != observed["bytes"] or declared_sha != observed["sha256"]:
            raise ValueError(f"model package manifest disagrees with payload bytes: {relative}")
    return inventory


def _write_once(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() == payload:
            return
        raise ValueError(f"refusing to replace a different import receipt: {path}")
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _install(
    *,
    tree: Path,
    project_root: Path,
    inventory: Mapping[str, Mapping[str, Any]],
    evidence: Path,
    receipt_path: Path,
    receipt_payload: bytes,
) -> None:
    with tempfile.TemporaryDirectory(prefix="model-install-", dir=project_root / "artifacts") as raw:
        transaction = Path(raw)
        backups = transaction / "backups"
        staged_evidence = transaction / "evidence"
        backups.mkdir()
        staged_evidence.mkdir()
        for relative in EVIDENCE_FILES:
            source = tree / relative
            target = staged_evidence / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        for prefix in EVIDENCE_PREFIXES:
            source = tree / prefix.rstrip("/")
            if source.is_dir():
                target = staged_evidence / prefix.rstrip("/")
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(source, target)

        installed: list[Path] = []
        moved_backups: list[tuple[Path, Path]] = []
        evidence_backup: Path | None = None
        receipt_installed = False
        try:
            for relative in REQUIRED:
                source = tree / relative
                destination = project_root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.is_file() and _sha256(destination) == inventory[relative]["sha256"]:
                    continue
                if destination.exists():
                    backup = backups / relative
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(destination, backup)
                    moved_backups.append((backup, destination))
                staged = transaction / "payload" / relative
                staged.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, staged)
                os.replace(staged, destination)
                installed.append(destination)
            if evidence.exists():
                evidence_backup = transaction / "evidence-backup"
                os.replace(evidence, evidence_backup)
            evidence.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged_evidence, evidence)
            if not receipt_path.exists():
                staged_receipt = transaction / "receipt.json"
                staged_receipt.write_bytes(receipt_payload)
                receipt_path.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staged_receipt, receipt_path)
                receipt_installed = True
        except Exception:
            if receipt_installed:
                receipt_path.unlink(missing_ok=True)
            if evidence.exists():
                shutil.rmtree(evidence)
            if evidence_backup is not None and evidence_backup.exists():
                os.replace(evidence_backup, evidence)
            for destination in reversed(installed):
                destination.unlink(missing_ok=True)
            for backup, destination in reversed(moved_backups):
                destination.parent.mkdir(parents=True, exist_ok=True)
                os.replace(backup, destination)
            raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--archive-sha256", required=True)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument(
        "--receipt",
        type=Path,
        default=ROOT / "artifacts" / "remote_model_import_receipt.json",
    )
    args = parser.parse_args()

    archive_path = args.archive.resolve()
    project_root = args.project_root.resolve()
    expected = args.archive_sha256.strip().casefold()
    observed = _sha256(archive_path)
    if len(expected) != 64 or observed != expected:
        parser.error(f"archive SHA-256 mismatch: expected={expected} observed={observed}")

    with tempfile.TemporaryDirectory(prefix="remote-model-import-") as raw:
        tree = Path(raw)
        with tarfile.open(archive_path, "r:gz") as archive:
            members = _safe_members(archive)
            archive.extractall(tree, members=members, filter="data")
        inventory = _validate_tree(tree)
        receipt = {
            "schema": SCHEMA,
            "archive": {
                "name": archive_path.name,
                "bytes": archive_path.stat().st_size,
                "sha256": observed,
            },
            "installed": dict(sorted(inventory.items())),
            "evidence_root": "artifacts/remote-model-results/evidence",
            "atomic_install_with_rollback": True,
        }
        receipt_payload = _canonical_bytes(receipt)
        receipt_path = args.receipt.resolve()
        if receipt_path.exists() and receipt_path.read_bytes() != receipt_payload:
            raise ValueError(f"refusing to replace a different import receipt: {receipt_path}")
        evidence = project_root / "artifacts" / "remote-model-results" / "evidence"
        _install(
            tree=tree,
            project_root=project_root,
            inventory=inventory,
            evidence=evidence,
            receipt_path=receipt_path,
            receipt_payload=receipt_payload,
        )

    print(json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
