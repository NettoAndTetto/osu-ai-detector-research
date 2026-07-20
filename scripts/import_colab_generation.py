"""Safely verify and atomically import a portable V32 Colab result."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from colab_generation_contract import (
    ATTRITION_RESULT_SCHEMA,
    CONTRACT_FILENAME,
    BUNDLE_MANIFEST_FILENAME,
    ENVIRONMENT_FILENAME,
    GENERATION_LOG_FILENAME,
    GENERATION,
    NBCONVERT_LOG_FILENAME,
    REGISTERED_ATTRITION,
    RECEIPT_FILENAME,
    RESULT_SCHEMA,
    SOURCE_GENERATION_MANIFEST_FILENAME,
    ContractError,
    load_json,
    safe_join,
    sha256_file,
    validate_contract,
    validate_environment_receipt,
    validate_generation_manifest,
    validate_zip_members,
    verify_sidecar,
    verify_source_inventory,
    write_json_atomic,
)


def _extract_safely(archive_path: Path, destination: Path) -> None:
    with zipfile.ZipFile(archive_path) as archive:
        infos = validate_zip_members(archive)
        for info in infos:
            if info.is_dir():
                continue
            target = safe_join(destination, info.filename)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, target.open("xb") as sink:
                shutil.copyfileobj(source, sink, length=1024 * 1024)


def _verify_result_tree(root: Path, archive: Path, project: Path) -> tuple[dict, dict, dict]:
    receipt = load_json(root / RECEIPT_FILENAME)
    result_schema = receipt.get("schema_version")
    if result_schema not in {RESULT_SCHEMA, ATTRITION_RESULT_SCHEMA}:
        raise ContractError("Unsupported Colab result receipt schema")
    registered_attrition = result_schema == ATTRITION_RESULT_SCHEMA
    expected_receipt = archive.with_suffix(".receipt.json")
    if not expected_receipt.is_file():
        raise ContractError(f"External result receipt is missing: {expected_receipt}")
    if expected_receipt.read_bytes() != (root / RECEIPT_FILENAME).read_bytes():
        raise ContractError("External and in-archive result receipts differ")
    for field, expected in {
        "stage": GENERATION["stage"], "generator_commit": GENERATION["generator_commit"],
        "generator_tree": GENERATION["generator_tree"], "model_revision": GENERATION["model_revision"],
        "record_count": 120,
    }.items():
        if receipt.get(field) != expected:
            raise ContractError(f"Receipt {field} differs from the locked contract")
    if registered_attrition:
        expected_attrition = {
            "completion_status": REGISTERED_ATTRITION["completion_status"],
            "successful_record_count": REGISTERED_ATTRITION["successful_record_count"],
            "error_record_count": REGISTERED_ATTRITION["error_record_count"],
            "registered_attrition": REGISTERED_ATTRITION,
            "source_generation_manifest": SOURCE_GENERATION_MANIFEST_FILENAME,
            "generation_log": GENERATION_LOG_FILENAME,
            "nbconvert_log": NBCONVERT_LOG_FILENAME,
        }
        for field, expected in expected_attrition.items():
            if receipt.get(field) != expected:
                raise ContractError(f"Receipt {field} differs from the registered attrition policy")
    contract_path = root / CONTRACT_FILENAME
    contract = validate_contract(load_json(contract_path))
    if sha256_file(contract_path) != receipt.get("input_contract_sha256"):
        raise ContractError("Receipt input contract digest does not match its file")
    environment_path = root / ENVIRONMENT_FILENAME
    bundle_manifest = load_json(root / BUNDLE_MANIFEST_FILENAME)
    requirements_entries = [
        item for item in bundle_manifest.get("files", [])
        if isinstance(item, dict) and item.get("path") == "requirements-generation.txt"
    ]
    if len(requirements_entries) != 1:
        raise ContractError("Input bundle manifest does not uniquely bind requirements-generation.txt")
    environment = load_json(environment_path)
    validate_environment_receipt(
        environment, str(receipt.get("input_contract_sha256", "")),
        requirements_entries[0].get("sha256"),
    )
    if sha256_file(environment_path) != receipt.get("environment_sha256"):
        raise ContractError("Environment receipt digest does not match the result receipt")
    if registered_attrition and (
        sha256_file(environment_path)
        != REGISTERED_ATTRITION["evidence"]["environment_receipt_sha256"]
    ):
        raise ContractError("Environment receipt differs from the registered attrition evidence")
    if registered_attrition:
        remote_lock = environment.get("remote_environment_lock")
        if not isinstance(remote_lock, dict) or (
            remote_lock.get("input_bundle_sha256")
            != REGISTERED_ATTRITION["evidence"]["input_bundle_sha256"]
        ):
            raise ContractError("Environment receipt has the wrong registered input bundle")
    if sha256_file(root / BUNDLE_MANIFEST_FILENAME) != receipt.get("input_bundle_manifest_sha256"):
        raise ContractError("Input bundle manifest digest does not match the result receipt")
    if receipt.get("source_inventory") != contract["source"]["inventory"]:
        raise ContractError("Receipt and input contract source inventories differ")
    if receipt.get("set_ids") != contract["source"]["set_ids"]:
        raise ContractError("Receipt set identities differ from the input contract")
    verify_source_inventory(project, contract)
    files = receipt.get("files")
    if not isinstance(files, list) or not files:
        raise ContractError("Result receipt has no file inventory")
    listed: set[str] = set()
    for entry in files:
        rel = entry.get("path") if isinstance(entry, dict) else None
        path = safe_join(root, rel)
        if rel in listed:
            raise ContractError(f"Duplicate result inventory path: {rel}")
        listed.add(rel)
        if not path.is_file() or path.stat().st_size != entry.get("size") or sha256_file(path) != entry.get("sha256"):
            raise ContractError(f"Result file failed size/SHA-256 validation: {rel}")
    actual = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.relative_to(root).as_posix() != RECEIPT_FILENAME
    }
    if actual != listed:
        raise ContractError(f"Result archive inventory mismatch (extra={sorted(actual-listed)[:3]}, missing={sorted(listed-actual)[:3]})")
    manifest_path = safe_join(root, GENERATION["manifest"])
    output_root = safe_join(root, GENERATION["output_root"])
    manifest, records = validate_generation_manifest(
        root,
        output_root,
        manifest_path,
        contract,
        allow_registered_attrition=registered_attrition,
    )
    expected_payload = {
        GENERATION["manifest"],
        CONTRACT_FILENAME,
        BUNDLE_MANIFEST_FILENAME,
        ENVIRONMENT_FILENAME,
    }
    for record in records:
        if record.get("status") == "error":
            continue
        set_id, seed = int(record["set_id"]), int(record["seed"])
        relative = f"data/paired_v3/generated/v32-pre-halfstep/{set_id}/seed{seed}"
        expected_payload.add(f"{relative}/beatmap.osu")
        expected_payload.add(f"{relative}/sample.json")
    if registered_attrition:
        expected_payload.update({
            SOURCE_GENERATION_MANIFEST_FILENAME,
            GENERATION_LOG_FILENAME,
            NBCONVERT_LOG_FILENAME,
            "provenance/attrition-export/export_colab_generation.py",
            "provenance/attrition-export/colab_generation_contract.py",
        })
    if listed != expected_payload:
        raise ContractError(
            "Result schema payload mismatch "
            f"(extra={sorted(listed - expected_payload)[:3]}, "
            f"missing={sorted(expected_payload - listed)[:3]})"
        )
    if registered_attrition:
        source_manifest_path = safe_join(root, SOURCE_GENERATION_MANIFEST_FILENAME)
        if sha256_file(source_manifest_path) != receipt.get("source_generation_manifest_sha256"):
            raise ContractError("Source generation manifest digest differs from the result receipt")
        if (
            sha256_file(source_manifest_path)
            != REGISTERED_ATTRITION["evidence"]["source_generation_manifest_sha256"]
        ):
            raise ContractError("Source generation manifest differs from registered attrition evidence")
        for relative, field in (
            (GENERATION_LOG_FILENAME, "generation_log_sha256"),
            (NBCONVERT_LOG_FILENAME, "nbconvert_log_sha256"),
        ):
            if sha256_file(safe_join(root, relative)) != REGISTERED_ATTRITION["evidence"][field]:
                raise ContractError(f"{relative} differs from registered attrition evidence")
        _, source_records = validate_generation_manifest(
            root,
            output_root,
            source_manifest_path,
            contract,
            require_samples=False,
            allow_registered_attrition=True,
        )
        if source_records != records:
            raise ContractError("Portable records differ from the original source generation manifest")
    return contract, manifest, receipt


def import_result(archive: Path, project: Path) -> tuple[Path, Path]:
    archive, project = archive.resolve(), project.resolve()
    if not archive.is_file():
        raise ContractError(f"Result archive does not exist: {archive}")
    verify_sidecar(archive)
    destination_output = safe_join(project, GENERATION["output_root"])
    destination_manifest = safe_join(project, GENERATION["manifest"])
    if destination_manifest.exists() or destination_output.exists():
        raise ContractError("Local V32 output or manifest already exists; refusing to overwrite a conflicting import")
    staging_parent = project / "data" / ".colab-import-staging"
    staging_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="v32-", dir=staging_parent) as temporary_name:
        temporary = Path(temporary_name)
        _extract_safely(archive, temporary)
        contract, manifest, receipt = _verify_result_tree(temporary, archive, project)
        registered_attrition = receipt.get("schema_version") == ATTRITION_RESULT_SCHEMA
        receipt_path = temporary / RECEIPT_FILENAME
        environment_path = temporary / ENVIRONMENT_FILENAME
        archive_sha = sha256_file(archive)
        receipt_sha = sha256_file(receipt_path)
        environment_sha = sha256_file(environment_path)
        provenance_dir = project / "artifacts" / "colab" / "imported" / GENERATION["stage"]
        provenance_files = {
            provenance_dir / RECEIPT_FILENAME: receipt_path,
            provenance_dir / ENVIRONMENT_FILENAME: environment_path,
        }
        if registered_attrition:
            provenance_files.update({
                provenance_dir / "attrition" / "source-generation-manifest.json": (
                    temporary / SOURCE_GENERATION_MANIFEST_FILENAME
                ),
                provenance_dir / "attrition" / "export_colab_generation.py": (
                    temporary / "provenance/attrition-export/export_colab_generation.py"
                ),
                provenance_dir / "attrition" / "colab_generation_contract.py": (
                    temporary / "provenance/attrition-export/colab_generation_contract.py"
                ),
                provenance_dir / "attrition" / "generation.log": (
                    temporary / GENERATION_LOG_FILENAME
                ),
                provenance_dir / "attrition" / "nbconvert.log": (
                    temporary / NBCONVERT_LOG_FILENAME
                ),
            })
        for destination, source in provenance_files.items():
            if destination.exists() and (
                not destination.is_file() or destination.read_bytes() != source.read_bytes()
            ):
                raise ContractError(f"Conflicting imported provenance file: {destination}")
        source_by_set = {int(item["set_id"]): item for item in contract["source"]["sets"]}
        staged_output = safe_join(temporary, GENERATION["output_root"])
        rebased_records = []
        for record in manifest["records"]:
            record = dict(record)
            set_id, seed = int(record["set_id"]), int(record["seed"])
            if record.get("status") == "error":
                rebased_records.append(record)
                continue
            source = source_by_set[set_id]
            output = staged_output / str(set_id) / f"seed{seed}" / "beatmap.osu"
            final_output = destination_output / str(set_id) / f"seed{seed}" / "beatmap.osu"
            record["status"] = "generated"
            record["reference"] = str(safe_join(project, source["reference"]))
            record["audio"] = str(safe_join(project, source["audio"]))
            record["output"] = str(final_output)
            sample = dict(record)
            write_json_atomic(output.parent / "sample.json", sample)
            rebased_records.append(record)
        rebased_manifest = dict(manifest)
        rebased_manifest["model_snapshot_path"] = None
        rebased_manifest["records"] = rebased_records
        rebased_manifest["cloud_transfer"] = {
            "result_schema": receipt["schema_version"],
            "archive_sha256": archive_sha,
            "receipt_sha256": receipt_sha,
            "input_contract_sha256": sha256_file(temporary / CONTRACT_FILENAME),
            "environment_sha256": environment_sha,
        }
        if registered_attrition:
            rebased_manifest["cloud_transfer"].update({
                "completion_status": REGISTERED_ATTRITION["completion_status"],
                "successful_record_count": REGISTERED_ATTRITION["successful_record_count"],
                "error_record_count": REGISTERED_ATTRITION["error_record_count"],
                "registered_attrition": REGISTERED_ATTRITION,
            })
        staged_manifest = temporary / "rebased-generation-manifest.json"
        write_json_atomic(staged_manifest, rebased_manifest)
        validate_generation_manifest(
            project,
            staged_output,
            staged_manifest,
            contract,
            allow_registered_attrition=registered_attrition,
        )
        provenance_dir.mkdir(parents=True, exist_ok=True)
        installed_provenance: list[Path] = []
        for destination, source in provenance_files.items():
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary_copy = destination.with_name(destination.name + ".tmp")
                temporary_copy.write_bytes(source.read_bytes())
                os.replace(temporary_copy, destination)
                installed_provenance.append(destination)
        destination_output.parent.mkdir(parents=True, exist_ok=True)
        destination_manifest.parent.mkdir(parents=True, exist_ok=True)
        output_installed = False
        try:
            os.replace(staged_output, destination_output)
            output_installed = True
            os.replace(staged_manifest, destination_manifest)
        except Exception:
            if output_installed and destination_output.exists() and not destination_manifest.exists():
                shutil.rmtree(destination_output)
            for provenance_path in installed_provenance:
                try:
                    if provenance_path.is_file():
                        provenance_path.unlink()
                except OSError:
                    pass
            raise
    try:
        staging_parent.rmdir()
    except OSError:
        pass
    return destination_manifest, destination_output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    try:
        manifest, output = import_result(args.archive, args.project_root)
    except (ContractError, OSError, zipfile.BadZipFile) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    payload = load_json(manifest)
    errors = sum(record.get("status") == "error" for record in payload.get("records", []))
    successes = len(payload.get("records", [])) - errors
    print(f"Import OK: {successes} generated records, {errors} registered errors")
    print(f"Manifest: {manifest}")
    print(f"Output: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
