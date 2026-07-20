"""Validate and export a portable V32 Colab generation result archive."""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import colab_generation_contract as contract_module
from colab_generation_contract import (
    ATTRITION_RESULT_SCHEMA,
    BUNDLE_MANIFEST_FILENAME,
    CONTRACT_FILENAME,
    ENVIRONMENT_FILENAME,
    GENERATION_LOG_FILENAME,
    GENERATION,
    NBCONVERT_LOG_FILENAME,
    REGISTERED_ATTRITION,
    RECEIPT_FILENAME,
    RESULT_SCHEMA,
    SOURCE_GENERATION_MANIFEST_FILENAME,
    ContractError,
    json_bytes,
    load_json,
    sha256_bytes,
    sha256_file,
    validate_generation_manifest,
    validate_environment_receipt,
    verify_bundle_root,
    write_sidecar,
)


def export_result(
    workspace_root: Path, output_root: Path, manifest_path: Path, output: Path,
    environment_receipt: Path,
    *,
    registered_attrition: bool = False,
) -> tuple[Path, Path, Path]:
    workspace_root, output_root = workspace_root.resolve(), output_root.resolve()
    output, manifest_path = output.resolve(), manifest_path.resolve()
    contract = verify_bundle_root(workspace_root, strict_extras=False, require_generator=True)
    contract_sha = sha256_file(workspace_root / CONTRACT_FILENAME)
    environment = load_json(environment_receipt.resolve())
    validate_environment_receipt(
        environment, contract_sha, sha256_file(workspace_root / "requirements-generation.txt")
    )
    environment_data = json_bytes(environment)
    manifest, records = validate_generation_manifest(
        workspace_root,
        output_root,
        manifest_path,
        contract,
        allow_registered_attrition=registered_attrition,
    )

    portable_manifest = dict(manifest)
    portable_manifest["model_snapshot_path"] = None
    portable_manifest["records"] = records
    payload: dict[str, bytes | Path] = {
        GENERATION["manifest"]: json_bytes(portable_manifest),
        CONTRACT_FILENAME: workspace_root / CONTRACT_FILENAME,
        BUNDLE_MANIFEST_FILENAME: workspace_root / BUNDLE_MANIFEST_FILENAME,
        ENVIRONMENT_FILENAME: environment_data,
    }
    if registered_attrition:
        evidence = REGISTERED_ATTRITION["evidence"]
        if sha256_file(manifest_path) != evidence["source_generation_manifest_sha256"]:
            raise ContractError("Source generation manifest differs from the registered attrition evidence")
        if sha256_bytes(environment_data) != evidence["environment_receipt_sha256"]:
            raise ContractError("Environment receipt differs from the registered attrition evidence")
        remote_lock = environment.get("remote_environment_lock")
        if not isinstance(remote_lock, dict) or (
            remote_lock.get("input_bundle_sha256") != evidence["input_bundle_sha256"]
        ):
            raise ContractError("Environment receipt has the wrong registered input bundle")
        generation_log = manifest_path.parent / "v32-pre-halfstep.log"
        nbconvert_log = manifest_path.parent / "nbconvert.log"
        for path, field in (
            (generation_log, "generation_log_sha256"),
            (nbconvert_log, "nbconvert_log_sha256"),
        ):
            if not path.is_file() or sha256_file(path) != evidence[field]:
                raise ContractError(f"Registered attrition evidence differs: {path.name}")
        payload[SOURCE_GENERATION_MANIFEST_FILENAME] = manifest_path
        payload[GENERATION_LOG_FILENAME] = generation_log
        payload[NBCONVERT_LOG_FILENAME] = nbconvert_log
        payload["provenance/attrition-export/export_colab_generation.py"] = Path(__file__).resolve()
        payload["provenance/attrition-export/colab_generation_contract.py"] = Path(
            contract_module.__file__
        ).resolve()
    for record in records:
        if record.get("status") == "error":
            continue
        set_id, seed = int(record["set_id"]), int(record["seed"])
        rel_dir = f"data/paired_v3/generated/v32-pre-halfstep/{set_id}/seed{seed}"
        beatmap = output_root / str(set_id) / f"seed{seed}" / "beatmap.osu"
        sample = dict(load_json(beatmap.parent / "sample.json"))
        sample.update(record)
        sample["status"] = "generated"
        payload[f"{rel_dir}/beatmap.osu"] = beatmap
        payload[f"{rel_dir}/sample.json"] = json_bytes(sample)

    inventory = []
    for rel, item in sorted(payload.items()):
        if isinstance(item, Path):
            size, digest = item.stat().st_size, sha256_file(item)
        else:
            size, digest = len(item), sha256_bytes(item)
        inventory.append({"path": rel, "size": size, "sha256": digest})
    successful_count = sum(record.get("status") == "generated" for record in records)
    error_count = sum(record.get("status") == "error" for record in records)
    if registered_attrition:
        if successful_count != REGISTERED_ATTRITION["successful_record_count"]:
            raise ContractError("Successful record count differs from the registered attrition policy")
        if error_count != REGISTERED_ATTRITION["error_record_count"]:
            raise ContractError("Error record count differs from the registered attrition policy")
    receipt = {
        "schema_version": ATTRITION_RESULT_SCHEMA if registered_attrition else RESULT_SCHEMA,
        "stage": GENERATION["stage"],
        "generator_commit": GENERATION["generator_commit"],
        "generator_tree": GENERATION["generator_tree"],
        "model_revision": GENERATION["model_revision"],
        "record_count": len(records),
        "set_ids": list(contract["source"]["set_ids"]),
        "input_contract_sha256": contract_sha,
        "input_bundle_manifest_sha256": sha256_file(workspace_root / BUNDLE_MANIFEST_FILENAME),
        "environment_sha256": sha256_bytes(environment_data),
        "source_inventory": contract["source"]["inventory"],
        "files": inventory,
    }
    if registered_attrition:
        receipt.update({
            "completion_status": REGISTERED_ATTRITION["completion_status"],
            "successful_record_count": successful_count,
            "error_record_count": error_count,
            "registered_attrition": REGISTERED_ATTRITION,
            "source_generation_manifest": SOURCE_GENERATION_MANIFEST_FILENAME,
            "source_generation_manifest_sha256": evidence["source_generation_manifest_sha256"],
            "generation_log": GENERATION_LOG_FILENAME,
            "nbconvert_log": NBCONVERT_LOG_FILENAME,
        })
    receipt_data = json_bytes(receipt)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with zipfile.ZipFile(temporary, "w", allowZip64=True) as archive:
        for rel, item in sorted(payload.items()):
            if isinstance(item, Path):
                archive.write(item, rel, compress_type=zipfile.ZIP_DEFLATED)
            else:
                archive.writestr(rel, item, compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr(RECEIPT_FILENAME, receipt_data, compress_type=zipfile.ZIP_DEFLATED)
    temporary.replace(output)
    receipt_path = output.with_suffix(".receipt.json")
    receipt_path.write_bytes(receipt_data)
    return output, receipt_path, write_sidecar(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--environment-receipt", type=Path, required=True)
    parser.add_argument(
        "--registered-attrition",
        action="store_true",
        help="Export only the exact registered 119-success/1-error V32 attrition cohort.",
    )
    args = parser.parse_args()
    try:
        archive, receipt, sidecar = export_result(
            args.workspace_root,
            args.output_root,
            args.manifest,
            args.output,
            args.environment_receipt,
            registered_attrition=args.registered_attrition,
        )
    except ContractError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"Result archive: {archive}")
    print(f"Receipt: {receipt}")
    print(f"SHA-256: {sidecar}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
