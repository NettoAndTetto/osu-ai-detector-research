from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from colab_generation_contract import (  # noqa: E402
    ATTRITION_RESULT_SCHEMA,
    BUNDLE_MANIFEST_FILENAME,
    BUNDLE_SCHEMA,
    CONTRACT_FILENAME,
    CONTRACT_SCHEMA,
    EXPECTED_SET_IDS,
    GENERATION,
    REGISTERED_ATTRITION,
    SEED_DIFFICULTIES,
    SOURCE_GENERATION_MANIFEST_FILENAME,
    ContractError,
    ENVIRONMENT_SCHEMA,
    json_bytes,
    portable_path,
    sha256_file,
    validate_contract,
    validate_generation_manifest,
    validate_environment_receipt,
    validate_zip_members,
    verify_bundle_root,
    write_sidecar,
)
import export_colab_generation as export_tool  # noqa: E402
import import_colab_generation as import_tool  # noqa: E402
import colab_generation_contract as contract_tool  # noqa: E402


@pytest.mark.parametrize(
    "script",
    [
        "build_colab_generation_bundle.py",
        "verify_colab_generation_bundle.py",
        "export_colab_generation.py",
        "import_colab_generation.py",
    ],
)
def test_transfer_clis_start_in_python_isolated_mode(script: str) -> None:
    completed = subprocess.run(
        [sys.executable, "-I", str(SCRIPTS / script), "--help"],
        cwd=SCRIPTS.parent,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "usage:" in completed.stdout


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _source_contract(root: Path) -> dict:
    inventory = []
    sets = []
    for set_id in EXPECTED_SET_IDS:
        reference = f"data/paired_v3/source/{set_id}/reference.osu"
        audio = f"data/paired_v3/source/{set_id}/audio.mp3"
        _write(root / reference, b"osu file format v14\n")
        _write(root / audio, f"audio-{set_id}".encode())
        for rel in (reference, audio):
            path = root / rel
            inventory.append({"path": rel, "size": path.stat().st_size, "sha256": sha256_file(path)})
        sets.append({
            "set_id": set_id, "reference": reference,
            "reference_sha256": sha256_file(root / reference), "audio": audio,
            "audio_sha256": sha256_file(root / audio), "range_ms": [1000, 46000],
        })
    for index in range(90):
        set_id = EXPECTED_SET_IDS[index % len(EXPECTED_SET_IDS)]
        rel = f"data/paired_v3/source/{set_id}/candidate-{index}.osu"
        _write(root / rel, f"candidate-{index}".encode())
        inventory.append({"path": rel, "size": (root / rel).stat().st_size, "sha256": sha256_file(root / rel)})
    return {
        "schema_version": CONTRACT_SCHEMA,
        "generation": GENERATION,
        "source": {
            "provenance_manifest": "data/manifests/paired_v3_v31-2025-10-31_generation.json",
            "provenance_manifest_sha256": "9a177e0a0ba8cef6d59a77c9394b895e1d749fcd1939f0788643e1f1f145db0d",
            "set_ids": list(EXPECTED_SET_IDS), "sets": sets, "inventory": inventory,
        },
    }


def _record(source: dict, output: Path, set_id: int, seed: int, difficulty: float) -> dict:
    item = {int(value["set_id"]): value for value in source["source"]["sets"]}[set_id]
    return {
        "status": "generated", "config": "v32", "source_revision": "pre-halfstep",
        "model_path": GENERATION["model_path"], "model_revision": GENERATION["model_revision"],
        "lora_adapter_name": None, "lora_path": None, "lora_revision": None,
        "lora_weight_sha256": None, "set_id": set_id, "seed": seed,
        "difficulty": difficulty, "hitsounded": seed == 202,
        "reference": item["reference"], "reference_sha256": item["reference_sha256"],
        "audio": item["audio"], "audio_sha256": item["audio_sha256"],
        "range_ms": item["range_ms"], "output": str(output),
        "output_sha256": sha256_file(output), "objects": 1, "elapsed_seconds": 1.0,
    }


def _generation(root: Path, contract: dict) -> tuple[Path, Path]:
    output_root = root / "generated"
    records = []
    for set_id in EXPECTED_SET_IDS:
        for seed, difficulty in SEED_DIFFICULTIES:
            output = output_root / str(set_id) / f"seed{seed}" / "beatmap.osu"
            _write(output, b"osu file format v14\n\n[HitObjects]\n64,64,1000,1,0,0:0:0:0:\n")
            record = _record(contract, output, set_id, seed, difficulty)
            _write(output.parent / "sample.json", json_bytes(record))
            records.append(record)
    manifest = {
        "schema_version": 2, "generator_repository": GENERATION["generator_repository"],
        "generator_commit": GENERATION["generator_commit"], "source_revision": "pre-halfstep",
        "config": "v32", "corpus_variant": "v32-pre-halfstep",
        "model_path": GENERATION["model_path"], "model_revision": GENERATION["model_revision"],
        "model_snapshot_path": "/model", "lora_adapter_name": None, "lora_path": None,
        "lora_revision": None, "lora_weight_sha256": None, "lora_snapshot_path": None,
        "preregistration_manifest": None, "preregistration_manifest_sha256": None,
        "split": "train", "duration_ms": 45000, "precision": "bf16",
        "seed_difficulties": GENERATION["seed_difficulties"], "seeds": GENERATION["seeds"],
        "difficulties": GENERATION["difficulties"], "records": records,
    }
    manifest_path = root / "manifest.json"
    _write(manifest_path, json_bytes(manifest))
    return output_root, manifest_path


def _register_observed_attrition(output_root: Path, manifest_path: Path) -> None:
    failure = REGISTERED_ATTRITION["failures"][0]
    key = (int(failure["set_id"]), int(failure["seed"]))
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    target = next(
        record for record in payload["records"]
        if (int(record["set_id"]), int(record["seed"])) == key
    )
    target.clear()
    target.update({
        "status": "error",
        "config": GENERATION["config"],
        "source_revision": GENERATION["source_revision"],
        "model_path": GENERATION["model_path"],
        "model_revision": GENERATION["model_revision"],
        "lora_adapter_name": None,
        "lora_path": None,
        "lora_revision": None,
        "lora_weight_sha256": None,
        "set_id": key[0],
        "seed": key[1],
        "error": failure["error"],
    })
    failed_dir = output_root / str(key[0]) / f"seed{key[1]}"
    (failed_dir / "beatmap.osu").unlink()
    (failed_dir / "sample.json").unlink()
    manifest_path.write_bytes(json_bytes(payload))


def test_portable_paths_reject_traversal_and_windows_absolute_paths() -> None:
    for value in ("../escape", "/absolute", "C:/absolute", "safe\\..\\escape", ""):
        with pytest.raises(ContractError):
            portable_path(value)
    assert portable_path("data/source/map.osu") == "data/source/map.osu"


def test_zip_member_validation_rejects_traversal_and_duplicates(tmp_path: Path) -> None:
    archive_path = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("../escape", b"bad")
    with zipfile.ZipFile(archive_path) as archive:
        with pytest.raises(ContractError):
            validate_zip_members(archive)


def test_contract_and_all_120_records_are_strictly_validated(tmp_path: Path) -> None:
    contract = validate_contract(_source_contract(tmp_path))
    output_root, manifest_path = _generation(tmp_path, contract)
    manifest, records = validate_generation_manifest(tmp_path, output_root, manifest_path, contract)
    assert len(records) == 120
    assert manifest["model_revision"] == GENERATION["model_revision"]

    # Resume changes the aggregate record to cached but leaves sample.json generated.
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["records"][0]["status"] = "cached"
    manifest_path.write_bytes(json_bytes(payload))
    validate_generation_manifest(tmp_path, output_root, manifest_path, contract)


def test_generation_validation_rejects_tampering_and_protocol_drift(tmp_path: Path) -> None:
    contract = _source_contract(tmp_path)
    output_root, manifest_path = _generation(tmp_path, contract)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["precision"] = "amp"
    manifest_path.write_bytes(json_bytes(payload))
    with pytest.raises(ContractError, match="precision"):
        validate_generation_manifest(tmp_path, output_root, manifest_path, contract)

    payload["precision"] = "bf16"
    manifest_path.write_bytes(json_bytes(payload))
    first = output_root / str(EXPECTED_SET_IDS[0]) / "seed101" / "beatmap.osu"
    first.write_bytes(first.read_bytes() + b"tamper")
    with pytest.raises(ContractError, match="SHA-256"):
        validate_generation_manifest(tmp_path, output_root, manifest_path, contract)


def test_registered_attrition_is_exact_and_opt_in(tmp_path: Path) -> None:
    contract = _source_contract(tmp_path)
    output_root, manifest_path = _generation(tmp_path, contract)
    _register_observed_attrition(output_root, manifest_path)

    with pytest.raises(ContractError, match="not successful"):
        validate_generation_manifest(tmp_path, output_root, manifest_path, contract)
    _, records = validate_generation_manifest(
        tmp_path,
        output_root,
        manifest_path,
        contract,
        allow_registered_attrition=True,
    )
    assert len(records) == REGISTERED_ATTRITION["planned_record_count"]
    assert sum(record["status"] == "generated" for record in records) == 119
    assert [record for record in records if record["status"] == "error"] == [{
        "status": "error",
        "config": GENERATION["config"],
        "source_revision": GENERATION["source_revision"],
        "model_path": GENERATION["model_path"],
        "model_revision": GENERATION["model_revision"],
        "lora_adapter_name": None,
        "lora_path": None,
        "lora_revision": None,
        "lora_weight_sha256": None,
        "set_id": 2523916,
        "seed": 101,
        "error": REGISTERED_ATTRITION["failures"][0]["error"],
    }]

    changed = json.loads(manifest_path.read_text(encoding="utf-8"))
    next(record for record in changed["records"] if record["status"] == "error")["error"] += " changed"
    manifest_path.write_bytes(json_bytes(changed))
    with pytest.raises(ContractError, match="registered failure record"):
        validate_generation_manifest(
            tmp_path,
            output_root,
            manifest_path,
            contract,
            allow_registered_attrition=True,
        )

def test_bundle_inventory_detects_payload_tampering_and_extra_source(tmp_path: Path) -> None:
    contract = _source_contract(tmp_path)
    contract_path = tmp_path / CONTRACT_FILENAME
    contract_path.write_bytes(json_bytes(contract))
    files = []
    for path in [contract_path, *(tmp_path / "data" / "paired_v3" / "source").rglob("*")]:
        if path.is_file():
            rel = path.relative_to(tmp_path).as_posix()
            files.append({"path": rel, "size": path.stat().st_size, "sha256": sha256_file(path), "role": "source"})
    manifest = {
        "schema_version": BUNDLE_SCHEMA, "contract_sha256": sha256_file(contract_path), "files": files,
    }
    (tmp_path / BUNDLE_MANIFEST_FILENAME).write_bytes(json_bytes(manifest))
    verify_bundle_root(tmp_path)
    victim = tmp_path / contract["source"]["inventory"][0]["path"]
    victim.write_bytes(b"changed")
    with pytest.raises(ContractError, match="size|SHA-256"):
        verify_bundle_root(tmp_path)


def test_environment_receipt_requires_native_bf16_and_ampere_or_newer() -> None:
    digest = "a" * 64
    receipt = {
        "schema_version": ENVIRONMENT_SCHEMA, "stage": GENERATION["stage"],
        "python_version": "3.12.11", "torch_version": "2.9.1+cu128", "torch_cuda": "12.8",
        "device_count": 1, "native_bf16": True, "cuda_capability": [8, 0],
        "gpu_name": "NVIDIA A100", "generator_commit": GENERATION["generator_commit"],
        "generator_tree": GENERATION["generator_tree"], "input_contract_sha256": digest,
        "requirements_sha256": "b" * 64, "timestamp_utc": "2026-07-14T00:00:00Z",
        "nvidia_smi": "NVIDIA A100, driver 570",
    }
    validate_environment_receipt(receipt, digest)
    for field, value in (("native_bf16", False), ("cuda_capability", [7, 5]), ("torch_cuda", "12.1")):
        changed = dict(receipt)
        changed[field] = value
        with pytest.raises(ContractError):
            validate_environment_receipt(changed, digest)


def test_synthetic_export_import_round_trip_rebases_all_120_records_and_preserves_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cloud = tmp_path / "cloud"
    local = tmp_path / "local"
    contract = _source_contract(cloud)
    local_contract = _source_contract(local)
    assert contract == local_contract
    (cloud / CONTRACT_FILENAME).write_bytes(json_bytes(contract))
    (cloud / "requirements-generation.txt").write_bytes(b"synthetic requirements\n")
    requirements_sha = sha256_file(cloud / "requirements-generation.txt")
    (cloud / BUNDLE_MANIFEST_FILENAME).write_bytes(json_bytes({
        "files": [{"path": "requirements-generation.txt", "sha256": requirements_sha}]
    }))
    output_root, manifest_path = _generation(cloud, contract)
    contract_sha = sha256_file(cloud / CONTRACT_FILENAME)
    environment = {
        "schema_version": ENVIRONMENT_SCHEMA, "stage": GENERATION["stage"],
        "python_version": "3.12.11", "torch_version": "2.9.1+cu128", "torch_cuda": "12.8",
        "device_count": 1, "native_bf16": True, "cuda_capability": [8, 0],
        "gpu_name": "NVIDIA A100", "generator_commit": GENERATION["generator_commit"],
        "generator_tree": GENERATION["generator_tree"], "input_contract_sha256": contract_sha,
        "requirements_sha256": requirements_sha, "timestamp_utc": "2026-07-14T00:00:00Z",
        "nvidia_smi": "NVIDIA A100, driver 570",
    }
    environment_path = cloud / "environment.json"
    environment_path.write_bytes(json_bytes(environment))
    monkeypatch.setattr(export_tool, "verify_bundle_root", lambda *args, **kwargs: contract)
    archive = tmp_path / "v32-result.zip"
    archive, receipt, sidecar = export_tool.export_result(
        cloud, output_root, manifest_path, archive, environment_path
    )

    imported_manifest, imported_output = import_tool.import_result(archive, local)
    payload = json.loads(imported_manifest.read_text(encoding="utf-8"))
    assert len(payload["records"]) == 120
    assert payload["cloud_transfer"]["archive_sha256"] == sha256_file(archive)
    assert payload["cloud_transfer"]["environment_sha256"] == hashlib.sha256(
        json_bytes(environment)
    ).hexdigest()
    assert all(str(local.resolve()) in record["reference"] for record in payload["records"])
    assert all(str(imported_output.resolve()) in record["output"] for record in payload["records"])
    provenance = local / "artifacts" / "colab" / "imported" / GENERATION["stage"]
    assert (provenance / "colab_result_receipt.json").read_bytes() == receipt.read_bytes()
    assert (provenance / "colab_environment_receipt.json").is_file()

    second_local = tmp_path / "local-missing-receipt"
    _source_contract(second_local)
    receipt.unlink()
    with pytest.raises(ContractError, match="receipt is missing"):
        import_tool.import_result(archive, second_local)


def test_registered_attrition_export_import_round_trip_preserves_failure_and_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cloud = tmp_path / "cloud"
    local = tmp_path / "local"
    contract = _source_contract(cloud)
    assert contract == _source_contract(local)
    (cloud / CONTRACT_FILENAME).write_bytes(json_bytes(contract))
    (cloud / "requirements-generation.txt").write_bytes(b"synthetic requirements\n")
    requirements_sha = sha256_file(cloud / "requirements-generation.txt")
    (cloud / BUNDLE_MANIFEST_FILENAME).write_bytes(json_bytes({
        "files": [{"path": "requirements-generation.txt", "sha256": requirements_sha}]
    }))
    output_root, manifest_path = _generation(cloud, contract)
    _register_observed_attrition(output_root, manifest_path)
    contract_sha = sha256_file(cloud / CONTRACT_FILENAME)
    environment = {
        "schema_version": ENVIRONMENT_SCHEMA, "stage": GENERATION["stage"],
        "python_version": "3.12.11", "torch_version": "2.9.1+cu128", "torch_cuda": "12.8",
        "device_count": 1, "native_bf16": True, "cuda_capability": [8, 0],
        "gpu_name": "NVIDIA A100", "generator_commit": GENERATION["generator_commit"],
        "generator_tree": GENERATION["generator_tree"], "input_contract_sha256": contract_sha,
        "requirements_sha256": requirements_sha, "timestamp_utc": "2026-07-14T00:00:00Z",
        "nvidia_smi": "NVIDIA A100, driver 570",
        "remote_environment_lock": {"input_bundle_sha256": "d" * 64},
    }
    environment_path = cloud / "environment.json"
    environment_path.write_bytes(json_bytes(environment))
    generation_log = manifest_path.parent / "v32-pre-halfstep.log"
    nbconvert_log = manifest_path.parent / "nbconvert.log"
    generation_log.write_bytes(b"synthetic generation log\n")
    nbconvert_log.write_bytes(b"synthetic nbconvert log\n")
    policy = copy.deepcopy(REGISTERED_ATTRITION)
    policy["evidence"] = {
        "input_bundle_sha256": "d" * 64,
        "source_generation_manifest_sha256": sha256_file(manifest_path),
        "environment_receipt_sha256": sha256_file(environment_path),
        "generation_log_sha256": sha256_file(generation_log),
        "nbconvert_log_sha256": sha256_file(nbconvert_log),
    }
    monkeypatch.setattr(contract_tool, "REGISTERED_ATTRITION", policy)
    monkeypatch.setattr(export_tool, "REGISTERED_ATTRITION", policy)
    monkeypatch.setattr(import_tool, "REGISTERED_ATTRITION", policy)
    monkeypatch.setattr(export_tool, "verify_bundle_root", lambda *args, **kwargs: contract)
    archive = tmp_path / "v32-attrition-result.zip"
    archive, receipt_path, _ = export_tool.export_result(
        cloud,
        output_root,
        manifest_path,
        archive,
        environment_path,
        registered_attrition=True,
    )

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["schema_version"] == ATTRITION_RESULT_SCHEMA
    assert receipt["registered_attrition"] == policy
    assert receipt["successful_record_count"] == 119
    assert receipt["error_record_count"] == 1
    with zipfile.ZipFile(archive) as zipped:
        names = set(zipped.namelist())
        assert SOURCE_GENERATION_MANIFEST_FILENAME in names
        assert "provenance/attrition-export/export_colab_generation.py" in names
        assert not any("2523916/seed101/beatmap.osu" in name for name in names)

    imported_manifest, imported_output = import_tool.import_result(archive, local)
    payload = json.loads(imported_manifest.read_text(encoding="utf-8"))
    failures = [record for record in payload["records"] if record["status"] == "error"]
    assert len(payload["records"]) == 120
    assert len(failures) == 1
    assert failures[0]["set_id"] == 2523916 and failures[0]["seed"] == 101
    assert len(list(imported_output.rglob("beatmap.osu"))) == 119
    provenance = local / "artifacts" / "colab" / "imported" / GENERATION["stage"] / "attrition"
    assert (provenance / "source-generation-manifest.json").is_file()
    assert (provenance / "export_colab_generation.py").is_file()

    # A malicious archive must not be able to bless an undeclared payload by
    # adding it to both the in-archive and external self-signed receipts.
    tampered_archive = tmp_path / "v32-attrition-extra.zip"
    extra_path = "data/paired_v3/generated/v32-pre-halfstep/evil.bin"
    extra_payload = b"undeclared payload"
    tampered_receipt = copy.deepcopy(receipt)
    tampered_receipt["files"].append({
        "path": extra_path,
        "size": len(extra_payload),
        "sha256": hashlib.sha256(extra_payload).hexdigest(),
        "role": "undeclared",
    })
    tampered_receipt["files"].sort(key=lambda item: item["path"])
    with zipfile.ZipFile(archive) as source_zip:
        members = {
            info.filename: source_zip.read(info)
            for info in source_zip.infolist()
            if not info.is_dir() and info.filename != "colab_result_receipt.json"
        }
    members[extra_path] = extra_payload
    members["colab_result_receipt.json"] = json_bytes(tampered_receipt)
    with zipfile.ZipFile(tampered_archive, "w", compression=zipfile.ZIP_DEFLATED) as sink_zip:
        for name, data in sorted(members.items()):
            sink_zip.writestr(name, data)
    tampered_archive.with_suffix(".receipt.json").write_bytes(json_bytes(tampered_receipt))
    write_sidecar(tampered_archive)
    tampered_local = tmp_path / "local-tampered"
    _source_contract(tampered_local)
    with pytest.raises(ContractError, match="Result schema payload mismatch"):
        import_tool.import_result(tampered_archive, tampered_local)
