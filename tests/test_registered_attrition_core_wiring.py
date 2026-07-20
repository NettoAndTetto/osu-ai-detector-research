from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT / "src"))

from colab_generation_contract import (  # noqa: E402
    ENVIRONMENT_SCHEMA,
    GENERATION,
    REGISTERED_ATTRITION,
    SEED_DIFFICULTIES,
    EXPECTED_SET_IDS,
    json_bytes,
    sha256_file,
)
import export_colab_generation as export_tool  # noqa: E402
import import_colab_generation as import_tool  # noqa: E402
import colab_generation_contract as contract_tool  # noqa: E402
from osu_ai_detector.corpus_integrity import (  # noqa: E402
    CorpusIntegrityError,
    verify_generation_manifests,
)

# Reuse the proven synthetic-fixture machinery from the transfer tests.
sys.path.insert(0, str(ROOT / "tests"))
from test_colab_generation_transfer import (  # noqa: E402
    _source_contract,
    _generation,
    _register_observed_attrition,
)


def _build_attrition_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, dict]:
    cloud = tmp_path / "cloud"
    local = tmp_path / "local"
    contract = _source_contract(cloud)
    assert contract == _source_contract(local)
    (cloud / "colab_generation_contract.json").write_bytes(json_bytes(contract))
    (cloud / "requirements-generation.txt").write_bytes(b"synthetic requirements\n")
    requirements_sha = sha256_file(cloud / "requirements-generation.txt")
    (cloud / "colab_bundle_manifest.json").write_bytes(
        json_bytes({"files": [{"path": "requirements-generation.txt", "sha256": requirements_sha}]})
    )
    output_root, manifest_path = _generation(cloud, contract)
    _register_observed_attrition(output_root, manifest_path)
    # The real remote source manifest carries generator_tree; the synthetic
    # _generation() helper omits it.  Add the locked value once here so both the
    # portable (receipt) manifest and the retained source-generation manifest
    # match the closed registration's manifest contract byte-for-byte.
    _source = json.loads(manifest_path.read_text(encoding="utf-8"))
    _source["generator_tree"] = GENERATION["generator_tree"]
    manifest_path.write_bytes(json_bytes(_source))
    contract_sha = sha256_file(cloud / "colab_generation_contract.json")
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
    # Mirror the src-side registration onto the same synthetic evidence so the
    # core corpus-integrity gate admits the imported manifest.  corpus_integrity
    # binds V32_PRE_HALFSTEP_ATTRITION by name at import time, so patch the name
    # on both the owning module and the consumer module.
    from osu_ai_detector import registered_attrition as src_registration
    synthetic_registration = copy.deepcopy(src_registration.V32_PRE_HALFSTEP_ATTRITION)
    synthetic_registration["policy"] = policy
    monkeypatch.setattr(
        src_registration, "V32_PRE_HALFSTEP_ATTRITION", synthetic_registration
    )
    import osu_ai_detector.corpus_integrity as ci
    monkeypatch.setattr(ci, "V32_PRE_HALFSTEP_ATTRITION", synthetic_registration)
    archive = tmp_path / "v32-attrition-result.zip"
    export_tool.export_result(
        cloud, output_root, manifest_path, archive, environment_path,
        registered_attrition=True,
    )
    imported_manifest, imported_output = import_tool.import_result(archive, local)
    return local, imported_manifest, policy


def test_core_verify_admits_exactly_119_rows_through_registered_attrition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    local, imported_manifest, policy = _build_attrition_import(tmp_path, monkeypatch)
    rows = verify_generation_manifests([imported_manifest], project_root=local)
    generated_keys = sorted(
        (int(row["set_id"]), int(row["seed"])) for row in rows
    )
    assert len(rows) == policy["successful_record_count"]
    assert (2523916, 101) not in generated_keys
    assert len(generated_keys) == 119


def test_core_verify_rejects_missing_failure_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    local, imported_manifest, policy = _build_attrition_import(tmp_path, monkeypatch)
    payload = json.loads(imported_manifest.read_text(encoding="utf-8"))
    failure = next(r for r in payload["records"] if r["status"] == "error")
    payload["records"] = [r for r in payload["records"] if r is not failure]
    payload["records"].append(
        {
            "status": "generated", "config": "v32", "source_revision": "pre-halfstep",
            "model_path": GENERATION["model_path"], "model_revision": GENERATION["model_revision"],
            "lora_adapter_name": None, "lora_path": None, "lora_revision": None,
            "lora_weight_sha256": None, "set_id": 2523916, "seed": 101,
            "difficulty": 2.8, "hitsounded": False, "range_ms": [1000, 46000],
            "output": str(Path(local / "data/paired_v3/generated/v32-pre-halfstep/2523916/seed101/beatmap.osu")),
        }
    )

    class _Standin:
        pass

    imported_manifest.write_bytes(json_bytes(payload))
    with pytest.raises(
        CorpusIntegrityError,
        match="differs from the closed registration|does not contain every|is not the exact observed failure",
    ):
        verify_generation_manifests([imported_manifest], project_root=local)


@pytest.mark.parametrize("evidence_file", ["generation.log", "nbconvert.log"])
def test_core_verify_fail_closes_on_tampered_retained_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, evidence_file: str,
) -> None:
    local, imported_manifest, policy = _build_attrition_import(tmp_path, monkeypatch)
    evidence = local / "artifacts/colab/imported/v32-pre-halfstep/attrition" / evidence_file
    assert evidence.is_file(), evidence
    evidence.write_bytes(b"tampered evidence bytes\n")
    with pytest.raises(CorpusIntegrityError, match="SHA-256 mismatch"):
        verify_generation_manifests([imported_manifest], project_root=local)


def test_core_verify_rejects_a_second_error_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    local, imported_manifest, policy = _build_attrition_import(tmp_path, monkeypatch)
    payload = json.loads(imported_manifest.read_text(encoding="utf-8"))
    second = copy.deepcopy(next(r for r in payload["records"] if r["status"] == "error"))
    second["set_id"] = EXPECTED_SET_IDS[0]
    second["error"] = "second failure"
    payload["records"].append(second)
    imported_manifest.write_bytes(json_bytes(payload))
    with pytest.raises(CorpusIntegrityError, match="exactly 120 planned|differs from the closed registration|not the exact"):
        verify_generation_manifests([imported_manifest], project_root=local)


def test_a_clean_120_success_manifest_is_admitted_without_attrition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The default fail-closed path must continue to admit a plain 120-generated
    # manifest with no cloud_transfer block (no attrition regression).
    cloud = tmp_path / "cloud"
    local = tmp_path / "local"
    contract = _source_contract(cloud)
    _source_contract(local)
    (cloud / "colab_generation_contract.json").write_bytes(json_bytes(contract))
    (cloud / "requirements-generation.txt").write_bytes(b"synthetic requirements\n")
    requirements_sha = sha256_file(cloud / "requirements-generation.txt")
    (cloud / "colab_bundle_manifest.json").write_bytes(
        json_bytes({"files": [{"path": "requirements-generation.txt", "sha256": requirements_sha}]})
    )
    output_root, manifest_path = _generation(cloud, contract)
    monkeypatch.setattr(export_tool, "verify_bundle_root", lambda *args, **kwargs: contract)
    environment = {
        "schema_version": ENVIRONMENT_SCHEMA, "stage": GENERATION["stage"],
        "python_version": "3.12.11", "torch_version": "2.9.1+cu128", "torch_cuda": "12.8",
        "device_count": 1, "native_bf16": True, "cuda_capability": [8, 0],
        "gpu_name": "NVIDIA A100", "generator_commit": GENERATION["generator_commit"],
        "generator_tree": GENERATION["generator_tree"],
        "input_contract_sha256": sha256_file(cloud / "colab_generation_contract.json"),
        "requirements_sha256": requirements_sha, "timestamp_utc": "2026-07-14T00:00:00Z",
        "nvidia_smi": "NVIDIA A100, driver 570",
    }
    environment_path = cloud / "environment.json"
    environment_path.write_bytes(json_bytes(environment))
    archive = tmp_path / "v32-clean-result.zip"
    export_tool.export_result(
        cloud, output_root, manifest_path, archive, environment_path,
    )
    imported_manifest, _out = import_tool.import_result(archive, local)
    rows = verify_generation_manifests([imported_manifest], project_root=local)
    assert len(rows) == 120
    assert all(row["status"] in {"generated", "cached"} for row in rows)
