"""Shared, fail-closed contract helpers for the V32 Colab generation hand-off."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Iterable


CONTRACT_FILENAME = "colab_generation_contract.json"
BUNDLE_MANIFEST_FILENAME = "colab_bundle_manifest.json"
CONTRACT_SCHEMA = "osu-ai-detector.colab-generation-contract/v1"
BUNDLE_SCHEMA = "osu-ai-detector.colab-input-bundle/v1"
RESULT_SCHEMA = "osu-ai-detector.colab-generation-result/v1"
ATTRITION_RESULT_SCHEMA = "osu-ai-detector.colab-generation-result/v2"
RECEIPT_FILENAME = "colab_result_receipt.json"
ENVIRONMENT_FILENAME = "colab_environment_receipt.json"
ENVIRONMENT_SCHEMA = "osu-ai-detector.colab-environment/v1"
SOURCE_GENERATION_MANIFEST_FILENAME = (
    "provenance/v32-pre-halfstep-source-generation-manifest.json"
)
GENERATION_LOG_FILENAME = "provenance/v32-pre-halfstep-generation.log"
NBCONVERT_LOG_FILENAME = "provenance/v32-pre-halfstep-nbconvert.log"

EXPECTED_SET_IDS = (
    8517, 16916, 19127, 19225, 59083, 82599, 109084, 192283, 192995,
    211704, 253501, 324303, 340399, 352961, 821400, 952725, 975175,
    1087208, 1297624, 1513612, 1533921, 1773829, 1781993, 1789344,
    1889079, 1918584, 1939421, 1949275, 1958526, 2088553, 2176903,
    2199286, 2232728, 2295361, 2380168, 2475323, 2509519, 2523916,
    2527081, 2540742,
)
SEED_DIFFICULTIES = ((101, 2.8), (202, 4.2), (303, 5.6))
GENERATION = {
    "stage": "v32-pre-halfstep",
    "generator_repository": "https://github.com/OliBomby/Mapperatorinator",
    "generator_commit": "34825ca60f2eba48b7a22ab7ce443c75abe3c22f",
    "generator_tree": "be7dae34047836aede4f0cebce9f9ac90e380061",
    "generator_directory": "vendor/Mapperatorinator-pre-halfstep",
    "source_revision": "pre-halfstep",
    "config": "v32",
    "corpus_variant": "v32-pre-halfstep",
    "model_path": "OliBomby/Mapperatorinator-v32",
    "model_revision": "74f22583400d259bf424819e11027c17933efe54",
    "split": "train",
    "duration_ms": 45000,
    "precision": "bf16",
    "source_root": "data/paired_v3/source",
    "output_root": "data/paired_v3/generated/v32-pre-halfstep",
    "manifest": "data/manifests/paired_v3_v32-pre-halfstep_generation.json",
    "expected_set_count": 40,
    "expected_record_count": 120,
    "seeds": [101, 202, 303],
    "difficulties": [2.8, 4.2, 5.6],
    "seed_difficulties": [
        {"seed": seed, "difficulty": difficulty}
        for seed, difficulty in SEED_DIFFICULTIES
    ],
}

# The pinned V32 timing prepass produced no beat marker for this one planned
# sample.  Preserve the observation as model attrition instead of changing the
# seed, retrying until success, or injecting timing from the human reference.
# This is intentionally an exact, closed allow-list: the attrition result
# schema accepts no other failed identity or error text.
REGISTERED_ATTRITION = {
    "policy_id": "v32-pre-halfstep-empty-timing-2523916-seed101/v2",
    "completion_status": "complete_with_registered_attrition",
    "planned_record_count": 120,
    "successful_record_count": 119,
    "error_record_count": 1,
    "evidence": {
        "input_bundle_sha256": "1c09175686fd5900bef9dbcc817f9f5200249a279ff177e466965e4969281ee5",
        "source_generation_manifest_sha256": "9bec665f0085541fe071c197ea39349880337281b30441c5697113b200432e50",
        "environment_receipt_sha256": "06d2a569e8e6e4f2657490ba651b21ebeffc12ccbe2b3fc2cf4ff1af72014fd3",
        "generation_log_sha256": "29024d9166c95c62ad6a37cf496805b834c8275c7d233ee45e9c3352eec62c15",
        "nbconvert_log_sha256": "245adeaa6c754574ab87453ec2386ac15e0ce6df168efe158cfe0033370f7367",
    },
    "failures": [
        {
            "set_id": 2523916,
            "seed": 101,
            "difficulty": 2.8,
            "hitsounded": False,
            "reason_code": "empty_generated_timing",
            "error": "AssertionError: No timing points found in beatmap.",
        }
    ],
}


class ContractError(ValueError):
    """Raised when portable evidence differs from the locked generation contract."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ContractError(f"Cannot read valid JSON from {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ContractError(f"Expected a JSON object in {path}")
    return value


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(json_bytes(value))
    os.replace(temporary, path)


def portable_path(value: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise ContractError(f"Unsafe portable path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ContractError(f"Unsafe portable path: {value!r}")
    if re.match(r"^[A-Za-z]:", value):
        raise ContractError(f"Unsafe portable path: {value!r}")
    if any(part.endswith((" ", ".")) or ":" in part for part in path.parts):
        raise ContractError(f"Non-portable path component: {value!r}")
    return path.as_posix()


def safe_join(root: Path, relative: str) -> Path:
    relative = portable_path(relative)
    root = root.resolve()
    candidate = (root / Path(*PurePosixPath(relative).parts)).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ContractError(f"Path escapes root: {relative!r}") from exc
    return candidate


def _require_equal(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise ContractError(f"{label}={actual!r}, expected {expected!r}")


def validate_contract(contract: dict[str, Any]) -> dict[str, Any]:
    _require_equal(contract.get("schema_version"), CONTRACT_SCHEMA, "contract.schema_version")
    generation = contract.get("generation")
    if not isinstance(generation, dict):
        raise ContractError("contract.generation must be an object")
    for key, expected in GENERATION.items():
        _require_equal(generation.get(key), expected, f"contract.generation.{key}")
    source = contract.get("source")
    if not isinstance(source, dict):
        raise ContractError("contract.source must be an object")
    _require_equal(
        source.get("provenance_manifest"),
        "data/manifests/paired_v3_v31-2025-10-31_generation.json",
        "contract.source.provenance_manifest",
    )
    _require_equal(
        source.get("provenance_manifest_sha256"),
        "9a177e0a0ba8cef6d59a77c9394b895e1d749fcd1939f0788643e1f1f145db0d",
        "contract.source.provenance_manifest_sha256",
    )
    _require_equal(source.get("set_ids"), list(EXPECTED_SET_IDS), "contract.source.set_ids")
    sets = source.get("sets")
    inventory = source.get("inventory")
    if not isinstance(sets, list) or len(sets) != len(EXPECTED_SET_IDS):
        raise ContractError("contract.source.sets must contain exactly 40 entries")
    if not isinstance(inventory, list) or not inventory:
        raise ContractError("contract.source.inventory must be a non-empty list")
    seen_paths: set[str] = set()
    inventory_by_path: dict[str, dict[str, Any]] = {}
    for entry in inventory:
        if not isinstance(entry, dict):
            raise ContractError("Source inventory entries must be objects")
        rel = portable_path(entry.get("path"))
        if rel in seen_paths:
            raise ContractError(f"Duplicate source inventory path: {rel}")
        seen_paths.add(rel)
        inventory_by_path[rel] = entry
        if not re.fullmatch(r"[0-9a-f]{64}", str(entry.get("sha256", ""))):
            raise ContractError(f"Invalid SHA-256 for {rel}")
        if not isinstance(entry.get("size"), int) or entry["size"] < 0:
            raise ContractError(f"Invalid size for {rel}")
    seen_sets: set[int] = set()
    for item in sets:
        if not isinstance(item, dict):
            raise ContractError("Source set entries must be objects")
        set_id = int(item.get("set_id", -1))
        if set_id in seen_sets:
            raise ContractError(f"Duplicate source set: {set_id}")
        seen_sets.add(set_id)
        for field in ("reference", "audio"):
            rel = portable_path(item.get(field))
            if rel not in seen_paths:
                raise ContractError(f"Source set {set_id} {field} is absent from inventory")
            if not re.fullmatch(r"[0-9a-f]{64}", str(item.get(field + "_sha256", ""))):
                raise ContractError(f"Invalid source set {set_id} {field} digest")
            _require_equal(
                item[field + "_sha256"], inventory_by_path[rel]["sha256"],
                f"source set {set_id} {field} inventory digest",
            )
            prefix = f"data/paired_v3/source/{set_id}/"
            if not rel.startswith(prefix) or (field == "reference" and not rel.casefold().endswith(".osu")):
                raise ContractError(f"Source set {set_id} has invalid {field} path")
        value = item.get("range_ms")
        if not (isinstance(value, list) and len(value) == 2 and all(isinstance(v, int) for v in value)):
            raise ContractError(f"Invalid range_ms for source set {set_id}")
    _require_equal(sorted(seen_sets), list(EXPECTED_SET_IDS), "contract source set identities")
    _require_equal(len(inventory), 170, "contract source inventory file count")
    _require_equal(
        sum(entry["path"].casefold().endswith(".osu") for entry in inventory),
        130,
        "contract source .osu candidate count",
    )
    return contract


def load_contract(root: Path) -> dict[str, Any]:
    return validate_contract(load_json(root / CONTRACT_FILENAME))


def validate_environment_receipt(
    value: dict[str, Any], contract_sha256: str, requirements_sha256: str | None = None,
) -> dict[str, Any]:
    expected = {
        "schema_version": ENVIRONMENT_SCHEMA,
        "stage": GENERATION["stage"],
        "torch_version": "2.9.1+cu128",
        "torch_cuda": "12.8",
        "device_count": 1,
        "native_bf16": True,
        "generator_commit": GENERATION["generator_commit"],
        "generator_tree": GENERATION["generator_tree"],
        "input_contract_sha256": contract_sha256,
    }
    for field, wanted in expected.items():
        _require_equal(value.get(field), wanted, f"environment receipt.{field}")
    python_version = value.get("python_version")
    if not isinstance(python_version, str) or re.fullmatch(r"3\.12(?:\.\d+)?", python_version) is None:
        raise ContractError("Environment receipt python_version must be Python 3.12.x")
    capability = value.get("cuda_capability")
    if not (
        isinstance(capability, list) and len(capability) == 2
        and all(isinstance(item, int) for item in capability) and capability[0] >= 8
    ):
        raise ContractError("Environment receipt requires CUDA capability major >= 8")
    if not isinstance(value.get("gpu_name"), str) or not value["gpu_name"].strip():
        raise ContractError("Environment receipt gpu_name must be non-empty")
    actual_requirements = value.get("requirements_sha256")
    if not isinstance(actual_requirements, str) or re.fullmatch(r"[0-9a-f]{64}", actual_requirements) is None:
        raise ContractError("Environment receipt requirements_sha256 must be a SHA-256 digest")
    if requirements_sha256 is not None:
        _require_equal(actual_requirements, requirements_sha256, "environment receipt.requirements_sha256")
    for field in ("timestamp_utc", "nvidia_smi"):
        if not isinstance(value.get(field), str) or not value[field].strip():
            raise ContractError(f"Environment receipt {field} must be non-empty")
    return value


def verify_source_inventory(root: Path, contract: dict[str, Any]) -> None:
    for entry in contract["source"]["inventory"]:
        path = safe_join(root, entry["path"])
        if not path.is_file():
            raise ContractError(f"Source file is missing: {entry['path']}")
        _require_equal(path.stat().st_size, entry["size"], f"size of {entry['path']}")
        _require_equal(sha256_file(path), entry["sha256"], f"SHA-256 of {entry['path']}")


def verify_generator_checkout(root: Path, *, required: bool) -> None:
    vendor = safe_join(root, GENERATION["generator_directory"])
    if not vendor.is_dir():
        if required:
            raise ContractError(f"Pinned generator checkout is missing: {vendor}")
        return
    try:
        head = subprocess.check_output(
            ["git", "-C", str(vendor), "rev-parse", "HEAD"], text=True, stderr=subprocess.STDOUT
        ).strip()
        tree = subprocess.check_output(
            ["git", "-C", str(vendor), "rev-parse", "HEAD^{tree}"], text=True, stderr=subprocess.STDOUT
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(vendor), "status", "--porcelain", "--untracked-files=all"],
            text=True, stderr=subprocess.STDOUT,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ContractError(f"Cannot verify generator checkout: {exc}") from exc
    _require_equal(head, GENERATION["generator_commit"], "generator git HEAD")
    _require_equal(tree, GENERATION["generator_tree"], "generator git tree")
    if dirty:
        raise ContractError("Generator checkout is not clean; refusing unregistered source changes")


def verify_bundle_root(root: Path, *, strict_extras: bool = True, require_generator: bool = False) -> dict[str, Any]:
    root = root.resolve()
    manifest = load_json(root / BUNDLE_MANIFEST_FILENAME)
    _require_equal(manifest.get("schema_version"), BUNDLE_SCHEMA, "bundle schema_version")
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ContractError("Bundle manifest files must be a non-empty list")
    listed: set[str] = set()
    for entry in files:
        if not isinstance(entry, dict):
            raise ContractError("Bundle file entries must be objects")
        rel = portable_path(entry.get("path"))
        if rel in listed:
            raise ContractError(f"Duplicate bundle file: {rel}")
        listed.add(rel)
        path = safe_join(root, rel)
        if not path.is_file():
            raise ContractError(f"Bundle file is missing: {rel}")
        _require_equal(path.stat().st_size, entry.get("size"), f"size of {rel}")
        _require_equal(sha256_file(path), entry.get("sha256"), f"SHA-256 of {rel}")
    if CONTRACT_FILENAME not in listed:
        raise ContractError("Bundle does not inventory its generation contract")
    _require_equal(
        sha256_file(root / CONTRACT_FILENAME), manifest.get("contract_sha256"), "bundle contract SHA-256"
    )
    contract = load_contract(root)
    verify_source_inventory(root, contract)
    verify_generator_checkout(root, required=require_generator)
    if strict_extras:
        actual: set[str] = set()
        for top in (root / "src", root / "scripts", root / "data" / "paired_v3" / "source"):
            if top.is_dir():
                for path in top.rglob("*"):
                    if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                        actual.add(path.relative_to(root).as_posix())
        for name in ("requirements-generation.txt", CONTRACT_FILENAME):
            if (root / name).is_file():
                actual.add(name)
        extras = sorted(actual - listed)
        if extras:
            raise ContractError(f"Bundle contains uninventoryed payload files: {extras[:5]}")
    return contract


def _suffix_matches(value: Any, expected: str) -> bool:
    if not isinstance(value, str):
        return False
    normalized = value.replace("\\", "/").rstrip("/")
    return normalized == expected or normalized.endswith("/" + expected)


def count_hit_objects(path: Path) -> int:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise ContractError(f"Cannot parse osu! file {path}: {exc}") from exc
    in_objects = False
    count = 0
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("[") and line.endswith("]"):
            in_objects = line.casefold() == "[hitobjects]"
        elif in_objects and line and not line.startswith("//"):
            if len(line.split(",")) < 5:
                raise ContractError(f"Malformed hit object in {path}")
            count += 1
    if count <= 0:
        raise ContractError(f"Generated map contains no hit objects: {path}")
    return count


def validate_generation_manifest(
    workspace_root: Path,
    output_root: Path,
    manifest_path: Path,
    contract: dict[str, Any],
    *,
    require_samples: bool = True,
    allow_registered_attrition: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Validate all planned records and return normalized portable records.

    The default remains the original fail-closed 120-success contract.  The
    opt-in attrition mode accepts exactly the single registered V32 empty-
    timing failure and still validates every other output and sample hash.
    """
    workspace_root = workspace_root.resolve()
    output_root = output_root.resolve()
    manifest = load_json(manifest_path)
    expected_top = {
        "schema_version": 2,
        "generator_repository": GENERATION["generator_repository"],
        "generator_commit": GENERATION["generator_commit"],
        "source_revision": GENERATION["source_revision"],
        "config": GENERATION["config"],
        "corpus_variant": GENERATION["corpus_variant"],
        "model_path": GENERATION["model_path"],
        "model_revision": GENERATION["model_revision"],
        "split": GENERATION["split"],
        "duration_ms": GENERATION["duration_ms"],
        "precision": GENERATION["precision"],
        "lora_adapter_name": None,
        "lora_path": None,
        "lora_revision": None,
        "lora_weight_sha256": None,
        "preregistration_manifest": None,
        "preregistration_manifest_sha256": None,
    }
    for key, expected in expected_top.items():
        _require_equal(manifest.get(key), expected, f"generation manifest.{key}")
    for key in ("seeds", "difficulties", "seed_difficulties"):
        _require_equal(manifest.get(key), GENERATION[key], f"generation manifest.{key}")
    records = manifest.get("records")
    if not isinstance(records, list) or len(records) != GENERATION["expected_record_count"]:
        raise ContractError("Generation manifest must contain exactly 120 records")
    set_contract = {int(item["set_id"]): item for item in contract["source"]["sets"]}
    difficulty_by_seed = dict(SEED_DIFFICULTIES)
    expected_keys = {(set_id, seed) for set_id in EXPECTED_SET_IDS for seed in difficulty_by_seed}
    registered_failures = {
        (int(item["set_id"]), int(item["seed"])): item
        for item in REGISTERED_ATTRITION["failures"]
    } if allow_registered_attrition else {}
    seen: set[tuple[int, int]] = set()
    seen_failures: set[tuple[int, int]] = set()
    portable_records: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, dict):
            raise ContractError("Generation records must be objects")
        try:
            set_id, seed = int(record["set_id"]), int(record["seed"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractError("Generation record has invalid set_id or seed") from exc
        key = (set_id, seed)
        if key not in expected_keys or key in seen:
            raise ContractError(f"Unexpected or duplicate generation record: {key}")
        seen.add(key)
        source = set_contract[set_id]
        if record.get("status") == "error":
            registered = registered_failures.get(key)
            if registered is None:
                raise ContractError(f"Record {key} is not successful")
            expected_failure_record = {
                "status": "error",
                "config": GENERATION["config"],
                "source_revision": GENERATION["source_revision"],
                "model_path": GENERATION["model_path"],
                "model_revision": GENERATION["model_revision"],
                "lora_adapter_name": None,
                "lora_path": None,
                "lora_revision": None,
                "lora_weight_sha256": None,
                "set_id": set_id,
                "seed": seed,
                "error": registered["error"],
            }
            _require_equal(record, expected_failure_record, f"registered failure record {key}")
            failed_dir = output_root / str(set_id) / f"seed{seed}"
            if failed_dir.is_dir() and any(path.is_file() for path in failed_dir.rglob("*")):
                raise ContractError(f"Registered failure {key} contains unexpected output files")
            seen_failures.add(key)
            portable_records.append(dict(record))
            continue
        expected_record = {
            "config": GENERATION["config"], "source_revision": GENERATION["source_revision"],
            "model_path": GENERATION["model_path"], "model_revision": GENERATION["model_revision"],
            "lora_adapter_name": None, "lora_path": None, "lora_revision": None,
            "lora_weight_sha256": None, "set_id": set_id, "seed": seed,
            "hitsounded": seed == 202, "reference_sha256": source["reference_sha256"],
            "audio_sha256": source["audio_sha256"], "range_ms": source["range_ms"],
        }
        if record.get("status") not in {"generated", "cached"}:
            raise ContractError(f"Record {key} is not successful")
        for field, expected in expected_record.items():
            _require_equal(record.get(field), expected, f"record {key}.{field}")
        try:
            difficulty = float(record.get("difficulty"))
        except (TypeError, ValueError) as exc:
            raise ContractError(f"Record {key} has invalid difficulty") from exc
        if not math.isclose(difficulty, difficulty_by_seed[seed], rel_tol=0.0, abs_tol=1e-12):
            raise ContractError(f"Record {key} has wrong difficulty")
        if not _suffix_matches(record.get("reference"), source["reference"]):
            raise ContractError(f"Record {key} reference path does not match source contract")
        if not _suffix_matches(record.get("audio"), source["audio"]):
            raise ContractError(f"Record {key} audio path does not match source contract")
        output_rel = f"{set_id}/seed{seed}/beatmap.osu"
        if not _suffix_matches(record.get("output"), output_rel):
            raise ContractError(f"Record {key} output path does not match its identity")
        output = safe_join(output_root, output_rel)
        if not output.is_file():
            raise ContractError(f"Record {key} output is missing")
        output_sha = sha256_file(output)
        _require_equal(output_sha, record.get("output_sha256"), f"record {key} output SHA-256")
        if not isinstance(record.get("objects"), int) or record["objects"] <= 0:
            raise ContractError(f"Record {key} must report a positive object count")
        _require_equal(count_hit_objects(output), record["objects"], f"record {key} parsed object count")
        sample_path = output.parent / "sample.json"
        if require_samples:
            sample = load_json(sample_path)
            for field in expected_record:
                _require_equal(sample.get(field), record.get(field), f"sample {key}.{field}")
            if sample.get("status") not in {"generated", "cached"}:
                raise ContractError(f"Sample {key} is not successful")
            for field in ("difficulty", "reference", "audio", "output", "output_sha256", "objects"):
                _require_equal(sample.get(field), record.get(field), f"sample {key}.{field}")
        normalized = dict(record)
        normalized["status"] = "generated"
        normalized["reference"] = source["reference"]
        normalized["audio"] = source["audio"]
        normalized["output"] = f"data/paired_v3/generated/v32-pre-halfstep/{output_rel}"
        portable_records.append(normalized)
    if seen != expected_keys:
        raise ContractError(f"Generation manifest is missing {len(expected_keys - seen)} records")
    if allow_registered_attrition and seen_failures != set(registered_failures):
        raise ContractError("Generation manifest does not contain the exact registered attrition set")
    portable_records.sort(key=lambda item: (int(item["set_id"]), int(item["seed"])))
    return manifest, portable_records


def validate_zip_members(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    infos = archive.infolist()
    seen: set[str] = set()
    total_size = 0
    for info in infos:
        name = info.filename.rstrip("/")
        if not name:
            continue
        portable_path(name)
        identity = name.casefold()
        if identity in seen:
            raise ContractError(f"Duplicate ZIP member: {name}")
        seen.add(identity)
        total_size += int(info.file_size)
        if info.file_size > 2 * 1024**3 or total_size > 4 * 1024**3:
            raise ContractError("ZIP uncompressed payload exceeds the safety limit")
        mode = (info.external_attr >> 16) & 0o170000
        if mode == 0o120000:
            raise ContractError(f"ZIP symlinks are forbidden: {name}")
    return infos


def verify_sidecar(path: Path) -> None:
    sidecar = path.with_suffix(path.suffix + ".sha256")
    if not sidecar.is_file():
        raise ContractError(f"SHA-256 sidecar is missing: {sidecar}")
    parts = sidecar.read_text(encoding="utf-8").strip().split()
    if not parts or not re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
        raise ContractError(f"Invalid SHA-256 sidecar: {sidecar}")
    _require_equal(sha256_file(path), parts[0].casefold(), f"archive SHA-256 for {path.name}")


def write_sidecar(path: Path) -> Path:
    sidecar = path.with_suffix(path.suffix + ".sha256")
    sidecar.write_text(f"{sha256_file(path)}  {path.name}\n", encoding="ascii")
    return sidecar
