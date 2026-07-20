"""Fail-closed validation for generated and stress-test corpus manifests.

The detector's labels are only meaningful for the exact bytes that were
generated or edited.  These helpers deliberately re-hash every referenced
artifact before it can enter feature extraction.  A manifest is therefore a
binding contract, not merely a convenient list of paths.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .registered_attrition import (
    CURRENT_REMOTE_ATTRITIONS,
    V31_ZERO_OBJECT_ATTRITION,
    V32_PRE_HALFSTEP_ATTRITION,
)


class CorpusIntegrityError(ValueError):
    """Raised when a corpus manifest or one of its artifacts is inconsistent."""


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_REVISION_RE = re.compile(r"^[0-9a-f]{40,64}$")
_SUCCESS_STATUSES = frozenset({"generated", "cached"})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_lineage_sha256(value: Mapping[str, Any]) -> str:
    """Hash a normalized lineage object with one cross-pipeline encoding."""

    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def project_path_token(project_root: Path, path: Path, context: str) -> str:
    """Return a machine-independent identity for a file inside the project."""

    root = project_root.resolve()
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(root)
    except ValueError:
        # Unit/integration fixtures and research imports may deliberately live
        # outside the workspace.  Keep that fact explicit and machine-bound;
        # production corpora under the project use the portable branch below.
        return "file://" + resolved.as_posix()
    if not relative.parts:
        raise CorpusIntegrityError(f"{context} cannot be the project root itself")
    return "project://" + relative.as_posix()


def _resolve(
    project_root: Path,
    value: object,
    context: str,
    path_prefix_maps: Sequence[tuple[str, str]] = (),
) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise CorpusIntegrityError(f"{context} has no file path")
    raw = str(value)
    normalized = raw.replace("\\", "/")
    folded = normalized.casefold()
    for source, destination in path_prefix_maps:
        normalized_source = str(source).replace("\\", "/").rstrip("/")
        folded_source = normalized_source.casefold()
        if folded == folded_source or folded.startswith(folded_source + "/"):
            suffix = normalized[len(normalized_source):].lstrip("/")
            return (Path(destination) / suffix).resolve()
    path = Path(normalized)
    return (path if path.is_absolute() else project_root / path).resolve()


def _load_manifest(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    try:
        value = json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CorpusIntegrityError(f"invalid JSON manifest {resolved}: {exc}") from exc
    if not isinstance(value, dict):
        raise CorpusIntegrityError(f"manifest must be a JSON object: {resolved}")
    schema = value.get("schema_version")
    if schema not in {1, 2}:
        raise CorpusIntegrityError(f"unsupported or missing schema_version in {resolved}: {schema!r}")
    records = value.get("records")
    if not isinstance(records, list) or not records:
        raise CorpusIntegrityError(f"manifest has no non-empty records list: {resolved}")
    if not all(isinstance(record, dict) for record in records):
        raise CorpusIntegrityError(f"manifest records must all be JSON objects: {resolved}")
    return value


def _required_text(value: Mapping[str, Any], field: str, context: str) -> str:
    result = str(value.get(field) or "").strip()
    if not result:
        raise CorpusIntegrityError(f"{context} has no {field}")
    return result


def _required_sha256(value: Mapping[str, Any], field: str, context: str) -> str:
    result = _required_text(value, field, context).casefold()
    if not _SHA256_RE.fullmatch(result):
        raise CorpusIntegrityError(f"{context} has an invalid {field}")
    return result


def _integer(value: object, field: str, context: str, *, positive: bool = False) -> int:
    # Manifest JSON must encode identities/counts as integers.  ``int(101.9)``
    # silently truncates, which could collapse two lineage keys into one.
    if isinstance(value, bool) or not isinstance(value, int):
        raise CorpusIntegrityError(f"{context} has an invalid {field}")
    result = value
    if positive and result <= 0:
        raise CorpusIntegrityError(f"{context} has a non-positive {field}")
    return result


def _interval(value: object, field: str, context: str, *, required: bool) -> tuple[int, int] | None:
    if value is None:
        if required:
            raise CorpusIntegrityError(f"{context} has no {field}")
        return None
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or len(value) != 2
    ):
        raise CorpusIntegrityError(f"{context} has an invalid {field}")
    start = _integer(value[0], f"{field}[0]", context)
    end = _integer(value[1], f"{field}[1]", context)
    if start < 0 or end <= start:
        raise CorpusIntegrityError(f"{context} has a non-increasing {field}")
    return start, end


class _ArtifactVerifier:
    def __init__(
        self,
        project_root: Path,
        path_prefix_maps: Sequence[tuple[str, str]] = (),
    ) -> None:
        self.project_root = project_root.resolve()
        self.path_prefix_maps = tuple(path_prefix_maps)
        self._digests: dict[Path, str] = {}

    def verify(
        self,
        record: Mapping[str, Any],
        path_field: str,
        sha_field: str,
        context: str,
    ) -> tuple[Path, str]:
        path = _resolve(
            self.project_root,
            record.get(path_field),
            context,
            self.path_prefix_maps,
        )
        if not path.is_file():
            raise FileNotFoundError(f"{context} {path_field} does not exist: {path}")
        expected = _required_sha256(record, sha_field, context)
        actual = self._digests.get(path)
        if actual is None:
            actual = sha256_file(path)
            self._digests[path] = actual
        if actual != expected:
            raise CorpusIntegrityError(
                f"{context} {path_field} SHA-256 mismatch: expected {expected}, observed {actual}"
            )
        return path, actual


def _manifest_paths(paths: Iterable[Path]) -> list[Path]:
    resolved: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        item = path.resolve()
        if item in seen:
            raise CorpusIntegrityError(f"the same manifest was supplied more than once: {item}")
        seen.add(item)
        resolved.append(item)
    if not resolved:
        raise CorpusIntegrityError("at least one generation manifest is required")
    return resolved


def _registered_file(project_root: Path, relative: str, context: str) -> Path:
    root = project_root.resolve()
    path = (root / relative).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:  # Defensive even though registrations are static.
        raise CorpusIntegrityError(f"{context} escapes the project root") from exc
    if not path.is_file():
        raise CorpusIntegrityError(f"{context} is missing: {path}")
    return path


def _registered_directory(project_root: Path, relative: str, context: str) -> Path:
    root = project_root.resolve()
    path = (root / relative).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:  # Defensive even though registrations are static.
        raise CorpusIntegrityError(f"{context} escapes the project root") from exc
    if not path.is_dir():
        raise CorpusIntegrityError(f"{context} is missing: {path}")
    return path


def _load_registered_json(path: Path, context: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CorpusIntegrityError(f"invalid {context}: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise CorpusIntegrityError(f"{context} must be a JSON object: {path}")
    return value


def _registered_record_key(record: Mapping[str, Any], context: str) -> tuple[int, int]:
    return (
        _integer(record.get("set_id"), "set_id", context, positive=True),
        _integer(record.get("seed"), "seed", context),
    )


def _validate_v31_zero_object_attrition(
    manifest: Mapping[str, Any],
    manifest_path: Path,
    project_root: Path,
    manifest_sha256: str,
    path_prefix_maps: Sequence[tuple[str, str]] = (),
) -> tuple[int, int] | None:
    """Authenticate and return the one unusable row in the historical V31 run.

    This is deliberately not a generic ``objects == 0`` escape hatch.  It is
    enabled only for one byte-identical manifest at its registered path, with
    a fixed audit receipt, generation log, sample, output, source and audio.
    The empty output and valid reference are parsed again before exclusion.
    """

    registration = V31_ZERO_OBJECT_ATTRITION
    if manifest_sha256 != registration["manifest_sha256"]:
        return None
    context = f"registered V31 zero-object attrition {manifest_path}"
    expected_manifest = _registered_file(
        project_root, registration["manifest_path"], f"{context} manifest"
    )
    if manifest_path.resolve() != expected_manifest:
        raise CorpusIntegrityError(f"{context} is not at the registered path")
    if len(manifest.get("records", [])) != registration["planned_record_count"]:
        raise CorpusIntegrityError(f"{context} does not contain exactly 120 planned rows")

    receipt_path = _registered_file(
        project_root, registration["receipt_path"], f"{context} receipt"
    )
    if sha256_file(receipt_path) != registration["receipt_sha256"]:
        raise CorpusIntegrityError(f"{context} receipt SHA-256 mismatch")
    receipt = _load_registered_json(receipt_path, f"{context} receipt")
    for observed, expected, field in (
        (receipt.get("policy_id"), registration["policy_id"], "policy_id"),
        (
            receipt.get("manifest", {}).get("sha256"),
            registration["manifest_sha256"],
            "manifest.sha256",
        ),
        (
            receipt.get("counts", {}).get("planned"),
            registration["planned_record_count"],
            "counts.planned",
        ),
        (
            receipt.get("counts", {}).get("usable"),
            registration["usable_record_count"],
            "counts.usable",
        ),
    ):
        if observed != expected:
            raise CorpusIntegrityError(f"{context} receipt {field} mismatch")

    log_path = _registered_file(
        project_root, registration["generation_log_path"], f"{context} generation log"
    )
    if sha256_file(log_path) != registration["generation_log_sha256"]:
        raise CorpusIntegrityError(f"{context} generation log SHA-256 mismatch")
    observed_line = receipt.get("generation_log", {}).get("observed_line")
    log_bytes = log_path.read_bytes()
    log_encoding = "utf-16" if log_bytes.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8"
    log_text = log_bytes.decode(log_encoding, errors="strict")
    if not isinstance(observed_line, str) or observed_line not in log_text:
        raise CorpusIntegrityError(f"{context} generation log lacks the registered observation")

    failure = registration["failure"]
    key = (failure["set_id"], failure["seed"])
    matching = [
        record
        for record in manifest["records"]
        if isinstance(record, Mapping)
        and record.get("set_id") == key[0]
        and record.get("seed") == key[1]
    ]
    if len(matching) != 1:
        raise CorpusIntegrityError(f"{context} does not contain the exact failure key {key}")
    record = matching[0]
    for field, expected in (
        ("status", failure["status"]),
        ("difficulty", failure["difficulty"]),
        ("hitsounded", failure["hitsounded"]),
        ("objects", failure["objects"]),
        ("elapsed_seconds", failure["elapsed_seconds"]),
        ("output_sha256", failure["output_sha256"]),
        ("reference_sha256", failure["reference_sha256"]),
        ("audio_sha256", failure["audio_sha256"]),
    ):
        if record.get(field) != expected:
            raise CorpusIntegrityError(f"{context} failure.{field} mismatch")

    fixed_artifacts = (
        ("output", "output_path", "output_sha256"),
        ("reference", "reference_path", "reference_sha256"),
        ("audio", "audio_path", "audio_sha256"),
    )
    resolved: dict[str, Path] = {}
    for record_field, path_field, sha_field in fixed_artifacts:
        expected_path = _registered_file(
            project_root, failure[path_field], f"{context} {record_field}"
        )
        observed_path = _resolve(
            project_root,
            record.get(record_field),
            context,
            path_prefix_maps,
        )
        if observed_path != expected_path or sha256_file(expected_path) != failure[sha_field]:
            raise CorpusIntegrityError(f"{context} {record_field} identity mismatch")
        resolved[record_field] = expected_path
    sample_path = _registered_file(
        project_root, failure["sample_path"], f"{context} sample"
    )
    if sha256_file(sample_path) != failure["sample_sha256"]:
        raise CorpusIntegrityError(f"{context} sample SHA-256 mismatch")
    if _load_registered_json(sample_path, f"{context} sample") != record:
        raise CorpusIntegrityError(f"{context} sample and manifest row differ")

    # Import lazily so ordinary corpus verification does not pay parser startup
    # cost merely because a closed historical registration exists.
    from .parser import parse_beatmap

    output_map = parse_beatmap(resolved["output"])
    reference_map = parse_beatmap(resolved["reference"])
    for observed, expected, field in (
        (output_map.object_count, failure["parsed_output_objects"], "output objects"),
        (len(output_map.timing_points), failure["parsed_output_timing_points"], "output timing"),
        (reference_map.object_count, failure["parsed_reference_objects"], "reference objects"),
        (
            len(reference_map.timing_points),
            failure["parsed_reference_timing_points"],
            "reference timing",
        ),
    ):
        if observed != expected:
            raise CorpusIntegrityError(f"{context} parsed {field} mismatch")
    return key


def _source_relative_path(value: object, context: str) -> str:
    normalized = str(value or "").replace("\\", "/")
    marker = "/data/paired_v3/source/"
    location = normalized.find(marker)
    if location < 0:
        if normalized.startswith(marker[1:]):
            return normalized
        raise CorpusIntegrityError(f"{context} is not inside the registered source corpus")
    return normalized[location + 1 :]


def _validate_registered_attrition(
    manifest: Mapping[str, Any],
    manifest_path: Path,
    project_root: Path,
    path_prefix_maps: Sequence[tuple[str, str]] = (),
) -> dict[str, Any]:
    """Authenticate the one registered incomplete V32 generation run.

    The imported manifest alone is not authority: this also re-hashes the
    receipt and the independently retained source manifest/log/environment
    evidence, then binds every rebased row back to that source manifest.
    """

    registration = V32_PRE_HALFSTEP_ATTRITION
    manifest_contract = registration["manifest"]
    policy = registration["policy"]
    provenance = registration["provenance"]
    payload = registration["receipt_payload"]
    context = f"registered attrition manifest {manifest_path}"

    for field, expected in manifest_contract.items():
        if manifest.get(field) != expected:
            raise CorpusIntegrityError(
                f"{context} {field} differs from the closed registration"
            )
    seed_difficulties = [
        {"seed": seed, "difficulty": difficulty}
        for seed, difficulty in registration["seed_difficulties"]
    ]
    for field, expected in {
        "seed_difficulties": seed_difficulties,
        "seeds": [item[0] for item in registration["seed_difficulties"]],
        "difficulties": [item[1] for item in registration["seed_difficulties"]],
    }.items():
        if manifest.get(field) != expected:
            raise CorpusIntegrityError(
                f"{context} {field} differs from the closed registration"
            )

    cloud = manifest.get("cloud_transfer")
    if not isinstance(cloud, Mapping):
        raise CorpusIntegrityError(f"{context} has no receipt-attested cloud_transfer")
    expected_cloud_fields = {
        "result_schema",
        "archive_sha256",
        "receipt_sha256",
        "input_contract_sha256",
        "environment_sha256",
        "completion_status",
        "successful_record_count",
        "error_record_count",
        "registered_attrition",
    }
    if set(cloud) != expected_cloud_fields:
        raise CorpusIntegrityError(f"{context} cloud_transfer fields are not exact")
    for field, expected in {
        "result_schema": registration["result_schema"],
        "completion_status": policy["completion_status"],
        "successful_record_count": policy["successful_record_count"],
        "error_record_count": policy["error_record_count"],
        "registered_attrition": policy,
    }.items():
        if cloud.get(field) != expected:
            raise CorpusIntegrityError(
                f"{context} cloud_transfer.{field} differs from the closed registration"
            )
    for field in (
        "archive_sha256",
        "receipt_sha256",
        "input_contract_sha256",
        "environment_sha256",
    ):
        _required_sha256(cloud, field, f"{context} cloud_transfer")

    receipt_path = _registered_file(
        project_root, provenance["receipt"], "registered attrition receipt"
    )
    receipt_sha = sha256_file(receipt_path)
    if receipt_sha != str(cloud["receipt_sha256"]).casefold():
        raise CorpusIntegrityError(
            f"registered attrition receipt SHA-256 mismatch: expected "
            f"{cloud['receipt_sha256']}, observed {receipt_sha}"
        )
    receipt = _load_registered_json(receipt_path, "registered attrition receipt")
    receipt_expected = {
        "schema_version": registration["result_schema"],
        "stage": manifest_contract["corpus_variant"],
        "generator_commit": manifest_contract["generator_commit"],
        "generator_tree": "be7dae34047836aede4f0cebce9f9ac90e380061",
        "model_revision": manifest_contract["model_revision"],
        "record_count": policy["planned_record_count"],
        "set_ids": list(registration["set_ids"]),
        "completion_status": policy["completion_status"],
        "successful_record_count": policy["successful_record_count"],
        "error_record_count": policy["error_record_count"],
        "registered_attrition": policy,
        "source_generation_manifest": payload["source_generation_manifest"],
        "source_generation_manifest_sha256": policy["evidence"][
            "source_generation_manifest_sha256"
        ],
        "generation_log": payload["generation_log"],
        "nbconvert_log": payload["nbconvert_log"],
        "input_contract_sha256": cloud["input_contract_sha256"],
        "environment_sha256": cloud["environment_sha256"],
    }
    for field, expected in receipt_expected.items():
        if receipt.get(field) != expected:
            raise CorpusIntegrityError(
                f"registered attrition receipt {field} differs from the closed registration"
            )

    evidence = policy["evidence"]
    if cloud["environment_sha256"] != evidence["environment_receipt_sha256"]:
        raise CorpusIntegrityError(
            "registered attrition cloud_transfer has the wrong environment evidence"
        )
    evidence_paths = {
        "environment_receipt_sha256": provenance["environment"],
        "source_generation_manifest_sha256": provenance["source_generation_manifest"],
        "generation_log_sha256": provenance["generation_log"],
        "nbconvert_log_sha256": provenance["nbconvert_log"],
    }
    retained: dict[str, Path] = {}
    for digest_field, relative in evidence_paths.items():
        path = _registered_file(project_root, relative, f"registered {digest_field} evidence")
        observed = sha256_file(path)
        if observed != evidence[digest_field]:
            raise CorpusIntegrityError(
                f"registered {digest_field} evidence SHA-256 mismatch: "
                f"expected {evidence[digest_field]}, observed {observed}"
            )
        retained[digest_field] = path

    environment = _load_registered_json(
        retained["environment_receipt_sha256"], "registered environment receipt"
    )
    remote_lock = environment.get("remote_environment_lock")
    if not isinstance(remote_lock, Mapping) or (
        remote_lock.get("input_bundle_sha256") != evidence["input_bundle_sha256"]
    ):
        raise CorpusIntegrityError(
            "registered environment receipt has the wrong input bundle evidence"
        )

    source_manifest_path = retained["source_generation_manifest_sha256"]
    source_manifest = _load_manifest(source_manifest_path)
    for field, expected in manifest_contract.items():
        if source_manifest.get(field) != expected:
            raise CorpusIntegrityError(
                f"registered source generation manifest {field} differs from registration"
            )
    for field, expected in {
        "seed_difficulties": seed_difficulties,
        "seeds": [item[0] for item in registration["seed_difficulties"]],
        "difficulties": [item[1] for item in registration["seed_difficulties"]],
    }.items():
        if source_manifest.get(field) != expected:
            raise CorpusIntegrityError(
                f"registered source generation manifest {field} differs from registration"
            )

    expected_keys = {
        (set_id, seed)
        for set_id in registration["set_ids"]
        for seed, _ in registration["seed_difficulties"]
    }
    failure = policy["failures"][0]
    failure_key = (failure["set_id"], failure["seed"])
    expected_error = {
        "status": "error",
        "config": manifest_contract["config"],
        "source_revision": manifest_contract["source_revision"],
        "model_path": manifest_contract["model_path"],
        "model_revision": manifest_contract["model_revision"],
        "lora_adapter_name": None,
        "lora_path": None,
        "lora_revision": None,
        "lora_weight_sha256": None,
        "set_id": failure["set_id"],
        "seed": failure["seed"],
        "error": failure["error"],
    }

    current_records = manifest.get("records")
    source_records = source_manifest.get("records")
    if not isinstance(current_records, list) or not isinstance(source_records, list):
        raise CorpusIntegrityError(f"{context} or its source evidence has no records list")
    if len(current_records) != policy["planned_record_count"] or len(source_records) != policy[
        "planned_record_count"
    ]:
        raise CorpusIntegrityError("registered attrition must contain exactly 120 planned rows")

    def index_records(records: Sequence[object], label: str) -> dict[tuple[int, int], dict[str, Any]]:
        indexed: dict[tuple[int, int], dict[str, Any]] = {}
        for index, item in enumerate(records):
            if not isinstance(item, dict):
                raise CorpusIntegrityError(f"{label} record {index} is not an object")
            key = _registered_record_key(item, f"{label} record {index}")
            if key not in expected_keys or key in indexed:
                raise CorpusIntegrityError(f"{label} has unexpected or duplicate key {key}")
            indexed[key] = item
        if set(indexed) != expected_keys:
            raise CorpusIntegrityError(f"{label} does not contain every planned set_id/seed key")
        return indexed

    current_by_key = index_records(current_records, context)
    source_by_key = index_records(source_records, "registered source generation manifest")
    if current_by_key[failure_key] != expected_error or source_by_key[failure_key] != expected_error:
        raise CorpusIntegrityError("registered attrition error row is not the exact observed failure")

    success_keys = expected_keys - {failure_key}
    if any(current_by_key[key].get("status") != "generated" for key in success_keys):
        raise CorpusIntegrityError("registered attrition has a non-generated successful row")
    if any(source_by_key[key].get("status") != "generated" for key in success_keys):
        raise CorpusIntegrityError("registered source evidence has a non-generated successful row")
    if len(success_keys) != policy["successful_record_count"]:
        raise CorpusIntegrityError("registered attrition successful row count is inconsistent")

    for key in sorted(success_keys):
        current_record = current_by_key[key]
        source_record = source_by_key[key]
        current_nonpaths = {
            field: value
            for field, value in current_record.items()
            if field not in {"output", "reference", "audio"}
        }
        source_nonpaths = {
            field: value
            for field, value in source_record.items()
            if field not in {"output", "reference", "audio"}
        }
        if current_nonpaths != source_nonpaths:
            raise CorpusIntegrityError(
                f"registered attrition record {key} differs from source evidence"
            )
        expected_output = (
            f"{payload['output_root']}/{key[0]}/seed{key[1]}/beatmap.osu"
        )
        try:
            observed_output = _resolve(
                project_root,
                current_record.get("output"),
                f"registered record {key}",
                path_prefix_maps,
            ).relative_to(project_root.resolve()).as_posix()
        except ValueError as exc:
            raise CorpusIntegrityError(
                f"registered attrition record {key} output is outside the project"
            ) from exc
        if observed_output != expected_output:
            raise CorpusIntegrityError(
                f"registered attrition record {key} has the wrong output path"
            )
        for field in ("reference", "audio"):
            expected_source = _source_relative_path(
                source_record.get(field), f"registered source record {key} {field}"
            )
            try:
                observed_source = _resolve(
                    project_root,
                    current_record.get(field),
                    f"registered record {key}",
                    path_prefix_maps,
                ).relative_to(project_root.resolve()).as_posix()
            except ValueError as exc:
                raise CorpusIntegrityError(
                    f"registered attrition record {key} {field} is outside the project"
                ) from exc
            if observed_source != expected_source:
                raise CorpusIntegrityError(
                    f"registered attrition record {key} has the wrong {field} path"
                )

    files = receipt.get("files")
    if not isinstance(files, list):
        raise CorpusIntegrityError("registered attrition receipt has no file inventory")
    inventory: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(files):
        if not isinstance(item, dict) or set(item) != {"path", "size", "sha256"}:
            raise CorpusIntegrityError(
                f"registered attrition receipt inventory row {index} is not exact"
            )
        relative = str(item.get("path") or "")
        if relative in inventory:
            raise CorpusIntegrityError(
                f"registered attrition receipt duplicates inventory path {relative!r}"
            )
        _required_sha256(item, "sha256", f"registered receipt inventory {relative}")
        if isinstance(item.get("size"), bool) or not isinstance(item.get("size"), int) or item[
            "size"
        ] < 0:
            raise CorpusIntegrityError(
                f"registered receipt inventory {relative} has an invalid size"
            )
        inventory[relative] = item

    expected_payload = {
        payload["manifest"],
        payload["contract"],
        payload["bundle_manifest"],
        payload["environment"],
        payload["source_generation_manifest"],
        payload["generation_log"],
        payload["nbconvert_log"],
        payload["exporter"],
        payload["contract_exporter"],
    }
    for set_id, seed in success_keys:
        directory = f"{payload['output_root']}/{set_id}/seed{seed}"
        expected_payload.update({f"{directory}/beatmap.osu", f"{directory}/sample.json"})
    if set(inventory) != expected_payload:
        raise CorpusIntegrityError("registered attrition receipt payload inventory is not exact")

    inventory_evidence = {
        payload["environment"]: evidence["environment_receipt_sha256"],
        payload["source_generation_manifest"]: evidence[
            "source_generation_manifest_sha256"
        ],
        payload["generation_log"]: evidence["generation_log_sha256"],
        payload["nbconvert_log"]: evidence["nbconvert_log_sha256"],
    }
    for relative, digest in inventory_evidence.items():
        if inventory[relative]["sha256"] != digest:
            raise CorpusIntegrityError(
                f"registered receipt inventory {relative} has the wrong evidence digest"
            )
    for key in success_keys:
        relative = f"{payload['output_root']}/{key[0]}/seed{key[1]}/beatmap.osu"
        if inventory[relative]["sha256"] != current_by_key[key]["output_sha256"]:
            raise CorpusIntegrityError(
                f"registered receipt inventory output digest differs for {key}"
            )

    local_receipt_payload = {
        payload["environment"]: provenance["environment"],
        payload["source_generation_manifest"]: provenance["source_generation_manifest"],
        payload["generation_log"]: provenance["generation_log"],
        payload["nbconvert_log"]: provenance["nbconvert_log"],
        payload["exporter"]: provenance["exporter"],
        payload["contract_exporter"]: provenance["contract_exporter"],
    }
    for receipt_relative, local_relative in local_receipt_payload.items():
        local_path = _registered_file(
            project_root, local_relative, f"registered retained payload {local_relative}"
        )
        entry = inventory[receipt_relative]
        if local_path.stat().st_size != entry["size"] or sha256_file(local_path) != entry[
            "sha256"
        ]:
            raise CorpusIntegrityError(
                f"registered retained payload differs from receipt: {local_relative}"
            )

    return {
        "failure_key": failure_key,
        "expected_error": expected_error,
        "expected_keys": expected_keys,
        "successful_record_count": policy["successful_record_count"],
    }


def _validate_current_remote_attrition(
    manifest: Mapping[str, Any],
    manifest_path: Path,
    project_root: Path,
    manifest_sha256: str,
) -> tuple[int, int] | None:
    """Authenticate one byte-registered current V32 remote attrition run."""

    claimed = manifest.get("remote_transfer")
    claimed_transfer = isinstance(claimed, Mapping)
    claimed_policy = claimed_transfer and isinstance(
        claimed.get("registered_attrition"), Mapping
    )
    registration = next(
        (
            item
            for item in CURRENT_REMOTE_ATTRITIONS
            if item.get("manifest_sha256") == manifest_sha256
        ),
        None,
    )
    if registration is None:
        if claimed_transfer:
            raise CorpusIntegrityError(
                f"remote current-generation manifest {manifest_path} is not in the closed registry"
            )
        return None

    context = f"registered current remote attrition {manifest_path}"
    expected_manifest = _registered_file(
        project_root, str(registration["manifest_path"]), f"{context} manifest"
    )
    if manifest_path.resolve() != expected_manifest:
        raise CorpusIntegrityError(f"{context} is not at the registered path")
    if not claimed_transfer or claimed.get("schema_version") != 2:
        raise CorpusIntegrityError(f"{context} has no v2 remote-transfer claim")

    transfer = claimed
    for field in (
        "archive_sha256",
        "original_manifest_sha256",
        "generation_log_sha256",
        "validation_receipt_sha256",
    ):
        if transfer.get(field) != registration[field]:
            raise CorpusIntegrityError(f"{context} {field} differs from the closed registry")
    counts = {
        "planned": int(registration["planned_record_count"]),
        "usable": int(registration["usable_record_count"]),
        "errors": int(registration["error_record_count"]),
    }
    failure = registration.get("failure")
    if failure is None:
        if claimed_policy:
            raise CorpusIntegrityError(f"{context} claims unexpected attrition")
        failure_key: tuple[int, int] | None = None
    else:
        if not claimed_policy or not isinstance(failure, Mapping):
            raise CorpusIntegrityError(f"{context} is missing registered attrition")
        expected_attrition = {
            "policy_id": registration["policy_id"],
            "counts": counts,
            "failure": {
                "set_id": int(failure["set_id"]),
                "seed": int(failure["seed"]),
                "error": str(failure["error"]),
            },
        }
        if transfer["registered_attrition"] != expected_attrition:
            raise CorpusIntegrityError(f"{context} registered_attrition payload drifted")
        failure_key = (int(failure["set_id"]), int(failure["seed"]))

    evidence_root = _registered_directory(
        project_root, str(registration["evidence_root"]), f"{context} evidence root"
    )
    evidence = {
        "original-generation-manifest.json": "original_manifest_sha256",
        "generation.log": "generation_log_sha256",
        "remote-validation.json": "validation_receipt_sha256",
    }
    for name, digest_field in evidence.items():
        path = evidence_root / name
        if not path.is_file() or sha256_file(path) != registration[digest_field]:
            raise CorpusIntegrityError(f"{context} retained {name} SHA-256 mismatch")

    source_manifest = _load_registered_json(
        evidence_root / "original-generation-manifest.json", f"{context} original manifest"
    )
    source_records = source_manifest.get("records")
    current_records = manifest.get("records")
    if not isinstance(source_records, list) or not isinstance(current_records, list):
        raise CorpusIntegrityError(f"{context} has no exact record arrays")
    planned_count = int(registration["planned_record_count"])
    if len(source_records) != planned_count or len(current_records) != planned_count:
        raise CorpusIntegrityError(
            f"{context} does not preserve all {planned_count} planned rows"
        )
    source_by_key = {
        _registered_record_key(row, f"{context} original row {index}"): row
        for index, row in enumerate(source_records)
        if isinstance(row, Mapping)
    }
    current_by_key = {
        _registered_record_key(row, f"{context} current row {index}"): row
        for index, row in enumerate(current_records)
        if isinstance(row, Mapping)
    }
    if len(source_by_key) != planned_count or set(source_by_key) != set(current_by_key):
        raise CorpusIntegrityError(f"{context} record keys differ from retained evidence")
    for key in source_by_key:
        source_row = dict(source_by_key[key])
        current_row = dict(current_by_key[key])
        if failure_key is not None and key == failure_key:
            if source_row != current_row or current_row != {
                "status": "error",
                "config": registration["config"],
                "source_revision": "current",
                "model_path": registration["model_path"],
                "model_revision": registration["model_revision"],
                "lora_adapter_name": None,
                "lora_path": None,
                "lora_revision": None,
                "lora_weight_sha256": None,
                "set_id": failure_key[0],
                "seed": failure_key[1],
                "error": str(failure["error"]),
            }:
                raise CorpusIntegrityError(f"{context} failure row differs from evidence")
            continue
        for field in ("reference", "audio", "output"):
            source_row.pop(field, None)
            current_row.pop(field, None)
        if source_row != current_row:
            raise CorpusIntegrityError(f"{context} row {key} differs from retained evidence")

    validation = _load_registered_json(
        evidence_root / "remote-validation.json", f"{context} validation receipt"
    )
    validation_kind = str(registration.get("validation_kind") or "stage")
    if validation_kind == "stage":
        valid_receipt = (
            validation.get("status") == registration["validation_status"]
            and validation.get("policy_id") == registration["policy_id"]
            and validation.get("manifest_sha256")
            == registration["original_manifest_sha256"]
            and validation.get("generation_log_sha256")
            == registration["generation_log_sha256"]
            and validation.get("counts") == counts
        )
    elif validation_kind == "aggregate_lora":
        descriptors = validation.get("manifests")
        role = registration.get("validation_role")
        matching = [
            item
            for item in descriptors
            if isinstance(item, Mapping) and item.get("role") == role
        ] if isinstance(descriptors, list) else []
        valid_receipt = (
            validation.get("schema_version") == 1
            and validation.get("status") == "verified_complete"
            and validation.get("verified_rows") == 80
            and len(matching) == 1
            and matching[0].get("sha256") == registration["original_manifest_sha256"]
        )
    else:
        raise CorpusIntegrityError(f"{context} has an unknown validation receipt kind")
    if not valid_receipt:
        raise CorpusIntegrityError(f"{context} retained validation receipt drifted")
    return failure_key


def verify_generation_manifests(
    paths: Iterable[Path],
    *,
    project_root: Path,
    path_prefix_maps: Sequence[tuple[str, str]] = (),
) -> list[dict[str, Any]]:
    """Validate successful generation rows and all files that establish lineage.

    Error/unknown rows are rejected rather than skipped.  This prevents a
    partially failed run from silently changing the training population.
    The exceptions are closed, byte-bound registrations rather than a general
    skip policy: the V32 pre-halfstep errored row and one V31 zero-object row.
    For V32,
    when the imported manifest carries the v2 ``cloud_transfer`` block, every
    retained evidence hash is re-authenticated and only the exact registered
    failure row is dropped after it has been matched byte-for-byte.  Any other
    error row, a missing/extra failure, or any altered evidence digest still
    fails closed.
    Returned dictionaries contain normalized ``_...`` fields used by corpus
    consumers; the original manifest fields remain intact.
    """

    verifier = _ArtifactVerifier(project_root, path_prefix_maps)
    verified: list[dict[str, Any]] = []
    global_keys: set[tuple[str, str, str, str, int, int]] = set()
    for manifest_path in _manifest_paths(paths):
        manifest = _load_manifest(manifest_path)
        manifest_sha = sha256_file(manifest_path)
        local_zero_object_key = _validate_v31_zero_object_attrition(
            manifest,
            manifest_path,
            project_root,
            manifest_sha,
            path_prefix_maps,
        )
        local_zero_object_consumed = False
        current_remote_attrition_key = _validate_current_remote_attrition(
            manifest,
            manifest_path,
            project_root,
            manifest_sha,
        )
        current_remote_attrition_consumed = False
        cloud_transfer = manifest.get("cloud_transfer")
        attrition_claimed = isinstance(cloud_transfer, Mapping) and (
            "registered_attrition" in cloud_transfer
        )
        attrition_failure_key: tuple[int, int] | None = None
        if attrition_claimed:
            attrition_result = _validate_registered_attrition(
                manifest,
                manifest_path,
                project_root,
                path_prefix_maps,
            )
            attrition_failure_key = attrition_result["failure_key"]
        config = str(manifest.get("config") or "").strip()
        generator = str(manifest.get("corpus_variant") or config).strip()
        if not config or not generator:
            raise CorpusIntegrityError(f"generation manifest has no config/corpus_variant: {manifest_path}")
        source_revision = _required_text(manifest, "source_revision", str(manifest_path))
        generator_repository = _required_text(
            manifest, "generator_repository", str(manifest_path)
        )
        generator_commit = _required_text(manifest, "generator_commit", str(manifest_path)).casefold()
        model_path = _required_text(manifest, "model_path", str(manifest_path))
        model_revision = _required_text(manifest, "model_revision", str(manifest_path)).casefold()
        raw_lora_values = {
            field: manifest.get(field)
            for field in ("lora_path", "lora_revision", "lora_weight_sha256")
        }
        lora_present = any(
            value is not None and str(value).strip() for value in raw_lora_values.values()
        )
        if lora_present:
            lora_path: str | None = _required_text(
                manifest, "lora_path", str(manifest_path)
            )
            lora_revision: str | None = _required_text(
                manifest, "lora_revision", str(manifest_path)
            ).casefold()
            lora_weight_sha256: str | None = _required_sha256(
                manifest, "lora_weight_sha256", str(manifest_path)
            )
            if not _REVISION_RE.fullmatch(lora_revision):
                raise CorpusIntegrityError(
                    f"generation manifest has no exact LoRA revision: {manifest_path}"
                )
        else:
            # Partial declarations, including a non-empty path with null identity,
            # must not collapse into a base-model lineage.
            if any(
                value is not None and not (isinstance(value, str) and not value.strip())
                for value in raw_lora_values.values()
            ):
                raise CorpusIntegrityError(
                    f"generation manifest has an incomplete LoRA identity: {manifest_path}"
                )
            lora_path = None
            lora_revision = None
            lora_weight_sha256 = None
        split = _required_text(manifest, "split", str(manifest_path))
        precision = _required_text(manifest, "precision", str(manifest_path))
        if not _REVISION_RE.fullmatch(generator_commit):
            raise CorpusIntegrityError(f"generation manifest has no exact generator commit: {manifest_path}")
        if not _REVISION_RE.fullmatch(model_revision):
            raise CorpusIntegrityError(f"generation manifest has no exact model revision: {manifest_path}")

        seed_difficulty_contract: dict[int, float] = {}
        if int(manifest["schema_version"]) >= 2:
            declared = manifest.get("seed_difficulties")
            if not isinstance(declared, list) or not declared:
                raise CorpusIntegrityError(
                    f"schema-v2 generation manifest has no seed_difficulties contract: {manifest_path}"
                )
            for contract_index, item in enumerate(declared):
                context = f"{manifest_path}: seed_difficulties record {contract_index}"
                if not isinstance(item, Mapping):
                    raise CorpusIntegrityError(f"{context} is not an object")
                seed = _integer(item.get("seed"), "seed", context)
                try:
                    difficulty = float(item.get("difficulty"))
                except (TypeError, ValueError) as exc:
                    raise CorpusIntegrityError(f"{context} has invalid difficulty") from exc
                if not math.isfinite(difficulty) or difficulty <= 0:
                    raise CorpusIntegrityError(f"{context} has invalid difficulty")
                if seed in seed_difficulty_contract:
                    raise CorpusIntegrityError(f"{context} duplicates seed {seed}")
                seed_difficulty_contract[seed] = difficulty
            declared_seeds = manifest.get("seeds")
            declared_difficulties = manifest.get("difficulties")
            if declared_seeds != list(seed_difficulty_contract):
                raise CorpusIntegrityError(f"schema-v2 seeds disagree with seed_difficulties: {manifest_path}")
            if not isinstance(declared_difficulties, list) or len(declared_difficulties) != len(
                seed_difficulty_contract
            ):
                raise CorpusIntegrityError(
                    f"schema-v2 difficulties disagree with seed_difficulties: {manifest_path}"
                )
            for observed, expected in zip(
                declared_difficulties, seed_difficulty_contract.values(), strict=True
            ):
                try:
                    observed_value = float(observed)
                except (TypeError, ValueError) as exc:
                    raise CorpusIntegrityError(
                        f"schema-v2 difficulties contain an invalid value: {manifest_path}"
                    ) from exc
                if not math.isclose(observed_value, expected, rel_tol=0.0, abs_tol=1e-12):
                    raise CorpusIntegrityError(
                        f"schema-v2 difficulties disagree with seed_difficulties: {manifest_path}"
                    )

        local_keys: set[tuple[int, int]] = set()
        for index, source_record in enumerate(manifest["records"]):
            record = dict(source_record)
            context = f"{manifest_path}: generation record {index}"
            status = str(record.get("status") or "")
            if attrition_claimed and status == "error":
                if (
                    int(_integer(record.get("set_id"), "set_id", context, positive=True)),
                    int(_integer(record.get("seed"), "seed", context)),
                ) == attrition_failure_key:
                    attrition_claimed = False
                    continue
                raise CorpusIntegrityError(
                    f"{context} is not the exact registered attrition failure"
                )
            if status == "error" and current_remote_attrition_key is not None:
                key = (
                    int(_integer(record.get("set_id"), "set_id", context, positive=True)),
                    int(_integer(record.get("seed"), "seed", context)),
                )
                if key == current_remote_attrition_key:
                    current_remote_attrition_consumed = True
                    continue
                raise CorpusIntegrityError(
                    f"{context} is not the exact registered current remote attrition failure"
                )
            if status not in _SUCCESS_STATUSES:
                raise CorpusIntegrityError(
                    f"{context} is not a completed generation row (status={status!r})"
                )
            set_id = _integer(record.get("set_id"), "set_id", context, positive=True)
            seed = _integer(record.get("seed"), "seed", context)
            key = (set_id, seed)
            if key in local_keys:
                raise CorpusIntegrityError(f"{context} duplicates set_id/seed {key}")
            local_keys.add(key)
            if key == local_zero_object_key:
                local_zero_object_consumed = True
                continue
            global_key = (
                generator,
                source_revision,
                model_revision,
                lora_revision or "",
                set_id,
                seed,
            )
            if global_key in global_keys:
                raise CorpusIntegrityError(f"{context} duplicates a generation lineage key")
            global_keys.add(global_key)

            try:
                difficulty = float(record.get("difficulty"))
            except (TypeError, ValueError) as exc:
                raise CorpusIntegrityError(f"{context} has an invalid difficulty") from exc
            if not math.isfinite(difficulty) or difficulty <= 0:
                raise CorpusIntegrityError(f"{context} has a non-positive/non-finite difficulty")
            if seed_difficulty_contract and (
                seed not in seed_difficulty_contract
                or not math.isclose(
                    difficulty,
                    seed_difficulty_contract[seed],
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
            ):
                raise CorpusIntegrityError(
                    f"{context} seed/difficulty disagrees with the schema-v2 contract"
                )
            if not isinstance(record.get("hitsounded"), bool):
                raise CorpusIntegrityError(f"{context} has no boolean hitsounded value")
            for field, expected in (
                ("config", config),
                ("source_revision", source_revision),
                ("model_path", model_path),
            ):
                observed = str(record.get(field) or "").strip()
                if observed != expected:
                    raise CorpusIntegrityError(
                        f"{context} {field} disagrees with manifest: {observed!r} != {expected!r}"
                    )
            for optional_field, expected in (
                ("model_revision", model_revision),
                ("generator_commit", generator_commit),
            ):
                if optional_field in record and str(record.get(optional_field) or "").casefold() != expected:
                    raise CorpusIntegrityError(
                        f"{context} {optional_field} disagrees with manifest"
                    )
            for optional_field, expected in (
                ("lora_path", lora_path),
                ("lora_revision", lora_revision),
                ("lora_weight_sha256", lora_weight_sha256),
            ):
                if optional_field not in record:
                    continue
                observed_value = record.get(optional_field)
                observed = (
                    str(observed_value).strip().casefold()
                    if observed_value is not None
                    else None
                )
                normalized_expected = (
                    expected.casefold() if isinstance(expected, str) else expected
                )
                if observed != normalized_expected:
                    raise CorpusIntegrityError(
                        f"{context} {optional_field} disagrees with manifest"
                    )
            output, output_sha = verifier.verify(record, "output", "output_sha256", context)
            reference, reference_sha = verifier.verify(
                record, "reference", "reference_sha256", context
            )
            audio, audio_sha = verifier.verify(record, "audio", "audio_sha256", context)
            generation_range = _interval(record.get("range_ms"), "range_ms", context, required=True)
            objects = _integer(record.get("objects"), "objects", context, positive=True)
            lineage = {
                "schema_version": 2,
                "kind": "generation",
                "manifest": {
                    "path": project_path_token(
                        project_root,
                        manifest_path,
                        "generation manifest",
                    ),
                    "sha256": manifest_sha,
                    "schema_version": int(manifest["schema_version"]),
                    "split": split,
                },
                "generator": {
                    "repository": generator_repository,
                    "commit": generator_commit,
                    "source_revision": source_revision,
                    "config": config,
                    "corpus_variant": generator,
                    "model_path": model_path,
                    "model_revision": model_revision,
                    "lora_path": lora_path,
                    "lora_revision": lora_revision,
                    "lora_weight_sha256": lora_weight_sha256,
                    "precision": precision,
                },
                "record": {
                    "status": status,
                    "set_id": set_id,
                    "seed": seed,
                    "difficulty": difficulty,
                    "hitsounded": bool(record["hitsounded"]),
                    "range_ms": list(generation_range or ()),
                    "objects": objects,
                },
                "artifacts": {
                    "output": {
                        "path": project_path_token(project_root, output, f"{context} output"),
                        "sha256": output_sha,
                    },
                    "reference": {
                        "path": project_path_token(project_root, reference, f"{context} reference"),
                        "sha256": reference_sha,
                    },
                    "audio": {
                        "path": project_path_token(project_root, audio, f"{context} audio"),
                        "sha256": audio_sha,
                    },
                },
            }
            record.update(
                {
                    "set_id": set_id,
                    "seed": seed,
                    "difficulty": difficulty,
                    "objects": objects,
                    "output_sha256": output_sha,
                    "reference_sha256": reference_sha,
                    "audio_sha256": audio_sha,
                    "_output_path": str(output),
                    "_reference_path": str(reference),
                    "_audio_path": str(audio),
                    "_range_ms": list(generation_range or ()),
                    "_generator": generator,
                    "_config": config,
                    "_source_revision": source_revision,
                    "_generator_repository": generator_repository,
                    "_generator_commit": generator_commit,
                    "_model_path": model_path,
                    "_model_revision": model_revision,
                    "_lora_path": lora_path,
                    "_lora_revision": lora_revision,
                    "_lora_weight_sha256": lora_weight_sha256,
                    "_manifest_path": str(manifest_path),
                    "_manifest_sha256": manifest_sha,
                    "_manifest_schema_version": int(manifest["schema_version"]),
                    "_manifest_split": split,
                    "_precision": precision,
                   "_generation_lineage": lineage,
                   "_generation_lineage_sha256": canonical_lineage_sha256(lineage),
               }
            )
            verified.append(record)
        if attrition_claimed:
            raise CorpusIntegrityError(
                f'registered attrition manifest {manifest_path} is missing the exact '
                f'failure row {attrition_failure_key}'
            )
        if local_zero_object_key is not None and not local_zero_object_consumed:
            raise CorpusIntegrityError(
                f"registered V31 attrition manifest {manifest_path} is missing "
                f"the exact zero-object row {local_zero_object_key}"
            )
        if (
            current_remote_attrition_key is not None
            and not current_remote_attrition_consumed
        ):
            raise CorpusIntegrityError(
                f"registered current remote attrition manifest {manifest_path} is missing "
                f"the exact error row {current_remote_attrition_key}"
            )
    return verified


def verify_stress_manifests(
    paths: Iterable[Path],
    *,
    project_root: Path,
    generation_records: Sequence[Mapping[str, Any]] | None = None,
    path_prefix_maps: Sequence[tuple[str, str]] = (),
) -> list[dict[str, Any]]:
    """Validate edited maps and bind each row to an exact generated parent."""

    requested = list(paths)
    if not requested:
        return []
    verifier = _ArtifactVerifier(project_root, path_prefix_maps)
    supplied_parents = list(generation_records or [])
    parent_by_identity: dict[tuple[int, int, str], list[Mapping[str, Any]]] = {}
    parent_signatures: dict[tuple[int, int, str], set[tuple[str, str, str]]] = {}

    def add_parents(records: Sequence[Mapping[str, Any]]) -> None:
        for parent in records:
            key = (
                _integer(parent.get("set_id"), "set_id", "verified generation parent", positive=True),
                _integer(parent.get("seed"), "seed", "verified generation parent"),
                str(parent.get("output_sha256") or "").casefold(),
            )
            signature = (
                str(parent.get("_manifest_sha256") or ""),
                str(parent.get("_generator") or parent.get("config") or ""),
                str(parent.get("_model_revision") or ""),
            )
            signatures = parent_signatures.setdefault(key, set())
            if signature in signatures:
                continue
            signatures.add(signature)
            parent_by_identity.setdefault(key, []).append(parent)

    add_parents(supplied_parents)
    verified: list[dict[str, Any]] = []
    seen_manifests: set[Path] = set()
    for raw_manifest_path in requested:
        manifest_path = raw_manifest_path.resolve()
        if manifest_path in seen_manifests:
            raise CorpusIntegrityError(f"the same stress manifest was supplied more than once: {manifest_path}")
        seen_manifests.add(manifest_path)
        manifest = _load_manifest(manifest_path)
        manifest_sha = sha256_file(manifest_path)

        parent_path_value = manifest.get("parent_generation_manifest")
        if int(manifest["schema_version"]) >= 2 and not parent_path_value:
            raise CorpusIntegrityError(
                f"schema-v2 stress manifest has no parent_generation_manifest: {manifest_path}"
            )
        if parent_path_value:
            parent_path = _resolve(
                project_root,
                parent_path_value,
                str(manifest_path),
                path_prefix_maps,
            )
            expected_parent_sha = _required_sha256(
                manifest, "parent_generation_manifest_sha256", str(manifest_path)
            )
            if not parent_path.is_file():
                raise FileNotFoundError(parent_path)
            actual_parent_sha = sha256_file(parent_path)
            if actual_parent_sha != expected_parent_sha:
                raise CorpusIntegrityError(
                    f"stress parent manifest SHA-256 mismatch: {manifest_path}"
                )
            add_parents(
                verify_generation_manifests(
                    [parent_path],
                    project_root=project_root,
                    path_prefix_maps=path_prefix_maps,
                )
            )

        local_keys: set[tuple[str, str, int, int]] = set()
        for index, source_record in enumerate(manifest["records"]):
            record = dict(source_record)
            context = f"{manifest_path}: stress record {index}"
            generator = _required_text(record, "generator", context)
            variant = _required_text(record, "variant", context)
            set_id = _integer(record.get("set_id"), "set_id", context, positive=True)
            seed = _integer(record.get("seed"), "seed", context)
            key = (generator, variant, set_id, seed)
            if key in local_keys:
                raise CorpusIntegrityError(f"{context} duplicates generator/variant/set/seed {key}")
            local_keys.add(key)

            source, source_sha = verifier.verify(record, "source", "source_sha256", context)
            output, output_sha = verifier.verify(record, "output", "output_sha256", context)
            candidates = parent_by_identity.get((set_id, seed, source_sha), [])
            if not candidates:
                raise CorpusIntegrityError(
                    f"{context} is not bound to a verified generation parent with the same set/seed/source SHA"
                )
            matching_generator = [
                parent
                for parent in candidates
                if generator
                in {
                    str(parent.get("_generator") or ""),
                    str(parent.get("config") or ""),
                }
            ]
            if not matching_generator:
                raise CorpusIntegrityError(
                    f"{context} generator does not agree with its verified generation parent"
                )
            if len(matching_generator) != 1:
                raise CorpusIntegrityError(f"{context} has an ambiguous verified generation parent")
            parent = matching_generator[0]
            interval = _interval(record.get("interval_ms"), "interval_ms", context, required=False)
            objects = _integer(record.get("objects"), "objects", context, positive=True)
            stress_lineage = {
                "schema_version": 2,
                "kind": "stress",
                "manifest": {
                    "path": project_path_token(
                        project_root,
                        manifest_path,
                        "stress manifest",
                    ),
                    "sha256": manifest_sha,
                    "schema_version": int(manifest["schema_version"]),
                    "split": manifest.get("split"),
                },
                "record": {
                    "generator": generator,
                    "variant": variant,
                    "set_id": set_id,
                    "seed": seed,
                    "interval_ms": list(interval) if interval else None,
                    "objects": objects,
                },
                "artifacts": {
                    "source": {
                        "path": project_path_token(project_root, source, f"{context} source"),
                        "sha256": source_sha,
                    },
                    "output": {
                        "path": project_path_token(project_root, output, f"{context} output"),
                        "sha256": output_sha,
                    },
                },
                "parent_generation_lineage_sha256": str(
                    parent.get("_generation_lineage_sha256") or ""
                ),
            }
            if not _SHA256_RE.fullmatch(stress_lineage["parent_generation_lineage_sha256"]):
                raise CorpusIntegrityError(f"{context} parent has no canonical generation lineage")
            record.update(
                {
                    "set_id": set_id,
                    "seed": seed,
                    "objects": objects,
                    "source_sha256": source_sha,
                    "output_sha256": output_sha,
                    "_source_path": str(source),
                    "_output_path": str(output),
                    "_interval_ms": list(interval) if interval else None,
                    "_parent_generation_record": dict(parent),
                    "_manifest_path": str(manifest_path),
                    "_manifest_sha256": manifest_sha,
                    "_manifest_schema_version": int(manifest["schema_version"]),
                    "_source_split": manifest.get("split"),
                    "_stress_lineage": stress_lineage,
                    "_stress_lineage_sha256": canonical_lineage_sha256(stress_lineage),
                }
            )
            verified.append(record)
    return verified
