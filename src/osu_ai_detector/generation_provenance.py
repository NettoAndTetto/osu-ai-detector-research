"""Corpus locks and training-time validation for canonical generation lineage.

Canonical lineage objects and their digests are owned by
``corpus_integrity``.  This module deliberately does not define a second
encoding; it pins those shared objects in an external lock and revalidates
extractor rows immediately before fitting.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .corpus_integrity import (
    canonical_lineage_sha256,
    verify_generation_manifests,
    verify_stress_manifests,
)


CORPUS_LOCK_SCHEMA = "osu-ai-detector.generation-corpus-lock/v2"
EXTRACTION_ROW_SCHEMA = 1


class GenerationProvenanceError(ValueError):
    """Raised when generated-corpus provenance is incomplete or inconsistent."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha(value: Any, context: str) -> str:
    digest = str(value or "").strip().casefold()
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise GenerationProvenanceError(f"{context} must be a SHA-256")
    return digest


def _text(value: Any, context: str) -> str:
    result = str(value or "").strip()
    if not result:
        raise GenerationProvenanceError(f"{context} is required")
    return result


def _json_object(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    try:
        value = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GenerationProvenanceError(f"could not read JSON {resolved}: {exc}") from exc
    if not isinstance(value, dict):
        raise GenerationProvenanceError(f"JSON value must be an object: {resolved}")
    return value


def load_generation_entries(
    paths: Iterable[Path],
    *,
    project_root: Path,
    path_prefix_maps: Sequence[tuple[str, str]] = (),
) -> list[dict[str, Any]]:
    requested = [Path(path).resolve() for path in paths]
    if not requested:
        return []
    entries = []
    for record in verify_generation_manifests(
        requested,
        project_root=project_root,
        path_prefix_maps=path_prefix_maps,
    ):
        lineage = record.get("_generation_lineage")
        digest = _sha(record.get("_generation_lineage_sha256"), "generation lineage digest")
        if not isinstance(lineage, Mapping) or canonical_lineage_sha256(lineage) != digest:
            raise GenerationProvenanceError("shared generation lineage is missing or non-canonical")
        entries.append({"record": dict(record), "lineage": dict(lineage), "lineage_sha256": digest})
    return entries


def load_stress_entries(
    paths: Iterable[Path],
    *,
    project_root: Path,
    path_prefix_maps: Sequence[tuple[str, str]] = (),
) -> list[dict[str, Any]]:
    requested = [Path(path).resolve() for path in paths]
    if not requested:
        return []
    entries = []
    for record in verify_stress_manifests(
        requested,
        project_root=project_root,
        path_prefix_maps=path_prefix_maps,
    ):
        lineage = record.get("_stress_lineage")
        digest = _sha(record.get("_stress_lineage_sha256"), "stress lineage digest")
        if not isinstance(lineage, Mapping) or canonical_lineage_sha256(lineage) != digest:
            raise GenerationProvenanceError("shared stress lineage is missing or non-canonical")
        entries.append({"record": dict(record), "lineage": dict(lineage), "lineage_sha256": digest})
    return entries


def _manifest_binding(lineage: Mapping[str, Any]) -> dict[str, str]:
    manifest = lineage.get("manifest")
    if not isinstance(manifest, Mapping):
        raise GenerationProvenanceError("canonical lineage has no manifest object")
    return {
        "kind": _text(lineage.get("kind"), "lineage kind"),
        "path": _text(manifest.get("path"), "lineage manifest path"),
        "sha256": _sha(manifest.get("sha256"), "lineage manifest sha256"),
    }


def _resolve_project_path(project_root: Path, value: Any, context: str) -> Path:
    token = _text(value, context)
    prefix = "project://"
    if token.startswith("file://"):
        external = token[len("file://"):]
        if not external:
            raise GenerationProvenanceError(f"{context} has an empty file:// path")
        return Path(external).resolve()
    if not token.startswith(prefix):
        raise GenerationProvenanceError(
            f"{context} must use a project:// or explicit file:// token"
        )
    relative = token[len(prefix):]
    if (
        not relative
        or relative.startswith("/")
        or "\\" in relative
        or "//" in relative
        or any(part in {"", ".", ".."} for part in relative.split("/"))
    ):
        raise GenerationProvenanceError(f"{context} has an unsafe project:// path")
    root = project_root.resolve()
    resolved = (root / relative).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise GenerationProvenanceError(f"{context} escapes the project root") from exc
    return resolved


def create_corpus_lock(
    *,
    generation_manifests: Iterable[Path],
    stress_manifests: Iterable[Path] = (),
    project_root: Path,
) -> dict[str, Any]:
    entries = [
        *load_generation_entries(generation_manifests, project_root=project_root),
        *load_stress_entries(stress_manifests, project_root=project_root),
    ]
    if not entries:
        raise GenerationProvenanceError("a generation corpus lock cannot be empty")
    lineages: dict[str, dict[str, Any]] = {}
    manifests: dict[tuple[str, str], dict[str, str]] = {}

    def add(lineage: Mapping[str, Any], digest: Any) -> None:
        normalized = _sha(digest, "lineage digest")
        if canonical_lineage_sha256(lineage) != normalized:
            raise GenerationProvenanceError("lineage digest disagrees with shared canonical encoding")
        previous = lineages.get(normalized)
        if previous is not None and previous != lineage:
            raise GenerationProvenanceError("lineage digest collision")
        lineages[normalized] = dict(lineage)
        binding = _manifest_binding(lineage)
        manifests[(binding["path"], binding["sha256"])] = binding

    for entry in entries:
        add(entry["lineage"], entry["lineage_sha256"])
        if entry["lineage"].get("kind") == "stress":
            parent = entry["record"].get("_parent_generation_record")
            if not isinstance(parent, Mapping):
                raise GenerationProvenanceError("stress entry has no verified generation parent")
            parent_lineage = parent.get("_generation_lineage")
            if not isinstance(parent_lineage, Mapping):
                raise GenerationProvenanceError("stress parent has no canonical generation lineage")
            add(parent_lineage, parent.get("_generation_lineage_sha256"))

    return {
        "schema_version": CORPUS_LOCK_SCHEMA,
        "policy": (
            "Exact manifest and canonical lineage allowlist. Fitting revalidates current manifest, chart, "
            "reference and audio bytes before accepting an extractor row."
        ),
        "path_identity": (
            "project:// relative paths for production; explicit file:// is machine-bound "
            "and reserved for external research/test fixtures"
        ),
        "manifests": sorted(manifests.values(), key=lambda item: (item["path"], item["sha256"], item["kind"])),
        "lineages": {digest: lineages[digest] for digest in sorted(lineages)},
    }


def write_corpus_lock(path: Path, value: Mapping[str, Any]) -> None:
    resolved = path.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")
    try:
        with resolved.open("xb") as handle:
            handle.write(payload)
    except FileExistsError as exc:
        try:
            existing = resolved.read_bytes()
        except OSError as read_exc:
            raise GenerationProvenanceError(
                f"could not audit existing generation corpus lock: {resolved}"
            ) from read_exc
        if existing != payload:
            raise GenerationProvenanceError(
                f"refusing to overwrite immutable generation corpus lock: {resolved}"
            ) from exc


def load_corpus_lock(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    resolved = path.resolve()
    value = _json_object(resolved)
    if value.get("schema_version") != CORPUS_LOCK_SCHEMA:
        raise GenerationProvenanceError(f"unsupported generation corpus lock: {resolved}")
    manifests = value.get("manifests")
    lineages = value.get("lineages")
    if not isinstance(manifests, list) or not isinstance(lineages, dict) or not lineages:
        raise GenerationProvenanceError("corpus lock requires non-empty manifests and lineages")
    manifest_keys: set[tuple[str, str]] = set()
    for index, item in enumerate(manifests):
        if not isinstance(item, Mapping):
            raise GenerationProvenanceError(f"corpus lock manifest {index} is not an object")
        key = (
            _text(item.get("path"), f"corpus lock manifest {index}.path"),
            _sha(item.get("sha256"), f"corpus lock manifest {index}.sha256"),
        )
        if key in manifest_keys:
            raise GenerationProvenanceError("corpus lock contains duplicate manifest bindings")
        manifest_keys.add(key)
    for digest, lineage in lineages.items():
        normalized = _sha(digest, "corpus lock lineage key")
        if not isinstance(lineage, Mapping) or canonical_lineage_sha256(lineage) != normalized:
            raise GenerationProvenanceError(f"corpus lock lineage {digest} is not canonical")
        binding = _manifest_binding(lineage)
        if (binding["path"], binding["sha256"]) not in manifest_keys:
            raise GenerationProvenanceError("corpus lock lineage references an unpinned manifest")
        if lineage.get("kind") == "stress":
            parent_digest = _sha(
                lineage.get("parent_generation_lineage_sha256"),
                "stress parent generation lineage digest",
            )
            if parent_digest not in lineages:
                raise GenerationProvenanceError("stress lineage parent is absent from corpus lock")
    return value, {
        "path": str(resolved),
        "sha256": sha256_file(resolved),
        "schema_version": CORPUS_LOCK_SCHEMA,
        "manifest_count": len(manifest_keys),
        "lineage_count": len(lineages),
    }


def verify_corpus_lock_current_bytes(
    path: Path,
    *,
    project_root: Path,
    path_prefix_maps: Sequence[tuple[str, str]] = (),
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Rebuild every locked lineage from current manifest/artifact bytes."""

    lock, audit = load_corpus_lock(path)
    generation_paths: list[Path] = []
    stress_paths: list[Path] = []
    for item in lock["manifests"]:
        target = _resolve_project_path(
            project_root,
            item["path"],
            "corpus lock manifest path",
        )
        if item.get("kind") == "generation":
            generation_paths.append(target)
        elif item.get("kind") == "stress":
            stress_paths.append(target)
        else:
            raise GenerationProvenanceError("corpus lock contains an unsupported manifest kind")
    current_entries = [
        *load_generation_entries(
            generation_paths,
            project_root=project_root,
            path_prefix_maps=path_prefix_maps,
        ),
        *load_stress_entries(
            stress_paths,
            project_root=project_root,
            path_prefix_maps=path_prefix_maps,
        ),
    ]
    current = {entry["lineage_sha256"]: entry["lineage"] for entry in current_entries}
    locked = lock["lineages"]
    if current != locked:
        missing = sorted(set(locked) - set(current))
        unexpected = sorted(set(current) - set(locked))
        changed = sorted(
            digest for digest in set(current) & set(locked) if current[digest] != locked[digest]
        )
        raise GenerationProvenanceError(
            "current corpus differs from generation lock "
            f"(missing={missing[:3]}, unexpected={unexpected[:3]}, changed={changed[:3]})"
        )
    return lock, audit | {
        "current_bytes_revalidated": True,
        "revalidated_lineages": len(current),
    }


def validate_lineage_in_lock(
    lineage: Mapping[str, Any],
    digest: Any,
    lock: Mapping[str, Any],
) -> str:
    normalized = _sha(digest, "generation_lineage_sha256")
    if canonical_lineage_sha256(lineage) != normalized:
        raise GenerationProvenanceError("lineage object does not match its shared canonical digest")
    locked = lock.get("lineages")
    if not isinstance(locked, Mapping) or locked.get(normalized) != lineage:
        raise GenerationProvenanceError("lineage is absent from or differs from the corpus lock")
    return normalized


class SampleProvenanceVerifier:
    """Revalidate extractor samples against current bytes and a corpus lock."""

    def __init__(
        self,
        *,
        project_root: Path,
        corpus_lock_path: Path,
        path_prefix_maps: Sequence[tuple[str, str]] = (),
    ) -> None:
        self.project_root = project_root.resolve()
        self.path_prefix_maps = tuple(path_prefix_maps)
        self.lock, self.lock_audit = verify_corpus_lock_current_bytes(
            corpus_lock_path,
            project_root=self.project_root,
            path_prefix_maps=self.path_prefix_maps,
        )
        self._current_entries: dict[str, dict[str, Any]] = {}
        self._loaded_manifests: set[tuple[str, str]] = set()

    def _load_current(self, lineage: Mapping[str, Any]) -> None:
        binding = _manifest_binding(lineage)
        key = (binding["path"], binding["kind"])
        if key in self._loaded_manifests:
            return
        path = _resolve_project_path(
            self.project_root,
            binding["path"],
            "lineage manifest path",
        )
        if not path.is_file() or sha256_file(path) != binding["sha256"]:
            raise GenerationProvenanceError(f"generation manifest changed after extraction: {path}")
        if binding["kind"] == "generation":
            entries = load_generation_entries(
                [path],
                project_root=self.project_root,
                path_prefix_maps=self.path_prefix_maps,
            )
        elif binding["kind"] == "stress":
            entries = load_stress_entries(
                [path],
                project_root=self.project_root,
                path_prefix_maps=self.path_prefix_maps,
            )
        else:
            raise GenerationProvenanceError("lineage kind must be generation or stress")
        for entry in entries:
            self._current_entries[entry["lineage_sha256"]] = entry
        self._loaded_manifests.add(key)

    def _same_path(self, first: Any, second: Any) -> bool:
        def resolve(value: Any) -> Path:
            text = str(value or "")
            if text.startswith(("project://", "file://")):
                return _resolve_project_path(self.project_root, text, "sample path")
            return Path(text).resolve()

        return resolve(first) == resolve(second)

    def verify_sample(self, sample: Mapping[str, Any]) -> dict[str, Any] | None:
        label = str(sample.get("label") or "").strip().casefold()
        requires = label in {"generated", "human_paired"}
        lineage = sample.get("generation_provenance")
        digest = sample.get("generation_lineage_sha256")
        role = str(sample.get("generation_provenance_role") or "")
        if not requires and lineage is None and digest is None:
            return None
        if not isinstance(lineage, Mapping):
            raise GenerationProvenanceError(f"{label or 'sample'} row has no canonical generation provenance")
        normalized = validate_lineage_in_lock(lineage, digest, self.lock)
        self._load_current(lineage)
        current = self._current_entries.get(normalized)
        if current is None or current["lineage"] != lineage:
            raise GenerationProvenanceError("lineage no longer matches current manifest/artifact bytes")

        kind = str(lineage.get("kind") or "")
        if kind == "generation":
            if role not in {"generated_output", "paired_reference"}:
                raise GenerationProvenanceError("generation provenance role is invalid")
            if (role == "generated_output") != (label == "generated"):
                raise GenerationProvenanceError("generation provenance role disagrees with label")
            record = lineage["record"]
            expected_chart = lineage["artifacts"]["output" if role == "generated_output" else "reference"]
            expected_audio = lineage["artifacts"]["audio"]
            expected_interval = record["range_ms"]
            expected_generator = lineage["generator"]["corpus_variant"]
            expected_difficulty = record["difficulty"]
            expected_status = record["status"]
            generator_details = lineage["generator"]
            expected_reference = lineage["artifacts"]["reference"]
            expected_source_split = lineage["manifest"]["split"]
            expected_manifest_schema = lineage["manifest"]["schema_version"]
            expected_parent = None
        elif kind == "stress":
            if role != "stress_output" or label != "generated":
                raise GenerationProvenanceError("stress provenance role disagrees with label")
            record = lineage["record"]
            parent_digest = _sha(
                lineage.get("parent_generation_lineage_sha256"),
                "stress parent generation lineage digest",
            )
            parent = self.lock["lineages"].get(parent_digest)
            if not isinstance(parent, Mapping):
                raise GenerationProvenanceError("stress parent generation lineage is absent from lock")
            expected_chart = lineage["artifacts"]["output"]
            expected_audio = parent["artifacts"]["audio"]
            expected_interval = record["interval_ms"] or parent["record"]["range_ms"]
            expected_generator = f"{record['generator']}:{record['variant']}"
            expected_difficulty = parent["record"]["difficulty"]
            expected_status = "derived"
            generator_details = parent["generator"]
            expected_reference = parent["artifacts"]["reference"]
            expected_source_split = lineage["manifest"]["split"]
            expected_manifest_schema = lineage["manifest"]["schema_version"]
            expected_parent = parent
        else:
            raise GenerationProvenanceError("unsupported canonical lineage kind")

        expected_values = {
            "set_id": int(record["set_id"]),
            "seed": int(record["seed"]),
            "generator": str(expected_generator),
            "chart_sha256": str(expected_chart["sha256"]),
            "audio_sha256": str(expected_audio["sha256"]),
            "start_ms": int(expected_interval[0]),
            "end_ms": int(expected_interval[1]),
            "difficulty": float(expected_difficulty),
            "generation_status": str(expected_status),
            "source_split": str(expected_source_split),
            "manifest_schema_version": int(expected_manifest_schema),
            "source_revision": str(generator_details["source_revision"]),
            "generator_commit": str(generator_details["commit"]),
            "config": str(generator_details["config"]),
            "model_path": str(generator_details["model_path"]),
            "model_revision": str(generator_details["model_revision"]),
            "lora_path": generator_details.get("lora_path"),
            "lora_revision": generator_details.get("lora_revision"),
            "lora_weight_sha256": generator_details.get("lora_weight_sha256"),
            "hitsounded": bool(parent["record"]["hitsounded"] if kind == "stress" else record["hitsounded"]),
            "reference_sha256": str(expected_reference["sha256"]),
        }
        for integer_field in ("set_id", "seed", "start_ms", "end_ms", "manifest_schema_version"):
            value = sample.get(integer_field)
            if isinstance(value, bool) or not isinstance(value, int):
                raise GenerationProvenanceError(f"sample {integer_field} must be a JSON integer")
        if isinstance(sample.get("difficulty"), bool) or not isinstance(sample.get("difficulty"), (int, float)):
            raise GenerationProvenanceError("sample difficulty must be numeric")
        if not isinstance(sample.get("hitsounded"), bool):
            raise GenerationProvenanceError("sample hitsounded must be boolean")
        observed_values = {
            "set_id": int(sample.get("set_id")),
            "seed": int(sample.get("seed")),
            "generator": str(sample.get("generator") or ""),
            "chart_sha256": str(sample.get("chart_sha256") or "").casefold(),
            "audio_sha256": str(sample.get("audio_sha256") or "").casefold(),
            "start_ms": int(sample.get("start_ms")),
            "end_ms": int(sample.get("end_ms")),
            "difficulty": float(sample.get("difficulty")),
            "generation_status": str(sample.get("generation_status") or ""),
            "source_split": str(sample.get("source_split") or ""),
            "manifest_schema_version": int(sample.get("manifest_schema_version")),
            "source_revision": str(sample.get("source_revision") or ""),
            "generator_commit": str(sample.get("generator_commit") or ""),
            "config": str(sample.get("config") or ""),
            "model_path": str(sample.get("model_path") or ""),
            "model_revision": str(sample.get("model_revision") or ""),
            "lora_path": sample.get("lora_path"),
            "lora_revision": sample.get("lora_revision"),
            "lora_weight_sha256": sample.get("lora_weight_sha256"),
            "hitsounded": bool(sample.get("hitsounded")),
            "reference_sha256": str(sample.get("reference_sha256") or "").casefold(),
        }
        for field, expected in expected_values.items():
            if observed_values[field] != expected:
                raise GenerationProvenanceError(f"sample {field} disagrees with canonical lineage")
        if not self._same_path(sample.get("chart"), expected_chart["path"]):
            raise GenerationProvenanceError("sample chart path disagrees with canonical lineage")
        if not self._same_path(sample.get("audio"), expected_audio["path"]):
            raise GenerationProvenanceError("sample audio path disagrees with canonical lineage")
        if not self._same_path(sample.get("reference"), expected_reference["path"]):
            raise GenerationProvenanceError("sample reference path disagrees with canonical lineage")
        manifest = lineage["manifest"]
        if not self._same_path(sample.get("source_manifest"), manifest["path"]):
            raise GenerationProvenanceError("sample manifest path disagrees with canonical lineage")
        if str(sample.get("source_manifest_sha256") or "").casefold() != manifest["sha256"]:
            raise GenerationProvenanceError("sample manifest SHA disagrees with canonical lineage")
        if expected_parent is not None:
            parent_manifest = expected_parent["manifest"]
            if not self._same_path(sample.get("parent_generation_manifest"), parent_manifest["path"]):
                raise GenerationProvenanceError("stress parent manifest path disagrees with canonical lineage")
            if str(sample.get("parent_generation_manifest_sha256") or "").casefold() != parent_manifest["sha256"]:
                raise GenerationProvenanceError("stress parent manifest SHA disagrees with canonical lineage")
            if str(sample.get("parent_generation_lineage_sha256") or "").casefold() != parent_digest:
                raise GenerationProvenanceError("stress parent lineage digest disagrees with canonical lineage")
        return {"lineage_sha256": normalized, "lineage": dict(lineage), "role": role}


def validate_extractor_row_binding(row: Mapping[str, Any], sample: Mapping[str, Any]) -> None:
    """Require immutable fields emitted by the official white-box extractor."""

    if row.get("schema_version") != EXTRACTION_ROW_SCHEMA:
        raise GenerationProvenanceError("generated extractor row has the wrong schema")
    base = _sha(row.get("base_extraction_fingerprint"), "base_extraction_fingerprint")
    bound = _sha(row.get("extraction_fingerprint"), "extraction_fingerprint")
    if base == bound:
        raise GenerationProvenanceError("generated extractor row lacks a checkpoint-bound fingerprint")
    checkpoint = _text(row.get("checkpoint"), "extractor checkpoint")
    resolved = row.get("resolved_checkpoint_identities")
    result = row.get("result")
    if not isinstance(resolved, Mapping) or not isinstance(result, Mapping):
        raise GenerationProvenanceError("generated extractor row lacks resolved checkpoint identities")
    if set(resolved) != {checkpoint}:
        raise GenerationProvenanceError(
            "generated extractor row must bind exactly its requested checkpoint"
        )
    entries = result.get("checkpoints")
    if not isinstance(entries, list) or len(entries) != 1 or not isinstance(entries[0], Mapping):
        raise GenerationProvenanceError("generated extractor row must contain exactly one checkpoint result")
    entry = entries[0]
    if str(entry.get("checkpoint") or "").casefold() != checkpoint.casefold():
        raise GenerationProvenanceError("extractor checkpoint disagrees with result checkpoint")
    identity = entry.get("checkpoint_identity")
    if not isinstance(identity, Mapping) or resolved.get(checkpoint) != identity:
        raise GenerationProvenanceError("resolved checkpoint identity disagrees with result")
    _sha(identity.get("identity_sha256"), "checkpoint identity_sha256")
    if str(sample.get("label") or "").casefold() in {"generated", "human_paired"}:
        _sha(sample.get("generation_lineage_sha256"), "generation_lineage_sha256")
