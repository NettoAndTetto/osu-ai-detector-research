"""Fail-closed validation for label-symmetric paired-human transforms."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .corpus_integrity import (
    CorpusIntegrityError,
    sha256_file,
    verify_generation_manifests,
)
from .parser import parse_beatmap


TRANSFORMS = (
    "identity_stripped_no_bom",
    "editor_reserialized",
    "coordinates_edited_30pct",
    "coordinates_edited_70pct",
    "coordinate_time_hitsound_edit",
    "global_reflect_x",
)


def _resolve(
    root: Path,
    value: object,
    context: str,
    path_prefix_maps: Sequence[tuple[str, str]] = (),
) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise CorpusIntegrityError(f"{context} has no path")
    normalized = value.replace("\\", "/")
    folded = normalized.casefold()
    for source, destination in path_prefix_maps:
        normalized_source = source.replace("\\", "/").rstrip("/")
        folded_source = normalized_source.casefold()
        if folded == folded_source or folded.startswith(folded_source + "/"):
            suffix = normalized[len(normalized_source) :].lstrip("/")
            return (Path(destination) / suffix).resolve()
    path = Path(normalized)
    return (path if path.is_absolute() else root / path).resolve()


def verify_human_stress_manifest(
    path: Path,
    *,
    project_root: Path,
    path_prefix_maps: Sequence[tuple[str, str]] = (),
) -> list[dict[str, Any]]:
    root = project_root.resolve()
    manifest_path = path.resolve()
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CorpusIntegrityError(f"invalid paired-human stress manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise CorpusIntegrityError("unsupported paired-human stress manifest schema")
    if manifest.get("kind") != "paired_human_stress":
        raise CorpusIntegrityError("manifest is not a paired-human stress corpus")
    if manifest.get("serialization_policy") != "all variants written UTF-8 without BOM":
        raise CorpusIntegrityError("paired-human serialization policy drifted")
    if manifest.get("transforms") != list(TRANSFORMS):
        raise CorpusIntegrityError("paired-human transform contract drifted")

    parents_declared = manifest.get("generation_manifests")
    if not isinstance(parents_declared, list) or len(parents_declared) != 3:
        raise CorpusIntegrityError("paired-human corpus must bind three generation manifests")
    parent_paths: list[Path] = []
    for index, item in enumerate(parents_declared):
        if not isinstance(item, Mapping):
            raise CorpusIntegrityError(f"paired-human parent {index} is not an object")
        parent = _resolve(
            root,
            item.get("path"),
            f"paired-human parent {index}",
            path_prefix_maps,
        )
        expected = str(item.get("sha256") or "").casefold()
        if not parent.is_file() or sha256_file(parent) != expected:
            raise CorpusIntegrityError(f"paired-human parent {index} SHA-256 mismatch")
        parent_paths.append(parent)
    generation = verify_generation_manifests(
        parent_paths,
        project_root=root,
        path_prefix_maps=path_prefix_maps,
    )
    parent_by_lineage = {
        str(record["_generation_lineage_sha256"]): record for record in generation
    }

    records = manifest.get("records")
    if not isinstance(records, list) or len(records) != 40 * len(TRANSFORMS):
        raise CorpusIntegrityError("paired-human corpus must contain exactly 240 records")
    seen: set[tuple[int, str]] = set()
    verified: list[dict[str, Any]] = []
    output_root = (root / "data/paired_v3/human_stress/paired-v3").resolve()
    for index, raw in enumerate(records):
        context = f"{manifest_path}: paired-human record {index}"
        if not isinstance(raw, Mapping):
            raise CorpusIntegrityError(f"{context} is not an object")
        record = dict(raw)
        if record.get("label") != "human":
            raise CorpusIntegrityError(f"{context} has a non-human label")
        set_id = record.get("set_id")
        if isinstance(set_id, bool) or not isinstance(set_id, int) or set_id <= 0:
            raise CorpusIntegrityError(f"{context} has an invalid set_id")
        variant = record.get("variant")
        if variant not in TRANSFORMS or (set_id, variant) in seen:
            raise CorpusIntegrityError(f"{context} has an invalid or duplicate transform")
        seen.add((set_id, variant))
        lineage_sha = str(record.get("parent_generation_lineage_sha256") or "")
        parent = parent_by_lineage.get(lineage_sha)
        if parent is None or int(parent["set_id"]) != set_id:
            raise CorpusIntegrityError(f"{context} has no exact generation parent")
        for field, expected in (
            ("source_sha256", parent["reference_sha256"]),
            ("parent_generation_manifest_sha256", parent["_manifest_sha256"]),
            ("interval_ms", parent["_range_ms"]),
        ):
            if record.get(field) != expected:
                raise CorpusIntegrityError(f"{context} {field} differs from its parent")
        source = _resolve(root, record.get("source"), context, path_prefix_maps)
        if source != Path(parent["_reference_path"]).resolve() or sha256_file(source) != record[
            "source_sha256"
        ]:
            raise CorpusIntegrityError(f"{context} source identity mismatch")
        parent_manifest = _resolve(
            root,
            record.get("parent_generation_manifest"),
            context,
            path_prefix_maps,
        )
        if parent_manifest != Path(parent["_manifest_path"]).resolve():
            raise CorpusIntegrityError(f"{context} parent manifest path mismatch")
        output = _resolve(root, record.get("output"), context, path_prefix_maps)
        expected_output = (output_root / str(set_id) / f"{variant}.osu").resolve()
        if output != expected_output or not output.is_file():
            raise CorpusIntegrityError(f"{context} output path mismatch")
        if output.read_bytes().startswith(b"\xef\xbb\xbf") or record.get("utf8_bom") is not False:
            raise CorpusIntegrityError(f"{context} violates the no-BOM contract")
        output_sha = str(record.get("output_sha256") or "").casefold()
        if sha256_file(output) != output_sha:
            raise CorpusIntegrityError(f"{context} output SHA-256 mismatch")
        parsed = parse_beatmap(output)
        if parsed.mode != 0 or parsed.object_count <= 0 or record.get("objects") != parsed.object_count:
            raise CorpusIntegrityError(f"{context} parsed object contract mismatch")
        record.update(
            {
                "_output_path": str(output),
                "_source_path": str(source),
                "_interval_ms": list(parent["_range_ms"]),
                "_group": f"set:{set_id}",
                "_manifest_path": str(manifest_path),
                "_manifest_sha256": sha256_file(manifest_path),
            }
        )
        verified.append(record)
    if len({set_id for set_id, _variant in seen}) != 40:
        raise CorpusIntegrityError("paired-human corpus does not cover exactly 40 source sets")
    return verified


def verify_human_stress_manifests(
    paths: Iterable[Path],
    *,
    project_root: Path,
    path_prefix_maps: Sequence[tuple[str, str]] = (),
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for path in paths:
        resolved = path.resolve()
        if resolved in seen:
            raise CorpusIntegrityError("paired-human stress manifest supplied more than once")
        seen.add(resolved)
        result.extend(
            verify_human_stress_manifest(
                resolved,
                project_root=project_root,
                path_prefix_maps=path_prefix_maps,
            )
        )
    return result
