from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from osu_ai_detector.canonical import (  # noqa: E402
    extract_content_windows,
    hash_canonical_ngrams,
    representation_audit,
)
from osu_ai_detector.corpus_integrity import (  # noqa: E402
    verify_generation_manifests,
    verify_stress_manifests,
)
from osu_ai_detector.human_stress_integrity import (  # noqa: E402
    verify_human_stress_manifests,
)
from osu_ai_detector.parser import parse_beatmap  # noqa: E402


@dataclasses.dataclass(frozen=True)
class MapSpec:
    path: str
    label: int
    group: str
    generator: str
    interval_ms: tuple[int, int] | None = None
    provenance: str = ""
    lineage_sha256: str | None = None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _md5(path: Path) -> str:
    # MD5 is used only as osu!'s historical beatmap revision identifier, never
    # for security.  SHA-256 remains the artifact integrity binding.
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _runtime_versions() -> dict[str, str]:
    """Resolve training-library versions in one testable scope."""

    import numpy as np
    import sklearn

    return {
        "python": sys.version,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
    }


def _extractor_fingerprint(dimensions: int) -> str:
    payload = {
        "schema": "content-v2-invariant-window-2",
        "dimensions": int(dimensions),
        "canonical_sha256": _sha256(ROOT / "src" / "osu_ai_detector" / "canonical.py"),
        "advanced_features_sha256": _sha256(ROOT / "src" / "osu_ai_detector" / "advanced_features.py"),
        "parser_sha256": _sha256(ROOT / "src" / "osu_ai_detector" / "parser.py"),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _resolve(value: str | Path) -> Path:
    path = Path(str(value).replace("\\", "/"))
    return path if path.is_absolute() else ROOT / path


def _parse_path_prefix_maps(values: list[str]) -> tuple[tuple[str, str], ...]:
    result: list[tuple[str, str]] = []
    for value in values:
        if "=" not in value:
            raise ValueError("--path-prefix-map must use LOCAL=REMOTE")
        source, destination = value.split("=", 1)
        if not source.strip() or not destination.strip():
            raise ValueError("--path-prefix-map must have non-empty sides")
        result.append((source.strip(), destination.strip()))
    return tuple(result)


def _set_id(path: Path) -> str:
    beatmap = parse_beatmap(path)
    value = beatmap.metadata.get("BeatmapSetID", "")
    if value and value != "-1":
        return value
    for parent in path.parents:
        if parent.name.isdigit():
            return parent.name
    return hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:16]


def _human_specs(root: Path, provenance: str) -> list[MapSpec]:
    specs: list[MapSpec] = []
    for path in sorted(root.rglob("*.osu")):
        try:
            beatmap = parse_beatmap(path)
        except Exception:
            continue
        if beatmap.mode == 0 and beatmap.hit_objects:
            specs.append(MapSpec(str(path), 0, f"set:{_set_id(path)}", "human", None, provenance))
    return specs


def _registered_human_specs(
    manifest_path: Path,
    *,
    split: str = "development",
    expected_maps: int = 1000,
    allowed_root: Path | None = None,
) -> tuple[list[MapSpec], dict[str, Any]]:
    """Load an exact preregistered human split instead of scanning a directory.

    Directory scans are convenient for experiments but are too permissive for a
    publishable model: a stale, extra or replaced file could silently enter the
    fit.  This loader binds every training negative to the frozen manifest row,
    source BeatmapSetID and SHA-256.  Only ``development`` is accepted here;
    calibration and final-test records are never opened.
    """

    if split != "development":
        raise ValueError("model fitting is restricted to the preregistered development split")
    path = manifest_path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    records = [record for record in manifest.get("records", []) if record.get("split") == split]
    if expected_maps and len(records) != expected_maps:
        raise ValueError(
            f"expected {expected_maps} preregistered {split} maps, observed {len(records)}"
        )
    if not records:
        raise ValueError("the preregistered development split is empty")

    allowed = allowed_root.resolve() if allowed_root is not None else None
    seen_sets: set[int] = set()
    seen_maps: set[int] = set()
    seen_hashes: set[str] = set()
    stale_internal_beatmap_ids: list[dict[str, int]] = []
    specs: list[MapSpec] = []
    for index, record in enumerate(records):
        context = f"{path}: development record {index}"
        if record.get("status") != "verified":
            raise ValueError(f"{context} is not status=verified")
        try:
            set_id = int(record["set_id"])
            beatmap_id = int(record["beatmap_id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{context} has invalid set/beatmap identity") from exc
        expected_sha = str(record.get("sha256") or "").strip().casefold()
        if len(expected_sha) != 64 or any(char not in "0123456789abcdef" for char in expected_sha):
            raise ValueError(f"{context} has no valid SHA-256")
        chart = _resolve(record.get("path") or "").resolve()
        if allowed is not None and not chart.is_relative_to(allowed):
            raise ValueError(f"{context} escapes the declared development root: {chart}")
        if not chart.is_file():
            raise FileNotFoundError(chart)
        actual_sha = _sha256(chart)
        if actual_sha != expected_sha:
            raise ValueError(
                f"{context} revision mismatch: expected {expected_sha}, observed {actual_sha}"
            )
        expected_md5 = str(record.get("md5") or record.get("expected_md5") or "").strip().casefold()
        if expected_md5 and _md5(chart) != expected_md5:
            raise ValueError(f"{context} disagrees with its frozen osu! revision MD5")
        if set_id in seen_sets or beatmap_id in seen_maps or expected_sha in seen_hashes:
            raise ValueError(f"{context} duplicates a set, beatmap or exact revision")

        beatmap = parse_beatmap(chart)
        if beatmap.mode != 0 or not beatmap.hit_objects:
            raise ValueError(f"{context} is not a non-empty osu!standard chart")
        declared_set = str(beatmap.metadata.get("BeatmapSetID") or "").strip()
        declared_map = str(beatmap.metadata.get("BeatmapID") or "").strip()
        if declared_set not in {"", "-1", str(set_id)}:
            raise ValueError(f"{context} declares BeatmapSetID={declared_set}, expected {set_id}")
        if declared_map not in {"", "-1", str(beatmap_id)}:
            # A small number of ranked archive revisions preserve a stale
            # internal BeatmapID after difficulty copying.  The catalogue ID,
            # official revision MD5 and frozen SHA-256 are authoritative.  Keep
            # the discrepancy visible instead of silently rewriting either ID.
            try:
                observed_map_id = int(declared_map)
            except ValueError:
                observed_map_id = -1
            stale_internal_beatmap_ids.append(
                {
                    "catalogue_beatmap_id": beatmap_id,
                    "internal_beatmap_id": observed_map_id,
                    "set_id": set_id,
                }
            )

        seen_sets.add(set_id)
        seen_maps.add(beatmap_id)
        seen_hashes.add(expected_sha)
        specs.append(
            MapSpec(
                str(chart),
                0,
                f"set:{set_id}",
                "human",
                None,
                f"preregistered human {split}",
            )
        )

    audit = {
        "path": str(path),
        "sha256": _sha256(path),
        "split": split,
        "expected_maps": int(expected_maps),
        "verified_maps": len(specs),
        "unique_beatmapset_ids": len(seen_sets),
        "unique_beatmap_ids": len(seen_maps),
        "unique_chart_sha256": len(seen_hashes),
        "selection": "exact manifest rows only; directory extras ignored",
        "revision_policy": "every chart byte SHA-256 matched before feature extraction",
        "stale_internal_beatmap_id_count": len(stale_internal_beatmap_ids),
        "stale_internal_beatmap_id_examples": stale_internal_beatmap_ids[:20],
        "beatmap_id_policy": (
            "catalogue ID + official revision MD5 + frozen SHA-256 are authoritative; "
            "stale internal IDs are recorded but do not replace the exact revision identity"
        ),
    }
    return specs, audit


def _paired_reference_specs(root: Path) -> list[MapSpec]:
    """Choose one reference difficulty per source set to preserve mapset balance."""

    specs: list[MapSpec] = []
    if not root.is_dir():
        return specs
    for set_dir in sorted((path for path in root.iterdir() if path.is_dir()), key=lambda p: p.name):
        candidates = []
        for path in set_dir.glob("*.osu"):
            try:
                beatmap = parse_beatmap(path)
            except Exception:
                continue
            if beatmap.mode == 0 and beatmap.hit_objects:
                candidates.append((len(beatmap.hit_objects), path))
        if candidates:
            path = max(candidates)[1]
            specs.append(MapSpec(str(path), 0, f"set:{set_dir.name}", "human_paired", None, "paired reference"))
    return specs


def _preregistered_heldout_ids(path: Path) -> tuple[set[int], dict[str, Any]]:
    """Verify the deterministic v3 source-song split before excluding it."""

    resolved = path.resolve()
    value = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ValueError(f"unsupported preregistered split manifest: {resolved}")
    if value.get("created_before_any_v3_detector_score_review") is not True:
        raise ValueError("heldout split was not declared before detector-score review")

    def strict_ids(field: str) -> list[int]:
        raw = value.get(field)
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"heldout split has no {field} list")
        if any(isinstance(item, bool) or not isinstance(item, int) or item <= 0 for item in raw):
            raise ValueError(f"heldout split has an invalid {field} identity")
        if len(raw) != len(set(raw)):
            raise ValueError(f"heldout split has duplicate {field} identities")
        return raw

    development = strict_ids("development_set_ids")
    heldout = strict_ids("heldout_generated_test_set_ids")
    if set(development) & set(heldout):
        raise ValueError("development and heldout source-song sets overlap")
    if len(development) != 30 or len(heldout) != 10:
        raise ValueError("paired-v3 preregistration must contain 30 development and 10 heldout sets")

    source_value = str(value.get("source_manifest") or "").strip()
    source = _resolve(source_value).resolve()
    expected_source_sha = str(value.get("source_manifest_sha256") or "").strip().casefold()
    if not source.is_file() or _sha256(source) != expected_source_sha:
        raise ValueError("paired-v3 source-set registry is missing or hash-mismatched")
    try:
        source_ids = [
            int(line.strip())
            for line in source.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
    except ValueError as exc:
        raise ValueError("paired-v3 source-set registry contains a non-integer ID") from exc
    if len(source_ids) != 40 or len(source_ids) != len(set(source_ids)):
        raise ValueError("paired-v3 source-set registry must contain 40 unique IDs")
    if set(source_ids) != set(development) | set(heldout):
        raise ValueError("paired-v3 split is not an exact partition of its source-set registry")

    salt = str(value.get("salt") or "")
    if not salt:
        raise ValueError("paired-v3 split has no deterministic assignment salt")
    expected_heldout = {
        set_id
        for _digest, set_id in sorted(
            (hashlib.sha256(f"{salt}:{set_id}".encode()).hexdigest(), set_id)
            for set_id in source_ids
        )[: len(heldout)]
    }
    if set(heldout) != expected_heldout:
        raise ValueError("paired-v3 heldout IDs do not match the preregistered hash assignment")
    return set(heldout), {
        "path": str(resolved),
        "sha256": _sha256(resolved),
        "source_manifest": str(source),
        "source_manifest_sha256": expected_source_sha,
        "development_sets": len(development),
        "heldout_sets": len(heldout),
        "salt": salt,
        "assignment_recomputed": True,
        "created_before_any_v3_detector_score_review": True,
    }


def _generation_specs(
    manifest_paths: list[Path],
    *,
    verified_records: list[dict[str, Any]] | None = None,
) -> list[MapSpec]:
    """Load only byte-verified generated rows.

    Missing files, error rows, duplicate set/seed keys, unpinned generator/model
    revisions and any output/reference/audio hash mismatch are fatal.  Training
    must never silently shrink or change because a manifest path went stale.
    """

    records = (
        verified_records
        if verified_records is not None
        else verify_generation_manifests(manifest_paths, project_root=ROOT)
    )
    return [
        MapSpec(
            str(record["_output_path"]),
            1,
            f"set:{record['set_id']}",
            str(record["_generator"]),
            None,
            (
                f"{Path(str(record['_manifest_path'])).name}:seed={record['seed']}:"
                f"difficulty={record['difficulty']}:sha256={record['output_sha256']}"
            ),
            str(record["_generation_lineage_sha256"]),
        )
        for record in records
    ]


def _paired_window_specs(verified_records: list[dict[str, Any]]) -> list[MapSpec]:
    """Create label-symmetric human windows from each generated row's source.

    The generated cohorts are fixed 45-second ranges.  Feeding the complete
    ranked reference map as a negative creates an avoidable duration shortcut,
    so the paired negative uses the exact registered source range and source
    group.  Duplicate references shared by generator revisions are collapsed.
    """

    specs: dict[tuple[int, str, tuple[int, int]], MapSpec] = {}
    for record in verified_records:
        interval = tuple(int(value) for value in record["_range_ms"])
        key = (int(record["set_id"]), str(record["reference_sha256"]), interval)
        specs[key] = MapSpec(
            str(record["_reference_path"]),
            0,
            f"set:{record['set_id']}",
            "human_paired_window",
            interval,
            (
                f"paired-to={record['_generator']}:seed={record['seed']}:"
                f"range={interval[0]}-{interval[1]}:sha256={record['reference_sha256']}"
            ),
        )
    return list(specs.values())


def _stress_specs(
    manifest_paths: list[Path],
    *,
    generation_records: list[dict[str, Any]] | None = None,
    path_prefix_maps: tuple[tuple[str, str], ...] = (),
) -> list[MapSpec]:
    records = verify_stress_manifests(
        manifest_paths,
        project_root=ROOT,
        generation_records=generation_records,
        path_prefix_maps=path_prefix_maps,
    )
    return [
        MapSpec(
            str(record["_output_path"]),
            1,
            f"set:{record['set_id']}",
            f"{record['generator']}:{record['variant']}",
            # A stress output contains only the generated chart.  Retaining the
            # source-song interval here incorrectly discards sparse edge
            # generations whose nominal 24 s feature window overlaps less than
            # eight seconds (the 14-object V30 set 109084 case).  The interval
            # gate is needed for full-length human references, not AI-only files.
            None,
            (
                f"{Path(str(record['_manifest_path'])).name}:seed={record['seed']}:"
                f"source_sha256={record['source_sha256']}:output_sha256={record['output_sha256']}"
            ),
            str(record["_stress_lineage_sha256"]),
        )
        for record in records
    ]


def _human_stress_specs(
    manifest_paths: list[Path],
    *,
    path_prefix_maps: tuple[tuple[str, str], ...] = (),
) -> list[MapSpec]:
    """Load byte-verified, label-symmetric transforms of paired human windows."""

    records = verify_human_stress_manifests(
        manifest_paths,
        project_root=ROOT,
        path_prefix_maps=path_prefix_maps,
    )
    return [
        MapSpec(
            str(record["_output_path"]),
            0,
            str(record["_group"]),
            f"human_stress:{record['variant']}",
            tuple(int(value) for value in record["_interval_ms"]),
            (
                f"{Path(str(record['_manifest_path'])).name}:"
                f"source_sha256={record['source_sha256']}:"
                f"output_sha256={record['output_sha256']}"
            ),
            str(record["parent_generation_lineage_sha256"]),
        )
        for record in records
    ]


def _hard_negative_specs(path: Path | None) -> list[MapSpec]:
    if path is None:
        return []
    if not path.is_file():
        raise FileNotFoundError(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    cases = manifest.get("cases")
    if not isinstance(cases, list):
        raise ValueError(f"hard-negative manifest has no cases list: {path}")
    specs: list[MapSpec] = []
    seen: set[tuple[int, str]] = set()
    for case_index, case in enumerate(cases):
        revisions = case.get("revisions")
        if not isinstance(revisions, list):
            raise ValueError(f"{path}: hard-negative case {case_index} has no revisions list")
        for revision_index, revision in enumerate(revisions):
            if revision.get("label") != "verified_human_hard_negative":
                continue
            context = f"{path}: hard-negative case {case_index} revision {revision_index}"
            try:
                set_id = int(case["beatmapset_id"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{context} has invalid beatmapset_id") from exc
            expected = str(revision.get("sha256") or "").strip().casefold()
            if len(expected) != 64 or any(char not in "0123456789abcdef" for char in expected):
                raise ValueError(f"{context} has no valid SHA-256")
            chart = _resolve(revision.get("path") or "").resolve()
            if not chart.is_file():
                raise FileNotFoundError(chart)
            actual = _sha256(chart)
            if actual != expected:
                raise ValueError(
                    f"{context} exact revision mismatch: expected {expected}, observed {actual}"
                )
            key = (set_id, expected)
            if key in seen:
                raise ValueError(f"{context} duplicates an exact hard-negative revision")
            seen.add(key)
            beatmap = parse_beatmap(chart)
            if beatmap.mode != 0 or not beatmap.hit_objects:
                raise ValueError(f"{context} is not a non-empty osu!standard chart")
            specs.append(
                MapSpec(
                    str(chart), 0, f"set:{set_id}", "human_hard_negative", None,
                    str(case.get("case_id", "hard-negative")),
                )
            )
    if not specs:
        raise ValueError(f"hard-negative manifest contains no verified exact revisions: {path}")
    return specs


def _extract_one(spec: MapSpec, dimensions: int, fingerprint: str) -> dict[str, Any]:
    beatmap = parse_beatmap(spec.path)
    rows = []
    for window in extract_content_windows(beatmap):
        if spec.interval_ms is not None:
            overlap = max(
                0,
                min(window.end_ms, spec.interval_ms[1]) - max(window.start_ms, spec.interval_ms[0]),
            )
            if overlap < 8_000:
                continue
        values = dict(window.semantic)
        values.update(
            {f"ngram::{index}": value for index, value in hash_canonical_ngrams(window.sequence_tokens, dimensions).items()}
        )
        rows.append(
            {
                "start_ms": window.start_ms,
                "end_ms": window.end_ms,
                "object_count": window.object_count,
                "values": values,
            }
        )
    item = {
        "extractor_fingerprint": fingerprint,
        "spec": dataclasses.asdict(spec),
        "windows": rows,
        "sha256": _sha256(Path(spec.path)),
    }
    item["feature_payload_sha256"] = _feature_payload_sha256(item)
    return item


def _feature_payload_sha256(item: dict[str, Any]) -> str:
    """Seal source-dependent cached values while leaving provenance replaceable."""

    payload = {
        "extractor_fingerprint": item.get("extractor_fingerprint"),
        "sha256": item.get("sha256"),
        "windows": item.get("windows"),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _extract_all(
    specs: list[MapSpec],
    dimensions: int,
    workers: int,
    cache: Path,
    *,
    return_insufficient: bool = False,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    fingerprint = _extractor_fingerprint(dimensions)
    cached: dict[tuple[str, str, tuple[int, int] | None], dict[str, Any]] = {}
    cached_by_content: dict[
        tuple[str, tuple[int, int] | None], dict[str, Any] | None
    ] = {}
    if cache.is_file():
        for line_number, line in enumerate(cache.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (
                    not isinstance(item, dict)
                    or not isinstance(item.get("spec"), dict)
                    or not isinstance(item.get("windows"), list)
                    or item.get("extractor_fingerprint") != fingerprint
                ):
                    continue
                try:
                    payload_hash = _feature_payload_sha256(item)
                except (TypeError, ValueError):
                    continue
                if item.get("feature_payload_sha256") != payload_hash:
                    continue
                cached_spec = item["spec"]
                interval = tuple(cached_spec["interval_ms"]) if cached_spec.get("interval_ms") else None
                digest = str(item.get("sha256") or "")
                cached[(cached_spec["path"], digest, interval)] = item
                content_key = (digest, interval)
                previous = cached_by_content.get(content_key)
                if previous is None and content_key not in cached_by_content:
                    cached_by_content[content_key] = item
                elif previous is not None and previous.get("feature_payload_sha256") != item.get(
                    "feature_payload_sha256"
                ):
                    cached_by_content[content_key] = None
    resolved: dict[int, dict[str, Any]] = {}
    pending: list[tuple[int, MapSpec]] = []
    cache_metadata_changed = False
    for index, spec in enumerate(specs):
        digest = _sha256(Path(spec.path))
        item = cached.get((spec.path, digest, spec.interval_ms))
        if item is None:
            item = cached_by_content.get((digest, spec.interval_ms))
        if item is None:
            pending.append((index, spec))
        else:
            current_spec = dataclasses.asdict(spec)
            cached_item = dict(item)
            if cached_item.get("spec") != current_spec:
                cache_metadata_changed = True
            cached_item["spec"] = current_spec
            resolved[index] = cached_item
    if pending:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(_extract_one, spec, dimensions, fingerprint): index
                for index, spec in pending
            }
            for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
                item = future.result()
                resolved[futures[future]] = item
                if index % 50 == 0 or index == len(pending):
                    print(f"features {index}/{len(pending)}", flush=True)
    if pending or cache_metadata_changed:
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_suffix(cache.suffix + ".tmp")
        temporary.write_text(
            "".join(
                json.dumps(resolved[index], ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
                for index in sorted(resolved)
            ),
            encoding="utf-8",
        )
        temporary.replace(cache)
    result = [resolved[index] for index in range(len(specs)) if resolved[index]["windows"]]
    insufficient = [
        {
            "spec": resolved[index]["spec"],
            "sha256": resolved[index]["sha256"],
            "reason": "no 24-second window with >=12 objects satisfying the registered interval gate",
        }
        for index in range(len(specs))
        if not resolved[index]["windows"]
    ]
    return (result, insufficient) if return_insufficient else result


def _matrix(items: list[dict[str, Any]], dimensions: int):
    import numpy as np

    numeric_names = sorted({name for item in items for row in item["windows"] for name in row["values"] if not name.startswith("ngram::")})
    names = numeric_names + [f"ngram::{index}" for index in range(dimensions)]
    lookup = {name: index for index, name in enumerate(names)}
    rows: list[list[float]] = []
    labels: list[int] = []
    map_indices: list[int] = []
    for map_index, item in enumerate(items):
        for row in item["windows"]:
            vector = [0.0] * len(names)
            for name, value in row["values"].items():
                vector[lookup[name]] = float(value)
            rows.append(vector)
            labels.append(int(item["spec"]["label"]))
            map_indices.append(map_index)
    return np.asarray(rows, dtype=np.float32), np.asarray(labels, dtype=np.int8), np.asarray(map_indices), names


def _sample_weights(items: list[dict[str, Any]], map_indices, selected_maps: set[int]):
    import numpy as np

    map_counts = Counter(int(index) for index in map_indices if int(index) in selected_maps)
    group_maps = Counter(
        (int(items[index]["spec"]["label"]), str(items[index]["spec"]["group"]))
        for index in selected_maps
    )
    class_groups = Counter(
        label
        for label, _group in {
            (int(items[index]["spec"]["label"]), str(items[index]["spec"]["group"]))
            for index in selected_maps
        }
    )
    weights = np.zeros(len(map_indices), dtype=np.float64)
    for row_index, raw_map_index in enumerate(map_indices):
        map_index = int(raw_map_index)
        if map_index not in selected_maps:
            continue
        label = int(items[map_index]["spec"]["label"])
        group = str(items[map_index]["spec"]["group"])
        # Each class receives half the total weight, every independent source
        # group within a class receives equal mass, every map/variant within a
        # group receives equal mass, and a map's overlapping windows share it.
        weights[row_index] = 1.0 / (
            2 * class_groups[label] * group_maps[(label, group)] * map_counts[map_index]
        )
    positive = weights > 0
    weights[positive] *= positive.sum() / weights[positive].sum()
    return weights


def _group_balanced_map_weights(items, indices: list[int]) -> list[float]:
    groups = Counter(
        (int(items[index]["spec"]["label"]), str(items[index]["spec"]["group"]))
        for index in indices
    )
    return [
        1.0 / groups[(int(items[index]["spec"]["label"]), str(items[index]["spec"]["group"]))]
        for index in indices
    ]


def _weighted_quantile(np, values, weights, quantile: float) -> float:
    """Deterministic weighted quantile for one finite feature column."""

    if not 0 <= quantile <= 1:
        raise ValueError("quantile must be in [0, 1]")
    finite = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(finite):
        return 0.0
    order = np.argsort(values[finite], kind="mergesort")
    ordered_values = values[finite][order]
    ordered_weights = weights[finite][order]
    cutoff = quantile * float(ordered_weights.sum())
    index = int(np.searchsorted(np.cumsum(ordered_weights), cutoff, side="left"))
    return float(ordered_values[min(index, len(ordered_values) - 1)])


def _balanced_human_ood_reference(np, x, y, training_weights):
    """Build an OOD reference without allowing long maps to dominate it."""

    human_mask = y == 0
    human_x = x[human_mask].astype(np.float64, copy=False)
    human_weights = training_weights[human_mask].astype(np.float64, copy=False)
    if not len(human_x) or not np.any(human_weights > 0):
        raise ValueError("human OOD reference requires positively weighted human windows")
    median = np.asarray(
        [
            _weighted_quantile(np, human_x[:, column], human_weights, 0.5)
            for column in range(human_x.shape[1])
        ],
        dtype=np.float64,
    )
    mad = np.asarray(
        [
            _weighted_quantile(
                np,
                np.abs(human_x[:, column] - median[column]),
                human_weights,
                0.5,
            )
            for column in range(human_x.shape[1])
        ],
        dtype=np.float64,
    ) * 1.4826
    weight_sum = float(human_weights.sum())
    mean = np.sum(human_x * human_weights[:, None], axis=0) / weight_sum
    variance = np.sum(((human_x - mean) ** 2) * human_weights[:, None], axis=0) / weight_sum
    std = np.sqrt(np.maximum(variance, 0.0))
    robust_scale = np.maximum.reduce([mad, std * 0.10, np.full_like(std, 1e-6)])
    return median, robust_scale


def _aggregate_map_predictions(
    items,
    map_indices,
    predictions,
    selected_maps: set[int],
    top_windows: int = 2,
) -> dict[int, float]:
    buckets: dict[int, list[float]] = defaultdict(list)
    for map_index, score in zip(map_indices, predictions):
        index = int(map_index)
        if index in selected_maps:
            buckets[index].append(float(score))
    result = {}
    for index, values in buckets.items():
        ordered = sorted(values, reverse=True)
        take = min(top_windows, len(ordered))
        result[index] = sum(ordered[:take]) / take
    return result


def _candidate_metrics_many(
    items, x, y, map_indices, candidates, folds: int, seed: int,
    selected_maps: set[int] | None = None,
    fit_n_estimators: int | None = None,
):
    """Evaluate aggregation variants without refitting identical tree models.

    ``aggregation_top_windows`` changes only map-level pooling.  The former
    implementation rebuilt the same forest once for each pooling value, making
    nested CV three times slower and giving otherwise identical candidates
    different folds/seeds.  This routine fits each unique tree configuration
    once per fold and reuses its raw window probabilities.
    """

    import numpy as np
    import sklearn
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold

    candidates = [dict(candidate) for candidate in candidates]
    if not candidates:
        raise ValueError("at least one candidate is required")
    selected = sorted(selected_maps if selected_maps is not None else range(len(items)))
    map_y = np.asarray([int(items[index]["spec"]["label"]) for index in selected])
    map_groups = np.asarray([items[index]["spec"]["group"] for index in selected])
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    splits = list(splitter.split(np.zeros(len(selected)), map_y, map_groups))
    states = [
        {"oof": {}, "folds": []}
        for _candidate in candidates
    ]
    tree_groups: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    tree_keys = ("n_estimators", "max_depth", "min_samples_leaf", "max_features")
    for candidate_index, candidate in enumerate(candidates):
        tree_groups[tuple(candidate.get(key) for key in tree_keys)].append(candidate_index)

    for fold, (train_local, valid_local) in enumerate(splits, 1):
        train_set = {selected[int(index)] for index in train_local}
        valid_set = {selected[int(index)] for index in valid_local}
        train_mask = np.asarray([int(index) in train_set for index in map_indices])
        valid_mask = np.asarray([int(index) in valid_set for index in map_indices])
        if len(set(map(int, y[train_mask]))) != 2:
            raise ValueError("grouped CV produced a single-class training fold")
        weights = _sample_weights(items, map_indices, train_set)
        for tree_index, candidate_indices in enumerate(tree_groups.values()):
            candidate = candidates[candidate_indices[0]]
            model = ExtraTreesClassifier(
                n_estimators=(
                    int(fit_n_estimators)
                    if fit_n_estimators is not None
                    else int(candidate["n_estimators"])
                ),
                max_depth=candidate["max_depth"],
                min_samples_leaf=int(candidate["min_samples_leaf"]),
                max_features=candidate["max_features"],
                bootstrap=False,
                n_jobs=-1,
                random_state=seed + 1_000 * fold + tree_index,
            )
            model.fit(x[train_mask], y[train_mask], sample_weight=weights[train_mask])
            raw = model.predict_proba(x[valid_mask])[:, 1]
            for candidate_index in candidate_indices:
                candidate = candidates[candidate_index]
                scores = _aggregate_map_predictions(
                    items,
                    map_indices[valid_mask],
                    raw,
                    valid_set,
                    int(candidate.get("aggregation_top_windows", 2)),
                )
                states[candidate_index]["oof"].update(scores)
                indices = sorted(scores)
                labels = [int(items[index]["spec"]["label"]) for index in indices]
                values = [scores[index] for index in indices]
                metric_weights = _group_balanced_map_weights(items, indices)
                has_both_classes = len(set(labels)) == 2
                states[candidate_index]["folds"].append({
                    "fold": fold,
                    "maps": len(scores),
                    "groups": len({items[index]["spec"]["group"] for index in scores}),
                    "auc": (
                        float(roc_auc_score(labels, values, sample_weight=metric_weights))
                        if has_both_classes else None
                    ),
                    "partial_auc_fpr_1pct": (
                        float(roc_auc_score(
                            labels, values, max_fpr=0.01, sample_weight=metric_weights
                        )) if has_both_classes else None
                    ),
                })

    results = []
    for candidate, state in zip(candidates, states, strict=True):
        oof = state["oof"]
        if set(oof) != set(selected):
            missing = sorted(set(selected) - set(oof))[:10]
            raise ValueError(f"grouped CV did not score every selected map; missing={missing}")
        indices = sorted(oof)
        labels = [int(items[index]["spec"]["label"]) for index in indices]
        scores = [oof[index] for index in indices]
        metric_weights = _group_balanced_map_weights(items, indices)
        results.append({
            "candidate": candidate,
            "fit_n_estimators": (
                int(fit_n_estimators)
                if fit_n_estimators is not None
                else int(candidate["n_estimators"])
            ),
            "auc": float(roc_auc_score(labels, scores, sample_weight=metric_weights)),
            "partial_auc_fpr_1pct": float(roc_auc_score(
                labels, scores, max_fpr=0.01, sample_weight=metric_weights
            )),
            "folds": state["folds"],
            "oof_scores": {str(index): oof[index] for index in indices},
        })
    return results


def _candidate_metrics(
    items, x, y, map_indices, candidate, folds: int, seed: int,
    selected_maps: set[int] | None = None,
):
    return _candidate_metrics_many(
        items, x, y, map_indices, [candidate], folds, seed, selected_maps
    )[0]


def _nested_candidate_metrics(
    items, x, y, map_indices, candidates, *, outer_folds: int, inner_folds: int, seed: int,
    selection_n_estimators: int | None = None,
):
    """Nested source-group CV with honest outer OOF predictions.

    Hyperparameters (including map aggregation) are selected independently in
    each outer training fold.  A second grouped CV over all development data is
    used only to choose the final deployable fit and is never reported as the
    generalization estimate.
    """

    import numpy as np
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold

    labels_by_map = np.asarray([int(item["spec"]["label"]) for item in items])
    groups_by_map = np.asarray([item["spec"]["group"] for item in items])
    outer = StratifiedGroupKFold(
        n_splits=outer_folds, shuffle=True, random_state=seed
    )
    outer_oof: dict[int, float] = {}
    outer_details: list[dict[str, Any]] = []
    for fold, (train_maps, valid_maps) in enumerate(
        outer.split(np.zeros(len(items)), labels_by_map, groups_by_map), 1
    ):
        print(
            f"nested outer fold {fold}/{outer_folds}: selecting on {len(train_maps)} maps",
            flush=True,
        )
        train_set = set(map(int, train_maps))
        valid_set = set(map(int, valid_maps))
        inner_trials = _candidate_metrics_many(
            items,
            x,
            y,
            map_indices,
            candidates,
            inner_folds,
            seed + 10_000 * fold,
            selected_maps=train_set,
            fit_n_estimators=selection_n_estimators,
        )
        selected = max(
            inner_trials,
            key=lambda item: (item["partial_auc_fpr_1pct"], item["auc"]),
        )
        candidate = selected["candidate"]
        train_mask = np.asarray([int(index) in train_set for index in map_indices])
        valid_mask = np.asarray([int(index) in valid_set for index in map_indices])
        model = ExtraTreesClassifier(
            n_estimators=int(candidate["n_estimators"]),
            max_depth=candidate["max_depth"],
            min_samples_leaf=int(candidate["min_samples_leaf"]),
            max_features=candidate["max_features"],
            bootstrap=False,
            n_jobs=-1,
            random_state=seed + fold,
        )
        if len(set(map(int, y[train_mask]))) != 2:
            raise ValueError("nested grouped CV produced a single-class training fold")
        weights = _sample_weights(items, map_indices, train_set)
        model.fit(x[train_mask], y[train_mask], sample_weight=weights[train_mask])
        raw = model.predict_proba(x[valid_mask])[:, 1]
        scores = _aggregate_map_predictions(
            items,
            map_indices[valid_mask],
            raw,
            valid_set,
            int(candidate.get("aggregation_top_windows", 2)),
        )
        outer_oof.update(scores)
        indices = sorted(scores)
        labels = [int(items[index]["spec"]["label"]) for index in indices]
        values = [scores[index] for index in indices]
        metric_weights = _group_balanced_map_weights(items, indices)
        has_both_classes = len(set(labels)) == 2
        outer_details.append(
            {
                "fold": fold,
                "maps": len(indices),
                "groups": len({items[index]["spec"]["group"] for index in indices}),
                "selected_candidate": candidate,
                "inner_selected_auc": selected["auc"],
                "inner_selected_partial_auc_fpr_1pct": selected[
                    "partial_auc_fpr_1pct"
                ],
                "auc": (
                    float(roc_auc_score(labels, values, sample_weight=metric_weights))
                    if has_both_classes else None
                ),
                "partial_auc_fpr_1pct": (
                    float(
                        roc_auc_score(
                            labels,
                            values,
                            max_fpr=0.01,
                            sample_weight=metric_weights,
                        )
                    )
                    if has_both_classes else None
                ),
            }
        )
        print(
            f"nested outer fold {fold}/{outer_folds}: scored {len(indices)} maps; "
            f"selected={json.dumps(candidate, sort_keys=True)}",
            flush=True,
        )

    print("nested final hyperparameter selection", flush=True)
    final_trials = _candidate_metrics_many(
        items, x, y, map_indices, candidates, inner_folds, seed + 900_000,
        fit_n_estimators=selection_n_estimators,
    )
    final_selected = max(
        final_trials,
        key=lambda item: (item["partial_auc_fpr_1pct"], item["auc"]),
    )
    indices = sorted(outer_oof)
    labels = [int(items[index]["spec"]["label"]) for index in indices]
    values = [outer_oof[index] for index in indices]
    metric_weights = _group_balanced_map_weights(items, indices)
    return {
        "protocol": "nested_stratified_group_cv",
        "outer_folds": outer_folds,
        "inner_folds": inner_folds,
        "selection_n_estimators": selection_n_estimators,
        "candidate": final_selected["candidate"],
        "auc": float(roc_auc_score(labels, values, sample_weight=metric_weights)),
        "partial_auc_fpr_1pct": float(
            roc_auc_score(
                labels, values, max_fpr=0.01, sample_weight=metric_weights
            )
        ),
        "folds": outer_details,
        "oof_scores": {str(index): outer_oof[index] for index in indices},
        "final_selection_auc": final_selected["auc"],
        "final_selection_partial_auc_fpr_1pct": final_selected[
            "partial_auc_fpr_1pct"
        ],
        "selection_trials": [
            {key: value for key, value in trial.items() if key != "oof_scores"}
            for trial in final_trials
        ],
    }


def _export_tree(estimator) -> dict[str, Any]:
    tree = estimator.tree_
    values = tree.value[:, 0, :]
    probabilities = []
    for value in values:
        total = float(value.sum())
        probabilities.append(float(value[1] / total) if total else 0.5)
    return {
        "feature": tree.feature.astype(int).tolist(),
        "threshold": tree.threshold.astype(float).tolist(),
        "left": tree.children_left.astype(int).tolist(),
        "right": tree.children_right.astype(int).tolist(),
        "probability": probabilities,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the v0.3 serialization-independent content ensemble.")
    parser.add_argument("--human-root", type=Path, default=ROOT / "data" / "human_v2" / "development")
    parser.add_argument(
        "--human-manifest",
        type=Path,
        default=ROOT / "data" / "manifests" / "human_v2_preregistered.json",
        help="Frozen manifest whose exact development rows are the only ordinary human negatives.",
    )
    parser.add_argument(
        "--expected-human-maps",
        type=int,
        default=1000,
        help="Fail closed unless the preregistered development split has exactly this many unique sets.",
    )
    parser.add_argument("--paired-human-root", type=Path, action="append", default=[])
    parser.add_argument("--generation-manifest", type=Path, action="append", required=True)
    parser.add_argument(
        "--path-prefix-map",
        action="append",
        default=[],
        metavar="LOCAL=REMOTE",
        help="Rebase paths embedded in immutable manifests without changing their bytes.",
    )
    parser.add_argument("--stress-manifest", type=Path, action="append", default=[])
    parser.add_argument(
        "--human-stress-manifest",
        type=Path,
        action="append",
        default=None,
        help=(
            "Byte-verified symmetric human transforms. Defaults to the frozen paired-v3 "
            "human stress manifest; repeat to add independently verified cohorts."
        ),
    )
    parser.add_argument("--hard-negatives", type=Path, default=ROOT / "data" / "manifests" / "hard_negatives.json")
    parser.add_argument(
        "--exclude-heldout-split-manifest",
        type=Path,
        default=ROOT / "data" / "manifests" / "paired_v3_preregistered_split.json",
        help="Preregistered paired-v3 split whose heldout source SetIDs must be absent from all training rows.",
    )
    parser.add_argument("--dimensions", type=int, default=512)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument(
        "--selection-trees", type=int, default=64,
        help=(
            "Trees used only for leakage-free inner hyperparameter ranking; outer OOF and the "
            "deployed model retain each candidate's full n_estimators."
        ),
    )
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument("--cache", type=Path, default=ROOT / "artifacts" / "content_features_development.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "src" / "osu_ai_detector" / "models" / "content_v2.json")
    parser.add_argument("--sklearn-artifact", type=Path, default=ROOT / "artifacts" / "content_v2_sklearn.joblib")
    parser.add_argument("--report", type=Path, default=ROOT / "artifacts" / "content_training_report.json")
    args = parser.parse_args()
    try:
        path_prefix_maps = _parse_path_prefix_maps(args.path_prefix_map)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.selection_trees < 16:
        raise SystemExit("--selection-trees must be at least 16")
    human_stress_manifests = args.human_stress_manifest or [
        ROOT / "data" / "manifests" / "paired_v3_human_stress.json"
    ]

    if "final_test" in str(args.human_root).lower() or "calibration" in str(args.human_root).lower():
        raise SystemExit("Training is restricted to the preregistered development split")

    try:
        specs, human_manifest_audit = _registered_human_specs(
            args.human_manifest,
            expected_maps=args.expected_human_maps,
            allowed_root=args.human_root,
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Preregistered human development audit failed closed: {exc}") from exc
    for root in args.paired_human_root:
        specs.extend(_paired_reference_specs(root))
    specs.extend(_hard_negative_specs(args.hard_negatives))
    try:
        verified_generation_records = verify_generation_manifests(
            args.generation_manifest,
            project_root=ROOT,
            path_prefix_maps=path_prefix_maps,
        )
        specs.extend(_paired_window_specs(verified_generation_records))
        specs.extend(
            _generation_specs(
                args.generation_manifest,
                verified_records=verified_generation_records,
            )
        )
        specs.extend(
            _stress_specs(
                args.stress_manifest,
                generation_records=verified_generation_records,
                path_prefix_maps=path_prefix_maps,
            )
        )
        specs.extend(
            _human_stress_specs(
                human_stress_manifests,
                path_prefix_maps=path_prefix_maps,
            )
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Generated/stress corpus audit failed closed: {exc}") from exc
    excluded_set_ids: set[int] = set()
    heldout_split_audit: dict[str, Any] = {"enabled": False}
    if args.exclude_heldout_split_manifest:
        try:
            excluded_set_ids, heldout_split_audit = _preregistered_heldout_ids(
                args.exclude_heldout_split_manifest
            )
            heldout_split_audit["enabled"] = True
        except (FileNotFoundError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise SystemExit(f"Preregistered heldout split audit failed closed: {exc}") from exc
        specs = [spec for spec in specs if spec.group not in {f"set:{value}" for value in excluded_set_ids}]
    # The same exact human reference can exist in human_v2 and a paired source
    # directory.  Hash rather than path deduplication prevents double weight.
    unique = {
        (spec.label, _sha256(Path(spec.path)), spec.interval_ms): spec
        for spec in specs
    }
    specs = list(unique.values())
    leaked = sorted(
        set_id for set_id in excluded_set_ids if any(spec.group == f"set:{set_id}" for spec in specs)
    )
    if leaked:
        raise SystemExit(f"Preregistered heldout source groups leaked into training: {leaked}")
    if len({spec.group for spec in specs if spec.label == 1}) < args.folds:
        raise SystemExit("Not enough independent AI source groups for grouped cross-validation")
    print(
        json.dumps(
            {
                "maps": len(specs),
                "labels": Counter(spec.label for spec in specs),
                "groups": len({spec.group for spec in specs}),
                "generators": Counter(spec.generator for spec in specs if spec.label == 1),
            },
            default=dict,
        ),
        flush=True,
    )
    items, insufficient = _extract_all(
        specs,
        args.dimensions,
        args.workers,
        args.cache,
        return_insufficient=True,
    )
    print(
        json.dumps(
            {
                "scorable_maps": len(items),
                "insufficient_maps": len(insufficient),
                "insufficient_labels": Counter(
                    item["spec"]["label"] for item in insufficient
                ),
            },
            default=dict,
        ),
        flush=True,
    )
    x, y, map_indices, feature_names = _matrix(items, args.dimensions)
    tree_candidates = [
        {"n_estimators": 180, "max_depth": 12, "min_samples_leaf": 3, "max_features": 0.5},
        {"n_estimators": 180, "max_depth": 18, "min_samples_leaf": 2, "max_features": 0.7},
        {"n_estimators": 180, "max_depth": None, "min_samples_leaf": 4, "max_features": "sqrt"},
    ]
    candidates = [
        candidate | {"aggregation_top_windows": top_windows}
        for candidate in tree_candidates
        for top_windows in (1, 2, 3)
    ]
    best = _nested_candidate_metrics(
        items,
        x,
        y,
        map_indices,
        candidates,
        outer_folds=args.folds,
        inner_folds=args.inner_folds,
        seed=args.seed,
        selection_n_estimators=args.selection_trees,
    )
    trials = best["selection_trials"]
    print(
        json.dumps(
            {key: value for key, value in best.items() if key not in {"oof_scores", "selection_trials"}},
            ensure_ascii=False,
        ),
        flush=True,
    )

    import numpy as np
    from sklearn.ensemble import ExtraTreesClassifier

    aggregation_top_windows = int(best["candidate"]["aggregation_top_windows"])
    final_candidate = {
        key: value
        for key, value in best["candidate"].items()
        if key != "aggregation_top_windows"
    }
    model = ExtraTreesClassifier(
        **final_candidate,
        bootstrap=False,
        n_jobs=-1,
        random_state=args.seed,
    )
    all_maps = set(range(len(items)))
    weights = _sample_weights(items, map_indices, all_maps)
    model.fit(x, y, sample_weight=weights)

    median, robust_scale = _balanced_human_ood_reference(np, x, y, weights)
    importance_order = np.argsort(model.feature_importances_)[::-1][:50]

    manifest_hashes = {
        str(path): _sha256(path)
        for path in args.generation_manifest + args.stress_manifest + human_stress_manifests
    }
    artifact = {
        "schema_version": 2,
        "model_id": "mapperatorinator-content-v2",
        "scope": "osu!standard; Mapperatorinator-family content patterns; no raw-file serialization fields",
        "window_ms": 24_000,
        "stride_ms": 8_000,
        "min_objects": 12,
        "aggregation_top_windows": aggregation_top_windows,
        "ngram_dimensions": args.dimensions,
        "feature_names": feature_names,
        "trees": [_export_tree(estimator) for estimator in model.estimators_],
        "ood_reference": {
            "method": "class/source-song/map/window-balanced weighted median, MAD and variance",
            "median": median.tolist(),
            "robust_scale": robust_scale.tolist(),
            "abstain_distance": None,
        },
        "calibration": {"human_scores": [], "thresholds": {}},
        "representation_audit": representation_audit(),
        "training": {
            "independence_unit": "BeatmapSetID/source song",
            "maps": len(items),
            "windows": int(len(x)),
            "human_maps": sum(int(item["spec"]["label"]) == 0 for item in items),
            "ai_maps": sum(int(item["spec"]["label"]) == 1 for item in items),
            "ai_groups": len({item["spec"]["group"] for item in items if int(item["spec"]["label"]) == 1}),
            "generators": dict(Counter(item["spec"]["generator"] for item in items if int(item["spec"]["label"]) == 1)),
            "human_sources": dict(Counter(item["spec"]["generator"] for item in items if int(item["spec"]["label"]) == 0)),
            "insufficient_maps": insufficient,
            "manifest_sha256": manifest_hashes,
            "human_development_manifest": human_manifest_audit,
            "excluded_preregistered_heldout_set_ids": sorted(excluded_set_ids),
            "heldout_split_audit": heldout_split_audit,
            "exclude_heldout_split_manifest_sha256": (
                _sha256(args.exclude_heldout_split_manifest) if args.exclude_heldout_split_manifest else None
            ),
            "extractor_fingerprint": _extractor_fingerprint(args.dimensions),
            "trainer_source_sha256": _sha256(Path(__file__)),
            "corpus_integrity_source_sha256": _sha256(
                ROOT / "src" / "osu_ai_detector" / "corpus_integrity.py"
            ),
            "runtime_versions": _runtime_versions(),
            "random_seed": args.seed,
            "grouped_cv_folds": args.folds,
            "nested_inner_grouped_cv_folds": args.inner_folds,
            "inner_selection_trees": args.selection_trees,
            "model_selection_protocol": "nested_stratified_group_cv",
            "selected_hyperparameters": final_candidate | {
                "aggregation_top_windows": aggregation_top_windows
            },
            "grouped_oof_auc": best["auc"],
            "grouped_oof_partial_auc_fpr_1pct": best["partial_auc_fpr_1pct"],
        },
        "top_global_features": [
            {"feature": feature_names[int(index)], "importance": float(model.feature_importances_[index])}
            for index in importance_order
        ],
        "limitations": [
            "The score is discriminative evidence, not P(AI | map).",
            "A content-only negative cannot rule out edited, mixed or future-generator AI mapping.",
            "High-confidence decisions require independent human-null calibration and corroboration from the white-box or revision-forensic channel.",
            "Out-of-distribution maps must be reported as abstentions, not forced into either class.",
        ],
    }
    # Export correctness is part of the artifact contract: sample fitted
    # windows across the complete matrix and require the dependency-free JSON
    # traversal to match scikit-learn before anything is written or calibrated.
    from osu_ai_detector.content_model import ContentEnsemble

    parity_indices = np.unique(
        np.linspace(0, len(x) - 1, num=min(len(x), 257), dtype=np.int64)
    )
    sklearn_parity = model.predict_proba(x[parity_indices])[:, 1]
    runtime = ContentEnsemble(artifact)
    runtime_parity = np.asarray(
        [runtime.score_vector(x[int(index)].astype(float).tolist())[0] for index in parity_indices],
        dtype=np.float64,
    )
    max_parity_error = float(np.max(np.abs(sklearn_parity - runtime_parity)))
    if max_parity_error > 1e-12:
        raise RuntimeError(
            f"content JSON runtime parity failure: max absolute error {max_parity_error:.3g}"
        )
    artifact["training"]["runtime_parity"] = {
        "sampled_windows": int(len(parity_indices)),
        "max_absolute_probability_error": max_parity_error,
        "required_tolerance": 1e-12,
        "status": "verified",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    import joblib

    args.sklearn_artifact.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "feature_names": feature_names,
            "ngram_dimensions": args.dimensions,
            "window_ms": 24_000,
            "stride_ms": 8_000,
            "min_objects": 12,
            "aggregation_top_windows": aggregation_top_windows,
            "json_model_sha256": _sha256(args.output),
        },
        args.sklearn_artifact,
        compress=3,
    )
    report = {
        "schema_version": 1,
        "model": str(args.output),
        "model_sha256": _sha256(args.output),
        "sklearn_artifact": str(args.sklearn_artifact),
        "sklearn_artifact_sha256": _sha256(args.sklearn_artifact),
        "trials": trials,
        "selected": best,
        "insufficient": insufficient,
        "data": [item["spec"] | {"sha256": item["sha256"], "windows": len(item["windows"])} for item in items],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.output)
    print(args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
