from __future__ import annotations

import argparse
import gc
import dataclasses
import gzip
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CALIBRATED_FORWARD_BATCH_SIZE = 1
# This exact predecessor differs only in checkpoint persistence: it rewrote
# the complete gzip after every flush.  Its scored rows may be resumed and
# metadata-normalized because the sample construction and scoring code are
# byte-for-byte the same.  No other historical extractor is accepted.
STORAGE_ONLY_COMPATIBLE_EXTRACTOR_SHA256 = frozenset(
    {
        "7aae47de4ebe83edd1bf8d7b4296a673748ff6069168cd0ff5ac8c566b408c28",
        "260db126b627372ce7a4710d2395c7230f9b9e95e15bda8347ee286278d1d98e",
        "be46237a0cbfa8b9c620a4bd1933ea4bc501b724990899d17e16511cdd23dbd2",
        # Bounded journal storage predecessor.  Scoring is unchanged; this
        # revision still loaded every decompressed result row into RAM.
        "e1cd70fa9f02101017f063a72e33d9389301eecf2b214c2f1cb346c9ed8ff130",
        # Disk-backed resume predecessor before deterministic sample sharding.
        # Sharding changes scheduling/storage only; all scoring inputs and
        # model options remain byte-for-byte identical.
        "5c7fad797d121a02a839db8b409ae66d26b86577b6f2dfaeb43017d3bacaa729",
        # Disk-backed sharded predecessor using gzip level 6.  The current
        # revision changes only the compression level of durable JSONL bytes.
        "3bb90cc0fa5ba1f4831b20395dcbef36b4f6665f390659a32953483bf8a09616",
    }
)
STORAGE_GZIP_COMPRESSLEVEL = 1
_PATH_PREFIX_MAPS: tuple[tuple[str, str], ...] = ()

from osu_ai_detector.parser import parse_beatmap  # noqa: E402
from osu_ai_detector.content_model import ContentEnsemble  # noqa: E402
from osu_ai_detector.generation_provenance import (  # noqa: E402
    load_generation_entries,
    load_stress_entries,
)
from osu_ai_detector.evaluation_freeze import (  # noqa: E402
    FreezeError,
    authorize_final_extraction,
)
from osu_ai_detector.interval_selection import build_bound_candidate_selection  # noqa: E402
from osu_ai_detector.whitebox import (  # noqa: E402
    SCHEMA_VERSION as WHITEBOX_SCHEMA_VERSION,
    SYMMETRIC_CONDITION_VIEW,
    WhiteboxCheckpoint,
    WhiteboxEngine,
    WhiteboxOptions,
)
from osu_ai_detector.whitebox_protocol import (  # noqa: E402
    derive_search_protocol,
    search_protocol_sha256,
)


def _resolve(value: str | Path) -> Path:
    raw = str(value)
    normalized = raw.replace("\\", "/")
    for source, destination in _PATH_PREFIX_MAPS:
        if normalized == source or normalized.startswith(source + "/"):
            suffix = normalized[len(source):].lstrip("/")
            return (Path(destination) / suffix).resolve()
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def _parse_path_prefix_maps(values: list[str]) -> tuple[tuple[str, str], ...]:
    mappings: list[tuple[str, str]] = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"--path-prefix-map requires LOCAL=REMOTE, got {value!r}")
        source, destination = value.split("=", 1)
        source = source.strip().replace("\\", "/").rstrip("/")
        destination = destination.strip().replace("\\", "/").rstrip("/")
        if not source or not destination:
            raise ValueError(f"invalid --path-prefix-map: {value!r}")
        mappings.append((source, destination))
    sources = [source.casefold() for source, _destination in mappings]
    if len(sources) != len(set(sources)):
        raise ValueError("--path-prefix-map source prefixes must be unique")
    return tuple(sorted(mappings, key=lambda item: len(item[0]), reverse=True))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _audio_for_chart(chart: Path) -> Path | None:
    beatmap = parse_beatmap(chart)
    filename = beatmap.properties.get("General", {}).get("AudioFilename", "")
    audio = chart.parent / filename
    return audio if filename and audio.is_file() else None


def _generation_samples(paths: list[Path]) -> list[dict[str, Any]]:
    if not paths:
        return []
    samples: list[dict[str, Any]] = []
    entries = load_generation_entries(
        paths,
        project_root=ROOT,
        path_prefix_maps=_PATH_PREFIX_MAPS,
    )
    human_seen: set[tuple[str, int, int, int]] = set()
    for entry in entries:
        record = entry["record"]
        provenance = entry["lineage"]
        lineage_sha256 = str(entry["lineage_sha256"])
        generator = str(record["_generator"])
        interval = record["_range_ms"]
        start, end = int(interval[0]), int(interval[1])
        chart_sha256 = str(record["output_sha256"])
        reference_sha256 = str(record["reference_sha256"])
        lineage = {
            "source_manifest": str(record["_manifest_path"]),
            "source_manifest_sha256": str(record["_manifest_sha256"]),
            "source_split": str(record["_manifest_split"]),
            "manifest_schema_version": int(record["_manifest_schema_version"]),
            "source_revision": str(record["_source_revision"]),
            "generator_commit": str(record["_generator_commit"]),
            "config": str(record["_config"]),
            "model_path": str(record["_model_path"]),
            "model_revision": str(record["_model_revision"]),
            "lora_path": record.get("_lora_path"),
            "lora_revision": record.get("_lora_revision"),
            "lora_weight_sha256": record.get("_lora_weight_sha256"),
            "difficulty": float(record["difficulty"]),
            "generation_status": str(record["status"]),
            "hitsounded": bool(record["hitsounded"]),
            "reference": str(record["_reference_path"]),
            "reference_sha256": reference_sha256,
            "generation_provenance": provenance,
            "generation_lineage_sha256": lineage_sha256,
            "revision_policy": "exact local chart/reference/audio SHA-256 verified before extraction",
        }
        samples.append(
            {
                "sample_id": (
                    f"ai:{generator}:{record['set_id']}:{record['seed']}:{chart_sha256[:16]}"
                ),
                "label": "generated",
                "generator": generator,
                "set_id": int(record["set_id"]),
                "seed": int(record["seed"]),
                "chart": str(record["_output_path"]),
                "chart_sha256": chart_sha256,
                "audio": str(record["_audio_path"]),
                "audio_sha256": str(record["audio_sha256"]),
                "start_ms": start,
                "end_ms": end,
                "generation_provenance_role": "generated_output",
                **lineage,
            }
        )
        human_key = (
            str(record["_manifest_sha256"]),
            int(record["set_id"]),
            start,
            end,
        )
        if human_key not in human_seen:
            human_seen.add(human_key)
            samples.append(
                {
                    "sample_id": (
                        f"human-paired:{generator}:{record['set_id']}:{start}:{end}:"
                        f"{reference_sha256[:16]}"
                    ),
                    "label": "human_paired",
                    "generator": generator,
                    "set_id": int(record["set_id"]),
                    "seed": int(record["seed"]),
                    "chart": str(record["_reference_path"]),
                    "chart_sha256": reference_sha256,
                    "audio": str(record["_audio_path"]),
                    "audio_sha256": str(record["audio_sha256"]),
                    "start_ms": start,
                    "end_ms": end,
                    "generation_provenance_role": "paired_reference",
                    **lineage,
                }
            )
    return samples


def _stress_samples(paths: list[Path]) -> list[dict[str, Any]]:
    """Resolve edited/spliced charts back to the exact parent audio record."""

    samples: list[dict[str, Any]] = []
    for entry in load_stress_entries(
        paths,
        project_root=ROOT,
        path_prefix_maps=_PATH_PREFIX_MAPS,
    ):
        record = entry["record"]
        provenance = entry["lineage"]
        parent = record["_parent_generation_record"]
        key = (int(record["set_id"]), int(record["seed"]))
        chart_hash = str(record["output_sha256"])
        interval = record.get("_interval_ms") or parent.get("_range_ms")
        start, end = (int(interval[0]), int(interval[1])) if interval else (None, None)
        variant = str(record["variant"])
        generator = str(record["generator"])
        samples.append(
            {
                "sample_id": (
                    f"ai-stress:{generator}:{variant}:{key[0]}:{key[1]}:{chart_hash[:16]}"
                ),
                "label": "generated",
                "generator": f"{generator}:{variant}",
                "source_split": record.get("_source_split"),
                "set_id": key[0],
                "seed": key[1],
                "variant": variant,
                "chart": str(record["_output_path"]),
                "chart_sha256": chart_hash,
                "audio": str(parent["_audio_path"]),
                "audio_sha256": str(parent["audio_sha256"]),
                "start_ms": start,
                "end_ms": end,
                "source_manifest": str(record["_manifest_path"]),
                "source_manifest_sha256": str(record["_manifest_sha256"]),
                "manifest_schema_version": int(record["_manifest_schema_version"]),
                "parent_generation_manifest": str(parent["_manifest_path"]),
                "parent_generation_manifest_sha256": str(parent["_manifest_sha256"]),
                "source_revision": str(parent["_source_revision"]),
                "generator_commit": str(parent["_generator_commit"]),
                "config": str(parent["_config"]),
                "model_path": str(parent["_model_path"]),
                "model_revision": str(parent["_model_revision"]),
                "lora_path": parent.get("_lora_path"),
                "lora_revision": parent.get("_lora_revision"),
                "lora_weight_sha256": parent.get("_lora_weight_sha256"),
                "difficulty": float(parent["difficulty"]),
                "generation_status": "derived",
                "hitsounded": bool(parent["hitsounded"]),
                "reference": str(parent["_reference_path"]),
                "reference_sha256": str(parent["reference_sha256"]),
                "generation_provenance": provenance,
                "generation_lineage_sha256": str(entry["lineage_sha256"]),
                "generation_provenance_role": "stress_output",
                "parent_generation_lineage_sha256": str(
                    parent["_generation_lineage_sha256"]
                ),
                "revision_policy": (
                    "deterministic edit/splice bound to an exact, byte-verified generation output"
                ),
            }
        )
    return samples


def _vendor_identity(vendor_root: Path, checkpoint: str) -> dict[str, Any]:
    root = vendor_root.resolve()
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        commit = None
    relative_files = (
        "inference.py",
        "config.py",
        "osuT5/osuT5/tokenizer.py",
        "osuT5/osuT5/inference/processor.py",
        "osuT5/osuT5/inference/preprocessor.py",
        f"configs/inference/{checkpoint}.yaml",
    )
    return {
        "root": str(root),
        "commit": commit,
        "file_sha256": {
            relative: _sha256(root / relative) if (root / relative).is_file() else None
            for relative in relative_files
        },
    }


def _human_audio_samples(paths: list[Path]) -> list[dict[str, Any]]:
    """Load exact human pairs while fail-closing every final-test route.

    Development rows are model-fitting negatives.  Calibration rows retain a
    distinct label and are intentionally unsupported by the trainer; they are
    consumed only by ``calibrate_whitebox_detector.py``.
    """

    samples = []
    for path in paths:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest_split = str(manifest.get("source_split") or "").strip().casefold()
        if manifest_split == "final_test":
            raise ValueError(f"Final-test audio is forbidden in white-box extraction: {path}")
        if manifest_split not in {"development", "calibration"}:
            raise ValueError(
                f"Human audio manifest must declare source_split development or calibration: {path}"
            )
        manifest_sha256 = _sha256(path)
        for record in manifest.get("records", []):
            split = str(record.get("split") or "").strip().casefold()
            if split == "final_test":
                raise ValueError(f"Final-test audio is forbidden in white-box extraction: {path}")
            if split != manifest_split:
                raise ValueError(
                    f"Human audio manifest mixes {manifest_split!r} and {split!r} rows: {path}"
                )
            if record.get("status") != "verified":
                continue
            chart_info = record.get("chart")
            audio_info = record.get("audio")
            if not isinstance(chart_info, dict) or not isinstance(audio_info, dict):
                continue
            set_id = int(record["set_id"])
            beatmap_id = int(record["beatmap_id"])
            sample_id = f"human-{manifest_split}:{set_id}:{beatmap_id}"
            if record.get("sample_id") not in {None, sample_id}:
                raise ValueError(
                    f"Human audio record sample_id disagrees with its split and IDs: {path}: {set_id}"
                )
            chart = _resolve(chart_info["path"])
            audio = _resolve(audio_info["path"])
            samples.append(
                {
                    "sample_id": sample_id,
                    "label": f"human_{manifest_split}",
                    "generator": (
                        "human_development_training_negative"
                        if manifest_split == "development"
                        else "human_null_calibration"
                    ),
                    "source_split": manifest_split,
                    "set_id": set_id,
                    "beatmap_id": beatmap_id,
                    "chart": str(chart),
                    "chart_sha256": str(chart_info["sha256"]),
                    "audio": str(audio),
                    "audio_sha256": str(audio_info["sha256"]),
                    "start_ms": None,
                    "end_ms": None,
                    "source_manifest": str(path),
                    "source_manifest_sha256": manifest_sha256,
                    "revision_policy": (
                        f"preregistered unique BeatmapSetID {manifest_split} split; exact chart hash"
                    ),
                }
            )
    return samples


def _checkpoint_snapshot_paths(values: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"--checkpoint-snapshot requires NAME=PATH, got {value!r}")
        name, raw_path = value.split("=", 1)
        name = name.strip()
        if not name or not raw_path.strip() or name in result:
            raise ValueError(f"invalid or duplicate checkpoint snapshot: {value!r}")
        result[name] = Path(raw_path).expanduser()
    return result


def _final_audio_samples(
    authorization: dict[str, Any], manifest_path: Path
) -> list[dict[str, Any]]:
    """Convert only already-gated, fully re-hashed final rows into samples."""

    manifest_sha256 = str(authorization["audio_manifest_sha256"])
    samples: list[dict[str, Any]] = []
    for record in authorization["records"]:
        set_id = int(record["set_id"])
        beatmap_id = int(record["beatmap_id"])
        chart_info = record["chart"]
        audio_info = record["audio"]
        samples.append(
            {
                "sample_id": f"human-final_test:{set_id}:{beatmap_id}",
                "label": "human_final_test",
                "generator": "human_one_shot_final_evaluation",
                "source_split": "final_test",
                "set_id": set_id,
                "beatmap_id": beatmap_id,
                "chart": str(record["chart_path"]),
                "chart_sha256": str(chart_info["sha256"]),
                "audio": str(record["audio_path"]),
                "audio_sha256": str(audio_info["sha256"]),
                "start_ms": None,
                "end_ms": None,
                "source_manifest": str(manifest_path.resolve()),
                "source_manifest_sha256": manifest_sha256,
                "evaluation_freeze_payload_sha256": authorization["payload_sha256"],
                "evaluation_only": True,
                "training_or_calibration_use_forbidden": True,
                "revision_policy": (
                    "one-shot frozen final_test unique BeatmapSetID; exact preregistered chart hash"
                ),
            }
        )
    return samples


def _densest_interval(chart: Path, duration_ms: int) -> tuple[int, int] | tuple[None, None]:
    times = sorted(obj.time for obj in parse_beatmap(chart).hit_objects)
    if not times:
        return None, None
    end_index = 0
    best_start, best_count = times[0], 0
    for start_index, time_value in enumerate(times):
        while end_index < len(times) and times[end_index] < time_value + duration_ms:
            end_index += 1
        if end_index - start_index > best_count:
            best_count = end_index - start_index
            best_start = time_value
    return max(best_start - 1_500, 0), max(best_start - 1_500, 0) + duration_ms


def _incident_samples(path: Path, *, exact_only: bool, window_ms: int | None) -> list[dict[str, Any]]:
    audit = json.loads(path.read_text(encoding="utf-8"))
    samples = []
    for row in audit.get("rows", []):
        local = row.get("local")
        permitted_labels = {"verified_positive"} if exact_only else {"verified_positive", "set_level_candidate"}
        if local is None or row.get("label") not in permitted_labels:
            continue
        if row.get("revision_verdict") not in {
            "checksum_matched_pre_incident_revision",
            "local_revision_pinned_but_upstream_missing",
        }:
            continue
        chart = _resolve(local["path"])
        audio = _audio_for_chart(chart)
        # The revision audit may point at the original chart-only download;
        # prefer an identical hash from a later full-set archive when it has
        # the referenced audio beside it.
        for candidate_value in local.get("all_paths", []):
            candidate = _resolve(candidate_value)
            if candidate.is_file() and _sha256(candidate) == local["sha256"]:
                candidate_audio = _audio_for_chart(candidate)
                if candidate_audio is not None:
                    chart, audio = candidate, candidate_audio
                    break
        start_ms, end_ms = _densest_interval(chart, window_ms) if window_ms else (None, None)
        samples.append(
            {
                "sample_id": f"public:{row['beatmapset_id']}:{row['beatmap_id']}",
                "label": row["label"],
                "confidence": row["confidence"],
                "set_id": int(row["beatmapset_id"]),
                "beatmap_id": int(row["beatmap_id"]),
                "event_date": row["event_date"],
                "revision_verdict": row["revision_verdict"],
                "chart": str(chart),
                "chart_sha256": local["sha256"],
                "audio": str(audio) if audio else None,
                "audio_sha256": _sha256(audio) if audio else None,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "source_manifest": str(path),
            }
        )
    return samples


def _part_directory(path: Path) -> Path:
    return path.resolve().with_name(f"{path.name}.parts")


def _iter_rows(path: Path):
    """Stream extraction rows without retaining a whole gzip member in RAM."""

    if not path.is_file():
        return
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                if not isinstance(item, Mapping):
                    raise ValueError(f"resume row is not an object: {path}")
                yield dict(item)


def _resume_sources(path: Path) -> list[Path]:
    return ([path.resolve()] if path.is_file() else []) + sorted(
        _part_directory(path).glob("part-*.jsonl.gz")
        if _part_directory(path).is_dir()
        else []
    )


def _canonical_row_bytes(row: Mapping[str, Any]) -> bytes:
    return json.dumps(
        row,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


class _ResumeStore:
    """Disk-backed latest-row index for bounded-memory corpus extraction.

    White-box rows are large: keeping thousands of decompressed nested result
    objects in a Python dictionary caused each checkpoint worker to grow to
    8--14 GiB RSS.  SQLite retains compressed canonical rows on disk and only
    materialises the single sample currently being resumed.

    Journal parts remain the durable source of truth.  The database records
    exactly which immutable sources it has ingested, so a crash between part
    creation and indexing is recovered by importing the missing part on the
    next start.
    """

    SCHEMA_VERSION = 1

    def __init__(self, path: Path):
        self.path = path.resolve()
        self.database_path = self.path.with_name(f"{self.path.name}.resume.sqlite3")
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.database_path)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.execute("PRAGMA temp_store=FILE")
        self.connection.execute("PRAGMA cache_size=-16384")
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sources (
                path TEXT PRIMARY KEY,
                size_bytes INTEGER NOT NULL,
                mtime_ns INTEGER NOT NULL,
                source_order INTEGER NOT NULL UNIQUE
            );
            CREATE TABLE IF NOT EXISTS rows (
                sample_id TEXT PRIMARY KEY,
                payload BLOB NOT NULL
            );
            """
        )
        schema = self.connection.execute(
            "SELECT value FROM metadata WHERE key='schema_version'"
        ).fetchone()
        if schema is None:
            self.connection.execute(
                "INSERT INTO metadata(key, value) VALUES('schema_version', ?)",
                (str(self.SCHEMA_VERSION),),
            )
            self.connection.commit()
        elif schema[0] != str(self.SCHEMA_VERSION):
            raise ValueError(
                f"unsupported resume database schema {schema[0]}: {self.database_path}"
            )
        self._synchronize_sources()

    def __enter__(self) -> "_ResumeStore":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        self.connection.close()

    @staticmethod
    def _decode(payload: bytes) -> dict[str, Any]:
        item = json.loads(zlib.decompress(payload))
        if not isinstance(item, Mapping):
            raise ValueError("resume database payload is not an object")
        return dict(item)

    @staticmethod
    def _encode(row: Mapping[str, Any]) -> bytes:
        return zlib.compress(_canonical_row_bytes(row), level=6)

    def _reset(self) -> None:
        self.connection.execute("DELETE FROM rows")
        self.connection.execute("DELETE FROM sources")
        self.connection.commit()

    def _synchronize_sources(self) -> None:
        sources = _resume_sources(self.path)
        recorded = {
            str(source): (int(size), int(mtime), int(order))
            for source, size, mtime, order in self.connection.execute(
                "SELECT path, size_bytes, mtime_ns, source_order FROM sources"
            )
        }
        current = {
            str(source.resolve()): (
                int(source.stat().st_size),
                int(source.stat().st_mtime_ns),
                order,
            )
            for order, source in enumerate(sources)
        }
        # Journal files are immutable.  A removed, replaced, or reordered
        # source invalidates the compact index and triggers one streaming
        # rebuild instead of trusting stale rows.
        if any(current.get(name) != details for name, details in recorded.items()):
            self._reset()
            recorded = {}
        for order, source in enumerate(sources):
            resolved = str(source.resolve())
            if resolved in recorded:
                continue
            self.ingest_source(source, source_order=order)

    @staticmethod
    def _validate_supersession(
        previous: Mapping[str, Any], item: Mapping[str, Any], source: Path
    ) -> None:
        if previous == item:
            return
        previous_stable = dict(previous)
        current_stable = dict(item)
        for field in ("base_extraction_fingerprint", "extraction_fingerprint"):
            previous_stable.pop(field, None)
            current_stable.pop(field, None)
        same_stable_metadata = previous_stable == current_stable
        previous_result = previous.get("result")
        previous_status = str(
            previous_result.get("status")
            if isinstance(previous_result, Mapping)
            else ""
        )
        retry_supersession = bool(
            previous_status != "ok"
            and previous.get("sample") == item.get("sample")
            and previous.get("checkpoint") == item.get("checkpoint")
        )
        if not same_stable_metadata and not retry_supersession:
            sample = item.get("sample")
            sample_id = (
                str(sample.get("sample_id") or "")
                if isinstance(sample, Mapping)
                else ""
            )
            raise ValueError(f"conflicting resume rows for {sample_id}: {source}")

    def ingest_source(self, source: Path, *, source_order: int | None = None) -> None:
        source = source.resolve()
        if source_order is None:
            row = self.connection.execute(
                "SELECT COALESCE(MAX(source_order), -1) + 1 FROM sources"
            ).fetchone()
            source_order = int(row[0])
        with self.connection:
            for item in _iter_rows(source):
                sample = item.get("sample")
                sample_id = (
                    str(sample.get("sample_id") or "")
                    if isinstance(sample, Mapping)
                    else ""
                )
                if not sample_id:
                    raise ValueError(f"resume row lacks sample identity: {source}")
                previous = self.connection.execute(
                    "SELECT payload FROM rows WHERE sample_id=?", (sample_id,)
                ).fetchone()
                if previous is not None:
                    self._validate_supersession(
                        self._decode(previous[0]), item, source
                    )
                self.connection.execute(
                    "INSERT OR REPLACE INTO rows(sample_id, payload) VALUES(?, ?)",
                    (sample_id, self._encode(item)),
                )
            stat = source.stat()
            self.connection.execute(
                "INSERT INTO sources(path, size_bytes, mtime_ns, source_order) "
                "VALUES(?, ?, ?, ?)",
                (str(source), int(stat.st_size), int(stat.st_mtime_ns), source_order),
            )

    def get(self, sample_id: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT payload FROM rows WHERE sample_id=?", (sample_id,)
        ).fetchone()
        return None if row is None else self._decode(row[0])

    def replace_metadata_compatible(self, row: Mapping[str, Any]) -> None:
        """Persist a deterministic metadata overlay without duplicating a journal row.

        The SQLite index is recoverable from immutable journals.  If it is
        lost, the same storage-only upgrade is simply derived again, so a
        second full result copy is unnecessary.
        """

        sample = row.get("sample")
        sample_id = (
            str(sample.get("sample_id") or "")
            if isinstance(sample, Mapping)
            else ""
        )
        if not sample_id:
            raise ValueError("metadata-compatible replacement lacks sample identity")
        previous = self.get(sample_id)
        if previous is None:
            raise ValueError(f"metadata-compatible replacement is missing base row: {sample_id}")
        self._validate_supersession(previous, row, self.database_path)
        with self.connection:
            self.connection.execute(
                "UPDATE rows SET payload=? WHERE sample_id=?",
                (self._encode(row), sample_id),
            )

    def __len__(self) -> int:
        return int(self.connection.execute("SELECT COUNT(*) FROM rows").fetchone()[0])

    def __iter__(self):
        cursor = self.connection.execute("SELECT sample_id FROM rows")
        for (sample_id,) in cursor:
            yield str(sample_id)

    def iter_rows(self):
        cursor = self.connection.execute(
            "SELECT payload FROM rows ORDER BY sample_id"
        )
        for (payload,) in cursor:
            yield self._decode(payload)

    def values(self):
        return self.iter_rows()

    def write_consolidated(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.unlink(missing_ok=True)
        try:
            with temporary.open("wb") as raw:
                with gzip.GzipFile(
                    filename="",
                    mode="wb",
                    fileobj=raw,
                    mtime=0,
                    compresslevel=STORAGE_GZIP_COMPRESSLEVEL,
                ) as zipped:
                    for row in self.iter_rows():
                        zipped.write(_canonical_row_bytes(row))
                        zipped.write(b"\n")
                raw.flush()
                os.fsync(raw.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def compact_journals(self) -> None:
        """Replace imported journals with one canonical gzip without closing the index."""

        directory = _part_directory(self.path)
        parts = sorted(directory.glob("part-*.jsonl.gz")) if directory.is_dir() else []
        if not parts:
            return
        self.write_consolidated(self.path)
        for candidate in parts:
            candidate.unlink()
        for candidate in directory.glob(".*.tmp"):
            candidate.unlink()
        try:
            directory.rmdir()
        except OSError:
            pass
        stat = self.path.stat()
        with self.connection:
            self.connection.execute("DELETE FROM sources")
            self.connection.execute(
                "INSERT INTO sources(path, size_bytes, mtime_ns, source_order) "
                "VALUES(?, ?, ?, 0)",
                (str(self.path), int(stat.st_size), int(stat.st_mtime_ns)),
            )

    def cleanup_after_consolidation(self) -> None:
        directory = _part_directory(self.path)
        if directory.is_dir():
            for candidate in directory.glob("part-*.jsonl.gz"):
                candidate.unlink()
            for candidate in directory.glob(".*.tmp"):
                candidate.unlink()
            try:
                directory.rmdir()
            except OSError:
                pass

        database = self.database_path
        self.close()
        for suffix in ("", "-wal", "-shm"):
            Path(f"{database}{suffix}").unlink(missing_ok=True)


def _release_process_memory() -> None:
    """Return transient per-sample allocations to the OS when supported."""

    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            import ctypes

            libc = ctypes.CDLL(None)
            malloc_trim = getattr(libc, "malloc_trim", None)
            if malloc_trim is not None:
                malloc_trim(0)
        except (AttributeError, OSError):
            pass
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except (ImportError, RuntimeError):
        pass


def _deduplicate_samples(samples: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    identity_fields = (
        "label",
        "generator",
        "source_split",
        "set_id",
        "seed",
        "difficulty",
        "generation_status",
        "generation_provenance_role",
        "generation_lineage_sha256",
        "manifest_schema_version",
        "source_revision",
        "generator_commit",
        "config",
        "model_path",
        "model_revision",
        "lora_path",
        "lora_revision",
        "lora_weight_sha256",
        "hitsounded",
        "reference",
        "reference_sha256",
        "chart",
        "chart_sha256",
        "audio",
        "audio_sha256",
        "start_ms",
        "end_ms",
        "source_manifest",
        "source_manifest_sha256",
        "parent_generation_manifest",
        "parent_generation_manifest_sha256",
        "parent_generation_lineage_sha256",
    )
    for sample in samples:
        sample_id = str(sample["sample_id"])
        previous = result.get(sample_id)
        if previous is not None and any(previous.get(field) != sample.get(field) for field in identity_fields):
            raise ValueError(f"Conflicting white-box sample identity: {sample_id}")
        result[sample_id] = sample
    return result


def _sample_shard_index(sample_id: str, shard_count: int) -> int:
    """Return a stable, order-independent worker assignment for one sample."""

    if shard_count < 1:
        raise ValueError("shard_count must be positive")
    digest = hashlib.sha256(sample_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % shard_count


def _cache_identity(sample: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(
        sample.get(field)
        for field in (
            "sample_id",
            "label",
            "generator",
            "source_split",
            "set_id",
            "seed",
            "difficulty",
            "generation_status",
            "generation_provenance_role",
            "generation_lineage_sha256",
            "manifest_schema_version",
            "source_revision",
            "generator_commit",
            "config",
            "model_path",
            "model_revision",
            "lora_path",
            "lora_revision",
            "lora_weight_sha256",
            "hitsounded",
            "reference",
            "reference_sha256",
            "chart",
            "chart_sha256",
            "audio",
            "audio_sha256",
            "start_ms",
            "end_ms",
            "source_manifest",
            "source_manifest_sha256",
            "parent_generation_manifest",
            "parent_generation_manifest_sha256",
            "parent_generation_lineage_sha256",
        )
    )


def _has_bound_checkpoint_identity(row: Mapping[str, Any], checkpoint: str) -> bool:
    result = row.get("result")
    entries = result.get("checkpoints") if isinstance(result, Mapping) else None
    if not isinstance(entries, list) or len(entries) != 1 or not isinstance(entries[0], Mapping):
        return False
    entry = entries[0]
    identity = entry.get("checkpoint_identity")
    digest = str(identity.get("identity_sha256") or "").casefold() if isinstance(identity, Mapping) else ""
    return (
        str(entry.get("checkpoint") or "").casefold() == checkpoint.casefold()
        and isinstance(identity, Mapping)
        and identity.get("status") == "ok"
        and len(digest) == 64
        and all(character in "0123456789abcdef" for character in digest)
    )


def _write_resume_part(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path | None:
    """Atomically persist only newly completed rows instead of rewriting history."""

    if not rows:
        return None
    directory = _part_directory(path)
    directory.mkdir(parents=True, exist_ok=True)
    existing_indices = []
    for candidate in directory.glob("part-*.jsonl.gz"):
        try:
            existing_indices.append(int(candidate.name.split("-", 1)[1].split(".", 1)[0]))
        except (IndexError, ValueError):
            raise ValueError(f"malformed resume part filename: {candidate}")
    part_index = max(existing_indices, default=0) + 1
    destination = directory / f"part-{part_index:08d}.jsonl.gz"
    if destination.exists():
        raise ValueError(f"refusing to replace an existing resume part: {destination}")
    temporary = directory / f".{destination.name}.{os.getpid()}.tmp"
    temporary.unlink(missing_ok=True)
    try:
        with temporary.open("wb") as raw:
            with gzip.GzipFile(
                filename="",
                mode="wb",
                fileobj=raw,
                mtime=0,
                compresslevel=STORAGE_GZIP_COMPRESSLEVEL,
            ) as zipped:
                for row in rows:
                    zipped.write(
                        json.dumps(
                            row,
                            ensure_ascii=False,
                            separators=(",", ":"),
                            allow_nan=False,
                        ).encode("utf-8")
                    )
                    zipped.write(b"\n")
            raw.flush()
            os.fsync(raw.fileno())
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch Mapperatorinator white-box feature extraction with resume.")
    parser.add_argument("--checkpoint", choices=("v29", "v30", "v31", "v32", "v32-mini"), required=True)
    parser.add_argument("--generation-manifest", type=Path, action="append", default=[])
    parser.add_argument(
        "--stress-manifest",
        type=Path,
        action="append",
        default=[],
        help=(
            "Deterministic edited/spliced positive manifest. Each row is fail-closed against its exact "
            "parent generation set/seed/output hash before reusing the parent audio."
        ),
    )
    parser.add_argument(
        "--human-audio-manifest",
        type=Path,
        action="append",
        default=[],
        help=(
            "Verified development (training-negative) or calibration (human-null) chart/audio manifest; "
            "every final_test route is rejected."
        ),
    )
    parser.add_argument(
        "--evaluation-freeze",
        type=Path,
        help=(
            "The sole final_test unlock route. It requires one complete builder-bound final audio "
            "manifest, all frozen checkpoint snapshots, and exact frozen extraction options."
        ),
    )
    parser.add_argument(
        "--checkpoint-snapshot",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help=(
            "Local immutable snapshot path; all frozen checkpoints are required in final mode, "
            "including distinct v32 (full) and v32-mini snapshots when both are frozen."
        ),
    )
    parser.add_argument("--incident-audit", type=Path)
    parser.add_argument("--incident-exact-only", action="store_true")
    parser.add_argument(
        "--incident-window-ms", type=int, default=45_000,
        help="Score the densest interval of each public chart; use 0 for the complete chart.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument(
        "--resume-from-output",
        type=Path,
        help=(
            "Read compatible completed rows from an immutable baseline output without copying "
            "them into this shard. Intended only for deterministic development/calibration sharding."
        ),
    )
    parser.add_argument(
        "--path-prefix-map",
        action="append",
        default=[],
        metavar="LOCAL=REMOTE",
        help="Rebase paths embedded in an immutable manifest without modifying its bytes (repeatable).",
    )
    parser.add_argument("--vendor-root", type=Path, default=ROOT / "vendor" / "Mapperatorinator")
    parser.add_argument(
        "--content-model", type=Path,
        help="Use the frozen content model to select label-free candidate intervals for charts without an explicit range.",
    )
    parser.add_argument("--precision", choices=("fp32", "bf16", "amp"), default="bf16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-windows-public", type=int)
    parser.add_argument(
        "--windows-per-candidate-interval",
        type=int,
        default=1,
        help=(
            "For label-free content proposals, score this many overlapping audio contexts nearest each "
            "interval centre. The same deterministic search is applied to every calibration map."
        ),
    )
    parser.add_argument(
        "--windows-per-explicit-interval",
        type=int,
        default=3,
        help="Symmetrically sample this many audio contexts from each paired 45-second interval.",
    )
    parser.add_argument(
        "--condition-view",
        choices=(SYMMETRIC_CONDITION_VIEW, "native"),
        default=SYMMETRIC_CONDITION_VIEW,
        help="Production uses the label-symmetric stripped view; native is diagnostic only.",
    )
    parser.add_argument("--include-token-details", action="store_true")
    parser.add_argument(
        "--verify-input-hashes",
        action="store_true",
        help=(
            "Re-hash every chart and audio file before scoring. Disabled for the production "
            "corpus because its immutable manifests were already verified at construction time."
        ),
    )
    parser.add_argument("--flush-every", type=int, default=1)
    args = parser.parse_args()
    global _PATH_PREFIX_MAPS
    _PATH_PREFIX_MAPS = _parse_path_prefix_maps(args.path_prefix_map)
    if args.windows_per_explicit_interval < 1:
        raise ValueError("--windows-per-explicit-interval must be positive")
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("--shard-index must be in [0, --shard-count)")
    if args.resume_from_output is not None and args.resume_from_output.resolve() == args.output.resolve():
        raise ValueError("--resume-from-output must differ from --output")

    final_authorization: dict[str, Any] | None = None
    checkpoint_model_path: Path | None = None
    if args.evaluation_freeze is not None:
        if args.shard_count != 1 or args.shard_index != 0 or args.resume_from_output is not None:
            raise ValueError("Final evaluation extraction does not permit development shard options")
        if (
            len(args.human_audio_manifest) != 1
            or args.generation_manifest
            or args.stress_manifest
            or args.incident_audit is not None
        ):
            raise ValueError(
                "Final extraction requires exactly one human audio manifest and cannot mix "
                "generation, stress, incident, development or calibration inputs."
            )
        if args.content_model is None:
            raise ValueError("Final extraction requires the frozen content model for label-free intervals.")
        snapshots = _checkpoint_snapshot_paths(args.checkpoint_snapshot)
        try:
            final_authorization = authorize_final_extraction(
                freeze_path=args.evaluation_freeze,
                root=ROOT,
                extractor_path=Path(__file__),
                audio_manifest_path=args.human_audio_manifest[0],
                checkpoint=args.checkpoint,
                checkpoint_snapshots=snapshots,
                vendor_root=args.vendor_root,
                content_model=args.content_model,
                precision=args.precision,
                device=args.device,
                temperature=0.9,
                top_p=0.9,
                attention_implementation="sdpa",
                seed=1337,
                result_schema_version=WHITEBOX_SCHEMA_VERSION,
                condition_view=args.condition_view,
                windows_per_candidate_interval=args.windows_per_candidate_interval,
                include_token_details=args.include_token_details,
                max_windows_public=args.max_windows_public,
            )
        except FreezeError as exc:
            raise ValueError(f"Final evaluation remains locked: {exc}") from exc
        checkpoint_model_path = final_authorization["checkpoint_model_path"]
        if final_authorization["offline_required"]:
            # The gate already proved that the local `main` ref resolves to
            # the exact calibrated snapshot. Forbid any network refresh before
            # the first blind sample is opened.
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            os.environ["HF_DATASETS_OFFLINE"] = "1"
        samples = _final_audio_samples(final_authorization, args.human_audio_manifest[0])
    else:
        if args.checkpoint_snapshot:
            raise ValueError("--checkpoint-snapshot is reserved for --evaluation-freeze mode")
        samples = _generation_samples(args.generation_manifest)
        samples.extend(_stress_samples(args.stress_manifest))
        samples.extend(_human_audio_samples(args.human_audio_manifest))
        if args.incident_audit:
            samples.extend(
                _incident_samples(
                    args.incident_audit,
                    exact_only=args.incident_exact_only,
                    window_ms=args.incident_window_ms or None,
                )
            )
    all_unique = _deduplicate_samples(samples)
    unique = {
        sample_id: sample
        for sample_id, sample in all_unique.items()
        if _sample_shard_index(sample_id, args.shard_count) == args.shard_index
    }
    existing = _ResumeStore(args.output)
    # Collapse legacy full-row supersession journals once the bounded index
    # exists. Subsequent starts read one canonical source.
    existing.compact_journals()
    baseline = (
        _ResumeStore(args.resume_from_output)
        if args.resume_from_output is not None and args.resume_from_output.exists()
        else None
    )
    _release_process_memory()
    unexpected_existing = sorted(set(existing) - set(unique))
    if unexpected_existing:
        raise ValueError(
            "Resume output contains samples absent from the current invocation; use a new output path "
            f"or supply the complete original inputs. Examples: {unexpected_existing[:5]}"
        )
    content_model = ContentEnsemble.from_path(args.content_model) if args.content_model else None
    content_model_sha256 = _sha256(args.content_model) if args.content_model else None
    vendor_identity = _vendor_identity(args.vendor_root, args.checkpoint)
    current_extractor_sha256 = _sha256(Path(__file__))
    fingerprint_payload = {
        "checkpoint": args.checkpoint,
        "vendor_identity": vendor_identity,
        "precision": args.precision,
        "device": args.device,
        "temperature": 0.9,
        "top_p": 0.9,
        "attention_implementation": "sdpa",
        "seed": 1337,
        "result_schema_version": WHITEBOX_SCHEMA_VERSION,
        "incident_window_ms": args.incident_window_ms,
        "max_windows_public": args.max_windows_public,
        "windows_per_candidate_interval": args.windows_per_candidate_interval,
        "windows_per_explicit_interval": args.windows_per_explicit_interval,
        "condition_view": args.condition_view,
        "path_prefix_maps": _PATH_PREFIX_MAPS,
        "forward_batch_size": CALIBRATED_FORWARD_BATCH_SIZE,
        "include_token_details": args.include_token_details,
        "content_model_sha256": content_model_sha256,
        "extractor_sha256": current_extractor_sha256,
        "whitebox_engine_sha256": _sha256(ROOT / "src" / "osu_ai_detector" / "whitebox.py"),
        "evaluation_freeze_payload_sha256": (
            final_authorization["payload_sha256"] if final_authorization else None
        ),
        "final_audio_manifest_sha256": (
            final_authorization["audio_manifest_sha256"] if final_authorization else None
        ),
        "checkpoint_identity_sha256": (
            final_authorization["checkpoint"]["identity_sha256"] if final_authorization else None
        ),
        "required_runtime_checkpoint_identity_sha256": (
            final_authorization["checkpoint_runtime_identity"]["identity_sha256"]
            if final_authorization
            else None
        ),
    }
    extraction_fingerprint = hashlib.sha256(
        json.dumps(fingerprint_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    compatible_base_fingerprints = {extraction_fingerprint}
    for legacy_extractor_sha256 in STORAGE_ONLY_COMPATIBLE_EXTRACTOR_SHA256:
        legacy_payload = dict(fingerprint_payload)
        legacy_payload["extractor_sha256"] = legacy_extractor_sha256
        compatible_base_fingerprints.add(
            hashlib.sha256(
                json.dumps(
                    legacy_payload, sort_keys=True, separators=(",", ":")
                ).encode()
            ).hexdigest()
        )
    base_options = WhiteboxOptions(
        checkpoints=(
            WhiteboxCheckpoint(
                args.checkpoint,
                model_path=str(checkpoint_model_path) if checkpoint_model_path else None,
                logical_repo_id=(
                    str(final_authorization["checkpoint"]["model_id"])
                    if final_authorization
                    else None
                ),
                immutable_revision=(
                    str(final_authorization["checkpoint"]["revision"])
                    if final_authorization
                    else None
                ),
            ),
        ),
        vendor_root=args.vendor_root,
        device=args.device,
        precision=args.precision,
        temperature=0.9,
        top_p=0.9,
        condition_view=args.condition_view,
        attention_implementation="sdpa",
        forward_batch_size=CALIBRATED_FORWARD_BATCH_SIZE,
        seed=1337,
        include_token_details=args.include_token_details,
        max_cached_checkpoints=1,
    )
    pending_rows: list[dict[str, Any]] = []

    def flush_pending() -> None:
        if pending_rows:
            part = _write_resume_part(args.output, pending_rows)
            if part is None:
                raise RuntimeError("non-empty resume flush did not create a journal part")
            existing.ingest_source(part)
            pending_rows.clear()

    with WhiteboxEngine(base_options) as engine:
        availability = engine.availability()
        if not availability["available"]:
            raise SystemExit(json.dumps(availability, ensure_ascii=False, indent=2))
        for index, sample in enumerate(unique.values(), 1):
            cached = existing.get(sample["sample_id"])
            cache_origin = "shard"
            if cached is None and baseline is not None:
                cached = baseline.get(sample["sample_id"])
                cache_origin = "baseline"
            cached_base_fingerprint = (
                cached.get(
                    "base_extraction_fingerprint",
                    cached.get("extraction_fingerprint"),
                )
                if isinstance(cached, Mapping)
                else None
            )
            if (
                isinstance(cached, Mapping)
                and cached.get("result", {}).get("status") == "ok"
                and cached_base_fingerprint in compatible_base_fingerprints
                and _has_bound_checkpoint_identity(cached, args.checkpoint)
                and _cache_identity(cached.get("sample", {}))
                == _cache_identity(sample)
            ):
                if cached_base_fingerprint != extraction_fingerprint and cache_origin == "shard":
                    upgraded = dict(cached)
                    identities = upgraded.get("resolved_checkpoint_identities")
                    identities = identities if isinstance(identities, Mapping) else {}
                    identity_digests = {
                        str(name): identity.get("identity_sha256")
                        for name, identity in identities.items()
                        if isinstance(identity, Mapping)
                    }
                    upgraded["base_extraction_fingerprint"] = extraction_fingerprint
                    upgraded["extraction_fingerprint"] = hashlib.sha256(
                        json.dumps(
                            fingerprint_payload
                            | {"resolved_checkpoint_identities": identity_digests},
                            sort_keys=True,
                            separators=(",", ":"),
                        ).encode()
                    ).hexdigest()
                    existing.replace_metadata_compatible(upgraded)
                    cache_label = "cached+storage-metadata-upgraded"
                elif cache_origin == "baseline":
                    cache_label = "cached-from-baseline"
                else:
                    cache_label = "cached"
                print(
                    f"[{index}/{len(unique)}] {cache_label} {sample['sample_id']}",
                    flush=True,
                )
                continue
            chart = Path(sample["chart"])
            audio = Path(sample["audio"]) if sample.get("audio") else None
            if not chart.is_file() or (
                args.verify_input_hashes and _sha256(chart) != sample["chart_sha256"]
            ):
                result = {"status": "error", "errors": ["missing or revision-mismatched chart"]}
            elif audio is None or not audio.is_file() or (
                args.verify_input_hashes and _sha256(audio) != sample["audio_sha256"]
            ):
                result = {"status": "unavailable", "errors": ["missing or revision-mismatched audio"]}
            else:
                interval_selection = None
                if content_model is not None and sample.get("start_ms") is None and sample.get("end_ms") is None:
                    parsed = parse_beatmap(chart)
                    content_analysis = content_model.analyze(parsed)
                    if content_model_sha256 is None:
                        raise ValueError("bound candidate selection requires content model bytes")
                    interval_selection = build_bound_candidate_selection(
                        parsed,
                        content_analysis,
                        content_model_sha256=content_model_sha256,
                        windows_per_interval=args.windows_per_candidate_interval,
                    )
                public_limit = args.max_windows_public if sample["label"] in {"verified_positive", "set_level_candidate"} else None
                explicit_start = sample.get("start_ms")
                explicit_end = sample.get("end_ms")
                if explicit_start is not None and explicit_end is not None:
                    engine.options = dataclasses.replace(
                        base_options,
                        start_ms=None,
                        end_ms=None,
                        intervals_ms=((int(explicit_start), int(explicit_end)),),
                        windows_per_interval=args.windows_per_explicit_interval,
                        max_windows=public_limit,
                    )
                else:
                    engine.options = dataclasses.replace(
                        base_options,
                        start_ms=None,
                        end_ms=None,
                        intervals_ms=(),
                        windows_per_interval=None,
                        max_windows=public_limit,
                    )
                result = engine.score(
                    chart,
                    audio,
                    candidate_interval_selection=interval_selection,
                )
            search_protocol = None
            search_protocol_hash = None
            if result.get("candidate_interval_selection") is not None:
                search_protocol = derive_search_protocol(result)
                search_protocol_hash = search_protocol_sha256(search_protocol)
            checkpoint_identities = {
                str(item.get("checkpoint")): item.get("checkpoint_identity")
                for item in result.get("checkpoints", [])
                if isinstance(item, Mapping) and item.get("status") == "ok"
            }
            identity_digests = {
                name: identity.get("identity_sha256")
                for name, identity in checkpoint_identities.items()
                if isinstance(identity, Mapping)
            }
            bound_fingerprint = hashlib.sha256(
                json.dumps(
                    fingerprint_payload | {"resolved_checkpoint_identities": identity_digests},
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode()
            ).hexdigest()
            completed_row = {
                "schema_version": 1,
                "checkpoint": args.checkpoint,
                "base_extraction_fingerprint": extraction_fingerprint,
                "extraction_fingerprint": bound_fingerprint,
                "resolved_checkpoint_identities": checkpoint_identities,
                "sample": sample,
                "result": result,
            } | (
                {
                    "search_protocol": search_protocol,
                    "search_protocol_sha256": search_protocol_hash,
                }
                if search_protocol is not None
                else {}
            )
            pending_rows.append(completed_row)
            print(f"[{index}/{len(unique)}] {sample['sample_id']}: {result.get('status')}", flush=True)
            if len(pending_rows) >= args.flush_every:
                flush_pending()
                _release_process_memory()
    flush_pending()
    _release_process_memory()
    counts: dict[str, int] = {}
    for row in existing.values():
        status = str(row["result"].get("status"))
        counts[status] = counts.get(status, 0) + 1
    sample_count = len(existing)
    existing.write_consolidated(args.output)
    output_sha256 = _sha256(args.output)
    existing.cleanup_after_consolidation()
    if baseline is not None:
        baseline.close()
    metadata = {
        "schema_version": 1,
        "checkpoint": args.checkpoint,
        "vendor_root": str(args.vendor_root.resolve()),
        "vendor_commit": vendor_identity["commit"],
        "vendor_identity": vendor_identity,
        "output": str(args.output),
        "output_sha256": output_sha256,
        "samples": sample_count,
        "status_counts": counts,
        "evaluation_freeze_payload_sha256": (
            final_authorization["payload_sha256"] if final_authorization else None
        ),
        "final_audio_manifest_sha256": (
            final_authorization["audio_manifest_sha256"] if final_authorization else None
        ),
        "evaluation_only": final_authorization is not None,
        "training_or_calibration_use_forbidden": final_authorization is not None,
        "shard": {
            "count": args.shard_count,
            "index": args.shard_index,
            "assignment": "sha256(sample_id) first 64 bits modulo count",
            "baseline_output": str(args.resume_from_output.resolve()) if args.resume_from_output else None,
        },
    }
    meta_path = args.output.with_suffix(args.output.suffix + ".meta.json")
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(meta_path)
    return 0 if not counts.get("error") else 1


if __name__ == "__main__":
    raise SystemExit(main())
