from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts import build_whitebox_audio_corpus as builder


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "data" / "manifests" / "human_v2_preregistered.json"
DEFAULT_CORPORA = {
    "development": ROOT / "data" / "whitebox_human_development",
    "calibration": ROOT / "data" / "whitebox_human_calibration",
}
EXPECTED_SPLIT_COUNTS = {"development": 1000, "calibration": 3000}


class AuditFailure(RuntimeError):
    pass


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _hash_path(path: Path) -> tuple[int, str, str]:
    size = 0
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            size += len(block)
            md5.update(block)
            sha256.update(block)
    return size, md5.hexdigest(), sha256.hexdigest()


def _under(root: Path, value: str, field: str) -> Path:
    path = (ROOT / value).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise AuditFailure(f"{field} escapes corpus root: {value!r}") from exc
    if not path.is_file():
        raise AuditFailure(f"{field} is missing or not a file: {value!r}")
    return path


def audit(
    source_path: Path,
    corpus_root: Path,
    manifest_path: Path,
    split: str = "calibration",
) -> dict[str, Any]:
    split = str(split).strip().casefold()
    if split == "final_test":
        raise AuditFailure("final_test chart/audio audit is forbidden")
    if split not in builder.ALLOWED_SPLITS:
        raise AuditFailure(f"unsupported human audio split {split!r}")
    source_path = source_path.resolve()
    corpus_root = corpus_root.resolve()
    manifest_path = manifest_path.resolve()
    source = json.loads(source_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    selected = {
        int(row["set_id"]): row
        for row in source.get("records", [])
        if row.get("split") == split
    }
    final_ids = {
        int(row["set_id"])
        for row in source.get("records", [])
        if row.get("split") == "final_test"
    }
    other_split_ids = {
        other: {
            int(row["set_id"])
            for row in source.get("records", [])
            if row.get("split") == other
        }
        for other in (builder.ALLOWED_SPLITS - {split})
    }
    expected_count = EXPECTED_SPLIT_COUNTS[split]
    if len(selected) != expected_count:
        raise AuditFailure(
            f"expected {expected_count} preregistered {split} sets, found {len(selected)}"
        )
    if selected.keys() & final_ids:
        raise AuditFailure(f"source manifest leaks set IDs between {split} and final_test")
    for other, identifiers in other_split_ids.items():
        overlap = selected.keys() & identifiers
        if overlap:
            raise AuditFailure(
                f"source manifest leaks set IDs between {split} and {other}: {sorted(overlap)[:20]}"
            )

    rows = manifest.get("records", [])
    by_set: dict[int, dict[str, Any]] = {}
    for row in rows:
        set_id = int(row["set_id"])
        if set_id in by_set:
            raise AuditFailure(f"duplicate corpus row for set {set_id}")
        by_set[set_id] = row
    missing = sorted(selected.keys() - by_set.keys())
    extra = sorted(by_set.keys() - selected.keys())
    if missing or extra:
        raise AuditFailure(f"corpus membership mismatch: missing={missing[:20]} extra={extra[:20]}")
    if by_set.keys() & final_ids:
        raise AuditFailure("corpus contains a final_test set")

    source_size, source_md5, source_sha256 = _hash_path(source_path)
    expected_source_fields = {
        "source_manifest_bytes": source_size,
        "source_manifest_md5": source_md5,
        "source_manifest_sha256": source_sha256,
        "source_split": split,
        "selected_records": expected_count,
        "source_manifest_split_records": expected_count,
        "purpose": (
            "white-box human training-negative development corpus"
            if split == "development"
            else "white-box independent human-null calibration corpus"
        ),
    }
    for field, expected in expected_source_fields.items():
        if manifest.get(field) != expected:
            raise AuditFailure(
                f"manifest {field} mismatch: {manifest.get(field)!r} != {expected!r}"
            )
    isolation = manifest.get("split_isolation")
    if not isinstance(isolation, dict) or isolation != {
        "selected_split": split,
        "allowed_materialisation_splits": sorted(builder.ALLOWED_SPLITS),
        "forbidden_split": "final_test",
        "final_test_chart_or_audio_files_accessed": False,
    }:
        raise AuditFailure("manifest split_isolation declaration is absent or inconsistent")
    if manifest.get("archive_source") != (
        "authoritative per-record source_mirror and source_url; mixed public mirrors allowed"
    ):
        raise AuditFailure("manifest does not declare per-record mirror provenance as authoritative")

    counts: Counter[str] = Counter()
    mirror_counts: Counter[str] = Counter()
    audio_bytes = 0
    chart_bytes = 0
    audio_hashes: set[str] = set()
    chart_hashes: set[str] = set()
    fallback_mirror_records: list[dict[str, Any]] = []
    audio_only_recovery_records: list[dict[str, Any]] = []
    backfill_change_counts: Counter[str] = Counter()

    for index, set_id in enumerate(sorted(selected), 1):
        source_row = selected[set_id]
        row = by_set[set_id]
        prefix = f"set {set_id}"
        if row.get("status") != "verified":
            raise AuditFailure(f"{prefix} is not verified: {row.get('error')}")
        if row.get("split") != split:
            raise AuditFailure(f"{prefix} has non-{split} split {row.get('split')!r}")
        if int(row.get("beatmap_id", -1)) != int(source_row["beatmap_id"]):
            raise AuditFailure(f"{prefix} beatmap ID does not match preregistration")
        expected_sample_id = f"human-{split}:{set_id}:{int(source_row['beatmap_id'])}"
        if row.get("sample_id") != expected_sample_id:
            raise AuditFailure(
                f"{prefix} sample_id mismatch: {row.get('sample_id')!r} != {expected_sample_id!r}"
            )
        expected_md5 = str(source_row["md5"]).lower()
        expected_sha256 = str(source_row["sha256"]).lower()
        if str(row.get("expected_chart_md5", "")).lower() != expected_md5:
            raise AuditFailure(f"{prefix} expected MD5 differs from preregistration")
        if str(row.get("expected_chart_sha256", "")).lower() != expected_sha256:
            raise AuditFailure(f"{prefix} expected SHA-256 differs from preregistration")

        chart = row.get("chart") or {}
        audio = row.get("audio") or {}
        chart_path = _under(corpus_root, str(chart.get("path", "")), f"{prefix} chart.path")
        audio_path = _under(corpus_root, str(audio.get("path", "")), f"{prefix} audio.path")
        expected_dir = corpus_root / str(set_id)
        if chart_path.parent != expected_dir or chart_path.name != f"{source_row['beatmap_id']}.osu":
            raise AuditFailure(f"{prefix} chart is not at its canonical destination")

        chart_payload = chart_path.read_bytes()
        audio_relative = builder._audio_filename(chart_payload)
        expected_audio_path = expected_dir.joinpath(*audio_relative.parts).resolve()
        if audio_path != expected_audio_path:
            raise AuditFailure(
                f"{prefix} audio path does not match frozen chart AudioFilename "
                f"{audio_relative.as_posix()!r}"
            )
        if str(audio.get("audio_filename")) != audio_relative.as_posix():
            raise AuditFailure(f"{prefix} recorded AudioFilename differs from frozen chart")

        chart_size, chart_md5, chart_sha256 = _hash_path(chart_path)
        audio_size, audio_md5, audio_sha256 = _hash_path(audio_path)
        if (chart_md5, chart_sha256) != (expected_md5, expected_sha256):
            raise AuditFailure(f"{prefix} frozen chart content no longer matches preregistration")
        for field, actual, record in (
            ("bytes", chart_size, chart),
            ("md5", chart_md5, chart),
            ("sha256", chart_sha256, chart),
            ("bytes", audio_size, audio),
            ("md5", audio_md5, audio),
            ("sha256", audio_sha256, audio),
        ):
            expected = record.get(field)
            if expected != actual:
                raise AuditFailure(
                    f"{prefix} {('chart' if record is chart else 'audio')}.{field} "
                    f"mismatch: {expected!r} != {actual!r}"
                )
        # Signature validation needs only the bounded prefix used by the
        # builder (including the legacy 128-byte leading TAG case), not a
        # second full read of every human song.
        with audio_path.open("rb") as handle:
            builder._validate_audio_signature(audio_relative, handle.read(4096))

        actual_files = {
            path.resolve()
            for path in expected_dir.rglob("*")
            if path.is_file()
        }
        if actual_files != {chart_path, audio_path}:
            unexpected = sorted(str(path) for path in actual_files - {chart_path, audio_path})
            missing_files = sorted(str(path) for path in {chart_path, audio_path} - actual_files)
            raise AuditFailure(
                f"{prefix} does not contain exactly the pinned chart/audio pair: "
                f"unexpected={unexpected} missing={missing_files}"
            )

        materialization = str(row.get("materialization"))
        recovery = row.get("recovery")
        if materialization == "archive_exact_chart_audio_pair":
            if recovery is not None or chart.get("source") != "set_archive_exact_revision":
                raise AuditFailure(f"{prefix} exact-archive provenance is inconsistent")
        elif materialization == "archive_chart_revision_mismatch_audio_only_recovery":
            if not isinstance(recovery, dict):
                raise AuditFailure(f"{prefix} audio-only recovery lacks a recovery audit object")
            expected_recovery = {
                "kind": materialization,
                "archive_exact_chart_match_count": 0,
                "chart_source_path": str(source_row["path"]),
                "chart_source_md5": expected_md5,
                "chart_source_sha256": expected_sha256,
                "chart_source_hashes_match_manifest": True,
                "audio_filename_from_exact_chart": audio_relative.as_posix(),
                "archive_audio_member": str(audio.get("archive_name")),
                "archive_audio_match_is_unique": True,
                "archive_chart_bytes_used": False,
            }
            if recovery != expected_recovery:
                raise AuditFailure(f"{prefix} audio-only recovery audit object is inconsistent")
            if chart.get("source") != "human_v2_manifest_pinned_local_revision":
                raise AuditFailure(f"{prefix} recovery did not retain the frozen local chart")
        else:
            raise AuditFailure(f"{prefix} has unknown materialization {materialization!r}")

        source_url = str(row.get("source_url") or "")
        if str(set_id) not in source_url:
            raise AuditFailure(f"{prefix} source URL does not identify its set")
        mirror_label = str(row.get("source_mirror") or "legacy_hinai_record")
        mirror_counts[mirror_label] += 1
        backfill = row.get("provenance_backfill")
        if isinstance(backfill, dict):
            backfill_change_counts.update(str(item) for item in backfill.get("changes", []))
        if mirror_label != builder.MIRROR_LABEL:
            fallback_mirror_records.append(
                {
                    "set_id": set_id,
                    "beatmap_id": int(row["beatmap_id"]),
                    "source_mirror": mirror_label,
                    "source_url": source_url,
                    "materialization": materialization,
                    "frozen_chart_sha256": chart_sha256,
                    "audio_filename": audio_relative.as_posix(),
                    "audio_sha256": audio_sha256,
                    "audio_bytes": audio_size,
                    "retrieval_warnings": list(row.get("warnings") or []),
                }
            )
        if materialization == "archive_chart_revision_mismatch_audio_only_recovery":
            audio_only_recovery_records.append(
                {
                    "set_id": set_id,
                    "beatmap_id": int(row["beatmap_id"]),
                    "source_mirror": mirror_label,
                    "source_url": source_url,
                    "frozen_chart_path": str(chart.get("path")),
                    "frozen_chart_md5": chart_md5,
                    "frozen_chart_sha256": chart_sha256,
                    "audio_filename_from_frozen_chart": audio_relative.as_posix(),
                    "unique_archive_audio_member": str(audio.get("archive_name")),
                    "audio_md5": audio_md5,
                    "audio_sha256": audio_sha256,
                    "audio_bytes": audio_size,
                    "archive_chart_bytes_used": False,
                    "recovery": recovery,
                }
            )
        counts[materialization] += 1
        chart_bytes += chart_size
        audio_bytes += audio_size
        chart_hashes.add(chart_sha256)
        audio_hashes.add(audio_sha256)
        if index % 250 == 0 or index == expected_count:
            print(f"audited {index}/{expected_count}", flush=True)

    if len(chart_hashes) != expected_count:
        raise AuditFailure(
            f"frozen chart SHA-256 values are not unique: {len(chart_hashes)}/{expected_count}"
        )

    return {
        "schema_version": 1,
        "audited_at": _utc_now(),
        "status": "verified",
        "split": split,
        "purpose": manifest["purpose"],
        "source_manifest": str(source_path),
        "source_manifest_sha256": source_sha256,
        "corpus_manifest": str(manifest_path),
        "corpus_manifest_sha256": _hash_path(manifest_path)[2],
        "records": expected_count,
        "final_test_chart_or_audio_files_accessed": 0,
        "final_test_set_overlap": 0,
        "nonselected_split_chart_or_audio_files_accessed": 0,
        "cross_split_set_overlap": {
            other: len(selected.keys() & identifiers)
            for other, identifiers in sorted(other_split_ids.items())
        },
        "unique_chart_sha256": len(chart_hashes),
        "unique_audio_sha256": len(audio_hashes),
        "chart_bytes": chart_bytes,
        "audio_bytes": audio_bytes,
        "materialization_counts": dict(sorted(counts.items())),
        "source_mirror_counts": dict(sorted(mirror_counts.items())),
        "remaining_error_records": [],
        "fallback_mirror_records": fallback_mirror_records,
        "audio_only_revision_recovery_records": audio_only_recovery_records,
        "legacy_metadata_backfill_change_counts": dict(sorted(backfill_change_counts.items())),
        "invariants": {
            "all_rows_verified": True,
            f"exact_preregistered_{split}_membership": True,
            "frozen_chart_md5_and_sha256_match": True,
            "audio_filename_comes_from_frozen_chart": True,
            "audio_member_unique_for_every_recovery": True,
            "archive_chart_never_used_for_revision_mismatch": True,
            "only_chart_and_referenced_audio_retained_per_set": True,
            "no_final_test_set_accessed": True,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Re-hash and fail-closed audit a complete white-box human development/calibration corpus."
    )
    parser.add_argument("--source-manifest", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--split", choices=("development", "calibration"), default="calibration")
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    corpus = (args.corpus or DEFAULT_CORPORA[args.split]).resolve()
    manifest = (args.manifest or corpus / "manifest.json").resolve()
    report = audit(args.source_manifest, corpus, manifest, args.split)
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload, encoding="utf-8", newline="\n")
    print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
