"""Materialise the one-shot final human chart/audio corpus behind a freeze gate.

This is intentionally a separate executable from ``build_whitebox_audio_corpus``.
The shared downloader/extractor remains unable to select ``final_test``; only
this file can do so, and only after every frozen artifact and local white-box
checkpoint snapshot has been revalidated.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from osu_ai_detector.evaluation_freeze import (
    EXPECTED_FINAL_MAPS,
    FINAL_SPLIT,
    FreezeError,
    final_audio_seal_path,
    frozen_role,
    project_token,
    resolve_project_token,
    validate_final_audio_manifest,
    verify_freeze,
    write_final_audio_manifest_seal_once,
)
from scripts import build_whitebox_audio_corpus as shared  # noqa: E402


def _snapshot_paths(values: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise FreezeError(f"--checkpoint-snapshot requires NAME=PATH, got {value!r}")
        name, raw_path = value.split("=", 1)
        name = name.strip()
        if not name or not raw_path.strip() or name in result:
            raise FreezeError(f"invalid or duplicate checkpoint snapshot: {value!r}")
        result[name] = Path(raw_path).expanduser()
    return result


def _safe_legacy_relative_path(root: Path, value: Any) -> Path:
    """Resolve a preregistration's legacy relative chart path without opening it."""

    raw = str(value or "")
    if not raw or "\x00" in raw:
        raise FreezeError("final preregistration contains an empty/unsafe chart path")
    if raw.startswith("project://"):
        return resolve_project_token(root, raw)
    candidate = Path(raw)
    if candidate.is_absolute() or any(part == ".." for part in candidate.parts):
        raise FreezeError(f"final preregistration chart path escapes the workspace: {raw!r}")
    root = root.resolve()
    resolved = (root / candidate).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise FreezeError(f"final preregistration chart path escapes the workspace: {raw!r}") from exc
    return resolved


def select_final_records(
    path: Path,
    *,
    root: Path = ROOT,
    expected: int = EXPECTED_FINAL_MAPS,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Parse and validate the complete final split after the caller passed the gate."""

    if expected != EXPECTED_FINAL_MAPS:
        raise FreezeError(f"final selection is fixed at {EXPECTED_FINAL_MAPS}; partial selection is forbidden")
    try:
        source = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FreezeError(f"cannot parse frozen human preregistration: {path}") from exc
    records = source.get("records")
    if not isinstance(records, list):
        raise FreezeError("human preregistration has no records list")
    selected: list[dict[str, Any]] = []
    seen_sets: set[int] = set()
    seen_maps: set[int] = set()
    seen_revisions: set[tuple[str, str]] = set()
    for raw_record in records:
        if not isinstance(raw_record, Mapping):
            raise FreezeError("human preregistration contains a non-object record")
        split = str(raw_record.get("split") or "").strip().casefold()
        if split != FINAL_SPLIT:
            continue
        record = dict(raw_record)
        if record.get("status") != "verified":
            raise FreezeError(
                f"final preregistration contains non-verified set {record.get('set_id')}"
            )
        try:
            set_id = int(record["set_id"])
            beatmap_id = int(record["beatmap_id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise FreezeError("final preregistration contains invalid set/map IDs") from exc
        if set_id <= 0 or beatmap_id <= 0:
            raise FreezeError("final preregistration IDs must be positive")
        md5 = str(record.get("md5") or "").casefold()
        expected_md5 = str(record.get("expected_md5") or "").casefold()
        sha256 = str(record.get("sha256") or "").casefold()
        if (
            len(md5) != 32
            or any(character not in "0123456789abcdef" for character in md5)
            or md5 != expected_md5
            or len(sha256) != 64
            or any(character not in "0123456789abcdef" for character in sha256)
        ):
            raise FreezeError(f"invalid exact chart hashes for final set {set_id}")
        _safe_legacy_relative_path(root, record.get("path"))
        if set_id in seen_sets:
            raise FreezeError(f"duplicate final BeatmapSetID: {set_id}")
        if beatmap_id in seen_maps:
            raise FreezeError(f"duplicate final BeatmapID: {beatmap_id}")
        revision = (md5, sha256)
        if revision in seen_revisions:
            raise FreezeError(f"duplicate final exact chart revision: {set_id}/{beatmap_id}")
        seen_sets.add(set_id)
        seen_maps.add(beatmap_id)
        seen_revisions.add(revision)
        selected.append(record)
    if len(selected) != expected:
        raise FreezeError(
            f"final preregistration must contain exactly {expected} verified unique sets; "
            f"observed={len(selected)}"
        )
    return source, selected


def _resolve_output_path(value: str) -> Path:
    if not str(value).startswith("project://"):
        raise FreezeError(f"final corpus paths must use project:// tokens: {value!r}")
    return resolve_project_token(ROOT, value)


def _decode_cached_record(record: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(dict(record))
    for section in ("chart", "audio", "archive"):
        item = result.get(section)
        if not isinstance(item, dict) or not item.get("path"):
            continue
        resolved = _resolve_output_path(str(item["path"]))
        item["path"] = str(resolved.relative_to(ROOT))
    return result


def _tokenise_result(record: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(dict(record))
    for section in ("chart", "audio", "archive"):
        item = result.get(section)
        if not isinstance(item, dict) or not item.get("path"):
            continue
        raw = Path(str(item["path"]))
        resolved = raw.resolve() if raw.is_absolute() else (ROOT / raw).resolve()
        item["path"] = project_token(ROOT, resolved)
    return result


def _read_existing(
    path: Path,
    *,
    freeze_payload_sha256: str,
    builder_sha256: str,
    selected: Mapping[int, Mapping[str, Any]],
) -> dict[int, dict[str, Any]]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FreezeError(f"cannot resume malformed final audio manifest: {path}") from exc
    if str(data.get("source_split") or "").casefold() != FINAL_SPLIT:
        raise FreezeError("existing final audio manifest declares another split")
    if data.get("evaluation_freeze_payload_sha256") != freeze_payload_sha256:
        raise FreezeError("existing final audio manifest belongs to another evaluation freeze")
    if data.get("final_audio_builder_sha256") != builder_sha256:
        raise FreezeError("existing final audio manifest was produced by another builder revision")
    if int(data.get("selected_records", 0)) != EXPECTED_FINAL_MAPS:
        raise FreezeError("existing final audio manifest is not bound to all 3000 records")
    rows = data.get("records")
    if not isinstance(rows, list) or len(rows) > EXPECTED_FINAL_MAPS:
        raise FreezeError("existing final audio manifest has an invalid records list")
    result: dict[int, dict[str, Any]] = {}
    seen_maps: set[int] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            raise FreezeError("existing final audio manifest contains a non-object row")
        if str(row.get("split") or "").casefold() != FINAL_SPLIT:
            raise FreezeError("existing final audio manifest mixes splits")
        try:
            set_id = int(row["set_id"])
            beatmap_id = int(row["beatmap_id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise FreezeError("existing final audio manifest contains invalid IDs") from exc
        if set_id in result or beatmap_id in seen_maps:
            raise FreezeError("existing final audio manifest contains duplicate set/map IDs")
        source = selected.get(set_id)
        if source is None or beatmap_id != int(source["beatmap_id"]):
            raise FreezeError("existing final audio manifest contains an unregistered final sample")
        expected_sample_id = f"human-{FINAL_SPLIT}:{set_id}:{beatmap_id}"
        if row.get("sample_id") != expected_sample_id:
            raise FreezeError("existing final audio manifest sample identity is inconsistent")
        result[set_id] = dict(row)
        seen_maps.add(beatmap_id)
    if data.get("complete") is True and len(result) != EXPECTED_FINAL_MAPS:
        raise FreezeError("existing final audio manifest falsely claims a partial corpus is complete")
    return result


def _hash_pair(path: Path) -> tuple[int, str, str]:
    size = 0
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            size += len(block)
            md5.update(block)
            sha256.update(block)
    return size, md5.hexdigest(), sha256.hexdigest()


def audit_complete_records(
    records: Mapping[int, Mapping[str, Any]], selected: Mapping[int, Mapping[str, Any]]
) -> None:
    """Re-hash all 3000 exact charts and audio files before declaring completion."""

    if len(records) != EXPECTED_FINAL_MAPS or set(records) != set(selected):
        raise FreezeError("final audio corpus is partial")
    seen_maps: set[int] = set()
    for set_id in sorted(selected):
        source = selected[set_id]
        row = records[set_id]
        if row.get("status") != "verified" or str(row.get("split")).casefold() != FINAL_SPLIT:
            raise FreezeError(f"final audio row is not verified: {set_id}")
        beatmap_id = int(row["beatmap_id"])
        if beatmap_id != int(source["beatmap_id"]) or beatmap_id in seen_maps:
            raise FreezeError(f"final audio row map identity is invalid: {set_id}")
        seen_maps.add(beatmap_id)
        if row.get("sample_id") != f"human-{FINAL_SPLIT}:{set_id}:{beatmap_id}":
            raise FreezeError(f"final audio row sample identity is invalid: {set_id}")
        chart = row.get("chart")
        audio = row.get("audio")
        if not isinstance(chart, Mapping) or not isinstance(audio, Mapping):
            raise FreezeError(f"final audio row lacks chart/audio evidence: {set_id}")
        chart_path = _resolve_output_path(str(chart.get("path") or ""))
        audio_path = _resolve_output_path(str(audio.get("path") or ""))
        if not chart_path.is_file() or not audio_path.is_file():
            raise FreezeError(f"final audio row has missing retained files: {set_id}")
        chart_size, chart_md5, chart_sha = _hash_pair(chart_path)
        audio_size, audio_md5, audio_sha = _hash_pair(audio_path)
        if (
            chart_size != int(chart.get("bytes", -1))
            or chart_md5 != str(source["md5"]).casefold()
            or chart_sha != str(source["sha256"]).casefold()
            or chart_md5 != str(chart.get("md5") or "").casefold()
            or chart_sha != str(chart.get("sha256") or "").casefold()
        ):
            raise FreezeError(f"retained final chart is not the preregistered exact revision: {set_id}")
        if (
            audio_size != int(audio.get("bytes", -1))
            or audio_md5 != str(audio.get("md5") or "").casefold()
            or audio_sha != str(audio.get("sha256") or "").casefold()
        ):
            raise FreezeError(f"retained final audio hash changed: {set_id}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build the exact 3000-map final_test audio corpus only after a complete immutable "
            "evaluation freeze passes. There is intentionally no --limit option."
        )
    )
    parser.add_argument("--evaluation-freeze", type=Path, required=True)
    parser.add_argument(
        "--checkpoint-snapshot",
        action="append",
        default=[],
        metavar="NAME=PATH",
        required=True,
        help=(
            "Repeat for every frozen checkpoint, including separate v32 (full) and "
            "v32-mini snapshots when present."
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archives", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--backoff", type=float, default=1.5)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--delete-archives", action="store_true")
    parser.add_argument("--retry-errors-only", action="store_true")
    parser.add_argument("--mirror-template", default=shared.MIRROR_TEMPLATE)
    parser.add_argument("--mirror-label", default=shared.MIRROR_LABEL)
    parser.add_argument("--mirror-documentation", default=shared.MIRROR_DOCUMENTATION)
    parser.add_argument("--max-archive-mib", type=int, default=1024)
    parser.add_argument("--max-member-mib", type=int, default=512)
    args = parser.parse_args()

    if args.workers < 1 or args.retries < 1:
        parser.error("--workers and --retries must be positive")
    try:
        snapshots = _snapshot_paths(args.checkpoint_snapshot)
        gate = verify_freeze(
            args.evaluation_freeze,
            root=ROOT,
            consumer_role="final_audio_builder",
            consumer_path=Path(__file__),
            checkpoint_snapshots=snapshots,
            require_checkpoint_snapshots=True,
        )
        # This is the first record-level access. All model, report, source,
        # vendor, checkpoint and consumer hashes have already passed above.
        human_descriptor = gate["payload"]["artifacts"]["human_preregistered_manifest"]
        source_manifest = resolve_project_token(ROOT, human_descriptor["token"])
        source, selected_rows = select_final_records(source_manifest, root=ROOT)
        selected = {int(row["set_id"]): row for row in selected_rows}

        output = args.output.resolve()
        archives = (args.archives or output.with_name(f"{output.name}_archives")).resolve()
        manifest = (args.manifest or output / "manifest.json").resolve()
        # Final outputs must remain independently contained by this workspace.
        project_token(ROOT, output)
        project_token(ROOT, archives)
        project_token(ROOT, manifest)
        builder_descriptor = frozen_role(
            gate["payload"], "critical_sources", "final_audio_builder"
        )
        existing = _read_existing(
            manifest,
            freeze_payload_sha256=gate["payload_sha256"],
            builder_sha256=str(builder_descriptor["sha256"]),
            selected=selected,
        )
        existing_complete = False
        if manifest.is_file():
            existing_complete = json.loads(manifest.read_text(encoding="utf-8")).get("complete") is True
        if existing_complete:
            # A completed corpus is immutable. A crash between the final
            # atomic manifest write and seal publication may publish the seal
            # only after this full local re-audit; otherwise reruns are read-only.
            audit_complete_records(existing, selected)
            if not final_audio_seal_path(manifest).is_file():
                write_final_audio_manifest_seal_once(manifest, root=ROOT, gate=gate)
            validate_final_audio_manifest(manifest, root=ROOT, gate=gate)
            print(manifest, flush=True)
            print(f"verified={EXPECTED_FINAL_MAPS} errors=0 (sealed cached corpus)", flush=True)
            return 0
        if final_audio_seal_path(manifest).exists():
            raise FreezeError("a partial final audio manifest unexpectedly has a completion seal")
        results = dict(existing)
        work_rows = selected_rows
        if args.retry_errors_only:
            work_rows = [
                row for row in selected_rows if results.get(int(row["set_id"]), {}).get("status") != "verified"
            ]
        metadata = {
            "schema_version": 1,
            "purpose": "one-shot final human white-box blind evaluation corpus",
            "source_split": FINAL_SPLIT,
            "source_manifest": human_descriptor["token"],
            "source_manifest_bytes": human_descriptor["bytes"],
            "source_manifest_sha256": human_descriptor["sha256"],
            "selected_records": EXPECTED_FINAL_MAPS,
            "expected_unique_set_ids": EXPECTED_FINAL_MAPS,
            "selection_order": "all frozen preregistered final_test rows; no limit permitted",
            "evaluation_freeze": project_token(ROOT, args.evaluation_freeze),
            "evaluation_freeze_file_sha256": gate["freeze_file_sha256"],
            "evaluation_freeze_payload_sha256": gate["payload_sha256"],
            "final_audio_builder": builder_descriptor["token"],
            "final_audio_builder_sha256": builder_descriptor["sha256"],
            "output": project_token(ROOT, output),
            "archives": project_token(ROOT, archives),
            "complete": False,
            "one_shot_evaluation_only": True,
            "training_or_calibration_use_forbidden": True,
            "last_pass_archive_source": args.mirror_label,
            "last_pass_archive_source_documentation": args.mirror_documentation,
            "last_pass_mirror_template": args.mirror_template,
            "delete_archives": args.delete_archives,
            "last_pass_retry_errors_only": args.retry_errors_only,
            "last_pass_work_records": len(work_rows),
        }
        shared._atomic_write_manifest(manifest, metadata, results.values())
    except FreezeError as exc:
        parser.error(str(exc))

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                shared._process_one,
                row,
                _decode_cached_record(results[int(row["set_id"])])
                if int(row["set_id"]) in results
                else None,
                output=output,
                archives=archives,
                split=FINAL_SPLIT,
                mirror_template=args.mirror_template,
                mirror_label=args.mirror_label,
                retries=args.retries,
                backoff=args.backoff,
                timeout=args.timeout,
                max_archive_bytes=args.max_archive_mib * 1024 * 1024,
                max_member_bytes=args.max_member_mib * 1024 * 1024,
                delete_archives=args.delete_archives,
            ): row
            for row in work_rows
        }
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            source_row = futures[future]
            try:
                result = _tokenise_result(future.result())
            except BaseException as exc:
                set_id = int(source_row["set_id"])
                beatmap_id = int(source_row["beatmap_id"])
                result = {
                    "set_id": set_id,
                    "beatmap_id": beatmap_id,
                    "sample_id": f"human-{FINAL_SPLIT}:{set_id}:{beatmap_id}",
                    "split": FINAL_SPLIT,
                    "status": "error",
                    "chart": None,
                    "audio": None,
                    "error": f"worker failure: {type(exc).__name__}: {exc}",
                    "verified_at": shared._utc_now(),
                }
            results[int(source_row["set_id"])] = result
            shared._atomic_write_manifest(manifest, metadata, results.values())
            print(
                f"[{index:04d}/{len(work_rows):04d}] set={source_row['set_id']} "
                f"beatmap={source_row['beatmap_id']} status={result['status']} "
                f"retrieval={result.get('retrieval')}",
                flush=True,
            )

    failures = [row for row in results.values() if row.get("status") != "verified"]
    if not failures:
        try:
            audit_complete_records(results, selected)
        except FreezeError as exc:
            print(f"final audit failed: {exc}", flush=True)
            failures = [{"error": str(exc)}]
        else:
            metadata["complete"] = True
            metadata["completed_records"] = EXPECTED_FINAL_MAPS
            metadata["final_file_audit"] = {
                "all_chart_hashes_match_preregistration": True,
                "all_audio_hashes_match_manifest": True,
                "unique_set_ids": EXPECTED_FINAL_MAPS,
                "unique_beatmap_ids": EXPECTED_FINAL_MAPS,
                "verified_rows": EXPECTED_FINAL_MAPS,
            }
            shared._atomic_write_manifest(manifest, metadata, results.values())
            write_final_audio_manifest_seal_once(manifest, root=ROOT, gate=gate)
    print(manifest, flush=True)
    print(f"verified={len(results) - len(failures)} errors={len(failures)}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
